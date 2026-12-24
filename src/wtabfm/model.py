"""Weighted TabFM JAX/Flax NNX model architecture.

Reuses upstream ``tabfm.src.jax.model`` building blocks directly and reimplements
only the attention/container modules needed to thread explicit traced
``(sample_log_weights, sample_valid_mask)`` tensors through:
  - ``ICLearning.tf_icl`` (dataset-level in-context learning across rows), and
  - ``ColEmbedding.tf_col`` (stage-1 ``mab1`` inducing-point attention over training rows),
    toggleable via ``weight_col_attention``.

Attribute names and parameter shapes match ``tabfm.src.jax.model.TabFM`` verbatim
so Orbax checkpoints from ``google/tabfm-1.0.0-jax`` restore directly with zero
weight conversion or added parameters.
"""

from __future__ import annotations

import typing
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.nnx import Module

from tabfm.src import model_dimensions
from tabfm.src.jax import memory_efficient_attention
from tabfm.src.jax.model import (
    AttentionImplementation,
    CellEmbedder,
    MLP,
    OneHotAndLinear,
    PerDimScale,
    RotaryEmbedding,
    RowInteraction,
    YEmbeddingScheme,
    _encode_kv_into_cache,
    _extract_kv_from_cache,
    get_activation,
)

Array = jax.Array | np.ndarray
DType = Any


def _combine_bias_and_mask_for_flash(
    attn_mask: Optional[Array],
    attn_bias: Optional[Array],
) -> Optional[Array]:
  """Build a float32 additive bias tensor for chunked memory-efficient attention."""
  if attn_mask is not None and attn_bias is not None:
    return jnp.where(attn_mask, attn_bias.astype(jnp.float32), jnp.float32(-1e30))
  if attn_mask is not None:
    return jnp.where(attn_mask, jnp.float32(0.0), jnp.float32(-1e30))
  if attn_bias is not None:
    return attn_bias.astype(jnp.float32)
  return None


class WeightedMultiheadAttention(nnx.Module):
  """Multi-head attention with optional additive log-weight attention bias."""

  def __init__(
      self,
      embed_dim: int,
      num_heads: int,
      attention_impl: AttentionImplementation = AttentionImplementation.JAX,
      zero_out_proj_init: bool = False,
      use_bias: bool = True,
      *,
      rngs: Any,
      dtype: DType = jnp.bfloat16,
  ):
    self.embed_dim = embed_dim
    self.num_heads = num_heads
    self.head_dim = embed_dim // num_heads
    self.attention_impl = attention_impl
    self.dtype = dtype

    assert (
        self.head_dim * num_heads == self.embed_dim
    ), "embed_dim must be divisible by num_heads"

    kwargs: Dict[str, Any] = {}
    if zero_out_proj_init:
      kwargs["kernel_init"] = nnx.initializers.zeros
      if use_bias:
        kwargs["bias_init"] = nnx.initializers.zeros

    self.out_proj = nnx.Linear(
        embed_dim,
        embed_dim,
        use_bias=use_bias,
        rngs=rngs,
        dtype=self.dtype,
        **kwargs,
    )
    self.q_proj = nnx.Linear(
        self.embed_dim, self.embed_dim, use_bias=use_bias, rngs=rngs, dtype=self.dtype
    )
    self.k_proj = nnx.Linear(
        self.embed_dim, self.embed_dim, use_bias=use_bias, rngs=rngs, dtype=self.dtype
    )
    self.v_proj = nnx.Linear(
        self.embed_dim, self.embed_dim, use_bias=use_bias, rngs=rngs, dtype=self.dtype
    )
    self.query_ln = nnx.RMSNorm(self.head_dim, rngs=rngs, dtype=self.dtype)
    self.key_ln = nnx.RMSNorm(self.head_dim, rngs=rngs, dtype=self.dtype)
    self.per_dim_scale = PerDimScale(num_dims=self.head_dim, rngs=rngs)

  def __call__(
      self,
      query: Array,
      key: Optional[Array],
      value: Optional[Array],
      attn_mask: Optional[Array] = None,
      attn_bias: Optional[Array] = None,
      rope: Optional[RotaryEmbedding] = None,
      cached_kv: Optional[Tuple[Array, Array]] = None,
      return_kv: bool = False,
  ) -> Union[Array, Tuple[Array, Tuple[Array, Array]]]:
    batch_size, tgt_len, _ = query.shape
    dtype = query.dtype

    is_prefill = return_kv
    is_decode = cached_kv is not None
    is_train = (not return_kv) and (cached_kv is None)
    assert int(is_prefill) + int(is_decode) + int(is_train) == 1, (
        "Exactly one of is_prefill, is_decode, and is_train can be True."
        f" Got {is_prefill=}, {is_decode=}, {is_train=}."
    )

    if attn_mask is not None:
      assert attn_mask.shape[0] == batch_size, (
          f"attn_mask batch size must match query batch size: "
          f"{attn_mask.shape[0]} != {batch_size}"
      )
      assert attn_mask.ndim == 4, "attn_mask must be 4D"
      assert (
          attn_mask.shape[-3] == 1
      ), "attn_mask with ndim=4 must have shape[-3]==1"

    if attn_bias is not None:
      assert attn_bias.shape[0] == batch_size, (
          f"attn_bias batch size must match query batch size: "
          f"{attn_bias.shape[0]} != {batch_size}"
      )
      assert attn_bias.ndim == 4, "attn_bias must be 4D"
      assert (
          attn_bias.shape[-3] == 1
      ), "attn_bias with ndim=4 must have shape[-3]==1"

    if self.attention_impl == AttentionImplementation.NONE:
      if return_kv:
        return query, (jnp.array([]), jnp.array([]))
      return query

    # 1. Project Q
    q = self.q_proj(query).reshape(batch_size, tgt_len, self.num_heads, self.head_dim)

    # 2. Handle K, V
    if cached_kv is not None:
      assert key is None, f"key must be None if cached_kv is not None {key=}"
      assert value is None, f"value must be None if cached_kv is not None {value=}."
      k, v = _extract_kv_from_cache(cached_kv)
      src_len = k.shape[-3]
    else:
      assert key is not None, "key must not be None if cached_kv is None."
      assert value is not None, "value must not be None if cached_kv is None."
      src_len = key.shape[-2]
      k = self.k_proj(key).reshape(batch_size, src_len, self.num_heads, self.head_dim)
      v = self.v_proj(value).reshape(batch_size, src_len, self.num_heads, self.head_dim)

    # 3. RoPE & QK normalization
    if rope is not None:
      q = rope.rotate_queries_or_keys(q)
      if cached_kv is None:
        k = rope.rotate_queries_or_keys(k)

    q = self.query_ln(q)
    if cached_kv is None:
      k = self.key_ln(k)
    q = self.per_dim_scale(q)

    new_kv = _encode_kv_into_cache(k, v)

    # 4. Attention backend
    if self.attention_impl == AttentionImplementation.FLASH:
      attention_bias = _combine_bias_and_mask_for_flash(attn_mask, attn_bias)
      use_fp32_logits = attn_bias is not None
      attn_output = memory_efficient_attention.dot_product_attention_multihead(
          query=q,
          key=k,
          value=v,
          bias=attention_bias,
          dtype=dtype,
          float32_logits=use_fp32_logits,
          query_chunk_size=128 if tgt_len >= 128 else tgt_len,
          key_chunk_size=128 if src_len >= 128 else src_len,
      )
    elif self.attention_impl == AttentionImplementation.JAX:
      bias = None
      if attn_bias is not None:
        bias = attn_bias.astype(q.dtype)
        if attn_mask is not None:
          bias = jnp.where(attn_mask, bias, jnp.asarray(0.0, dtype=q.dtype))
      attn_output = jax.nn.dot_product_attention(
          query=q,
          key=k,
          value=v,
          bias=bias,
          mask=attn_mask,
          scale=1.0,
      )
    elif self.attention_impl == AttentionImplementation.JAX_VMAP_ON_HEAD_DIM:
      mask_3d = attn_mask[:, 0, :, :] if attn_mask is not None else None
      bias_3d = None
      if attn_bias is not None:
        bias_3d = attn_bias[:, 0, :, :].astype(q.dtype)
        if mask_3d is not None:
          bias_3d = jnp.where(mask_3d, bias_3d, jnp.asarray(0.0, dtype=q.dtype))
      q_h = jnp.swapaxes(q, -2, 0)
      k_h = jnp.swapaxes(k, -2, 0)
      v_h = jnp.swapaxes(v, -2, 0)

      @jax.remat
      def _attention_fn(inputs):
        queries, keys, values = inputs
        return jax.nn.dot_product_attention(
            query=queries,
            key=keys,
            value=values,
            bias=bias_3d,
            mask=mask_3d,
            scale=1.0,
        )

      attn_output_h = jax.lax.map(_attention_fn, (q_h, k_h, v_h))
      attn_output = jnp.swapaxes(attn_output_h, 0, -2)
    else:
      raise ValueError(f"Unsupported attention implementation: {self.attention_impl}")

    flat_output = attn_output.reshape(batch_size, tgt_len, self.embed_dim)
    out = self.out_proj(flat_output)

    if return_kv:
      return out, new_kv
    return out


class WeightedMultiheadAttentionBlock(nnx.Module):
  """Transformer block matching upstream ``MultiheadAttentionBlock`` verbatim.

  Note on upstream compatibility: ``tabfm.src.jax.model.MultiheadAttentionBlock``
  forwards ``use_bias`` to the MLP linear layers, NOT to ``self.attn``, so the
  released ``google/tabfm-1.0.0-jax`` checkpoint always has bias vectors on
  ``q_proj``, ``k_proj``, ``v_proj``, and ``out_proj``. We preserve that exact
  structure here.
  """

  def __init__(
      self,
      d_model: int,
      nhead: int,
      dim_feedforward: int,
      activation: str | Callable = "gelu",
      attention_impl: AttentionImplementation = AttentionImplementation.JAX,
      zero_out_proj_init: bool = False,
      use_bias: bool = True,
      *,
      rngs: Any,
      dtype: DType = jnp.bfloat16,
  ):
    self.attn = WeightedMultiheadAttention(
        d_model,
        nhead,
        rngs=rngs,
        dtype=dtype,
        attention_impl=attention_impl,
        zero_out_proj_init=zero_out_proj_init,
    )
    self.pre_attn_ln = nnx.RMSNorm(d_model, rngs=rngs, dtype=dtype)
    self.post_attn_ln = nnx.RMSNorm(d_model, rngs=rngs, dtype=dtype)
    self.pre_ff_ln = nnx.RMSNorm(d_model, rngs=rngs, dtype=dtype)
    self.post_ff_ln = nnx.RMSNorm(d_model, rngs=rngs, dtype=dtype)

    kwargs: Dict[str, Any] = {}
    if zero_out_proj_init:
      kwargs["kernel_init"] = nnx.initializers.zeros
      kwargs["bias_init"] = nnx.initializers.zeros

    self.activation_name = (
        activation
        if isinstance(activation, str)
        else getattr(activation, "__name__", None)
    )

    if self.activation_name == "swiglu":
      self.linear1_gate = nnx.Linear(
          d_model,
          dim_feedforward,
          rngs=rngs,
          dtype=dtype,
          use_bias=use_bias,
          **kwargs,
      )
      self.activation = nnx.silu
    else:
      self.activation = get_activation(activation)

    self.linear1 = nnx.Linear(
        d_model,
        dim_feedforward,
        rngs=rngs,
        dtype=dtype,
        use_bias=use_bias,
        **kwargs,
    )
    self.linear2 = nnx.Linear(
        dim_feedforward,
        d_model,
        rngs=rngs,
        dtype=dtype,
        use_bias=use_bias,
        **kwargs,
    )
    self.dtype = dtype

  def _ff_block(self, x: Array) -> Array:
    x = self.pre_ff_ln(x)
    if getattr(self, "activation_name", None) == "swiglu":
      x_gate = self.linear1_gate(x)
      x_val = self.linear1(x)
      x = self.activation(x_gate) * x_val
    else:
      x = self.linear1(x)
      x = self.activation(x)
    x = self.linear2(x)
    x = self.post_ff_ln(x)
    return x

  def __call__(
      self,
      q: Array,
      k: Optional[Array] = None,
      v: Optional[Array] = None,
      attn_mask: Optional[Array] = None,
      attn_bias: Optional[Array] = None,
      rope: Optional[RotaryEmbedding] = None,
      *,
      cached_kv: Optional[Tuple[Array, Array]] = None,
      return_kv: bool = False,
  ) -> Union[Array, Tuple[Array, Tuple[Array, Array]]]:
    x = q
    q_n = self.pre_attn_ln(q)
    if cached_kv is not None:
      assert k is None, f"k must be None when cached_kv is not None, {k=}"
      assert v is None, f"v must be None when cached_kv is not None, {v=}"
      k_n = None
      v_n = None
    else:
      k = q if k is None else k
      v = q if v is None else v
      k_n = self.pre_attn_ln(k)
      v_n = self.pre_attn_ln(v)

    attn_res = self.attn(
        query=q_n,
        key=k_n,
        value=v_n,
        attn_mask=attn_mask,
        attn_bias=attn_bias,
        rope=rope,
        cached_kv=cached_kv,
        return_kv=return_kv,
    )
    if return_kv:
      attn_out, new_kv = attn_res
    else:
      attn_out = attn_res

    attn_out = self.post_attn_ln(attn_out)
    x = x + attn_out
    x = x + self._ff_block(x)
    if return_kv:
      return x, new_kv
    return x


class WeightedInducedSelfAttentionBlock(nnx.Module):
  """Induced self-attention block with optional weighting on stage-1 ``mab1``."""

  def __init__(
      self,
      d_model: int,
      nhead: int,
      dim_feedforward: int,
      num_inds: int,
      activation: Union[str, Callable] = "gelu",
      attention_impl: AttentionImplementation = AttentionImplementation.JAX,
      zero_out_proj_init: bool = False,
      use_bias: bool = True,
      *,
      rngs: Any,
      dtype: DType = jnp.bfloat16,
  ):
    self.num_inds = num_inds
    self.dtype = dtype
    self.ind_vectors = nnx.Param(
        jax.random.truncated_normal(
            rngs.params(), -2, 2, (num_inds, d_model)
        ).astype(self.dtype)
        * 0.02
    )
    block_args = {
        "d_model": d_model,
        "nhead": nhead,
        "dim_feedforward": dim_feedforward,
        "activation": activation,
        "rngs": rngs,
        "attention_impl": attention_impl,
        "zero_out_proj_init": zero_out_proj_init,
        "use_bias": use_bias,
        "dtype": dtype,
    }
    self.mab1 = WeightedMultiheadAttentionBlock(**block_args)
    self.mab2 = WeightedMultiheadAttentionBlock(**block_args)

  def __call__(
      self,
      src: Array,
      train_size: Optional[Array] = None,
      sample_log_weights: Optional[Array] = None,
      sample_valid_mask: Optional[Array] = None,
      *,
      cached_inducing_repr: Optional[Array] = None,
      return_inducing_repr: bool = False,
  ) -> Union[Array, Tuple[Array, Array]]:
    *batch_shape, seq_len, d_model = src.shape

    if cached_inducing_repr is not None:
      hidden = cached_inducing_repr
    else:
      ind_vectors = jnp.broadcast_to(
          self.ind_vectors[...], (*batch_shape, self.num_inds, d_model)
      )
      mask = None
      if train_size is not None:
        mask = jnp.arange(seq_len)[None, :] < train_size[:, None]
      if sample_valid_mask is not None:
        vm = sample_valid_mask.astype(jnp.bool_)
        mask = vm if mask is None else (mask & vm)
      if mask is not None:
        mask = mask[:, None, None, :]

      attn_bias = None
      if sample_log_weights is not None:
        attn_bias = sample_log_weights[:, None, None, :]

      hidden = self.mab1(
          q=ind_vectors,
          k=src,
          v=src,
          attn_mask=mask,
          attn_bias=attn_bias,
      )

    out = self.mab2(q=src, k=hidden, v=hidden)
    if return_inducing_repr:
      return typing.cast(Array, out), typing.cast(Array, hidden)
    return typing.cast(Array, out)


class WeightedEncoder(Module):
  """A stack of ``WeightedMultiheadAttentionBlock`` layers."""

  def __init__(
      self,
      num_blocks: int,
      d_model: int,
      nhead: int,
      dim_feedforward: int,
      activation: str = "gelu",
      use_rope: bool = False,
      rope_base: float = 10000,
      attention_impl: AttentionImplementation = AttentionImplementation.JAX,
      zero_out_proj_init: bool = False,
      use_bias: bool = True,
      *,
      rngs: Optional[Any] = None,
      dtype: DType = jnp.bfloat16,
      cache_icl_input_only: bool = False,
  ):
    if d_model % nhead != 0:
      raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

    activations = {"relu": jax.nn.relu, "gelu": jax.nn.gelu, "swiglu": "swiglu"}
    if activation not in activations:
      raise ValueError(f"Activation must be one of {list(activations.keys())}")
    act_fn = activations[activation]

    @nnx.split_rngs(splits=num_blocks)
    @nnx.vmap(axis_size=num_blocks)
    def create_block(rngs):
      return WeightedMultiheadAttentionBlock(
          d_model=d_model,
          nhead=nhead,
          dim_feedforward=dim_feedforward,
          activation=act_fn,
          attention_impl=attention_impl,
          zero_out_proj_init=zero_out_proj_init,
          use_bias=use_bias,
          rngs=rngs,
          dtype=dtype,
      )

    self.blocks = create_block(rngs)
    self.dtype = dtype
    self.cache_icl_input_only = cache_icl_input_only
    self.rope = (
        RotaryEmbedding(
            dim=d_model // nhead, theta=rope_base, rngs=rngs, dtype=self.dtype
        )
        if use_rope
        else None
    )

  def __call__(
      self,
      src: Array,
      attn_mask: Optional[Array] = None,
      attn_bias: Optional[Array] = None,
      *,
      cached_kv: Any = None,
      return_kv: bool = False,
  ) -> Any:
    if cached_kv is not None and return_kv:
      raise ValueError("Cannot both use cached_kv and return_kv in WeightedEncoder.")

    if cached_kv is not None:
      if self.cache_icl_input_only:
        @nnx.scan(in_axes=(0, nnx.Carry, 0), out_axes=nnx.Carry)
        @nnx.remat
        def scan_fn_cached_input(block, carry, layer_input):
          return block(
              q=carry,
              k=layer_input,
              v=layer_input,
              attn_mask=attn_mask,
              attn_bias=attn_bias,
              rope=self.rope,
              cached_kv=None,
              return_kv=False,
          )

        return scan_fn_cached_input(self.blocks, src, cached_kv)
      else:
        @nnx.scan(in_axes=(0, nnx.Carry, 0), out_axes=nnx.Carry)
        @nnx.remat
        def scan_fn_cached(block, carry, layer_kv):
          return block(
              q=carry,
              k=None,
              v=None,
              attn_mask=attn_mask,
              attn_bias=attn_bias,
              rope=self.rope,
              cached_kv=layer_kv,
              return_kv=False,
          )

        return scan_fn_cached(self.blocks, src, cached_kv)

    if return_kv:
      if self.cache_icl_input_only:
        @nnx.scan(in_axes=(0, nnx.Carry), out_axes=(nnx.Carry, 0))
        @nnx.remat
        def scan_fn_return_input(block, carry):
          out = block(
              q=carry,
              k=carry,
              v=carry,
              attn_mask=attn_mask,
              attn_bias=attn_bias,
              rope=self.rope,
              cached_kv=None,
              return_kv=False,
          )
          return out, carry

        return scan_fn_return_input(self.blocks, src)
      else:
        @nnx.scan(in_axes=(0, nnx.Carry), out_axes=(nnx.Carry, 0))
        @nnx.remat
        def scan_fn_return_kv(block, carry):
          out, new_kv = block(
              q=carry,
              k=carry,
              v=carry,
              attn_mask=attn_mask,
              attn_bias=attn_bias,
              rope=self.rope,
              cached_kv=None,
              return_kv=True,
          )
          return out, new_kv

        return scan_fn_return_kv(self.blocks, src)

    @nnx.scan(in_axes=(0, nnx.Carry), out_axes=nnx.Carry)
    @nnx.remat
    def scan_fn(block, carry):
      return block(
          q=carry,
          k=carry,
          v=carry,
          attn_mask=attn_mask,
          attn_bias=attn_bias,
          rope=self.rope,
      )

    return scan_fn(self.blocks, src)


class WeightedSetTransformer(Module):
  """A stack of ``WeightedInducedSelfAttentionBlock`` layers."""

  def __init__(
      self,
      num_blocks: int,
      d_model: int,
      nhead: int,
      dim_feedforward: int,
      num_inds: int = 13,
      activation: str = "gelu",
      attention_impl: AttentionImplementation = AttentionImplementation.JAX,
      zero_out_proj_init: bool = False,
      use_bias: bool = True,
      *,
      rngs: Optional[Any] = None,
      dtype: DType = jnp.bfloat16,
  ):
    self.dtype = dtype
    if d_model % nhead != 0:
      raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

    activations = {"relu": jax.nn.relu, "gelu": jax.nn.gelu, "swiglu": "swiglu"}
    if activation not in activations:
      raise ValueError(f"Activation must be one of {list(activations.keys())}")
    act_fn = activations[activation]

    @nnx.split_rngs(splits=num_blocks)
    @nnx.vmap(axis_size=num_blocks)
    def create_block(rngs):
      return WeightedInducedSelfAttentionBlock(
          d_model=d_model,
          nhead=nhead,
          dim_feedforward=dim_feedforward,
          num_inds=num_inds,
          activation=act_fn,
          attention_impl=attention_impl,
          zero_out_proj_init=zero_out_proj_init,
          rngs=rngs,
          use_bias=use_bias,
          dtype=dtype,
      )

    self.blocks = create_block(rngs)

  def __call__(
      self,
      src: Array,
      train_size: Optional[Array] = None,
      sample_log_weights: Optional[Array] = None,
      sample_valid_mask: Optional[Array] = None,
      *,
      cached_inducing_repr: Optional[Array] = None,
      return_inducing_repr: bool = False,
  ) -> Union[Array, Tuple[Array, Array]]:
    if cached_inducing_repr is not None and return_inducing_repr:
      raise ValueError("Cannot both use cached_inducing_repr and return_inducing_repr.")

    if cached_inducing_repr is not None:
      @nnx.scan(in_axes=(0, nnx.Carry, 0), out_axes=nnx.Carry)
      @nnx.remat
      def scan_fn_cached(block, carry, layer_repr):
        return block(
            carry,
            train_size=train_size,
            sample_log_weights=sample_log_weights,
            sample_valid_mask=sample_valid_mask,
            cached_inducing_repr=layer_repr,
        )

      return scan_fn_cached(self.blocks, src, cached_inducing_repr)

    if return_inducing_repr:
      @nnx.scan(in_axes=(0, nnx.Carry), out_axes=(nnx.Carry, 0))
      @nnx.remat
      def scan_fn_return(block, carry):
        return block(
            carry,
            train_size=train_size,
            sample_log_weights=sample_log_weights,
            sample_valid_mask=sample_valid_mask,
            return_inducing_repr=True,
        )

      return scan_fn_return(self.blocks, src)

    @nnx.scan(in_axes=(0, nnx.Carry), out_axes=nnx.Carry)
    @nnx.remat
    def scan_fn(block, carry):
      return block(
          carry,
          train_size=train_size,
          sample_log_weights=sample_log_weights,
          sample_valid_mask=sample_valid_mask,
      )

    return scan_fn(self.blocks, src)


class WeightedColEmbedding(nnx.Module):
  """Distribution-aware column-wise embedding with optional sample weighting."""

  def __init__(
      self,
      embed_dim: int,
      num_blocks: int,
      nhead: int,
      dim_feedforward: int,
      num_inds: int,
      activation: str | Callable = "gelu",
      attention_impl: AttentionImplementation = AttentionImplementation.JAX,
      zero_out_proj_init: bool = False,
      use_bias: bool = True,
      *,
      rngs: Optional[nnx.Rngs] = None,
      dtype: DType = jnp.bfloat16,
  ) -> None:
    self.embed_dim = embed_dim
    self.dtype = dtype

    self.tf_col = WeightedSetTransformer(
        num_blocks=num_blocks,
        d_model=embed_dim,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        num_inds=num_inds,
        activation=activation,
        rngs=rngs,
        dtype=self.dtype,
        attention_impl=attention_impl,
        zero_out_proj_init=zero_out_proj_init,
        use_bias=use_bias,
    )
    self.out_w = nnx.Linear(
        embed_dim,
        embed_dim,
        rngs=rngs,
        dtype=self.dtype,
        bias_init=nnx.initializers.normal(stddev=1e-6),
    )
    self.ln_w = nnx.RMSNorm(embed_dim, rngs=rngs, dtype=self.dtype)

  def __call__(
      self,
      X: Array,
      train_size: Optional[Array] = None,
      sample_log_weights: Optional[Array] = None,
      sample_valid_mask: Optional[Array] = None,
      feature_shuffles: Optional[List[List[int]]] = None,
      *,
      cached_repr: Optional[Array] = None,
      return_repr: bool = False,
  ) -> Union[Array, Tuple[Array, Array]]:
    del feature_shuffles
    assert not (cached_repr is not None and return_repr), (
        "Cannot have both cached_repr not None and return_repr set to True."
    )
    B, T, HC, E = X.shape
    if cached_repr is not None:
      assert train_size is None, "train_size must be None when cached_repr is not None."

    train_size_expanded = None
    if train_size is not None:
      if train_size.ndim == 2:
        train_size = jnp.squeeze(train_size, axis=-1)
      train_size_expanded = jnp.repeat(train_size, HC)

    log_w_expanded = None
    if sample_log_weights is not None:
      log_w_expanded = jnp.repeat(sample_log_weights, HC, axis=0)
    valid_mask_expanded = None
    if sample_valid_mask is not None:
      valid_mask_expanded = jnp.repeat(sample_valid_mask, HC, axis=0)

    src = X.transpose((0, 2, 1, 3)).reshape(B * HC, T, E)

    if cached_repr is not None:
      representations = self.tf_col(
          src,
          train_size=None,
          cached_inducing_repr=cached_repr,
      )
      new_repr = None
    elif return_repr:
      representations, new_repr = self.tf_col(
          src,
          train_size=train_size_expanded,
          sample_log_weights=log_w_expanded,
          sample_valid_mask=valid_mask_expanded,
          return_inducing_repr=True,
      )
    else:
      representations = self.tf_col(
          src,
          train_size=train_size_expanded,
          sample_log_weights=log_w_expanded,
          sample_valid_mask=valid_mask_expanded,
      )
      new_repr = None

    embeddings = self.ln_w(self.out_w(representations))
    final_embeddings = embeddings.reshape((B, HC, T, self.embed_dim)).transpose(
        (0, 2, 1, 3)
    )
    if return_repr:
      return final_embeddings, typing.cast(Array, new_repr)
    return final_embeddings


@nnx.dataclass
class WeightedICLearningCache:
  layer_caches: Any
  prefill_train_size: Array
  prefill_log_weights: Optional[Array] = None
  prefill_valid_mask: Optional[Array] = None


class WeightedICLearning(nnx.Module):
  """Dataset-wise in-context learning with sample-weighted attention."""

  def __init__(
      self,
      loss: str,
      max_classes: int,
      d_model: int,
      num_blocks: int,
      nhead: int,
      dim_feedforward: int,
      activation: str = "gelu",
      zero_out_proj_init: bool = False,
      attention_impl: AttentionImplementation = AttentionImplementation.JAX,
      use_bias: bool = True,
      cache_icl_input_only: bool = False,
      *,
      rngs: Any | None = None,
      dtype: DType = jnp.bfloat16,
  ):
    super().__init__()
    self.attention_impl = attention_impl
    self.max_classes = max_classes
    self.dtype = dtype
    self.loss = loss
    self.is_classifier = self.loss == "cross_entropy"
    self.cache_icl_input_only = cache_icl_input_only

    self.tf_icl = WeightedEncoder(
        num_blocks=num_blocks,
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        activation=activation,
        use_rope=False,
        attention_impl=attention_impl,
        zero_out_proj_init=zero_out_proj_init,
        use_bias=use_bias,
        cache_icl_input_only=cache_icl_input_only,
        rngs=rngs,
        dtype=self.dtype,
    )
    self.ln = nnx.RMSNorm(d_model, rngs=rngs, dtype=self.dtype)
    if self.is_classifier:
      self.y_encoder = OneHotAndLinear(
          max_classes, d_model, rngs=rngs, dtype=self.dtype
      )
      self.decoder = MLP(
          in_dim=d_model,
          out_dim=max_classes,
          hidden_dims=(d_model * 2,),
          rngs=rngs,
          dtype=self.dtype,
      )
    else:
      self.y_encoder = MLP(
          in_dim=1,
          out_dim=d_model,
          hidden_dims=(d_model * 2,),
          rngs=rngs,
          dtype=self.dtype,
      )
      if self.loss in ("rmse", "mse"):
        out_dim = 1
      else:
        raise ValueError(f"Unsupported regression loss: {self.loss}")
      self.decoder = MLP(
          in_dim=d_model,
          out_dim=out_dim,
          hidden_dims=(d_model * 2,),
          rngs=rngs,
          dtype=self.dtype,
      )

  def _prefill_sequence_length_from_cache(self, cache: WeightedICLearningCache) -> int:
    assert cache.layer_caches is not None, "Layer caches must be non-empty."
    if self.cache_icl_input_only:
      return int(cache.layer_caches.shape[2])
    k, _ = cache.layer_caches
    return int(k.shape[2])

  def __call__(
      self,
      R: Array,
      y: Array,
      train_size: Optional[Array],
      sample_log_weights: Optional[Array] = None,
      sample_valid_mask: Optional[Array] = None,
      *,
      cache: Optional[WeightedICLearningCache] = None,
      return_cache: bool = False,
  ) -> Union[Array, Tuple[Array, WeightedICLearningCache]]:
    is_prefill = return_cache
    is_decode = cache is not None
    is_train = (not is_prefill) and (not is_decode)
    assert int(is_prefill) + int(is_decode) + int(is_train) == 1, (
        "Exactly one of is_prefill, is_decode, and is_train can be True."
        f" Got {is_prefill=}, {is_decode=}, {is_train=}."
    )

    y = y.astype(self.dtype)
    if self.is_classifier:
      y_encoded = self.y_encoder(y.astype(jnp.int32))
    else:
      y_encoded = self.y_encoder(y[..., None])

    B, sequence_length, _ = R.shape

    if is_train or is_prefill:
      assert train_size is not None
      if train_size.ndim == 2:
        train_size = jnp.squeeze(train_size, axis=-1)
      train_mask = jnp.arange(sequence_length)[None, :] < train_size[:, None]
      effective_mask = train_mask
      if sample_valid_mask is not None:
        effective_mask = effective_mask & sample_valid_mask.astype(jnp.bool_)
      full_attn_mask = effective_mask[:, None, None, :]
      full_attn_bias = (
          sample_log_weights[:, None, None, :]
          if sample_log_weights is not None
          else None
      )
      y_encoded = y_encoded * train_mask.reshape(B, sequence_length, 1)
      R = R + y_encoded
    else:
      assert is_decode
      assert cache is not None
      prefill_train_size = cache.prefill_train_size
      prefill_sequence_length = self._prefill_sequence_length_from_cache(cache)
      train_mask = (
          jnp.arange(prefill_sequence_length)[None, :] < prefill_train_size[:, None]
      )
      effective_mask = train_mask
      if cache.prefill_valid_mask is not None:
        effective_mask = effective_mask & cache.prefill_valid_mask.astype(jnp.bool_)
      full_attn_mask = effective_mask[:, None, None, :]
      full_attn_bias = (
          cache.prefill_log_weights[:, None, None, :]
          if cache.prefill_log_weights is not None
          else None
      )

    new_cache = None
    if is_train:
      result = self.tf_icl(R, attn_mask=full_attn_mask, attn_bias=full_attn_bias)
    elif is_prefill:
      result, new_layer_caches = self.tf_icl(
          R, attn_mask=full_attn_mask, attn_bias=full_attn_bias, return_kv=True
      )
      new_cache = WeightedICLearningCache(
          layer_caches=new_layer_caches,
          prefill_train_size=train_size,
          prefill_log_weights=sample_log_weights,
          prefill_valid_mask=sample_valid_mask,
      )
    else:
      assert is_decode
      assert cache is not None
      assert train_size is None
      result = self.tf_icl(
          R,
          attn_mask=full_attn_mask,
          attn_bias=full_attn_bias,
          cached_kv=cache.layer_caches,
      )

    result = self.ln(result)
    result = self.decoder(result)
    if return_cache:
      assert new_cache is not None
      return result, new_cache
    return result


class WeightedTabFM(nnx.Module):
  """TabFM architecture with explicit sample-weight attention bias.

  State-tree compatible with ``tabfm.src.jax.model.TabFM`` and Orbax checkpoints
  from ``google/tabfm-1.0.0-jax``.
  """

  def __init__(
      self,
      loss: str = "cross_entropy",
      max_classes: int = 10,
      embed_dim: int = 128,
      col_num_blocks: int = 3,
      col_nhead: int = 4,
      col_num_inds: int = 128,
      row_num_blocks: int = 3,
      row_nhead: int = 8,
      row_num_cls: int = 4,
      row_rope_base: float = 100000,
      icl_num_blocks: int = 12,
      icl_nhead: int = 4,
      col_attention_impl: AttentionImplementation = AttentionImplementation.JAX,
      row_attention_impl: AttentionImplementation = AttentionImplementation.JAX,
      icl_attention_impl: AttentionImplementation = AttentionImplementation.JAX,
      ff_factor: int = 2,
      activation: str | Callable = "gelu",
      y_embedding_scheme: YEmbeddingScheme = YEmbeddingScheme.NONE,
      y_col_embedder_encoder_nhid: int = 6,
      cache_icl_input_only: bool = False,
      zero_out_proj_init: bool = False,
      use_bias: bool = True,
      feature_group: Union[bool, str] = False,
      feature_group_size: int = 3,
      use_fourier_features: bool = True,
      fourier_features_num_frequencies: int = 32,
      fourier_features_sigma: float = 1.0,
      weight_col_attention: bool = True,
      *,
      rngs: Any,
      dtype: DType = jnp.bfloat16,
  ):
    model_dimensions.validate_positive_dimensions(
        embed_dim=embed_dim,
        max_classes=max_classes,
        col_num_blocks=col_num_blocks,
        col_nhead=col_nhead,
        col_num_inds=col_num_inds,
        row_num_blocks=row_num_blocks,
        row_nhead=row_nhead,
        row_num_cls=row_num_cls,
        icl_num_blocks=icl_num_blocks,
        icl_nhead=icl_nhead,
        ff_factor=ff_factor,
    )
    if feature_group:
      model_dimensions.validate_positive_dimensions(
          feature_group_size=feature_group_size
      )
    if use_fourier_features:
      model_dimensions.validate_positive_dimensions(
          fourier_features_num_frequencies=fourier_features_num_frequencies
      )
    super().__init__()
    self.max_classes = max_classes
    self.embed_dim = embed_dim
    self.row_num_cls = row_num_cls
    self.dtype = dtype
    self.loss = loss
    self.is_classifier = self.loss == "cross_entropy"
    self.weight_col_attention = weight_col_attention

    self.cls_tokens = nnx.Param(
        nnx.initializers.truncated_normal(stddev=0.02)(
            rngs.params(), (row_num_cls, embed_dim)
        ).astype(self.dtype)
    )

    self.cell_embedder = CellEmbedder(
        embed_dim=embed_dim,
        y_embedding_scheme=y_embedding_scheme,
        max_classes=max_classes,
        y_col_embedder_encoder_nhid=y_col_embedder_encoder_nhid,
        is_classifier=self.is_classifier,
        feature_group=feature_group,
        feature_group_size=feature_group_size,
        use_fourier_features=use_fourier_features,
        fourier_features_num_frequencies=fourier_features_num_frequencies,
        fourier_features_sigma=fourier_features_sigma,
        rngs=rngs,
        dtype=self.dtype,
    )
    self.col_embedder = WeightedColEmbedding(
        embed_dim=embed_dim,
        num_blocks=col_num_blocks,
        nhead=col_nhead,
        num_inds=col_num_inds,
        dim_feedforward=embed_dim * ff_factor,
        activation=activation,
        rngs=rngs,
        dtype=self.dtype,
        attention_impl=col_attention_impl,
        zero_out_proj_init=zero_out_proj_init,
        use_bias=use_bias,
    )
    self.col_embedder_2 = WeightedColEmbedding(
        embed_dim=embed_dim,
        num_blocks=col_num_blocks,
        nhead=col_nhead,
        num_inds=col_num_inds,
        dim_feedforward=embed_dim * ff_factor,
        activation=activation,
        rngs=rngs,
        dtype=self.dtype,
        attention_impl=col_attention_impl,
        zero_out_proj_init=zero_out_proj_init,
        use_bias=use_bias,
    )

    self.row_interactor = RowInteraction(
        embed_dim=embed_dim,
        num_blocks=row_num_blocks,
        nhead=row_nhead,
        num_cls=row_num_cls,
        rope_base=row_rope_base,
        dim_feedforward=embed_dim * ff_factor,
        activation=activation,
        attention_impl=row_attention_impl,
        rngs=rngs,
        dtype=self.dtype,
        output_full_sequence=True,
        zero_out_proj_init=zero_out_proj_init,
        use_bias=use_bias,
    )
    self.row_interactor_2 = RowInteraction(
        embed_dim=embed_dim,
        num_blocks=row_num_blocks,
        nhead=row_nhead,
        num_cls=row_num_cls,
        rope_base=row_rope_base,
        dim_feedforward=embed_dim * ff_factor,
        activation=activation,
        attention_impl=row_attention_impl,
        rngs=rngs,
        dtype=self.dtype,
        output_full_sequence=False,
        zero_out_proj_init=zero_out_proj_init,
        use_bias=use_bias,
    )

    icl_dim = embed_dim * row_num_cls
    self.icl_predictor = WeightedICLearning(
        loss=loss,
        max_classes=max_classes,
        d_model=icl_dim,
        num_blocks=icl_num_blocks,
        nhead=icl_nhead,
        dim_feedforward=icl_dim * ff_factor,
        activation=activation,
        rngs=rngs,
        dtype=self.dtype,
        zero_out_proj_init=zero_out_proj_init,
        attention_impl=icl_attention_impl,
        use_bias=use_bias,
        cache_icl_input_only=cache_icl_input_only,
    )
    self.y_embedding_scheme = y_embedding_scheme

  def __call__(
      self,
      X: Array,
      y: Array,
      train_size: Array,
      d: Optional[Array] = None,
      cat_mask: Optional[Array] = None,
      sample_log_weights: Optional[Array] = None,
      sample_valid_mask: Optional[Array] = None,
      softmax_temperature: float = 0.9,
      num_classes: Optional[int] = None,
  ) -> Array:
    del softmax_temperature
    X = jnp.nan_to_num(X, nan=-100.0).astype(self.dtype)

    if train_size.ndim == 2:
      train_size = jnp.squeeze(train_size, axis=-1)
    if d is not None and d.ndim == 2:
      d = jnp.squeeze(d, axis=-1)
    train_size = train_size.astype(jnp.int32)

    col_log_w = sample_log_weights if self.weight_col_attention else None
    col_valid = sample_valid_mask if self.weight_col_attention else None

    embeddings = self.cell_embedder(
        X, y, train_size=train_size, d=d, cat_mask=cat_mask
    )
    embeddings = self.col_embedder(
        embeddings,
        train_size=train_size,
        sample_log_weights=col_log_w,
        sample_valid_mask=col_valid,
    )

    B1, T1, _, _ = embeddings.shape
    cls_tokens_expanded = jnp.broadcast_to(
        self.cls_tokens[...], (B1, T1, self.row_num_cls, self.embed_dim)
    )
    embeddings = jnp.concatenate([cls_tokens_expanded, embeddings], axis=-2)

    embeddings = self.row_interactor(embeddings, d=d)
    embeddings = self.col_embedder_2(
        embeddings,
        train_size=train_size,
        sample_log_weights=col_log_w,
        sample_valid_mask=col_valid,
    )
    representations = self.row_interactor_2(embeddings, d=d)

    if (
        self.is_classifier
        and num_classes is not None
        and num_classes > self.icl_predictor.max_classes
    ):
      raise ValueError(
          f"Number of classes ({num_classes}) exceeds the maximum supported "
          f"({self.icl_predictor.max_classes})."
      )

    return self.icl_predictor(
        representations,
        y,
        train_size=train_size,
        sample_log_weights=sample_log_weights,
        sample_valid_mask=sample_valid_mask,
    )

  def prefill(
      self,
      X: Array,
      y: Array,
      d: Optional[Array] = None,
      cat_mask: Optional[Array] = None,
      sample_log_weights: Optional[Array] = None,
      sample_valid_mask: Optional[Array] = None,
  ) -> Tuple[Array, Dict[str, Any]]:
    X = jnp.nan_to_num(X, nan=-100.0).astype(self.dtype)
    y = y.astype(self.dtype)

    _, T, _ = X.shape
    block_size = 128
    pad_len = ((T - 1) // block_size + 1) * block_size - T
    X = jnp.pad(X, [(0, 0), (0, pad_len), (0, 0)], constant_values=-100.0)
    y = jnp.pad(y, [(0, 0), (0, pad_len)], constant_values=-100.0)

    if sample_log_weights is not None:
      sample_log_weights = jnp.pad(
          sample_log_weights, [(0, 0), (0, pad_len)], constant_values=0.0
      )
    if sample_valid_mask is not None:
      sample_valid_mask = jnp.pad(
          sample_valid_mask.astype(jnp.bool_),
          [(0, 0), (0, pad_len)],
          constant_values=False,
      )

    assert y.ndim == 2, "y should have shape (B, T)"
    is_valid = jnp.not_equal(y, -100.0)
    train_size = jnp.sum(is_valid, axis=-1, dtype=jnp.int32).astype(jnp.int32)

    col_log_w = sample_log_weights if self.weight_col_attention else None
    col_valid = sample_valid_mask if self.weight_col_attention else None

    cell_embeddings = self.cell_embedder(
        X, y, train_size=train_size, d=d, cat_mask=cat_mask
    )
    embeddings, cache_col1 = self.col_embedder(
        cell_embeddings,
        train_size=train_size,
        sample_log_weights=col_log_w,
        sample_valid_mask=col_valid,
        return_repr=True,
    )

    B1, T1, _, _ = embeddings.shape
    cls_tokens_expanded = jnp.broadcast_to(
        self.cls_tokens[...], (B1, T1, self.row_num_cls, self.embed_dim)
    )
    embeddings = jnp.concatenate([cls_tokens_expanded, embeddings], axis=-2)

    embeddings = self.row_interactor(embeddings, d=d)
    embeddings, cache_col2 = self.col_embedder_2(
        embeddings,
        train_size=train_size,
        sample_log_weights=col_log_w,
        sample_valid_mask=col_valid,
        return_repr=True,
    )
    representations = self.row_interactor_2(embeddings, d=d)

    logits_icl, cache_icl = self.icl_predictor(
        representations,
        y,
        train_size=train_size,
        sample_log_weights=sample_log_weights,
        sample_valid_mask=sample_valid_mask,
        return_cache=True,
    )

    cache = {
        "col1": cache_col1,
        "col2": cache_col2,
        "icl": cache_icl,
    }
    return logits_icl[:, :T, :], cache

  def decode(
      self,
      X: Array,
      cache: Dict[str, Any],
      d: Optional[Array] = None,
      cat_mask: Optional[Array] = None,
      softmax_temperature: float = 0.9,
      num_classes: Optional[int] = None,
  ) -> Array:
    del softmax_temperature, num_classes
    X = jnp.nan_to_num(X, nan=-100.0).astype(self.dtype)

    B, T, _ = X.shape
    block_size = 128
    pad_len = ((T - 1) // block_size + 1) * block_size - T
    X = jnp.pad(X, [(0, 0), (0, pad_len), (0, 0)], constant_values=-100.0)
    y = jnp.full((B, X.shape[1]), -100.0, dtype=self.dtype)

    cell_embeddings = self.cell_embedder(
        X, y, train_size=jnp.zeros((B,), dtype=jnp.int32), d=d, cat_mask=cat_mask
    )
    embeddings = self.col_embedder(
        cell_embeddings,
        train_size=None,
        cached_repr=cache["col1"],
    )

    B1, T1, _, _ = embeddings.shape
    cls_tokens_expanded = jnp.broadcast_to(
        self.cls_tokens[...], (B1, T1, self.row_num_cls, self.embed_dim)
    )
    embeddings = jnp.concatenate([cls_tokens_expanded, embeddings], axis=-2)

    embeddings = self.row_interactor(embeddings, d=d)
    embeddings = self.col_embedder_2(
        embeddings,
        train_size=None,
        cached_repr=cache["col2"],
    )
    representations = self.row_interactor_2(embeddings, d=d)

    out = self.icl_predictor(
        representations,
        y,
        train_size=None,
        cache=cache["icl"],
    )
    return out[:, :T, ...]
