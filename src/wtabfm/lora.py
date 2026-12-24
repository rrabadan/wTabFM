"""Minimal NNX LoRA wrapper supporting vmapped/scanned TabFM ICL blocks."""

from __future__ import annotations

from typing import Sequence, Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from wtabfm.model import WeightedTabFM


class LoRAParam(nnx.Param):
  """Marker parameter type so optimizers can cleanly select LoRA weights."""


class FrozenParam(nnx.Variable):
  """Marker variable type for frozen base weights wrapped by ``LoRALinear``."""


class LoRALinear(nnx.Module):
  """Low-rank adapter wrapping an existing ``nnx.Linear``.

  Handles both unbatched 2-D kernels ``(in_dim, out_dim)`` and vmapped 3-D
  kernels ``(num_blocks, in_dim, out_dim)`` used inside ``WeightedEncoder.blocks``,
  so ``@nnx.scan(in_axes=(0, nnx.Carry))`` slices axis 0 seamlessly.
  """

  def __init__(
      self,
      base_linear: nnx.Linear,
      rank: int = 16,
      alpha: float = 32.0,
      *,
      rngs: nnx.Rngs,
  ):
    if rank <= 0:
      raise ValueError(f"rank must be positive, got {rank}.")
    self.base = base_linear
    kernel_val = base_linear.kernel[...]
    self.in_features = int(kernel_val.shape[-2])
    self.out_features = int(kernel_val.shape[-1])
    self.rank = int(rank)
    self.scaling = float(alpha) / float(rank)
    self.dtype = kernel_val.dtype

    # Move base parameters to FrozenParam so default nnx.Param filters skip them.
    base_linear.kernel = FrozenParam(kernel_val)
    if base_linear.bias is not None:
      base_linear.bias = FrozenParam(base_linear.bias[...])

    if kernel_val.ndim == 2:
      a_shape = (self.in_features, self.rank)
      b_shape = (self.rank, self.out_features)
    elif kernel_val.ndim == 3:
      num_blocks = int(kernel_val.shape[0])
      a_shape = (num_blocks, self.in_features, self.rank)
      b_shape = (num_blocks, self.rank, self.out_features)
    else:
      raise ValueError(
          f"Unsupported kernel rank {kernel_val.ndim} for LoRALinear; expected 2 or 3."
      )

    std = 0.02 / jnp.sqrt(float(self.in_features))
    lora_a_init = (
        jax.random.normal(rngs.params(), a_shape, dtype=jnp.float32) * std
    ).astype(self.dtype)
    lora_b_init = jnp.zeros(b_shape, dtype=self.dtype)

    self.lora_a = LoRAParam(lora_a_init)
    self.lora_b = LoRAParam(lora_b_init)

  def __call__(self, inputs: jax.Array) -> jax.Array:
    out = self.base(inputs)
    delta = (inputs @ self.lora_a[...]) @ self.lora_b[...]
    return out + delta * jnp.asarray(self.scaling, dtype=out.dtype)


def apply_lora_to_icl(
    model: WeightedTabFM,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
    train_col_embedders: bool = True,
    train_decoder: bool = True,
    rngs: nnx.Rngs | None = None,
) -> Tuple[WeightedTabFM, nnx.filterlib.Filter]:
  """Wrap target linear projections in ``model.icl_predictor.tf_icl.blocks`` with LoRA.

  Returns ``(model, trainable_filter)`` where ``trainable_filter`` matches:
  - all ``LoRAParam`` weights,
  - optionally ``col_embedder`` and ``col_embedder_2`` parameters, and
  - optionally ``icl_predictor.decoder`` parameters.
  """
  if rngs is None:
    rngs = nnx.Rngs(0)

  blocks = model.icl_predictor.tf_icl.blocks
  target_set = set(target_modules)
  for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
    if name in target_set:
      orig = getattr(blocks.attn, name)
      if not isinstance(orig, LoRALinear):
        setattr(blocks.attn, name, LoRALinear(orig, rank=rank, alpha=alpha, rngs=rngs))
  for name in ("linear1_gate", "linear1", "linear2"):
    if name in target_set and hasattr(blocks, name):
      orig = getattr(blocks, name)
      if not isinstance(orig, LoRALinear):
        setattr(blocks, name, LoRALinear(orig, rank=rank, alpha=alpha, rngs=rngs))

  def _is_trainable(path, variable) -> bool:
    if isinstance(variable, LoRAParam):
      return True
    if not isinstance(variable, nnx.Param):
      return False
    if not path:
      return False
    top = path[0]
    if train_col_embedders and top in ("col_embedder", "col_embedder_2"):
      return True
    if train_decoder and len(path) >= 2 and path[0] == "icl_predictor" and path[1] == "decoder":
      return True
    return False

  return model, _is_trainable
