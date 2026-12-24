"""Unit tests for WeightedTabFM architecture, backends, caching, and gradients."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from tabfm.src.jax.model import AttentionImplementation, TabFM, YEmbeddingScheme
from tabfm.src.jax.tabfm_v1_0_0 import ClassificationConfig
from wtabfm.model import WeightedTabFM
from wtabfm.weights import process_weights


def _tiny_kwargs(
    *,
    col_impl=AttentionImplementation.JAX,
    row_impl=AttentionImplementation.JAX,
    icl_impl=AttentionImplementation.JAX,
    weight_col_attention=True,
    dtype=jnp.float32,
):
  return dict(
      loss="cross_entropy",
      max_classes=6,
      embed_dim=16,
      col_num_blocks=1,
      col_nhead=2,
      col_num_inds=8,
      row_num_blocks=1,
      row_nhead=2,
      row_num_cls=2,
      icl_num_blocks=2,
      icl_nhead=2,
      ff_factor=2,
      activation="swiglu",
      feature_group=True,
      feature_group_size=3,
      use_fourier_features=True,
      y_embedding_scheme=YEmbeddingScheme.ADD_Y_TO_X_POST_EMBEDDING,
      use_bias=False,
      col_attention_impl=col_impl,
      row_attention_impl=row_impl,
      icl_attention_impl=icl_impl,
      weight_col_attention=weight_col_attention,
      dtype=dtype,
  )


def _sync_state_from(dst, src):
  nnx.update(dst, nnx.state(src))
  return dst


def _sample_inputs(seed=0, B=1, n_train=10, n_test=4, H=4, K=3):
  rng = np.random.default_rng(seed)
  T = n_train + n_test
  X = rng.normal(size=(B, T, H)).astype(np.float32)
  y = np.full((B, T), -100.0, dtype=np.float32)
  y[:, :n_train] = rng.integers(0, K, size=(B, n_train)).astype(np.float32)
  train_size = np.full((B,), n_train, dtype=np.int32)
  d = np.full((B,), H, dtype=np.int32)
  return X, y, train_size, d


def test_full_classification_config_state_tree_parity():
  cfg = ClassificationConfig().to_dict()
  cfg["col_attention_impl"] = AttentionImplementation.FLASH
  cfg["row_attention_impl"] = AttentionImplementation.JAX
  cfg["icl_attention_impl"] = AttentionImplementation.FLASH

  ref_state = nnx.state(nnx.eval_shape(lambda: TabFM(rngs=nnx.Rngs(0), dtype=jnp.bfloat16, **cfg)))
  w_state = nnx.state(
      nnx.eval_shape(
          lambda: WeightedTabFM(
              rngs=nnx.Rngs(0), dtype=jnp.bfloat16, weight_col_attention=True, **cfg
          )
      )
  )
  ref_flat = dict(nnx.to_flat_state(ref_state))
  w_flat = dict(nnx.to_flat_state(w_state))
  assert set(ref_flat.keys()) == set(w_flat.keys())
  for k in ref_flat:
    assert ref_flat[k].shape == w_flat[k].shape
    assert ref_flat[k].dtype == w_flat[k].dtype


def test_unweighted_identity_matches_upstream_tabfm():
  kw = _tiny_kwargs()
  ref = TabFM(rngs=nnx.Rngs(7), **{k: v for k, v in kw.items() if k != "weight_col_attention"})
  mod = WeightedTabFM(rngs=nnx.Rngs(7), **kw)
  _sync_state_from(mod, ref)

  X, y, ts, d = _sample_inputs(seed=1, B=2, n_train=8, n_test=4, H=4)
  out_ref = ref(X, y, train_size=ts, d=d)
  out_none = mod(X, y, train_size=ts, d=d, sample_log_weights=None, sample_valid_mask=None)
  lw_zero = jnp.zeros((2, 12), dtype=jnp.float32)
  vm_true = jnp.ones((2, 12), dtype=jnp.bool_)
  out_ones = mod(X, y, train_size=ts, d=d, sample_log_weights=lw_zero, sample_valid_mask=vm_true)

  np.testing.assert_allclose(np.asarray(out_none), np.asarray(out_ref), atol=1e-5)
  np.testing.assert_allclose(np.asarray(out_ones), np.asarray(out_ref), atol=1e-5)


def test_scale_invariance():
  mod = WeightedTabFM(rngs=nnx.Rngs(3), **_tiny_kwargs())
  X, y, ts, d = _sample_inputs(seed=2, B=1, n_train=10, n_test=3, H=4)
  w = np.array([0.5, 1.0, 2.0, 4.0, 0.2, 3.0, 1.5, 0.8, 2.5, 1.2], dtype=np.float64)
  lw1, vm1 = process_weights(w, weight_quantile=None)
  lw2, vm2 = process_weights(w * 500.0, weight_quantile=None)

  def _pad(lw, vm):
    lp = np.zeros((1, 13), dtype=np.float32)
    vp = np.zeros((1, 13), dtype=np.bool_)
    lp[0, :10] = lw
    vp[0, :10] = vm
    return jnp.asarray(lp), jnp.asarray(vp)

  o1 = mod(X, y, train_size=ts, d=d, sample_log_weights=_pad(lw1, vm1)[0], sample_valid_mask=_pad(lw1, vm1)[1])
  o2 = mod(X, y, train_size=ts, d=d, sample_log_weights=_pad(lw2, vm2)[0], sample_valid_mask=_pad(lw2, vm2)[1])
  np.testing.assert_allclose(np.asarray(o1[:, 10:]), np.asarray(o2[:, 10:]), atol=1e-5)


def test_zero_weight_row_deletion_equivalence_and_finite_grads():
  mod = WeightedTabFM(rngs=nnx.Rngs(5), **_tiny_kwargs())
  X, y, ts, d = _sample_inputs(seed=4, B=1, n_train=10, n_test=4, H=4)

  # Zero out training rows 2 and 7.
  keep_train = [i for i in range(10) if i not in (2, 7)]
  w = np.ones(10, dtype=np.float64)
  w[[2, 7]] = 0.0
  lw, vm = process_weights(w, weight_quantile=None)

  lp = np.zeros((1, 14), dtype=np.float32)
  vp = np.zeros((1, 14), dtype=np.bool_)
  lp[0, :10] = lw
  vp[0, :10] = vm
  out_zero = mod(X, y, train_size=ts, d=d, sample_log_weights=jnp.asarray(lp), sample_valid_mask=jnp.asarray(vp))

  # Physically delete rows 2 and 7.
  idx_del = keep_train + [10, 11, 12, 13]
  X_del = X[:, idx_del, :]
  y_del = y[:, idx_del]
  ts_del = np.array([len(keep_train)], dtype=np.int32)
  out_del = mod(X_del, y_del, train_size=ts_del, d=d)

  np.testing.assert_allclose(
      np.asarray(out_zero[:, 10:]),
      np.asarray(out_del[:, len(keep_train):]),
      atol=1e-4,
  )

  # Check gradients wrt all parameters are finite (no NaN from 0 * -inf).
  graphdef, params, rest = nnx.split(mod, nnx.Param, ...)

  def loss_fn(p):
    m = nnx.merge(graphdef, p, rest)
    logits = m(
        jnp.asarray(X),
        jnp.asarray(y),
        train_size=jnp.asarray(ts),
        d=jnp.asarray(d),
        sample_log_weights=jnp.asarray(lp),
        sample_valid_mask=jnp.asarray(vp),
    )
    return jnp.mean(logits[:, 10:] ** 2)

  grads = jax.grad(loss_fn)(params)
  for leaf in jax.tree.leaves(grads):
    assert bool(jnp.all(jnp.isfinite(leaf))), "Found non-finite gradient!"


def test_jax_vs_flash_backend_parity():
  m_jax = WeightedTabFM(rngs=nnx.Rngs(9), **_tiny_kwargs(col_impl=AttentionImplementation.JAX, icl_impl=AttentionImplementation.JAX))
  m_flash = WeightedTabFM(rngs=nnx.Rngs(9), **_tiny_kwargs(col_impl=AttentionImplementation.FLASH, icl_impl=AttentionImplementation.FLASH))
  _sync_state_from(m_flash, m_jax)

  X, y, ts, d = _sample_inputs(seed=8, B=1, n_train=10, n_test=4, H=4)
  w = np.array([0.0, 0.5, 2.0, 8.0, 1.0, 0.0, 3.0, 0.2, 4.0, 1.5], dtype=np.float64)
  lw, vm = process_weights(w, weight_quantile=None)
  lp = np.zeros((1, 14), dtype=np.float32)
  vp = np.zeros((1, 14), dtype=np.bool_)
  lp[0, :10] = lw
  vp[0, :10] = vm

  o_jax = m_jax(X, y, train_size=ts, d=d, sample_log_weights=jnp.asarray(lp), sample_valid_mask=jnp.asarray(vp))
  o_flash = m_flash(X, y, train_size=ts, d=d, sample_log_weights=jnp.asarray(lp), sample_valid_mask=jnp.asarray(vp))
  np.testing.assert_allclose(np.asarray(o_jax[:, 10:]), np.asarray(o_flash[:, 10:]), atol=1e-4)


def test_prefill_decode_parity_with_weights():
  mod = WeightedTabFM(rngs=nnx.Rngs(11), **_tiny_kwargs())
  X, y, ts, d = _sample_inputs(seed=10, B=1, n_train=10, n_test=4, H=4)
  w = np.array([0.5, 0.0, 3.0, 1.0, 5.0, 0.2, 2.0, 1.0, 0.0, 4.0], dtype=np.float64)
  lw, vm = process_weights(w, weight_quantile=None)

  lp = np.zeros((1, 14), dtype=np.float32)
  vp = np.zeros((1, 14), dtype=np.bool_)
  lp[0, :10] = lw
  vp[0, :10] = vm
  full_out = mod(X, y, train_size=ts, d=d, sample_log_weights=jnp.asarray(lp), sample_valid_mask=jnp.asarray(vp))

  _, cache = mod.prefill(
      X[:, :10, :],
      y[:, :10],
      d=d,
      sample_log_weights=jnp.asarray(lw[None, :]),
      sample_valid_mask=jnp.asarray(vm[None, :]),
  )
  dec_out = mod.decode(X[:, 10:, :], cache, d=d)
  np.testing.assert_allclose(np.asarray(dec_out), np.asarray(full_out[:, 10:]), atol=1e-4)


def test_weight_col_attention_toggle():
  m_on = WeightedTabFM(rngs=nnx.Rngs(13), **_tiny_kwargs(weight_col_attention=True))
  m_off = WeightedTabFM(rngs=nnx.Rngs(13), **_tiny_kwargs(weight_col_attention=False))
  _sync_state_from(m_off, m_on)

  X, y, ts, d = _sample_inputs(seed=12, B=1, n_train=10, n_test=4, H=4)
  w = np.array([0.1, 0.1, 0.1, 10.0, 10.0, 0.2, 5.0, 0.1, 8.0, 0.3], dtype=np.float64)
  lw, vm = process_weights(w, weight_quantile=None)
  lp = np.zeros((1, 14), dtype=np.float32)
  vp = np.zeros((1, 14), dtype=np.bool_)
  lp[0, :10] = lw
  vp[0, :10] = vm

  o_on = m_on(X, y, train_size=ts, d=d, sample_log_weights=jnp.asarray(lp), sample_valid_mask=jnp.asarray(vp))
  o_off = m_off(X, y, train_size=ts, d=d, sample_log_weights=jnp.asarray(lp), sample_valid_mask=jnp.asarray(vp))
  assert not np.allclose(np.asarray(o_on[:, 10:]), np.asarray(o_off[:, 10:]), atol=1e-5)
