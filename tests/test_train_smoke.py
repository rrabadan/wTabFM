"""End-to-end CPU smoke tests for full FT, LoRA FT, checkpointing, and estimator API."""

import jax.numpy as jnp
import numpy as np
from flax import nnx

from tabfm.src.jax.model import AttentionImplementation, YEmbeddingScheme
from wtabfm.checkpoint import load_checkpoint
from wtabfm.data.synthetic import SyntheticTaskConfig, generate_task
from wtabfm.estimators import WeightedTabFMClassifier
from wtabfm.model import WeightedTabFM
from wtabfm.train import TrainConfig, train


def _tiny_model(seed=0):
  return WeightedTabFM(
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
      col_attention_impl=AttentionImplementation.JAX,
      row_attention_impl=AttentionImplementation.JAX,
      icl_attention_impl=AttentionImplementation.JAX,
      weight_col_attention=True,
      rngs=nnx.Rngs(seed),
      dtype=jnp.float32,
  )


def test_full_finetune_smoke_and_checkpoint_roundtrip(tmp_path):
  cfg_data = SyntheticTaskConfig(
      min_rows=48,
      max_rows=48,
      min_features=4,
      max_features=4,
      max_classes=2,
  )
  fixed_task = generate_task(np.random.default_rng(123), cfg_data, mechanism="Y-only", weight_source="oracle")

  model = _tiny_model(seed=0)
  ckpt_dir = tmp_path / "full_ckpt"
  train_cfg = TrainConfig(
      mode="full",
      num_steps=6,
      effective_batch_size=2,
      micro_batch_size=1,
      learning_rate=5e-3,
      warmup_steps=0,
      compute_dtype="float32",
      mu_dtype="float32",
      min_rows=48,
      max_rows=64,
      min_features=4,
      max_features=4,
      max_classes=2,
      pad_multiple=64,
      log_every=10,
      val_every=0,
      save_dir=str(ckpt_dir),
      seed=0,
  )
  trained, history = train(model, train_cfg, task_fn=lambda _: fixed_task)
  assert len(history) == 6
  assert all(np.isfinite(h["loss"]) for h in history)
  # On a single fixed task, loss should decrease cleanly.
  assert history[-1]["loss"] < history[0]["loss"]

  # Verify Orbax checkpoint reload matches predictions.
  reloaded = _tiny_model(seed=99)
  load_checkpoint(reloaded, ckpt_dir)

  clf_a = WeightedTabFMClassifier(trained, pad_multiple=64).fit(
      fixed_task.X_ctx, fixed_task.y_ctx, sample_weight=fixed_task.w_ctx
  )
  clf_b = WeightedTabFMClassifier(reloaded, pad_multiple=64).fit(
      fixed_task.X_ctx, fixed_task.y_ctx, sample_weight=fixed_task.w_ctx
  )
  pa = clf_a.predict_proba(fixed_task.X_qry)
  pb = clf_b.predict_proba(fixed_task.X_qry)
  np.testing.assert_allclose(pa, pb, atol=1e-5)
  np.testing.assert_allclose(pa.sum(axis=-1), np.ones(len(pa)), atol=1e-5)


def test_lora_finetune_freezes_base_icl_and_updates_adapters():
  model = _tiny_model(seed=1)
  orig_q_kernel = np.array(model.icl_predictor.tf_icl.blocks.attn.q_proj.kernel[...], copy=True)

  cfg_data = SyntheticTaskConfig(min_rows=48, max_rows=48, min_features=4, max_features=4, max_classes=2)
  fixed_task = generate_task(np.random.default_rng(7), cfg_data, mechanism="X+Y", weight_source="oracle")

  train_cfg = TrainConfig(
      mode="lora",
      num_steps=4,
      effective_batch_size=2,
      micro_batch_size=2,
      learning_rate=5e-3,
      warmup_steps=0,
      compute_dtype="float32",
      mu_dtype="float32",
      min_rows=48,
      max_rows=64,
      min_features=4,
      max_features=4,
      max_classes=2,
      pad_multiple=64,
      lora_rank=4,
      lora_alpha=8.0,
      log_every=10,
      val_every=0,
      seed=1,
  )
  trained, history = train(model, train_cfg, task_fn=lambda _: fixed_task)
  assert all(np.isfinite(h["loss"]) for h in history)
  assert history[-1]["n_trainable"] < history[-1]["n_frozen"]

  # Base ICL q_proj kernel must stay frozen.
  new_q_kernel = np.array(trained.icl_predictor.tf_icl.blocks.attn.q_proj.base.kernel[...])
  np.testing.assert_array_equal(orig_q_kernel, new_q_kernel)

  # LoRA B matrix should have moved away from its zero init.
  lora_b = np.array(trained.icl_predictor.tf_icl.blocks.attn.q_proj.lora_b[...])
  assert np.any(np.abs(lora_b) > 0.0)


def test_classifier_api_handles_zero_weights_and_unweighted():
  model = _tiny_model(seed=2)
  rng = np.random.default_rng(3)
  X_tr = rng.normal(size=(20, 4)).astype(np.float32)
  y_tr = rng.integers(0, 2, size=20)
  w_tr = rng.uniform(0.1, 5.0, size=20)
  w_tr[:3] = 0.0
  X_te = rng.normal(size=(7, 4)).astype(np.float32)

  clf_w = WeightedTabFMClassifier(model, pad_multiple=64).fit(X_tr, y_tr, sample_weight=w_tr)
  pw = clf_w.predict_proba(X_te)
  preds = clf_w.predict(X_te)
  assert pw.shape == (7, 2)
  assert preds.shape == (7,)
  assert np.all(np.isfinite(pw))
  np.testing.assert_allclose(pw.sum(axis=-1), np.ones(7), atol=1e-5)

  clf_u = WeightedTabFMClassifier(model, use_weights=False, pad_multiple=64).fit(X_tr, y_tr, sample_weight=w_tr)
  pu = clf_u.predict_proba(X_te)
  assert not np.allclose(pw, pu, atol=1e-5)
