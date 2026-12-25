"""Offline unit tests for the HiggsML HEP classification benchmark."""

import jax.numpy as jnp
import numpy as np
from flax import nnx

from tabfm.src.jax.model import AttentionImplementation, YEmbeddingScheme
from wtabfm.benchmarks.hep_higgs import (
    ATLAS_TOTAL_BKG_WEIGHT,
    ATLAS_TOTAL_SIGNAL_WEIGHT,
    class_balanced_weights,
    evaluate_hep_predictions,
    evaluate_higgs_benchmark,
    find_best_ams_threshold,
    format_higgs_table,
    make_synthetic_higgs_dataset,
    rescale_to_atlas_luminosity,
    sample_higgs_contexts,
)
from wtabfm.eval import ams_score
from wtabfm.model import WeightedTabFM


def _tiny_model(seed: int = 0) -> WeightedTabFM:
  return WeightedTabFM(
      loss="cross_entropy",
      max_classes=10,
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
      rngs=nnx.Rngs(seed),
      dtype=jnp.float32,
  )


def test_rescale_and_class_balanced_weights():
  y = np.array([0, 0, 0, 1, 1], dtype=np.int32)
  w = np.array([1.0, 2.0, 7.0, 0.5, 1.5], dtype=np.float64)

  w_atlas = rescale_to_atlas_luminosity(y, w)
  assert np.isclose(np.sum(w_atlas[y == 1]), ATLAS_TOTAL_SIGNAL_WEIGHT)
  assert np.isclose(np.sum(w_atlas[y == 0]), ATLAS_TOTAL_BKG_WEIGHT)
  np.testing.assert_allclose(w_atlas[y == 0] / w_atlas[y == 0][0], np.array([1.0, 2.0, 7.0]))
  np.testing.assert_allclose(w_atlas[y == 1] / w_atlas[y == 1][0], np.array([1.0, 3.0]))

  w_bal = class_balanced_weights(y, w)
  assert np.isclose(np.sum(w_bal[y == 0]), 2.5)
  assert np.isclose(np.sum(w_bal[y == 1]), 2.5)
  np.testing.assert_allclose(w_bal[y == 0] / w_bal[y == 0][0], np.array([1.0, 2.0, 7.0]))
  np.testing.assert_allclose(w_bal[y == 1] / w_bal[y == 1][0], np.array([1.0, 3.0]))


def test_find_best_ams_threshold_and_metrics():
  y = np.array([0, 0, 1, 1, 0, 1], dtype=np.int32)
  # Include tied scores to verify runs of equal scores aren't split,
  # and a high-scoring background event so bkg_rej_50 is finite.
  scores = np.array([0.1, 0.4, 0.4, 0.8, 0.85, 0.9], dtype=np.float64)
  w = np.array([10.0, 20.0, 5.0, 3.0, 15.0, 4.0], dtype=np.float64)

  tau, best_ams = find_best_ams_threshold(y, scores, w, b_reg=10.0)
  sel = scores >= tau
  manual = ams_score(float(np.sum(w[sel & (y == 1)])), float(np.sum(w[sel & (y == 0)])), b_reg=10.0)
  assert np.isclose(best_ams, manual)

  # Brute-force check over all unique thresholds.
  brute = max(
      ams_score(
          float(np.sum(w[(scores >= t) & (y == 1)])),
          float(np.sum(w[(scores >= t) & (y == 0)])),
          b_reg=10.0,
      )
      for t in np.unique(scores)
  )
  assert np.isclose(best_ams, brute)

  p_val = np.stack([1.0 - scores, scores], axis=-1)
  metrics = evaluate_hep_predictions(
      y, p_val, w, y, p_val, w, regime="class_balanced_phys", b_reg=10.0
  )
  assert set(metrics.keys()) == {
      "ams_val_thresh",
      "ams_oracle",
      "roc_auc",
      "bkg_rej_50",
      "log_loss",
  }
  assert np.isclose(metrics["ams_val_thresh"], metrics["ams_oracle"])
  assert all(np.isfinite(v) for v in metrics.values())


def test_synthetic_higgs_and_contexts():
  split = make_synthetic_higgs_dataset(n_train=400, n_val=200, n_test=300, n_features=30, seed=123)
  assert split.X_train.shape == (400, 30)
  assert split.X_val.shape == (200, 30)
  assert split.X_test.shape == (300, 30)
  assert len(split.feature_names) == 30
  assert np.isnan(split.X_train).any()
  assert not np.any(np.isclose(split.X_train[np.isfinite(split.X_train)], -999.0))
  assert np.isclose(np.sum(split.w_val[split.y_val == 1]), ATLAS_TOTAL_SIGNAL_WEIGHT)
  assert np.isclose(np.sum(split.w_test[split.y_test == 0]), ATLAS_TOTAL_BKG_WEIGHT)

  contexts = sample_higgs_contexts(split, context_size=128, n_repeats=3, seed=7)
  assert len(contexts) == 3
  for X_c, y_c, w_c in contexts:
    assert X_c.shape == (128, 30)
    assert y_c.shape == (128,)
    assert w_c.shape == (128,)
    assert len(np.unique(y_c)) == 2
    assert np.all(np.isfinite(w_c)) and np.all(w_c > 0.0)


def test_evaluate_higgs_benchmark_end_to_end():
  split = make_synthetic_higgs_dataset(n_train=256, n_val=120, n_test=160, n_features=30, seed=5)
  contexts = sample_higgs_contexts(split, context_size=64, n_repeats=2, seed=5)
  report = evaluate_higgs_benchmark(
      split,
      contexts,
      pretrained_model=_tiny_model(0),
      finetuned_model=_tiny_model(1),
      regimes=("class_balanced_phys", "raw_phys"),
      weight_quantile=None,
      pad_multiple=64,
      query_chunk_size=64,
      include_baselines=True,
  )
  assert set(report.keys()) == {"class_balanced_phys", "raw_phys"}
  for regime in ("class_balanced_phys", "raw_phys"):
    methods = report[regime]
    for key in (
        "pretrained_weights_off",
        "pretrained_weights_on",
        "finetuned_weights_off",
        "finetuned_weights_on",
        "logistic_unweighted",
        "logistic_weighted",
        "hgb_unweighted",
        "hgb_weighted",
    ):
      assert key in methods
      assert methods[key]["n_repeats"] == 2
      assert np.isfinite(methods[key]["roc_auc_mean"])

  table = format_higgs_table(report)
  assert "### Regime: class_balanced_phys" in table
  assert "### Regime: raw_phys" in table
  assert "delta (ft_on - ft_off)" in table
  assert "delta (ft_on - pt_off)" in table
