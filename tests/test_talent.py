"""Offline unit tests for the TALENT/OpenML-CC18 missing-data benchmark."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from tabfm.src.jax.model import AttentionImplementation, YEmbeddingScheme
from wtabfm.benchmarks.talent import (
    build_missing_data_tasks_for_dataset,
    build_talent_suite,
    evaluate_talent_benchmark,
    format_talent_table,
    load_sklearn_builtin_datasets,
)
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


@pytest.mark.parametrize("weight_mode", ["estimated", "oracle"])
def test_build_missing_data_tasks_builtin(weight_mode):
  datasets = load_sklearn_builtin_datasets()[:2]
  for name, X_df, y in datasets:
    out = build_missing_data_tasks_for_dataset(
        name,
        X_df,
        y,
        n_folds=3,
        max_train_rows=200,
        weight_mode=weight_mode,
        slope_scale=2.0,
        seed=42,
    )
    assert set(out.keys()) == {"X+Y", "Y-only", "X-only", "MCAR"}
    for mech, entries in out.items():
      assert len(entries) == 3
      for ds_name, task in entries:
        assert ds_name == name
        assert task.mechanism == mech
        assert task.weight_source == weight_mode
        assert len(np.unique(task.y_ctx)) >= 2
        assert np.all(np.isfinite(task.w_ctx)) and np.all(task.w_ctx > 0)
        assert np.all(task.w_qry == 1.0)
        assert len(task.X_qry) == len(task.y_qry)


def test_evaluate_talent_benchmark_end_to_end():
  datasets = load_sklearn_builtin_datasets()
  suite = build_talent_suite(datasets, n_folds=2, max_train_rows=150, weight_mode="estimated", seed=7)
  report = evaluate_talent_benchmark(
      suite,
      pretrained_model=_tiny_model(0),
      finetuned_model=_tiny_model(1),
      weight_quantile=0.8,
      pad_multiple=64,
      include_baselines=True,
  )
  assert "finetuned_weights_on" in report
  assert "hgb_unweighted" in report
  assert report["finetuned_weights_on"]["X+Y"]["n_datasets"] == 3
  table = format_talent_table(report)
  assert "finetuned_weights_on" in table
  assert "delta (ft_on - ft_off)" in table
