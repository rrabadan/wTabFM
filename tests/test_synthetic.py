"""Tests for synthetic weighted classification task generator."""

import numpy as np
import pytest

from wtabfm.data.synthetic import (
    SyntheticTaskConfig,
    collate_tasks,
    generate_eval_suite,
    generate_task,
)


@pytest.mark.parametrize("mechanism", ["X+Y", "Y-only", "X-only", "MCAR"])
@pytest.mark.parametrize("wsrc", ["oracle", "perturbed", "estimated"])
def test_generate_task_mechanisms_and_weight_sources(mechanism, wsrc):
  cfg = SyntheticTaskConfig(
      min_rows=80,
      max_rows=160,
      min_features=4,
      max_features=8,
      max_classes=4,
      include_oracle_eval=True,
      oracle_eval_size=64,
  )
  rng = np.random.default_rng(42)
  task = generate_task(rng, cfg, mechanism=mechanism, weight_source=wsrc)

  assert task.mechanism == mechanism
  assert task.n_classes >= 2
  assert len(task.X_ctx) == len(task.y_ctx) == len(task.w_ctx)
  assert len(task.X_qry) == len(task.y_qry) == len(task.w_qry)
  assert np.all(np.isfinite(task.w_ctx)) and np.all(task.w_ctx >= 0)
  assert np.all(np.isfinite(task.w_qry)) and np.all(task.w_qry >= 0)
  assert np.any(task.w_ctx > 0)
  assert np.any(task.w_qry > 0)
  if task.X_oracle is not None:
    assert len(task.X_oracle) == len(task.y_oracle)
    assert np.all((task.y_oracle >= 0) & (task.y_oracle < task.n_classes))


def test_hep_weight_mix_and_collation_static_shapes():
  cfg = SyntheticTaskConfig(
      min_rows=64,
      max_rows=120,
      min_features=4,
      max_features=8,
      hep_weight_mix=1.0,
      hep_zero_weight_prob=0.1,
      include_oracle_eval=True,
      oracle_eval_size=64,
  )
  rng = np.random.default_rng(7)
  tasks = [generate_task(rng, cfg) for _ in range(4)]
  assert all(t.mechanism == "HEP" and t.n_classes == 2 for t in tasks)
  assert any(np.any(t.w_ctx == 0.0) for t in tasks)

  batch = collate_tasks(tasks, max_rows=128, max_features=8, pad_multiple=64)
  assert batch["X"].shape == (4, 128, 8)
  assert batch["y"].shape == (4, 128)
  assert batch["ctx_log_weights"].shape == (4, 128)
  assert batch["ctx_valid_mask"].shape == (4, 128)
  assert batch["qry_weights"].shape == (4, 128)
  assert batch["qry_mask"].shape == (4, 128)
  assert np.all(np.isfinite(batch["X"]))
  assert np.all(np.isfinite(batch["ctx_log_weights"]))


def test_eval_suite_structure():
  cfg = SyntheticTaskConfig(min_rows=48, max_rows=96, min_features=4, max_features=6, max_classes=3, include_oracle_eval=True, oracle_eval_size=48)
  suite = generate_eval_suite(num_tasks_per_mechanism=2, seed=1, config=cfg)
  assert set(suite.keys()) == {"X+Y", "Y-only", "X-only", "MCAR"}
  assert all(len(v) == 2 for v in suite.values())
