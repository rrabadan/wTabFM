"""Tests for non-negative sample weight processing."""

import numpy as np
import pytest

from wtabfm.weights import (
    effective_weights_from_log,
    process_weights,
    process_weights_batch,
)


def test_equal_weights_give_zero_log_bias():
  lw, vm = process_weights(np.ones(8))
  np.testing.assert_allclose(lw, np.zeros(8), atol=1e-6)
  assert np.all(vm)


def test_scale_invariance():
  w = np.array([0.2, 1.0, 3.5, 10.0, 0.0, 2.0])
  lw1, vm1 = process_weights(w, weight_quantile=None)
  lw2, vm2 = process_weights(w * 123.45, weight_quantile=None)
  np.testing.assert_allclose(lw1, lw2, atol=1e-6)
  np.testing.assert_array_equal(vm1, vm2)


def test_zero_weight_masking_keeps_finite_log_w():
  w = np.array([0.0, 1.0, 0.0, 4.0, 2.0])
  lw, vm = process_weights(w, weight_quantile=None)
  assert np.all(np.isfinite(lw))
  assert vm.tolist() == [False, True, False, True, True]
  assert lw[0] == 0.0
  assert lw[2] == 0.0
  eff = effective_weights_from_log(lw, vm)
  assert eff[0] == 0.0
  assert eff[2] == 0.0
  np.testing.assert_allclose(np.mean(eff), 1.0, atol=1e-6)
  np.testing.assert_allclose(eff[3] / eff[1], 4.0, atol=1e-5)


def test_quantile_cap_when_quantile_is_zero():
  w = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 10.0])
  lw, vm = process_weights(w, weight_quantile=0.5)
  assert np.all(np.isfinite(lw))
  assert vm.sum() == 2
  # Cap falls back to min positive (2.0), so both positive entries equalize.
  np.testing.assert_allclose(lw[5], lw[6], atol=1e-6)


def test_quantile_cap_clips_tail():
  w = np.array([1.0, 1.0, 1.0, 1.0, 100.0])
  lw_cap, _ = process_weights(w, weight_quantile=0.8)
  lw_raw, _ = process_weights(w, weight_quantile=None)
  assert lw_cap[4] < lw_raw[4]


def test_batch_processing_padding():
  w = np.array([[1.0, 2.0, 0.0, 99.0], [3.0, 3.0, 3.0, 3.0]])
  lengths = np.array([3, 4])
  lw, vm = process_weights_batch(w, lengths=lengths, weight_quantile=None)
  assert lw.shape == (2, 4)
  assert vm.tolist() == [[True, True, False, False], [True, True, True, True]]
  assert lw[0, 3] == 0.0


@pytest.mark.parametrize(
    "bad",
    [
        np.array([]),
        np.array([-1.0, 1.0]),
        np.array([0.0, 0.0]),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.ones((2, 2)),
    ],
)
def test_invalid_weights_rejected(bad):
  with pytest.raises(ValueError):
    process_weights(bad)
