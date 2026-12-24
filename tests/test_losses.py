"""Tests for normalized weighted cross-entropy loss."""

import jax
import jax.numpy as jnp
import numpy as np

from wtabfm.losses import (
    normalized_weighted_cross_entropy,
    normalized_weighted_cross_entropy_with_metrics,
)


def test_matches_manual_formula_and_is_scale_invariant():
  logits = jnp.array([[[2.0, 0.5, -1.0], [-0.5, 1.5, 0.2], [9.0, -9.0, 0.0]]])
  targets = jnp.array([[0, 1, -100]], dtype=jnp.int32)
  weights = jnp.array([[1.0, 3.0, 50.0]], dtype=jnp.float32)
  mask = jnp.array([[True, True, False]])

  loss = normalized_weighted_cross_entropy(logits, targets, weights, mask)
  loss_scaled = normalized_weighted_cross_entropy(logits, targets, weights * 42.0, mask)

  l0 = -jax.nn.log_softmax(logits[0, 0])[0]
  l1 = -jax.nn.log_softmax(logits[0, 1])[1]
  expected = (1.0 * l0 + 3.0 * l1) / 4.0

  np.testing.assert_allclose(float(loss), float(expected), atol=1e-6)
  np.testing.assert_allclose(float(loss_scaled), float(expected), atol=1e-6)


def test_gradients_finite_with_masked_and_zero_weight_rows():
  logits = jnp.array([[[1.0, -1.0], [0.2, 0.8], [0.0, 0.0]]])
  targets = jnp.array([[0, -100, 1]], dtype=jnp.int32)
  weights = jnp.array([[2.0, 100.0, 0.0]], dtype=jnp.float32)
  mask = jnp.array([[True, False, True]])

  grad_fn = jax.grad(lambda l: normalized_weighted_cross_entropy(l, targets, weights, mask))
  g = grad_fn(logits)
  assert bool(jnp.all(jnp.isfinite(g)))
  np.testing.assert_allclose(np.asarray(g[0, 1]), np.zeros(2), atol=1e-7)
  np.testing.assert_allclose(np.asarray(g[0, 2]), np.zeros(2), atol=1e-7)


def test_metrics_dict():
  logits = jnp.array([[[3.0, 0.0], [0.0, 3.0], [3.0, 0.0]]])
  targets = jnp.array([[0, 1, 1]], dtype=jnp.int32)
  weights = jnp.array([[1.0, 1.0, 2.0]], dtype=jnp.float32)
  mask = jnp.array([[True, True, True]])

  loss, metrics = normalized_weighted_cross_entropy_with_metrics(logits, targets, weights, mask)
  assert bool(jnp.isfinite(loss))
  np.testing.assert_allclose(float(metrics["weighted_acc"]), 0.5, atol=1e-6)
