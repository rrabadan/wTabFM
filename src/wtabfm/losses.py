"""Normalized weighted cross-entropy loss for wTabFM (arXiv:2611.29789 Eq. 2.1)."""

from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import optax


def normalized_weighted_cross_entropy(
    logits: jax.Array,
    targets: jax.Array,
    query_weights: jax.Array,
    query_mask: jax.Array,
    *,
    eps: float = 1e-8,
) -> jax.Array:
  """Compute mean over tasks of normalized weighted query cross-entropy.

  .. math::
      \\ell_f(T_t) = \\frac{\\sum_{j=1}^{m_t} W_{tj}^Q \\, \\ell(f(D^{(t)}, X_{tj}^Q), Y_{tj}^Q)}
                          {\\sum_{j=1}^{m_t} W_{tj}^Q}

  Args:
    logits: Float array of shape ``(B, T, K)``.
    targets: Integer class labels of shape ``(B, T)`` (padded positions ignored).
    query_weights: Non-negative query weights of shape ``(B, T)``.
    query_mask: Boolean mask of shape ``(B, T)`` marking valid query rows.
    eps: Denominator stability floor.

  Returns:
    Scalar float32 loss averaged across batch elements with non-zero query weight.
  """
  logits_f32 = logits.astype(jnp.float32)
  mask_bool = query_mask.astype(jnp.bool_)
  safe_targets = jnp.where(mask_bool, targets.astype(jnp.int32), 0)
  per_row_ce = optax.softmax_cross_entropy_with_integer_labels(
      logits=logits_f32,
      labels=safe_targets,
  )
  w = jnp.where(
      mask_bool,
      jnp.maximum(query_weights.astype(jnp.float32), 0.0),
      0.0,
  )
  w_sum = jnp.sum(w, axis=-1)
  task_has_weight = w_sum > 0.0
  task_loss = jnp.sum(w * per_row_ce, axis=-1) / jnp.maximum(w_sum, eps)
  valid_tasks = task_has_weight.astype(jnp.float32)
  return jnp.sum(task_loss * valid_tasks) / jnp.maximum(jnp.sum(valid_tasks), 1.0)


def normalized_weighted_cross_entropy_with_metrics(
    logits: jax.Array,
    targets: jax.Array,
    query_weights: jax.Array,
    query_mask: jax.Array,
    *,
    eps: float = 1e-8,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
  """Return ``(loss, metrics)`` with weighted query accuracy and loss."""
  logits_f32 = logits.astype(jnp.float32)
  mask_bool = query_mask.astype(jnp.bool_)
  safe_targets = jnp.where(mask_bool, targets.astype(jnp.int32), 0)
  per_row_ce = optax.softmax_cross_entropy_with_integer_labels(
      logits=logits_f32,
      labels=safe_targets,
  )
  preds = jnp.argmax(logits_f32, axis=-1)
  correct = (preds == safe_targets).astype(jnp.float32)

  w = jnp.where(
      mask_bool,
      jnp.maximum(query_weights.astype(jnp.float32), 0.0),
      0.0,
  )
  w_sum = jnp.sum(w, axis=-1)
  valid_tasks = (w_sum > 0.0).astype(jnp.float32)
  denom_tasks = jnp.maximum(jnp.sum(valid_tasks), 1.0)

  task_loss = jnp.sum(w * per_row_ce, axis=-1) / jnp.maximum(w_sum, eps)
  task_acc = jnp.sum(w * correct, axis=-1) / jnp.maximum(w_sum, eps)

  loss = jnp.sum(task_loss * valid_tasks) / denom_tasks
  weighted_acc = jnp.sum(task_acc * valid_tasks) / denom_tasks
  metrics = {
      "loss": loss,
      "weighted_acc": weighted_acc,
  }
  return loss, metrics
