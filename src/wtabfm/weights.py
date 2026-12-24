"""Non-negative sample weight processing for wTabFM.

Follows the WeightedPFN scheme (arXiv:2611.29789):
1. Validate weights are finite, non-negative, and contain at least one positive entry.
2. Optionally cap weights at the given quantile (zeros included).
3. Normalize positive weights so the average weight over all context rows is 1.
4. Return ``(log_weights, valid_mask)`` where zero-weight positions hold finite ``0.0``
   in ``log_weights`` and ``False`` in ``valid_mask``. Keeping ``log_weights`` finite
   avoids ``0 * (-inf) = NaN`` gradients during backpropagation.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.special import logsumexp


def process_weights(
    weights: np.ndarray,
    weight_quantile: Optional[float] = 0.8,
    max_abs_log_weight: float = 1e4,
) -> Tuple[np.ndarray, np.ndarray]:
  """Convert 1-D non-negative sample weights to finite log-bias and validity mask.

  Args:
    weights: 1-D array of non-negative, finite sample weights.
    weight_quantile: Optional quantile cap in ``(0, 1]`` (zeros included), matching
      WeightedPFN's default ``0.8``. Pass ``None`` to disable capping (useful for HEP).
    max_abs_log_weight: Clamp magnitude of positive normalized log-weights for
      numerical safety.

  Returns:
    Tuple ``(log_weights, valid_mask)`` with shapes ``(N,)`` and dtypes
    ``(float32, bool)``. Positions with ``w == 0`` have ``log_weights == 0.0``
    and ``valid_mask == False``.
  """
  w = np.asarray(weights, dtype=np.float64)
  if w.ndim != 1 or w.size == 0:
    raise ValueError("sample_weight must be a non-empty 1-D vector.")
  if not np.all(np.isfinite(w)) or np.any(w < 0):
    raise ValueError("sample_weight must be finite and non-negative.")
  if not np.any(w > 0):
    raise ValueError("sample_weight must contain at least one positive weight.")

  if weight_quantile is not None:
    if not (0.0 < weight_quantile <= 1.0):
      raise ValueError("weight_quantile must be in (0, 1] or None.")
    cap = float(np.quantile(w, weight_quantile, method="linear"))
    if cap == 0.0:
      cap = float(np.min(w[w > 0]))
    w = np.minimum(w, cap)

  positive = w > 0.0
  raw_log = np.log(np.where(positive, w, 1.0))
  lse = float(logsumexp(raw_log[positive]))
  norm_log = raw_log - (lse - math.log(w.size))
  norm_log = np.clip(norm_log, -max_abs_log_weight, max_abs_log_weight)
  log_w = np.where(positive, norm_log, 0.0).astype(np.float32)
  return log_w, positive.astype(np.bool_)


def process_weights_batch(
    weights_batch: np.ndarray,
    lengths: Optional[np.ndarray] = None,
    weight_quantile: Optional[float] = 0.8,
    max_abs_log_weight: float = 1e4,
) -> Tuple[np.ndarray, np.ndarray]:
  """Apply :func:`process_weights` row-wise to a padded ``(B, T)`` weight array.

  Positions at or beyond ``lengths[b]`` are padded with ``log_w=0.0`` and
  ``valid_mask=False``.
  """
  w = np.asarray(weights_batch, dtype=np.float64)
  if w.ndim != 2:
    raise ValueError(f"Expected 2-D weights_batch, got shape {w.shape}.")
  batch_size, seq_len = w.shape
  out_log = np.zeros((batch_size, seq_len), dtype=np.float32)
  out_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
  for b in range(batch_size):
    n = seq_len if lengths is None else int(lengths[b])
    if n <= 0:
      raise ValueError(f"Batch element {b} has non-positive length {n}.")
    lw, vm = process_weights(
        w[b, :n],
        weight_quantile=weight_quantile,
        max_abs_log_weight=max_abs_log_weight,
    )
    out_log[b, :n] = lw
    out_mask[b, :n] = vm
  return out_log, out_mask


def effective_weights_from_log(
    log_weights: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
  """Recover normalized non-negative linear weights (mean 1 over all entries)."""
  lw = np.asarray(log_weights, dtype=np.float64)
  vm = np.asarray(valid_mask, dtype=np.bool_)
  if lw.shape != vm.shape:
    raise ValueError("log_weights and valid_mask must have the same shape.")
  out = np.zeros_like(lw, dtype=np.float64)
  if np.any(vm):
    # Subtract max for overflow safety, though process_weights already normalizes.
    shifted = lw[vm] - np.max(lw[vm])
    exp_w = np.exp(shifted)
    out[vm] = exp_w * (lw.size / np.sum(exp_w))
  return out
