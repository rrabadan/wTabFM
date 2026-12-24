"""Weighted column preprocessing for wTabFM.

Mirrors TabFM's ``CustomStandardScaler`` / ``OutlierRemover`` pipeline while
computing per-column statistics from weighted positive-weight training rows
(analogous to WeightedPFN's weighted ``_preprocess_raw``).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _weighted_mean_std(
    X: np.ndarray,
    weights: np.ndarray,
    *,
    ddof: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
  """Compute NaN-aware weighted mean and std per column."""
  X64 = np.asarray(X, dtype=np.float64)
  w = np.asarray(weights, dtype=np.float64)
  finite = np.isfinite(X64)
  w_eff = finite * w[:, None]
  w_sum = np.sum(w_eff, axis=0)
  safe_sum = np.where(w_sum > 0.0, w_sum, 1.0)
  X_zero = np.where(finite, X64, 0.0)
  mean = np.sum(w_eff * X_zero, axis=0) / safe_sum
  mean = np.where(w_sum > 0.0, mean, 0.0)

  centered = np.where(finite, X64 - mean[None, :], 0.0)
  if ddof == 1:
    # Effective sample size denominator matching pandas/WeightedPFN behavior.
    n_pos = np.sum(w_eff > 0.0, axis=0)
    denom = np.where(n_pos > 1, w_sum - w_sum / np.maximum(n_pos, 1), safe_sum)
    denom = np.where(denom > 0.0, denom, 1.0)
  else:
    denom = safe_sum
  var = np.sum(w_eff * np.square(centered), axis=0) / denom
  var = np.where(w_sum > 0.0, np.maximum(var, 0.0), 0.0)
  std = np.sqrt(var)
  return mean, std


def _validate_weights(X: np.ndarray, sample_weight: Optional[np.ndarray]) -> np.ndarray:
  n_samples = X.shape[0]
  if sample_weight is None:
    return np.ones(n_samples, dtype=np.float64)
  w = np.asarray(sample_weight, dtype=np.float64)
  if w.shape != (n_samples,):
    raise ValueError(
        f"sample_weight must have shape ({n_samples},), got {w.shape}."
    )
  if not np.all(np.isfinite(w)) or np.any(w < 0.0):
    raise ValueError("sample_weight must be finite and non-negative.")
  if not np.any(w > 0.0):
    raise ValueError("sample_weight must contain at least one positive value.")
  return w


class WeightedStandardScaler(TransformerMixin, BaseEstimator):
  """Weighted standard scaling with clipping (matches ``CustomStandardScaler``)."""

  mean_: np.ndarray
  scale_: np.ndarray

  def __init__(
      self,
      clip_min: float = -100.0,
      clip_max: float = 100.0,
      epsilon: float = 1e-6,
  ):
    self.clip_min = clip_min
    self.clip_max = clip_max
    self.epsilon = epsilon

  def fit(
      self,
      X: np.ndarray,
      y: Optional[np.ndarray] = None,
      sample_weight: Optional[np.ndarray] = None,
  ) -> "WeightedStandardScaler":
    del y
    X_arr = np.asarray(X, dtype=np.float64)
    w = _validate_weights(X_arr, sample_weight)
    mean, std = _weighted_mean_std(X_arr, w, ddof=0)
    self.mean_ = mean
    self.scale_ = std + self.epsilon
    self.n_features_in_ = X_arr.shape[1]
    return self

  def transform(self, X: np.ndarray) -> np.ndarray:
    check_is_fitted(self, ("mean_", "scale_"))
    X_arr = np.asarray(X, dtype=np.float64)
    scaled = (X_arr - self.mean_[None, :]) / self.scale_[None, :]
    return np.clip(scaled, self.clip_min, self.clip_max)


class WeightedOutlierRemover(TransformerMixin, BaseEstimator):
  """Two-stage weighted Z-score outlier clipping (matches ``OutlierRemover``)."""

  means_: np.ndarray
  stds_: np.ndarray
  lower_bounds_: np.ndarray
  upper_bounds_: np.ndarray

  def __init__(self, threshold: float = 4.0):
    self.threshold = threshold

  def fit(
      self,
      X: np.ndarray,
      y: Optional[np.ndarray] = None,
      sample_weight: Optional[np.ndarray] = None,
  ) -> "WeightedOutlierRemover":
    del y
    X_arr = np.asarray(X, dtype=np.float64)
    w = _validate_weights(X_arr, sample_weight)
    ddof = 1 if X_arr.shape[0] > 1 else 0

    means, stds = _weighted_mean_std(X_arr, w, ddof=ddof)
    stds = np.maximum(stds, 1e-6)
    lower = means - self.threshold * stds
    upper = means + self.threshold * stds

    X_clean = X_arr.copy()
    outlier_mask = (X_arr < lower[None, :]) | (X_arr > upper[None, :])
    X_clean[outlier_mask] = np.nan

    means2, stds2 = _weighted_mean_std(X_clean, w, ddof=ddof)
    stds2 = np.maximum(stds2, 1e-6)

    self.means_ = means2
    self.stds_ = stds2
    self.lower_bounds_ = means2 - self.threshold * stds2
    self.upper_bounds_ = means2 + self.threshold * stds2
    self.n_features_in_ = X_arr.shape[1]
    return self

  def transform(self, X: np.ndarray) -> np.ndarray:
    check_is_fitted(self, ("lower_bounds_", "upper_bounds_"))
    X_arr = np.asarray(X, dtype=np.float64)
    mag = np.log1p(np.abs(X_arr))
    X_clipped = np.maximum(-mag + self.lower_bounds_[None, :], X_arr)
    X_clipped = np.minimum(mag + self.upper_bounds_[None, :], X_clipped)
    return X_clipped


class WeightedPreprocessingPipeline(TransformerMixin, BaseEstimator):
  """Weighted NaN imputation -> ``WeightedStandardScaler`` -> ``WeightedOutlierRemover``."""

  impute_means_: np.ndarray
  standard_scaler_: Optional[WeightedStandardScaler]
  outlier_remover_: Optional[WeightedOutlierRemover]

  def __init__(
      self,
      outlier_threshold: float = 4.0,
      clip_min: float = -100.0,
      clip_max: float = 100.0,
      epsilon: float = 1e-6,
  ):
    self.outlier_threshold = outlier_threshold
    self.clip_min = clip_min
    self.clip_max = clip_max
    self.epsilon = epsilon

  def fit(
      self,
      X: np.ndarray,
      y: Optional[np.ndarray] = None,
      sample_weight: Optional[np.ndarray] = None,
  ) -> "WeightedPreprocessingPipeline":
    del y
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
      raise ValueError(f"X must be 2-D, got shape {X_arr.shape}.")
    w = _validate_weights(X_arr, sample_weight)
    self.n_features_in_ = X_arr.shape[1]
    if self.n_features_in_ == 0:
      self.impute_means_ = np.empty((0,), dtype=np.float64)
      self.standard_scaler_ = None
      self.outlier_remover_ = None
      return self

    means, _ = _weighted_mean_std(X_arr, w, ddof=0)
    self.impute_means_ = means
    X_imp = np.where(np.isfinite(X_arr), X_arr, self.impute_means_[None, :])

    self.standard_scaler_ = WeightedStandardScaler(
        clip_min=self.clip_min,
        clip_max=self.clip_max,
        epsilon=self.epsilon,
    ).fit(X_imp, sample_weight=w)
    X_scaled = self.standard_scaler_.transform(X_imp)

    self.outlier_remover_ = WeightedOutlierRemover(
        threshold=self.outlier_threshold
    ).fit(X_scaled, sample_weight=w)
    return self

  def transform(self, X: np.ndarray) -> np.ndarray:
    check_is_fitted(self, ("impute_means_", "n_features_in_"))
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
      raise ValueError(f"X must be 2-D, got shape {X_arr.shape}.")
    if X_arr.shape[1] != self.n_features_in_:
      raise ValueError(
          f"Expected {self.n_features_in_} features, got {X_arr.shape[1]}."
      )
    if self.n_features_in_ == 0:
      return X_arr.astype(np.float32)
    X_imp = np.where(np.isfinite(X_arr), X_arr, self.impute_means_[None, :])
    assert self.standard_scaler_ is not None and self.outlier_remover_ is not None
    X_scaled = self.standard_scaler_.transform(X_imp)
    X_out = self.outlier_remover_.transform(X_scaled)
    return X_out.astype(np.float32)
