"""Scikit-learn compatible classifier wrapper for WeightedTabFM."""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from wtabfm.model import WeightedTabFM
from wtabfm.preprocessing import WeightedPreprocessingPipeline
from wtabfm.weights import effective_weights_from_log, process_weights


def _to_2d_float(X) -> np.ndarray:
  if hasattr(X, "to_numpy"):
    X = X.to_numpy()
  arr = np.asarray(X, dtype=np.float32)
  if arr.ndim != 2:
    raise ValueError(f"X must be 2-D (n_rows, n_features), got shape {arr.shape}.")
  return arr


def _round_up(n: int, multiple: int) -> int:
  m = max(int(multiple), 1)
  return ((n - 1) // m + 1) * m


class WeightedTabFMClassifier(ClassifierMixin, BaseEstimator):
  """In-context classifier wrapping a ``WeightedTabFM`` JAX/NNX model.

  Parameters
  ----------
  model : WeightedTabFM
      Pretrained or fine-tuned ``WeightedTabFM`` classification model.
  weight_quantile : float or None, default=0.8
      Optional quantile cap applied to context sample weights (0.8 matches
      WeightedPFN; set ``None`` to preserve extreme HEP tails).
  use_weights : bool, default=True
      If False, ignores ``sample_weight`` (convenient for ablations).
  weighted_preprocessing : bool, default=True
      Whether to fit the column preprocessor with the effective sample weights.
  softmax_temperature : float, default=0.9
      Softmax temperature applied to query logits.
  query_chunk_size : int, default=1024
      Number of query rows scored per forward pass.
  pad_multiple : int, default=128
      Pad total sequence length ``T`` to a multiple of this value (matches TabFM).
  pad_rows_to : int or None, default=None
      Optional static total sequence length ``T`` for XLA compilation reuse.
  pad_features_to : int or None, default=None
      Optional static feature count ``H`` for XLA compilation reuse.
  """

  def __init__(
      self,
      model: WeightedTabFM,
      weight_quantile: Optional[float] = 0.8,
      use_weights: bool = True,
      weighted_preprocessing: bool = True,
      softmax_temperature: float = 0.9,
      query_chunk_size: int = 1024,
      pad_multiple: int = 128,
      pad_rows_to: Optional[int] = None,
      pad_features_to: Optional[int] = None,
  ):
    self.model = model
    self.weight_quantile = weight_quantile
    self.use_weights = use_weights
    self.weighted_preprocessing = weighted_preprocessing
    self.softmax_temperature = softmax_temperature
    self.query_chunk_size = query_chunk_size
    self.pad_multiple = pad_multiple
    self.pad_rows_to = pad_rows_to
    self.pad_features_to = pad_features_to

  def _ensure_jit_fns(self):
    model_id = id(self.model)
    if getattr(self, "_jit_model_id_", None) == model_id:
      return
    graphdef, state = nnx.split(self.model)

    @jax.jit
    def _fwd_weighted(st, X, y, train_size, d, log_w, valid_mask):
      m = nnx.merge(graphdef, st, copy=True)
      return m(
          X,
          y,
          train_size=train_size,
          d=d,
          sample_log_weights=log_w,
          sample_valid_mask=valid_mask,
      )

    @jax.jit
    def _fwd_unweighted(st, X, y, train_size, d):
      m = nnx.merge(graphdef, st, copy=True)
      return m(
          X,
          y,
          train_size=train_size,
          d=d,
      )

    self._jit_model_id_ = model_id
    self._jit_state_ = state
    self._jit_fwd_weighted_ = _fwd_weighted
    self._jit_fwd_unweighted_ = _fwd_unweighted

  def fit(
      self,
      X,
      y,
      sample_weight: Optional[np.ndarray] = None,
  ) -> "WeightedTabFMClassifier":
    X_arr = _to_2d_float(X)
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or len(y_arr) != len(X_arr) or len(y_arr) == 0:
      raise ValueError(
          "X and y must have the same non-zero number of rows; y must be 1-D."
      )

    self.classes_ = np.unique(y_arr)
    self.n_classes_ = len(self.classes_)
    if self.n_classes_ > self.model.max_classes:
      raise ValueError(
          f"Found {self.n_classes_} classes, exceeding model.max_classes="
          f"{self.model.max_classes}."
      )
    self.n_features_in_ = X_arr.shape[1]

    y_enc = np.searchsorted(self.classes_, y_arr).astype(np.int32)

    if sample_weight is not None and self.use_weights:
      sw = np.asarray(sample_weight, dtype=np.float64)
      if sw.shape != y_arr.shape:
        raise ValueError(
            f"sample_weight shape {sw.shape} must match y shape {y_arr.shape}."
        )
      log_w, valid_mask = process_weights(sw, weight_quantile=self.weight_quantile)
      eff_w = effective_weights_from_log(log_w, valid_mask)
      self.log_weights_ = log_w
      self.valid_mask_ = valid_mask
    else:
      eff_w = None
      self.log_weights_ = None
      self.valid_mask_ = None

    self.preprocessor_ = WeightedPreprocessingPipeline()
    prep_w = eff_w if (self.weighted_preprocessing and eff_w is not None) else None
    self.preprocessor_.fit(X_arr, sample_weight=prep_w)

    self.X_train_ = self.preprocessor_.transform(X_arr)
    self.y_train_ = y_enc
    return self

  def predict_proba(self, X) -> np.ndarray:
    check_is_fitted(self, ("X_train_", "y_train_", "classes_", "preprocessor_"))
    X_q = _to_2d_float(X)
    if X_q.shape[1] != self.n_features_in_:
      raise ValueError(
          f"X has {X_q.shape[1]} features, expected {self.n_features_in_}."
      )
    if len(X_q) == 0:
      return np.empty((0, self.n_classes_), dtype=np.float32)

    if self.n_classes_ == 1:
      return np.ones((len(X_q), 1), dtype=np.float32)

    self._ensure_jit_fns()

    X_q_proc = self.preprocessor_.transform(X_q)
    n_train = len(self.X_train_)
    d_val = self.n_features_in_
    H_pad = max(d_val, int(self.pad_features_to)) if self.pad_features_to is not None else d_val

    eff_chunk = self.query_chunk_size
    if self.pad_rows_to is not None and int(self.pad_rows_to) > n_train:
      eff_chunk = min(eff_chunk, int(self.pad_rows_to) - n_train)

    probs_chunks = []
    temp = max(float(self.softmax_temperature), 1e-6)

    for start in range(0, len(X_q_proc), eff_chunk):
      chunk = X_q_proc[start : start + eff_chunk]
      n_q = len(chunk)
      T_full = n_train + n_q
      T_target = max(T_full, int(self.pad_rows_to)) if self.pad_rows_to is not None else T_full
      T_pad = _round_up(T_target, self.pad_multiple)

      X_cat = np.full((1, T_pad, H_pad), -100.0, dtype=np.float32)
      X_cat[0, :n_train, :d_val] = self.X_train_
      X_cat[0, n_train:T_full, :d_val] = chunk

      y_cat = np.full((1, T_pad), -100.0, dtype=np.float32)
      y_cat[0, :n_train] = self.y_train_.astype(np.float32)

      train_size = jnp.asarray([n_train], dtype=jnp.int32)
      d_arr = jnp.asarray([d_val], dtype=jnp.int32)

      if self.log_weights_ is not None and self.valid_mask_ is not None:
        lw_pad = np.zeros((1, T_pad), dtype=np.float32)
        lw_pad[0, :n_train] = self.log_weights_
        vm_pad = np.zeros((1, T_pad), dtype=np.bool_)
        vm_pad[0, :n_train] = self.valid_mask_
        logits = self._jit_fwd_weighted_(
            self._jit_state_,
            jnp.asarray(X_cat),
            jnp.asarray(y_cat),
            train_size,
            d_arr,
            jnp.asarray(lw_pad),
            jnp.asarray(vm_pad),
        )
      else:
        logits = self._jit_fwd_unweighted_(
            self._jit_state_,
            jnp.asarray(X_cat),
            jnp.asarray(y_cat),
            train_size,
            d_arr,
        )

      q_logits = np.asarray(
          jax.device_get(logits[0, n_train:T_full, : self.n_classes_]),
          dtype=np.float64,
      )
      probs_chunks.append(softmax(q_logits / temp, axis=-1).astype(np.float32))

    return np.concatenate(probs_chunks, axis=0)

  def predict(self, X) -> np.ndarray:
    probs = self.predict_proba(X)
    return self.classes_[np.argmax(probs, axis=-1)]
