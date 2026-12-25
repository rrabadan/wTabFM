"""HiggsML (ATLAS 2014 Higgs Boson ML Challenge) HEP classification benchmark.

Uses CERN Open Data Record #328 (``atlas-higgs-challenge-2014-v2.csv.gz``):
- 30 kinematic/derived features with ``-999.0`` sentinel values mapped to ``NaN``.
- Physical non-negative Monte Carlo event weights (``KaggleWeight``, rescaled to
  official ATLAS 2012 integrated-luminosity totals on validation and test sets).
- Two weighting regimes evaluated cleanly across repeated stratified contexts:
  1. ``class_balanced_phys``: preserves exact relative MC weights within signal
     and within background, while balancing total class weight sums so posterior
     thresholds remain well-scaled for classification.
  2. ``raw_phys``: raw physical MC weights directly reflecting signal/background
     expected event yields.
- Reports held-out Approximate Median Significance (``AMS`` at val-selected
  threshold ``tau`` and oracle test threshold), weighted ROC-AUC, background
  rejection at 50% signal efficiency (``1 / bkg_eff``), and weighted log-loss.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from flax import nnx
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from wtabfm.eval import (
    ams_score,
    background_rejection_at_signal_eff,
    weighted_log_loss,
    weighted_roc_auc,
)
from wtabfm.model import WeightedTabFM
from wtabfm.preprocessing import WeightedPreprocessingPipeline
from wtabfm.weights import effective_weights_from_log, process_weights

HIGGSML_CERN_URL = (
    "https://opendata.cern.ch/record/328/files/atlas-higgs-challenge-2014-v2.csv.gz"
)
ATLAS_TOTAL_SIGNAL_WEIGHT = 691.98860771
ATLAS_TOTAL_BKG_WEIGHT = 410999.84732
HIGGSML_SENTINEL = -999.0

_META_COLUMNS = frozenset({"EventId", "Weight", "Label", "KaggleSet", "KaggleWeight"})
_METRIC_KEYS = ("ams_val_thresh", "ams_oracle", "roc_auc", "bkg_rej_50", "log_loss")


@dataclass
class HiggsSplit:
  """Train/val/test split for the HiggsML benchmark."""

  X_train: np.ndarray
  y_train: np.ndarray
  w_train: np.ndarray
  X_val: np.ndarray
  y_val: np.ndarray
  w_val: np.ndarray
  X_test: np.ndarray
  y_test: np.ndarray
  w_test: np.ndarray
  feature_names: Tuple[str, ...]


def _round_up(n: int, multiple: int) -> int:
  m = max(int(multiple), 1)
  return ((n - 1) // m + 1) * m


def rescale_to_atlas_luminosity(
    y: np.ndarray,
    w: np.ndarray,
    *,
    sig_total: float = ATLAS_TOTAL_SIGNAL_WEIGHT,
    bkg_total: float = ATLAS_TOTAL_BKG_WEIGHT,
) -> np.ndarray:
  """Rescale signal and background weights to sum to official ATLAS yields."""
  y_arr = np.asarray(y, dtype=np.int32)
  w_arr = np.asarray(w, dtype=np.float64).copy()
  if np.any(~np.isfinite(w_arr)) or np.any(w_arr < 0.0):
    raise ValueError("Weights must be finite and non-negative.")
  sig_mask = y_arr == 1
  bkg_mask = y_arr == 0
  s_sum = float(np.sum(w_arr[sig_mask]))
  b_sum = float(np.sum(w_arr[bkg_mask]))
  if s_sum <= 0.0 or b_sum <= 0.0:
    raise ValueError("Both signal and background must have positive total weight.")
  w_arr[sig_mask] *= float(sig_total) / s_sum
  w_arr[bkg_mask] *= float(bkg_total) / b_sum
  return w_arr.astype(np.float64)


def class_balanced_weights(y: np.ndarray, w: np.ndarray) -> np.ndarray:
  """Preserve exact within-class relative weights while balancing class totals.

  Scales ``w[y == 1]`` and ``w[y == 0]`` so each class sums to ``len(y) / 2.0``.
  """
  y_arr = np.asarray(y, dtype=np.int32)
  w_arr = np.asarray(w, dtype=np.float64).copy()
  if y_arr.ndim != 1 or w_arr.shape != y_arr.shape:
    raise ValueError("y and w must be 1-D arrays of equal length.")
  if np.any(~np.isfinite(w_arr)) or np.any(w_arr < 0.0):
    raise ValueError("Weights must be finite and non-negative.")
  target_sum = 0.5 * float(len(y_arr))
  sig_mask = y_arr == 1
  bkg_mask = y_arr == 0
  s_sum = float(np.sum(w_arr[sig_mask]))
  b_sum = float(np.sum(w_arr[bkg_mask]))
  if s_sum <= 0.0 or b_sum <= 0.0:
    raise ValueError("Both signal and background must have positive total weight.")
  w_arr[sig_mask] *= target_sum / s_sum
  w_arr[bkg_mask] *= target_sum / b_sum
  return w_arr.astype(np.float64)


def _stratified_subset(
    rng: np.random.Generator,
    y: np.ndarray,
    n_samples: int,
) -> np.ndarray:
  total = len(y)
  if n_samples >= total:
    idx = np.arange(total, dtype=np.int32)
    rng.shuffle(idx)
    return idx
  classes, counts = np.unique(y, return_counts=True)
  raw_alloc = counts * (n_samples / total)
  alloc = np.maximum(np.floor(raw_alloc).astype(int), 1)
  while int(np.sum(alloc)) > n_samples:
    idx_max = int(np.argmax(alloc))
    if alloc[idx_max] > 1:
      alloc[idx_max] -= 1
    else:
      break
  while int(np.sum(alloc)) < n_samples:
    spare = counts - alloc
    deficit = np.where(spare > 0, raw_alloc - alloc, -np.inf)
    idx_best = int(np.argmax(deficit))
    if not np.isfinite(deficit[idx_best]):
      break
    alloc[idx_best] += 1
  chosen = []
  for cls, n_take in zip(classes, alloc):
    cls_idx = np.flatnonzero(y == cls)
    chosen.append(rng.choice(cls_idx, size=min(int(n_take), len(cls_idx)), replace=False))
  out = np.concatenate(chosen).astype(np.int32)
  rng.shuffle(out)
  return out


def download_higgsml(cache_dir: Optional[str] = None) -> Path:
  """Download official HiggsML CSV.gz from CERN Open Data Record #328 if absent."""
  base = (
      Path(cache_dir).expanduser()
      if cache_dir is not None
      else Path.home() / ".cache" / "wtabfm" / "higgsml"
  )
  base.mkdir(parents=True, exist_ok=True)
  target = base / "atlas-higgs-challenge-2014-v2.csv.gz"
  if target.is_file() and target.stat().st_size > 0:
    return target
  tmp = target.with_suffix(".gz.tmp")
  print(f"Downloading HiggsML from {HIGGSML_CERN_URL} -> {target}...", flush=True)
  urllib.request.urlretrieve(HIGGSML_CERN_URL, tmp)
  tmp.replace(target)
  return target


def load_higgsml_dataset(
    cache_dir: Optional[str] = None,
    *,
    n_val: int = 4000,
    n_test: int = 10000,
    seed: int = 42,
) -> HiggsSplit:
  """Load HiggsML CERN Open Data Record #328 into train/val/test splits."""
  csv_path = download_higgsml(cache_dir=cache_dir)
  df = pd.read_csv(csv_path)
  feat_cols = tuple(c for c in df.columns if c not in _META_COLUMNS)
  X_all = df.loc[:, list(feat_cols)].to_numpy(dtype=np.float32, na_value=np.nan)
  X_all = np.where(np.isclose(X_all, HIGGSML_SENTINEL), np.nan, X_all).astype(np.float32)

  label_raw = df["Label"].astype(str).to_numpy()
  y_all = (label_raw == "s").astype(np.int32)
  w_col = "KaggleWeight" if "KaggleWeight" in df.columns else "Weight"
  w_all = df[w_col].to_numpy(dtype=np.float64)

  valid = np.isin(label_raw, ("s", "b")) & np.isfinite(w_all) & (w_all > 0.0)
  kset = df["KaggleSet"].astype(str).to_numpy() if "KaggleSet" in df.columns else None

  rng = np.random.default_rng(seed)
  if kset is not None:
    tr_pool = np.flatnonzero(valid & (kset == "t"))
    val_pool = np.flatnonzero(valid & (kset == "b"))
    test_pool = np.flatnonzero(valid & (kset == "v"))
    if len(val_pool) < 100 or len(np.unique(y_all[val_pool])) < 2:
      # Fallback: carve val split out of test_pool ('v').
      v_order = rng.permutation(test_pool)
      n_take_val = min(n_val, max(len(v_order) // 3, 2))
      val_pool = v_order[:n_take_val]
      test_pool = v_order[n_take_val:]
  else:
    all_idx = rng.permutation(np.flatnonzero(valid))
    n_t = int(0.6 * len(all_idx))
    n_v = int(0.2 * len(all_idx))
    tr_pool = all_idx[:n_t]
    val_pool = all_idx[n_t : n_t + n_v]
    test_pool = all_idx[n_t + n_v :]

  val_rel = _stratified_subset(rng, y_all[val_pool], n_val)
  test_rel = _stratified_subset(rng, y_all[test_pool], n_test)
  val_idx = val_pool[val_rel]
  test_idx = test_pool[test_rel]

  w_val = rescale_to_atlas_luminosity(y_all[val_idx], w_all[val_idx])
  w_test = rescale_to_atlas_luminosity(y_all[test_idx], w_all[test_idx])

  return HiggsSplit(
      X_train=X_all[tr_pool],
      y_train=y_all[tr_pool],
      w_train=w_all[tr_pool].astype(np.float64),
      X_val=X_all[val_idx],
      y_val=y_all[val_idx],
      w_val=w_val,
      X_test=X_all[test_idx],
      y_test=y_all[test_idx],
      w_test=w_test,
      feature_names=feat_cols,
  )


def make_synthetic_higgs_dataset(
    n_train: int = 1500,
    n_val: int = 600,
    n_test: int = 1000,
    n_features: int = 30,
    seed: int = 42,
) -> HiggsSplit:
  """Generate an offline physics-inspired dataset mimicking HiggsML properties."""
  rng = np.random.default_rng(seed)
  total = n_train + n_val + n_test

  y = (rng.random(total) < 0.34).astype(np.int32)
  X = rng.normal(0.0, 1.0, size=(total, n_features)).astype(np.float32)

  # Signal shift across informative leading features.
  direction = rng.normal(0.0, 1.0, size=(n_features,))
  direction /= max(float(np.linalg.norm(direction)), 1e-6)
  sig_mask = y == 1
  X[sig_mask] += (1.15 * direction[None, :]).astype(np.float32)

  # Multi-process heavy-tailed weights: backgrounds span ~3 orders of magnitude.
  w = np.empty(total, dtype=np.float64)
  bkg_mask = y == 0
  n_bkg = int(np.sum(bkg_mask))
  bkg_proc = rng.integers(0, 3, size=n_bkg)
  proc_scales = np.array([0.1, 1.0, 10.0], dtype=np.float64)
  w_bkg = proc_scales[bkg_proc] * np.exp(rng.normal(0.0, 0.7, size=n_bkg))
  # Correlate high-weight background slightly with a nuisance direction.
  nuisance = np.log(np.maximum(w_bkg, 1e-6)) / 3.0
  X[bkg_mask, 0] += (0.6 * nuisance).astype(np.float32)
  X[bkg_mask, 1] -= (0.4 * nuisance).astype(np.float32)
  w[bkg_mask] = w_bkg

  n_sig = int(np.sum(sig_mask))
  sig_mode = rng.integers(0, 2, size=n_sig)
  sig_scales = np.array([0.5, 2.0], dtype=np.float64)
  w[sig_mask] = sig_scales[sig_mode] * np.exp(rng.normal(0.0, 0.4, size=n_sig))

  # Inject HiggsML-style -999.0 sentinel missing values in jet/mass-like columns.
  for col in range(min(6, n_features)):
    miss = rng.random(total) < 0.15
    X[miss, col] = HIGGSML_SENTINEL
  X = np.where(np.isclose(X, HIGGSML_SENTINEL), np.nan, X).astype(np.float32)

  idx = np.arange(total)
  tr_idx = idx[:n_train]
  va_idx = idx[n_train : n_train + n_val]
  te_idx = idx[n_train + n_val :]

  feat_names = tuple(f"DER_feat_{i}" if i < 13 else f"PRI_feat_{i}" for i in range(n_features))
  return HiggsSplit(
      X_train=X[tr_idx],
      y_train=y[tr_idx],
      w_train=w[tr_idx],
      X_val=X[va_idx],
      y_val=y[va_idx],
      w_val=rescale_to_atlas_luminosity(y[va_idx], w[va_idx]),
      X_test=X[te_idx],
      y_test=y[te_idx],
      w_test=rescale_to_atlas_luminosity(y[te_idx], w[te_idx]),
      feature_names=feat_names,
  )


def sample_higgs_contexts(
    split: HiggsSplit,
    *,
    context_size: int = 1024,
    n_repeats: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
  """Draw ``n_repeats`` stratified training contexts from ``split``."""
  rng = np.random.default_rng(seed)
  n_take = min(int(context_size), len(split.y_train))
  contexts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
  for _ in range(n_repeats):
    idx = _stratified_subset(rng, split.y_train, n_take)
    contexts.append((
        split.X_train[idx],
        split.y_train[idx],
        split.w_train[idx],
    ))
  return contexts


def find_best_ams_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    w_eval: np.ndarray,
    b_reg: float = 10.0,
) -> Tuple[float, float]:
  """Vectorized O(N log N) sweep returning ``(best_threshold, best_ams)``."""
  y_t = np.asarray(y_true, dtype=np.int32)
  sc = np.asarray(scores, dtype=np.float64)
  w = np.maximum(np.asarray(w_eval, dtype=np.float64), 0.0)
  if sc.ndim != 1 or sc.size == 0:
    raise ValueError("scores must be a non-empty 1-D array.")

  order = np.argsort(-sc, kind="mergesort")
  sc_sorted = sc[order]
  y_sorted = y_t[order]
  w_sorted = w[order]

  cum_s = np.cumsum(w_sorted * (y_sorted == 1))
  cum_b = np.cumsum(w_sorted * (y_sorted == 0))

  # Evaluate only at the last index of each run of equal scores so tied events
  # are never artificially split by a threshold.
  distinct_end = np.empty(sc_sorted.size, dtype=np.bool_)
  distinct_end[:-1] = sc_sorted[:-1] != sc_sorted[1:]
  distinct_end[-1] = True

  cand_idx = np.flatnonzero(distinct_end & (cum_s > 0.0))
  if cand_idx.size == 0:
    return float("inf"), 0.0

  s_vals = cum_s[cand_idx]
  b_vals = cum_b[cand_idx]
  radicand = 2.0 * ((s_vals + b_vals + b_reg) * np.log(1.0 + s_vals / (b_vals + b_reg)) - s_vals)
  ams_vals = np.sqrt(np.maximum(radicand, 0.0))

  best_pos = int(np.argmax(ams_vals))
  best_idx = int(cand_idx[best_pos])
  return float(sc_sorted[best_idx]), float(ams_vals[best_pos])


def evaluate_hep_predictions(
    y_val: np.ndarray,
    p_val: np.ndarray,
    w_val: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    w_test: np.ndarray,
    *,
    regime: str,
    b_reg: float = 10.0,
) -> Dict[str, float]:
  """Compute HEP metrics using validation-selected AMS threshold ``tau``."""
  tau, _ = find_best_ams_threshold(y_val, p_val[:, 1], w_val, b_reg=b_reg)
  sel = np.asarray(p_test[:, 1], dtype=np.float64) >= tau
  y_te = np.asarray(y_test, dtype=np.int32)
  w_te = np.maximum(np.asarray(w_test, dtype=np.float64), 0.0)
  s_test = float(np.sum(w_te[sel & (y_te == 1)]))
  b_test = float(np.sum(w_te[sel & (y_te == 0)]))

  ams_val_t = ams_score(s_test, b_test, b_reg=b_reg)
  _, ams_orc = find_best_ams_threshold(y_te, p_test[:, 1], w_te, b_reg=b_reg)
  roc_auc = weighted_roc_auc(y_te, p_test, w_te)
  bkg_rej = background_rejection_at_signal_eff(y_te, p_test[:, 1], w_te, target_sig_eff=0.5)
  w_ll = w_te if regime == "raw_phys" else class_balanced_weights(y_te, w_te)
  ll = weighted_log_loss(y_te, p_test, w_ll, labels=[0, 1])

  return {
      "ams_val_thresh": float(ams_val_t),
      "ams_oracle": float(ams_orc),
      "roc_auc": float(roc_auc),
      "bkg_rej_50": float(bkg_rej),
      "log_loss": float(ll),
  }


def _weights_for_regime(y: np.ndarray, w_raw: np.ndarray, regime: str) -> np.ndarray:
  if regime == "class_balanced_phys":
    return class_balanced_weights(y, w_raw)
  if regime == "raw_phys":
    return np.asarray(w_raw, dtype=np.float64)
  raise ValueError(f"Unknown HEP weighting regime {regime!r}.")


def _aggregate_metrics(records: List[Dict[str, float]]) -> Dict[str, Any]:
  out: Dict[str, Any] = {"n_repeats": len(records)}
  for key in _METRIC_KEYS:
    vals = np.asarray([r[key] for r in records], dtype=np.float64)
    if key == "bkg_rej_50":
      if vals.size == 0:
        out[f"{key}_mean"] = float("nan")
        out[f"{key}_std"] = float("nan")
      elif np.all(np.isinf(vals)):
        out[f"{key}_mean"] = float("inf")
        out[f"{key}_std"] = 0.0
      else:
        fin = vals[np.isfinite(vals)]
        out[f"{key}_mean"] = float(np.nanmean(fin)) if fin.size else float("nan")
        out[f"{key}_std"] = float(np.nanstd(fin)) if fin.size else float("nan")
    else:
      out[f"{key}_mean"] = float(np.nanmean(vals)) if vals.size else float("nan")
      out[f"{key}_std"] = float(np.nanstd(vals)) if vals.size else float("nan")
  return out


def _predict_tabfm_higgs(
    fwd_fn: Any,
    state: Any,
    X_ctx: np.ndarray,
    y_ctx: np.ndarray,
    w_ctx: Optional[np.ndarray],
    X_val: np.ndarray,
    X_test: np.ndarray,
    *,
    T_pad: int,
    H_pad: int,
    query_chunk_size: int,
    weight_quantile: Optional[float],
    weighted_preprocessing: bool,
    softmax_temperature: float,
) -> Tuple[np.ndarray, np.ndarray]:
  temp = max(float(softmax_temperature), 1e-6)
  if w_ctx is not None:
    log_w, valid_mask = process_weights(w_ctx, weight_quantile=weight_quantile)
    eff_w = effective_weights_from_log(log_w, valid_mask)
  else:
    log_w, valid_mask, eff_w = None, None, None

  prep = WeightedPreprocessingPipeline()
  prep.fit(
      X_ctx,
      sample_weight=eff_w if (weighted_preprocessing and eff_w is not None) else None,
  )
  X_ctx_p = prep.transform(X_ctx)
  X_q_all = np.concatenate([prep.transform(X_val), prep.transform(X_test)], axis=0)

  n_train = len(X_ctx_p)
  d_val = X_ctx_p.shape[1]
  eff_chunk = max(min(query_chunk_size, T_pad - n_train), 1)
  ts_arr = jnp.asarray([n_train], dtype=jnp.int32)
  d_arr = jnp.asarray([d_val], dtype=jnp.int32)

  chunks: List[np.ndarray] = []
  for start in range(0, len(X_q_all), eff_chunk):
    chunk = X_q_all[start : start + eff_chunk]
    n_q = len(chunk)
    T_full = n_train + n_q
    X_cat = np.full((1, T_pad, H_pad), -100.0, dtype=np.float32)
    X_cat[0, :n_train, :d_val] = X_ctx_p
    X_cat[0, n_train:T_full, :d_val] = chunk
    y_cat = np.full((1, T_pad), -100.0, dtype=np.float32)
    y_cat[0, :n_train] = y_ctx.astype(np.float32)

    if log_w is not None and valid_mask is not None:
      lw_pad = np.zeros((1, T_pad), dtype=np.float32)
      lw_pad[0, :n_train] = log_w
      vm_pad = np.zeros((1, T_pad), dtype=np.bool_)
      vm_pad[0, :n_train] = valid_mask
      logits = fwd_fn(
          state,
          jnp.asarray(X_cat),
          jnp.asarray(y_cat),
          ts_arr,
          d_arr,
          jnp.asarray(lw_pad),
          jnp.asarray(vm_pad),
      )
    else:
      logits = fwd_fn(state, jnp.asarray(X_cat), jnp.asarray(y_cat), ts_arr, d_arr)

    q_logits = np.asarray(jax.device_get(logits[0, n_train:T_full, :2]), dtype=np.float64)
    chunks.append(softmax(q_logits / temp, axis=-1))

  probs = np.concatenate(chunks, axis=0)
  n_val = len(X_val)
  return probs[:n_val], probs[n_val:]


def _eval_tabfm_model(
    model: WeightedTabFM,
    model_prefix: str,
    split: HiggsSplit,
    contexts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    regimes: Sequence[str],
    *,
    weight_quantile: Optional[float],
    weighted_preprocessing: bool,
    pad_multiple: int,
    query_chunk_size: int,
    softmax_temperature: float,
    b_reg: float,
    verbose: bool,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
  max_ctx = max(len(c[1]) for c in contexts)
  H_pad = split.X_train.shape[1]
  T_pad = _round_up(max_ctx + max(int(query_chunk_size), 1), pad_multiple)
  graphdef, state = nnx.split(model)

  @jax.jit
  def _fwd_unweighted(st, X, y, ts, d):
    m = nnx.merge(graphdef, st, copy=True)
    return m(X, y, train_size=ts, d=d)

  @jax.jit
  def _fwd_weighted(st, X, y, ts, d, lw, vm):
    m = nnx.merge(graphdef, st, copy=True)
    return m(X, y, train_size=ts, d=d, sample_log_weights=lw, sample_valid_mask=vm)

  out: Dict[str, Dict[str, Dict[str, Any]]] = {r: {} for r in regimes}

  # Run unweighted forward passes ONCE and score under every regime.
  off_label = f"{model_prefix}_weights_off"
  if verbose:
    print(f"[{off_label}] starting (pad T={T_pad}, H={H_pad}, {len(contexts)} repeats)...", flush=True)
  t0 = time.perf_counter()
  cached_off: List[Tuple[np.ndarray, np.ndarray]] = []
  for X_ctx, y_ctx, _ in contexts:
    cached_off.append(
        _predict_tabfm_higgs(
            _fwd_unweighted,
            state,
            X_ctx,
            y_ctx,
            None,
            split.X_val,
            split.X_test,
            T_pad=T_pad,
            H_pad=H_pad,
            query_chunk_size=query_chunk_size,
            weight_quantile=weight_quantile,
            weighted_preprocessing=weighted_preprocessing,
            softmax_temperature=softmax_temperature,
        )
    )
  dt_off = time.perf_counter() - t0
  for regime in regimes:
    recs = [
        evaluate_hep_predictions(
            split.y_val, pv, split.w_val, split.y_test, pt, split.w_test,
            regime=regime, b_reg=b_reg,
        )
        for pv, pt in cached_off
    ]
    res = _aggregate_metrics(recs)
    out[regime][off_label] = res
    if verbose:
      print(
          f"[{off_label} | {regime}] AMS={res['ams_val_thresh_mean']:.3f} "
          f"(orc {res['ams_oracle_mean']:.3f})  AUC={res['roc_auc_mean']:.4f}  "
          f"R50={res['bkg_rej_50_mean']:.1f}  ({dt_off:.1f}s shared)",
          flush=True,
      )

  # Weighted forward passes depend on regime weights.
  on_label = f"{model_prefix}_weights_on"
  for regime in regimes:
    if verbose:
      print(f"[{on_label} | {regime}] starting...", flush=True)
    t0 = time.perf_counter()
    recs = []
    for X_ctx, y_ctx, w_raw in contexts:
      w_ctx = _weights_for_regime(y_ctx, w_raw, regime)
      pv, pt = _predict_tabfm_higgs(
          _fwd_weighted,
          state,
          X_ctx,
          y_ctx,
          w_ctx,
          split.X_val,
          split.X_test,
          T_pad=T_pad,
          H_pad=H_pad,
          query_chunk_size=query_chunk_size,
          weight_quantile=weight_quantile,
          weighted_preprocessing=weighted_preprocessing,
          softmax_temperature=softmax_temperature,
      )
      recs.append(
          evaluate_hep_predictions(
              split.y_val, pv, split.w_val, split.y_test, pt, split.w_test,
              regime=regime, b_reg=b_reg,
          )
      )
    res = _aggregate_metrics(recs)
    out[regime][on_label] = res
    if verbose:
      print(
          f"[{on_label} | {regime}] AMS={res['ams_val_thresh_mean']:.3f} "
          f"(orc {res['ams_oracle_mean']:.3f})  AUC={res['roc_auc_mean']:.4f}  "
          f"R50={res['bkg_rej_50_mean']:.1f}  ({time.perf_counter() - t0:.1f}s)",
          flush=True,
      )

  return out


def _eval_sklearn_baselines(
    split: HiggsSplit,
    contexts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    regimes: Sequence[str],
    *,
    b_reg: float,
    verbose: bool,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
  out: Dict[str, Dict[str, Dict[str, Any]]] = {r: {} for r in regimes}

  for name in ("logistic", "hgb"):
    def _make_clf():
      if name == "logistic":
        return LogisticRegression(max_iter=500)
      return HistGradientBoostingClassifier(max_iter=100, random_state=0)

    # Unweighted baseline cached across regimes.
    off_key = f"{name}_unweighted"
    cached_off: List[Tuple[np.ndarray, np.ndarray]] = []
    for X_ctx, y_ctx, _ in contexts:
      prep = WeightedPreprocessingPipeline()
      prep.fit(X_ctx, sample_weight=None)
      clf = _make_clf()
      clf.fit(prep.transform(X_ctx), y_ctx)
      cached_off.append((
          clf.predict_proba(prep.transform(split.X_val)),
          clf.predict_proba(prep.transform(split.X_test)),
      ))
    for regime in regimes:
      recs = [
          evaluate_hep_predictions(
              split.y_val, pv, split.w_val, split.y_test, pt, split.w_test,
              regime=regime, b_reg=b_reg,
          )
          for pv, pt in cached_off
      ]
      out[regime][off_key] = _aggregate_metrics(recs)
      if verbose:
        res = out[regime][off_key]
        print(
            f"[{off_key} | {regime}] AMS={res['ams_val_thresh_mean']:.3f}  "
            f"AUC={res['roc_auc_mean']:.4f}  R50={res['bkg_rej_50_mean']:.1f}",
            flush=True,
        )

    # Weighted baseline per regime.
    on_key = f"{name}_weighted"
    for regime in regimes:
      recs = []
      for X_ctx, y_ctx, w_raw in contexts:
        w_ctx = _weights_for_regime(y_ctx, w_raw, regime)
        prep = WeightedPreprocessingPipeline()
        prep.fit(X_ctx, sample_weight=w_ctx)
        clf = _make_clf()
        clf.fit(prep.transform(X_ctx), y_ctx, sample_weight=w_ctx)
        pv = clf.predict_proba(prep.transform(split.X_val))
        pt = clf.predict_proba(prep.transform(split.X_test))
        recs.append(
            evaluate_hep_predictions(
                split.y_val, pv, split.w_val, split.y_test, pt, split.w_test,
                regime=regime, b_reg=b_reg,
            )
        )
      out[regime][on_key] = _aggregate_metrics(recs)
      if verbose:
        res = out[regime][on_key]
        print(
            f"[{on_key} | {regime}] AMS={res['ams_val_thresh_mean']:.3f}  "
            f"AUC={res['roc_auc_mean']:.4f}  R50={res['bkg_rej_50_mean']:.1f}",
            flush=True,
        )

  return out


def evaluate_higgs_benchmark(
    split: HiggsSplit,
    contexts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    pretrained_model: Optional[WeightedTabFM] = None,
    finetuned_model: Optional[WeightedTabFM] = None,
    regimes: Sequence[str] = ("class_balanced_phys", "raw_phys"),
    weight_quantile: Optional[float] = None,
    weighted_preprocessing: bool = True,
    pad_multiple: int = 128,
    query_chunk_size: int = 512,
    softmax_temperature: float = 0.9,
    b_reg: float = 10.0,
    include_baselines: bool = True,
    verbose: bool = False,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
  """Run the HiggsML 2x2 ablation across weighting regimes."""
  report: Dict[str, Dict[str, Dict[str, Any]]] = {r: {} for r in regimes}
  if pretrained_model is not None:
    pt_res = _eval_tabfm_model(
        pretrained_model,
        "pretrained",
        split,
        contexts,
        regimes,
        weight_quantile=weight_quantile,
        weighted_preprocessing=weighted_preprocessing,
        pad_multiple=pad_multiple,
        query_chunk_size=query_chunk_size,
        softmax_temperature=softmax_temperature,
        b_reg=b_reg,
        verbose=verbose,
    )
    for r, methods in pt_res.items():
      report[r].update(methods)

  if finetuned_model is not None:
    ft_res = _eval_tabfm_model(
        finetuned_model,
        "finetuned",
        split,
        contexts,
        regimes,
        weight_quantile=weight_quantile,
        weighted_preprocessing=weighted_preprocessing,
        pad_multiple=pad_multiple,
        query_chunk_size=query_chunk_size,
        softmax_temperature=softmax_temperature,
        b_reg=b_reg,
        verbose=verbose,
    )
    for r, methods in ft_res.items():
      report[r].update(methods)

  if include_baselines:
    bl_res = _eval_sklearn_baselines(
        split, contexts, regimes, b_reg=b_reg, verbose=verbose
    )
    for r, methods in bl_res.items():
      report[r].update(methods)

  return report


def _fmt_val(mean: float, std: float, fmt: str) -> str:
  if math.isinf(mean):
    return "inf"
  if math.isnan(mean):
    return "nan"
  return f"{mean:{fmt}} ± {std:{fmt}}"


def format_higgs_table(report: Dict[str, Dict[str, Dict[str, Any]]]) -> str:
  """Render one Markdown summary table per weighting regime."""
  if not report:
    return "(empty report)"
  sections: List[str] = []
  for regime, methods in report.items():
    lines = [
        f"### Regime: {regime}",
        "| Method | AMS (val τ) | AMS (oracle) | wROC-AUC | Bkg Rej @ 50% | wLogLoss |",
        "|---|---|---|---|---|---|",
    ]
    for method, d in methods.items():
      lines.append(
          f"| {method} "
          f"| {_fmt_val(d['ams_val_thresh_mean'], d['ams_val_thresh_std'], '.3f')} "
          f"| {_fmt_val(d['ams_oracle_mean'], d['ams_oracle_std'], '.3f')} "
          f"| {_fmt_val(d['roc_auc_mean'], d['roc_auc_std'], '.4f')} "
          f"| {_fmt_val(d['bkg_rej_50_mean'], d['bkg_rej_50_std'], '.1f')} "
          f"| {_fmt_val(d['log_loss_mean'], d['log_loss_std'], '.4f')} |"
      )
    for label, lhs, rhs in (
        ("delta (ft_on - ft_off)", "finetuned_weights_on", "finetuned_weights_off"),
        ("delta (ft_on - pt_off)", "finetuned_weights_on", "pretrained_weights_off"),
    ):
      if lhs in methods and rhs in methods:
        a = methods[lhs]
        b = methods[rhs]
        r_diff = (
            a["bkg_rej_50_mean"] - b["bkg_rej_50_mean"]
            if (math.isfinite(a["bkg_rej_50_mean"]) and math.isfinite(b["bkg_rej_50_mean"]))
            else float("nan")
        )
        lines.append(
            f"| {label} "
            f"| {a['ams_val_thresh_mean'] - b['ams_val_thresh_mean']:+.3f} "
            f"| {a['ams_oracle_mean'] - b['ams_oracle_mean']:+.3f} "
            f"| {a['roc_auc_mean'] - b['roc_auc_mean']:+.4f} "
            f"| {r_diff:+.1f} "
            f"| {a['log_loss_mean'] - b['log_loss_mean']:+.4f} |"
        )
    sections.append("\n".join(lines))
  return "\n\n".join(sections)
