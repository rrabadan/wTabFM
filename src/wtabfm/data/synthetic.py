"""Synthetic weighted classification task generator for wTabFM.

Implements Section 2.1.1 & 4.1 of WeightedPFN (arXiv:2611.29789):
- Complete-data priors ``(X, Y) ~ P_o`` with ``n in [128, 1024]``, ``d in [4, 16]``,
  and diverse covariate/conditional-class distributions (SCM/MLP, class-conditional
  mixtures, polynomial/tree-cut interactions).
- Missingness mechanisms ``pi_S(Z)``: ``X+Y`` (40%), ``Y-only`` (40%),
  ``X-only`` (10%), ``MCAR`` (10%).
- Weight sources: oracle (``1 / pi_S``), perturbed, and fast cross-fitted estimated.
- Optional ``hep_weight_mix`` for binary signal/background tasks with latent
  subprocess/kinematic weights spanning orders of magnitude and occasional exact zeros.
- Fixed-shape batch collation (``collate_tasks``) with weighted column scaling to
  eliminate XLA/TPU recompilation.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from wtabfm.preprocessing import WeightedPreprocessingPipeline
from wtabfm.weights import effective_weights_from_log, process_weights


@dataclasses.dataclass(frozen=True)
class SyntheticTaskConfig:
  min_rows: int = 128
  max_rows: int = 1024
  min_features: int = 4
  max_features: int = 16
  min_classes: int = 2
  max_classes: int = 10
  binary_prob: float = 0.5
  context_fraction: float = 0.7
  min_complete_rows: int = 32
  mechanism_probs: Tuple[Tuple[str, float], ...] = (
      ("X+Y", 0.4),
      ("Y-only", 0.4),
      ("X-only", 0.1),
      ("MCAR", 0.1),
  )
  weight_source_probs: Tuple[Tuple[str, float], ...] = (
      ("oracle", 0.4),
      ("perturbed", 0.35),
      ("estimated", 0.25),
  )
  pi_min: float = 0.08
  pi_max: float = 0.95
  hep_weight_mix: float = 0.0
  hep_zero_weight_prob: float = 0.03
  include_oracle_eval: bool = False
  oracle_eval_size: int = 256


@dataclasses.dataclass
class SyntheticTask:
  X_ctx: np.ndarray  # (n_ctx, d) float32
  y_ctx: np.ndarray  # (n_ctx,) int32
  w_ctx: np.ndarray  # (n_ctx,) float32
  X_qry: np.ndarray  # (n_qry, d) float32
  y_qry: np.ndarray  # (n_qry,) int32
  w_qry: np.ndarray  # (n_qry,) float32
  n_classes: int
  mechanism: str
  weight_source: str
  X_oracle: Optional[np.ndarray] = None  # (n_oracle, d) float32
  y_oracle: Optional[np.ndarray] = None  # (n_oracle,) int32


def _sigmoid(x: np.ndarray) -> np.ndarray:
  return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
  shifted = logits - np.max(logits, axis=-1, keepdims=True)
  exp_l = np.exp(shifted)
  return exp_l / np.sum(exp_l, axis=-1, keepdims=True)


def _sample_choice(
    rng: np.random.Generator,
    pairs: Tuple[Tuple[str, float], ...],
) -> str:
  names = [p[0] for p in pairs]
  probs = np.asarray([p[1] for p in pairs], dtype=np.float64)
  probs = probs / np.sum(probs)
  return str(rng.choice(names, p=probs))


def _sample_covariates(
    rng: np.random.Generator,
    n: int,
    d: int,
    dist_kind: Optional[str] = None,
) -> np.ndarray:
  if dist_kind is None:
    dist_kind = str(rng.choice(["gaussian", "student_t", "skewed", "gmm"]))

  if dist_kind == "gaussian":
    A = rng.normal(0.0, 1.0, size=(d, d))
    cov = A @ A.T / d + 0.2 * np.eye(d)
    L = np.linalg.cholesky(cov)
    X = rng.normal(size=(n, d)) @ L.T
  elif dist_kind == "student_t":
    df = float(rng.uniform(3.0, 6.0))
    A = rng.normal(0.0, 1.0, size=(d, d))
    cov = A @ A.T / d + 0.2 * np.eye(d)
    L = np.linalg.cholesky(cov)
    X = rng.standard_t(df=df, size=(n, d)) @ L.T
  elif dist_kind == "skewed":
    X = rng.normal(size=(n, d))
    skew_idx = rng.random(d) < 0.6
    if np.any(skew_idx):
      scale = rng.uniform(0.4, 0.9)
      X[:, skew_idx] = np.exp(scale * np.clip(X[:, skew_idx], -3.0, 3.0))
  else:  # gmm
    n_comp = int(rng.integers(2, 5))
    centers = rng.normal(0.0, 1.5, size=(n_comp, d))
    weights = rng.dirichlet(np.ones(n_comp))
    comp = rng.choice(n_comp, size=n, p=weights)
    spread = rng.uniform(0.5, 1.2, size=(n_comp, d))
    X = centers[comp] + rng.normal(size=(n, d)) * spread[comp]

  mean = np.mean(X, axis=0, keepdims=True)
  std = np.std(X, axis=0, keepdims=True) + 1e-6
  return np.clip((X - mean) / std, -10.0, 10.0).astype(np.float64)


def _make_label_sampler(
    rng: np.random.Generator,
    d: int,
    n_classes: int,
):
  """Create a reusable callable ``fn(X) -> probs (N, K)`` representing ``P_o(Y|X)``."""
  rule_kind = str(rng.choice(["mlp", "mixture", "poly_cut"]))
  temp = float(rng.uniform(0.6, 1.8))

  if rule_kind == "mlp":
    h1 = int(rng.integers(12, 33))
    h2 = int(rng.integers(8, 25))
    W1 = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, h1)) * rng.uniform(1.0, 2.2)
    b1 = rng.normal(0.0, 0.4, size=(h1,))
    W2 = rng.normal(0.0, 1.0 / np.sqrt(h1), size=(h1, h2)) * rng.uniform(1.0, 2.0)
    b2 = rng.normal(0.0, 0.3, size=(h2,))
    W3 = rng.normal(0.0, 1.0 / np.sqrt(h2), size=(h2, n_classes)) * rng.uniform(1.2, 2.5)
    b3 = rng.normal(0.0, 0.4, size=(n_classes,))
    act1 = str(rng.choice(["tanh", "relu", "sin"]))
    act2 = str(rng.choice(["tanh", "relu", "sq"]))

    def _act(z: np.ndarray, kind: str) -> np.ndarray:
      if kind == "tanh":
        return np.tanh(z)
      if kind == "relu":
        return np.maximum(z, 0.0)
      if kind == "sin":
        return np.sin(z)
      return np.clip(z * z, 0.0, 9.0) * 0.25

    def fn(X: np.ndarray) -> np.ndarray:
      z = _act(X @ W1 + b1, act1)
      z = _act(z @ W2 + b2, act2)
      logits = (z @ W3 + b3) / temp
      return _softmax(logits)

    return fn

  if rule_kind == "mixture":
    centers = rng.normal(0.0, 1.1, size=(n_classes, d))
    inv_var = rng.uniform(0.3, 1.1, size=(n_classes, d))
    log_prior = np.log(rng.dirichlet(np.full(n_classes, 2.0)))

    def fn(X: np.ndarray) -> np.ndarray:
      diff = X[:, None, :] - centers[None, :, :]
      logits = -0.5 * np.sum(diff * diff * inv_var[None, :, :], axis=-1)
      logits = (logits + log_prior[None, :]) / temp
      return _softmax(logits)

    return fn

  # poly_cut: linear + pairwise interactions + threshold cuts
  lin_w = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, n_classes)) * rng.uniform(0.8, 2.0)
  n_inter = min(6, d * (d - 1) // 2)
  pairs = [(int(rng.integers(0, d)), int(rng.integers(0, d))) for _ in range(n_inter)]
  inter_w = rng.normal(0.0, 0.7, size=(n_inter, n_classes))
  cut_cols = rng.integers(0, d, size=min(4, d))
  cut_vals = rng.normal(0.0, 0.8, size=(len(cut_cols),))
  cut_w = rng.normal(0.0, 1.0, size=(len(cut_cols), n_classes))
  bias = rng.normal(0.0, 0.4, size=(n_classes,))

  def fn(X: np.ndarray) -> np.ndarray:
    logits = X @ lin_w + bias[None, :]
    for idx, (i, j) in enumerate(pairs):
      logits += (X[:, i] * X[:, j])[:, None] * inter_w[idx][None, :]
    for idx, (c, t) in enumerate(zip(cut_cols, cut_vals)):
      logits += (X[:, c] > t).astype(np.float64)[:, None] * cut_w[idx][None, :]
    return _softmax(logits / temp)

  return fn


def _sample_labels(rng: np.random.Generator, probs: np.ndarray) -> np.ndarray:
  cdf = np.cumsum(probs, axis=-1)
  cdf[:, -1] = 1.0
  u = rng.random((probs.shape[0], 1))
  return np.argmax(u <= cdf, axis=-1).astype(np.int32)


def _compute_observation_probs(
    rng: np.random.Generator,
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    mechanism: str,
    pi_min: float,
    pi_max: float,
    slope_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
  """Return ``(pi_S, Z_features)`` for the requested missingness mechanism."""
  n, d = X.shape
  if mechanism == "MCAR":
    p_const = float(rng.uniform(max(0.35, pi_min), min(0.9, pi_max)))
    return np.full(n, p_const, dtype=np.float64), np.empty((n, 0), dtype=np.float64)

  if mechanism == "Y-only":
    class_logits = rng.normal(0.0, 1.4 * slope_scale, size=(n_classes,))
    # Center slightly so average retention stays healthy.
    class_logits -= np.mean(class_logits)
    shift = float(rng.uniform(-0.2, 0.7))
    raw = class_logits[y] + shift
    y_oh = np.eye(n_classes, dtype=np.float64)[y]
    return np.clip(_sigmoid(raw), pi_min, pi_max), y_oh

  n_sel = int(rng.integers(1, max(2, min(4, d + 1))))
  sel_cols = rng.choice(d, size=n_sel, replace=False)
  X_sel = X[:, sel_cols]
  beta = rng.normal(0.0, 1.0 * slope_scale, size=(n_sel,))
  x_term = X_sel @ beta / np.sqrt(n_sel)

  if mechanism == "X-only":
    shift = float(rng.uniform(-0.1, 0.8))
    raw = x_term + shift
    return np.clip(_sigmoid(raw), pi_min, pi_max), X_sel

  # X+Y
  class_logits = rng.normal(0.0, 1.3 * slope_scale, size=(n_classes,))
  class_logits -= np.mean(class_logits)
  shift = float(rng.uniform(-0.1, 0.8))
  raw = x_term + class_logits[y] + shift
  y_oh = np.eye(n_classes, dtype=np.float64)[y]
  Z = np.concatenate([X_sel, y_oh], axis=-1)
  return np.clip(_sigmoid(raw), pi_min, pi_max), Z


def _estimate_propensity_weights(
    rng: np.random.Generator,
    Z: np.ndarray,
    S: np.ndarray,
    pi_min: float,
    pi_max: float,
) -> Optional[np.ndarray]:
  """Fast 3-fold cross-fitted IPW estimate using LogisticRegression."""
  if Z.shape[1] == 0:
    p_hat = float(np.clip(np.mean(S), pi_min, pi_max))
    return np.full(int(np.sum(S)), 1.0 / p_hat, dtype=np.float64)

  counts = np.bincount(S.astype(np.int32), minlength=2)
  if np.min(counts) < 3:
    return None

  n_splits = 3
  skf = StratifiedKFold(
      n_splits=n_splits,
      shuffle=True,
      random_state=int(rng.integers(0, 2**31 - 1)),
  )
  pi_hat = np.empty(len(S), dtype=np.float64)
  for tr_idx, va_idx in skf.split(Z, S):
    if len(np.unique(S[tr_idx])) < 2:
      pi_hat[va_idx] = float(np.mean(S[tr_idx]))
      continue
    clf = LogisticRegression(max_iter=200)
    clf.fit(Z[tr_idx], S[tr_idx])
    pi_hat[va_idx] = clf.predict_proba(Z[va_idx])[:, 1]

  pi_hat = np.clip(pi_hat, pi_min, pi_max)
  return 1.0 / pi_hat[S == 1]


def _generate_hep_style_task(
    rng: np.random.Generator,
    config: SyntheticTaskConfig,
) -> SyntheticTask:
  """Generate a binary signal/background task with HEP-like wide non-negative weights.

  Models multiple background/signal sub-processes with distinct kinematic distributions
  and cross-section weights spanning 10^2-10^4x, plus occasional zero-weight events.
  """
  n_raw = int(rng.integers(config.min_rows, config.max_rows + 1))
  d = int(rng.integers(config.min_features, config.max_features + 1))
  n_classes = 2

  # Signal: localized peak; Background: mixture of 3 sub-processes with distinct weights.
  sig_center = rng.normal(0.6, 0.4, size=(d,))
  sig_scale = rng.uniform(0.5, 1.0, size=(d,))
  bkg_centers = rng.normal(-0.3, 0.9, size=(3, d))
  bkg_scales = rng.uniform(0.7, 1.4, size=(3, d))

  # Physical cross-section shares (target P_o) vs unweighted MC generation shares.
  phys_sub_w = np.array([0.05, 0.35, 0.60], dtype=np.float64)
  mc_sub_w = rng.dirichlet(np.array([2.0, 2.0, 2.0]))
  phys_sig_frac = float(rng.uniform(0.25, 0.6))
  mc_sig_frac = float(rng.uniform(0.15, 0.7))

  # Event-level cross-section ratios W_phys / W_mc (can span 10^2-10^3x).
  log_scale_spread = float(rng.uniform(1.0, 3.0))
  sub_weight_mult = np.exp(
      rng.uniform(-log_scale_spread * 0.5, log_scale_spread * 0.5, size=(3,))
  )
  sig_weight_mult = float(phys_sig_frac / mc_sig_frac)

  def _draw_mc(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_sig = rng.random(n) < mc_sig_frac
    X = np.empty((n, d), dtype=np.float64)
    w = np.empty(n, dtype=np.float64)
    n_sig = int(np.sum(is_sig))
    if n_sig > 0:
      X[is_sig] = sig_center + rng.normal(size=(n_sig, d)) * sig_scale
      w[is_sig] = sig_weight_mult * np.exp(rng.normal(0.0, 0.5, size=n_sig))
    n_bkg = n - n_sig
    if n_bkg > 0:
      comp = rng.choice(3, size=n_bkg, p=mc_sub_w)
      X[~is_sig] = bkg_centers[comp] + rng.normal(size=(n_bkg, d)) * bkg_scales[comp]
      base_w = (phys_sub_w[comp] / np.maximum(mc_sub_w[comp], 1e-3)) * sub_weight_mult[comp]
      w[~is_sig] = base_w * np.exp(rng.normal(0.0, 0.6, size=n_bkg))
    y = is_sig.astype(np.int32)
    # Optional zero-weight MC events.
    if config.hep_zero_weight_prob > 0.0:
      zero_mask = rng.random(n) < config.hep_zero_weight_prob
      if np.any(~zero_mask):
        w[zero_mask] = 0.0
    return X.astype(np.float32), y, w.astype(np.float32)

  X_all, y_all, w_all = _draw_mc(n_raw)
  perm = rng.permutation(n_raw)
  X_all, y_all, w_all = X_all[perm], y_all[perm], w_all[perm]

  n_ctx = max(16, int(round(config.context_fraction * n_raw)))
  n_ctx = min(n_ctx, n_raw - 8)
  # Ensure both classes and positive weight appear in context and query.
  for _ in range(10):
    if (
        len(np.unique(y_all[:n_ctx])) >= 2
        and len(np.unique(y_all[n_ctx:])) >= 1
        and np.any(w_all[:n_ctx] > 0)
        and np.any(w_all[n_ctx:] > 0)
    ):
      break
    perm = rng.permutation(n_raw)
    X_all, y_all, w_all = X_all[perm], y_all[perm], w_all[perm]

  X_oracle = None
  y_oracle = None
  if config.include_oracle_eval:
    no = config.oracle_eval_size
    is_sig_o = rng.random(no) < phys_sig_frac
    X_o = np.empty((no, d), dtype=np.float64)
    n_so = int(np.sum(is_sig_o))
    if n_so > 0:
      X_o[is_sig_o] = sig_center + rng.normal(size=(n_so, d)) * sig_scale
    n_bo = no - n_so
    if n_bo > 0:
      # Normalize weighted subprocess mixture for physical target distribution.
      p_sub = phys_sub_w * sub_weight_mult
      p_sub = p_sub / np.sum(p_sub)
      comp_o = rng.choice(3, size=n_bo, p=p_sub)
      X_o[~is_sig_o] = bkg_centers[comp_o] + rng.normal(size=(n_bo, d)) * bkg_scales[comp_o]
    X_oracle = X_o.astype(np.float32)
    y_oracle = is_sig_o.astype(np.int32)

  return SyntheticTask(
      X_ctx=X_all[:n_ctx],
      y_ctx=y_all[:n_ctx],
      w_ctx=w_all[:n_ctx],
      X_qry=X_all[n_ctx:],
      y_qry=y_all[n_ctx:],
      w_qry=w_all[n_ctx:],
      n_classes=n_classes,
      mechanism="HEP",
      weight_source="oracle",
      X_oracle=X_oracle,
      y_oracle=y_oracle,
  )


def generate_task(
    rng: np.random.Generator,
    config: SyntheticTaskConfig = SyntheticTaskConfig(),
    *,
    mechanism: Optional[str] = None,
    weight_source: Optional[str] = None,
) -> SyntheticTask:
  """Generate one synthetic weighted classification task."""
  if mechanism == "HEP" or (
      mechanism is None
      and config.hep_weight_mix > 0.0
      and rng.random() < config.hep_weight_mix
  ):
    return _generate_hep_style_task(rng, config)

  mech = mechanism or _sample_choice(rng, config.mechanism_probs)
  wsrc = weight_source or _sample_choice(rng, config.weight_source_probs)

  n_raw = int(rng.integers(config.min_rows, config.max_rows + 1))
  d = int(rng.integers(config.min_features, config.max_features + 1))
  if rng.random() < config.binary_prob or config.max_classes == 2:
    n_classes = 2
  else:
    n_classes = int(rng.integers(max(3, config.min_classes), config.max_classes + 1))

  dist_kind = str(rng.choice(["gaussian", "student_t", "skewed", "gmm"]))
  label_fn = _make_label_sampler(rng, d, n_classes)

  # Generate complete data with at least 2 classes present.
  X_full = _sample_covariates(rng, n_raw, d, dist_kind=dist_kind)
  probs_full = label_fn(X_full)
  y_full = _sample_labels(rng, probs_full)
  if len(np.unique(y_full)) < 2:
    # Fallback balanced linear split to guarantee multi-class task.
    w_lin = rng.normal(size=(d, n_classes))
    y_full = _sample_labels(rng, _softmax(2.0 * (X_full @ w_lin)))

  # Apply missingness, softening slope if too few complete cases remain.
  slope_scale = 1.0
  chosen = None
  for _ in range(8):
    pi_S, Z = _compute_observation_probs(
        rng, X_full, y_full, n_classes, mech, config.pi_min, config.pi_max, slope_scale
    )
    S = (rng.random(n_raw) < pi_S).astype(np.int32)
    n_comp = int(np.sum(S))
    if n_comp >= config.min_complete_rows and len(np.unique(y_full[S == 1])) >= 2:
      chosen = (pi_S, Z, S)
      break
    slope_scale *= 0.65

  if chosen is None:
    pi_S = np.full(n_raw, 0.7, dtype=np.float64)
    Z = np.empty((n_raw, 0), dtype=np.float64)
    S = np.ones(n_raw, dtype=np.int32)
  else:
    pi_S, Z, S = chosen

  idx_comp = np.flatnonzero(S == 1)
  X_c = X_full[idx_comp]
  y_c = y_full[idx_comp]
  pi_c = pi_S[idx_comp]

  if wsrc == "oracle":
    w_c = 1.0 / pi_c
  elif wsrc == "perturbed":
    noise = rng.normal(0.0, 0.25, size=len(pi_c))
    pi_pert = np.clip(pi_c * np.exp(noise), config.pi_min, 1.0)
    w_c = 1.0 / pi_pert
  else:  # estimated
    est = _estimate_propensity_weights(rng, Z, S, config.pi_min, config.pi_max)
    if est is None:
      noise = rng.normal(0.0, 0.2, size=len(pi_c))
      w_c = 1.0 / np.clip(pi_c * np.exp(noise), config.pi_min, 1.0)
    else:
      w_c = est

  # Remap classes densely to 0..K_present-1 in case a rare class dropped out.
  uniq_classes = np.unique(y_c)
  y_c_mapped = np.searchsorted(uniq_classes, y_c).astype(np.int32)
  actual_n_classes = len(uniq_classes)

  perm = rng.permutation(len(X_c))
  X_c = X_c[perm]
  y_c_mapped = y_c_mapped[perm]
  w_c = w_c[perm]

  n_ctx = max(8, int(round(config.context_fraction * len(X_c))))
  n_ctx = min(n_ctx, len(X_c) - 4)
  for _ in range(8):
    if len(np.unique(y_c_mapped[:n_ctx])) >= 2:
      break
    perm = rng.permutation(len(X_c))
    X_c, y_c_mapped, w_c = X_c[perm], y_c_mapped[perm], w_c[perm]

  X_oracle = None
  y_oracle = None
  if config.include_oracle_eval:
    X_o = _sample_covariates(rng, config.oracle_eval_size, d, dist_kind=dist_kind)
    y_o = _sample_labels(rng, label_fn(X_o))
    # Keep only rows whose class appeared in the complete cases for clean scoring.
    keep = np.isin(y_o, uniq_classes)
    if np.sum(keep) >= 8:
      X_oracle = X_o[keep].astype(np.float32)
      y_oracle = np.searchsorted(uniq_classes, y_o[keep]).astype(np.int32)

  return SyntheticTask(
      X_ctx=X_c[:n_ctx].astype(np.float32),
      y_ctx=y_c_mapped[:n_ctx].astype(np.int32),
      w_ctx=w_c[:n_ctx].astype(np.float32),
      X_qry=X_c[n_ctx:].astype(np.float32),
      y_qry=y_c_mapped[n_ctx:].astype(np.int32),
      w_qry=w_c[n_ctx:].astype(np.float32),
      n_classes=actual_n_classes,
      mechanism=mech,
      weight_source=wsrc,
      X_oracle=X_oracle,
      y_oracle=y_oracle,
  )


def collate_tasks(
    tasks: List[SyntheticTask],
    *,
    max_rows: Optional[int] = None,
    max_features: Optional[int] = None,
    pad_multiple: int = 128,
    weight_quantile: Optional[float] = 0.8,
    weighted_preprocessing: bool = True,
) -> Dict[str, np.ndarray]:
  """Collate variable-size tasks into static-shape padded NumPy arrays for XLA/JAX.

  Applies weighted column preprocessing on each task's context rows before padding
  so training inputs match ``WeightedTabFMClassifier`` inference preprocessing.
  """
  if not tasks:
    raise ValueError("collate_tasks requires a non-empty list of tasks.")
  B = len(tasks)
  raw_max_t = max(len(t.X_ctx) + len(t.X_qry) for t in tasks)
  raw_max_d = max(t.X_ctx.shape[1] for t in tasks)
  T_target = max_rows if max_rows is not None else raw_max_t
  if T_target < raw_max_t:
    raise ValueError(
        f"max_rows={T_target} is smaller than longest task in batch ({raw_max_t})."
    )
  if pad_multiple > 1:
    T_pad = ((T_target - 1) // pad_multiple + 1) * pad_multiple
  else:
    T_pad = T_target
  H_pad = max_features if max_features is not None else raw_max_d
  if H_pad < raw_max_d:
    raise ValueError(
        f"max_features={H_pad} is smaller than widest task in batch ({raw_max_d})."
    )

  X = np.full((B, T_pad, H_pad), -100.0, dtype=np.float32)
  y = np.full((B, T_pad), -100.0, dtype=np.float32)
  targets = np.zeros((B, T_pad), dtype=np.int32)
  train_size = np.zeros((B,), dtype=np.int32)
  d_arr = np.zeros((B,), dtype=np.int32)
  ctx_log_weights = np.zeros((B, T_pad), dtype=np.float32)
  ctx_valid_mask = np.zeros((B, T_pad), dtype=np.bool_)
  qry_weights = np.zeros((B, T_pad), dtype=np.float32)
  qry_mask = np.zeros((B, T_pad), dtype=np.bool_)

  for b, task in enumerate(tasks):
    n_ctx = len(task.X_ctx)
    n_qry = len(task.X_qry)
    n_tot = n_ctx + n_qry
    d = task.X_ctx.shape[1]

    log_w, valid_mask = process_weights(task.w_ctx, weight_quantile=weight_quantile)
    eff_w = effective_weights_from_log(log_w, valid_mask)

    prep = WeightedPreprocessingPipeline()
    prep.fit(task.X_ctx, sample_weight=eff_w if weighted_preprocessing else None)
    X_ctx_p = prep.transform(task.X_ctx)
    X_qry_p = prep.transform(task.X_qry)

    X[b, :n_ctx, :d] = X_ctx_p
    X[b, n_ctx:n_tot, :d] = X_qry_p
    y[b, :n_ctx] = task.y_ctx.astype(np.float32)
    targets[b, n_ctx:n_tot] = task.y_qry.astype(np.int32)
    train_size[b] = n_ctx
    d_arr[b] = d
    ctx_log_weights[b, :n_ctx] = log_w
    ctx_valid_mask[b, :n_ctx] = valid_mask
    qry_weights[b, n_ctx:n_tot] = np.maximum(task.w_qry, 0.0).astype(np.float32)
    qry_mask[b, n_ctx:n_tot] = True

  return {
      "X": X,
      "y": y,
      "targets": targets,
      "train_size": train_size,
      "d": d_arr,
      "ctx_log_weights": ctx_log_weights,
      "ctx_valid_mask": ctx_valid_mask,
      "qry_weights": qry_weights,
      "qry_mask": qry_mask,
  }


def generate_eval_suite(
    num_tasks_per_mechanism: int = 16,
    seed: int = 1234,
    *,
    mechanisms: Tuple[str, ...] = ("X+Y", "Y-only", "X-only", "MCAR"),
    config: Optional[SyntheticTaskConfig] = None,
) -> Dict[str, List[SyntheticTask]]:
  """Generate a deterministic held-out suite grouped by missingness mechanism."""
  base_cfg = config or SyntheticTaskConfig(include_oracle_eval=True)
  rng = np.random.default_rng(seed)
  suite: Dict[str, List[SyntheticTask]] = {}
  for mech in mechanisms:
    suite[mech] = [
        generate_task(rng, base_cfg, mechanism=mech)
        for _ in range(num_tasks_per_mechanism)
    ]
  return suite
