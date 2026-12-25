"""Real-data TALENT / OpenML-CC18 missing-data classification benchmark.

Replicates Section 4.3 / Table 3 of WeightedPFN (arXiv:2611.29789):
- 5-fold stratified CV on real classification datasets (<=10 classes).
- Within each training fold, introduces missingness under ``X+Y``, ``Y-only``,
  ``X-only``, and ``MCAR`` with strong selection bias (configurable ``slope_scale``).
- Constructs inverse probability weights ``W_i = 1 / pi_hat(Z_i)`` via either:
  - ``"estimated"``: 5-fold cross-fitted ``HistGradientBoostingClassifier`` (or
    empirical class/constant probabilities for ``Y-only`` / ``MCAR``), or
  - ``"oracle"``: true ``1 / pi_S(Z_i)``.
- Keeps validation folds complete and reports per-dataset fold-averaged
  accuracy (%) and log-loss as ``mean +/- SD`` across datasets.
"""

from __future__ import annotations

import time
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from flax import nnx
from scipy.special import softmax
from sklearn.datasets import fetch_openml, load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

from wtabfm.data.synthetic import SyntheticTask
from wtabfm.eval import weighted_accuracy, weighted_log_loss, weighted_roc_auc
from wtabfm.model import WeightedTabFM
from wtabfm.preprocessing import WeightedPreprocessingPipeline
from wtabfm.weights import effective_weights_from_log, process_weights

# Verified OpenML-CC18 / TALENT classification datasets (all <= 10 classes).
OPENML_CC18_SUBSET: Tuple[Tuple[str, int], ...] = (
    ("credit-g", 31),
    ("diabetes", 37),
    ("spambase", 44),
    ("phoneme", 1489),
    ("banknote-authentication", 1462),
    ("wdbc", 1510),
    ("ionosphere", 59),
    ("sonar", 40),
    ("vehicle", 54),
    ("segment", 40984),
    ("blood-transfusion", 1464),
    ("kc2", 1063),
    ("pc1", 1068),
    ("qsar-biodeg", 1494),
    ("ilpd", 1480),
    ("balance-scale", 11),
    ("steel-plates-fault", 40982),
    ("climate-crashes", 40994),
    ("wine-quality-red", 40691),
    ("tic-tac-toe", 50),
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
  return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _round_up(n: int, multiple: int) -> int:
  m = max(int(multiple), 1)
  return ((n - 1) // m + 1) * m


def load_openml_datasets(
    max_datasets: int = 20,
    max_classes: int = 10,
    cache_dir: Optional[str] = None,
) -> List[Tuple[str, pd.DataFrame, np.ndarray]]:
  """Load up to ``max_datasets`` real classification datasets from OpenML-CC18."""
  loaded: List[Tuple[str, pd.DataFrame, np.ndarray]] = []
  for name, data_id in OPENML_CC18_SUBSET:
    if len(loaded) >= max_datasets:
      break
    try:
      ds = fetch_openml(
          data_id=data_id,
          as_frame=True,
          parser="auto",
          data_home=cache_dir,
      )
      X_df = ds.data
      if X_df is None or ds.target is None:
        continue
      y_raw = np.asarray(ds.target)
      valid_y = pd.notna(y_raw)
      X_df = X_df.loc[valid_y].reset_index(drop=True)
      y_raw = y_raw[valid_y]
      _, y_enc = np.unique(y_raw.astype(str), return_inverse=True)
      n_classes = int(np.max(y_enc) + 1) if len(y_enc) else 0
      if n_classes < 2 or n_classes > max_classes:
        continue
      loaded.append((name, X_df, y_enc.astype(np.int32)))
    except Exception as exc:  # pragma: no cover - network dependent
      print(f"[warn] Skipping OpenML dataset {name} (id={data_id}): {exc}")
  return loaded


def load_sklearn_builtin_datasets() -> List[Tuple[str, pd.DataFrame, np.ndarray]]:
  """Offline built-in classification datasets for unit tests and --tiny-smoke."""
  out: List[Tuple[str, pd.DataFrame, np.ndarray]] = []
  for name, loader in (
      ("breast_cancer", load_breast_cancer),
      ("wine", load_wine),
      ("iris", load_iris),
  ):
    ds = loader(as_frame=True)
    out.append((name, ds.data.reset_index(drop=True), np.asarray(ds.target, dtype=np.int32)))
  return out


def _encode_fold(
    X_tr_df: pd.DataFrame,
    X_va_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
  """Leakage-free numeric/categorical encoding fitted ONLY on the training fold."""
  X_tr = X_tr_df.copy()
  X_va = X_va_df.copy()
  cat_cols = [
      c for c in X_tr.columns
      if (
          not pd.api.types.is_numeric_dtype(X_tr[c].dtype)
          or pd.api.types.is_bool_dtype(X_tr[c].dtype)
      )
  ]
  if cat_cols:
    enc = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=np.nan,
    )
    X_tr_cat = X_tr[cat_cols].astype(object)
    X_va_cat = X_va[cat_cols].astype(object)
    X_tr[cat_cols] = enc.fit_transform(X_tr_cat)
    X_va[cat_cols] = enc.transform(X_va_cat)
  return (
      X_tr.to_numpy(dtype=np.float32, na_value=np.nan),
      X_va.to_numpy(dtype=np.float32, na_value=np.nan),
  )


def _standardize_for_selection(X_tr: np.ndarray) -> np.ndarray:
  X64 = np.asarray(X_tr, dtype=np.float64)
  finite = np.isfinite(X64)
  means = np.where(np.any(finite, axis=0), np.nanmean(np.where(finite, X64, np.nan), axis=0), 0.0)
  X_imp = np.where(finite, X64, means[None, :])
  stds = np.std(X_imp, axis=0)
  stds = np.where(stds > 1e-6, stds, 1.0)
  return np.clip((X_imp - means[None, :]) / stds[None, :], -5.0, 5.0)


def _stratified_cap(
    rng: np.random.Generator,
    y: np.ndarray,
    max_rows: int,
) -> np.ndarray:
  if len(y) <= max_rows:
    return np.arange(len(y), dtype=np.int32)
  classes, counts = np.unique(y, return_counts=True)
  raw_alloc = counts * (max_rows / len(y))
  alloc = np.maximum(np.floor(raw_alloc).astype(int), 1)
  # Adjust to match max_rows exactly.
  while int(np.sum(alloc)) > max_rows:
    idx_max = int(np.argmax(alloc))
    if alloc[idx_max] > 1:
      alloc[idx_max] -= 1
    else:
      break
  while int(np.sum(alloc)) < max_rows:
    deficit = raw_alloc - alloc
    # Only pick classes that still have spare samples.
    spare = counts - alloc
    deficit = np.where(spare > 0, deficit, -np.inf)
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


def _compute_real_obs_probs(
    rng: np.random.Generator,
    X_std: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    mechanism: str,
    pi_min: float,
    pi_max: float,
    slope_scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
  n, d = X_std.shape
  if mechanism == "MCAR":
    p_const = float(rng.uniform(max(0.35, pi_min), min(0.85, pi_max)))
    return np.full(n, p_const, dtype=np.float64), np.empty((n, 0), dtype=np.float64)

  if mechanism == "Y-only":
    # Strong alternating class bias so unweighted posteriors shift substantially.
    if n_classes == 2:
      sign = 1.0 if rng.random() < 0.5 else -1.0
      class_logits = np.array([-sign, sign], dtype=np.float64) * (1.25 * slope_scale)
    else:
      class_logits = rng.normal(0.0, 1.15 * slope_scale, size=(n_classes,))
      class_logits -= np.mean(class_logits)
    shift = float(rng.uniform(-0.2, 0.35))
    raw = class_logits[y] + shift
    y_oh = np.eye(n_classes, dtype=np.float64)[y]
    return np.clip(_sigmoid(raw), pi_min, pi_max), y_oh

  n_sel = int(rng.integers(1, max(2, min(5, d + 1))))
  sel_cols = rng.choice(d, size=n_sel, replace=False)
  X_sel = X_std[:, sel_cols]
  beta = rng.normal(0.0, 0.9 * slope_scale, size=(n_sel,))
  x_term = (X_sel @ beta) / np.sqrt(n_sel)

  if mechanism == "X-only":
    shift = float(rng.uniform(-0.1, 0.45))
    return np.clip(_sigmoid(x_term + shift), pi_min, pi_max), X_sel

  # X+Y
  if n_classes == 2:
    sign = 1.0 if rng.random() < 0.5 else -1.0
    class_logits = np.array([-sign, sign], dtype=np.float64) * (1.15 * slope_scale)
  else:
    class_logits = rng.normal(0.0, 1.05 * slope_scale, size=(n_classes,))
    class_logits -= np.mean(class_logits)
  shift = float(rng.uniform(-0.15, 0.4))
  y_oh = np.eye(n_classes, dtype=np.float64)[y]
  Z = np.concatenate([X_sel, y_oh], axis=-1)
  return np.clip(_sigmoid(x_term + class_logits[y] + shift), pi_min, pi_max), Z


def _estimate_weights_crossfit(
    rng: np.random.Generator,
    Z: np.ndarray,
    S: np.ndarray,
    y: np.ndarray,
    mechanism: str,
    pi_min: float,
    pi_max: float,
) -> np.ndarray:
  """5-fold cross-fitted IPW estimator for complete cases."""
  if mechanism == "MCAR" or Z.shape[1] == 0:
    p_hat = float(np.clip(np.mean(S), pi_min, pi_max))
    return np.full(int(np.sum(S)), 1.0 / p_hat, dtype=np.float64)

  if mechanism == "Y-only":
    # Empirical observation rate per class (exact nonparametric MLE for Y-only).
    p_global = float(np.clip(np.mean(S), pi_min, pi_max))
    pi_hat = np.full(len(S), p_global, dtype=np.float64)
    for cls in np.unique(y):
      mask = y == cls
      if np.sum(mask) >= 2:
        pi_hat[mask] = float(np.clip(np.mean(S[mask]), pi_min, pi_max))
    return 1.0 / pi_hat[S == 1]

  counts = np.bincount(S.astype(np.int32), minlength=2)
  n_splits = min(5, int(np.min(counts)))
  if n_splits < 2:
    p_hat = float(np.clip(np.mean(S), pi_min, pi_max))
    return np.full(int(np.sum(S)), 1.0 / p_hat, dtype=np.float64)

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
    clf = HistGradientBoostingClassifier(
        max_iter=60,
        max_depth=4,
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    clf.fit(Z[tr_idx], S[tr_idx])
    pi_hat[va_idx] = clf.predict_proba(Z[va_idx])[:, 1]
  pi_hat = np.clip(pi_hat, pi_min, pi_max)
  return 1.0 / pi_hat[S == 1]


def build_missing_data_tasks_for_dataset(
    name: str,
    X_df: pd.DataFrame,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    max_train_rows: int = 1024,
    mechanisms: Sequence[str] = ("X+Y", "Y-only", "X-only", "MCAR"),
    weight_mode: str = "estimated",
    slope_scale: float = 2.2,
    pi_min: float = 0.06,
    pi_max: float = 0.95,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, SyntheticTask]]]:
  """Create ``(dataset_name, SyntheticTask)`` entries per mechanism via stratified CV."""
  if weight_mode not in ("estimated", "oracle"):
    raise ValueError(f"weight_mode must be 'estimated' or 'oracle', got {weight_mode!r}.")
  y_arr = np.asarray(y, dtype=np.int32)
  classes = np.unique(y_arr)
  n_classes = len(classes)
  if n_classes < 2:
    raise ValueError(f"Dataset {name!r} needs at least 2 classes.")
  min_count = int(np.min(np.bincount(y_arr)))
  eff_folds = min(n_folds, min_count)
  if eff_folds < 2:
    raise ValueError(f"Dataset {name!r} has too few samples per class for CV.")

  skf = StratifiedKFold(n_splits=eff_folds, shuffle=True, random_state=seed)
  rng = np.random.default_rng(seed + zlib.crc32(name.encode("utf-8")) % 100_000)
  out: Dict[str, List[Tuple[str, SyntheticTask]]] = {m: [] for m in mechanisms}

  for tr_idx, va_idx in skf.split(X_df, y_arr):
    X_tr_raw, X_va_raw = _encode_fold(X_df.iloc[tr_idx], X_df.iloc[va_idx])
    y_tr_raw = y_arr[tr_idx]
    y_va = y_arr[va_idx]

    keep_idx = _stratified_cap(rng, y_tr_raw, max_train_rows)
    X_tr = X_tr_raw[keep_idx]
    y_tr = y_tr_raw[keep_idx]
    X_tr_std = _standardize_for_selection(X_tr)

    for mech in mechanisms:
      cur_scale = float(slope_scale)
      chosen = None
      for _ in range(10):
        pi_S, Z = _compute_real_obs_probs(
            rng, X_tr_std, y_tr, n_classes, mech, pi_min, pi_max, cur_scale
        )
        S = (rng.random(len(y_tr)) < pi_S).astype(np.int32)
        if int(np.sum(S)) >= 16 and len(np.unique(y_tr[S == 1])) >= 2:
          chosen = (pi_S, Z, S)
          break
        cur_scale *= 0.65

      if chosen is None:
        pi_S = np.full(len(y_tr), 0.75, dtype=np.float64)
        Z = np.empty((len(y_tr), 0), dtype=np.float64)
        S = np.ones(len(y_tr), dtype=np.int32)
      else:
        pi_S, Z, S = chosen

      idx_c = np.flatnonzero(S == 1)
      if weight_mode == "oracle":
        w_c = 1.0 / pi_S[idx_c]
      else:
        w_c = _estimate_weights_crossfit(rng, Z, S, y_tr, mech, pi_min, pi_max)

      ones_va = np.ones(len(y_va), dtype=np.float32)
      task = SyntheticTask(
          X_ctx=X_tr[idx_c].astype(np.float32),
          y_ctx=y_tr[idx_c].astype(np.int32),
          w_ctx=w_c.astype(np.float32),
          X_qry=X_va_raw.astype(np.float32),
          y_qry=y_va.astype(np.int32),
          w_qry=ones_va,
          n_classes=n_classes,
          mechanism=mech,
          weight_source=weight_mode,
          X_oracle=X_va_raw.astype(np.float32),
          y_oracle=y_va.astype(np.int32),
      )
      out[mech].append((name, task))

  return out


def build_talent_suite(
    datasets: Sequence[Tuple[str, pd.DataFrame, np.ndarray]],
    *,
    n_folds: int = 5,
    max_train_rows: int = 1024,
    mechanisms: Sequence[str] = ("X+Y", "Y-only", "X-only", "MCAR"),
    weight_mode: str = "estimated",
    slope_scale: float = 2.2,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, SyntheticTask]]]:
  """Build combined benchmark suite keyed by mechanism across all datasets."""
  suite: Dict[str, List[Tuple[str, SyntheticTask]]] = {m: [] for m in mechanisms}
  for ds_idx, (name, X_df, y) in enumerate(datasets):
    per_ds = build_missing_data_tasks_for_dataset(
        name,
        X_df,
        y,
        n_folds=n_folds,
        max_train_rows=max_train_rows,
        mechanisms=mechanisms,
        weight_mode=weight_mode,
        slope_scale=slope_scale,
        seed=seed + ds_idx * 97,
    )
    for mech in mechanisms:
      suite[mech].extend(per_ds[mech])
  return suite


def _aggregate_by_dataset(
    records: List[Tuple[str, float, float, float]],
) -> Dict[str, Any]:
  """Average fold metrics per dataset first, then compute mean +/- SD across datasets."""
  by_ds: Dict[str, List[Tuple[float, float, float]]] = {}
  for name, acc, ll, auc in records:
    by_ds.setdefault(name, []).append((acc, ll, auc))
  ds_accs = []
  ds_lls = []
  ds_aucs = []
  per_dataset: Dict[str, Dict[str, float]] = {}
  for name, vals in by_ds.items():
    a = float(np.nanmean([v[0] for v in vals]))
    l = float(np.nanmean([v[1] for v in vals]))
    u = float(np.nanmean([v[2] for v in vals]))
    ds_accs.append(a)
    ds_lls.append(l)
    ds_aucs.append(u)
    per_dataset[name] = {"acc": a, "log_loss": l, "roc_auc": u}
  return {
      "acc_mean": float(np.nanmean(ds_accs)) if ds_accs else float("nan"),
      "acc_std": float(np.nanstd(ds_accs)) if ds_accs else float("nan"),
      "ll_mean": float(np.nanmean(ds_lls)) if ds_lls else float("nan"),
      "ll_std": float(np.nanstd(ds_lls)) if ds_lls else float("nan"),
      "auc_mean": float(np.nanmean(ds_aucs)) if ds_aucs else float("nan"),
      "n_datasets": len(by_ds),
      "per_dataset": per_dataset,
  }


def _compute_static_pad(
    suite: Dict[str, List[Tuple[str, SyntheticTask]]],
    pad_multiple: int,
    max_query_chunk: int = 512,
) -> Tuple[int, int]:
  max_t = 1
  max_h = 1
  for entries in suite.values():
    for _, task in entries:
      max_t = max(max_t, len(task.X_ctx) + min(len(task.X_qry), max_query_chunk))
      max_h = max(max_h, task.X_ctx.shape[1])
  return _round_up(max_t, pad_multiple), max_h


def _eval_tabfm_variant(
    model: WeightedTabFM,
    suite: Dict[str, List[Tuple[str, SyntheticTask]]],
    *,
    use_weights: bool,
    weight_quantile: Optional[float],
    weighted_preprocessing: bool,
    pad_multiple: int,
    softmax_temperature: float = 0.9,
    label: str = "tabfm",
    verbose: bool = False,
) -> Dict[str, Dict[str, Any]]:
  T_pad, H_pad = _compute_static_pad(suite, pad_multiple)
  graphdef, state = nnx.split(model)
  temp = max(float(softmax_temperature), 1e-6)

  @jax.jit
  def _fwd_weighted(st, X, y, ts, d, lw, vm):
    m = nnx.merge(graphdef, st, copy=True)
    return m(X, y, train_size=ts, d=d, sample_log_weights=lw, sample_valid_mask=vm)

  @jax.jit
  def _fwd_unweighted(st, X, y, ts, d):
    m = nnx.merge(graphdef, st, copy=True)
    return m(X, y, train_size=ts, d=d)

  if verbose:
    print(f"[{label}] starting (pad T={T_pad}, H={H_pad})...", flush=True)

  out: Dict[str, Dict[str, Any]] = {}
  for mech, entries in suite.items():
    t0 = time.perf_counter()
    records: List[Tuple[str, float, float, float]] = []
    for ds_name, task in entries:
      classes = np.unique(task.y_ctx)
      n_cls = len(classes)
      y_enc = np.searchsorted(classes, task.y_ctx).astype(np.int32)
      if use_weights:
        log_w, valid_mask = process_weights(task.w_ctx, weight_quantile=weight_quantile)
        eff_w = effective_weights_from_log(log_w, valid_mask)
      else:
        log_w, valid_mask, eff_w = None, None, None

      prep = WeightedPreprocessingPipeline()
      prep.fit(task.X_ctx, sample_weight=eff_w if (weighted_preprocessing and eff_w is not None) else None)
      X_ctx_p = prep.transform(task.X_ctx)
      X_va_p = prep.transform(task.X_qry)

      if n_cls == 1:
        q_probs = np.ones((len(X_va_p), 1), dtype=np.float64)
      else:
        n_train = len(X_ctx_p)
        d_val = X_ctx_p.shape[1]
        eff_chunk = max(T_pad - n_train, 1)
        chunks = []
        for start in range(0, len(X_va_p), eff_chunk):
          chunk = X_va_p[start : start + eff_chunk]
          n_q = len(chunk)
          T_full = n_train + n_q
          cur_T = T_pad if T_full <= T_pad else _round_up(T_full, pad_multiple)
          X_cat = np.full((1, cur_T, H_pad), -100.0, dtype=np.float32)
          X_cat[0, :n_train, :d_val] = X_ctx_p
          X_cat[0, n_train:T_full, :d_val] = chunk
          y_cat = np.full((1, cur_T), -100.0, dtype=np.float32)
          y_cat[0, :n_train] = y_enc.astype(np.float32)
          ts_arr = jnp.asarray([n_train], dtype=jnp.int32)
          d_arr = jnp.asarray([d_val], dtype=jnp.int32)
          if log_w is not None and valid_mask is not None:
            lw_pad = np.zeros((1, cur_T), dtype=np.float32)
            lw_pad[0, :n_train] = log_w
            vm_pad = np.zeros((1, cur_T), dtype=np.bool_)
            vm_pad[0, :n_train] = valid_mask
            logits = _fwd_weighted(
                state, jnp.asarray(X_cat), jnp.asarray(y_cat),
                ts_arr, d_arr, jnp.asarray(lw_pad), jnp.asarray(vm_pad),
            )
          else:
            logits = _fwd_unweighted(
                state, jnp.asarray(X_cat), jnp.asarray(y_cat), ts_arr, d_arr
            )
          q_logits = np.asarray(jax.device_get(logits[0, n_train:T_full, :n_cls]), dtype=np.float64)
          chunks.append(softmax(q_logits / temp, axis=-1))
        q_probs = np.concatenate(chunks, axis=0)

      probs_full = np.zeros((len(task.y_qry), task.n_classes), dtype=np.float64)
      probs_full[:, classes] = q_probs
      preds = np.argmax(probs_full, axis=-1)
      records.append((
          ds_name,
          weighted_accuracy(task.y_qry, preds, None),
          weighted_log_loss(task.y_qry, probs_full, None),
          weighted_roc_auc(task.y_qry, probs_full, None),
      ))
    res = _aggregate_by_dataset(records)
    out[mech] = res
    if verbose:
      print(
          f"[{label}] {mech:6s}: acc={100.0 * res['acc_mean']:.2f} ± {100.0 * res['acc_std']:.2f}%  "
          f"ll={res['ll_mean']:.3f}  ({time.perf_counter() - t0:.1f}s)",
          flush=True,
      )
  return out


def _eval_sklearn_variant(
    suite: Dict[str, List[Tuple[str, SyntheticTask]]],
    baseline_name: str,
    *,
    use_weights: bool,
) -> Dict[str, Dict[str, Any]]:
  out: Dict[str, Dict[str, Any]] = {}
  for mech, entries in suite.items():
    records: List[Tuple[str, float, float, float]] = []
    for ds_name, task in entries:
      prep = WeightedPreprocessingPipeline()
      sw = task.w_ctx if use_weights else None
      prep.fit(task.X_ctx, sample_weight=sw)
      X_tr = prep.transform(task.X_ctx)
      X_va = prep.transform(task.X_qry)
      if baseline_name == "logistic":
        clf = LogisticRegression(max_iter=500)
      elif baseline_name == "hgb":
        clf = HistGradientBoostingClassifier(max_iter=100, random_state=0)
      else:
        raise ValueError(f"Unknown baseline {baseline_name!r}.")
      clf.fit(X_tr, task.y_ctx, sample_weight=sw)
      classes = np.asarray(clf.classes_, dtype=np.int32)
      probs_full = np.zeros((len(task.y_qry), task.n_classes), dtype=np.float64)
      probs_full[:, classes] = clf.predict_proba(X_va)
      preds = np.argmax(probs_full, axis=-1)
      records.append((
          ds_name,
          weighted_accuracy(task.y_qry, preds, None),
          weighted_log_loss(task.y_qry, probs_full, None),
          weighted_roc_auc(task.y_qry, probs_full, None),
      ))
    out[mech] = _aggregate_by_dataset(records)
  return out


def evaluate_talent_benchmark(
    suite: Dict[str, List[Tuple[str, SyntheticTask]]],
    *,
    pretrained_model: Optional[WeightedTabFM] = None,
    finetuned_model: Optional[WeightedTabFM] = None,
    weight_quantile: Optional[float] = 0.8,
    weighted_preprocessing: bool = True,
    pad_multiple: int = 128,
    include_baselines: bool = True,
    verbose: bool = False,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
  """Run the WeightedPFN Table-3 style 2x2 ablation on real missing-data tasks."""
  report: Dict[str, Dict[str, Dict[str, Any]]] = {}
  if pretrained_model is not None:
    report["pretrained_weights_off"] = _eval_tabfm_variant(
        pretrained_model, suite, use_weights=False,
        weight_quantile=weight_quantile, weighted_preprocessing=weighted_preprocessing,
        pad_multiple=pad_multiple, label="pretrained_weights_off", verbose=verbose,
    )
    report["pretrained_weights_on"] = _eval_tabfm_variant(
        pretrained_model, suite, use_weights=True,
        weight_quantile=weight_quantile, weighted_preprocessing=weighted_preprocessing,
        pad_multiple=pad_multiple, label="pretrained_weights_on", verbose=verbose,
    )
  if finetuned_model is not None:
    report["finetuned_weights_off"] = _eval_tabfm_variant(
        finetuned_model, suite, use_weights=False,
        weight_quantile=weight_quantile, weighted_preprocessing=weighted_preprocessing,
        pad_multiple=pad_multiple, label="finetuned_weights_off", verbose=verbose,
    )
    report["finetuned_weights_on"] = _eval_tabfm_variant(
        finetuned_model, suite, use_weights=True,
        weight_quantile=weight_quantile, weighted_preprocessing=weighted_preprocessing,
        pad_multiple=pad_multiple, label="finetuned_weights_on", verbose=verbose,
    )
  if include_baselines:
    report["logistic_unweighted"] = _eval_sklearn_variant(suite, "logistic", use_weights=False)
    report["logistic_weighted"] = _eval_sklearn_variant(suite, "logistic", use_weights=True)
    report["hgb_unweighted"] = _eval_sklearn_variant(suite, "hgb", use_weights=False)
    report["hgb_weighted"] = _eval_sklearn_variant(suite, "hgb", use_weights=True)
  return report


def format_talent_table(report: Dict[str, Dict[str, Dict[str, Any]]]) -> str:
  """Render WeightedPFN Table-3 style summary: Accuracy (%) +/- SD and log-loss."""
  if not report:
    return "(empty report)"
  mechs = list(next(iter(report.values())).keys())
  header = "| Method | " + " | ".join(f"{m} (acc% ± sd / ll)" for m in mechs) + " |"
  sep = "|---|" + "|".join("---" for _ in mechs) + "|"
  lines = [header, sep]
  for method, per_mech in report.items():
    cells = []
    for m in mechs:
      d = per_mech.get(m, {})
      am = 100.0 * d.get("acc_mean", float("nan"))
      asd = 100.0 * d.get("acc_std", float("nan"))
      ll = d.get("ll_mean", float("nan"))
      cells.append(f"{am:.2f} ± {asd:.2f} / {ll:.3f}")
    lines.append(f"| {method} | " + " | ".join(cells) + " |")

  if "finetuned_weights_on" in report and "finetuned_weights_off" in report:
    d_cells = []
    for m in mechs:
      da = 100.0 * (report["finetuned_weights_on"][m]["acc_mean"] - report["finetuned_weights_off"][m]["acc_mean"])
      dl = report["finetuned_weights_on"][m]["ll_mean"] - report["finetuned_weights_off"][m]["ll_mean"]
      d_cells.append(f"{da:+.2f} pp / {dl:+.3f}")
    lines.append("| delta (ft_on - ft_off) | " + " | ".join(d_cells) + " |")
  if "finetuned_weights_on" in report and "pretrained_weights_off" in report:
    d_cells = []
    for m in mechs:
      da = 100.0 * (report["finetuned_weights_on"][m]["acc_mean"] - report["pretrained_weights_off"][m]["acc_mean"])
      dl = report["finetuned_weights_on"][m]["ll_mean"] - report["pretrained_weights_off"][m]["ll_mean"]
      d_cells.append(f"{da:+.2f} pp / {dl:+.3f}")
    lines.append("| delta (ft_on - pt_off) | " + " | ".join(d_cells) + " |")
  return "\n".join(lines)
