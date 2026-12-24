"""Evaluation metrics and 2x2 ablation harness for wTabFM."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from wtabfm.data.synthetic import SyntheticTask
from wtabfm.estimators import WeightedTabFMClassifier
from wtabfm.model import WeightedTabFM


def weighted_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
  y_t = np.asarray(y_true)
  y_p = np.asarray(y_pred)
  correct = (y_t == y_p).astype(np.float64)
  if sample_weight is None:
    return float(np.mean(correct))
  w = np.maximum(np.asarray(sample_weight, dtype=np.float64), 0.0)
  denom = float(np.sum(w))
  return float(np.sum(w * correct) / denom) if denom > 0.0 else float("nan")


def weighted_log_loss(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    labels: Optional[Sequence[int]] = None,
) -> float:
  probs = np.clip(np.asarray(y_proba, dtype=np.float64), 1e-12, 1.0)
  probs = probs / np.sum(probs, axis=-1, keepdims=True)
  if labels is None:
    labels = list(range(probs.shape[1]))
  w = (
      None
      if sample_weight is None
      else np.maximum(np.asarray(sample_weight, dtype=np.float64), 0.0)
  )
  if w is not None and np.sum(w) <= 0.0:
    return float("nan")
  return float(log_loss(y_true, probs, labels=labels, sample_weight=w))


def weighted_roc_auc(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
  y_t = np.asarray(y_true)
  probs = np.asarray(y_proba, dtype=np.float64)
  if len(np.unique(y_t)) < 2:
    return float("nan")
  w = (
      None
      if sample_weight is None
      else np.maximum(np.asarray(sample_weight, dtype=np.float64), 0.0)
  )
  try:
    if probs.shape[1] == 2:
      return float(roc_auc_score(y_t, probs[:, 1], sample_weight=w))
    return float(
        roc_auc_score(y_t, probs, multi_class="ovr", average="macro", sample_weight=w)
    )
  except ValueError:
    return float("nan")


def background_rejection_at_signal_eff(
    y_true: np.ndarray,
    signal_scores: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    target_sig_eff: float = 0.5,
) -> float:
  """Return ``1 / bkg_eff`` at the threshold giving ``target_sig_eff`` (binary HEP metric)."""
  y_t = np.asarray(y_true).astype(np.int32)
  scores = np.asarray(signal_scores, dtype=np.float64)
  w = (
      np.ones_like(scores, dtype=np.float64)
      if sample_weight is None
      else np.maximum(np.asarray(sample_weight, dtype=np.float64), 0.0)
  )
  sig = y_t == 1
  bkg = y_t == 0
  w_sig_tot = float(np.sum(w[sig]))
  w_bkg_tot = float(np.sum(w[bkg]))
  if w_sig_tot <= 0.0 or w_bkg_tot <= 0.0:
    return float("nan")
  order = np.argsort(-scores, kind="mergesort")
  cum_sig = np.cumsum(w[order] * sig[order]) / w_sig_tot
  cum_bkg = np.cumsum(w[order] * bkg[order]) / w_bkg_tot
  idx = int(np.searchsorted(cum_sig, target_sig_eff, side="left"))
  idx = min(idx, len(cum_bkg) - 1)
  bkg_eff = float(cum_bkg[idx])
  return float(1.0 / bkg_eff) if bkg_eff > 0.0 else float("inf")


def ams_score(s: float, b: float, b_reg: float = 10.0) -> float:
  """Approximate Median Significance used in HiggsML / HEP classification."""
  if s < 0.0 or b < 0.0:
    return float("nan")
  radicand = 2.0 * ((s + b + b_reg) * np.log(1.0 + s / (b + b_reg)) - s)
  return float(np.sqrt(max(radicand, 0.0)))


def _score_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    sample_weight: Optional[np.ndarray],
) -> Dict[str, float]:
  preds = np.argmax(probs, axis=-1)
  out = {
      "acc": weighted_accuracy(y_true, preds, sample_weight),
      "log_loss": weighted_log_loss(y_true, probs, sample_weight),
      "roc_auc": weighted_roc_auc(y_true, probs, sample_weight),
  }
  if probs.shape[1] == 2:
    out["bkg_rej_50"] = background_rejection_at_signal_eff(
        y_true, probs[:, 1], sample_weight, target_sig_eff=0.5
    )
  return out


def _aggregate_dicts(items: List[Dict[str, float]]) -> Dict[str, float]:
  if not items:
    return {}
  keys = items[0].keys()
  out: Dict[str, float] = {}
  for k in keys:
    vals = [d[k] for d in items if k in d and np.isfinite(d[k])]
    out[k] = float(np.mean(vals)) if vals else float("nan")
  return out


def evaluate_model_on_suite(
    model: WeightedTabFM,
    suite: Dict[str, List[SyntheticTask]],
    *,
    use_weights: bool = True,
    weight_quantile: Optional[float] = 0.8,
    weighted_preprocessing: bool = True,
    pad_multiple: int = 128,
) -> Dict[str, Dict[str, float]]:
  """Evaluate a ``WeightedTabFM`` on a suite of ``SyntheticTask`` grouped by mechanism."""
  results: Dict[str, Dict[str, float]] = {}
  for mech, tasks in suite.items():
    qry_scores: List[Dict[str, float]] = []
    oracle_scores: List[Dict[str, float]] = []
    for task in tasks:
      clf = WeightedTabFMClassifier(
          model=model,
          weight_quantile=weight_quantile,
          use_weights=use_weights,
          weighted_preprocessing=weighted_preprocessing,
          pad_multiple=pad_multiple,
      )
      clf.fit(task.X_ctx, task.y_ctx, sample_weight=task.w_ctx)

      q_probs = clf.predict_proba(task.X_qry)
      # Map probs onto 0..task.n_classes-1 defensively.
      q_full = np.zeros((len(task.X_qry), task.n_classes), dtype=np.float64)
      q_full[:, clf.classes_] = q_probs
      qry_scores.append(_score_predictions(task.y_qry, q_full, task.w_qry))

      if task.X_oracle is not None and task.y_oracle is not None:
        o_probs = clf.predict_proba(task.X_oracle)
        o_full = np.zeros((len(task.X_oracle), task.n_classes), dtype=np.float64)
        o_full[:, clf.classes_] = o_probs
        oracle_scores.append(_score_predictions(task.y_oracle, o_full, None))

    agg_q = {f"qry_{k}": v for k, v in _aggregate_dicts(qry_scores).items()}
    agg_o = {f"oracle_{k}": v for k, v in _aggregate_dicts(oracle_scores).items()}
    results[mech] = {**agg_q, **agg_o}
  return results


def evaluate_sklearn_baseline(
    suite: Dict[str, List[SyntheticTask]],
    baseline_name: str,
    *,
    use_weights: bool = True,
) -> Dict[str, Dict[str, float]]:
  """Evaluate a weighted/unweighted sklearn baseline on the same suite."""
  results: Dict[str, Dict[str, float]] = {}
  for mech, tasks in suite.items():
    qry_scores: List[Dict[str, float]] = []
    oracle_scores: List[Dict[str, float]] = []
    for task in tasks:
      if baseline_name == "logistic":
        clf = LogisticRegression(max_iter=500)
      elif baseline_name == "hgb":
        clf = HistGradientBoostingClassifier(max_iter=100, random_state=0)
      else:
        raise ValueError(f"Unknown baseline {baseline_name!r}.")

      sw = task.w_ctx if use_weights else None
      clf.fit(task.X_ctx, task.y_ctx, sample_weight=sw)
      classes = np.asarray(clf.classes_, dtype=np.int32)

      q_full = np.zeros((len(task.X_qry), task.n_classes), dtype=np.float64)
      q_full[:, classes] = clf.predict_proba(task.X_qry)
      qry_scores.append(_score_predictions(task.y_qry, q_full, task.w_qry))

      if task.X_oracle is not None and task.y_oracle is not None:
        o_full = np.zeros((len(task.X_oracle), task.n_classes), dtype=np.float64)
        o_full[:, classes] = clf.predict_proba(task.X_oracle)
        oracle_scores.append(_score_predictions(task.y_oracle, o_full, None))

    agg_q = {f"qry_{k}": v for k, v in _aggregate_dicts(qry_scores).items()}
    agg_o = {f"oracle_{k}": v for k, v in _aggregate_dicts(oracle_scores).items()}
    results[mech] = {**agg_q, **agg_o}
  return results


def run_ablation_suite(
    suite: Dict[str, List[SyntheticTask]],
    *,
    pretrained_model: Optional[WeightedTabFM] = None,
    finetuned_model: Optional[WeightedTabFM] = None,
    weight_quantile: Optional[float] = 0.8,
    include_baselines: bool = True,
    pad_multiple: int = 128,
) -> Dict[str, Dict[str, Dict[str, float]]]:
  """Run the 2x2 WeightedPFN ablation matrix plus optional sklearn baselines."""
  report: Dict[str, Dict[str, Dict[str, float]]] = {}
  if pretrained_model is not None:
    report["pretrained_weights_off"] = evaluate_model_on_suite(
        pretrained_model, suite, use_weights=False, pad_multiple=pad_multiple
    )
    report["pretrained_weights_on"] = evaluate_model_on_suite(
        pretrained_model,
        suite,
        use_weights=True,
        weight_quantile=weight_quantile,
        pad_multiple=pad_multiple,
    )
  if finetuned_model is not None:
    report["finetuned_weights_off"] = evaluate_model_on_suite(
        finetuned_model, suite, use_weights=False, pad_multiple=pad_multiple
    )
    report["finetuned_weights_on"] = evaluate_model_on_suite(
        finetuned_model,
        suite,
        use_weights=True,
        weight_quantile=weight_quantile,
        pad_multiple=pad_multiple,
    )
  if include_baselines:
    report["logistic_unweighted"] = evaluate_sklearn_baseline(
        suite, "logistic", use_weights=False
    )
    report["logistic_weighted"] = evaluate_sklearn_baseline(
        suite, "logistic", use_weights=True
    )
    report["hgb_weighted"] = evaluate_sklearn_baseline(
        suite, "hgb", use_weights=True
    )
  return report


def format_ablation_table(report: Dict[str, Dict[str, Dict[str, float]]]) -> str:
  """Render a compact Markdown-like summary table of oracle accuracy & log-loss."""
  if not report:
    return "(empty report)"
  first = next(iter(report.values()))
  mechs = list(first.keys())
  header = "| Method | " + " | ".join(f"{m} (acc / ll)" for m in mechs) + " |"
  sep = "|---|" + "|".join("---" for _ in mechs) + "|"
  rows = [header, sep]
  for name, per_mech in report.items():
    cells = []
    for m in mechs:
      d = per_mech.get(m, {})
      acc = d.get("oracle_acc", d.get("qry_acc", float("nan")))
      ll = d.get("oracle_log_loss", d.get("qry_log_loss", float("nan")))
      cells.append(f"{acc:.3f} / {ll:.3f}")
    rows.append(f"| {name} | " + " | ".join(cells) + " |")
  return "\n".join(rows)
