#!/usr/bin/env python3
"""CLI to evaluate wTabFM on real OpenML-CC18 / TALENT missing-data classification tasks."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx
from huggingface_hub import snapshot_download

from tabfm.src.jax.model import AttentionImplementation, YEmbeddingScheme
from wtabfm.benchmarks.talent import (
    build_talent_suite,
    evaluate_talent_benchmark,
    format_talent_table,
    load_openml_datasets,
    load_sklearn_builtin_datasets,
)
from wtabfm.checkpoint import create_tabfm_v1_model, load_checkpoint, load_pretrained_tabfm
from wtabfm.model import WeightedTabFM


def _build_tiny_model(weight_col_attention: bool = True, seed: int = 0) -> WeightedTabFM:
  return WeightedTabFM(
      loss="cross_entropy",
      max_classes=10,
      embed_dim=16,
      col_num_blocks=1,
      col_nhead=2,
      col_num_inds=8,
      row_num_blocks=1,
      row_nhead=2,
      row_num_cls=2,
      icl_num_blocks=2,
      icl_nhead=2,
      ff_factor=2,
      activation="swiglu",
      feature_group=True,
      feature_group_size=3,
      use_fourier_features=True,
      y_embedding_scheme=YEmbeddingScheme.ADD_Y_TO_X_POST_EMBEDDING,
      use_bias=False,
      col_attention_impl=AttentionImplementation.JAX,
      row_attention_impl=AttentionImplementation.JAX,
      icl_attention_impl=AttentionImplementation.JAX,
      weight_col_attention=weight_col_attention,
      rngs=nnx.Rngs(seed),
      dtype=jnp.float32,
  )


def _resolve_finetuned_dir(checkpoint: str | None, checkpoint_hf: str | None) -> str | None:
  if checkpoint is not None:
    return checkpoint
  if checkpoint_hf is not None:
    return snapshot_download(repo_id=checkpoint_hf, allow_patterns=["orbax/**"])
  return None


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=str, default=None, help="Local/Drive Orbax checkpoint dir.")
  parser.add_argument("--checkpoint-hf", type=str, default=None, help="HF Hub repo id with orbax/ checkpoint.")
  parser.add_argument("--pretrained-path", type=str, default=None)
  parser.add_argument("--model-id", type=str, default="google/tabfm-1.0.0-jax")
  parser.add_argument("--n-datasets", type=int, default=20)
  parser.add_argument("--n-folds", type=int, default=5)
  parser.add_argument("--max-train-rows", type=int, default=1024)
  parser.add_argument("--weight-mode", choices=["estimated", "oracle"], default="estimated")
  parser.add_argument("--weight-quantile", type=float, default=0.8, help="Set <=0 to disable capping.")
  parser.add_argument("--slope-scale", type=float, default=2.2)
  parser.add_argument("--weight-col-attention", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--output-json", type=str, default=None)
  parser.add_argument("--tiny-smoke", action="store_true", help="Offline CPU smoke test on built-in sklearn datasets.")
  args = parser.parse_args()

  wq = None if args.weight_quantile <= 0 else args.weight_quantile

  if args.tiny_smoke:
    datasets = load_sklearn_builtin_datasets()
    suite = build_talent_suite(
        datasets,
        n_folds=3,
        max_train_rows=256,
        weight_mode=args.weight_mode,
        slope_scale=args.slope_scale,
        seed=args.seed,
    )
    pretrained = _build_tiny_model(weight_col_attention=args.weight_col_attention, seed=0)
    finetuned = _build_tiny_model(weight_col_attention=args.weight_col_attention, seed=1)
    report = evaluate_talent_benchmark(
        suite,
        pretrained_model=pretrained,
        finetuned_model=finetuned,
        weight_quantile=wq,
        pad_multiple=64,
        include_baselines=True,
    )
  else:
    datasets = load_openml_datasets(max_datasets=args.n_datasets, max_classes=10)
    if not datasets:
      raise RuntimeError("No OpenML datasets could be loaded.")
    print(f"Loaded {len(datasets)} datasets: {[d[0] for d in datasets]}", flush=True)
    suite = build_talent_suite(
        datasets,
        n_folds=args.n_folds,
        max_train_rows=args.max_train_rows,
        weight_mode=args.weight_mode,
        slope_scale=args.slope_scale,
        seed=args.seed,
    )
    dtype = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float32
    report = {}

    # Phase A: evaluate pretrained TabFM, then free GPU memory before loading fine-tuned.
    print("Evaluating pretrained TabFM...", flush=True)
    pretrained = load_pretrained_tabfm(
        checkpoint_path=args.pretrained_path,
        model_id=args.model_id,
        weight_col_attention=args.weight_col_attention,
        dtype=dtype,
    )
    report.update(
        evaluate_talent_benchmark(
            suite,
            pretrained_model=pretrained,
            finetuned_model=None,
            weight_quantile=wq,
            pad_multiple=128,
            include_baselines=False,
            verbose=True,
        )
    )
    del pretrained
    gc.collect()
    jax.clear_caches()

    # Phase B: restore fine-tuned checkpoint directly without loading pretrained twice.
    ft_dir = _resolve_finetuned_dir(args.checkpoint, args.checkpoint_hf)
    if ft_dir is not None:
      print(f"Evaluating fine-tuned checkpoint from {ft_dir}...", flush=True)
      finetuned = create_tabfm_v1_model(
          weight_col_attention=args.weight_col_attention,
          dtype=dtype,
      )
      finetuned = load_checkpoint(finetuned, ft_dir)
      report.update(
          evaluate_talent_benchmark(
              suite,
              pretrained_model=None,
              finetuned_model=finetuned,
              weight_quantile=wq,
              pad_multiple=128,
              include_baselines=False,
              verbose=True,
          )
      )
      del finetuned
      gc.collect()
      jax.clear_caches()

    # Phase C: sklearn baselines.
    print("Evaluating sklearn baselines...", flush=True)
    report.update(
        evaluate_talent_benchmark(
            suite,
            pretrained_model=None,
            finetuned_model=None,
            weight_quantile=wq,
            pad_multiple=128,
            include_baselines=True,
        )
    )

  print(format_talent_table(report))
  if args.output_json:
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
      json.dump(report, f, indent=2)
    print(f"Saved TALENT benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
  main()
