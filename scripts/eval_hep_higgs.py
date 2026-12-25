#!/usr/bin/env python3
"""CLI to evaluate wTabFM on the HiggsML (CERN Open Data Record #328) HEP benchmark."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict

import jax
import jax.numpy as jnp
from flax import nnx
from huggingface_hub import snapshot_download

from tabfm.src.jax.model import AttentionImplementation, YEmbeddingScheme
from wtabfm.benchmarks.hep_higgs import (
    evaluate_higgs_benchmark,
    format_higgs_table,
    load_higgsml_dataset,
    make_synthetic_higgs_dataset,
    sample_higgs_contexts,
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


def _merge_report(
    dst: Dict[str, Dict[str, Dict[str, Any]]],
    src: Dict[str, Dict[str, Dict[str, Any]]],
) -> None:
  for regime, methods in src.items():
    dst.setdefault(regime, {}).update(methods)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=str, default=None, help="Local/Drive Orbax checkpoint dir.")
  parser.add_argument("--checkpoint-hf", type=str, default=None, help="HF Hub repo id with orbax/ checkpoint.")
  parser.add_argument("--pretrained-path", type=str, default=None)
  parser.add_argument("--model-id", type=str, default="google/tabfm-1.0.0-jax")
  parser.add_argument("--cache-dir", type=str, default=None)
  parser.add_argument("--context-size", type=int, default=1024)
  parser.add_argument("--n-repeats", type=int, default=5)
  parser.add_argument("--n-val", type=int, default=4000)
  parser.add_argument("--n-test", type=int, default=10000)
  parser.add_argument(
      "--weight-quantile",
      type=float,
      default=-1.0,
      help="Quantile cap in (0, 1]; set <=0 to disable capping (default: uncapped).",
  )
  parser.add_argument(
      "--regimes",
      type=str,
      default="class_balanced_phys,raw_phys",
      help="Comma-separated regimes from {class_balanced_phys, raw_phys}.",
  )
  parser.add_argument("--weight-col-attention", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--output-json", type=str, default=None)
  parser.add_argument(
      "--tiny-smoke",
      action="store_true",
      help="Offline CPU smoke test on synthetic physics-inspired Higgs data.",
  )
  args = parser.parse_args()

  wq = None if args.weight_quantile <= 0 else args.weight_quantile
  regimes = tuple(r.strip() for r in args.regimes.split(",") if r.strip())
  if not regimes:
    raise ValueError("At least one regime must be specified.")

  if args.tiny_smoke:
    split = make_synthetic_higgs_dataset(
        n_train=512, n_val=200, n_test=300, n_features=30, seed=args.seed
    )
    contexts = sample_higgs_contexts(split, context_size=128, n_repeats=2, seed=args.seed)
    pretrained = _build_tiny_model(weight_col_attention=args.weight_col_attention, seed=0)
    finetuned = _build_tiny_model(weight_col_attention=args.weight_col_attention, seed=1)
    report = evaluate_higgs_benchmark(
        split,
        contexts,
        pretrained_model=pretrained,
        finetuned_model=finetuned,
        regimes=regimes,
        weight_quantile=wq,
        pad_multiple=64,
        query_chunk_size=128,
        include_baselines=True,
        verbose=True,
    )
  else:
    split = load_higgsml_dataset(
        cache_dir=args.cache_dir,
        n_val=args.n_val,
        n_test=args.n_test,
        seed=args.seed,
    )
    print(
        f"Loaded HiggsML: train={len(split.y_train)}, val={len(split.y_val)}, "
        f"test={len(split.y_test)}, features={len(split.feature_names)}",
        flush=True,
    )
    contexts = sample_higgs_contexts(
        split,
        context_size=args.context_size,
        n_repeats=args.n_repeats,
        seed=args.seed,
    )
    dtype = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float32
    report = {}

    # Phase A: pretrained TabFM -> free GPU memory before loading fine-tuned.
    print("Evaluating pretrained TabFM on HiggsML...", flush=True)
    pretrained = load_pretrained_tabfm(
        checkpoint_path=args.pretrained_path,
        model_id=args.model_id,
        weight_col_attention=args.weight_col_attention,
        dtype=dtype,
    )
    _merge_report(
        report,
        evaluate_higgs_benchmark(
            split,
            contexts,
            pretrained_model=pretrained,
            finetuned_model=None,
            regimes=regimes,
            weight_quantile=wq,
            pad_multiple=128,
            query_chunk_size=512,
            include_baselines=False,
            verbose=True,
        ),
    )
    del pretrained
    gc.collect()
    jax.clear_caches()

    # Phase B: fine-tuned checkpoint -> free GPU memory before baselines.
    ft_dir = _resolve_finetuned_dir(args.checkpoint, args.checkpoint_hf)
    if ft_dir is not None:
      print(f"Evaluating fine-tuned checkpoint from {ft_dir}...", flush=True)
      finetuned = create_tabfm_v1_model(
          weight_col_attention=args.weight_col_attention,
          dtype=dtype,
      )
      finetuned = load_checkpoint(finetuned, ft_dir)
      _merge_report(
          report,
          evaluate_higgs_benchmark(
              split,
              contexts,
              pretrained_model=None,
              finetuned_model=finetuned,
              regimes=regimes,
              weight_quantile=wq,
              pad_multiple=128,
              query_chunk_size=512,
              include_baselines=False,
              verbose=True,
          ),
      )
      del finetuned
      gc.collect()
      jax.clear_caches()

    # Phase C: sklearn baselines.
    print("Evaluating sklearn baselines on HiggsML...", flush=True)
    _merge_report(
        report,
        evaluate_higgs_benchmark(
            split,
            contexts,
            pretrained_model=None,
            finetuned_model=None,
            regimes=regimes,
            weight_quantile=wq,
            include_baselines=True,
            verbose=True,
        ),
    )

  print(format_higgs_table(report), flush=True)
  if args.output_json:
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
      json.dump(report, f, indent=2)
    print(f"Saved HiggsML benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
  main()
