#!/usr/bin/env python3
"""CLI for fine-tuning Google TabFM v1.0.0 JAX with non-negative sample weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from tabfm.src.jax.model import AttentionImplementation, YEmbeddingScheme
from wtabfm.checkpoint import load_pretrained_tabfm
from wtabfm.model import WeightedTabFM
from wtabfm.train import TrainConfig, train


def _build_tiny_model(compute_dtype: str, weight_col_attention: bool) -> WeightedTabFM:
  dtype = jnp.bfloat16 if compute_dtype in ("bf16", "bfloat16") else jnp.float32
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
      rngs=nnx.Rngs(0),
      dtype=dtype,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=["full", "lora"], default="full")
  parser.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw")
  parser.add_argument("--num-steps", type=int, default=800)
  parser.add_argument("--effective-batch-size", type=int, default=16)
  parser.add_argument("--micro-batch-size", type=int, default=2)
  parser.add_argument("--lr", type=float, default=None, help="Defaults to 1e-5 (full) or 1e-4 (lora).")
  parser.add_argument("--weight-decay", type=float, default=0.01)
  parser.add_argument("--grad-clip-norm", type=float, default=1.0)
  parser.add_argument("--warmup-steps", type=int, default=40)
  parser.add_argument("--compute-dtype", choices=["bfloat16", "float32"], default="bfloat16")
  parser.add_argument("--mu-dtype", choices=["bfloat16", "float32"], default="bfloat16")
  parser.add_argument("--weight-col-attention", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--weight-quantile", type=float, default=0.8, help="Set <=0 to disable capping.")
  parser.add_argument("--hep-weight-mix", type=float, default=0.0)
  parser.add_argument("--min-rows", type=int, default=128)
  parser.add_argument("--max-rows", type=int, default=1024)
  parser.add_argument("--min-features", type=int, default=4)
  parser.add_argument("--max-features", type=int, default=16)
  parser.add_argument("--lora-rank", type=int, default=16)
  parser.add_argument("--lora-alpha", type=float, default=32.0)
  parser.add_argument("--checkpoint-path", type=str, default=None, help="Local pretrained TabFM checkpoint.")
  parser.add_argument("--model-id", type=str, default="google/tabfm-1.0.0-jax")
  parser.add_argument("--save-dir", type=str, default="checkpoints/wtabfm")
  parser.add_argument("--log-every", type=int, default=10)
  parser.add_argument("--val-every", type=int, default=100)
  parser.add_argument("--val-tasks-per-mechanism", type=int, default=16)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--tiny-smoke", action="store_true", help="Run fast CPU smoke test with tiny model.")
  args = parser.parse_args()

  print("JAX devices:", jax.devices())
  if args.min_rows <= 0 or args.min_rows > args.max_rows:
    raise ValueError(f"Expected 0 < min_rows <= max_rows, got {args.min_rows}..{args.max_rows}.")
  if args.min_features <= 0 or args.min_features > args.max_features:
    raise ValueError(
        f"Expected 0 < min_features <= max_features, got {args.min_features}..{args.max_features}."
    )
  wq = None if args.weight_quantile <= 0 else args.weight_quantile
  lr = args.lr if args.lr is not None else (1e-5 if args.mode == "full" else 1e-4)

  if args.tiny_smoke:
    dtype_str = "float32"
    cfg = TrainConfig(
        mode=args.mode,
        optimizer=args.optimizer,
        num_steps=min(args.num_steps, 4),
        effective_batch_size=4,
        micro_batch_size=2,
        learning_rate=1e-3,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        warmup_steps=1,
        compute_dtype=dtype_str,
        mu_dtype=dtype_str,
        weight_col_attention=args.weight_col_attention,
        weight_quantile=wq,
        hep_weight_mix=args.hep_weight_mix,
        min_rows=48,
        max_rows=128,
        min_features=4,
        max_features=min(args.max_features, 8),
        max_classes=4,
        pad_multiple=64,
        lora_rank=4,
        lora_alpha=8.0,
        log_every=1,
        val_every=2,
        val_tasks_per_mechanism=2,
        save_dir=args.save_dir,
        seed=args.seed,
    )
    _, history = train(_build_tiny_model(dtype_str, args.weight_col_attention), cfg)
  else:
    dtype = jnp.bfloat16 if args.compute_dtype == "bfloat16" else jnp.float32
    cfg = TrainConfig(
        mode=args.mode,
        optimizer=args.optimizer,
        num_steps=args.num_steps,
        effective_batch_size=args.effective_batch_size,
        micro_batch_size=args.micro_batch_size,
        learning_rate=lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        warmup_steps=args.warmup_steps,
        compute_dtype=args.compute_dtype,
        mu_dtype=args.mu_dtype,
        weight_col_attention=args.weight_col_attention,
        weight_quantile=wq,
        hep_weight_mix=args.hep_weight_mix,
        min_rows=args.min_rows,
        max_rows=args.max_rows,
        min_features=args.min_features,
        max_features=args.max_features,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        log_every=args.log_every,
        val_every=args.val_every,
        val_tasks_per_mechanism=args.val_tasks_per_mechanism,
        save_dir=args.save_dir,
        seed=args.seed,
    )
    _, history = train(
        load_pretrained_tabfm(
            checkpoint_path=args.checkpoint_path,
            model_id=args.model_id,
            weight_col_attention=args.weight_col_attention,
            dtype=dtype,
        ),
        cfg,
    )
  out_dir = Path(cfg.save_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  with open(out_dir / "history.json", "w", encoding="utf-8") as f:
    json.dump(history, f, indent=2)
  print(f"Saved checkpoint and history to {out_dir}")


if __name__ == "__main__":
  main()
