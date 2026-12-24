#!/usr/bin/env python3
"""CLI for running the 2x2 wTabFM ablation matrix and sklearn baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
from flax import nnx

from tabfm.src.jax.model import AttentionImplementation, YEmbeddingScheme
from wtabfm.checkpoint import load_checkpoint, load_pretrained_tabfm
from wtabfm.data.synthetic import SyntheticTaskConfig, generate_eval_suite
from wtabfm.eval import format_ablation_table, run_ablation_suite
from wtabfm.model import WeightedTabFM
from wtabfm.train import TrainConfig, train


def _build_tiny_model(weight_col_attention: bool = True) -> WeightedTabFM:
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
      dtype=jnp.float32,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--pretrained-path", type=str, default=None)
  parser.add_argument("--checkpoint", type=str, default=None, help="Fine-tuned checkpoint directory.")
  parser.add_argument("--model-id", type=str, default="google/tabfm-1.0.0-jax")
  parser.add_argument("--weight-col-attention", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--weight-quantile", type=float, default=0.8, help="Set <=0 to disable capping.")
  parser.add_argument("--num-tasks", type=int, default=16)
  parser.add_argument("--include-hep", action="store_true", default=True)
  parser.add_argument("--seed", type=int, default=2026)
  parser.add_argument("--output-json", type=str, default=None)
  parser.add_argument("--tiny-smoke", action="store_true")
  args = parser.parse_args()

  wq = None if args.weight_quantile <= 0 else args.weight_quantile
  mechs = ("X+Y", "Y-only", "X-only", "MCAR", "HEP") if args.include_hep else ("X+Y", "Y-only", "X-only", "MCAR")

  if args.tiny_smoke:
    suite_cfg = SyntheticTaskConfig(
        min_rows=48,
        max_rows=96,
        min_features=4,
        max_features=6,
        max_classes=3,
        include_oracle_eval=True,
        oracle_eval_size=64,
    )
    suite = generate_eval_suite(num_tasks_per_mechanism=2, seed=args.seed, mechanisms=mechs, config=suite_cfg)
    pretrained = _build_tiny_model(weight_col_attention=args.weight_col_attention)
    ft_init = _build_tiny_model(weight_col_attention=args.weight_col_attention)
    finetuned, _ = train(
        ft_init,
        TrainConfig(
            mode="full",
            num_steps=2,
            effective_batch_size=2,
            micro_batch_size=2,
            learning_rate=1e-3,
            warmup_steps=0,
            compute_dtype="float32",
            mu_dtype="float32",
            min_rows=48,
            max_rows=96,
            min_features=4,
            max_features=6,
            max_classes=3,
            pad_multiple=64,
            val_every=0,
            log_every=1,
            weight_col_attention=args.weight_col_attention,
            weight_quantile=wq,
            seed=args.seed,
        ),
    )
    report = run_ablation_suite(
        suite,
        pretrained_model=pretrained,
        finetuned_model=finetuned,
        weight_quantile=wq,
        include_baselines=True,
        pad_multiple=64,
    )
  else:
    suite_cfg = SyntheticTaskConfig(include_oracle_eval=True, oracle_eval_size=256)
    suite = generate_eval_suite(num_tasks_per_mechanism=args.num_tasks, seed=args.seed, mechanisms=mechs, config=suite_cfg)
    pretrained = load_pretrained_tabfm(
        checkpoint_path=args.pretrained_path,
        model_id=args.model_id,
        weight_col_attention=args.weight_col_attention,
    )
    finetuned = None
    if args.checkpoint is not None:
      finetuned = load_pretrained_tabfm(
          checkpoint_path=args.pretrained_path,
          model_id=args.model_id,
          weight_col_attention=args.weight_col_attention,
      )
      finetuned = load_checkpoint(finetuned, args.checkpoint)
    report = run_ablation_suite(
        suite,
        pretrained_model=pretrained,
        finetuned_model=finetuned,
        weight_quantile=wq,
        include_baselines=True,
    )

  print(format_ablation_table(report))
  if args.output_json:
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
      json.dump(report, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
  main()
