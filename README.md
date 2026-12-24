# wTabFM

Adapting Google's **TabFM v1.0.0 JAX** (`google/tabfm-1.0.0-jax`, `flax.nnx`) classification model to handle **non-negative sample weights** following the **WeightedPFN** recipe ([arXiv:2611.29789](https://arxiv.org/html/2611.29789)), as Goal 1 toward supporting signed/negative HEP event weights (Goal 2).

## Design Highlights

- **Standalone library over `google-research/tabfm`:** Reuses `CellEmbedder`, `RowInteraction`, `RotaryEmbedding`, `PerDimScale`, `MLP`, `OneHotAndLinear`, and `memory_efficient_attention` directly without forking upstream or using global monkey-patches.
- **Zero new parameters & exact Orbax compatibility:** Weighted attention injects normalized `log(W_i)` as an explicit traced attention bias (with zero-weight rows masked via boolean/large-negative mask so backward passes never hit `0 * (-inf) = NaN`). Parameter tree keys and shapes match `google/tabfm-1.0.0-jax` verbatim.
- **Weights both `ICLearning` and (optionally) `ColEmbedding.mab1`:** Toggleable via `weight_col_attention` for ablation.
- **Mixed-precision fine-tuning for Colab Pro (TPU v6e-1 & A100-40GB):** Supports `--mode full` (`fp32` master weights + `bf16` compute + `optax.adamw(..., mu_dtype=jnp.bfloat16)`) and `--mode lora` (LoRA on the 24 ICL blocks + optional `ColEmbedding` and `decoder` fine-tuning).

## Setup

```bash
uv venv --python 3.12
uv sync --extra dev
# On Colab / GPU:
#   uv pip install -e ".[cuda]"
# On Colab / TPU v6e-1:
#   uv pip install -e ".[tpu]"
```

## Quick Test (CPU)

```bash
uv run pytest -v
uv run python scripts/evaluate.py --tiny-smoke
```

## Fine-Tuning & Evaluation

```bash
# Full fine-tuning (matches WeightedPFN: 800 steps x 16 tasks, lr=1e-5, wd=0.01)
uv run python scripts/finetune.py --mode full --num-steps 800 --save-dir checkpoints/wtabfm_full

# LoRA + ColEmbedding + decoder fallback
uv run python scripts/finetune.py --mode lora --lora-rank 16 --num-steps 800 --save-dir checkpoints/wtabfm_lora

# 2x2 ablation evaluation
uv run python scripts/evaluate.py --checkpoint checkpoints/wtabfm_full
```

See [notebooks/colab_finetune_eval.ipynb](notebooks/colab_finetune_eval.ipynb) for a turnkey Colab Pro workflow.

> **Licensing note:** The `wtabfm` code is Apache-2.0. The pretrained `google/tabfm-1.0.0-jax` weights on Hugging Face are governed by the TabFM Non-Commercial License v1.0.
