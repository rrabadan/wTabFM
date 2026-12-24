"""Mixed-precision JAX/Flax NNX fine-tuning loop for wTabFM.

Supports:
- ``mode="full"``: fp32 master weights + compute-dtype (bf16/fp32) forward/backward
  + ``optax.adamw(..., mu_dtype=mu_dtype)`` + gradient accumulation. Fits comfortably
  on Colab Pro TPU v6e-1 (31.25 GiB) and A100-40GB.
- ``mode="lora"``: LoRA on the ICL blocks + optional full fine-tuning on
  ``ColEmbedding`` and ``decoder`` (low-VRAM fallback / ablation).
"""

from __future__ import annotations

import dataclasses
import functools
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from wtabfm.checkpoint import save_checkpoint
from wtabfm.data.synthetic import (
    SyntheticTask,
    SyntheticTaskConfig,
    collate_tasks,
    generate_eval_suite,
    generate_task,
)
from wtabfm.eval import evaluate_model_on_suite
from wtabfm.lora import apply_lora_to_icl
from wtabfm.losses import normalized_weighted_cross_entropy_with_metrics
from wtabfm.model import WeightedTabFM


def _resolve_dtype(name: str):
  mapping = {
      "float32": jnp.float32,
      "fp32": jnp.float32,
      "bfloat16": jnp.bfloat16,
      "bf16": jnp.bfloat16,
  }
  key = name.lower()
  if key not in mapping:
    raise ValueError(f"Unsupported dtype {name!r}; choose from float32, bfloat16.")
  return mapping[key]


@dataclasses.dataclass
class TrainConfig:
  mode: Literal["full", "lora"] = "full"
  optimizer: Literal["adamw", "adafactor"] = "adamw"
  num_steps: int = 800
  effective_batch_size: int = 16
  micro_batch_size: int = 2
  learning_rate: float = 1e-5
  weight_decay: float = 0.01
  grad_clip_norm: float = 1.0
  warmup_steps: int = 40
  compute_dtype: str = "bfloat16"
  mu_dtype: str = "bfloat16"
  weight_col_attention: bool = True
  weight_quantile: Optional[float] = 0.8
  weighted_preprocessing: bool = True
  hep_weight_mix: float = 0.0
  min_rows: int = 128
  max_rows: int = 1024
  min_features: int = 4
  max_features: int = 16
  max_classes: int = 10
  pad_multiple: int = 128
  # LoRA options (used only when mode="lora")
  lora_rank: int = 16
  lora_alpha: float = 32.0
  lora_targets: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")
  lora_train_col_embedders: bool = True
  lora_train_decoder: bool = True
  # Logging / checkpointing
  log_every: int = 10
  val_every: int = 100
  val_tasks_per_mechanism: int = 16
  save_dir: Optional[str] = None
  seed: int = 42


def _build_lr_schedule(config: TrainConfig) -> optax.Schedule:
  if config.warmup_steps > 0 and config.num_steps > config.warmup_steps:
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.learning_rate,
        warmup_steps=config.warmup_steps,
        decay_steps=config.num_steps,
        end_value=config.learning_rate * 0.1,
    )
  return optax.constant_schedule(config.learning_rate)


def _count_params(state: Any) -> int:
  leaves = jax.tree.leaves(state)
  return int(sum(x.size for x in leaves if hasattr(x, "size")))


def train(
    model: WeightedTabFM,
    config: TrainConfig,
    *,
    task_fn: Optional[Callable[[np.random.Generator], SyntheticTask]] = None,
    val_suite: Optional[Dict[str, List[SyntheticTask]]] = None,
) -> Tuple[WeightedTabFM, List[Dict[str, Any]]]:
  """Fine-tune ``model`` with mixed-precision AdamW and gradient accumulation.

  Returns ``(model, history)`` where ``history`` is a list of step log dicts.
  """
  if config.effective_batch_size % config.micro_batch_size != 0:
    raise ValueError(
        f"effective_batch_size ({config.effective_batch_size}) must be divisible "
        f"by micro_batch_size ({config.micro_batch_size})."
    )
  grad_accum_steps = config.effective_batch_size // config.micro_batch_size
  compute_dtype = _resolve_dtype(config.compute_dtype)
  mu_dtype = _resolve_dtype(config.mu_dtype)

  model.weight_col_attention = config.weight_col_attention

  # Select trainable parameters.
  if config.mode == "lora":
    model, trainable_filter = apply_lora_to_icl(
        model,
        rank=config.lora_rank,
        alpha=config.lora_alpha,
        target_modules=config.lora_targets,
        train_col_embedders=config.lora_train_col_embedders,
        train_decoder=config.lora_train_decoder,
        rngs=nnx.Rngs(config.seed),
    )
  elif config.mode == "full":
    trainable_filter = nnx.Param
  else:
    raise ValueError(f"Unsupported mode {config.mode!r}; expected 'full' or 'lora'.")

  graphdef, trainable_state, non_trainable_state = nnx.split(
      model, trainable_filter, ...
  )
  n_trainable = _count_params(trainable_state)
  n_frozen = _count_params(non_trainable_state)

  # Keep fp32 master copy so small AdamW updates do not round to zero in bf16.
  master_params = jax.tree.map(
      lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x,
      trainable_state,
  )
  compute_non_trainable = jax.tree.map(
      lambda x: x.astype(compute_dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x,
      non_trainable_state,
  )
  del model, trainable_state, non_trainable_state

  schedule = _build_lr_schedule(config)
  if config.optimizer == "adamw":
    opt_impl = optax.adamw(
        learning_rate=schedule,
        weight_decay=config.weight_decay,
        mu_dtype=mu_dtype,
    )
  elif config.optimizer == "adafactor":
    opt_impl = optax.adafactor(
        learning_rate=schedule,
        weight_decay_rate=config.weight_decay,
    )
  else:
    raise ValueError(
        f"Unsupported optimizer {config.optimizer!r}; expected 'adamw' or 'adafactor'."
    )
  optimizer = optax.chain(
      optax.clip_by_global_norm(config.grad_clip_norm),
      opt_impl,
  )
  opt_state = optimizer.init(master_params)

  def _loss_fn(compute_params, frozen_params, batch):
    m = nnx.merge(graphdef, compute_params, frozen_params, copy=True)
    logits = m(
        batch["X"],
        batch["y"],
        train_size=batch["train_size"],
        d=batch["d"],
        sample_log_weights=batch["ctx_log_weights"],
        sample_valid_mask=batch["ctx_valid_mask"],
    )
    return normalized_weighted_cross_entropy_with_metrics(
        logits,
        batch["targets"],
        batch["qry_weights"],
        batch["qry_mask"],
    )

  grad_fn = jax.value_and_grad(_loss_fn, argnums=0, has_aux=True)

  @functools.partial(jax.jit, donate_argnums=(2,))
  def _microbatch_accum_step(master_p, frozen_p, accum_g, batch):
    compute_p = jax.tree.map(
        lambda x: x.astype(compute_dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x,
        master_p,
    )
    (loss, metrics), grads = grad_fn(compute_p, frozen_p, batch)
    new_accum_g = jax.tree.map(lambda a, g: a + g, accum_g, grads)
    return loss, metrics, new_accum_g

  @functools.partial(jax.jit, donate_argnums=(0, 1))
  def _apply_accumulated_grads(master_p, o_state, accum_g):
    avg_grads = jax.tree.map(
        lambda g: (g.astype(jnp.float32) / float(grad_accum_steps))
        if jnp.issubdtype(g.dtype, jnp.floating)
        else g,
        accum_g,
    )
    grad_norm = optax.tree.norm(avg_grads)
    updates, new_o_state = optimizer.update(avg_grads, o_state, master_p)
    new_master_p = optax.apply_updates(master_p, updates)
    return new_master_p, new_o_state, grad_norm

  task_cfg = SyntheticTaskConfig(
      min_rows=config.min_rows,
      max_rows=config.max_rows,
      min_features=config.min_features,
      max_features=config.max_features,
      max_classes=config.max_classes,
      hep_weight_mix=config.hep_weight_mix,
      include_oracle_eval=False,
  )
  rng = np.random.default_rng(config.seed)

  if task_fn is None:
    def _default_task_fn(r: np.random.Generator) -> SyntheticTask:
      return generate_task(r, task_cfg)
    sample_task = _default_task_fn
  else:
    sample_task = task_fn

  if val_suite is None and config.val_every > 0:
    val_cfg = SyntheticTaskConfig(
        min_rows=config.min_rows,
        max_rows=config.max_rows,
        min_features=config.min_features,
        max_features=config.max_features,
        max_classes=config.max_classes,
        hep_weight_mix=0.0,
        include_oracle_eval=True,
        oracle_eval_size=128,
    )
    val_suite = generate_eval_suite(
        num_tasks_per_mechanism=config.val_tasks_per_mechanism,
        seed=config.seed + 10_000,
        config=val_cfg,
    )

  history: List[Dict[str, Any]] = []
  t0 = time.time()
  ema_loss: Optional[float] = None

  if config.val_every > 0 and val_suite is not None:
    updated_compute = jax.tree.map(
        lambda x: x.astype(compute_dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x,
        master_params,
    )
    eval_model = nnx.merge(graphdef, updated_compute, compute_non_trainable, copy=True)
    val0 = evaluate_model_on_suite(
        eval_model,
        val_suite,
        use_weights=True,
        weight_quantile=config.weight_quantile,
        weighted_preprocessing=config.weighted_preprocessing,
        pad_multiple=config.pad_multiple,
    )
    del eval_model, updated_compute
    summary0 = ", ".join(
        f"{m}: acc={v['oracle_acc']:.3f} ll={v['oracle_log_loss']:.3f}"
        for m, v in val0.items()
    )
    print(f"  [val @ 0] {summary0}")

  for step in range(1, config.num_steps + 1):
    accum_grads = jax.tree.map(
        lambda x: jnp.zeros(x.shape, dtype=compute_dtype)
        if jnp.issubdtype(x.dtype, jnp.floating)
        else jnp.zeros_like(x),
        master_params,
    )
    step_loss = 0.0
    step_acc = 0.0

    for _ in range(grad_accum_steps):
      tasks = [sample_task(rng) for _ in range(config.micro_batch_size)]
      batch_np = collate_tasks(
          tasks,
          max_rows=config.max_rows,
          max_features=config.max_features,
          pad_multiple=config.pad_multiple,
          weight_quantile=config.weight_quantile,
          weighted_preprocessing=config.weighted_preprocessing,
      )
      batch_jax = {k: jnp.asarray(v) for k, v in batch_np.items()}
      loss, metrics, accum_grads = _microbatch_accum_step(
          master_params, compute_non_trainable, accum_grads, batch_jax
      )
      step_loss += float(loss)
      step_acc += float(metrics["weighted_acc"])

    master_params, opt_state, grad_norm = _apply_accumulated_grads(
        master_params, opt_state, accum_grads
    )
    del accum_grads
    step_loss /= grad_accum_steps
    step_acc /= grad_accum_steps
    ema_loss = step_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss)
    entry: Dict[str, Any] = {
        "step": step,
        "loss": step_loss,
        "ema_loss": ema_loss,
        "weighted_acc": step_acc,
        "grad_norm": float(grad_norm),
        "elapsed_s": time.time() - t0,
        "n_trainable": n_trainable,
        "n_frozen": n_frozen,
    }

    if step == 1 or step % config.log_every == 0 or step == config.num_steps:
      print(
          f"[step {step:4d}/{config.num_steps}] "
          f"loss={entry['loss']:.4f} "
          f"ema={entry['ema_loss']:.4f} "
          f"w_acc={entry['weighted_acc']:.4f} "
          f"gnorm={entry['grad_norm']:.3f} "
          f"elapsed={entry['elapsed_s']:.1f}s"
      )

    if config.val_every > 0 and val_suite is not None and (
        step % config.val_every == 0 or step == config.num_steps
    ):
      updated_compute = jax.tree.map(
          lambda x: x.astype(compute_dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x,
          master_params,
      )
      eval_model = nnx.merge(graphdef, updated_compute, compute_non_trainable, copy=True)
      val_metrics = evaluate_model_on_suite(
          eval_model,
          val_suite,
          use_weights=True,
          weight_quantile=config.weight_quantile,
          weighted_preprocessing=config.weighted_preprocessing,
          pad_multiple=config.pad_multiple,
      )
      del eval_model, updated_compute
      entry["val"] = val_metrics
      summary = ", ".join(
          f"{m}: acc={v['oracle_acc']:.3f} ll={v['oracle_log_loss']:.3f}"
          for m, v in val_metrics.items()
      )
      print(f"  [val @ {step}] {summary}")

    history.append(entry)

  # Write final compute-dtype parameters back into the returned model object.
  final_trainable = jax.tree.map(
      lambda x: x.astype(compute_dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x,
      master_params,
  )
  final_model = nnx.merge(graphdef, final_trainable, compute_non_trainable, copy=True)
  if config.save_dir is not None:
    save_checkpoint(
        final_model,
        config.save_dir,
        step=config.num_steps,
        metadata={
            "train_config": dataclasses.asdict(config),
            "n_trainable": n_trainable,
            "n_frozen": n_frozen,
            "final_loss": history[-1]["loss"] if history else None,
        },
    )
  return final_model, history
