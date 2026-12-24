"""Checkpoint creation, loading, and saving for WeightedTabFM (Orbax)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import nnx
from huggingface_hub import snapshot_download

from tabfm.src.jax import checkpointing as tabfm_checkpointing
from tabfm.src.jax.model import AttentionImplementation
from tabfm.src.jax.tabfm_v1_0_0 import ClassificationConfig, HF_REPO_ID

from wtabfm.model import WeightedTabFM


def create_tabfm_v1_model(
    *,
    col_attention_impl: str = "flash",
    row_attention_impl: str = "jax",
    icl_attention_impl: str = "flash",
    dtype: Any = jnp.bfloat16,
    weight_col_attention: bool = True,
    rngs: Optional[nnx.Rngs] = None,
) -> WeightedTabFM:
  """Instantiate a ``WeightedTabFM`` matching ``google/tabfm-1.0.0-jax`` classification."""
  config_dict = ClassificationConfig().to_dict()
  config_dict["col_attention_impl"] = AttentionImplementation(col_attention_impl)
  config_dict["row_attention_impl"] = AttentionImplementation(row_attention_impl)
  config_dict["icl_attention_impl"] = AttentionImplementation(icl_attention_impl)
  config_dict["weight_col_attention"] = weight_col_attention
  return WeightedTabFM(
      rngs=nnx.Rngs(0) if rngs is None else rngs,
      dtype=dtype,
      **config_dict,
  )


def _resolve_orbax_root(checkpoint_path: str, model_type: str = "classification") -> str:
  if os.path.exists(os.path.join(checkpoint_path, "orbax")):
    return checkpoint_path
  nested = os.path.join(checkpoint_path, model_type)
  if os.path.exists(os.path.join(nested, "orbax")):
    return nested
  return checkpoint_path


def load_pretrained_tabfm(
    checkpoint_path: Optional[str] = None,
    model_id: str = HF_REPO_ID,
    step: Optional[int] = None,
    revision: Optional[str] = None,
    *,
    weight_col_attention: bool = True,
    col_attention_impl: str = "flash",
    row_attention_impl: str = "jax",
    icl_attention_impl: str = "flash",
    dtype: Any = jnp.bfloat16,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
) -> WeightedTabFM:
  """Load pretrained ``google/tabfm-1.0.0-jax`` classification weights into ``WeightedTabFM``."""
  model = create_tabfm_v1_model(
      col_attention_impl=col_attention_impl,
      row_attention_impl=row_attention_impl,
      icl_attention_impl=icl_attention_impl,
      dtype=dtype,
      weight_col_attention=weight_col_attention,
  )

  if checkpoint_path is not None:
    resolved_dir = _resolve_orbax_root(checkpoint_path, model_type="classification")
  else:
    base_path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
        allow_patterns=["classification/**"],
    )
    resolved_dir = _resolve_orbax_root(base_path, model_type="classification")

  return load_checkpoint(model, resolved_dir, step=step)


def save_checkpoint(
    model: nnx.Module,
    save_dir: str | os.PathLike[str],
    step: int = 0,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
  """Save NNX model state to ``<save_dir>/orbax/<step>`` plus optional ``metadata.json``."""
  out_dir = Path(save_dir).expanduser().resolve()
  out_dir.mkdir(parents=True, exist_ok=True)
  manager = tabfm_checkpointing.create_checkpoint_manager(str(out_dir), read_only=False)
  state = nnx.state(model)
  manager.save(step, args=ocp.args.Composite(params=ocp.args.StandardSave(state)))
  manager.wait_until_finished()
  if metadata is not None:
    meta_path = out_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
      json.dump(metadata, f, indent=2)
  return out_dir


def load_checkpoint(
    model: WeightedTabFM,
    save_dir: str | os.PathLike[str],
    step: Optional[int] = None,
    strict: bool = False,
) -> WeightedTabFM:
  """Restore Orbax checkpoint into ``model`` in place and return ``model``."""
  resolved_dir = _resolve_orbax_root(str(Path(save_dir).expanduser().resolve()))
  manager = tabfm_checkpointing.create_checkpoint_manager(resolved_dir, read_only=True)
  if step is None:
    step = manager.latest_step()
    if step is None:
      raise ValueError(f"No checkpoints found in {resolved_dir}/orbax")
  state = nnx.state(model)
  restored = manager.restore(
      step,
      args=ocp.args.Composite(params=ocp.args.StandardRestore(state, strict=strict)),
  )
  nnx.update(model, restored["params"])
  return model
