"""Weighted data generators for wTabFM."""

from wtabfm.data.synthetic import (
    SyntheticTask,
    SyntheticTaskConfig,
    collate_tasks,
    generate_eval_suite,
    generate_task,
)

__all__ = [
    "SyntheticTask",
    "SyntheticTaskConfig",
    "collate_tasks",
    "generate_eval_suite",
    "generate_task",
]
