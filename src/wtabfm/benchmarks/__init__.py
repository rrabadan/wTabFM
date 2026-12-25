"""Real-data benchmark suites for wTabFM."""

from wtabfm.benchmarks.talent import (
    OPENML_CC18_SUBSET,
    build_missing_data_tasks_for_dataset,
    build_talent_suite,
    evaluate_talent_benchmark,
    format_talent_table,
    load_openml_datasets,
    load_sklearn_builtin_datasets,
)

__all__ = [
    "OPENML_CC18_SUBSET",
    "build_missing_data_tasks_for_dataset",
    "build_talent_suite",
    "evaluate_talent_benchmark",
    "format_talent_table",
    "load_openml_datasets",
    "load_sklearn_builtin_datasets",
]
