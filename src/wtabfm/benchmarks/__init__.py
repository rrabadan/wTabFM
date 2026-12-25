"""Real-data benchmark suites for wTabFM."""

from wtabfm.benchmarks.hep_higgs import (
    HIGGSML_CERN_URL,
    HiggsSplit,
    class_balanced_weights,
    evaluate_higgs_benchmark,
    find_best_ams_threshold,
    format_higgs_table,
    load_higgsml_dataset,
    make_synthetic_higgs_dataset,
    rescale_to_atlas_luminosity,
    sample_higgs_contexts,
)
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
    "HIGGSML_CERN_URL",
    "HiggsSplit",
    "OPENML_CC18_SUBSET",
    "build_missing_data_tasks_for_dataset",
    "build_talent_suite",
    "class_balanced_weights",
    "evaluate_higgs_benchmark",
    "evaluate_talent_benchmark",
    "find_best_ams_threshold",
    "format_higgs_table",
    "format_talent_table",
    "load_higgsml_dataset",
    "load_openml_datasets",
    "load_sklearn_builtin_datasets",
    "make_synthetic_higgs_dataset",
    "rescale_to_atlas_luminosity",
    "sample_higgs_contexts",
]
