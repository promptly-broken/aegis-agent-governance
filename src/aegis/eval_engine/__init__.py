"""Aegis Evaluation Engine: Trajectory Determinism Index (TDI), SPRT, Benchmark Adapters, and Baselines."""

from aegis.eval_engine.adapters import (
    BFCLAdapter,
    TauBenchAdapter,
    parse_pythonic_tool_call,
)
from aegis.eval_engine.baselines import (
    BaselineComparisonReport,
    compare_tdi_vs_baselines,
    compute_exact_sequence_match,
    compute_levenshtein_tool_similarity,
    compute_pass_at_k,
    compute_pass_hat_k,
)
from aegis.eval_engine.ged_benchmark import (
    GEDBenchmarkReport,
    GEDSizeBucketMetrics,
    benchmark_ged_approximation,
    exact_dag_edit_distance,
    sweep_tdi_thresholds,
)
from aegis.eval_engine.sprt import (
    SPRTDecision,
    SPRTResult,
    SequentialProbabilityRatioTest,
    StratifiedSPRT,
    StratifiedSPRTResult,
)
from aegis.eval_engine.sprt_benchmark import (
    OrderBiasBenchmarkReport,
    SPRTCalibrationReport,
    benchmark_heterogeneous_order_bias,
    benchmark_sprt_calibration,
)
from aegis.eval_engine.tdi import (
    TDIResult,
    compute_dag_edit_distance,
    compute_tdi,
    diff_trajectories,
)

__all__ = [
    "compute_tdi",
    "compute_dag_edit_distance",
    "diff_trajectories",
    "TDIResult",
    "SequentialProbabilityRatioTest",
    "SPRTDecision",
    "SPRTResult",
    "StratifiedSPRT",
    "StratifiedSPRTResult",
    "SPRTCalibrationReport",
    "OrderBiasBenchmarkReport",
    "benchmark_sprt_calibration",
    "benchmark_heterogeneous_order_bias",
    "TauBenchAdapter",
    "BFCLAdapter",
    "parse_pythonic_tool_call",
    "BaselineComparisonReport",
    "compare_tdi_vs_baselines",
    "compute_pass_at_k",
    "compute_pass_hat_k",
    "compute_exact_sequence_match",
    "compute_levenshtein_tool_similarity",
    "GEDBenchmarkReport",
    "GEDSizeBucketMetrics",
    "benchmark_ged_approximation",
    "exact_dag_edit_distance",
    "sweep_tdi_thresholds",
]
