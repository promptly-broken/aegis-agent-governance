"""Aegis: Agentic Statistical Evaluation, Protocol Profiling, and FinOps Governance Control Plane."""

__version__ = "0.2.0"

from aegis.core.models import (
    MCPStateTransition,
    ModelTier,
    Span,
    SpanType,
    ToolNode,
    TrajectoryDAG,
)
from aegis.core.pricing import ModelPricing, PricingRegistry
from aegis.eval_engine.adapters import BFCLAdapter, TauBenchAdapter
from aegis.eval_engine.baselines import (
    BaselineComparisonReport,
    compare_tdi_vs_baselines,
    compute_pass_at_k,
    compute_pass_hat_k,
)
from aegis.eval_engine.ged_benchmark import (
    GEDBenchmarkReport,
    benchmark_ged_approximation,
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
from aegis.eval_engine.tdi import TDIResult, compute_tdi, diff_trajectories
from aegis.exporters import HTMLDashboardExporter, JSONLAuditExporter, OTLPTraceExporter
from aegis.finops.ecrt import ECRTResult, compute_ecrt
from aegis.integrations import (
    GovernedMCPSessionProxy,
    LangGraphGovernanceCallback,
    OpenAIAgentsGovernanceHooks,
    governed_tool,
)

__all__ = [
    "__version__",
    "SpanType",
    "ModelTier",
    "ModelPricing",
    "Span",
    "ToolNode",
    "MCPStateTransition",
    "TrajectoryDAG",
    "PricingRegistry",
    "compute_tdi",
    "diff_trajectories",
    "TDIResult",
    "TauBenchAdapter",
    "BFCLAdapter",
    "BaselineComparisonReport",
    "compare_tdi_vs_baselines",
    "compute_pass_at_k",
    "compute_pass_hat_k",
    "GEDBenchmarkReport",
    "benchmark_ged_approximation",
    "sweep_tdi_thresholds",
    "SequentialProbabilityRatioTest",
    "SPRTDecision",
    "SPRTResult",
    "StratifiedSPRT",
    "StratifiedSPRTResult",
    "SPRTCalibrationReport",
    "OrderBiasBenchmarkReport",
    "benchmark_sprt_calibration",
    "benchmark_heterogeneous_order_bias",
    "compute_ecrt",
    "ECRTResult",
    "OTLPTraceExporter",
    "JSONLAuditExporter",
    "HTMLDashboardExporter",
    "governed_tool",
    "LangGraphGovernanceCallback",
    "OpenAIAgentsGovernanceHooks",
    "GovernedMCPSessionProxy",
]
