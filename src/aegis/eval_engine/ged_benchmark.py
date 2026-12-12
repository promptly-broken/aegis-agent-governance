"""Exact vs. Fast Hungarian Graph Edit Distance (GED) Fidelity & Runtime Benchmark Hooks.

Provides reproducible evaluation utilities comparing Aegis's polynomial-time
bipartite DAG edit distance (`_fast_dag_edit_distance`) against NetworkX's
exact `graph_edit_distance` across graph sizes and realistic trajectory mutations,
plus threshold sensitivity sweeps for TDI ablation studies.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import pearsonr, spearmanr

from aegis.core.models import ToolNode, TrajectoryDAG
from aegis.eval_engine.tdi import (
    _fast_dag_edit_distance,
    _node_subst_cost,
    compute_tdi,
)

_BENCHMARK_TOOL_CATALOG = [
    ("order_lookup", {"order_id": "ORD-100", "customer_id": "CUST-42"}),
    ("tracking_status", {"carrier": "FedEx", "tracking_number": "TRK-900"}),
    ("policy_check", {"policy_id": "POL-402", "tier": "enterprise"}),
    ("inventory_lookup", {"sku": "SKU-771", "warehouse": "BLR-1"}),
    ("fraud_score", {"account_id": "ACC-19", "amount_usd": 149.99}),
    ("issue_refund", {"order_id": "ORD-100", "amount_usd": 149.99}),
    ("send_notification", {"channel": "email", "template": "refund_confirmed"}),
    ("update_ledger", {"ledger_id": "LDG-8", "entry_type": "credit"}),
]


class GEDSizeBucketMetrics(BaseModel):
    """Exact vs. Fast GED accuracy and runtime metrics for a specific DAG node count."""

    model_config = ConfigDict(extra="forbid")

    num_nodes: int = Field(..., ge=1)
    num_pairs_evaluated: int = Field(..., ge=1)
    exact_timeouts: int = Field(default=0, ge=0)
    mean_exact_ms: float = Field(..., ge=0.0)
    mean_fast_ms: float = Field(..., ge=0.0)
    speedup_factor: float = Field(..., ge=0.0)
    mae_normalized: float = Field(..., ge=0.0)
    max_abs_error_normalized: float = Field(..., ge=0.0)
    pearson_r: float
    spearman_rho: float


class GEDBenchmarkReport(BaseModel):
    """Aggregate benchmark comparing fast Hungarian DAG edit distance to exact GED."""

    model_config = ConfigDict(extra="forbid")

    include_value_distance: bool
    exact_timeout_seconds: float
    total_pairs_compared: int = Field(..., ge=0)
    total_exact_timeouts: int = Field(default=0, ge=0)
    overall_mae_normalized: float = Field(..., ge=0.0)
    overall_max_abs_error_normalized: float = Field(..., ge=0.0)
    overall_pearson_r: float
    overall_spearman_rho: float
    overall_speedup_factor: float = Field(..., ge=0.0)
    size_buckets: List[GEDSizeBucketMetrics] = Field(default_factory=list)

    def to_markdown_table(self) -> str:
        """Render the size-bucket fidelity & latency comparison as a Markdown table."""
        lines = [
            "| Graph Size (|V|) | Pairs | Exact GED (ms) | Fast GED (ms) | Speedup | Norm. MAE | Max Error | Pearson r | Spearman rho | Timeouts |",
            "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
        for b in self.size_buckets:
            lines.append(
                f"| {b.num_nodes} | {b.num_pairs_evaluated} | {b.mean_exact_ms:.3f} | "
                f"{b.mean_fast_ms:.3f} | **{b.speedup_factor:.1f}x** | {b.mae_normalized:.4f} | "
                f"{b.max_abs_error_normalized:.4f} | {b.pearson_r:.4f} | {b.spearman_rho:.4f} | {b.exact_timeouts} |"
            )
        return "\n".join(lines)


def _generate_synthetic_dag_pair(
    num_nodes: int, mutation: str, rng: random.Random
) -> Tuple[nx.DiGraph, nx.DiGraph]:
    """Generate a canonical DAG and a controlled mutated counterpart."""
    base_dag = TrajectoryDAG(trajectory_id="base", scenario_id="ged_bench", resolved=True)
    for idx in range(num_nodes):
        t_name, t_args = _BENCHMARK_TOOL_CATALOG[idx % len(_BENCHMARK_TOOL_CATALOG)]
        nid = f"step_{idx + 1}"
        base_dag.add_tool_node(ToolNode(node_id=nid, tool_name=t_name, arguments=dict(t_args)))
        if idx > 0:
            # Create mostly sequential chains with occasional parallel fan-in on larger graphs
            parent = f"step_{idx}" if (idx < 3 or idx % 3 != 0) else f"step_{idx - 1}"
            base_dag.add_dependency(parent, nid)

    mut_dag = TrajectoryDAG(trajectory_id="mut", scenario_id="ged_bench", resolved=True)
    for idx in range(num_nodes):
        t_name, t_args = _BENCHMARK_TOOL_CATALOG[idx % len(_BENCHMARK_TOOL_CATALOG)]
        args_copy = dict(t_args)
        nid = f"step_{idx + 1}"

        if mutation == "value_drift" and idx == num_nodes - 1:
            first_key = next(iter(args_copy))
            val = args_copy[first_key]
            args_copy[first_key] = f"{val}_alt" if isinstance(val, str) else (val + 25.0)
        elif mutation == "key_drift" and idx == num_nodes // 2:
            args_copy["extra_policy_flag"] = True
        elif mutation == "tool_swap" and idx == rng.randrange(num_nodes):
            alt_name, alt_args = _BENCHMARK_TOOL_CATALOG[(idx + 3) % len(_BENCHMARK_TOOL_CATALOG)]
            t_name = alt_name
            args_copy = dict(alt_args)
        elif mutation == "node_drop" and num_nodes > 2 and idx == num_nodes - 1:
            continue

        mut_dag.add_tool_node(ToolNode(node_id=nid, tool_name=t_name, arguments=args_copy))
        if idx > 0 and nid in mut_dag.tool_nodes:
            parent = f"step_{idx}" if (idx < 3 or idx % 3 != 0) else f"step_{idx - 1}"
            if parent in mut_dag.tool_nodes:
                mut_dag.add_dependency(parent, nid)

    if mutation == "node_add":
        extra_id = f"step_{num_nodes + 1}"
        alt_name, alt_args = _BENCHMARK_TOOL_CATALOG[(num_nodes + 2) % len(_BENCHMARK_TOOL_CATALOG)]
        mut_dag.add_tool_node(ToolNode(node_id=extra_id, tool_name=alt_name, arguments=dict(alt_args)))
        mut_dag.add_dependency(f"step_{num_nodes}", extra_id)
    elif mutation == "edge_rewire" and num_nodes >= 3:
        # Remove one edge and connect root directly to last node
        if mut_dag.edges:
            mut_dag.edges.pop()
        mut_dag.add_dependency("step_1", f"step_{num_nodes}")
    elif mutation == "duplicate_tool_shuffle" and num_nodes >= 4:
        # Stress-test non-unique tool names: repeat a tool name across multiple nodes with swapped edges
        base_dag = TrajectoryDAG(trajectory_id="base_dup", scenario_id="ged_bench", resolved=True)
        mut_dag = TrajectoryDAG(trajectory_id="mut_dup", scenario_id="ged_bench", resolved=True)
        for idx in range(num_nodes):
            t_name = "db_search" if idx % 2 == 0 else "policy_check"
            nid = f"step_{idx + 1}"
            base_dag.add_tool_node(ToolNode(node_id=nid, tool_name=t_name, arguments={"q": f"term_{idx}"}))
            mut_args = {"q": f"term_{(idx + 1) % num_nodes}"}
            mut_dag.add_tool_node(ToolNode(node_id=nid, tool_name=t_name, arguments=mut_args))
            if idx > 0:
                base_dag.add_dependency(f"step_{idx}", nid)
                parent = "step_1" if idx == num_nodes - 1 else f"step_{idx}"
                mut_dag.add_dependency(parent, nid)

    return base_dag.to_networkx(), mut_dag.to_networkx()


def _safe_correlation(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float]:
    """Compute (Pearson r, Spearman rho) safely even for constant/small arrays."""
    if len(xs) < 2:
        return 1.0, 1.0
    if np.std(xs) < 1e-12 and np.std(ys) < 1e-12:
        return 1.0, 1.0
    if np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
        return 0.0, 0.0
    pr = float(pearsonr(xs, ys).statistic)
    sr = float(spearmanr(xs, ys).statistic)
    return (0.0 if math.isnan(pr) else round(pr, 4)), (0.0 if math.isnan(sr) else round(sr, 4))


def exact_dag_edit_distance(
    g1: nx.DiGraph,
    g2: nx.DiGraph,
    include_value_distance: bool = True,
    timeout_seconds: float = 2.0,
) -> Optional[float]:
    """Compute exact NetworkX Graph Edit Distance, returning None if timed out."""
    if nx.is_isomorphic(g1, g2, node_match=lambda a, b: a == b):
        return 0.0
    dist = nx.graph_edit_distance(
        g1,
        g2,
        node_subst_cost=lambda a, b: _node_subst_cost(
            a, b, include_value_distance=include_value_distance
        ),
        node_del_cost=lambda a: 1.0,
        node_ins_cost=lambda a: 1.0,
        edge_subst_cost=lambda a, b: 0.0,
        edge_del_cost=lambda a: 1.0,
        edge_ins_cost=lambda a: 1.0,
        timeout=timeout_seconds,
    )
    return float(dist) if dist is not None else None


def benchmark_ged_approximation(
    node_counts: Sequence[int] = (2, 3, 4, 5),
    mutations: Sequence[str] = (
        "identical",
        "value_drift",
        "key_drift",
        "tool_swap",
        "node_drop",
        "node_add",
        "edge_rewire",
        "duplicate_tool_shuffle",
    ),
    include_value_distance: bool = True,
    exact_timeout_seconds: float = 2.0,
    seed: int = 42,
) -> GEDBenchmarkReport:
    """Benchmark fast Hungarian DAG edit distance against exact NetworkX GED across DAG sizes."""
    rng = random.Random(seed)
    all_exact_norm: List[float] = []
    all_fast_norm: List[float] = []
    all_exact_ms: List[float] = []
    all_fast_ms: List[float] = []
    total_timeouts = 0
    buckets: List[GEDSizeBucketMetrics] = []

    for n_nodes in node_counts:
        bucket_exact_norm: List[float] = []
        bucket_fast_norm: List[float] = []
        bucket_exact_ms: List[float] = []
        bucket_fast_ms: List[float] = []
        bucket_timeouts = 0

        for mut in mutations:
            g1, g2 = _generate_synthetic_dag_pair(n_nodes, mut, rng)
            max_size = max(
                g1.number_of_nodes() + g1.number_of_edges(),
                g2.number_of_nodes() + g2.number_of_edges(),
                1,
            )

            t0 = time.perf_counter()
            exact_val = exact_dag_edit_distance(
                g1, g2, include_value_distance=include_value_distance, timeout_seconds=exact_timeout_seconds
            )
            exact_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            fast_val = _fast_dag_edit_distance(
                g1, g2, include_value_distance=include_value_distance
            )
            fast_ms = (time.perf_counter() - t1) * 1000.0

            if exact_val is None:
                bucket_timeouts += 1
                total_timeouts += 1
                continue

            e_norm = min(1.0, exact_val / max_size)
            f_norm = min(1.0, fast_val / max_size)

            bucket_exact_norm.append(e_norm)
            bucket_fast_norm.append(f_norm)
            bucket_exact_ms.append(exact_ms)
            bucket_fast_ms.append(fast_ms)

            all_exact_norm.append(e_norm)
            all_fast_norm.append(f_norm)
            all_exact_ms.append(exact_ms)
            all_fast_ms.append(fast_ms)

        if bucket_exact_norm:
            abs_errs = [abs(e - f) for e, f in zip(bucket_exact_norm, bucket_fast_norm)]
            pr, sr = _safe_correlation(bucket_exact_norm, bucket_fast_norm)
            mean_e_ms = float(np.mean(bucket_exact_ms))
            mean_f_ms = float(np.mean(bucket_fast_ms))
            speedup = mean_e_ms / max(mean_f_ms, 1e-6)
            buckets.append(
                GEDSizeBucketMetrics(
                    num_nodes=n_nodes,
                    num_pairs_evaluated=len(bucket_exact_norm),
                    exact_timeouts=bucket_timeouts,
                    mean_exact_ms=round(mean_e_ms, 4),
                    mean_fast_ms=round(mean_f_ms, 4),
                    speedup_factor=round(speedup, 2),
                    mae_normalized=round(float(np.mean(abs_errs)), 4),
                    max_abs_error_normalized=round(float(np.max(abs_errs)), 4),
                    pearson_r=pr,
                    spearman_rho=sr,
                )
            )

    if all_exact_norm:
        overall_errs = [abs(e - f) for e, f in zip(all_exact_norm, all_fast_norm)]
        o_pr, o_sr = _safe_correlation(all_exact_norm, all_fast_norm)
        overall_speedup = float(np.mean(all_exact_ms)) / max(float(np.mean(all_fast_ms)), 1e-6)
        overall_mae = float(np.mean(overall_errs))
        overall_max = float(np.max(overall_errs))
    else:
        o_pr, o_sr, overall_speedup, overall_mae, overall_max = 0.0, 0.0, 0.0, 0.0, 0.0

    return GEDBenchmarkReport(
        include_value_distance=include_value_distance,
        exact_timeout_seconds=exact_timeout_seconds,
        total_pairs_compared=len(all_exact_norm),
        total_exact_timeouts=total_timeouts,
        overall_mae_normalized=round(overall_mae, 4),
        overall_max_abs_error_normalized=round(overall_max, 4),
        overall_pearson_r=o_pr,
        overall_spearman_rho=o_sr,
        overall_speedup_factor=round(overall_speedup, 2),
        size_buckets=buckets,
    )


def sweep_tdi_thresholds(
    cohorts: Sequence[Tuple[List[TrajectoryDAG], bool]],
    thresholds: Sequence[float] = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00),
    include_value_distance: bool = True,
) -> List[Dict[str, Any]]:
    """Evaluate precision, recall, and F1 of TDI across candidate threshold cutoffs.

    Args:
        cohorts: Sequence of `(trajectories, expected_compliant)` pairs, where
            `expected_compliant=True` indicates a structurally valid/deterministic cohort
            and `False` indicates a drifted/non-compliant cohort.
        thresholds: Cutoff values to sweep.
    """
    scored = [
        (compute_tdi(trajs, threshold=0.0, include_value_distance=include_value_distance).tdi, label)
        for trajs, label in cohorts
    ]
    rows: List[Dict[str, Any]] = []
    for tau in thresholds:
        tp = sum(1 for score, label in scored if (score >= tau) and label)
        fp = sum(1 for score, label in scored if (score >= tau) and not label)
        fn = sum(1 for score, label in scored if (score < tau) and label)
        tn = sum(1 for score, label in scored if (score < tau) and not label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / max(1, len(scored))
        rows.append(
            {
                "threshold": round(float(tau), 2),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "accuracy": round(accuracy, 4),
            }
        )
    return rows
