"""Unit tests for tau-bench / BFCL adapters, literature baselines, and Exact vs. Fast GED hooks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aegis.core.models import ToolNode, TrajectoryDAG
from aegis.eval_engine import (
    BFCLAdapter,
    TauBenchAdapter,
    benchmark_ged_approximation,
    compare_tdi_vs_baselines,
    compute_exact_sequence_match,
    compute_levenshtein_tool_similarity,
    compute_pass_at_k,
    compute_pass_hat_k,
    parse_pythonic_tool_call,
    sweep_tdi_thresholds,
)


def test_tau_bench_adapter_openai_traj_and_grouping(tmp_path: Path):
    records = [
        {
            "task_id": 101,
            "trial": 0,
            "reward": 1.0,
            "model": "gpt-4o",
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 500},
            },
            "traj": [
                {"role": "user", "content": "Cancel my order #W900"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_order_details",
                                "arguments": '{"order_id": "#W900"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "get_order_details",
                    "content": '{"status": "pending"}',
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "cancel_pending_order",
                                "arguments": '{"order_id": "#W900", "reason": "no longer needed"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_2",
                    "name": "cancel_pending_order",
                    "content": '{"status": "cancelled"}',
                },
            ],
        },
        {
            "task_id": 101,
            "trial": 1,
            "reward": 1.0,
            "actions": [
                {"name": "get_order_details", "kwargs": {"order_id": "#W900"}},
                {
                    "name": "cancel_pending_order",
                    "kwargs": {"order_id": "#W900", "reason": "no longer needed"},
                },
            ],
        },
    ]

    log_file = tmp_path / "tau_retail.jsonl"
    log_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    adapter = TauBenchAdapter(domain="retail")
    grouped = adapter.from_file(log_file)
    assert "tau_bench_retail_task_101" in grouped
    trajs = grouped["tau_bench_retail_task_101"]
    assert len(trajs) == 2

    t0, t1 = trajs[0], trajs[1]
    assert t0.resolved is True
    assert t0.get_tool_sequence() == ["get_order_details", "cancel_pending_order"]
    assert t0.edges == [("step_1", "step_2")]
    assert t0.tool_nodes["step_1"].output == '{"status": "pending"}'
    assert len(t0.spans) == 1
    assert t0.spans[0].attributes["cached_tokens"] == 500
    assert t1.get_tool_sequence() == ["get_order_details", "cancel_pending_order"]

    comp = compare_tdi_vs_baselines(trajs, k=2)
    assert comp.tdi_full_semantic == 1.0
    assert comp.pass_at_1 == 1.0
    assert comp.pass_hat_k == 1.0
    assert comp.masked_drift_gap == 0.0


def test_bfcl_adapter_pythonic_calls_and_parallel_turn_dag():
    parsed = parse_pythonic_tool_call("GorillaFileSystem.mv(source='a.txt', destination='b.txt')")
    assert parsed == ("GorillaFileSystem.mv", {"source": "a.txt", "destination": "b.txt"})

    record = {
        "id": "multi_turn_base_7",
        "trial": 0,
        "valid": True,
        "model_name": "qwen2.5-coder:7b-instruct",
        "input_token_count": 420,
        "output_token_count": 65,
        "latency": 1.2,
        "result": [
            ["cd(folder='workspace')", "ls(a=True)"],
            ["mv(source='draft.txt', destination='final.txt')"],
        ],
    }

    adapter = BFCLAdapter(category="multi_turn_base")
    dag = adapter.from_record(record)
    assert dag.resolved is True
    assert len(dag.tool_nodes) == 3
    assert dag.tool_nodes["step_1"].tool_name == "cd"
    assert dag.tool_nodes["step_2"].tool_name == "ls"
    assert dag.tool_nodes["step_3"].tool_name == "mv"
    # Parallel calls step_1 and step_2 both feed into turn-2 call step_3
    assert ("step_1", "step_3") in dag.edges
    assert ("step_2", "step_3") in dag.edges
    assert ("step_1", "step_2") not in dag.edges
    assert dag.total_prompt_tokens() == 420
    assert dag.total_completion_tokens() == 65


def test_baseline_metrics_pass_at_k_pass_hat_k_and_masked_drift():
    # 3 out of 5 resolved -> Pass@1 = 0.6, Pass@2 = 1 - C(2,2)/C(5,2) = 0.9, pass^2 = C(3,2)/C(5,2) = 0.3
    outcomes = [True, True, True, False, False]
    assert compute_pass_at_k(outcomes, k=1) == pytest.approx(0.6, abs=1e-6)
    assert compute_pass_at_k(outcomes, k=2) == pytest.approx(0.9, abs=1e-6)
    assert compute_pass_hat_k(outcomes, k=2) == pytest.approx(0.3, abs=1e-6)

    # All 3 rollouts resolve (Pass@1 = 1.0), but take divergent tool sequences
    t1 = TrajectoryDAG(trajectory_id="r1", resolved=True)
    t1.add_tool_node(ToolNode(node_id="s1", tool_name="order_lookup", arguments={"id": "1"}))
    t1.add_tool_node(ToolNode(node_id="s2", tool_name="policy_check", arguments={"id": "1"}))
    t1.add_dependency("s1", "s2")

    t2 = TrajectoryDAG(trajectory_id="r2", resolved=True)
    t2.add_tool_node(ToolNode(node_id="s1", tool_name="order_lookup", arguments={"id": "1"}))
    t2.add_tool_node(ToolNode(node_id="s2", tool_name="issue_refund", arguments={"id": "1"}))
    t2.add_dependency("s1", "s2")

    assert compute_exact_sequence_match([t1, t2]) == 0.0
    assert compute_levenshtein_tool_similarity([t1, t2]) == 0.5

    report = compare_tdi_vs_baselines([t1, t2], k=2)
    assert report.pass_at_1 == 1.0
    assert report.pass_hat_k == 1.0
    assert report.tdi_full_semantic < 0.85
    assert report.masked_drift_gap > 0.15
    assert report.tdi_gate_passed is False


def test_exact_vs_fast_ged_benchmark_and_threshold_sweep():
    ged_report = benchmark_ged_approximation(
        node_counts=(2, 3, 4),
        exact_timeout_seconds=1.5,
        seed=42,
    )
    assert ged_report.total_pairs_compared >= 18
    assert ged_report.overall_pearson_r >= 0.90
    assert ged_report.overall_mae_normalized <= 0.10
    md = ged_report.to_markdown_table()
    assert "Exact GED (ms)" in md
    assert "Fast GED (ms)" in md

    # Build one compliant cohort (value-only drift) and one drifted cohort (tool swap)
    compliant = []
    for i in range(3):
        d = TrajectoryDAG(trajectory_id=f"c_{i}", resolved=True)
        d.add_tool_node(ToolNode(node_id="s1", tool_name="order_lookup", arguments={"order_id": "ORD-1"}))
        d.add_tool_node(ToolNode(node_id="s2", tool_name="policy_check", arguments={"note": f"check_{i}"}))
        d.add_dependency("s1", "s2")
        compliant.append(d)

    drifted = [compliant[0]]
    d_bad = TrajectoryDAG(trajectory_id="bad_1", resolved=True)
    d_bad.add_tool_node(ToolNode(node_id="s1", tool_name="order_lookup", arguments={"order_id": "ORD-1"}))
    d_bad.add_tool_node(ToolNode(node_id="s2", tool_name="issue_refund", arguments={"amount": 99.0}))
    d_bad.add_dependency("s1", "s2")
    drifted.append(d_bad)

    sweep = sweep_tdi_thresholds([(compliant, True), (drifted, False)], thresholds=(0.75, 0.85, 0.95))
    row_85 = [r for r in sweep if r["threshold"] == 0.85][0]
    assert row_85["f1"] == 1.0
    assert row_85["accuracy"] == 1.0
