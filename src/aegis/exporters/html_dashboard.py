"""Self-contained Interactive HTML Governance & FinOps Dashboard Generator.

Renders a zero-external-dependency HTML5 + inline SVG + vanilla JS control plane
dashboard featuring:
- Top governance & FinOps KPI cards (TDI, ECRT, MCP TAF, Wald's SPRT)
- Interactive Side-by-Side SVG Trajectory DAG Diff Viewer (BP-GED aligned)
- Inline SVG Wald's SPRT Boundary Trajectory Plot (Lambda_n vs. ln A / ln B)
- Multi-scenario benchmark tables & Stateless vs. Stateful MCP token bars
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from aegis.core.models import TrajectoryDAG
from aegis.core.pricing import PricingRegistry
from aegis.eval_engine.sprt import SPRTResult
from aegis.eval_engine.tdi import TDIResult, compute_tdi, diff_trajectories
from aegis.finops.ecrt import ECRTResult, compute_ecrt
from aegis.mcp_profiler.amplification import (
    MCPAmplificationAuditor,
    MCPAmplificationReport,
)


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script> element."""
    return json.dumps(obj, default=str).replace("</", "<\\/")


def _render_sprt_chart_svg(sprt_result: SPRTResult) -> str:
    """Render an inline SVG trajectory plot of Wald's SPRT log-likelihood ratio."""
    width = 760
    height = 240
    pad_l, pad_r, pad_t, pad_b = 64, 150, 28, 38
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    ln_a = float(sprt_result.upper_bound_ln_a)
    ln_b = float(sprt_result.lower_bound_ln_b)

    if sprt_result.llr_history:
        y_points = [0.0] + [float(v) for v in sprt_result.llr_history]
        outcomes: List[Optional[bool]] = [None] + list(sprt_result.outcomes_history)
    elif sprt_result.step > 0:
        y_points = [0.0, float(sprt_result.log_likelihood_ratio)]
        outcomes = [None, sprt_result.passed]
    else:
        y_points = [0.0]
        outcomes = [None]

    n_steps = max(len(y_points) - 1, 1)
    y_min = min(ln_b, min(y_points), -0.5) - 0.4
    y_max = max(ln_a, max(y_points), 0.5) + 0.4
    y_span = max(y_max - y_min, 1e-6)

    def sx(step_idx: int) -> float:
        return pad_l + (step_idx / n_steps) * plot_w

    def sy(val: float) -> float:
        return pad_t + (1.0 - ((val - y_min) / y_span)) * plot_h

    y_a = sy(ln_a)
    y_b = sy(ln_b)
    y_0 = sy(0.0)

    polyline_pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(y_points))

    # Build tick labels along X axis
    x_ticks_svg = ""
    tick_step = max(1, n_steps // 8)
    for i in range(0, n_steps + 1, tick_step):
        tx = sx(i)
        x_ticks_svg += (
            f"<line x1='{tx:.1f}' y1='{pad_t + plot_h}' x2='{tx:.1f}' y2='{pad_t + plot_h + 5}' stroke='#475569' />"
            f"<text x='{tx:.1f}' y='{height - 12}' fill='#94a3b8' font-size='11' text-anchor='middle'>n={i}</text>"
        )

    # Data point circles with tooltips
    dots_svg = ""
    for i, val in enumerate(y_points):
        cx, cy = sx(i), sy(val)
        outcome = outcomes[i] if i < len(outcomes) else None
        if i == 0:
            fill = "#94a3b8"
            label = "Step 0: Initial LLR = 0.000"
        elif outcome is True:
            fill = "#10b981"
            label = f"Rollout #{i}: RESOLVED | LLR = {val:.4f}"
        elif outcome is False:
            fill = "#ef4444"
            label = f"Rollout #{i}: FAILED | LLR = {val:.4f}"
        else:
            fill = "#38bdf8"
            label = f"Step {i}: LLR = {val:.4f}"
        dots_svg += (
            f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='4.5' fill='{fill}' stroke='#0f172a' stroke-width='1.5'>"
            f"<title>{html.escape(label)}</title></circle>"
        )

    # Highlight terminal point
    last_x = sx(len(y_points) - 1)
    last_y = sy(y_points[-1])
    decision_str = sprt_result.decision.value.upper()
    dec_color = "#10b981" if sprt_result.passed is True else ("#ef4444" if sprt_result.passed is False else "#f59e0b")

    return (
        f"<svg class='sprt-svg' viewBox='0 0 {width} {height}' role='img' "
        f"aria-label='Wald SPRT Log-Likelihood Ratio Boundary Plot'>"
        # Shaded accept / reject bands
        f"<rect x='{pad_l}' y='{pad_t}' width='{plot_w}' height='{max(0.0, y_a - pad_t):.1f}' fill='rgba(16,185,129,0.10)' />"
        f"<rect x='{pad_l}' y='{y_b:.1f}' width='{plot_w}' height='{max(0.0, (pad_t + plot_h) - y_b):.1f}' fill='rgba(239,68,68,0.10)' />"
        # Plot border
        f"<rect x='{pad_l}' y='{pad_t}' width='{plot_w}' height='{plot_h}' fill='none' stroke='#334155' rx='4' />"
        # Zero baseline
        f"<line x1='{pad_l}' y1='{y_0:.1f}' x2='{pad_l + plot_w}' y2='{y_0:.1f}' stroke='#475569' stroke-dasharray='3,4' />"
        f"<text x='{pad_l - 8}' y='{y_0 + 4:.1f}' fill='#94a3b8' font-size='11' text-anchor='end'>0.0</text>"
        # Upper Accept H1 bound
        f"<line x1='{pad_l}' y1='{y_a:.1f}' x2='{pad_l + plot_w}' y2='{y_a:.1f}' stroke='#10b981' stroke-width='1.5' stroke-dasharray='6,4' />"
        f"<text x='{pad_l - 8}' y='{y_a + 4:.1f}' fill='#10b981' font-size='11' text-anchor='end'>{ln_a:.2f}</text>"
        f"<text x='{pad_l + plot_w + 8}' y='{y_a + 4:.1f}' fill='#10b981' font-size='11' font-weight='600'>ACCEPT H1 (ln A)</text>"
        # Lower Reject H0 bound
        f"<line x1='{pad_l}' y1='{y_b:.1f}' x2='{pad_l + plot_w}' y2='{y_b:.1f}' stroke='#ef4444' stroke-width='1.5' stroke-dasharray='6,4' />"
        f"<text x='{pad_l - 8}' y='{y_b + 4:.1f}' fill='#ef4444' font-size='11' text-anchor='end'>{ln_b:.2f}</text>"
        f"<text x='{pad_l + plot_w + 8}' y='{y_b + 4:.1f}' fill='#ef4444' font-size='11' font-weight='600'>REJECT H0 (ln B)</text>"
        # X axis ticks
        f"{x_ticks_svg}"
        # LLR trajectory polyline
        f"<polyline fill='none' stroke='#38bdf8' stroke-width='2.5' points='{polyline_pts}' />"
        f"{dots_svg}"
        # Terminal highlight ring & badge
        f"<circle cx='{last_x:.1f}' cy='{last_y:.1f}' r='8.5' fill='none' stroke='{dec_color}' stroke-width='2' />"
        f"<text x='{pad_l + plot_w + 8}' y='{last_y + 4:.1f}' fill='{dec_color}' font-size='11' font-weight='700'>{html.escape(decision_str)}</text>"
        # Y-axis title
        f"<text x='16' y='{pad_t + plot_h / 2:.1f}' fill='#94a3b8' font-size='11' "
        f"transform='rotate(-90 16 {pad_t + plot_h / 2:.1f})' text-anchor='middle'>Log-Likelihood Ratio (Λₙ)</text>"
        "</svg>"
    )


class HTMLDashboardExporter:
    """Renders an interactive, zero-external-dependency HTML dashboard for Aegis telemetry."""

    def __init__(self, title: str = "Aegis Agent Governance & FinOps Control Plane") -> None:
        self.title = title

    def _prepare_dag_diff_payload(
        self,
        trajectories: Sequence[TrajectoryDAG],
        comparison_trajectories: Optional[Sequence[TrajectoryDAG]] = None,
    ) -> Dict[str, Any]:
        """Build precomputed BP-GED pairwise diff payload for interactive browser inspection."""
        pool: List[TrajectoryDAG] = []
        seen_ids = set()

        for label_prefix, seq in (
            ("Canonical", trajectories[:4]),
            ("Comparison", (comparison_trajectories or [])[:4]),
        ):
            for idx, dag in enumerate(seq):
                tid = dag.trajectory_id
                if tid in seen_ids:
                    tid = f"{tid}_{label_prefix.lower()}_{idx}"
                    dag = dag.model_copy(update={"trajectory_id": tid})
                seen_ids.add(tid)
                pool.append(dag)

        if not pool:
            return {"trajectories": [], "diffs": {}, "default_ref": "", "default_cand": ""}

        traj_meta = [
            {
                "id": d.trajectory_id,
                "scenario_id": d.scenario_id,
                "resolved": d.resolved,
                "num_nodes": len(d.tool_nodes),
                "num_edges": len(d.edges),
            }
            for d in pool
        ]

        diffs: Dict[str, Any] = {}
        best_pair = (pool[0].trajectory_id, pool[0].trajectory_id)
        max_divergence = -1.0

        for i, ref_dag in enumerate(pool):
            for j, cand_dag in enumerate(pool):
                key = f"{ref_dag.trajectory_id}||{cand_dag.trajectory_id}"
                diff_obj = diff_trajectories(ref_dag, cand_dag, include_value_distance=True)
                diffs[key] = diff_obj
                if i == 0 and j > 0 and diff_obj["normalized_distance"] > max_divergence:
                    max_divergence = diff_obj["normalized_distance"]
                    best_pair = (ref_dag.trajectory_id, cand_dag.trajectory_id)

        return {
            "trajectories": traj_meta,
            "diffs": diffs,
            "default_ref": best_pair[0],
            "default_cand": best_pair[1],
        }

    def render_dashboard(
        self,
        trajectories: Sequence[TrajectoryDAG],
        tdi_result: Optional[TDIResult] = None,
        divergent_tdi_result: Optional[TDIResult] = None,
        ecrt_result: Optional[ECRTResult] = None,
        sprt_result: Optional[SPRTResult] = None,
        mcp_report: Optional[MCPAmplificationReport] = None,
        negotiation_benchmark: Optional[Dict[str, Any]] = None,
        hybrid_benchmark: Optional[Dict[str, Any]] = None,
        comparison_trajectories: Optional[Sequence[TrajectoryDAG]] = None,
    ) -> str:
        """Generate a complete self-contained HTML5 document summarizing governance and FinOps metrics."""
        registry = PricingRegistry()
        traj_list = list(trajectories)
        tdi_res = tdi_result or (compute_tdi(traj_list) if traj_list else None)
        ecrt_res = ecrt_result or (
            compute_ecrt(traj_list, pricing_registry=registry) if traj_list else None
        )
        if mcp_report is None:
            mcp_report = MCPAmplificationAuditor().simulate_trajectory(
                [
                    {"step": "order_lookup", "data": "Order #ORD-99824 retrieved"},
                    {"step": "tracking", "data": "FedEx package delayed in Chicago transit"},
                    {"step": "policy", "data": "Policy 402 allows instant refund up to $200"},
                    {"step": "arbitration", "data": "Refund issued to customer card ending 4410"},
                ]
            )

        tdi_val = f"{tdi_res.tdi:.4f}" if tdi_res else "N/A"
        tdi_status = (
            "PASSED" if (tdi_res and tdi_res.is_deterministic) else "FAILED"
        )
        ecrt_val = f"${ecrt_res.ecrt_usd:.5f}" if ecrt_res else "$0.00000"
        res_rate = f"{ecrt_res.resolution_rate * 100:.1f}%" if ecrt_res else "0.0%"
        taf_val = f"{mcp_report.token_amplification_factor:.2f}x"
        taf_savings = f"{mcp_report.percentage_token_reduction:.1f}%"

        # Build tool DAG rows for representative trajectory
        sample_dag = traj_list[0] if traj_list else None
        dag_rows_html = ""
        if sample_dag:
            upstream_map: Dict[str, List[str]] = {}
            for u, v in sample_dag.edges:
                upstream_map.setdefault(v, []).append(u)
            for nid, node in sample_dag.tool_nodes.items():
                deps = ", ".join(upstream_map.get(nid, [])) or "root"
                keys = ", ".join(node.schema_keys) or "-"
                dag_rows_html += (
                    f"<tr>"
                    f"<td><code>{html.escape(nid)}</code></td>"
                    f"<td><strong>{html.escape(node.tool_name)}</strong></td>"
                    f"<td><code>{html.escape(keys)}</code></td>"
                    f"<td><code>{html.escape(deps)}</code></td>"
                    f"<td>{node.duration_ms:.1f} ms</td>"
                    f"<td><span class='badge pass'>{html.escape(node.status.upper())}</span></td>"
                    f"</tr>"
                )

        # Build MCP turn bars
        mcp_rows_html = ""
        max_stateless = max((t.stateless_tokens for t in mcp_report.turns), default=1)
        for t in mcp_report.turns:
            sl_pct = min(100.0, (t.stateless_tokens / max_stateless) * 100.0)
            sf_pct = min(100.0, (t.stateful_tokens / max_stateless) * 100.0)
            mcp_rows_html += (
                f"<tr>"
                f"<td>Turn {t.turn_index + 1}</td>"
                f"<td>{t.stateless_tokens:,} tok "
                f"<div class='bar-track'><div class='bar-fill warn' style='width:{sl_pct:.1f}%'></div></div></td>"
                f"<td>{t.stateful_tokens:,} tok "
                f"<div class='bar-track'><div class='bar-fill ok' style='width:{sf_pct:.1f}%'></div></div></td>"
                f"</tr>"
            )

        # Multi-scenario benchmark summary rows
        scenario_rows_html = ""
        if negotiation_benchmark:
            scenario_rows_html += (
                f"<tr>"
                f"<td><strong>Runaway Negotiation Loop Stress Test</strong></td>"
                f"<td>Streaming Circuit Breaker (Cycle Limit=2)</td>"
                f"<td>{negotiation_benchmark['ungoverned_turns']} turns (${negotiation_benchmark['ungoverned_cost_usd']:.5f})</td>"
                f"<td>{negotiation_benchmark['governed_turns_before_trip']} turns (${negotiation_benchmark['governed_cost_usd']:.5f})</td>"
                f"<td><span class='badge pass'>{negotiation_benchmark['cost_savings_pct']:.1f}% Cost Saved</span></td>"
                f"</tr>"
            )
        if hybrid_benchmark:
            scenario_rows_html += (
                f"<tr>"
                f"<td><strong>Hybrid SQL &amp; Schema Pipeline</strong></td>"
                f"<td>Apple Silicon MLX ({hybrid_benchmark['local_mlx_steps']} steps) + Cloud ({hybrid_benchmark['frontier_cloud_steps']} step)</td>"
                f"<td>100% Cloud (${hybrid_benchmark['cloud_only_cost_usd']:.5f})</td>"
                f"<td>Hybrid Edge-Cloud (${hybrid_benchmark['hybrid_cost_usd']:.5f})</td>"
                f"<td><span class='badge pass'>{hybrid_benchmark['arbitrage_savings_pct']:.1f}% Arbitrage Savings</span></td>"
                f"</tr>"
            )

        sprt_section = ""
        sprt_chart_block = ""
        if sprt_result:
            sprt_section = (
                f"<div class='card'>"
                f"<h3>Wald's SPRT Early-Stopping Gate</h3>"
                f"<p class='metric'>{html.escape(sprt_result.decision.value.upper())}</p>"
                f"<p class='sub'>Terminated at rollout <strong>#{sprt_result.step}</strong> "
                f"(Empirical reliability: {sprt_result.empirical_rate * 100:.1f}%)</p>"
                f"</div>"
            )
            sprt_chart_block = (
                "<h2>Wald's SPRT Sequential Boundary Trajectory</h2>"
                "<div class='panel'>"
                f"<p class='sub' style='margin-bottom:0.75rem;'>Log-likelihood ratio &Lambda;<sub>n</sub> tracked across "
                f"<strong>{sprt_result.step}</strong> sequential rollouts "
                f"(ln A = <code>{sprt_result.upper_bound_ln_a:.3f}</code>, "
                f"ln B = <code>{sprt_result.lower_bound_ln_b:.3f}</code>, "
                f"final &Lambda; = <code>{sprt_result.log_likelihood_ratio:.3f}</code>).</p>"
                f"{_render_sprt_chart_svg(sprt_result)}"
                "</div>"
            )

        # Interactive Side-by-Side SVG DAG Diff Viewer
        diff_payload = self._prepare_dag_diff_payload(traj_list, comparison_trajectories)
        dag_diff_block = ""
        if diff_payload["trajectories"]:
            options_ref = "".join(
                f"<option value='{html.escape(t['id'])}' {'selected' if t['id'] == diff_payload['default_ref'] else ''}>"
                f"{html.escape(t['id'])} ({t['num_nodes']} nodes)</option>"
                for t in diff_payload["trajectories"]
            )
            options_cand = "".join(
                f"<option value='{html.escape(t['id'])}' {'selected' if t['id'] == diff_payload['default_cand'] else ''}>"
                f"{html.escape(t['id'])} ({t['num_nodes']} nodes)</option>"
                for t in diff_payload["trajectories"]
            )
            dag_diff_block = f"""
    <h2>Interactive Trajectory DAG Diff Viewer (BP-GED Alignment)</h2>
    <div class="panel" id="dag-diff-panel">
      <div class="diff-controls">
        <label>
          <span class="sub">Reference Rollout (Baseline)</span>
          <select id="diff-ref-select" aria-label="Reference Rollout">{options_ref}</select>
        </label>
        <label>
          <span class="sub">Candidate Rollout (Compare)</span>
          <select id="diff-cand-select" aria-label="Candidate Rollout">{options_cand}</select>
        </label>
        <div class="diff-kpis" id="diff-kpis"></div>
      </div>
      <div class="legend">
        <span class="pill identical">IDENTICAL</span>
        <span class="pill value_drift">VALUE DRIFT (&le;0.25)</span>
        <span class="pill schema_drift">SCHEMA DRIFT</span>
        <span class="pill swapped">SWAPPED / MISSING / EXTRA</span>
      </div>
      <div class="diff-grid">
        <div class="svg-pane">
          <div class="pane-title">Reference DAG</div>
          <svg id="ref-dag-svg" class="dag-svg" role="img" aria-label="Reference Trajectory DAG"></svg>
        </div>
        <div class="svg-pane">
          <div class="pane-title">Candidate DAG</div>
          <svg id="cand-dag-svg" class="dag-svg" role="img" aria-label="Candidate Trajectory DAG"></svg>
        </div>
      </div>
      <div class="inspector" id="node-inspector">
        Click any tool node above to inspect its JSON arguments, schema keys, matched peer, and exact BP-GED substitution cost.
      </div>
    </div>
    <script id="aegis-diff-data" type="application/json">{_safe_json_for_script(diff_payload)}</script>
"""

        div_tdi_str = (
            f"Stochastic Divergent Cohort TDI: <strong>{divergent_tdi_result.tdi:.4f}</strong> (FAILED)"
            if divergent_tdi_result
            else "Threshold: &ge; 0.8500"
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(self.title)}</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0f172a;
      --surface: #1e293b;
      --surface-alt: #0b1220;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --pass: #10b981;
      --warn: #f59e0b;
      --orange: #f97316;
      --fail: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      padding: 2rem;
      line-height: 1.5;
    }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    header {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 1rem;
      margin-bottom: 2rem;
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 0.75rem;
    }}
    h1 {{ margin: 0; font-size: 1.65rem; }}
    h2 {{ font-size: 1.2rem; margin-top: 2rem; color: var(--accent); }}
    h3 {{ margin: 0 0 0.5rem 0; font-size: 0.95rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 1.25rem;
    }}
    .card, .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.75rem;
      padding: 1.25rem;
    }}
    .metric {{ font-size: 2rem; font-weight: 700; margin: 0.25rem 0; }}
    .sub {{ font-size: 0.85rem; color: var(--muted); margin: 0; }}
    .badge {{
      display: inline-block;
      padding: 0.15rem 0.55rem;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
    }}
    .badge.pass {{ background: rgba(16, 185, 129, 0.2); color: var(--pass); }}
    .badge.fail {{ background: rgba(239, 68, 68, 0.2); color: var(--fail); }}
    .badge.warn {{ background: rgba(245, 158, 11, 0.2); color: var(--warn); }}
    .diff-controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 1rem;
      align-items: flex-end;
      justify-content: space-between;
      margin-bottom: 0.9rem;
    }}
    .diff-controls label {{
      display: flex;
      flex-direction: column;
      gap: 0.3rem;
      min-width: 240px;
    }}
    select {{
      background: var(--surface-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 0.45rem;
      padding: 0.45rem 0.65rem;
      font-size: 0.85rem;
    }}
    .diff-kpis {{
      display: flex;
      gap: 0.75rem;
      flex-wrap: wrap;
      align-items: center;
    }}
    .legend {{
      display: flex;
      gap: 0.5rem;
      flex-wrap: wrap;
      margin-bottom: 0.9rem;
    }}
    .pill {{
      font-size: 0.72rem;
      font-weight: 700;
      padding: 0.15rem 0.55rem;
      border-radius: 999px;
      letter-spacing: 0.03em;
    }}
    .pill.identical {{ background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid rgba(16,185,129,0.45); }}
    .pill.value_drift {{ background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid rgba(245,158,11,0.45); }}
    .pill.schema_drift {{ background: rgba(249,115,22,0.2); color: #fb923c; border: 1px solid rgba(249,115,22,0.45); }}
    .pill.swapped {{ background: rgba(239,68,68,0.2); color: #f87171; border: 1px solid rgba(239,68,68,0.45); }}
    .diff-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
      gap: 1rem;
    }}
    .svg-pane {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 0.6rem;
      padding: 0.75rem;
      overflow-x: auto;
    }}
    .pane-title {{
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 0.5rem;
      font-weight: 600;
    }}
    .dag-svg, .sprt-svg {{
      width: 100%;
      height: auto;
      display: block;
    }}
    .dag-node {{ cursor: pointer; transition: opacity 0.15s ease; }}
    .dag-node:hover {{ opacity: 0.92; }}
    .inspector {{
      margin-top: 0.9rem;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
      padding: 0.75rem 1rem;
      font-size: 0.85rem;
      color: var(--muted);
      overflow-x: auto;
    }}
    .inspector pre {{
      margin: 0.4rem 0 0 0;
      color: #e2e8f0;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.8rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.75rem;
      overflow: hidden;
      margin-top: 0.75rem;
    }}
    th, td {{
      text-align: left;
      padding: 0.75rem 1rem;
      border-bottom: 1px solid var(--border);
      font-size: 0.9rem;
    }}
    th {{ color: var(--muted); font-weight: 600; background: rgba(15, 23, 42, 0.4); }}
    .bar-track {{
      width: 100%;
      height: 8px;
      background: rgba(255, 255, 255, 0.08);
      border-radius: 4px;
      margin-top: 4px;
      overflow: hidden;
    }}
    .bar-fill {{ height: 100%; border-radius: 4px; }}
    .bar-fill.ok {{ background: var(--pass); }}
    .bar-fill.warn {{ background: var(--warn); }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85em; color: var(--accent); }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>{html.escape(self.title)}</h1>
        <p class="sub">Statistical Trajectory Determinism, Protocol Profiling &amp; Apple Silicon FinOps Control Plane</p>
      </div>
      <span class="badge {'pass' if tdi_status == 'PASSED' else 'fail'}">GATE STATUS: {tdi_status}</span>
    </header>

    <section class="grid">
      <div class="card">
        <h3>Trajectory Determinism (TDI)</h3>
        <p class="metric">{tdi_val}</p>
        <p class="sub">{div_tdi_str}</p>
      </div>
      <div class="card">
        <h3>Effective Cost / Resolved (ECRT)</h3>
        <p class="metric">{ecrt_val}</p>
        <p class="sub">Empirical Resolution Rate: <strong>{res_rate}</strong></p>
      </div>
      <div class="card">
        <h3>MCP Token Amplification (TAF)</h3>
        <p class="metric">{taf_val}</p>
        <p class="sub">Stateful Pointer Token Savings: <strong>{taf_savings}</strong></p>
      </div>
      {sprt_section}
    </section>

    {dag_diff_block}

    {sprt_chart_block}

    <h2>Multi-Scenario Governance &amp; FinOps Benchmarks</h2>
    <table>
      <thead>
        <tr>
          <th>Scenario</th>
          <th>Active Governance Mechanism</th>
          <th>Ungoverned / Cloud Baseline</th>
          <th>Aegis Governed Outcome</th>
          <th>Unit Economics Impact</th>
        </tr>
      </thead>
      <tbody>
        {scenario_rows_html or "<tr><td colspan='5'>Standard Marketplace Dispute Resolution Cohort Evaluated</td></tr>"}
      </tbody>
    </table>

    <h2>Canonical Trajectory Tool-Call DAG Topology</h2>
    <table>
      <thead>
        <tr>
          <th>Node ID</th>
          <th>Tool Name</th>
          <th>Schema Keys</th>
          <th>Causal Dependencies</th>
          <th>Latency</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>
        {dag_rows_html}
      </tbody>
    </table>

    <h2>Stateless vs. Stateful MCP Context Token Profile</h2>
    <table>
      <thead>
        <tr>
          <th>Turn</th>
          <th>Stateless MCP (Full History Re-transmission)</th>
          <th>Stateful MCP (Session Pointer URN)</th>
        </tr>
      </thead>
      <tbody>
        {mcp_rows_html}
      </tbody>
    </table>
  </div>

  <script>
  (function() {{
    const dataEl = document.getElementById("aegis-diff-data");
    if (!dataEl) return;
    const payload = JSON.parse(dataEl.textContent || "{{}}");
    const refSel = document.getElementById("diff-ref-select");
    const candSel = document.getElementById("diff-cand-select");
    const kpiEl = document.getElementById("diff-kpis");
    const refSvg = document.getElementById("ref-dag-svg");
    const candSvg = document.getElementById("cand-dag-svg");
    const inspector = document.getElementById("node-inspector");

    const STATUS_COLORS = {{
      identical: {{ stroke: "#10b981", fill: "rgba(16,185,129,0.14)", text: "#34d399" }},
      value_drift: {{ stroke: "#f59e0b", fill: "rgba(245,158,11,0.14)", text: "#fbbf24" }},
      schema_drift: {{ stroke: "#f97316", fill: "rgba(249,115,22,0.14)", text: "#fb923c" }},
      swapped: {{ stroke: "#ef4444", fill: "rgba(239,68,68,0.16)", text: "#f87171" }},
      missing: {{ stroke: "#ef4444", fill: "rgba(239,68,68,0.16)", text: "#f87171" }},
      extra: {{ stroke: "#ef4444", fill: "rgba(239,68,68,0.16)", text: "#f87171" }}
    }};

    function computeLayers(nodes, edges) {{
      const inDeg = {{}};
      const adj = {{}};
      nodes.forEach(n => {{ inDeg[n.node_id] = 0; adj[n.node_id] = []; }});
      edges.forEach(e => {{
        if (adj[e.from] && inDeg[e.to] !== undefined) {{
          adj[e.from].push(e.to);
          inDeg[e.to] += 1;
        }}
      }});
      const depth = {{}};
      const queue = [];
      nodes.forEach(n => {{
        if (inDeg[n.node_id] === 0) {{
          depth[n.node_id] = 0;
          queue.push(n.node_id);
        }}
      }});
      while (queue.length > 0) {{
        const u = queue.shift();
        (adj[u] || []).forEach(v => {{
          depth[v] = Math.max(depth[v] || 0, (depth[u] || 0) + 1);
          inDeg[v] -= 1;
          if (inDeg[v] <= 0) queue.push(v);
        }});
      }}
      const layers = [];
      nodes.forEach((n, idx) => {{
        const d = depth[n.node_id] !== undefined ? depth[n.node_id] : idx;
        if (!layers[d]) layers[d] = [];
        layers[d].push(n);
      }});
      return layers.filter(Boolean);
    }}

    function svgEl(tag, attrs) {{
      const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [k, v] of Object.entries(attrs || {{}})) el.setAttribute(k, String(v));
      return el;
    }}

    function renderDagSvg(svg, nodes, edges, sideLabel) {{
      svg.innerHTML = "";
      if (!nodes || nodes.length === 0) {{
        svg.setAttribute("viewBox", "0 0 420 80");
        const t = svgEl("text", {{ x: 210, y: 44, fill: "#94a3b8", "font-size": 13, "text-anchor": "middle" }});
        t.textContent = "No tool nodes recorded";
        svg.appendChild(t);
        return;
      }}
      const layers = computeLayers(nodes, edges);
      const nodeW = 196, nodeH = 62, gapX = 20, gapY = 34, pad = 20;
      const maxCols = Math.max(...layers.map(l => l.length), 1);
      const totalW = Math.max(420, pad * 2 + maxCols * nodeW + (maxCols - 1) * gapX);
      const totalH = pad * 2 + layers.length * nodeH + Math.max(0, layers.length - 1) * gapY;
      svg.setAttribute("viewBox", `0 0 ${{totalW}} ${{totalH}}`);

      // Arrowhead markers
      const defs = svgEl("defs");
      [["arrow-ok", "#64748b"], ["arrow-bad", "#ef4444"]].forEach(([id, col]) => {{
        const m = svgEl("marker", {{ id: `${{id}}-${{sideLabel}}`, markerWidth: 8, markerHeight: 8, refX: 7, refY: 4, orient: "auto" }});
        const p = svgEl("path", {{ d: "M0,1 L8,4 L0,7 Z", fill: col }});
        m.appendChild(p);
        defs.appendChild(m);
      }});
      svg.appendChild(defs);

      const pos = {{}};
      layers.forEach((layer, rIdx) => {{
        const rowW = layer.length * nodeW + (layer.length - 1) * gapX;
        const startX = (totalW - rowW) / 2;
        const y = pad + rIdx * (nodeH + gapY);
        layer.forEach((node, cIdx) => {{
          pos[node.node_id] = {{ x: startX + cIdx * (nodeW + gapX), y }};
        }});
      }});

      // Render edges
      edges.forEach(e => {{
        const p1 = pos[e.from], p2 = pos[e.to];
        if (!p1 || !p2) return;
        const isMatched = e.status === "matched";
        const x1 = p1.x + nodeW / 2, y1 = p1.y + nodeH;
        const x2 = p2.x + nodeW / 2, y2 = p2.y - 2;
        const midY = (y1 + y2) / 2;
        const path = svgEl("path", {{
          d: `M ${{x1}} ${{y1}} C ${{x1}} ${{midY}}, ${{x2}} ${{midY}}, ${{x2}} ${{y2}}`,
          fill: "none",
          stroke: isMatched ? "#64748b" : "#ef4444",
          "stroke-width": isMatched ? 1.8 : 2.2,
          "stroke-dasharray": isMatched ? "" : "5,4",
          "marker-end": `url(#${{isMatched ? "arrow-ok" : "arrow-bad"}}-${{sideLabel}})`
        }});
        svg.appendChild(path);
      }});

      // Render nodes
      nodes.forEach(node => {{
        const p = pos[node.node_id];
        if (!p) return;
        const pal = STATUS_COLORS[node.status] || STATUS_COLORS.identical;
        const g = svgEl("g", {{ class: "dag-node", tabindex: "0", role: "button" }});

        g.appendChild(svgEl("rect", {{
          x: p.x, y: p.y, width: nodeW, height: nodeH, rx: 8,
          fill: pal.fill, stroke: pal.stroke, "stroke-width": 1.6
        }}));

        const title = svgEl("text", {{ x: p.x + 10, y: p.y + 21, fill: "#f8fafc", "font-size": 12.5, "font-weight": 700 }});
        title.textContent = node.tool_name.length > 24 ? node.tool_name.slice(0, 23) + "…" : node.tool_name;
        g.appendChild(title);

        const keysStr = (node.schema_keys || []).join(", ") || "(no args)";
        const sub = svgEl("text", {{ x: p.x + 10, y: p.y + 39, fill: "#94a3b8", "font-size": 10.5 }});
        sub.textContent = keysStr.length > 29 ? keysStr.slice(0, 28) + "…" : keysStr;
        g.appendChild(sub);

        const badge = svgEl("text", {{ x: p.x + 10, y: p.y + 54, fill: pal.text, "font-size": 9.5, "font-weight": 700 }});
        badge.textContent = `${{node.node_id}} · ${{node.status.toUpperCase().replace("_", " ")}} (cost=${{node.subst_cost}})`;
        g.appendChild(badge);

        const inspect = () => {{
          inspector.textContent = "";
          const header = document.createElement("div");
          const strong = document.createElement("strong");
          strong.textContent = `[${{sideLabel.toUpperCase()}}] ${{node.node_id}}: ${{node.tool_name}}`;
          header.appendChild(strong);

          const meta = document.createElement("span");
          meta.textContent = ` — Status: ${{node.status.toUpperCase()}} | Subst Cost: ${{node.subst_cost}} | Matched Peer: ${{node.matched_peer || "none"}}`;
          header.appendChild(meta);

          const pre = document.createElement("pre");
          pre.textContent = JSON.stringify(node.arguments || {{}}, null, 2);
          inspector.appendChild(header);
          inspector.appendChild(pre);
        }};
        g.addEventListener("click", inspect);
        g.addEventListener("keydown", ev => {{ if (ev.key === "Enter" || ev.key === " ") inspect(); }});
        svg.appendChild(g);
      }});
    }}

    function updateDiff() {{
      const key = `${{refSel.value}}||${{candSel.value}}`;
      const diff = payload.diffs[key];
      if (!diff) return;
      const badgeCls = diff.pairwise_tdi >= 0.85 ? "pass" : "fail";
      kpiEl.innerHTML =
        `<span class="badge ${{badgeCls}}">Pairwise TDI: ${{diff.pairwise_tdi.toFixed(4)}}</span>` +
        `<span class="badge warn">BP-GED: ${{diff.raw_edit_distance.toFixed(2)}}</span>`;
      renderDagSvg(refSvg, diff.ref_nodes, diff.ref_edges, "ref");
      renderDagSvg(candSvg, diff.cand_nodes, diff.cand_edges, "cand");
    }}

    refSel.addEventListener("change", updateDiff);
    candSel.addEventListener("change", updateDiff);
    updateDiff();
  }})();
  </script>
</body>
</html>
"""

    def export_to_file(
        self,
        path: Union[str, Path],
        trajectories: Sequence[TrajectoryDAG],
        **kwargs: Any,
    ) -> Path:
        """Render and save the HTML dashboard to a file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        html_str = self.render_dashboard(trajectories, **kwargs)
        out_path.write_text(html_str, encoding="utf-8")
        return out_path
