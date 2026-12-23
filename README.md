<div align="center">
  <img src="docs/aegis_logo.svg" alt="Aegis Agent Governance Shield Emblem" width="112" />
  <h1>Aegis</h1>
  <p><em>Pass@k checks the answer. Aegis governs the path.</em></p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+" /></a>
    <a href="https://github.com/promptly-broken/aegis-agent-governance/releases"><img src="https://img.shields.io/badge/release-v0.2.0-10b981.svg" alt="Release v0.2.0" /></a>
    <img src="https://img.shields.io/badge/Architecture-Cloud_%2B_Apple_Silicon_(MLX%2FOllama)-orange.svg" alt="Architecture" />
    <a href="https://docs.pydantic.dev/"><img src="https://img.shields.io/badge/schema-Pydantic_v2-green.svg" alt="Pydantic v2" /></a>
  </p>
  <p>
    <strong>Aegis</strong> (<code>aegis-agent-governance</code>) is an enterprise-grade <strong>Agentic Statistical Evaluation, Protocol Profiling, and FinOps Governance Control Plane</strong> built for frontier cloud APIs (OpenAI, Anthropic, Gemini) and local Apple Silicon (MLX / Ollama) execution.
  </p>
</div>

---

## The Numbers

<p align="center">
  <img src="docs/benchmarks_card.svg" alt="Aegis Verified Benchmark Numbers" width="100%" />
</p>

> **Empirical Reports & Reproducible Artifacts:**
> - [Live Apple M5 Pro (48 GB) Benchmark Report (`benchmarks/results/live_apple_silicon_m5_pro_report.md`)](benchmarks/results/live_apple_silicon_m5_pro_report.md)
> - [Live Frontier Cloud & Wire-Contract Verification Report (`benchmarks/results/live_frontier_cloud_smoke_report.md`)](benchmarks/results/live_frontier_cloud_smoke_report.md)
> - [Interactive Governance & DAG Diff HTML Dashboard (`benchmarks/results/interactive_governance_dashboard.html`)](benchmarks/results/interactive_governance_dashboard.html)

---

## Interactive Governance & DAG Diff Dashboard

Inspect side-by-side BP-GED trajectory alignments (identical nodes, argument drift, swapped tools, missing/extra steps) alongside Wald's SPRT sequential boundary trajectories in a zero-dependency HTML report generated via `uv run aegis dashboard -o aegis_dashboard.html`.

<p align="center">
  <img src="docs/dashboard_preview.svg" alt="Aegis Interactive DAG Diff Viewer and SPRT Boundary Plot" width="100%" />
</p>

---

## System Architecture

![Aegis Agent Governance System Architecture](docs/architecture_diagram.svg)

> [System Architecture Vector Diagram (`docs/architecture_diagram.svg`)](docs/architecture_diagram.svg) | [Interactive HTML Diagram (`docs/architecture_diagram.html`)](docs/architecture_diagram.html)

---

## Key Pillars

1. **`aegis.core` — Trajectory DAG & Telemetry Representation**
   - Strictly typed execution spans and tool nodes via `Pydantic v2` and `networkx`.
   - Cycle detection, topological serialization, and multi-tier token/latency accounting.
   - Comprehensive pricing registry supporting frontier cloud APIs and local Apple Silicon (MLX / Ollama) amortized hardware & electricity TCO.

2. **`aegis.eval_engine` — Statistical Trajectory Evaluation Beyond LLM-as-a-Judge**
   - **Trajectory Determinism Index (TDI):** Quantifies structural, schema-key, and semantic argument stability of agent tool-call DAGs across $K$ Monte Carlo rollouts using neighborhood-aware Bipartite Graph Edit Distance (Riesen & Bunke BP-GED):
     $$TDI = 1 - \frac{1}{\binom{K}{2}} \sum_{i < j} \frac{d_{\text{edit}}(\tau_i, \tau_j)}{\max(|\tau_i|, |\tau_j|)}$$
   - **Sequential Probability Ratio Testing (SPRT & Stratified SPRT):** Implements Wald's SPRT (`SequentialProbabilityRatioTest`) plus `StratifiedSPRT` (Bonferroni per-stratum gating & shuffled-order pooled streaming) to terminate CI/CD evaluation loops early with verified statistical power guarantees ($\alpha=0.05, \beta=0.10$) even across heterogeneous task suites.
   - **Benchmark Adapters & Literature Baselines:** Native `TauBenchAdapter` ($\tau$-bench Retail/Airline) and `BFCLAdapter` (BFCL v3 multi-turn AST parser), plus unbiased `Pass@k`, $\tau$-bench `pass^k`, Exact Sequence Match, Levenshtein tool similarity, and Exact vs. Fast GED fidelity & threshold-sweep benchmarks (`benchmark_ged_approximation`, `sweep_tdi_thresholds`).

3. **`aegis.finops` — Unit Economics, ECRT & Hybrid Arbitrage**
   - **Effective Cost per Resolved Trajectory (ECRT):** Computes true business unit economics factoring in empirical task resolution probability:
     $$ECRT = \frac{\sum_{m \in \mathcal{M}} (T_{\text{in}, m} \cdot c_{\text{in}, m} + T_{\text{out}, m} \cdot c_{\text{out}, m}) + C_{\text{infra}}}{\mathbb{P}(\text{Task Success})}$$
   - **Runaway Loop Circuit Breaker:** Detects cyclic tool-call patterns and halts runaway token consumption before SLA budgets are breached.
   - **Hybrid Edge/Cloud Complexity Router:** Automatically offloads deterministic sub-tasks to local Apple Silicon engines while preserving frontier cloud tokens for high-entropy reasoning.

4. **`aegis.mcp_profiler` — Stateful vs. Stateless MCP Telemetry**
   - Benchmarks Token Amplification Factor (TAF) and serialization overhead between stateless context re-transmission and Redis-backed session persistence.

5. **`aegis.pytest_plugin` — Automated CI/CD Regression Gates**
   - Decorate async agent tests with `@assert_agent_governance(min_tdi=0.85, max_ecrt_usd=0.015, max_loops=2)` to block regressions in GitHub Actions.

6. **`aegis.integrations` — Framework Middleware & Auto-Instrumentation**
   - Drop-in callbacks and interceptors for **LangGraph** (`LangGraphGovernanceCallback`), **OpenAI Agents SDK** (`OpenAIAgentsGovernanceHooks`), **MCP Client Sessions** (`GovernedMCPSessionProxy`), and function tools (`@governed_tool`).

7. **`aegis.exporters` — OpenTelemetry (OTLP/JSON), JSONL Audit & Interactive HTML Dashboard Exporters**
   - Export governed `TrajectoryDAG` traces, TDI scores, and ECRT metrics to **OpenTelemetry (`OTLPTraceExporter`)** (compatible with Arize Phoenix, Langfuse, and Jaeger) and append-only **JSONL compliance logs (`JSONLAuditExporter`)**.
   - Render zero-dependency interactive reports via **`HTMLDashboardExporter`** featuring a **Side-by-Side SVG Trajectory DAG Diff Viewer** (aligned via BP-GED `diff_trajectories` with click-to-inspect JSON arguments) and an inline SVG **Wald's SPRT Boundary Trajectory Plot** ($\Lambda_n$ vs. $\ln A / \ln B$).

---

## Directory Layout

```text
aegis-agent-governance/
├── ci/
│   └── agent-governance-gate.yml             # CI/CD governance gate workflow
├── docs/
│   ├── aegis_logo.svg                        # Hero shield & DAG vector emblem
│   ├── benchmarks_card.svg                   # Verified benchmarks comparison card
│   ├── dashboard_preview.svg                 # Interactive DAG diff & SPRT preview
│   ├── architecture_diagram.svg              # System architecture vector diagram
│   ├── architecture_diagram.html             # Interactive HTML architecture diagram
│   └── rfcs/
│       ├── 001-tdi-vs-pass-at-k.md           # Deep dive: TDI vs Pass@k
│       ├── 002-stateful-vs-stateless-mcp-tco.md # MCP architecture analysis
│       └── 003-hybrid-edge-cloud-finops.md   # Apple Silicon MLX/Ollama TCO
├── src/
│   └── aegis/
│       ├── __init__.py                       # Package exports and versioning
│       ├── cli.py                            # Aegis Control Plane CLI
│       ├── core/
│       │   ├── models.py                     # Pydantic v2 Trace, Span, ToolNode, TrajectoryDAG
│       │   ├── pricing.py                    # Token cost registry (Cloud APIs + Apple Silicon TCO)
│       │   └── tracer.py                     # Async-safe contextvars runtime trajectory tracer
│       ├── eval_engine/
│       │   ├── tdi.py                        # Trajectory Determinism Index (BP-GED + value distance + diff)
│       │   ├── sprt.py                       # Wald's SPRT & StratifiedSPRT (Bonferroni + shuffled streaming)
│       │   ├── sprt_benchmark.py             # Monte Carlo SPRT calibration & heterogeneous order-bias suite
│       │   ├── adapters.py                   # tau-bench & BFCL multi-turn TrajectoryDAG adapters
│       │   ├── baselines.py                  # Pass@k, pass^k, exact-match & Levenshtein baselines
│       │   └── ged_benchmark.py              # Exact vs. Fast GED fidelity & threshold sweep hooks
│       ├── finops/
│       │   ├── ecrt.py                       # Effective Cost per Resolved Trajectory
│       │   ├── circuit_breaker.py            # Cycle detection & streaming SLA budget governor
│       │   └── router.py                     # Local MLX/Ollama vs Frontier Cloud arbitrage
│       ├── mcp_profiler/
│       │   ├── amplification.py              # Stateless vs Stateful MCP TAF auditor
│       │   └── state_store.py                # Memory & Redis SHA-256 pointer state stores
│       ├── integrations/
│       │   └── middleware.py                 # LangGraph, OpenAI Agents SDK, MCP Proxy, @governed_tool
│       ├── exporters/
│       │   ├── otlp.py                       # OpenTelemetry (OTLP/JSON) exporter
│       │   ├── jsonl.py                      # Append-only JSONL compliance audit exporter
│       │   └── html_dashboard.py             # Self-contained interactive HTML dashboard
│       └── pytest_plugin/
│           └── decorator.py                  # @assert_agent_governance decorator
├── benchmarks/
│   ├── scenarios/                            # Dispute resolution, runaway loop & hybrid SQL scenarios
│   ├── results/                              # Live Apple Silicon & Frontier Cloud reports/dashboards
│   ├── benchmark_ged_fidelity.py             # Exact vs. Fast BP-GED fidelity & speedup benchmark
│   ├── benchmark_sprt_calibration.py         # Monte Carlo SPRT error calibration & order-bias benchmark
│   ├── run_live_hardware_benchmark.py        # Live Apple Silicon Ollama benchmark suite
│   └── generate_executive_report.py          # Markdown telemetry reporting
├── tests/                                    # 102 unit, wire-contract, adapter & live tests
├── CITATION.cff                              # Citation File Format metadata
├── pyproject.toml                            # Modern pyproject.toml with uv/hatchling
└── README.md                                 # Architecture, quickstart, and telemetry guide
```

---

## Quickstart

### Installation

```bash
# Clone the repository
git clone https://github.com/promptly-broken/aegis-agent-governance.git
cd aegis-agent-governance

# Install with uv
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### Aegis Control Plane CLI

Aegis includes a built-in command-line tool `aegis` to inspect, profile, and evaluate agent trajectories:

```bash
# 1. Run the Multi-Agent Marketplace Dispute Benchmark and print the Executive Report
uv run aegis report

# 2. Generate the Interactive HTML Governance & FinOps Dashboard
uv run aegis dashboard -o aegis_dashboard.html

# 3. Audit Model Context Protocol (MCP) Token Amplification Factor (TAF)
uv run aegis profile-mcp --turns 5 --payload-bytes 1024

# 4. Interactively score task entropy and route prompt to optimal tier (Apple Silicon vs Cloud)
uv run aegis route "Extract customer ID and order number from JSON schema"

# 5. Enforce CI/CD governance gate on a recorded trajectory file
uv run aegis eval -f path/to/trajectory.json --min-tdi 0.85 --max-ecrt 0.05 --strict

# 6. Export trajectories to OpenTelemetry (OTLP/JSON) or JSONL audit trails
uv run aegis export -f path/to/trajectory.json --format otlp -o traces_otlp.json
uv run aegis export -f path/to/trajectory.json --format jsonl -o audit_log.jsonl

# 7. Run Exact vs. Fast BP-GED Fidelity & Speedup Benchmark
uv run python benchmarks/benchmark_ged_fidelity.py

# 8. Run Monte Carlo SPRT Error Calibration & Heterogeneous Order-Bias Benchmark
uv run python benchmarks/benchmark_sprt_calibration.py
```

### Runtime Telemetry & Circuit Breaker Usage

```python
from aegis.core.tracer import AegisTracer
from aegis.finops.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitBreakerTrip

# 1. Configure circuit breaker with runaway cycle and SLA budget caps
config = CircuitBreakerConfig(max_cost_usd=0.05, max_cycle_repetitions=2)
tracer = AegisTracer(scenario_id="customer_dispute", circuit_breaker=CircuitBreaker(config))

# 2. Execute and trace agent actions
with tracer:
    with tracer.span("reasoning_step") as s:
        s.record_tokens(prompt_tokens=450, completion_tokens=120)

    # Automatically guarded: repeating tool cycles trips CircuitBreakerTrip
    t1 = tracer.record_tool_call("db_query", arguments={"user": 42})
    t2 = tracer.record_tool_call("api_lookup", depends_on=[t1.node_id])

    tracer.mark_resolved(True)

# 3. Access finalized Trajectory DAG with exact NetworkX representation & cost
dag = tracer.get_trajectory()
print(f"Total Trajectory Cost: ${dag.total_cost_usd():.5f}")
```

### Live End-to-End Demo

Execute the live demonstration scenario showcasing real-time circuit breaker trip interception, hybrid router arbitrage, and MCP pointer persistence:

```bash
uv run python examples/live_governed_agent.py
```

### Running the Test Suite

```bash
# Run all 102 comprehensive unit, wire-contract, adapter, and live verification tests
uv run pytest -v

# Run with test coverage
uv run pytest --cov=aegis
```

---

## Citation

If you use **Aegis (`aegis-agent-governance`)**, its Trajectory Determinism Index (TDI), SPRT governance gate, or FinOps/MCP profiling tools in your research or production engineering benchmarks, please cite this repository (also available via GitHub's **"Cite this repository"** button from [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{bhattacharjee2026aegis,
  author       = {Bhattacharjee, Sandip},
  title        = {{Aegis: Agentic Statistical Evaluation, Protocol Profiling, and FinOps Governance Control Plane}},
  year         = {2026},
  version      = {0.2.0},
  url          = {https://github.com/promptly-broken/aegis-agent-governance},
  license      = {Apache-2.0}
}
```

---

## License

Apache-2.0 License. See LICENSE for details.

