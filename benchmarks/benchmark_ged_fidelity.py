"""Reproducible Benchmark: Exact NetworkX GED vs. Fast Hungarian DAG Edit Distance.

Evaluates approximation fidelity (MAE, max error, Pearson r, Spearman rho) and
wall-clock speedup across DAG sizes |V| in {2, 3, 4, 5, 6}.
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from aegis.eval_engine.ged_benchmark import benchmark_ged_approximation


def main() -> None:
    report = benchmark_ged_approximation(
        node_counts=(2, 3, 4, 5, 6),
        include_value_distance=True,
        exact_timeout_seconds=2.0,
        seed=42,
    )
    print("\n=== Aegis Exact vs. Fast Hungarian GED Fidelity Benchmark ===\n")
    print(report.to_markdown_table())
    print(
        f"\nOverall ({report.total_pairs_compared} pairs, {report.total_exact_timeouts} exact timeouts): "
        f"MAE={report.overall_mae_normalized:.4f}, MaxErr={report.overall_max_abs_error_normalized:.4f}, "
        f"Pearson r={report.overall_pearson_r:.4f}, Spearman rho={report.overall_spearman_rho:.4f}, "
        f"Mean Speedup={report.overall_speedup_factor:.1f}x"
    )


if __name__ == "__main__":
    main()
