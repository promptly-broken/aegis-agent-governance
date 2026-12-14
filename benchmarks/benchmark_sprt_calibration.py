"""Reproducible Monte Carlo Benchmark: Wald's SPRT Calibration & Heterogeneous Order Bias.

1. Verifies empirical Type I (alpha) & Type II (beta) error control and ASN compute savings
   across 1,000 Monte Carlo trials per true reliability rate p.
2. Quantifies false-acceptance inflation under naive ordered streaming on a heterogeneous
   3-stratum CI suite vs. statistical control restored by `StratifiedSPRT`.
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from aegis.eval_engine.sprt_benchmark import (
    benchmark_heterogeneous_order_bias,
    benchmark_sprt_calibration,
)


def main() -> None:
    cal = benchmark_sprt_calibration(
        p0=0.70,
        p1=0.90,
        alpha=0.05,
        beta=0.10,
        max_steps=100,
        num_trials=1000,
        seed=42,
    )
    print("\n=== 1. Wald's SPRT Monte Carlo Error Calibration & ASN Savings (1,000 trials/rate) ===\n")
    print(cal.to_markdown_table())
    print(
        f"\nEmpirical Type I Error at p0={cal.p0}: {cal.empirical_type1_error_at_p0:.4f} (target <= {cal.target_alpha})"
    )
    print(
        f"Empirical Type II Error at p1={cal.p1}: {cal.empirical_type2_error_at_p1:.4f} (target <= {cal.target_beta})"
    )

    bias = benchmark_heterogeneous_order_bias(
        tasks_per_stratum=35,
        p0=0.70,
        p1=0.90,
        alpha=0.05,
        beta=0.10,
        num_trials=500,
        seed=42,
    )
    print(
        f"\n=== 2. Heterogeneous Ordering-Bias Stress Test (500 trials, mixture p_bar={bias.mixture_p_bar:.2f} == p0) ===\n"
    )
    print(bias.to_markdown_table())


if __name__ == "__main__":
    main()
