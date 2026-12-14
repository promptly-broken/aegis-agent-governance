"""Monte Carlo Calibration & Heterogeneous Order-Bias Benchmarks for Wald's SPRT.

Provides reproducible statistical validation utilities verifying:
1. Empirical Type I (alpha) & Type II (beta) error control and Average Sample Number (ASN)
   compute savings across true task reliability rates under i.i.d. rollouts.
2. Catastrophic false-acceptance inflation under naive ordered-block streaming on
   heterogeneous CI task suites vs. statistical calibration restored by `StratifiedSPRT`.
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from aegis.eval_engine.sprt import (
    SPRTDecision,
    SequentialProbabilityRatioTest,
    StratifiedSPRT,
)


class SPRTCalibrationRow(BaseModel):
    """Empirical calibration metrics for a single true reliability rate p."""

    model_config = ConfigDict(extra="forbid")

    true_p: float = Field(..., ge=0.0, le=1.0)
    num_trials: int = Field(..., ge=1)
    accept_h1_rate: float = Field(..., ge=0.0, le=1.0)
    accept_h0_rate: float = Field(..., ge=0.0, le=1.0)
    mean_asn: float = Field(..., ge=0.0)
    theoretical_asn: float = Field(..., ge=0.0)
    compute_savings_pct: float = Field(..., ge=0.0, le=100.0)


class SPRTCalibrationReport(BaseModel):
    """Aggregate Monte Carlo calibration report for Wald's SPRT."""

    model_config = ConfigDict(extra="forbid")

    p0: float
    p1: float
    target_alpha: float
    target_beta: float
    max_steps: int
    num_trials_per_rate: int
    empirical_type1_error_at_p0: float = Field(..., ge=0.0, le=1.0)
    empirical_type2_error_at_p1: float = Field(..., ge=0.0, le=1.0)
    rows: List[SPRTCalibrationRow] = Field(default_factory=list)

    def to_markdown_table(self) -> str:
        """Render the calibration sweep as a Markdown table."""
        lines = [
            f"| True Reliability (p) | Accept H1 Rate | Accept H0 Rate | Empirical ASN | Theoretical ASN | Compute Saved vs. N={self.max_steps} |",
            "|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
        for r in self.rows:
            note = ""
            if abs(r.true_p - self.p0) < 1e-6:
                note = " *(Type I)*"
            elif abs(r.true_p - self.p1) < 1e-6:
                note = " *(Type II)*"
            lines.append(
                f"| `{r.true_p:.2f}`{note} | {r.accept_h1_rate:.4f} | {r.accept_h0_rate:.4f} | "
                f"**{r.mean_asn:.1f}** | {r.theoretical_asn:.1f} | **{r.compute_savings_pct:.1f}%** |"
            )
        return "\n".join(lines)


class OrderBiasStrategyMetrics(BaseModel):
    """Empirical behavior of a single sequential gating strategy under heterogeneous strata."""

    model_config = ConfigDict(extra="forbid")

    strategy_name: str
    false_accept_h1_rate: float = Field(..., ge=0.0, le=1.0)
    reject_h0_rate: float = Field(..., ge=0.0, le=1.0)
    mean_steps: float = Field(..., ge=0.0)
    compute_savings_pct: float = Field(..., ge=0.0, le=100.0)


class OrderBiasBenchmarkReport(BaseModel):
    """Comparison of Naive Ordered SPRT vs. StratifiedSPRT on a heterogeneous null suite."""

    model_config = ConfigDict(extra="forbid")

    stratum_rates: Dict[str, float]
    mixture_p_bar: float
    p0: float
    p1: float
    target_alpha: float
    target_beta: float
    tasks_per_stratum: int
    num_trials: int
    strategies: List[OrderBiasStrategyMetrics] = Field(default_factory=list)

    def to_markdown_table(self) -> str:
        """Render the ordering-bias comparison as a Markdown table."""
        lines = [
            "| Sequential CI Strategy | False Pass Rate (Accept H1) | Reject Rate (Accept H0) | Mean Rollouts | Compute Saved | Alpha Bound (<= {:.2f}) |".format(
                self.target_alpha
            ),
            "|:---|:---:|:---:|:---:|:---:|:---:|",
        ]
        for s in self.strategies:
            ok = "VALID" if s.false_accept_h1_rate <= self.target_alpha + 0.015 else "VIOLATED"
            lines.append(
                f"| **{s.strategy_name}** | **{s.false_accept_h1_rate:.4f}** | {s.reject_h0_rate:.4f} | "
                f"{s.mean_steps:.1f} | {s.compute_savings_pct:.1f}% | **{ok}** |"
            )
        return "\n".join(lines)


def benchmark_sprt_calibration(
    p0: float = 0.70,
    p1: float = 0.90,
    alpha: float = 0.05,
    beta: float = 0.10,
    max_steps: int = 100,
    true_rates: Sequence[float] = (0.55, 0.70, 0.80, 0.90, 0.95),
    num_trials: int = 1000,
    seed: int = 42,
) -> SPRTCalibrationReport:
    """Run Monte Carlo calibration of Wald's SPRT across true Bernoulli success probabilities."""
    rng = random.Random(seed)
    rows: List[SPRTCalibrationRow] = []
    emp_type1 = 0.0
    emp_type2 = 0.0

    for p in true_rates:
        sprt = SequentialProbabilityRatioTest(
            p0=p0, p1=p1, alpha=alpha, beta=beta, max_steps=max_steps
        )
        theo_asn = sprt.expected_sample_size(p=p)
        accept_h1 = 0
        accept_h0 = 0
        steps_list: List[int] = []

        for _ in range(num_trials):
            sprt.reset()
            outcomes = [rng.random() < p for _ in range(max_steps)]
            res = sprt.batch(outcomes)
            steps_list.append(res.step)
            if res.decision == SPRTDecision.ACCEPT_H1:
                accept_h1 += 1
            elif res.decision == SPRTDecision.ACCEPT_H0:
                accept_h0 += 1

        h1_rate = accept_h1 / num_trials
        h0_rate = accept_h0 / num_trials
        mean_asn = float(np.mean(steps_list))
        savings = max(0.0, 100.0 * (1.0 - (mean_asn / max_steps)))

        if abs(p - p0) < 1e-6:
            emp_type1 = h1_rate
        if abs(p - p1) < 1e-6:
            emp_type2 = h0_rate

        rows.append(
            SPRTCalibrationRow(
                true_p=round(float(p), 4),
                num_trials=num_trials,
                accept_h1_rate=round(h1_rate, 4),
                accept_h0_rate=round(h0_rate, 4),
                mean_asn=round(mean_asn, 2),
                theoretical_asn=round(theo_asn, 2),
                compute_savings_pct=round(savings, 2),
            )
        )

    return SPRTCalibrationReport(
        p0=p0,
        p1=p1,
        target_alpha=alpha,
        target_beta=beta,
        max_steps=max_steps,
        num_trials_per_rate=num_trials,
        empirical_type1_error_at_p0=round(emp_type1, 4),
        empirical_type2_error_at_p1=round(emp_type2, 4),
        rows=rows,
    )


def benchmark_heterogeneous_order_bias(
    stratum_rates: Dict[str, float] | None = None,
    tasks_per_stratum: int = 35,
    p0: float = 0.70,
    p1: float = 0.90,
    alpha: float = 0.05,
    beta: float = 0.10,
    num_trials: int = 500,
    seed: int = 42,
) -> OrderBiasBenchmarkReport:
    """Quantify Type I error inflation under naive ordered streaming vs. StratifiedSPRT.

    Default strata (`easy=0.95, medium=0.70, hard=0.45`) have exact global mixture
    reliability p_bar = 0.70 == p0 (null hypothesis), so any valid release gate must
    keep false-acceptance rate <= alpha (0.05).
    """
    rates = stratum_rates or {
        "easy_extraction": 0.95,
        "medium_lookup": 0.70,
        "hard_arbitration": 0.45,
    }
    stratum_names = list(rates.keys())
    total_tasks = tasks_per_stratum * len(stratum_names)
    mixture_p = sum(rates.values()) / max(1, len(rates))

    rng = random.Random(seed)
    stats: Dict[str, Dict[str, List[float]]] = {
        "Naive Ordered SPRT (Easy-First)": {"h1": [], "h0": [], "steps": []},
        "Naive Ordered SPRT (Hard-First)": {"h1": [], "h0": [], "steps": []},
        "StratifiedSPRT (Shuffled Pooled)": {"h1": [], "h0": [], "steps": []},
        "StratifiedSPRT (Per-Stratum Bonferroni)": {"h1": [], "h0": [], "steps": []},
    }

    for trial_idx in range(num_trials):
        strata_outcomes = {
            name: [rng.random() < prob for _ in range(tasks_per_stratum)]
            for name, prob in rates.items()
        }

        # 1. Naive Easy-First (sorted descending by stratum success rate)
        easy_first_names = sorted(stratum_names, key=lambda s: rates[s], reverse=True)
        easy_stream = [o for name in easy_first_names for o in strata_outcomes[name]]
        r_ef = SequentialProbabilityRatioTest(
            p0=p0, p1=p1, alpha=alpha, beta=beta, max_steps=total_tasks
        ).batch(easy_stream)
        stats["Naive Ordered SPRT (Easy-First)"]["h1"].append(1.0 if r_ef.decision == SPRTDecision.ACCEPT_H1 else 0.0)
        stats["Naive Ordered SPRT (Easy-First)"]["h0"].append(1.0 if r_ef.decision == SPRTDecision.ACCEPT_H0 else 0.0)
        stats["Naive Ordered SPRT (Easy-First)"]["steps"].append(float(r_ef.step))

        # 2. Naive Hard-First (sorted ascending by stratum success rate)
        hard_stream = [o for name in reversed(easy_first_names) for o in strata_outcomes[name]]
        r_hf = SequentialProbabilityRatioTest(
            p0=p0, p1=p1, alpha=alpha, beta=beta, max_steps=total_tasks
        ).batch(hard_stream)
        stats["Naive Ordered SPRT (Hard-First)"]["h1"].append(1.0 if r_hf.decision == SPRTDecision.ACCEPT_H1 else 0.0)
        stats["Naive Ordered SPRT (Hard-First)"]["h0"].append(1.0 if r_hf.decision == SPRTDecision.ACCEPT_H0 else 0.0)
        stats["Naive Ordered SPRT (Hard-First)"]["steps"].append(float(r_hf.step))

        # 3. StratifiedSPRT (Shuffled Pooled)
        r_sp = StratifiedSPRT(
            p0=p0,
            p1=p1,
            alpha=alpha,
            beta=beta,
            max_steps_per_stratum=tasks_per_stratum,
            mode="shuffled_pooled",
            seed=seed + trial_idx,
        ).evaluate_suite(strata_outcomes, order="interleaved")
        stats["StratifiedSPRT (Shuffled Pooled)"]["h1"].append(1.0 if r_sp.decision == SPRTDecision.ACCEPT_H1 else 0.0)
        stats["StratifiedSPRT (Shuffled Pooled)"]["h0"].append(1.0 if r_sp.decision == SPRTDecision.ACCEPT_H0 else 0.0)
        stats["StratifiedSPRT (Shuffled Pooled)"]["steps"].append(float(r_sp.total_steps))

        # 4. StratifiedSPRT (Per-Stratum Bonferroni)
        r_ps = StratifiedSPRT(
            p0=p0,
            p1=p1,
            alpha=alpha,
            beta=beta,
            max_steps_per_stratum=tasks_per_stratum,
            mode="per_stratum",
            bonferroni_correction=True,
            seed=seed + trial_idx,
        ).evaluate_suite(strata_outcomes, order="interleaved")
        stats["StratifiedSPRT (Per-Stratum Bonferroni)"]["h1"].append(
            1.0 if r_ps.decision == SPRTDecision.ACCEPT_H1 else 0.0
        )
        stats["StratifiedSPRT (Per-Stratum Bonferroni)"]["h0"].append(
            1.0 if r_ps.decision == SPRTDecision.ACCEPT_H0 else 0.0
        )
        stats["StratifiedSPRT (Per-Stratum Bonferroni)"]["steps"].append(float(r_ps.total_steps))

    strategy_metrics: List[OrderBiasStrategyMetrics] = []
    for name, bucket in stats.items():
        mean_steps = float(np.mean(bucket["steps"]))
        savings = max(0.0, 100.0 * (1.0 - (mean_steps / max(1, total_tasks))))
        strategy_metrics.append(
            OrderBiasStrategyMetrics(
                strategy_name=name,
                false_accept_h1_rate=round(float(np.mean(bucket["h1"])), 4),
                reject_h0_rate=round(float(np.mean(bucket["h0"])), 4),
                mean_steps=round(mean_steps, 2),
                compute_savings_pct=round(savings, 2),
            )
        )

    return OrderBiasBenchmarkReport(
        stratum_rates=dict(rates),
        mixture_p_bar=round(mixture_p, 4),
        p0=p0,
        p1=p1,
        target_alpha=alpha,
        target_beta=beta,
        tasks_per_stratum=tasks_per_stratum,
        num_trials=num_trials,
        strategies=strategy_metrics,
    )
