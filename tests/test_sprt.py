"""Unit tests for Wald's Sequential Probability Ratio Testing (SPRT)."""

import pytest

from aegis.eval_engine.sprt import (
    SPRTDecision,
    SequentialProbabilityRatioTest,
    StratifiedSPRT,
)
from aegis.eval_engine.sprt_benchmark import (
    benchmark_heterogeneous_order_bias,
    benchmark_sprt_calibration,
)


def test_sprt_invalid_parameters():
    with pytest.raises(ValueError):
        SequentialProbabilityRatioTest(p0=0.9, p1=0.7)  # p0 > p1

    with pytest.raises(ValueError):
        SequentialProbabilityRatioTest(alpha=1.5)

    with pytest.raises(ValueError):
        SequentialProbabilityRatioTest(beta=-0.1)


def test_sprt_early_accept_h1():
    # Consecutive successes should quickly accept H1 (agent passes)
    sprt = SequentialProbabilityRatioTest(p0=0.70, p1=0.90, alpha=0.05, beta=0.10)
    decision = SPRTDecision.CONTINUE

    for _ in range(25):
        res = sprt.step(success=True)
        if res.decision != SPRTDecision.CONTINUE:
            decision = res.decision
            break

    assert decision == SPRTDecision.ACCEPT_H1
    assert res.passed is True
    assert res.empirical_rate == 1.0


def test_sprt_early_accept_h0():
    # Consecutive failures should quickly accept H0 (agent fails)
    sprt = SequentialProbabilityRatioTest(p0=0.70, p1=0.90, alpha=0.05, beta=0.10)
    decision = SPRTDecision.CONTINUE

    for _ in range(20):
        res = sprt.step(success=False)
        if res.decision != SPRTDecision.CONTINUE:
            decision = res.decision
            break

    assert decision == SPRTDecision.ACCEPT_H0
    assert res.passed is False
    assert res.empirical_rate == 0.0


def test_sprt_batch_evaluation():
    sprt = SequentialProbabilityRatioTest(p0=0.70, p1=0.90, alpha=0.05, beta=0.10)
    # Stream with failures first
    outcomes = [False, False, False, False, False, False]
    res = sprt.batch(outcomes)
    assert res.decision == SPRTDecision.ACCEPT_H0


def test_sprt_reset():
    sprt = SequentialProbabilityRatioTest()
    sprt.step(True)
    sprt.step(True)
    assert sprt.step_count == 2
    sprt.reset()
    assert sprt.step_count == 0
    assert sprt.successes == 0
    assert sprt.current_llr == 0.0


def test_sprt_expected_sample_size():
    sprt = SequentialProbabilityRatioTest(p0=0.70, p1=0.90)
    asn_h1 = sprt.expected_sample_size(p=0.90)
    asn_h0 = sprt.expected_sample_size(p=0.70)

    assert asn_h1 > 0
    assert asn_h0 > 0
    # Expected samples under both hypotheses should be substantially less than 100
    assert asn_h1 < 50
    assert asn_h0 < 50


def test_sprt_truncation_tie_breaker():
    # Force max_steps to 3
    sprt = SequentialProbabilityRatioTest(p0=0.70, p1=0.90, max_steps=3)
    sprt.step(True)
    sprt.step(True)
    res = sprt.step(False)
    # At step 3 (max_steps), decision must be reached (not CONTINUE)
    assert res.decision in (SPRTDecision.ACCEPT_H1, SPRTDecision.ACCEPT_H0)


def test_stratified_sprt_per_stratum_bonferroni_early_accept_and_fail_fast():
    # 1. All 3 strata consistently pass -> global ACCEPT_H1 with Bonferroni alpha/3, beta/3
    strat = StratifiedSPRT(
        p0=0.70, p1=0.90, alpha=0.05, beta=0.10, mode="per_stratum", bonferroni_correction=True
    )
    all_pass = {
        "extraction": [True] * 40,
        "lookup": [True] * 40,
        "arbitration": [True] * 40,
    }
    res_pass = strat.evaluate_suite(all_pass, order="interleaved")
    assert res_pass.decision == SPRTDecision.ACCEPT_H1
    assert res_pass.passed is True
    assert res_pass.failed_strata == []
    assert res_pass.alpha_per_stratum == pytest.approx(0.05 / 3, abs=1e-5)
    assert res_pass.beta_per_stratum == pytest.approx(0.10 / 3, abs=1e-5)
    assert res_pass.total_steps < res_pass.total_available
    assert res_pass.compute_savings_pct > 25.0

    # 2. One broken stratum ('arbitration') trips immediate global ACCEPT_H0 even if other strata are 100%
    one_broken = {
        "extraction": [True] * 40,
        "lookup": [True] * 40,
        "arbitration": [False] * 40,
    }
    res_fail = strat.evaluate_suite(one_broken, order="interleaved")
    assert res_fail.decision == SPRTDecision.ACCEPT_H0
    assert res_fail.passed is False
    assert res_fail.failed_strata == ["arbitration"]
    assert res_fail.total_steps < 30


def test_stratified_sprt_shuffled_pooled_mode():
    strat = StratifiedSPRT(
        p0=0.70, p1=0.90, alpha=0.05, beta=0.10, mode="shuffled_pooled", seed=7
    )
    suite = {
        "easy": [True] * 30,
        "hard": [True] * 28 + [False] * 2,
    }
    res = strat.evaluate_suite(suite, order="shuffled")
    assert res.mode == "shuffled_pooled"
    assert res.decision == SPRTDecision.ACCEPT_H1
    assert res.passed is True
    assert res.pooled_result is not None
    assert len(res.pooled_result.llr_history) == res.total_steps
    assert res.compute_savings_pct > 40.0


def test_sprt_monte_carlo_calibration_and_order_bias_benchmarks():
    cal = benchmark_sprt_calibration(
        p0=0.70, p1=0.90, alpha=0.05, beta=0.10, max_steps=100, num_trials=400, seed=42
    )
    # Wald SPRT guarantees empirical Type I <= ~alpha and Type II <= ~beta (within MC sampling noise)
    assert cal.empirical_type1_error_at_p0 <= 0.08
    assert cal.empirical_type2_error_at_p1 <= 0.14
    assert "Empirical ASN" in cal.to_markdown_table()

    # Heterogeneous null suite (p_bar = 0.70 == p0): naive easy-first badly violates alpha,
    # while StratifiedSPRT (shuffled_pooled and per_stratum) strictly restores alpha control.
    bias = benchmark_heterogeneous_order_bias(
        tasks_per_stratum=35, p0=0.70, p1=0.90, alpha=0.05, beta=0.10, num_trials=250, seed=42
    )
    by_name = {s.strategy_name: s for s in bias.strategies}
    assert by_name["Naive Ordered SPRT (Easy-First)"].false_accept_h1_rate > 0.50
    assert by_name["StratifiedSPRT (Shuffled Pooled)"].false_accept_h1_rate <= 0.08
    assert by_name["StratifiedSPRT (Per-Stratum Bonferroni)"].false_accept_h1_rate <= 0.02
    assert "VIOLATED" in bias.to_markdown_table()
    assert "VALID" in bias.to_markdown_table()
