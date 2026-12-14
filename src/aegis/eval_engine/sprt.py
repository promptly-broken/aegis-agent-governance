"""Sequential Probability Ratio Testing (SPRT) for statistical early-stopping of agent evaluation."""

from __future__ import annotations

from enum import Enum
import math
import random
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field


class SPRTDecision(str, Enum):
    """SPRT decision outcomes."""

    ACCEPT_H1 = "accept_h1"  # Agent passes reliability threshold
    ACCEPT_H0 = "accept_h0"  # Agent fails reliability threshold
    CONTINUE = "continue"    # Continue sampling (indifference region)


class SPRTResult(BaseModel):
    """Telemetry and decision state from an SPRT evaluation rollout."""

    model_config = ConfigDict(extra="forbid")

    decision: SPRTDecision
    step: int = Field(..., ge=0)
    successes: int = Field(..., ge=0)
    failures: int = Field(..., ge=0)
    log_likelihood_ratio: float
    lower_bound_ln_b: float
    upper_bound_ln_a: float
    empirical_rate: float = Field(..., ge=0.0, le=1.0)
    passed: Optional[bool] = None
    llr_history: List[float] = Field(default_factory=list)
    outcomes_history: List[bool] = Field(default_factory=list)


class SequentialProbabilityRatioTest:
    """Wald's Sequential Probability Ratio Test for Bernoulli evaluation trials.

    Hypotheses:
        H0: p <= p0 (Unacceptable agent reliability)
        H1: p >= p1 (Target production reliability, p1 > p0)

    Boundaries:
        A = (1 - beta) / alpha  ==> ln(A)
        B = beta / (1 - alpha)  ==> ln(B)
    """

    def __init__(
        self,
        p0: float = 0.70,
        p1: float = 0.90,
        alpha: float = 0.05,
        beta: float = 0.10,
        max_steps: Optional[int] = 100,
    ) -> None:
        if not (0.0 < p0 < p1 < 1.0):
            raise ValueError(f"Invalid parameters: required 0 < p0 < p1 < 1, got p0={p0}, p1={p1}")
        if not (0.0 < alpha < 1.0) or not (0.0 < beta < 1.0):
            raise ValueError(f"Significance levels must be in (0, 1): alpha={alpha}, beta={beta}")

        self.p0 = p0
        self.p1 = p1
        self.alpha = alpha
        self.beta = beta
        self.max_steps = max_steps

        # Stopping boundaries
        self.ln_a = math.log((1.0 - beta) / alpha)
        self.ln_b = math.log(beta / (1.0 - alpha))

        # Log likelihood increments
        self.delta_s = math.log(p1 / p0)
        self.delta_f = math.log((1.0 - p1) / (1.0 - p0))

        # Running state
        self.step_count = 0
        self.successes = 0
        self.failures = 0
        self.current_llr = 0.0
        self.llr_history: List[float] = []
        self.outcomes_history: List[bool] = []

    def reset(self) -> None:
        """Reset SPRT state for a new test scenario."""
        self.step_count = 0
        self.successes = 0
        self.failures = 0
        self.current_llr = 0.0
        self.llr_history = []
        self.outcomes_history = []

    def step(self, success: bool) -> SPRTResult:
        """Process a single trajectory outcome and return SPRT decision."""
        self.step_count += 1
        if success:
            self.successes += 1
            self.current_llr += self.delta_s
        else:
            self.failures += 1
            self.current_llr += self.delta_f
        self.llr_history.append(round(self.current_llr, 5))
        self.outcomes_history.append(bool(success))

        empirical_rate = self.successes / self.step_count

        # Check stopping boundaries
        if self.current_llr >= self.ln_a:
            decision = SPRTDecision.ACCEPT_H1
            passed = True
        elif self.current_llr <= self.ln_b:
            decision = SPRTDecision.ACCEPT_H0
            passed = False
        elif self.max_steps is not None and self.step_count >= self.max_steps:
            # Truncated SPRT tie-break
            if self.current_llr >= 0:
                decision = SPRTDecision.ACCEPT_H1
                passed = True
            else:
                decision = SPRTDecision.ACCEPT_H0
                passed = False
        else:
            decision = SPRTDecision.CONTINUE
            passed = None

        return SPRTResult(
            decision=decision,
            step=self.step_count,
            successes=self.successes,
            failures=self.failures,
            log_likelihood_ratio=round(self.current_llr, 5),
            lower_bound_ln_b=round(self.ln_b, 5),
            upper_bound_ln_a=round(self.ln_a, 5),
            empirical_rate=round(empirical_rate, 4),
            passed=passed,
            llr_history=list(self.llr_history),
            outcomes_history=list(self.outcomes_history),
        )

    def batch(self, outcomes: List[bool]) -> SPRTResult:
        """Evaluate a sequence of binary outcomes sequentially until decision or end."""
        last_result: Optional[SPRTResult] = None
        for outcome in outcomes:
            last_result = self.step(outcome)
            if last_result.decision != SPRTDecision.CONTINUE:
                break

        if last_result is None:
            return SPRTResult(
                decision=SPRTDecision.CONTINUE,
                step=0,
                successes=0,
                failures=0,
                log_likelihood_ratio=0.0,
                lower_bound_ln_b=round(self.ln_b, 5),
                upper_bound_ln_a=round(self.ln_a, 5),
                empirical_rate=0.0,
                passed=None,
            )
        return last_result

    def _operating_characteristic(self, p: float) -> float:
        """Compute Wald's Operating Characteristic L(p) = P(Accept H0 | true rate p)."""
        if abs(p - self.p0) < 1e-6:
            return 1.0 - self.alpha
        if abs(p - self.p1) < 1e-6:
            return self.beta
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0

        # Solve Wald's fundamental identity: f(h) = p*exp(h*delta_s) + (1-p)*exp(h*delta_f) - 1 = 0
        def f(h: float) -> float:
            return (p * math.exp(h * self.delta_s)) + ((1.0 - p) * math.exp(h * self.delta_f)) - 1.0

        # Bracket non-zero root h(p): f'(0) = p*delta_s + (1-p)*delta_f
        slope_0 = (p * self.delta_s) + ((1.0 - p) * self.delta_f)
        if abs(slope_0) < 1e-6:
            return self.ln_a / (self.ln_a - self.ln_b)

        # If slope_0 < 0, non-zero root is > 0; if slope_0 > 0, non-zero root is < 0
        direction = 1.0 if slope_0 < 0 else -1.0
        lo = direction * 1e-6
        hi = direction * 1.0
        while f(hi) < 0 and abs(hi) < 100.0:
            hi *= 2.0

        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if f(mid) < 0:
                lo = mid
            else:
                hi = mid
        h = 0.5 * (lo + hi)

        # L(p) = (exp(h * ln_a) - 1) / (exp(h * ln_a) - exp(h * ln_b))
        exp_ha = math.exp(max(-500.0, min(500.0, h * self.ln_a)))
        exp_hb = math.exp(max(-500.0, min(500.0, h * self.ln_b)))
        denom_oc = exp_ha - exp_hb
        if abs(denom_oc) < 1e-12:
            return self.ln_a / (self.ln_a - self.ln_b)
        return max(0.0, min(1.0, (exp_ha - 1.0) / denom_oc))

    def expected_sample_size(self, p: Optional[float] = None) -> float:
        """Calculate Wald's theoretical Average Sample Number (ASN) at probability p.

        Uses Wald's Operating Characteristic L(p) via the fundamental identity across
        all p in (0, 1), including the indifference point where E[Delta LLR] == 0.
        """
        eval_p = p if p is not None else self.p1
        denom = (eval_p * self.delta_s) + ((1.0 - eval_p) * self.delta_f)

        if abs(denom) < 1e-4:
            # Indifference point: E[N] = (-ln A * ln B) / Var(Delta LLR)
            var_step = eval_p * (1.0 - eval_p) * ((self.delta_s - self.delta_f) ** 2)
            return max(1.0, (self.ln_a * abs(self.ln_b)) / max(var_step, 1e-9))

        oc_accept_h0 = self._operating_characteristic(eval_p)
        numerator = (oc_accept_h0 * self.ln_b) + ((1.0 - oc_accept_h0) * self.ln_a)
        return max(1.0, abs(numerator / denom))


class StratifiedSPRTResult(BaseModel):
    """Aggregate and per-stratum telemetry from a Stratified / Shuffled-Order SPRT evaluation."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["per_stratum", "shuffled_pooled"]
    decision: SPRTDecision
    passed: Optional[bool] = None
    total_steps: int = Field(..., ge=0)
    total_available: int = Field(..., ge=0)
    compute_savings_pct: float = Field(..., ge=0.0, le=100.0)
    overall_empirical_rate: float = Field(..., ge=0.0, le=1.0)
    alpha_per_stratum: float = Field(..., gt=0.0, lt=1.0)
    beta_per_stratum: float = Field(..., gt=0.0, lt=1.0)
    failed_strata: List[str] = Field(default_factory=list)
    stratum_results: Dict[str, SPRTResult] = Field(default_factory=dict)
    pooled_result: Optional[SPRTResult] = None


class StratifiedSPRT:
    """Stratified and Shuffled-Order SPRT for heterogeneous multi-category CI/CD agent suites.

    Addresses non-i.i.d. ordering bias in standard Wald SPRT when an evaluation suite
    contains tasks of varying difficulty or distinct domains (e.g., easy extraction vs.
    hard multi-step arbitration):
      - `mode="per_stratum"`: Runs an independent SPRT per stratum with Bonferroni
        family-wise error adjustment (`alpha/S`, `beta/S`). Fails fast if any stratum
        breaches H0; passes once every stratum accepts H1.
      - `mode="shuffled_pooled"`: Interleaves or shuffles trials across strata so the
        pooled stream has stationary mixture reliability p_bar = sum(w_s * p_s),
        eliminating easy-first / hard-first ordering bias.
    """

    def __init__(
        self,
        strata: Optional[Sequence[str]] = None,
        p0: float = 0.70,
        p1: float = 0.90,
        alpha: float = 0.05,
        beta: float = 0.10,
        max_steps_per_stratum: Optional[int] = 100,
        mode: Literal["per_stratum", "shuffled_pooled"] = "per_stratum",
        bonferroni_correction: bool = True,
        seed: int = 42,
    ) -> None:
        if not (0.0 < p0 < p1 < 1.0):
            raise ValueError(f"Invalid parameters: required 0 < p0 < p1 < 1, got p0={p0}, p1={p1}")
        if not (0.0 < alpha < 1.0) or not (0.0 < beta < 1.0):
            raise ValueError(f"Significance levels must be in (0, 1): alpha={alpha}, beta={beta}")

        self.strata_names: List[str] = list(dict.fromkeys(strata)) if strata else []
        self.p0 = p0
        self.p1 = p1
        self.alpha = alpha
        self.beta = beta
        self.max_steps_per_stratum = max_steps_per_stratum
        self.mode = mode
        self.bonferroni_correction = bonferroni_correction
        self.seed = seed

        self._stratum_tests: Dict[str, SequentialProbabilityRatioTest] = {}
        self._stratum_latest: Dict[str, SPRTResult] = {}
        self._pooled_test: Optional[SequentialProbabilityRatioTest] = None

        if self.strata_names:
            self._init_tests(self.strata_names)

    def _effective_error_rates(self, num_strata: int) -> Tuple[float, float]:
        s = max(1, num_strata)
        if self.mode == "per_stratum" and self.bonferroni_correction and s > 1:
            return self.alpha / s, self.beta / s
        return self.alpha, self.beta

    def _init_tests(self, strata_names: Sequence[str]) -> None:
        names = list(dict.fromkeys(strata_names))
        self.strata_names = names
        eff_alpha, eff_beta = self._effective_error_rates(len(names))
        self._stratum_tests = {
            name: SequentialProbabilityRatioTest(
                p0=self.p0,
                p1=self.p1,
                alpha=eff_alpha,
                beta=eff_beta,
                max_steps=self.max_steps_per_stratum,
            )
            for name in names
        }
        self._stratum_latest = {}
        max_pooled = (
            self.max_steps_per_stratum * max(1, len(names))
            if self.max_steps_per_stratum is not None
            else None
        )
        self._pooled_test = SequentialProbabilityRatioTest(
            p0=self.p0,
            p1=self.p1,
            alpha=self.alpha,
            beta=self.beta,
            max_steps=max_pooled,
        )

    def reset(self) -> None:
        """Reset all per-stratum and pooled SPRT states."""
        if self.strata_names:
            self._init_tests(self.strata_names)
        else:
            self._stratum_tests = {}
            self._stratum_latest = {}
            self._pooled_test = None

    def step(self, stratum: str, success: bool) -> SPRTResult:
        """Record a single outcome for a named stratum and return that stratum's SPRTResult."""
        if stratum not in self._stratum_tests:
            eff_alpha, eff_beta = self._effective_error_rates(max(1, len(self._stratum_tests) + 1))
            self._stratum_tests[stratum] = SequentialProbabilityRatioTest(
                p0=self.p0,
                p1=self.p1,
                alpha=eff_alpha,
                beta=eff_beta,
                max_steps=self.max_steps_per_stratum,
            )
            if stratum not in self.strata_names:
                self.strata_names.append(stratum)

        res = self._stratum_tests[stratum].step(success)
        self._stratum_latest[stratum] = res
        return res

    def evaluate_suite(
        self,
        strata_outcomes: Dict[str, Sequence[bool]],
        order: Literal["interleaved", "shuffled"] = "interleaved",
        seed: Optional[int] = None,
    ) -> StratifiedSPRTResult:
        """Evaluate a multi-stratum CI task suite sequentially with early stopping.

        Args:
            strata_outcomes: Mapping of `stratum_name -> sequence of bool outcomes`.
            order: `"interleaved"` (balanced round-robin across strata) or `"shuffled"`
                (deterministic stratified shuffle).
            seed: Optional RNG seed overriding instance seed.
        """
        non_empty = {k: list(v) for k, v in strata_outcomes.items() if len(v) > 0}
        if not non_empty:
            raise ValueError("strata_outcomes must contain at least one non-empty stratum.")

        self._init_tests(list(non_empty.keys()))
        eff_alpha, eff_beta = self._effective_error_rates(len(non_empty))
        total_available = sum(len(v) for v in non_empty.values())
        rng = random.Random(self.seed if seed is None else seed)

        # Build balanced interleaved or shuffled stream of (stratum, outcome)
        per_stratum_queues: Dict[str, List[bool]] = {}
        for name, outcomes in non_empty.items():
            q = list(outcomes)
            if order == "shuffled":
                rng.shuffle(q)
            per_stratum_queues[name] = q

        if self.mode == "shuffled_pooled":
            stream: List[Tuple[str, bool]] = []
            if order == "interleaved":
                max_len = max(len(q) for q in per_stratum_queues.values())
                names = list(per_stratum_queues.keys())
                for idx in range(max_len):
                    for name in names:
                        if idx < len(per_stratum_queues[name]):
                            stream.append((name, per_stratum_queues[name][idx]))
            else:
                for name, q in per_stratum_queues.items():
                    for val in q:
                        stream.append((name, val))
                rng.shuffle(stream)

            assert self._pooled_test is not None
            pooled_res: Optional[SPRTResult] = None
            per_stratum_counts: Dict[str, Tuple[int, int]] = {k: (0, 0) for k in non_empty}
            for s_name, outcome in stream:
                pooled_res = self._pooled_test.step(outcome)
                s_ok, s_tot = per_stratum_counts[s_name]
                per_stratum_counts[s_name] = (s_ok + (1 if outcome else 0), s_tot + 1)
                self._stratum_latest[s_name] = self._stratum_tests[s_name].step(outcome)
                if pooled_res.decision != SPRTDecision.CONTINUE:
                    break

            assert pooled_res is not None
            savings_pct = 100.0 * (1.0 - (pooled_res.step / max(1, total_available)))
            return StratifiedSPRTResult(
                mode="shuffled_pooled",
                decision=pooled_res.decision,
                passed=pooled_res.passed,
                total_steps=pooled_res.step,
                total_available=total_available,
                compute_savings_pct=round(max(0.0, savings_pct), 2),
                overall_empirical_rate=pooled_res.empirical_rate,
                alpha_per_stratum=round(eff_alpha, 6),
                beta_per_stratum=round(eff_beta, 6),
                failed_strata=[
                    k for k, r in self._stratum_latest.items() if r.decision == SPRTDecision.ACCEPT_H0
                ],
                stratum_results=dict(self._stratum_latest),
                pooled_result=pooled_res,
            )

        # mode == "per_stratum": round-robin across active (CONTINUE) strata, fail-fast on any ACCEPT_H0
        cursors: Dict[str, int] = {k: 0 for k in non_empty}
        active = list(non_empty.keys())
        total_steps = 0
        total_successes = 0
        failed_strata: List[str] = []

        while active:
            if order == "shuffled":
                rng.shuffle(active)
            next_active: List[str] = []
            aborted = False

            for name in active:
                q = per_stratum_queues[name]
                if cursors[name] >= len(q):
                    continue
                outcome = q[cursors[name]]
                cursors[name] += 1
                total_steps += 1
                if outcome:
                    total_successes += 1

                res = self._stratum_tests[name].step(outcome)
                self._stratum_latest[name] = res

                if res.decision == SPRTDecision.ACCEPT_H0:
                    failed_strata.append(name)
                    aborted = True
                    break
                elif res.decision == SPRTDecision.CONTINUE and cursors[name] < len(q):
                    next_active.append(name)

            if aborted:
                break
            active = next_active

        if failed_strata:
            overall_decision = SPRTDecision.ACCEPT_H0
            overall_passed: Optional[bool] = False
        elif len(self._stratum_latest) == len(non_empty) and all(
            r.decision == SPRTDecision.ACCEPT_H1 for r in self._stratum_latest.values()
        ):
            overall_decision = SPRTDecision.ACCEPT_H1
            overall_passed = True
        else:
            overall_decision = SPRTDecision.CONTINUE
            overall_passed = None

        savings_pct = 100.0 * (1.0 - (total_steps / max(1, total_available)))
        return StratifiedSPRTResult(
            mode="per_stratum",
            decision=overall_decision,
            passed=overall_passed,
            total_steps=total_steps,
            total_available=total_available,
            compute_savings_pct=round(max(0.0, savings_pct), 2),
            overall_empirical_rate=round(total_successes / max(1, total_steps), 4),
            alpha_per_stratum=round(eff_alpha, 6),
            beta_per_stratum=round(eff_beta, 6),
            failed_strata=failed_strata,
            stratum_results=dict(self._stratum_latest),
            pooled_result=None,
        )
