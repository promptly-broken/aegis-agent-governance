"""Baseline Agent Evaluation Metrics for Head-to-Head Comparison with TDI.

Implements standard outcome-only and sequence-only baselines used in agent
evaluation literature:
- Unbiased Pass@k (Chen et al., 2021)
- tau-bench pass^k reliability (Yao et al., 2024)
- Exact Tool-Sequence Match
- Normalized Levenshtein Tool-Sequence Similarity
"""

from __future__ import annotations

import itertools
import math
from typing import List, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from aegis.core.models import TrajectoryDAG
from aegis.eval_engine.tdi import compute_tdi


def compute_pass_at_k(outcomes: Sequence[bool], k: int = 1) -> float:
    """Compute the unbiased Chen et al. Pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    n = len(outcomes)
    if n == 0:
        raise ValueError("At least one rollout outcome is required for Pass@k.")
    if k < 1 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= n (got k={k}, n={n}).")
    c = sum(1 for ok in outcomes if ok)
    if n - c < k:
        return 1.0
    return round(1.0 - (math.comb(n - c, k) / math.comb(n, k)), 6)


def compute_pass_hat_k(outcomes: Sequence[bool], k: int = 1) -> float:
    """Compute the tau-bench pass^k reliability estimator: C(c, k) / C(n, k).

    Measures the empirical probability that all k independent rollouts succeed.
    """
    n = len(outcomes)
    if n == 0:
        raise ValueError("At least one rollout outcome is required for pass^k.")
    if k < 1 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= n (got k={k}, n={n}).")
    c = sum(1 for ok in outcomes if ok)
    if c < k:
        return 0.0
    return round(math.comb(c, k) / math.comb(n, k), 6)


def _levenshtein_distance(seq1: Sequence[str], seq2: Sequence[str]) -> int:
    """Exact Levenshtein edit distance over two sequences of tool names."""
    m, n = len(seq1), len(seq2)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        s1_i = seq1[i - 1]
        for j in range(1, n + 1):
            cost = 0 if s1_i == seq2[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[n]


def compute_exact_sequence_match(trajectories: Sequence[TrajectoryDAG]) -> float:
    """Compute mean pairwise exact match rate of tool-name sequences in [0.0, 1.0]."""
    k = len(trajectories)
    if k == 0:
        raise ValueError("At least one trajectory is required.")
    if k == 1:
        return 1.0
    sequences = [t.get_tool_sequence() for t in trajectories]
    matches = 0
    total_pairs = 0
    for s1, s2 in itertools.combinations(sequences, 2):
        total_pairs += 1
        if s1 == s2:
            matches += 1
    return round(matches / max(1, total_pairs), 4)


def compute_levenshtein_tool_similarity(trajectories: Sequence[TrajectoryDAG]) -> float:
    """Compute mean pairwise normalized Levenshtein similarity over tool-name sequences."""
    k = len(trajectories)
    if k == 0:
        raise ValueError("At least one trajectory is required.")
    if k == 1:
        return 1.0
    sequences = [t.get_tool_sequence() for t in trajectories]
    sims: List[float] = []
    for s1, s2 in itertools.combinations(sequences, 2):
        denom = max(len(s1), len(s2))
        if denom == 0:
            sims.append(1.0)
        else:
            dist = _levenshtein_distance(s1, s2)
            sims.append(max(0.0, 1.0 - (dist / denom)))
    return round(sum(sims) / len(sims), 4)


class BaselineComparisonReport(BaseModel):
    """Side-by-side comparison of Aegis TDI against standard outcome and sequence baselines."""

    model_config = ConfigDict(extra="forbid")

    num_rollouts: int = Field(..., ge=1)
    k_evaluated: int = Field(..., ge=1)
    pass_at_1: float = Field(..., ge=0.0, le=1.0)
    pass_at_k: float = Field(..., ge=0.0, le=1.0)
    pass_hat_k: float = Field(..., ge=0.0, le=1.0)
    exact_sequence_match: float = Field(..., ge=0.0, le=1.0)
    levenshtein_tool_similarity: float = Field(..., ge=0.0, le=1.0)
    tdi_keys_only: float = Field(..., ge=0.0, le=1.0)
    tdi_full_semantic: float = Field(..., ge=0.0, le=1.0)
    masked_drift_gap: float = Field(
        ...,
        description="pass_at_1 - tdi_full_semantic: positive values highlight process drift hidden by outcome checks.",
    )
    tdi_gate_passed: bool


def compare_tdi_vs_baselines(
    trajectories: Sequence[TrajectoryDAG],
    k: Optional[int] = None,
    tdi_threshold: float = 0.85,
) -> BaselineComparisonReport:
    """Evaluate a cohort of K rollouts across TDI and all standard literature baselines."""
    traj_list = list(trajectories)
    n = len(traj_list)
    if n == 0:
        raise ValueError("At least one trajectory is required for baseline comparison.")

    k_eval = k if k is not None else min(n, 5)
    outcomes = [t.resolved for t in traj_list]

    pass1 = compute_pass_at_k(outcomes, k=1)
    passk = compute_pass_at_k(outcomes, k=k_eval)
    pass_hat = compute_pass_hat_k(outcomes, k=k_eval)
    exact_seq = compute_exact_sequence_match(traj_list)
    lev_sim = compute_levenshtein_tool_similarity(traj_list)

    tdi_keys = compute_tdi(traj_list, threshold=tdi_threshold, include_value_distance=False)
    tdi_full = compute_tdi(traj_list, threshold=tdi_threshold, include_value_distance=True)

    return BaselineComparisonReport(
        num_rollouts=n,
        k_evaluated=k_eval,
        pass_at_1=round(pass1, 4),
        pass_at_k=round(passk, 4),
        pass_hat_k=round(pass_hat, 4),
        exact_sequence_match=exact_seq,
        levenshtein_tool_similarity=lev_sim,
        tdi_keys_only=tdi_keys.tdi,
        tdi_full_semantic=tdi_full.tdi,
        masked_drift_gap=round(pass1 - tdi_full.tdi, 4),
        tdi_gate_passed=tdi_full.is_deterministic,
    )
