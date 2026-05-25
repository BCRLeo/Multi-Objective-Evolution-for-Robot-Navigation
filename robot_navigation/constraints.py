"""Navigation-validity and curriculum graduation constraints."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .scoring import (
    MAX_VALID_BACKTRACK_RATE,
    MAX_VALID_COLLISION_RATE,
    MAX_VALID_DEGENERATE_MAP_RATE,
    MAX_VALID_LOOP_SCORE,
    MAX_VALID_PARTIAL_MISSED_LOCAL_GOAL_OPPORTUNITIES,
    MAX_VALID_STATIONARY_RATE,
    MIN_VALID_PARTIAL_SUCCESS_RATE,
    MIN_VALID_SUCCESS_RATE,
    MIN_VALID_STRONG_PROGRESS_FRACTION,
    MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE,
    MOEA_CURRICULUM_GRADUATION_MAX_MISSED_LOCAL_GOAL_OPPORTUNITIES,
    MOEA_CURRICULUM_GRADUATION_PROGRESS_FRACTION,
    MOEA_CURRICULUM_GRADUATION_SUCCESS_RATE,
)


def _below_threshold_violation(value: float, minimum: float) -> float:
    gap = max(0.0, float(minimum) - float(value))
    if minimum <= 0:
        return gap
    return float(gap / minimum)


def _above_threshold_violation(value: float, maximum: float) -> float:
    gap = max(0.0, float(value) - float(maximum))
    if maximum <= 0:
        return gap
    return float(gap / maximum)


def constraint_metrics_from_summary(summary: Dict[str, object]) -> Dict[str, object]:
    success_rate = float(summary.get('success_rate', 0.0))
    progress_fraction = float(summary.get('mean_closest_progress_fraction', 0.0))
    loop_score = float(summary.get('mean_loop_score', 0.0))
    stationary_rate = float(summary.get('mean_stationary_rate', 0.0))
    collision_rate = float(summary.get('mean_collision_rate', 0.0))
    backtrack_rate = float(summary.get('mean_backtrack_rate', 0.0))
    missed_local_goal = float(summary.get('mean_missed_local_goal_opportunities', 0.0))
    degenerate_map_rate = float(summary.get('degenerate_map_rate', 1.0))

    success_violation = _below_threshold_violation(success_rate, MIN_VALID_SUCCESS_RATE)
    partial_success_violation = _below_threshold_violation(
        success_rate,
        MIN_VALID_PARTIAL_SUCCESS_RATE,
    )
    strong_progress_violation = _below_threshold_violation(
        progress_fraction,
        MIN_VALID_STRONG_PROGRESS_FRACTION,
    )
    local_goal_directness_violation = _above_threshold_violation(
        missed_local_goal,
        MAX_VALID_PARTIAL_MISSED_LOCAL_GOAL_OPPORTUNITIES,
    )
    navigation_violation = min(
        success_violation,
        partial_success_violation + strong_progress_violation + local_goal_directness_violation,
    )
    loop_violation = _above_threshold_violation(loop_score, MAX_VALID_LOOP_SCORE)
    stationary_violation = _above_threshold_violation(stationary_rate, MAX_VALID_STATIONARY_RATE)
    collision_violation = _above_threshold_violation(collision_rate, MAX_VALID_COLLISION_RATE)
    backtrack_violation = _above_threshold_violation(backtrack_rate, MAX_VALID_BACKTRACK_RATE)
    degenerate_violation = _above_threshold_violation(
        degenerate_map_rate,
        MAX_VALID_DEGENERATE_MAP_RATE,
    )

    constraint_violation = (
        2.0 * navigation_violation
        + loop_violation
        + stationary_violation
        + collision_violation
        + backtrack_violation
        + degenerate_violation
    )
    valid_navigation = (
        bool(summary.get('valid_navigation', constraint_violation <= 1e-12))
        and constraint_violation <= 1e-12
    )

    return {
        'valid_navigation': valid_navigation,
        'constraint_violation': float(constraint_violation),
        'navigation_violation': float(navigation_violation),
        'success_violation': float(success_violation),
        'partial_success_violation': float(partial_success_violation),
        'strong_progress_violation': float(strong_progress_violation),
        'local_goal_directness_violation': float(local_goal_directness_violation),
        'loop_violation': float(loop_violation),
        'stationary_violation': float(stationary_violation),
        'collision_violation': float(collision_violation),
        'backtrack_violation': float(backtrack_violation),
        'degenerate_violation': float(degenerate_violation),
        'success_rate': success_rate,
        'progress_fraction': progress_fraction,
        'loop_score': loop_score,
        'stationary_rate': stationary_rate,
        'collision_rate': collision_rate,
        'backtrack_rate': backtrack_rate,
        'missed_local_goal': missed_local_goal,
        'degenerate_map_rate': degenerate_map_rate,
    }


def curriculum_graduation_ready(
    summary: Dict[str, object],
    success_rate: float = MOEA_CURRICULUM_GRADUATION_SUCCESS_RATE,
    progress_fraction: float = MOEA_CURRICULUM_GRADUATION_PROGRESS_FRACTION,
    max_degenerate_map_rate: float = MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE,
    max_loop_score: float = MAX_VALID_LOOP_SCORE,
    max_stationary_rate: float = MAX_VALID_STATIONARY_RATE,
    max_collision_rate: float = MAX_VALID_COLLISION_RATE,
    max_backtrack_rate: float = MAX_VALID_BACKTRACK_RATE,
    max_missed_local_goal_opportunities: float = MOEA_CURRICULUM_GRADUATION_MAX_MISSED_LOCAL_GOAL_OPPORTUNITIES,
) -> bool:
    per_map_ready_rate = summary.get('curriculum_ready_map_rate')
    per_map_gate = (
        True
        if per_map_ready_rate is None
        else float(per_map_ready_rate) >= 1.0
    )
    return (
        float(summary.get('success_rate', 0.0)) >= success_rate
        and float(summary.get('mean_closest_progress_fraction', 0.0)) >= progress_fraction
        and float(summary.get('degenerate_map_rate', 1.0)) <= max_degenerate_map_rate
        and float(summary.get('mean_loop_score', np.inf)) <= max_loop_score
        and float(summary.get('mean_stationary_rate', np.inf)) <= max_stationary_rate
        and float(summary.get('mean_collision_rate', np.inf)) <= max_collision_rate
        and float(summary.get('mean_backtrack_rate', np.inf)) <= max_backtrack_rate
        and float(summary.get('mean_missed_local_goal_opportunities', np.inf))
        <= max_missed_local_goal_opportunities
        and per_map_gate
    )
