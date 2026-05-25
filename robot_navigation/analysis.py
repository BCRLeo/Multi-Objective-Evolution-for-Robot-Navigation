"""Pareto-front diagnostics and representative selection."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .maps import GridWorld
from .nsga2 import _objective_matrix
from .scoring import (
    PARETO_SUMMARY_FIELD_SPECS,
    _prefixed_fields,
    evaluate_controller_on_maps,
    evaluation_summary,
    objective_vector_to_dict,
)


def _normalised_score(rows: List[Dict[str, object]], key: str, maximise: bool) -> Dict[int, float]:
    values = [float(row[key]) for row in rows]
    value_min = min(values)
    value_max = max(values)
    if abs(value_max - value_min) < 1e-12:
        return {int(row['pareto_position']): 0.5 for row in rows}

    scores = {}
    for row in rows:
        value = float(row[key])
        score = (value - value_min) / (value_max - value_min)
        if not maximise:
            score = 1.0 - score
        scores[int(row['pareto_position'])] = float(score)
    return scores


def pareto_controller_diagnostics(
    training_maps: Dict[str, GridWorld],
    test_maps: Dict[str, GridWorld],
    pareto_controllers: List[np.ndarray],
    pareto_objectives: np.ndarray,
    population_indices: Optional[List[int]] = None,
) -> List[Dict[str, object]]:
    diagnostics = []
    objective_matrix = _objective_matrix(pareto_objectives)
    if population_indices is None:
        population_indices = list(range(len(pareto_controllers)))

    for pareto_position, (controller, objectives, population_index) in enumerate(
        zip(pareto_controllers, objective_matrix, population_indices)
    ):
        training_results = evaluate_controller_on_maps(training_maps, controller)
        test_results = evaluate_controller_on_maps(test_maps, controller)
        training_summary = evaluation_summary(training_results)
        test_summary = evaluation_summary(test_results)
        objective_values = objective_vector_to_dict(objectives)
        objective_values['efficiency_cost'] = float(training_summary.get('mean_efficiency_cost', 0.0))

        diagnostics.append({
            'pareto_position': int(pareto_position),
            'population_index': int(population_index),
            **objective_values,
            **_prefixed_fields('training', training_summary, PARETO_SUMMARY_FIELD_SPECS),
            **_prefixed_fields('test', test_summary, PARETO_SUMMARY_FIELD_SPECS),
            'training_results': training_results,
            'test_results': test_results,
            'training_summary': training_summary,
            'test_summary': test_summary,
        })

    if diagnostics:
        nav_scores = _normalised_score(diagnostics, 'navigation_performance', maximise=True)
        safety_scores = _normalised_score(diagnostics, 'safety_cost', maximise=False)
        efficiency_scores = _normalised_score(diagnostics, 'efficiency_cost', maximise=False)
        complexity_scores = _normalised_score(diagnostics, 'complexity_cost', maximise=False)
        loop_scores = _normalised_score(diagnostics, 'training_mean_loop_score', maximise=False)
        local_goal_scores = _normalised_score(
            diagnostics,
            'training_mean_missed_local_goal_opportunities',
            maximise=False,
        )
        progress_scores = _normalised_score(
            diagnostics,
            'training_mean_closest_progress_fraction',
            maximise=True,
        )
        for row in diagnostics:
            position = int(row['pareto_position'])
            row['balanced_score'] = float(np.mean([
                nav_scores[position],
                safety_scores[position],
                efficiency_scores[position],
                complexity_scores[position],
                loop_scores[position],
                local_goal_scores[position],
                progress_scores[position],
            ]))

    return diagnostics


def select_pareto_representatives(
    pareto_diagnostics: List[Dict[str, object]],
    require_valid_navigation: bool = True,
) -> Dict[str, Dict[str, object]]:
    if not pareto_diagnostics:
        return {}

    valid_rows = [
        row for row in pareto_diagnostics
        if bool(row.get('training_valid_navigation', False))
    ]
    if require_valid_navigation and not valid_rows:
        representatives: Dict[str, Dict[str, object]] = {}
        fallback_roles = [
            (
                'diagnostic_fallback_highest_navigation',
                sorted(pareto_diagnostics, key=lambda row: row['navigation_performance'], reverse=True),
            ),
            (
                'diagnostic_fallback_lowest_loop',
                sorted(
                    pareto_diagnostics,
                    key=lambda row: (
                        row.get('training_mean_loop_score', np.inf),
                        -row.get('training_mean_closest_progress_fraction', 0.0),
                    ),
                ),
            ),
            (
                'diagnostic_fallback_balanced',
                sorted(pareto_diagnostics, key=lambda row: row.get('balanced_score', 0.0), reverse=True),
            ),
        ]
        used_positions = set()
        for role, rows in fallback_roles:
            for row in rows:
                position = int(row['pareto_position'])
                if position not in used_positions:
                    representatives[role] = row
                    representatives[role]['representative_role'] = role
                    representatives[role]['representative_selection_pool'] = 'diagnostic_fallback_invalid'
                    used_positions.add(position)
                    break
        return representatives

    candidate_rows = valid_rows if valid_rows else pareto_diagnostics

    representatives: Dict[str, Dict[str, object]] = {}
    used_positions = set()

    def success_priority(row: Dict[str, object]) -> Tuple[float, float, float, float, float]:
        return (
            float(row.get('training_success_rate', 0.0)),
            float(row.get('test_success_rate', 0.0)),
            float(row.get('training_mean_closest_progress_fraction', 0.0)),
            -float(row.get('training_degenerate_map_rate', 1.0)),
            -float(row.get('training_mean_missed_local_goal_opportunities', 0.0)),
        )

    def success_cost_key(row: Dict[str, object], cost_key: str) -> Tuple[float, float, float, float, float, float]:
        return (
            -float(row.get('training_success_rate', 0.0)),
            -float(row.get('test_success_rate', 0.0)),
            -float(row.get('training_mean_closest_progress_fraction', 0.0)),
            float(row.get('training_degenerate_map_rate', 1.0)),
            float(row.get('training_mean_missed_local_goal_opportunities', 0.0)),
            float(row.get(cost_key, np.inf)),
        )

    def choose(role: str, sorted_rows: List[Dict[str, object]]):
        if not sorted_rows:
            return
        for row in sorted_rows:
            position = int(row['pareto_position'])
            if position not in used_positions:
                representatives[role] = row
                used_positions.add(position)
                return
        representatives[role] = sorted_rows[0]

    choose(
        'balanced',
        sorted(
            candidate_rows,
            key=lambda row: (
                float(row.get('training_success_rate', 0.0)),
                float(row.get('test_success_rate', 0.0)),
                -float(row.get('training_mean_missed_local_goal_opportunities', 0.0)),
                -float(row.get('efficiency_cost', np.inf)),
                float(row.get('balanced_score', 0.0)),
            ),
            reverse=True,
        ),
    )
    choose(
        'highest_navigation',
        sorted(
            candidate_rows,
            key=lambda row: (*success_priority(row), float(row['navigation_performance'])),
            reverse=True,
        ),
    )
    choose(
        'efficient_successful',
        sorted(candidate_rows, key=lambda row: success_cost_key(row, 'efficiency_cost')),
    )
    choose(
        'low_complexity_successful',
        sorted(candidate_rows, key=lambda row: success_cost_key(row, 'complexity_cost')),
    )
    choose(
        'safest_successful',
        sorted(candidate_rows, key=lambda row: success_cost_key(row, 'safety_cost')),
    )

    for role, row in representatives.items():
        row['representative_role'] = role
        row['representative_selection_pool'] = 'valid' if row in valid_rows else 'unfiltered'
    return representatives
