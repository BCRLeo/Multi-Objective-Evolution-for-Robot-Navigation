"""NSGA-II ranking, crowding, and survivor selection utilities."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from .scoring import MOEA_OBJECTIVE_DIRECTIONS, MOEA_OBJECTIVE_NAMES


def _objective_directions(directions: Optional[np.ndarray] = None) -> np.ndarray:
    direction_array = np.asarray(
        MOEA_OBJECTIVE_DIRECTIONS if directions is None else directions,
        dtype=float,
    )
    if direction_array.shape != (len(MOEA_OBJECTIVE_NAMES),):
        raise ValueError(f'Expected {len(MOEA_OBJECTIVE_NAMES)} objective directions.')
    if np.any(direction_array == 0):
        raise ValueError('Objective directions must be non-zero.')
    return np.sign(direction_array)


def _objective_matrix(objective_vectors: List[np.ndarray]) -> np.ndarray:
    matrix = np.asarray(objective_vectors, dtype=float)
    if matrix.size == 0:
        return np.empty((0, len(MOEA_OBJECTIVE_NAMES)), dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[1] != len(MOEA_OBJECTIVE_NAMES):
        raise ValueError(
            f'Expected objective vectors with {len(MOEA_OBJECTIVE_NAMES)} columns, got shape {matrix.shape}.'
        )
    return matrix


def dominates(
    left_objectives: np.ndarray,
    right_objectives: np.ndarray,
    directions: Optional[np.ndarray] = None,
    tolerance: float = 1e-12,
) -> bool:
    direction_array = _objective_directions(directions)
    left = np.asarray(left_objectives, dtype=float)
    right = np.asarray(right_objectives, dtype=float)
    if left.shape != right.shape or left.shape != (len(MOEA_OBJECTIVE_NAMES),):
        raise ValueError('Dominance comparison requires two MOEA objective vectors.')

    oriented_left = left * direction_array
    oriented_right = right * direction_array
    no_worse = np.all(oriented_left >= oriented_right - tolerance)
    strictly_better = np.any(oriented_left > oriented_right + tolerance)
    return bool(no_worse and strictly_better)


def non_dominated_sort(
    objective_vectors: List[np.ndarray],
    directions: Optional[np.ndarray] = None,
    tolerance: float = 1e-12,
) -> List[List[int]]:
    objectives = _objective_matrix(objective_vectors)
    population_size = len(objectives)
    if population_size == 0:
        return []

    dominated_sets: List[List[int]] = [[] for _ in range(population_size)]
    domination_counts = [0 for _ in range(population_size)]
    first_front: List[int] = []

    for left in range(population_size):
        for right in range(left + 1, population_size):
            if dominates(objectives[left], objectives[right], directions=directions, tolerance=tolerance):
                dominated_sets[left].append(right)
                domination_counts[right] += 1
            elif dominates(objectives[right], objectives[left], directions=directions, tolerance=tolerance):
                dominated_sets[right].append(left)
                domination_counts[left] += 1

    for index, count in enumerate(domination_counts):
        if count == 0:
            first_front.append(index)

    fronts = [first_front]
    current_front_index = 0
    while current_front_index < len(fronts):
        next_front: List[int] = []
        for index in fronts[current_front_index]:
            for dominated_index in dominated_sets[index]:
                domination_counts[dominated_index] -= 1
                if domination_counts[dominated_index] == 0:
                    next_front.append(dominated_index)
        if next_front:
            fronts.append(next_front)
        current_front_index += 1

    return fronts


def pareto_ranks(
    objective_vectors: List[np.ndarray],
    directions: Optional[np.ndarray] = None,
    tolerance: float = 1e-12,
) -> np.ndarray:
    objectives = _objective_matrix(objective_vectors)
    ranks = np.full(len(objectives), np.inf)
    for rank, front in enumerate(non_dominated_sort(objectives, directions=directions, tolerance=tolerance)):
        for index in front:
            ranks[index] = rank
    return ranks.astype(int)


def nsga2_rank_and_crowding(
    objective_vectors: List[np.ndarray],
    directions: Optional[np.ndarray] = None,
    tolerance: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    objectives = _objective_matrix(objective_vectors)
    ranks = np.zeros(len(objectives), dtype=int)
    crowding_distances = np.zeros(len(objectives), dtype=float)

    for rank, front in enumerate(non_dominated_sort(objectives, directions=directions, tolerance=tolerance)):
        distances = crowding_distance(objectives, front=front, directions=directions)
        for front_position, index in enumerate(front):
            ranks[index] = rank
            crowding_distances[index] = distances[front_position]

    return ranks, crowding_distances


def crowding_distance(
    objective_vectors: List[np.ndarray],
    front: Optional[List[int]] = None,
    directions: Optional[np.ndarray] = None,
) -> np.ndarray:
    objectives = _objective_matrix(objective_vectors)
    front_indices = list(range(len(objectives))) if front is None else list(front)
    distances = np.zeros(len(front_indices), dtype=float)

    if len(front_indices) == 0:
        return distances
    if len(front_indices) <= 2:
        distances[:] = np.inf
        return distances

    direction_array = _objective_directions(directions)
    oriented = objectives[front_indices] * direction_array

    for objective_index in range(oriented.shape[1]):
        order = np.argsort(oriented[:, objective_index], kind='mergesort')
        sorted_values = oriented[order, objective_index]
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf

        value_range = sorted_values[-1] - sorted_values[0]
        if value_range <= 0:
            continue

        for position in range(1, len(front_indices) - 1):
            if np.isinf(distances[order[position]]):
                continue
            previous_value = sorted_values[position - 1]
            next_value = sorted_values[position + 1]
            distances[order[position]] += (next_value - previous_value) / value_range

    return distances


def nsga2_selection_order(
    objective_vectors: List[np.ndarray],
    directions: Optional[np.ndarray] = None,
    tolerance: float = 1e-12,
) -> List[int]:
    objectives = _objective_matrix(objective_vectors)
    order: List[int] = []
    for front in non_dominated_sort(objectives, directions=directions, tolerance=tolerance):
        distances = crowding_distance(objectives, front=front, directions=directions)
        front_with_distance = list(zip(front, distances))
        front_with_distance.sort(key=lambda item: item[1], reverse=True)
        order.extend(index for index, _ in front_with_distance)
    return order


def select_nsga2_survivors(
    population: List[np.ndarray],
    objective_vectors: List[np.ndarray],
    survivor_count: int,
    directions: Optional[np.ndarray] = None,
    tolerance: float = 1e-12,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    if survivor_count < 1:
        raise ValueError('survivor_count must be at least 1.')
    if len(population) != len(objective_vectors):
        raise ValueError('Population and objective vector counts must match.')
    if survivor_count > len(population):
        raise ValueError('survivor_count cannot exceed population size.')

    order = nsga2_selection_order(objective_vectors, directions=directions, tolerance=tolerance)
    selected_indices = order[:survivor_count]
    selected_population = [population[index].copy() for index in selected_indices]
    selected_objectives = [np.asarray(objective_vectors[index], dtype=float).copy() for index in selected_indices]
    return selected_population, selected_objectives


def _constraint_selection_key(index: int, constraint_metrics: List[Dict[str, object]]) -> Tuple[float, float, float, float, float, float, float]:
    metrics = constraint_metrics[index]
    return (
        float(metrics.get('constraint_violation', np.inf)),
        -float(metrics.get('success_rate', 0.0)),
        -float(metrics.get('progress_fraction', 0.0)),
        float(metrics.get('loop_score', np.inf)),
        float(metrics.get('stationary_rate', np.inf)),
        float(metrics.get('collision_rate', np.inf)),
        float(metrics.get('backtrack_rate', np.inf)),
    )


def constrained_nsga2_rank_and_crowding(
    objective_vectors: List[np.ndarray],
    constraint_metrics: List[Dict[str, object]],
    directions: Optional[np.ndarray] = None,
    tolerance: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    objectives = _objective_matrix(objective_vectors)
    if len(objectives) != len(constraint_metrics):
        raise ValueError('Objective vector and constraint metric counts must match.')

    ranks = np.zeros(len(objectives), dtype=int)
    crowding_distances = np.zeros(len(objectives), dtype=float)
    feasible_indices = [
        index for index, metrics in enumerate(constraint_metrics)
        if bool(metrics.get('valid_navigation', False))
    ]

    next_rank = 0
    if feasible_indices:
        feasible_objectives = objectives[feasible_indices]
        feasible_fronts = non_dominated_sort(
            feasible_objectives,
            directions=directions,
            tolerance=tolerance,
        )
        for rank, feasible_front in enumerate(feasible_fronts):
            original_front = [feasible_indices[index] for index in feasible_front]
            distances = crowding_distance(objectives, front=original_front, directions=directions)
            for front_position, original_index in enumerate(original_front):
                ranks[original_index] = rank
                crowding_distances[original_index] = distances[front_position]
        next_rank = len(feasible_fronts)

    feasible_index_set = set(feasible_indices)
    infeasible_indices = [
        index for index in range(len(objectives))
        if index not in feasible_index_set
    ]
    infeasible_indices.sort(key=lambda index: _constraint_selection_key(index, constraint_metrics))
    for offset, index in enumerate(infeasible_indices):
        ranks[index] = next_rank + offset

    return ranks, crowding_distances


def constrained_nsga2_selection_order(
    objective_vectors: List[np.ndarray],
    constraint_metrics: List[Dict[str, object]],
    directions: Optional[np.ndarray] = None,
    tolerance: float = 1e-12,
) -> List[int]:
    ranks, crowding_distances = constrained_nsga2_rank_and_crowding(
        objective_vectors,
        constraint_metrics,
        directions=directions,
        tolerance=tolerance,
    )
    order = list(range(len(ranks)))
    order.sort(key=lambda index: (int(ranks[index]), -float(crowding_distances[index])))
    return order


def select_constrained_nsga2_survivors(
    population: List[np.ndarray],
    objective_vectors: List[np.ndarray],
    constraint_metrics: List[Dict[str, object]],
    survivor_count: int,
    directions: Optional[np.ndarray] = None,
    tolerance: float = 1e-12,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict[str, object]]]:
    if survivor_count < 1:
        raise ValueError('survivor_count must be at least 1.')
    if len(population) != len(objective_vectors) or len(population) != len(constraint_metrics):
        raise ValueError('Population, objective vector, and constraint metric counts must match.')
    if survivor_count > len(population):
        raise ValueError('survivor_count cannot exceed population size.')

    order = constrained_nsga2_selection_order(
        objective_vectors,
        constraint_metrics,
        directions=directions,
        tolerance=tolerance,
    )
    selected_indices = order[:survivor_count]
    selected_population = [population[index].copy() for index in selected_indices]
    selected_objectives = [np.asarray(objective_vectors[index], dtype=float).copy() for index in selected_indices]
    selected_constraints = [dict(constraint_metrics[index]) for index in selected_indices]
    return selected_population, selected_objectives, selected_constraints


def nsga2_tournament_selection(
    population: List[np.ndarray],
    ranks: np.ndarray,
    crowding_distances: np.ndarray,
    tournament_size: int,
) -> np.ndarray:
    if len(population) == 0:
        raise ValueError('Population must not be empty.')
    if tournament_size < 1 or tournament_size > len(population):
        raise ValueError('tournament_size must be between 1 and population size.')
    if len(ranks) != len(population) or len(crowding_distances) != len(population):
        raise ValueError('Ranks, crowding distances, and population must have matching lengths.')

    participant_indices = random.sample(range(len(population)), k=tournament_size)
    participant_indices.sort(key=lambda index: (int(ranks[index]), -float(crowding_distances[index])))
    return population[participant_indices[0]].copy()
