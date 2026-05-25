"""Scalar GA and constrained NSGA-II evolution loops."""

from __future__ import annotations

import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .constraints import constraint_metrics_from_summary, curriculum_graduation_ready
from .controller import GENOME_SIZE
from .maps import GridWorld
from .nsga2 import (
    _constraint_selection_key,
    _objective_matrix,
    constrained_nsga2_rank_and_crowding,
    non_dominated_sort,
    nsga2_tournament_selection,
    select_constrained_nsga2_survivors,
)
from .scoring import (
    CONSTRAINT_HISTORY_MEAN_KEYS,
    CURRICULUM_HISTORY_CONSTRAINT_FIELD_SPECS,
    CURRICULUM_HISTORY_SUMMARY_FIELD_SPECS,
    MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE,
    MOEA_CURRICULUM_GRADUATION_PATIENCE,
    MOEA_CURRICULUM_GRADUATION_PROGRESS_FRACTION,
    MOEA_CURRICULUM_MIN_POST_GRADUATION_GENERATIONS,
    MOEA_OBJECTIVE_DIRECTIONS,
    MOEA_OBJECTIVE_NAMES,
    _prefixed_fields,
    compute_multi_map_fitness,
    evaluate_genome_on_worlds,
)


def random_weights(num_weights: int, low: float = -1.0, high: float = 1.0) -> np.ndarray:
    weights = np.random.uniform(low, high, size=num_weights)
    if num_weights == GENOME_SIZE:
        weights[-1] = np.random.uniform(-4.0, 0.0)
    return weights


def generate_population(size: int, num_weights: int) -> List[np.ndarray]:
    return [random_weights(num_weights) for _ in range(size)]


def tournament_selection(population: List[np.ndarray], fitnesses: List[float], tournament_size: int) -> np.ndarray:
    participants = random.sample(list(zip(population, fitnesses)), k=tournament_size)
    participants.sort(key=lambda item: item[1], reverse=True)
    return participants[0][0].copy()


def crossover(parent1: np.ndarray, parent2: np.ndarray, rate: float = 0.5) -> np.ndarray:
    mask = np.random.rand(parent1.shape[0]) < rate
    child = np.where(mask, parent1, parent2)
    return child


def mutate(weights: np.ndarray, mutation_rate: float = 0.1, scale: float = 0.2) -> np.ndarray:
    change = np.random.randn(weights.shape[0]) * scale
    mask = np.random.rand(weights.shape[0]) < mutation_rate
    weights = weights.copy()
    weights[mask] += change[mask]
    return np.clip(weights, -5.0, 5.0)


NATIVE_THREAD_ENV_VARS = (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
)


def _normalise_native_threads_per_worker(native_threads_per_worker: Optional[int]) -> Optional[int]:
    if native_threads_per_worker is None:
        return None
    native_threads = int(native_threads_per_worker)
    if native_threads < 1:
        raise ValueError('native_threads_per_worker must be at least 1 when provided.')
    return native_threads


def _configure_native_thread_environment(native_threads_per_worker: Optional[int]) -> Optional[int]:
    native_threads = _normalise_native_threads_per_worker(native_threads_per_worker)
    if native_threads is not None:
        for variable in NATIVE_THREAD_ENV_VARS:
            os.environ[variable] = str(native_threads)
    return native_threads


def _native_thread_limit_context(native_threads_per_worker: Optional[int]):
    native_threads = _configure_native_thread_environment(native_threads_per_worker)
    if native_threads is None:
        return nullcontext()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=native_threads, user_api='blas')


def _population_batches(population: List[np.ndarray], chunk_size: int) -> List[List[np.ndarray]]:
    return [
        [individual.copy() for individual in population[start:start + chunk_size]]
        for start in range(0, len(population), chunk_size)
    ]


def _evaluate_population_batch(args: Tuple[object, ...]) -> List[Tuple[np.ndarray, Dict[str, object]]]:
    if len(args) == 2:
        worlds, genomes = args
        native_threads_per_worker = None
    else:
        worlds, genomes, native_threads_per_worker = args
    with _native_thread_limit_context(native_threads_per_worker):
        return [evaluate_genome_on_worlds(worlds, genome) for genome in genomes]


def _evaluate_fitness_batch(args: Tuple[object, ...]) -> List[float]:
    if len(args) == 2:
        worlds, genomes = args
        native_threads_per_worker = None
    else:
        worlds, genomes, native_threads_per_worker = args
    with _native_thread_limit_context(native_threads_per_worker):
        return [compute_multi_map_fitness(worlds, genome) for genome in genomes]


def _parallel_evaluation_chunk_size(
    population_size: int,
    evaluation_workers: Optional[int],
    evaluation_chunk_size: Optional[int],
) -> int:
    if evaluation_chunk_size is not None:
        if evaluation_chunk_size < 1:
            raise ValueError('evaluation_chunk_size must be at least 1 when provided.')
        return int(evaluation_chunk_size)
    worker_count = evaluation_workers or os.cpu_count() or 1
    return max(1, int(math.ceil(population_size / max(1, worker_count * 4))))


def _evaluate_population_on_worlds_parallel(
    worlds: List[GridWorld],
    population: List[np.ndarray],
    executor: ProcessPoolExecutor,
    evaluation_workers: Optional[int] = None,
    evaluation_chunk_size: Optional[int] = None,
    native_threads_per_worker: Optional[int] = None,
) -> Tuple[np.ndarray, List[Dict[str, object]], List[Dict[str, object]]]:
    chunk_size = _parallel_evaluation_chunk_size(
        len(population),
        evaluation_workers=evaluation_workers,
        evaluation_chunk_size=evaluation_chunk_size,
    )
    batches = _population_batches(population, chunk_size)
    objective_vectors = []
    summaries = []
    constraint_metrics = []
    batch_args = [
        (worlds, batch, native_threads_per_worker)
        for batch in batches
    ]
    for batch_results in executor.map(_evaluate_population_batch, batch_args):
        for objectives, summary in batch_results:
            objective_vectors.append(objectives)
            summaries.append(summary)
            constraint_metrics.append(constraint_metrics_from_summary(summary))
    return _objective_matrix(objective_vectors), summaries, constraint_metrics


def _evaluate_population_fitnesses_parallel(
    worlds: List[GridWorld],
    population: List[np.ndarray],
    executor: ProcessPoolExecutor,
    evaluation_workers: Optional[int] = None,
    evaluation_chunk_size: Optional[int] = None,
    native_threads_per_worker: Optional[int] = None,
) -> List[float]:
    chunk_size = _parallel_evaluation_chunk_size(
        len(population),
        evaluation_workers=evaluation_workers,
        evaluation_chunk_size=evaluation_chunk_size,
    )
    batches = _population_batches(population, chunk_size)
    fitnesses = []
    batch_args = [
        (worlds, batch, native_threads_per_worker)
        for batch in batches
    ]
    for batch_results in executor.map(_evaluate_fitness_batch, batch_args):
        fitnesses.extend(float(value) for value in batch_results)
    return fitnesses


def evaluate_population_fitnesses(
    worlds: List[GridWorld],
    population: List[np.ndarray],
    parallel: bool = False,
    evaluation_workers: Optional[int] = None,
    evaluation_chunk_size: Optional[int] = None,
    native_threads_per_worker: Optional[int] = None,
    executor: Optional[ProcessPoolExecutor] = None,
) -> List[float]:
    if evaluation_workers is not None and evaluation_workers < 1:
        raise ValueError('evaluation_workers must be at least 1 when provided.')
    if evaluation_chunk_size is not None and evaluation_chunk_size < 1:
        raise ValueError('evaluation_chunk_size must be at least 1 when provided.')
    _normalise_native_threads_per_worker(native_threads_per_worker)
    if parallel and len(population) > 1 and evaluation_workers != 1:
        if executor is not None:
            return _evaluate_population_fitnesses_parallel(
                worlds,
                population,
                executor=executor,
                evaluation_workers=evaluation_workers,
                evaluation_chunk_size=evaluation_chunk_size,
                native_threads_per_worker=native_threads_per_worker,
            )
        with ProcessPoolExecutor(max_workers=evaluation_workers) as local_executor:
            return _evaluate_population_fitnesses_parallel(
                worlds,
                population,
                executor=local_executor,
                evaluation_workers=evaluation_workers,
                evaluation_chunk_size=evaluation_chunk_size,
                native_threads_per_worker=native_threads_per_worker,
            )

    with _native_thread_limit_context(native_threads_per_worker):
        return [compute_multi_map_fitness(worlds, individual) for individual in population]


def evaluate_population_on_worlds(
    worlds: List[GridWorld],
    population: List[np.ndarray],
    parallel: bool = False,
    evaluation_workers: Optional[int] = None,
    evaluation_chunk_size: Optional[int] = None,
    native_threads_per_worker: Optional[int] = None,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Tuple[np.ndarray, List[Dict[str, object]], List[Dict[str, object]]]:
    if evaluation_workers is not None and evaluation_workers < 1:
        raise ValueError('evaluation_workers must be at least 1 when provided.')
    if evaluation_chunk_size is not None and evaluation_chunk_size < 1:
        raise ValueError('evaluation_chunk_size must be at least 1 when provided.')
    _normalise_native_threads_per_worker(native_threads_per_worker)
    if parallel and len(population) > 1 and evaluation_workers != 1:
        if executor is not None:
            return _evaluate_population_on_worlds_parallel(
                worlds,
                population,
                executor=executor,
                evaluation_workers=evaluation_workers,
                evaluation_chunk_size=evaluation_chunk_size,
                native_threads_per_worker=native_threads_per_worker,
            )
        with ProcessPoolExecutor(max_workers=evaluation_workers) as local_executor:
            return _evaluate_population_on_worlds_parallel(
                worlds,
                population,
                executor=local_executor,
                evaluation_workers=evaluation_workers,
                evaluation_chunk_size=evaluation_chunk_size,
                native_threads_per_worker=native_threads_per_worker,
            )

    objective_vectors = []
    summaries = []
    constraint_metrics = []
    with _native_thread_limit_context(native_threads_per_worker):
        for individual in population:
            objectives, summary = evaluate_genome_on_worlds(worlds, individual)
            objective_vectors.append(objectives)
            summaries.append(summary)
            constraint_metrics.append(constraint_metrics_from_summary(summary))
    return _objective_matrix(objective_vectors), summaries, constraint_metrics


def curriculum_map_count(total_maps: int, generation: int, start_maps: Optional[int] = None, add_every: int = 1, add_maps: int = 1) -> int:
    if total_maps < 1:
        raise ValueError('At least one training map is required.')
    if start_maps is None:
        return total_maps
    if add_every < 1:
        raise ValueError('curriculum_add_every must be at least 1.')
    if add_maps < 1:
        raise ValueError('curriculum_add_maps must be at least 1.')

    start_maps = min(total_maps, max(1, start_maps))
    added_maps = (generation // add_every) * add_maps
    return min(total_maps, start_maps + added_maps)


def generation_training_worlds(
    worlds: List[GridWorld],
    generation: int,
    curriculum_start_maps: Optional[int] = None,
    curriculum_add_every: int = 1,
    curriculum_add_maps: int = 1,
    sample_maps_per_generation: Optional[int] = None,
) -> Tuple[List[GridWorld], int]:
    active_map_count = curriculum_map_count(
        len(worlds),
        generation,
        start_maps=curriculum_start_maps,
        add_every=curriculum_add_every,
        add_maps=curriculum_add_maps,
    )
    active_worlds = worlds[:active_map_count]

    if sample_maps_per_generation is None or sample_maps_per_generation >= active_map_count:
        return active_worlds, active_map_count
    if sample_maps_per_generation < 1:
        raise ValueError('sample_maps_per_generation must be at least 1 when provided.')
    return random.sample(active_worlds, k=sample_maps_per_generation), active_map_count


@dataclass
class MoeaEvolutionResult:
    population: List[np.ndarray]
    objective_vectors: np.ndarray
    pareto_indices: List[int]
    history: List[Dict[str, float]]
    curriculum_sizes: List[int]


def moea_history_row(
    generation: int,
    objective_vectors: List[np.ndarray],
    active_map_count: int,
    evaluated_map_count: int,
    controller_evaluations: int,
    constraint_metrics: Optional[List[Dict[str, object]]] = None,
    curriculum_graduated: bool = False,
    next_active_map_count: Optional[int] = None,
    curriculum_graduation_ready: bool = False,
    curriculum_graduation_streak: int = 0,
    curriculum_generations_at_level: int = 0,
    best_curriculum_summary: Optional[Dict[str, object]] = None,
    best_curriculum_constraints: Optional[Dict[str, object]] = None,
) -> Dict[str, float]:
    objectives = _objective_matrix(objective_vectors)
    if constraint_metrics is None:
        fronts = non_dominated_sort(objectives)
        pareto_front_size = int(len(fronts[0]) if fronts else 0)
    else:
        ranks, _ = constrained_nsga2_rank_and_crowding(objectives, constraint_metrics)
        pareto_front_size = int(np.sum(ranks == 0))

    row = {
        'generation': int(generation),
        'active_training_maps': int(active_map_count),
        'evaluated_maps': int(evaluated_map_count),
        'controller_evaluations': int(controller_evaluations),
        'map_evaluations': int(controller_evaluations * evaluated_map_count),
        'pareto_front_size': pareto_front_size,
        'curriculum_graduated': bool(curriculum_graduated),
        'next_active_training_maps': int(
            active_map_count if next_active_map_count is None else next_active_map_count
        ),
        'curriculum_graduation_ready': bool(curriculum_graduation_ready),
        'curriculum_graduation_streak': int(curriculum_graduation_streak),
        'curriculum_generations_at_level': int(curriculum_generations_at_level),
    }

    for objective_index, objective_name in enumerate(MOEA_OBJECTIVE_NAMES):
        values = objectives[:, objective_index]
        row[f'best_{objective_name}'] = float(np.max(values) if MOEA_OBJECTIVE_DIRECTIONS[objective_index] > 0 else np.min(values))
        row[f'mean_{objective_name}'] = float(np.mean(values))

    if constraint_metrics is not None:
        violations = np.array([
            float(metrics.get('constraint_violation', 0.0))
            for metrics in constraint_metrics
        ], dtype=float)
        valid_flags = [
            bool(metrics.get('valid_navigation', False))
            for metrics in constraint_metrics
        ]
        row['valid_controller_count'] = int(sum(valid_flags))
        row['valid_controller_rate'] = float(np.mean(valid_flags))
        row['min_constraint_violation'] = float(np.min(violations))
        row['mean_constraint_violation'] = float(np.mean(violations))
        for key in CONSTRAINT_HISTORY_MEAN_KEYS:
            row[f'mean_{key}'] = float(np.mean([
                float(metrics.get(key, 0.0))
                for metrics in constraint_metrics
            ]))

    if best_curriculum_summary is not None:
        row.update(_prefixed_fields(
            'best_curriculum',
            best_curriculum_summary,
            CURRICULUM_HISTORY_SUMMARY_FIELD_SPECS,
        ))

    if best_curriculum_constraints is not None:
        row.update(_prefixed_fields(
            'best_curriculum',
            best_curriculum_constraints,
            CURRICULUM_HISTORY_CONSTRAINT_FIELD_SPECS,
        ))

    return row


def run_moea_evolution(
    worlds: List[GridWorld],
    population_size: int = 80,
    generations: int = 200,
    tournament_size: int = 3,
    mutation_rate: float = 0.2,
    crossover_rate: float = 0.7,
    curriculum_start_maps: Optional[int] = None,
    curriculum_add_every: int = 1,
    curriculum_add_maps: int = 1,
    sample_maps_per_generation: Optional[int] = None,
    curriculum_graduation_success_rate: Optional[float] = None,
    curriculum_graduation_progress_fraction: float = MOEA_CURRICULUM_GRADUATION_PROGRESS_FRACTION,
    curriculum_graduation_max_degenerate_rate: float = MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE,
    curriculum_graduation_patience: int = MOEA_CURRICULUM_GRADUATION_PATIENCE,
    curriculum_min_post_graduation_generations: int = MOEA_CURRICULUM_MIN_POST_GRADUATION_GENERATIONS,
    parallel_evaluation: bool = False,
    evaluation_workers: Optional[int] = None,
    evaluation_chunk_size: Optional[int] = None,
    native_threads_per_worker: Optional[int] = 1,
) -> MoeaEvolutionResult:
    if isinstance(worlds, GridWorld):
        worlds = [worlds]
    if len(worlds) == 0:
        raise ValueError('At least one training map is required.')
    if population_size < 1:
        raise ValueError('population_size must be at least 1.')
    if generations < 1:
        raise ValueError('generations must be at least 1.')
    if tournament_size < 1 or tournament_size > population_size:
        raise ValueError('tournament_size must be between 1 and population_size.')
    if curriculum_add_every < 1:
        raise ValueError('curriculum_add_every must be at least 1.')
    if curriculum_add_maps < 1:
        raise ValueError('curriculum_add_maps must be at least 1.')
    if curriculum_graduation_patience < 1:
        raise ValueError('curriculum_graduation_patience must be at least 1.')
    if curriculum_min_post_graduation_generations < 0:
        raise ValueError('curriculum_min_post_graduation_generations cannot be negative.')
    if sample_maps_per_generation is not None and sample_maps_per_generation < 1:
        raise ValueError('sample_maps_per_generation must be at least 1 when provided.')
    if evaluation_workers is not None and evaluation_workers < 1:
        raise ValueError('evaluation_workers must be at least 1 when provided.')
    if evaluation_chunk_size is not None and evaluation_chunk_size < 1:
        raise ValueError('evaluation_chunk_size must be at least 1 when provided.')
    _normalise_native_threads_per_worker(native_threads_per_worker)

    population = generate_population(population_size, GENOME_SIZE)
    history: List[Dict[str, float]] = []
    history_map_counts: List[int] = []
    gated_curriculum = (
        curriculum_start_maps is not None
        and curriculum_graduation_success_rate is not None
    )
    active_map_count = min(len(worlds), max(1, curriculum_start_maps or len(worlds)))
    graduation_streak = 0
    generations_at_level = 0

    executor = None
    if parallel_evaluation and population_size > 1 and evaluation_workers != 1:
        executor = ProcessPoolExecutor(max_workers=evaluation_workers)

    try:
        for generation in range(generations):
            if gated_curriculum:
                active_worlds = worlds[:active_map_count]
                if sample_maps_per_generation is None or sample_maps_per_generation >= active_map_count:
                    evaluation_worlds = active_worlds
                else:
                    evaluation_worlds = random.sample(active_worlds, k=sample_maps_per_generation)
            else:
                evaluation_worlds, active_map_count = generation_training_worlds(
                    worlds,
                    generation,
                    curriculum_start_maps=curriculum_start_maps,
                    curriculum_add_every=curriculum_add_every,
                    curriculum_add_maps=curriculum_add_maps,
                    sample_maps_per_generation=sample_maps_per_generation,
                )

            objective_vectors, summaries, constraint_metrics = evaluate_population_on_worlds(
                evaluation_worlds,
                population,
                parallel=parallel_evaluation,
                evaluation_workers=evaluation_workers,
                evaluation_chunk_size=evaluation_chunk_size,
                native_threads_per_worker=native_threads_per_worker,
                executor=executor,
            )
            ranks, crowding_distances = constrained_nsga2_rank_and_crowding(
                objective_vectors,
                constraint_metrics,
            )
            history_map_counts.append(active_map_count)

            offspring: List[np.ndarray] = []
            while len(offspring) < population_size:
                parent1 = nsga2_tournament_selection(population, ranks, crowding_distances, tournament_size)
                parent2 = nsga2_tournament_selection(population, ranks, crowding_distances, tournament_size)
                child = crossover(parent1, parent2, crossover_rate)
                child = mutate(child, mutation_rate=mutation_rate)
                offspring.append(child)

            offspring_objectives, offspring_summaries, offspring_constraints = evaluate_population_on_worlds(
                evaluation_worlds,
                offspring,
                parallel=parallel_evaluation,
                evaluation_workers=evaluation_workers,
                evaluation_chunk_size=evaluation_chunk_size,
                native_threads_per_worker=native_threads_per_worker,
                executor=executor,
            )
            combined_objectives = np.vstack([objective_vectors, offspring_objectives])
            combined_summaries = summaries + offspring_summaries
            combined_constraints = constraint_metrics + offspring_constraints

            def curriculum_candidate_key(index: int) -> Tuple[object, ...]:
                if not gated_curriculum:
                    return _constraint_selection_key(index, combined_constraints)
                is_ready = curriculum_graduation_ready(
                    combined_summaries[index],
                    success_rate=float(curriculum_graduation_success_rate),
                    progress_fraction=curriculum_graduation_progress_fraction,
                    max_degenerate_map_rate=curriculum_graduation_max_degenerate_rate,
                )
                return (
                    0 if is_ready else 1,
                    *_constraint_selection_key(index, combined_constraints),
                )

            best_curriculum_index = min(
                range(len(combined_constraints)),
                key=curriculum_candidate_key,
            )
            best_curriculum_summary = combined_summaries[best_curriculum_index]
            best_curriculum_constraints = combined_constraints[best_curriculum_index]

            curriculum_ready = False
            curriculum_graduated = False
            next_active_map_count = active_map_count
            stage_generations = generations_at_level + 1
            history_graduation_streak = graduation_streak
            if gated_curriculum:
                curriculum_ready = curriculum_graduation_ready(
                    best_curriculum_summary,
                    success_rate=float(curriculum_graduation_success_rate),
                    progress_fraction=curriculum_graduation_progress_fraction,
                    max_degenerate_map_rate=curriculum_graduation_max_degenerate_rate,
                )
                if curriculum_ready:
                    history_graduation_streak = graduation_streak + 1
                else:
                    history_graduation_streak = 0
                curriculum_graduated = (
                    active_map_count < len(worlds)
                    and curriculum_ready
                    and history_graduation_streak >= curriculum_graduation_patience
                    and stage_generations >= curriculum_add_every
                    and generations - generation - 1 >= curriculum_min_post_graduation_generations
                )
                if curriculum_graduated:
                    next_active_map_count = min(len(worlds), active_map_count + curriculum_add_maps)

            history.append(
                moea_history_row(
                    generation,
                    combined_objectives,
                    active_map_count=active_map_count,
                    evaluated_map_count=len(evaluation_worlds),
                    controller_evaluations=population_size + len(offspring),
                    constraint_metrics=combined_constraints,
                    curriculum_graduated=curriculum_graduated,
                    next_active_map_count=next_active_map_count,
                    curriculum_graduation_ready=curriculum_ready,
                    curriculum_graduation_streak=history_graduation_streak,
                    curriculum_generations_at_level=stage_generations,
                    best_curriculum_summary=best_curriculum_summary,
                    best_curriculum_constraints=best_curriculum_constraints,
                )
            )

            combined_population = population + offspring
            population, selected_objectives, selected_constraints = select_constrained_nsga2_survivors(
                combined_population,
                combined_objectives,
                combined_constraints,
                population_size,
            )
            objective_vectors = np.array(selected_objectives)
            constraint_metrics = selected_constraints
            if gated_curriculum:
                if curriculum_graduated:
                    active_map_count = next_active_map_count
                    generations_at_level = 0
                    graduation_streak = 0
                else:
                    generations_at_level = stage_generations
                    graduation_streak = history_graduation_streak
    finally:
        if executor is not None:
            executor.shutdown()

    final_objective_vectors, _, final_constraints = evaluate_population_on_worlds(
        worlds,
        population,
        parallel=parallel_evaluation,
        evaluation_workers=evaluation_workers,
        evaluation_chunk_size=evaluation_chunk_size,
        native_threads_per_worker=native_threads_per_worker,
    )
    final_ranks, _ = constrained_nsga2_rank_and_crowding(final_objective_vectors, final_constraints)
    pareto_indices = [
        int(index)
        for index, rank in enumerate(final_ranks)
        if int(rank) == 0
    ]

    return MoeaEvolutionResult(
        population=population,
        objective_vectors=final_objective_vectors,
        pareto_indices=pareto_indices,
        history=history,
        curriculum_sizes=history_map_counts,
    )


def run_evolution(
    worlds: List[GridWorld],
    population_size: int = 40,
    generations: int = 40,
    tournament_size: int = 3,
    mutation_rate: float = 0.2,
    crossover_rate: float = 0.7,
    curriculum_start_maps: Optional[int] = None,
    curriculum_add_every: int = 1,
    curriculum_add_maps: int = 1,
    sample_maps_per_generation: Optional[int] = None,
    return_map_counts: bool = False,
    return_evaluated_map_counts: bool = False,
    parallel_evaluation: bool = False,
    evaluation_workers: Optional[int] = None,
    evaluation_chunk_size: Optional[int] = None,
    native_threads_per_worker: Optional[int] = 1,
) -> tuple:
    if isinstance(worlds, GridWorld):
        worlds = [worlds]
    if len(worlds) == 0:
        raise ValueError('At least one training map is required.')
    if population_size < 1:
        raise ValueError('population_size must be at least 1.')
    if generations < 1:
        raise ValueError('generations must be at least 1.')
    if tournament_size < 1 or tournament_size > population_size:
        raise ValueError('tournament_size must be between 1 and population_size.')
    if evaluation_workers is not None and evaluation_workers < 1:
        raise ValueError('evaluation_workers must be at least 1 when provided.')
    if evaluation_chunk_size is not None and evaluation_chunk_size < 1:
        raise ValueError('evaluation_chunk_size must be at least 1 when provided.')
    _normalise_native_threads_per_worker(native_threads_per_worker)

    population = generate_population(population_size, GENOME_SIZE)
    history_best = []
    history_avg = []
    history_map_counts = []
    history_evaluated_map_counts = []

    executor = None
    if parallel_evaluation and population_size > 1 and evaluation_workers != 1:
        executor = ProcessPoolExecutor(max_workers=evaluation_workers)

    try:
        for generation in range(generations):
            evaluation_worlds, active_map_count = generation_training_worlds(
                worlds,
                generation,
                curriculum_start_maps=curriculum_start_maps,
                curriculum_add_every=curriculum_add_every,
                curriculum_add_maps=curriculum_add_maps,
                sample_maps_per_generation=sample_maps_per_generation,
            )
            fitnesses = evaluate_population_fitnesses(
                evaluation_worlds,
                population,
                parallel=parallel_evaluation,
                evaluation_workers=evaluation_workers,
                evaluation_chunk_size=evaluation_chunk_size,
                native_threads_per_worker=native_threads_per_worker,
                executor=executor,
            )
            history_best.append(float(np.max(fitnesses)))
            history_avg.append(float(np.mean(fitnesses)))
            history_map_counts.append(active_map_count)
            history_evaluated_map_counts.append(len(evaluation_worlds))

            generation_best = population[int(np.argmax(fitnesses))].copy()
            new_population: List[np.ndarray] = [generation_best]  # elitism under the current curriculum stage

            while len(new_population) < population_size:
                parent1 = tournament_selection(population, fitnesses, tournament_size)
                parent2 = tournament_selection(population, fitnesses, tournament_size)
                child = crossover(parent1, parent2, crossover_rate)
                child = mutate(child, mutation_rate=mutation_rate)
                new_population.append(child)

            population = new_population
    finally:
        if executor is not None:
            executor.shutdown()

    final_fitnesses = evaluate_population_fitnesses(
        worlds,
        population,
        parallel=parallel_evaluation,
        evaluation_workers=evaluation_workers,
        evaluation_chunk_size=evaluation_chunk_size,
        native_threads_per_worker=native_threads_per_worker,
    )
    best = population[int(np.argmax(final_fitnesses))].copy()

    if return_map_counts and return_evaluated_map_counts:
        return best, history_best, history_avg, history_map_counts, history_evaluated_map_counts
    if return_map_counts:
        return best, history_best, history_avg, history_map_counts
    if return_evaluated_map_counts:
        return best, history_best, history_avg, history_evaluated_map_counts
    return best, history_best, history_avg


def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
