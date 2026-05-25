"""High-level experiment entry points used by the notebook."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .analysis import pareto_controller_diagnostics, select_pareto_representatives
from .artifacts import save_moea_artifacts, save_run_artifacts
from .controller import EPSILON_MAX
from .evolution import run_evolution, run_moea_evolution, set_random_seed
from .maps import GridWorld, MOEA_CURRICULUM_TRAINING_MAPS, TEST_MAPS, TRAINING_MAPS
from .runs import EvolutionRun, MoeaRun
from .scoring import (
    MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE,
    MOEA_CURRICULUM_GRADUATION_MAX_MISSED_LOCAL_GOAL_OPPORTUNITIES,
    MOEA_CURRICULUM_GRADUATION_PATIENCE,
    MOEA_CURRICULUM_GRADUATION_PROGRESS_FRACTION,
    MOEA_CURRICULUM_GRADUATION_SUCCESS_RATE,
    MOEA_CURRICULUM_MIN_POST_GRADUATION_GENERATIONS,
    MOEA_OBJECTIVE_DIRECTIONS,
    MOEA_OBJECTIVE_NAMES,
    compute_multi_map_fitness,
    evaluate_controller_on_maps,
)


def run_navigation_experiment(
    run_name: str = 'curriculum_ga_gap_sensors_epsilon',
    experiment_seed: int = 1,
    population_size: int = 50,
    generations: int = 30,
    tournament_size: int = 3,
    mutation_rate: float = 0.25,
    crossover_rate: float = 0.6,
    curriculum_start_maps: Optional[int] = 8,
    curriculum_add_every: int = 1,
    curriculum_add_maps: int = 1,
    sample_maps_per_generation: Optional[int] = None,
    parallel_evaluation: bool = False,
    evaluation_workers: Optional[int] = None,
    evaluation_chunk_size: Optional[int] = None,
    native_threads_per_worker: Optional[int] = 1,
    training_maps: Dict[str, GridWorld] = TRAINING_MAPS,
    test_maps: Dict[str, GridWorld] = TEST_MAPS,
    save_artifacts: bool = True,
    output_dir: str = 'Run_Results',
) -> EvolutionRun:
    set_random_seed(experiment_seed)
    training_worlds = list(training_maps.values())

    (
        best_controller,
        best_history,
        avg_history,
        curriculum_sizes,
        evaluated_map_counts,
    ) = run_evolution(
        training_worlds,
        population_size=population_size,
        generations=generations,
        tournament_size=tournament_size,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
        curriculum_start_maps=curriculum_start_maps,
        curriculum_add_every=curriculum_add_every,
        curriculum_add_maps=curriculum_add_maps,
        sample_maps_per_generation=sample_maps_per_generation,
        return_map_counts=True,
        return_evaluated_map_counts=True,
        parallel_evaluation=parallel_evaluation,
        evaluation_workers=evaluation_workers,
        evaluation_chunk_size=evaluation_chunk_size,
        native_threads_per_worker=native_threads_per_worker,
    )
    final_training_fitness = compute_multi_map_fitness(training_worlds, best_controller)
    training_results = evaluate_controller_on_maps(training_maps, best_controller)
    test_results = evaluate_controller_on_maps(test_maps, best_controller)

    run_regime = {
        'algorithm': 'genetic_algorithm',
        'training_regime': 'curriculum' if curriculum_start_maps is not None else 'all_maps',
        'map_evaluation': 'all_active_curriculum_maps'
        if sample_maps_per_generation is None
        else 'sampled_active_curriculum_maps',
        'controller': 'real_valued_recurrent_controller_with_gated_sensors_and_memory',
        'policy_variant': (
            'deterministic_argmax_action_selection'
            if EPSILON_MAX <= 0.0
            else 'epsilon_greedy_action_sampling'
        ),
        'sensor_variant': 'obstacle_goal_opening_passage_sensors',
    }
    run_parameters = {
        'experiment_seed': experiment_seed,
        'population_size': population_size,
        'generations': generations,
        'tournament_size': tournament_size,
        'mutation_rate': mutation_rate,
        'crossover_rate': crossover_rate,
        'curriculum_start_maps': curriculum_start_maps,
        'curriculum_add_every': curriculum_add_every,
        'curriculum_add_maps': curriculum_add_maps,
        'sample_maps_per_generation': sample_maps_per_generation,
        'parallel_evaluation': bool(parallel_evaluation),
        'evaluation_workers': evaluation_workers,
        'evaluation_chunk_size': evaluation_chunk_size,
        'native_threads_per_worker': native_threads_per_worker,
        'epsilon_max': EPSILON_MAX,
        'training_maps': list(training_maps.keys()),
        'test_maps': list(test_maps.keys()),
        'estimated_controller_evaluations_per_generation': population_size,
        'estimated_training_map_evaluations': int(
            sum(population_size * map_count for map_count in evaluated_map_counts)
        ),
    }

    run_dir = None
    if save_artifacts:
        run_dir = save_run_artifacts(
            run_name,
            regime=run_regime,
            parameters=run_parameters,
            best_controller=best_controller,
            best_history=best_history,
            avg_history=avg_history,
            training_results=training_results,
            test_results=test_results,
            curriculum_sizes=curriculum_sizes,
            evaluated_map_counts=evaluated_map_counts,
            output_dir=output_dir,
        )

    return EvolutionRun(
        run_name=run_name,
        best_controller=best_controller,
        best_history=best_history,
        avg_history=avg_history,
        curriculum_sizes=curriculum_sizes,
        evaluated_map_counts=evaluated_map_counts,
        final_training_fitness=final_training_fitness,
        training_results=training_results,
        test_results=test_results,
        run_regime=run_regime,
        run_parameters=run_parameters,
        run_dir=run_dir,
    )


def run_moea_navigation_experiment(
    run_name: str = 'nsga2_moea_navigation',
    experiment_seed: int = 1,
    population_size: int = 80,
    generations: int = 200,
    tournament_size: int = 3,
    mutation_rate: float = 0.25,
    crossover_rate: float = 0.6,
    curriculum_start_maps: Optional[int] = 8,
    curriculum_add_every: int = 2,
    curriculum_add_maps: int = 2,
    sample_maps_per_generation: Optional[int] = None,
    curriculum_graduation_success_rate: Optional[float] = MOEA_CURRICULUM_GRADUATION_SUCCESS_RATE,
    curriculum_graduation_progress_fraction: float = MOEA_CURRICULUM_GRADUATION_PROGRESS_FRACTION,
    curriculum_graduation_max_degenerate_rate: float = MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE,
    curriculum_graduation_patience: int = MOEA_CURRICULUM_GRADUATION_PATIENCE,
    curriculum_min_post_graduation_generations: int = MOEA_CURRICULUM_MIN_POST_GRADUATION_GENERATIONS,
    parallel_evaluation: bool = False,
    evaluation_workers: Optional[int] = None,
    evaluation_chunk_size: Optional[int] = None,
    native_threads_per_worker: Optional[int] = 1,
    training_maps: Dict[str, GridWorld] = MOEA_CURRICULUM_TRAINING_MAPS,
    test_maps: Dict[str, GridWorld] = TEST_MAPS,
    save_artifacts: bool = True,
    output_dir: str = 'Run_Results',
) -> MoeaRun:
    set_random_seed(experiment_seed)
    training_worlds = list(training_maps.values())

    evolution = run_moea_evolution(
        training_worlds,
        population_size=population_size,
        generations=generations,
        tournament_size=tournament_size,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
        curriculum_start_maps=curriculum_start_maps,
        curriculum_add_every=curriculum_add_every,
        curriculum_add_maps=curriculum_add_maps,
        sample_maps_per_generation=sample_maps_per_generation,
        curriculum_graduation_success_rate=curriculum_graduation_success_rate,
        curriculum_graduation_progress_fraction=curriculum_graduation_progress_fraction,
        curriculum_graduation_max_degenerate_rate=curriculum_graduation_max_degenerate_rate,
        curriculum_graduation_patience=curriculum_graduation_patience,
        curriculum_min_post_graduation_generations=curriculum_min_post_graduation_generations,
        parallel_evaluation=parallel_evaluation,
        evaluation_workers=evaluation_workers,
        evaluation_chunk_size=evaluation_chunk_size,
        native_threads_per_worker=native_threads_per_worker,
    )

    pareto_controllers = [evolution.population[index].copy() for index in evolution.pareto_indices]
    pareto_objectives = evolution.objective_vectors[evolution.pareto_indices].copy()
    pareto_diagnostics = pareto_controller_diagnostics(
        training_maps,
        test_maps,
        pareto_controllers,
        pareto_objectives,
        population_indices=evolution.pareto_indices,
    )
    representatives = select_pareto_representatives(pareto_diagnostics)
    representative_controllers = {
        role: pareto_controllers[int(row['pareto_position'])].copy()
        for role, row in representatives.items()
    }

    preferred_roles = [
        'balanced',
        'efficient_successful',
        'highest_navigation',
        'safest_successful',
        'low_complexity_successful',
        'diagnostic_fallback_balanced',
        'diagnostic_fallback_lowest_loop',
        'diagnostic_fallback_highest_navigation',
    ]
    best_controller_role = next(
        (role for role in preferred_roles if role in representatives),
        next(iter(representatives), 'raw_highest_navigation'),
    )

    if best_controller_role in representatives:
        best_row = representatives[best_controller_role]
        best_index = int(best_row['population_index'])
        best_controller = representative_controllers[best_controller_role].copy()
        best_controller_objectives = evolution.objective_vectors[best_index].copy()
        training_results = best_row['training_results']
        test_results = best_row['test_results']
    elif len(evolution.pareto_indices) == 0:
        best_index = int(np.argmax(evolution.objective_vectors[:, 0]))
        best_controller = evolution.population[best_index].copy()
        best_controller_objectives = evolution.objective_vectors[best_index].copy()
        training_results = evaluate_controller_on_maps(training_maps, best_controller)
        test_results = evaluate_controller_on_maps(test_maps, best_controller)
        best_controller_role = 'fallback_highest_navigation'
    else:
        front_navigation = pareto_objectives[:, 0]
        best_index = evolution.pareto_indices[int(np.argmax(front_navigation))]
        best_controller = evolution.population[best_index].copy()
        best_controller_objectives = evolution.objective_vectors[best_index].copy()
        training_results = evaluate_controller_on_maps(training_maps, best_controller)
        test_results = evaluate_controller_on_maps(test_maps, best_controller)
        best_controller_role = 'raw_highest_navigation'

    run_regime = {
        'algorithm': 'nsga2_moea',
        'training_regime': (
            'gated_curriculum'
            if curriculum_start_maps is not None and curriculum_graduation_success_rate is not None
            else ('curriculum' if curriculum_start_maps is not None else 'all_maps')
        ),
        'map_evaluation': 'all_active_curriculum_maps'
        if sample_maps_per_generation is None
        else 'sampled_active_curriculum_maps',
        'controller': 'real_valued_recurrent_controller_with_gated_sensors_and_memory',
        'policy_variant': (
            'deterministic_argmax_action_selection'
            if EPSILON_MAX <= 0.0
            else 'epsilon_greedy_action_sampling'
        ),
        'sensor_variant': 'obstacle_goal_opening_passage_sensors',
        'objectives': list(MOEA_OBJECTIVE_NAMES),
        'objective_directions': {
            name: 'maximise' if direction > 0 else 'minimise'
            for name, direction in zip(MOEA_OBJECTIVE_NAMES, MOEA_OBJECTIVE_DIRECTIONS)
        },
    }
    run_parameters = {
        'experiment_seed': experiment_seed,
        'population_size': population_size,
        'generations': generations,
        'tournament_size': tournament_size,
        'mutation_rate': mutation_rate,
        'crossover_rate': crossover_rate,
        'curriculum_start_maps': curriculum_start_maps,
        'curriculum_add_every': curriculum_add_every,
        'curriculum_add_maps': curriculum_add_maps,
        'sample_maps_per_generation': sample_maps_per_generation,
        'curriculum_graduation_success_rate': curriculum_graduation_success_rate,
        'curriculum_graduation_progress_fraction': curriculum_graduation_progress_fraction,
        'curriculum_graduation_max_degenerate_rate': curriculum_graduation_max_degenerate_rate,
        'curriculum_graduation_patience': curriculum_graduation_patience,
        'curriculum_min_post_graduation_generations': curriculum_min_post_graduation_generations,
        'parallel_evaluation': bool(parallel_evaluation),
        'evaluation_workers': evaluation_workers,
        'evaluation_chunk_size': evaluation_chunk_size,
        'native_threads_per_worker': native_threads_per_worker,
        'curriculum_graduation_max_missed_local_goal_opportunities': (
            MOEA_CURRICULUM_GRADUATION_MAX_MISSED_LOCAL_GOAL_OPPORTUNITIES
        ),
        'epsilon_max': EPSILON_MAX,
        'training_maps': list(training_maps.keys()),
        'test_maps': list(test_maps.keys()),
        'estimated_controller_evaluations_per_generation': 2 * population_size,
        'estimated_training_map_evaluations': int(sum(row['map_evaluations'] for row in evolution.history)),
    }

    run = MoeaRun(
        run_name=run_name,
        population=evolution.population,
        objective_vectors=evolution.objective_vectors,
        pareto_indices=evolution.pareto_indices,
        pareto_controllers=pareto_controllers,
        pareto_objectives=pareto_objectives,
        best_controller=best_controller,
        best_controller_objectives=best_controller_objectives,
        best_controller_role=best_controller_role,
        pareto_diagnostics=pareto_diagnostics,
        representatives=representatives,
        representative_controllers=representative_controllers,
        history=evolution.history,
        curriculum_sizes=evolution.curriculum_sizes,
        training_results=training_results,
        test_results=test_results,
        run_regime=run_regime,
        run_parameters=run_parameters,
        run_dir=None,
    )
    if save_artifacts:
        run.run_dir = save_moea_artifacts(run, output_dir=output_dir)
    return run
