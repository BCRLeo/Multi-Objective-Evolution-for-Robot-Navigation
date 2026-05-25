"""JSON/CSV artifact schemas and persistence helpers."""

from __future__ import annotations

import csv
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .actions import ACTION_NAMES, DIAGONAL_ACTIONS, MOVEMENT_ACTIONS, NUM_ACTIONS
from .controller import (
    BATTERY_CAPACITY,
    BASE_ENERGY_PER_ACTION,
    EPSILON_MAX,
    GENOME_SIZE,
    GOAL_SENSOR_SPECS,
    MAX_MEMORY_SLOTS,
    MEMORY_COSTS,
    MEMORY_ENERGY_WEIGHT,
    MOVEMENT_ENERGY_WEIGHT,
    NUM_SENSOR_INPUTS,
    OBSTACLE_SENSOR_SPECS,
    OPENING_SENSOR_SPECS,
    SENSOR_COSTS,
    SENSOR_DEPTHS,
    SENSOR_ENERGY_WEIGHT,
    SENSOR_NAMES,
)
from .nsga2 import _objective_matrix
from .runs import MoeaRun
from .scoring import (
    BACKTRACK_STEP_WEIGHT,
    BATTERY_DEPLETION_PENALTY,
    CLOSEST_PROGRESS_WEIGHT,
    CONSTRAINT_HISTORY_MEAN_KEYS,
    CURRICULUM_HISTORY_CONSTRAINT_FIELD_SPECS,
    CURRICULUM_HISTORY_SUMMARY_FIELD_SPECS,
    ENERGY_WEIGHT,
    EVALUATION_DIAGNOSTIC_SUMMARY_KEYS,
    EVALUATION_SUMMARY_METRIC_KEYS,
    EXPLORATION_WEIGHT,
    EPSILON_POLICY_WEIGHT,
    HARDWARE_COMPLEXITY_WEIGHT,
    MAX_VALID_BACKTRACK_RATE,
    MAX_VALID_COLLISION_RATE,
    MAX_VALID_DEGENERATE_MAP_RATE,
    MAX_VALID_LOOP_SCORE,
    MAX_VALID_PARTIAL_MISSED_LOCAL_GOAL_OPPORTUNITIES,
    MAX_VALID_STATIONARY_RATE,
    MIN_VALID_CLOSEST_PROGRESS_FRACTION,
    MIN_VALID_PARTIAL_SUCCESS_RATE,
    MIN_VALID_STRONG_PROGRESS_FRACTION,
    MIN_VALID_SUCCESS_RATE,
    MOEA_BACKTRACK_EFFICIENCY_WEIGHT,
    MOEA_COMPLEXITY_FREE_HARDWARE_BUDGET,
    MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE,
    MOEA_CURRICULUM_GRADUATION_MAX_MISSED_LOCAL_GOAL_OPPORTUNITIES,
    MOEA_CURRICULUM_GRADUATION_PATIENCE,
    MOEA_CURRICULUM_GRADUATION_PROGRESS_FRACTION,
    MOEA_CURRICULUM_GRADUATION_SUCCESS_RATE,
    MOEA_CURRICULUM_MIN_POST_GRADUATION_GENERATIONS,
    MOEA_CURRICULUM_PER_MAP_FINAL_PROGRESS_FRACTION,
    MOEA_CURRICULUM_PER_MAP_MAX_BACKTRACK_RATE,
    MOEA_CURRICULUM_PER_MAP_MAX_COLLISION_RATE,
    MOEA_CURRICULUM_PER_MAP_MAX_LOOP_SCORE,
    MOEA_CURRICULUM_PER_MAP_MAX_STATIONARY_RATE,
    MOEA_CURRICULUM_PER_MAP_PROGRESS_FRACTION,
    MOEA_EPSILON_POLICY_EFFICIENCY_WEIGHT,
    MOEA_LOCAL_GOAL_EXIT_WEIGHT,
    MOEA_LOCAL_GOAL_IDLE_WEIGHT,
    MOEA_LOCAL_GOAL_MISSED_EXP_BASE,
    MOEA_LOCAL_GOAL_MISSED_WEIGHT,
    MOEA_LOCAL_GOAL_RADIUS,
    MOEA_LOCAL_GOAL_REGRESSION_WEIGHT,
    MOEA_LOW_PROGRESS_EFFICIENCY_PENALTY,
    MOEA_LOW_PROGRESS_THRESHOLD,
    MOEA_NEAR_GOAL_DISTANCE,
    MOEA_NO_PROGRESS_EFFICIENCY_WEIGHT,
    MOEA_OBJECTIVE_DIRECTIONS,
    MOEA_OBJECTIVE_NAMES,
    MOEA_RANDOM_ACTION_EFFICIENCY_WEIGHT,
    MOEA_STATIONARY_EFFICIENCY_WEIGHT,
    MOEA_TINY_REGION_EFFICIENCY_PENALTY,
    MOEA_TINY_REGION_UNIQUE_POSITIONS,
    NO_PROGRESS_STEP_WEIGHT,
    PARETO_DIAGNOSTIC_COMPACT_KEYS,
    PARETO_DIAGNOSTIC_JSON_KEYS,
    PARETO_SUMMARY_JSON_KEYS,
    PATH_COST_WEIGHT,
    RANDOM_ACTION_WEIGHT,
    REPEATED_ACTION_WEIGHT,
    REPEATED_POSITION_WEIGHT,
    REVISIT_RATIO_WEIGHT,
    SIMULATION_RESULT_ROW_KEYS,
    STATIONARY_STEP_WEIGHT,
    TIME_TAKEN_WEIGHT,
    evaluation_summary,
    objective_vector_to_dict,
)


def safe_name(value: str) -> str:
    allowed = []
    for character in str(value).lower().replace(' ', '_'):
        allowed.append(character if character.isalnum() or character in {'-', '_'} else '_')
    return ''.join(allowed).strip('_') or 'run'


def to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


ARTIFACT_JSON_BLANK = None


ARTIFACT_CSV_BLANK = ''


ARTIFACT_BLANK = ARTIFACT_JSON_BLANK


ARTIFACT_EVALUATION_ROW_KEYS = (
    'map',
    *SIMULATION_RESULT_ROW_KEYS,
    'fitness',
    *MOEA_OBJECTIVE_NAMES,
    *EVALUATION_DIAGNOSTIC_SUMMARY_KEYS,
    'path_length',
    'behavior_label',
)


ARTIFACT_SUMMARY_KEYS = (
    'maps',
    'success_rate',
    *(f'mean_{key}' for key in EVALUATION_SUMMARY_METRIC_KEYS),
    *(f'mean_{key}' for key in EVALUATION_DIAGNOSTIC_SUMMARY_KEYS),
    'degenerate_map_rate',
    'valid_navigation',
    'validity_reason',
    'success_gate',
    'partial_success_gate',
    'behavior_label_counts',
    'curriculum_ready_map_count',
    'curriculum_ready_map_rate',
    'curriculum_unready_map_count',
    'curriculum_unready_maps',
)


ARTIFACT_HISTORY_KEYS = (
    'generation',
    'best_fitness',
    'average_fitness',
    'active_training_maps',
    'evaluated_maps',
    'controller_evaluations',
    'map_evaluations',
    'pareto_front_size',
    'curriculum_graduated',
    'next_active_training_maps',
    'curriculum_graduation_ready',
    'curriculum_graduation_streak',
    'curriculum_generations_at_level',
    *(f'best_{name}' for name in MOEA_OBJECTIVE_NAMES),
    *(f'mean_{name}' for name in MOEA_OBJECTIVE_NAMES),
    'valid_controller_count',
    'valid_controller_rate',
    'min_constraint_violation',
    'mean_constraint_violation',
    *(f'mean_{key}' for key in CONSTRAINT_HISTORY_MEAN_KEYS),
    *(f'best_curriculum_{spec[0]}' for spec in CURRICULUM_HISTORY_SUMMARY_FIELD_SPECS),
    *(f'best_curriculum_{spec[0]}' for spec in CURRICULUM_HISTORY_CONSTRAINT_FIELD_SPECS),
)


ARTIFACT_REGIME_KEYS = (
    'algorithm',
    'training_regime',
    'map_evaluation',
    'controller',
    'policy_variant',
    'sensor_variant',
    'objectives',
    'objective_directions',
)


ARTIFACT_PARAMETER_KEYS = (
    'experiment_seed',
    'population_size',
    'generations',
    'tournament_size',
    'mutation_rate',
    'crossover_rate',
    'curriculum_start_maps',
    'curriculum_add_every',
    'curriculum_add_maps',
    'sample_maps_per_generation',
    'curriculum_graduation_success_rate',
    'curriculum_graduation_progress_fraction',
    'curriculum_graduation_max_degenerate_rate',
    'curriculum_graduation_patience',
    'curriculum_min_post_graduation_generations',
    'curriculum_graduation_max_missed_local_goal_opportunities',
    'parallel_evaluation',
    'evaluation_workers',
    'evaluation_chunk_size',
    'native_threads_per_worker',
    'epsilon_max',
    'training_maps',
    'test_maps',
    'estimated_controller_evaluations_per_generation',
    'estimated_training_map_evaluations',
)


ARTIFACT_METADATA_KEYS = (
    'run_id',
    'created_at',
    'run_name',
    'algorithm_family',
    'regime',
    'parameters',
    'model',
    'training_summary',
    'test_summary',
    'final_training_fitness',
    'best_controller_role',
    'best_controller_objectives',
    'pareto_front_size',
    'valid_pareto_controllers',
    'representative_roles',
    'pareto_indices',
    'final_population_size',
    'artifacts',
)


ARTIFACT_COMMON_FILES = {
    'metadata': 'metadata.json', 'regime': 'regime.json', 'parameters': 'parameters.json',
    'training_summary': 'training_summary.json', 'test_summary': 'test_summary.json',
    'history': 'history.csv', 'history_json': 'history.json',
    'training_results': 'training_results.csv', 'training_results_json': 'training_results.json',
    'test_results': 'test_results.csv', 'test_results_json': 'test_results.json',
    'best_controller_numpy': 'best_controller.npy', 'best_controller_json': 'best_controller.json',
}


ARTIFACT_MOEA_FILES = {
    'best_controller_objectives': 'best_controller_objectives.json',
    'objective_vectors_numpy': 'objective_vectors.npy', 'objective_vectors_json': 'objective_vectors.json',
    'pareto_objectives_numpy': 'pareto_objectives.npy', 'pareto_objectives_json': 'pareto_objectives.json',
    'pareto_indices': 'pareto_indices.json', 'pareto_summary': 'pareto_summary.csv',
    'pareto_summary_json': 'pareto_summary.json', 'pareto_diagnostics': 'pareto_diagnostics.json',
    'representatives_summary': 'representatives_summary.csv',
    'representatives_summary_json': 'representatives_summary.json',
    'representatives_diagnostics': 'representatives_diagnostics.json',
}


def _ordered_keys(rows: List[Dict[str, object]], preferred=()) -> List[str]:
    keys = []
    seen = set()
    for key in preferred:
        if key not in seen:
            keys.append(key)
            seen.add(key)
    for row in rows:
        for key in row.keys():
            if key not in seen:
                keys.append(key)
                seen.add(key)
    return keys


def _normalise_mapping(row: Dict[str, object], keys, missing=ARTIFACT_JSON_BLANK) -> Dict[str, object]:
    columns = _ordered_keys([row], preferred=keys)
    return {key: row.get(key, missing) for key in columns}


def _normalise_rows(rows: List[Dict[str, object]], keys=(), missing=ARTIFACT_JSON_BLANK) -> List[Dict[str, object]]:
    columns = _ordered_keys(rows, preferred=keys)
    return [_normalise_mapping(row, columns, missing=missing) for row in rows]


def _csv_cell(value):
    if value is None:
        return ARTIFACT_CSV_BLANK
    value = to_jsonable(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return value


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(value), indent=2), encoding='utf-8')


def write_rows_json(path: Path, rows: List[Dict[str, object]], columns=()):
    write_json(path, _normalise_rows(rows, keys=columns))


def write_rows_csv(path: Path, rows: List[Dict[str, object]], columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = _ordered_keys(rows, preferred=columns or ())
    if not rows:
        if not columns:
            path.write_text('', encoding='utf-8')
            return
        with path.open('w', newline='', encoding='utf-8') as handle:
            csv.DictWriter(handle, fieldnames=columns).writeheader()
        return

    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_cell(row.get(column, ARTIFACT_CSV_BLANK)) for column in columns})


def _artifact_manifest(include_moea: bool) -> Dict[str, object]:
    artifacts = dict(ARTIFACT_COMMON_FILES)
    for key, path in ARTIFACT_MOEA_FILES.items():
        artifacts[key] = path if include_moea else ARTIFACT_BLANK
    return artifacts


def _write_training_test_artifacts(
    directory: Path,
    training_results: List[Dict[str, object]],
    test_results: List[Dict[str, object]],
) -> None:
    write_rows_json(directory / 'training_results.json', training_results, columns=ARTIFACT_EVALUATION_ROW_KEYS)
    write_rows_json(directory / 'test_results.json', test_results, columns=ARTIFACT_EVALUATION_ROW_KEYS)
    write_rows_csv(directory / 'training_results.csv', training_results, columns=ARTIFACT_EVALUATION_ROW_KEYS)
    write_rows_csv(directory / 'test_results.csv', test_results, columns=ARTIFACT_EVALUATION_ROW_KEYS)


def _write_common_run_artifacts(
    run_dir: Path,
    metadata: Dict[str, object],
    history_rows: List[Dict[str, object]],
    training_results: List[Dict[str, object]],
    test_results: List[Dict[str, object]],
    best_controller: np.ndarray,
) -> None:
    write_json(run_dir / 'metadata.json', metadata)
    write_json(run_dir / 'regime.json', metadata['regime'])
    write_json(run_dir / 'parameters.json', metadata['parameters'])
    write_json(run_dir / 'training_summary.json', metadata['training_summary'])
    write_json(run_dir / 'test_summary.json', metadata['test_summary'])
    write_rows_json(run_dir / 'history.json', history_rows, columns=ARTIFACT_HISTORY_KEYS)
    _write_training_test_artifacts(run_dir, training_results, test_results)
    write_json(run_dir / 'best_controller.json', best_controller)
    np.save(run_dir / 'best_controller.npy', best_controller)
    write_rows_csv(run_dir / 'history.csv', history_rows, columns=ARTIFACT_HISTORY_KEYS)


def _fitness_weight_metadata() -> Dict[str, float]:
    return {
        'path_cost': PATH_COST_WEIGHT,
        'time_taken': TIME_TAKEN_WEIGHT,
        'closest_progress': CLOSEST_PROGRESS_WEIGHT,
        'exploration': EXPLORATION_WEIGHT,
        'repeated_position': REPEATED_POSITION_WEIGHT,
        'repeated_action': REPEATED_ACTION_WEIGHT,
        'backtrack_step': BACKTRACK_STEP_WEIGHT,
        'random_action': RANDOM_ACTION_WEIGHT,
        'epsilon_policy': EPSILON_POLICY_WEIGHT,
        'stationary_step': STATIONARY_STEP_WEIGHT,
        'no_progress_step': NO_PROGRESS_STEP_WEIGHT,
        'revisit_ratio': REVISIT_RATIO_WEIGHT,
        'energy': ENERGY_WEIGHT,
        'hardware_complexity': HARDWARE_COMPLEXITY_WEIGHT,
        'battery_depletion': BATTERY_DEPLETION_PENALTY,
    }


def _moea_metadata(enabled: bool) -> Dict[str, object]:
    if not enabled:
        return {
            'objectives': ARTIFACT_BLANK,
            'objective_directions': ARTIFACT_BLANK,
            'validity_thresholds': ARTIFACT_BLANK,
            'constraint_selection': ARTIFACT_BLANK,
            'moea_complexity_objective': ARTIFACT_BLANK,
            'moea_efficiency_penalties': ARTIFACT_BLANK,
            'moea_diagnostic_thresholds': ARTIFACT_BLANK,
            'curriculum_graduation_defaults': ARTIFACT_BLANK,
        }

    return {
        'objectives': list(MOEA_OBJECTIVE_NAMES),
        'objective_directions': {
            name: 'maximise' if direction > 0 else 'minimise'
            for name, direction in zip(MOEA_OBJECTIVE_NAMES, MOEA_OBJECTIVE_DIRECTIONS)
        },
        'validity_thresholds': {
            'min_success_rate': MIN_VALID_SUCCESS_RATE,
            'min_partial_success_rate': MIN_VALID_PARTIAL_SUCCESS_RATE,
            'min_closest_progress_fraction': MIN_VALID_CLOSEST_PROGRESS_FRACTION,
            'min_strong_progress_fraction': MIN_VALID_STRONG_PROGRESS_FRACTION,
            'max_partial_missed_local_goal_opportunities': (
                MAX_VALID_PARTIAL_MISSED_LOCAL_GOAL_OPPORTUNITIES
            ),
            'max_loop_score': MAX_VALID_LOOP_SCORE,
            'max_stationary_rate': MAX_VALID_STATIONARY_RATE,
            'max_degenerate_map_rate': MAX_VALID_DEGENERATE_MAP_RATE,
            'max_collision_rate': MAX_VALID_COLLISION_RATE,
            'max_backtrack_rate': MAX_VALID_BACKTRACK_RATE,
        },
        'constraint_selection': {
            'enabled': True,
            'navigation_violation_weight': 2.0,
        },
        'moea_complexity_objective': {
            'free_hardware_budget': MOEA_COMPLEXITY_FREE_HARDWARE_BUDGET,
            'cost_after_free_budget': True,
        },
        'moea_efficiency_penalties': {
            'stationary_step': MOEA_STATIONARY_EFFICIENCY_WEIGHT,
            'no_progress_step': MOEA_NO_PROGRESS_EFFICIENCY_WEIGHT,
            'backtrack_step': MOEA_BACKTRACK_EFFICIENCY_WEIGHT,
            'low_progress_penalty': MOEA_LOW_PROGRESS_EFFICIENCY_PENALTY,
            'low_progress_threshold': MOEA_LOW_PROGRESS_THRESHOLD,
            'tiny_region_penalty': MOEA_TINY_REGION_EFFICIENCY_PENALTY,
            'tiny_region_unique_positions': MOEA_TINY_REGION_UNIQUE_POSITIONS,
            'random_action': MOEA_RANDOM_ACTION_EFFICIENCY_WEIGHT,
            'epsilon_policy': MOEA_EPSILON_POLICY_EFFICIENCY_WEIGHT,
            'local_goal_radius': MOEA_LOCAL_GOAL_RADIUS,
            'missed_local_goal': MOEA_LOCAL_GOAL_MISSED_WEIGHT,
            'missed_local_goal_exponential_base': MOEA_LOCAL_GOAL_MISSED_EXP_BASE,
            'local_goal_regression': MOEA_LOCAL_GOAL_REGRESSION_WEIGHT,
            'local_goal_exit': MOEA_LOCAL_GOAL_EXIT_WEIGHT,
            'local_goal_idle': MOEA_LOCAL_GOAL_IDLE_WEIGHT,
        },
        'moea_diagnostic_thresholds': {
            'near_goal_distance': MOEA_NEAR_GOAL_DISTANCE,
        },
        'curriculum_graduation_defaults': {
            'success_rate': MOEA_CURRICULUM_GRADUATION_SUCCESS_RATE,
            'progress_fraction': MOEA_CURRICULUM_GRADUATION_PROGRESS_FRACTION,
            'max_degenerate_map_rate': MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE,
            'patience': MOEA_CURRICULUM_GRADUATION_PATIENCE,
            'min_post_graduation_generations': MOEA_CURRICULUM_MIN_POST_GRADUATION_GENERATIONS,
            'max_missed_local_goal_opportunities': (
                MOEA_CURRICULUM_GRADUATION_MAX_MISSED_LOCAL_GOAL_OPPORTUNITIES
            ),
            'per_map_progress_fraction': MOEA_CURRICULUM_PER_MAP_PROGRESS_FRACTION,
            'per_map_final_progress_fraction': MOEA_CURRICULUM_PER_MAP_FINAL_PROGRESS_FRACTION,
            'per_map_max_loop_score': MOEA_CURRICULUM_PER_MAP_MAX_LOOP_SCORE,
            'per_map_max_stationary_rate': MOEA_CURRICULUM_PER_MAP_MAX_STATIONARY_RATE,
            'per_map_max_collision_rate': MOEA_CURRICULUM_PER_MAP_MAX_COLLISION_RATE,
            'per_map_max_backtrack_rate': MOEA_CURRICULUM_PER_MAP_MAX_BACKTRACK_RATE,
        },
    }


def _artifact_model_metadata(include_moea: bool) -> Dict[str, object]:
    return {
        'genome_size': GENOME_SIZE,
        'num_sensor_inputs': NUM_SENSOR_INPUTS,
        'sensor_names': SENSOR_NAMES,
        'sensor_costs': SENSOR_COSTS,
        'obstacle_sensor_specs': OBSTACLE_SENSOR_SPECS,
        'goal_sensor_specs': GOAL_SENSOR_SPECS,
        'opening_sensor_specs': OPENING_SENSOR_SPECS,
        'sensor_depths': SENSOR_DEPTHS,
        'max_memory_slots': MAX_MEMORY_SLOTS,
        'memory_costs': MEMORY_COSTS,
        'epsilon_max': EPSILON_MAX,
        'num_actions': NUM_ACTIONS,
        'action_names': ACTION_NAMES,
        'movement_actions': sorted(MOVEMENT_ACTIONS),
        'diagonal_actions': sorted(DIAGONAL_ACTIONS),
        'energy_model': {
            'sensor_energy_weight': SENSOR_ENERGY_WEIGHT,
            'memory_energy_weight': MEMORY_ENERGY_WEIGHT,
            'base_energy_per_action': BASE_ENERGY_PER_ACTION,
            'movement_energy_weight': MOVEMENT_ENERGY_WEIGHT,
            'battery_capacity': BATTERY_CAPACITY,
        },
        'fitness_weights': _fitness_weight_metadata(),
        'artifact_schemas': {
            'evaluation_row_keys': list(ARTIFACT_EVALUATION_ROW_KEYS),
            'summary_keys': list(ARTIFACT_SUMMARY_KEYS),
            'history_keys': list(ARTIFACT_HISTORY_KEYS),
            'pareto_summary_keys': list(PARETO_DIAGNOSTIC_COMPACT_KEYS),
        },
        **_moea_metadata(include_moea),
    }


def _normalised_artifact_regime(regime: Dict[str, object]) -> Dict[str, object]:
    return _normalise_mapping(regime, ARTIFACT_REGIME_KEYS)


def _normalised_artifact_parameters(parameters: Dict[str, object]) -> Dict[str, object]:
    return _normalise_mapping(parameters, ARTIFACT_PARAMETER_KEYS)


def _normalised_summary(summary: Dict[str, object]) -> Dict[str, object]:
    return _normalise_mapping(summary, ARTIFACT_SUMMARY_KEYS)


def _artifact_metadata(
    run_id: str,
    run_name: str,
    regime: Dict[str, object],
    parameters: Dict[str, object],
    training_summary: Dict[str, object],
    test_summary: Dict[str, object],
    artifacts: Dict[str, object],
    algorithm_family: str,
    include_moea: bool,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    metadata = {
        'run_id': run_id,
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'run_name': run_name,
        'algorithm_family': algorithm_family,
        'regime': _normalised_artifact_regime(regime),
        'parameters': _normalised_artifact_parameters(parameters),
        'model': _artifact_model_metadata(include_moea=include_moea),
        'training_summary': _normalised_summary(training_summary),
        'test_summary': _normalised_summary(test_summary),
        'final_training_fitness': ARTIFACT_BLANK,
        'best_controller_role': ARTIFACT_BLANK,
        'best_controller_objectives': ARTIFACT_BLANK,
        'pareto_front_size': ARTIFACT_BLANK,
        'valid_pareto_controllers': ARTIFACT_BLANK,
        'representative_roles': ARTIFACT_BLANK,
        'pareto_indices': ARTIFACT_BLANK,
        'final_population_size': ARTIFACT_BLANK,
        'artifacts': artifacts,
    }
    if extra:
        metadata.update(extra)
    return _normalise_mapping(metadata, ARTIFACT_METADATA_KEYS)


def save_run_artifacts(
    run_name: str,
    regime: Dict[str, object],
    parameters: Dict[str, object],
    best_controller: np.ndarray,
    best_history: List[float],
    avg_history: List[float],
    training_results: List[Dict[str, float]],
    test_results: List[Dict[str, float]],
    curriculum_sizes: Optional[List[int]] = None,
    evaluated_map_counts: Optional[List[int]] = None,
    output_dir: str = 'Run_Results',
) -> Path:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_id = f'{timestamp}_{safe_name(run_name)}_{uuid.uuid4().hex[:8]}'
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    parameters = dict(parameters)
    population_size = int(parameters.get('population_size') or 0)
    history_rows = []
    for generation, (best_value, avg_value) in enumerate(zip(best_history, avg_history)):
        active_map_count = None
        if curriculum_sizes is not None:
            active_map_count = int(curriculum_sizes[generation])
        evaluated_map_count = None
        if evaluated_map_counts is not None:
            evaluated_map_count = int(evaluated_map_counts[generation])
        elif active_map_count is not None:
            evaluated_map_count = active_map_count
        row = {
            'generation': generation,
            'best_fitness': float(best_value),
            'average_fitness': float(avg_value),
        }
        if active_map_count is not None:
            row['active_training_maps'] = active_map_count
        if evaluated_map_count is not None:
            row['evaluated_maps'] = evaluated_map_count
            row['controller_evaluations'] = population_size
            row['map_evaluations'] = population_size * evaluated_map_count
        history_rows.append(row)

    if population_size:
        parameters.setdefault('estimated_controller_evaluations_per_generation', population_size)
    if history_rows:
        parameters.setdefault(
            'estimated_training_map_evaluations',
            int(sum(row.get('map_evaluations') or 0 for row in history_rows)),
        )

    training_summary = evaluation_summary(training_results)
    test_summary = evaluation_summary(test_results)
    metadata = _artifact_metadata(
        run_id=run_id,
        run_name=run_name,
        regime=regime,
        parameters=parameters,
        training_summary=training_summary,
        test_summary=test_summary,
        artifacts=_artifact_manifest(include_moea=False),
        algorithm_family='scalar_ga',
        include_moea=False,
        extra={
            'final_training_fitness': training_summary.get('mean_fitness', ARTIFACT_BLANK),
            'best_controller_role': 'scalar_best_fitness',
        },
    )

    _write_common_run_artifacts(run_dir, metadata, history_rows, training_results, test_results, best_controller)
    return run_dir


def compact_pareto_diagnostic_row(row: Dict[str, object]) -> Dict[str, object]:
    compact = {key: row.get(key, '') for key in PARETO_DIAGNOSTIC_COMPACT_KEYS}
    for key in PARETO_SUMMARY_JSON_KEYS:
        compact[key] = json.dumps(to_jsonable(row.get(key, {})), sort_keys=True)
    return compact


def save_moea_artifacts(run: MoeaRun, output_dir: str = 'Run_Results') -> Path:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_id = f'{timestamp}_{safe_name(run.run_name)}_{uuid.uuid4().hex[:8]}'
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    pareto_dir = run_dir / 'pareto_controllers'
    representative_dir = run_dir / 'representatives'
    pareto_dir.mkdir(parents=True, exist_ok=True)
    representative_dir.mkdir(parents=True, exist_ok=True)

    pareto_summary_rows = [compact_pareto_diagnostic_row(row) for row in run.pareto_diagnostics]
    representative_rows = [
        compact_pareto_diagnostic_row(row)
        for row in run.representatives.values()
    ]
    training_summary = evaluation_summary(run.training_results)
    test_summary = evaluation_summary(run.test_results)
    best_controller_objectives = objective_vector_to_dict(run.best_controller_objectives)
    objective_vector_rows = [
        {
            'population_index': int(index),
            **objective_vector_to_dict(objectives),
        }
        for index, objectives in enumerate(_objective_matrix(run.objective_vectors))
    ]
    pareto_objective_rows = [
        {
            'pareto_position': int(index),
            'population_index': int(run.pareto_indices[index]),
            **objective_vector_to_dict(objectives),
        }
        for index, objectives in enumerate(_objective_matrix(run.pareto_objectives))
    ]

    metadata = _artifact_metadata(
        run_id=run_id,
        run_name=run.run_name,
        regime=run.run_regime,
        parameters=run.run_parameters,
        training_summary=training_summary,
        test_summary=test_summary,
        artifacts=_artifact_manifest(include_moea=True),
        algorithm_family='nsga2_moea',
        include_moea=True,
        extra={
            'final_training_fitness': training_summary.get('mean_fitness', ARTIFACT_BLANK),
            'best_controller_role': run.best_controller_role,
            'best_controller_objectives': best_controller_objectives,
            'pareto_front_size': len(run.pareto_indices),
            'valid_pareto_controllers': int(
                sum(1 for row in run.pareto_diagnostics if row.get('training_valid_navigation', False))
            ),
            'representative_roles': list(run.representatives.keys()),
            'pareto_indices': run.pareto_indices,
            'final_population_size': len(run.population),
        },
    )

    _write_common_run_artifacts(
        run_dir,
        metadata,
        run.history,
        run.training_results,
        run.test_results,
        run.best_controller,
    )
    write_rows_json(run_dir / 'pareto_summary.json', pareto_summary_rows, columns=PARETO_DIAGNOSTIC_COMPACT_KEYS)
    write_rows_json(
        run_dir / 'representatives_summary.json',
        representative_rows,
        columns=PARETO_DIAGNOSTIC_COMPACT_KEYS,
    )
    write_rows_json(
        run_dir / 'pareto_diagnostics.json',
        run.pareto_diagnostics,
        columns=PARETO_DIAGNOSTIC_JSON_KEYS,
    )
    write_json(
        run_dir / 'representatives_diagnostics.json',
        {
            role: _normalise_mapping(row, PARETO_DIAGNOSTIC_JSON_KEYS)
            for role, row in run.representatives.items()
        },
    )
    write_json(run_dir / 'best_controller_objectives.json', best_controller_objectives)
    write_json(run_dir / 'objective_vectors.json', objective_vector_rows)
    write_json(run_dir / 'pareto_objectives.json', pareto_objective_rows)
    write_json(run_dir / 'pareto_indices.json', run.pareto_indices)
    np.save(run_dir / 'objective_vectors.npy', run.objective_vectors)
    np.save(run_dir / 'pareto_objectives.npy', run.pareto_objectives)
    write_rows_csv(run_dir / 'pareto_summary.csv', pareto_summary_rows, columns=PARETO_DIAGNOSTIC_COMPACT_KEYS)
    write_rows_csv(
        run_dir / 'representatives_summary.csv',
        representative_rows,
        columns=PARETO_DIAGNOSTIC_COMPACT_KEYS,
    )

    for index, controller in enumerate(run.pareto_controllers):
        np.save(pareto_dir / f'pareto_{index:03d}.npy', controller)

    for role, controller in run.representative_controllers.items():
        role_dir = representative_dir / safe_name(role)
        role_dir.mkdir(parents=True, exist_ok=True)
        row = run.representatives[role]
        np.save(role_dir / 'controller.npy', controller)
        write_json(role_dir / 'controller.json', controller)
        write_json(role_dir / 'diagnostics.json', _normalise_mapping(row, PARETO_DIAGNOSTIC_JSON_KEYS))
        _write_training_test_artifacts(role_dir, row['training_results'], row['test_results'])

    return run_dir
