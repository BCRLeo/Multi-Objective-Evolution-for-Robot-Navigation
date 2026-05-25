"""Fitness, MOEA objectives, diagnostics, and evaluation summaries."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .actions import MOVEMENT_ACTIONS
from .controller import MEMORY_COSTS, SENSOR_COSTS, SENSOR_DEPTHS
from .maps import GridWorld
from .simulation import simulate_controller


PATH_COST_WEIGHT = 2.0


TIME_TAKEN_WEIGHT = 0.5


CLOSEST_PROGRESS_WEIGHT = 8.0


EXPLORATION_WEIGHT = 0.75


REPEATED_POSITION_WEIGHT = 90.0


REPEATED_ACTION_WEIGHT = 1.0


BACKTRACK_STEP_WEIGHT = 8.0


RANDOM_ACTION_WEIGHT = 0.4


EPSILON_POLICY_WEIGHT = 60.0


STATIONARY_STEP_WEIGHT = 0.4


NO_PROGRESS_STEP_WEIGHT = 0.15


REVISIT_RATIO_WEIGHT = 80.0


ENERGY_WEIGHT = 0.08


HARDWARE_COMPLEXITY_WEIGHT = 1.0


BATTERY_DEPLETION_PENALTY = 250.0


MOEA_OBJECTIVE_NAMES = (
    'navigation_performance',
    'safety_cost',
    'efficiency_cost',
    'complexity_cost',
)


MOEA_OBJECTIVE_DIRECTIONS = np.array([1.0, -1.0, -1.0, -1.0], dtype=float)


MIN_VALID_SUCCESS_RATE = 0.40


MIN_VALID_PARTIAL_SUCCESS_RATE = 0.30


MIN_VALID_CLOSEST_PROGRESS_FRACTION = 0.35


MIN_VALID_STRONG_PROGRESS_FRACTION = 0.70


MAX_VALID_PARTIAL_MISSED_LOCAL_GOAL_OPPORTUNITIES = 1.50


MAX_VALID_LOOP_SCORE = 0.65


MAX_VALID_STATIONARY_RATE = 0.80


MAX_VALID_DEGENERATE_MAP_RATE = 0.50


MAX_VALID_COLLISION_RATE = 0.20


MAX_VALID_BACKTRACK_RATE = 0.35


MOEA_CURRICULUM_GRADUATION_SUCCESS_RATE = 0.60


MOEA_CURRICULUM_GRADUATION_PROGRESS_FRACTION = 0.85


MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE = 0.25


MOEA_CURRICULUM_GRADUATION_PATIENCE = 2


MOEA_CURRICULUM_MIN_POST_GRADUATION_GENERATIONS = 1


MOEA_CURRICULUM_PER_MAP_PROGRESS_FRACTION = 0.60


MOEA_CURRICULUM_PER_MAP_FINAL_PROGRESS_FRACTION = 0.20


MOEA_CURRICULUM_PER_MAP_MAX_LOOP_SCORE = 0.70


MOEA_CURRICULUM_PER_MAP_MAX_STATIONARY_RATE = 0.80


MOEA_CURRICULUM_PER_MAP_MAX_COLLISION_RATE = 0.20


MOEA_CURRICULUM_PER_MAP_MAX_BACKTRACK_RATE = 0.45


MOEA_CURRICULUM_GRADUATION_MAX_MISSED_LOCAL_GOAL_OPPORTUNITIES = 3.0


MOEA_STATIONARY_EFFICIENCY_WEIGHT = 3.0


MOEA_NO_PROGRESS_EFFICIENCY_WEIGHT = 1.5


MOEA_BACKTRACK_EFFICIENCY_WEIGHT = 2.0


MOEA_LOW_PROGRESS_EFFICIENCY_PENALTY = 400.0


MOEA_TINY_REGION_EFFICIENCY_PENALTY = 250.0


MOEA_LOW_PROGRESS_THRESHOLD = 0.35


MOEA_TINY_REGION_UNIQUE_POSITIONS = 3


MOEA_RANDOM_ACTION_EFFICIENCY_WEIGHT = 12.0


MOEA_EPSILON_POLICY_EFFICIENCY_WEIGHT = 1500.0


MOEA_COMPLEXITY_FREE_HARDWARE_BUDGET = 8.0


MOEA_NEAR_GOAL_DISTANCE = float(np.sqrt(2.0))


MOEA_LOCAL_GOAL_RADIUS = float(max(SENSOR_DEPTHS))


MOEA_LOCAL_GOAL_MISSED_WEIGHT = 10.0


MOEA_LOCAL_GOAL_MISSED_EXP_BASE = 2.0


MOEA_LOCAL_GOAL_REGRESSION_WEIGHT = 6.0


MOEA_LOCAL_GOAL_EXIT_WEIGHT = 4.0


MOEA_LOCAL_GOAL_IDLE_WEIGHT = 4.0


def score_simulation_result(
    world: GridWorld,
    result: Dict[str, object],
    progress: Optional[Dict[str, float]] = None,
) -> float:
    progress = _simulation_progress_components(world, result) if progress is None else progress

    fitness = 1000 * int(result['reached'])
    fitness += 10 * progress['final_progress']
    fitness += CLOSEST_PROGRESS_WEIGHT * progress['closest_progress']
    fitness += EXPLORATION_WEIGHT * result['unique_positions']
    fitness -= PATH_COST_WEIGHT * result['path_cost']
    fitness -= TIME_TAKEN_WEIGHT * result['time_taken']
    fitness -= 200 * result['collisions']
    fitness -= REPEATED_POSITION_WEIGHT * result['repeated']
    fitness -= REPEATED_ACTION_WEIGHT * result['repeated_action_steps']
    fitness -= BACKTRACK_STEP_WEIGHT * result['backtrack_steps']
    fitness -= RANDOM_ACTION_WEIGHT * result['random_actions']
    fitness -= EPSILON_POLICY_WEIGHT * result['epsilon']
    fitness -= STATIONARY_STEP_WEIGHT * result['stationary_steps']
    fitness -= NO_PROGRESS_STEP_WEIGHT * result['no_progress_steps']
    fitness -= REVISIT_RATIO_WEIGHT * result['revisit_ratio']
    fitness -= ENERGY_WEIGHT * result['energy_used']
    fitness -= HARDWARE_COMPLEXITY_WEIGHT * result['hardware_cost']
    if result['battery_depleted']:
        fitness -= BATTERY_DEPLETION_PENALTY
    return float(fitness)


def compute_fitness(world: GridWorld, genome: np.ndarray) -> float:
    result = simulate_controller(world, genome)
    return score_simulation_result(world, result)


def compute_multi_map_fitness(worlds: List[GridWorld], genome: np.ndarray) -> float:
    if len(worlds) == 0:
        raise ValueError('At least one map is required for fitness evaluation.')
    return float(np.mean([compute_fitness(world, genome) for world in worlds]))


def near_goal_diagnostics(world: GridWorld, result: Dict[str, object]) -> Dict[str, int]:
    path = result.get('path', [])
    if not path:
        return {
            'first_near_goal_step': -1,
            'near_goal_delay': 0,
            'near_goal_regressions': 0,
            'near_goal_exit_steps': 0,
        }

    distances = [world.distance(position, world.goal) for position in path]
    first_near_goal_step = -1
    for index, distance in enumerate(distances):
        if 0.0 < distance <= MOEA_NEAR_GOAL_DISTANCE:
            first_near_goal_step = index
            break

    if first_near_goal_step < 0:
        return {
            'first_near_goal_step': -1,
            'near_goal_delay': 0,
            'near_goal_regressions': 0,
            'near_goal_exit_steps': 0,
        }

    final_step = len(path) - 1
    expected_goal_step = first_near_goal_step + 1
    if result.get('reached', False):
        near_goal_delay = max(0, final_step - expected_goal_step)
    else:
        near_goal_delay = max(0, final_step - first_near_goal_step)

    near_goal_regressions = 0
    near_goal_exit_steps = 0
    for index in range(first_near_goal_step + 1, len(distances)):
        if distances[index] > distances[index - 1] + 1e-9:
            near_goal_regressions += 1
        if distances[index] > MOEA_NEAR_GOAL_DISTANCE + 1e-9:
            near_goal_exit_steps += 1

    return {
        'first_near_goal_step': int(first_near_goal_step),
        'near_goal_delay': int(near_goal_delay),
        'near_goal_regressions': int(near_goal_regressions),
        'near_goal_exit_steps': int(near_goal_exit_steps),
    }


def local_goal_step_distance(position: Tuple[int, int], goal: Tuple[int, int]) -> int:
    return max(abs(goal[0] - position[0]), abs(goal[1] - position[1]))


def reducing_movement_actions(world: GridWorld, position: Tuple[int, int], orientation: int) -> List[int]:
    current_distance = world.distance(position, world.goal)
    actions = []
    for action in sorted(MOVEMENT_ACTIONS):
        next_position, _, _ = world.step(position, orientation, action)
        if next_position == position:
            continue
        if world.distance(next_position, world.goal) < current_distance - 1e-9:
            actions.append(action)
    return actions


def aligning_turn_actions(world: GridWorld, position: Tuple[int, int], orientation: int) -> List[int]:
    actions = []
    for action in (1, 2):
        _, next_orientation, _ = world.step(position, orientation, action)
        if reducing_movement_actions(world, position, next_orientation):
            actions.append(action)
    return actions


def local_goal_opportunity(world: GridWorld, position: Tuple[int, int], orientation: int) -> Dict[str, object]:
    step_distance = local_goal_step_distance(position, world.goal)
    if step_distance == 0 or step_distance > MOEA_LOCAL_GOAL_RADIUS:
        return {
            'available': False,
            'reducing_actions': [],
            'aligning_turn_actions': [],
            'step_distance': step_distance,
        }

    reducing_actions = reducing_movement_actions(world, position, orientation)
    turn_actions = [] if reducing_actions else aligning_turn_actions(world, position, orientation)
    return {
        'available': bool(reducing_actions or turn_actions),
        'reducing_actions': reducing_actions,
        'aligning_turn_actions': turn_actions,
        'step_distance': step_distance,
    }


def local_goal_diagnostics(world: GridWorld, result: Dict[str, object]) -> Dict[str, int]:
    path = result.get('path', [])
    actions = result.get('actions', [])
    orientations = result.get('orientations', [])
    if len(path) < 2 or not actions or not orientations:
        return {
            'local_goal_opportunities': 0,
            'missed_local_goal_opportunities': 0,
            'local_goal_regressions': 0,
            'local_goal_exit_steps': 0,
            'local_goal_idle_steps': 0,
        }

    local_goal_opportunities = 0
    missed_local_goal_opportunities = 0
    local_goal_regressions = 0
    local_goal_exit_steps = 0
    local_goal_idle_steps = 0

    step_count = min(len(actions), len(path) - 1, len(orientations))
    for index in range(step_count):
        position = path[index]
        next_position = path[index + 1]
        orientation = orientations[index]
        action = actions[index]
        opportunity = local_goal_opportunity(world, position, orientation)
        if not opportunity['available']:
            continue

        local_goal_opportunities += 1
        current_step_distance = opportunity['step_distance']
        next_step_distance = local_goal_step_distance(next_position, world.goal)
        current_distance = world.distance(position, world.goal)
        next_distance = world.distance(next_position, world.goal)
        reducing_actions = set(opportunity['reducing_actions'])
        aligning_actions = set(opportunity['aligning_turn_actions'])

        took_reducing_move = action in reducing_actions and next_distance < current_distance - 1e-9
        took_alignment_turn = action in aligning_actions
        if not (took_reducing_move or took_alignment_turn):
            missed_local_goal_opportunities += 1
            if action in {1, 2} or next_position == position:
                local_goal_idle_steps += 1

        if next_distance > current_distance + 1e-9:
            local_goal_regressions += 1
        if current_step_distance <= MOEA_LOCAL_GOAL_RADIUS and next_step_distance > MOEA_LOCAL_GOAL_RADIUS:
            local_goal_exit_steps += 1

    return {
        'local_goal_opportunities': int(local_goal_opportunities),
        'missed_local_goal_opportunities': int(missed_local_goal_opportunities),
        'local_goal_regressions': int(local_goal_regressions),
        'local_goal_exit_steps': int(local_goal_exit_steps),
        'local_goal_idle_steps': int(local_goal_idle_steps),
    }


def local_goal_missed_opportunity_penalty(missed_opportunities: int) -> float:
    missed_count = max(0, int(missed_opportunities))
    if missed_count == 0:
        return 0.0
    return float(MOEA_LOCAL_GOAL_MISSED_WEIGHT * (MOEA_LOCAL_GOAL_MISSED_EXP_BASE ** missed_count - 1.0))


def _simulation_progress_components(world: GridWorld, result: Dict[str, object]) -> Dict[str, float]:
    final_distance = world.distance(result['path'][-1], world.goal)
    start_distance = max(float(world.d0), 1e-9)
    final_progress = world.d0 - final_distance
    closest_progress = world.d0 - result['closest_distance']
    return {
        'start_distance': float(world.d0),
        'final_distance': float(final_distance),
        'final_progress': float(final_progress),
        'closest_progress': float(closest_progress),
        'final_progress_fraction': float(max(0.0, final_progress / start_distance)),
        'closest_progress_fraction': float(max(0.0, closest_progress / start_distance)),
    }


def _simulation_goal_diagnostics(world: GridWorld, result: Dict[str, object]) -> Dict[str, int]:
    return {
        **near_goal_diagnostics(world, result),
        **local_goal_diagnostics(world, result),
    }


def simulation_objective_components(
    world: GridWorld,
    result: Dict[str, object],
    progress: Optional[Dict[str, float]] = None,
    goal_diagnostics: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    progress = _simulation_progress_components(world, result) if progress is None else progress
    local_goal = local_goal_diagnostics(world, result) if goal_diagnostics is None else goal_diagnostics
    low_progress_gap = max(0.0, MOEA_LOW_PROGRESS_THRESHOLD - progress['closest_progress_fraction'])

    navigation_performance = (
        1000 * int(result['reached'])
        + 10 * progress['final_progress']
        + CLOSEST_PROGRESS_WEIGHT * progress['closest_progress']
    )
    safety_cost = (
        200 * result['collisions']
        + REPEATED_POSITION_WEIGHT * result['repeated']
        + REPEATED_ACTION_WEIGHT * result['repeated_action_steps']
        + BACKTRACK_STEP_WEIGHT * result['backtrack_steps']
        + STATIONARY_STEP_WEIGHT * result['stationary_steps']
        + NO_PROGRESS_STEP_WEIGHT * result['no_progress_steps']
        + REVISIT_RATIO_WEIGHT * result['revisit_ratio']
    )
    efficiency_cost = (
        PATH_COST_WEIGHT * result['path_cost']
        + TIME_TAKEN_WEIGHT * result['time_taken']
        + ENERGY_WEIGHT * result['energy_used']
        + (BATTERY_DEPLETION_PENALTY if result['battery_depleted'] else 0.0)
        + MOEA_STATIONARY_EFFICIENCY_WEIGHT * result['stationary_steps']
        + MOEA_NO_PROGRESS_EFFICIENCY_WEIGHT * result['no_progress_steps']
        + MOEA_BACKTRACK_EFFICIENCY_WEIGHT * result['backtrack_steps']
        + MOEA_LOW_PROGRESS_EFFICIENCY_PENALTY * low_progress_gap
        + MOEA_RANDOM_ACTION_EFFICIENCY_WEIGHT * result.get('random_actions', 0)
        + MOEA_EPSILON_POLICY_EFFICIENCY_WEIGHT * result.get('epsilon', 0.0)
        + local_goal_missed_opportunity_penalty(local_goal['missed_local_goal_opportunities'])
        + MOEA_LOCAL_GOAL_REGRESSION_WEIGHT * local_goal['local_goal_regressions']
        + MOEA_LOCAL_GOAL_EXIT_WEIGHT * local_goal['local_goal_exit_steps']
        + MOEA_LOCAL_GOAL_IDLE_WEIGHT * local_goal['local_goal_idle_steps']
        + (
            MOEA_TINY_REGION_EFFICIENCY_PENALTY
            if result['unique_positions'] <= MOEA_TINY_REGION_UNIQUE_POSITIONS and not result['reached']
            else 0.0
        )
    )
    complexity_cost = max(0.0, result['hardware_cost'] - MOEA_COMPLEXITY_FREE_HARDWARE_BUDGET)

    return {
        'navigation_performance': float(navigation_performance),
        'safety_cost': float(safety_cost),
        'efficiency_cost': float(efficiency_cost),
        'complexity_cost': float(complexity_cost),
    }


def simulation_diagnostic_components(
    world: GridWorld,
    result: Dict[str, object],
    progress: Optional[Dict[str, float]] = None,
    goal_diagnostics: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    progress = _simulation_progress_components(world, result) if progress is None else progress
    goal_diagnostics = (
        _simulation_goal_diagnostics(world, result)
        if goal_diagnostics is None
        else goal_diagnostics
    )
    time_taken = max(1, int(result['time_taken']))
    path_length = len(result['path'])
    free_cells = max(1, world.width * world.height - len(world.obstacle_set))

    unique_position_ratio = result['unique_positions'] / max(1, path_length)
    map_coverage = result['unique_positions'] / free_cells

    repeated_position_rate = result['repeated'] / time_taken
    repeated_action_rate = result['repeated_action_steps'] / time_taken
    backtrack_rate = result['backtrack_steps'] / time_taken
    stationary_rate = result['stationary_steps'] / time_taken
    no_progress_rate = result['no_progress_steps'] / time_taken
    collision_rate = result['collisions'] / time_taken
    random_action_rate = result['random_actions'] / time_taken
    movement_cost_per_step = result['path_cost'] / time_taken

    loop_score = (
        0.35 * result['revisit_ratio']
        + 0.20 * repeated_position_rate
        + 0.20 * backtrack_rate
        + 0.15 * stationary_rate
        + 0.10 * no_progress_rate
    )

    return {
        **progress,
        'unique_position_ratio': float(unique_position_ratio),
        'map_coverage': float(map_coverage),
        'repeated_position_rate': float(repeated_position_rate),
        'repeated_action_rate': float(repeated_action_rate),
        'backtrack_rate': float(backtrack_rate),
        'stationary_rate': float(stationary_rate),
        'no_progress_rate': float(no_progress_rate),
        'collision_rate': float(collision_rate),
        'random_action_rate': float(random_action_rate),
        'movement_cost_per_step': float(movement_cost_per_step),
        'loop_score': float(loop_score),
        **goal_diagnostics,
    }


def classify_map_behavior(row: Dict[str, float]) -> str:
    labels = []
    if row.get('reached', False):
        labels.append('reached')
    if row.get('closest_progress_fraction', 0.0) < 0.10:
        labels.append('no_progress')
    elif row.get('closest_progress_fraction', 0.0) < 0.35:
        labels.append('weak_progress')
    if row.get('unique_positions', 0) <= 3 or row.get('map_coverage', 1.0) < 0.04:
        labels.append('tiny_region')
    if row.get('stationary_rate', 0.0) >= 0.80:
        labels.append('mostly_stationary')
    if row.get('backtrack_rate', 0.0) >= 0.45:
        labels.append('gap_backtracking')
    if row.get('revisit_ratio', 0.0) >= 0.85 or row.get('loop_score', 0.0) >= 0.70:
        labels.append('looping')
    if row.get('collision_rate', 0.0) >= 0.10:
        labels.append('collision_prone')
    if row.get('missed_local_goal_opportunities', 0) >= 3:
        labels.append('missed_local_goal')
    if row.get('battery_depleted', False):
        labels.append('battery_depleted')
    return ','.join(labels) if labels else 'exploratory_failure'


def objective_dict_to_vector(objectives: Dict[str, float]) -> np.ndarray:
    return np.array([objectives[name] for name in MOEA_OBJECTIVE_NAMES], dtype=float)


def objective_vector_to_dict(objectives: np.ndarray) -> Dict[str, float]:
    objective_array = np.asarray(objectives, dtype=float)
    if objective_array.shape != (len(MOEA_OBJECTIVE_NAMES),):
        raise ValueError(f'Expected {len(MOEA_OBJECTIVE_NAMES)} objectives, got shape {objective_array.shape}.')
    return {
        name: float(value)
        for name, value in zip(MOEA_OBJECTIVE_NAMES, objective_array)
    }


SIMULATION_RESULT_ROW_KEYS = (
    'reached',
    'time_taken',
    'path_cost',
    'diagonal_moves',
    'collisions',
    'repeated',
    'repeated_action_steps',
    'backtrack_steps',
    'random_actions',
    'stationary_steps',
    'no_progress_steps',
    'unique_positions',
    'revisit_ratio',
    'closest_distance',
    'energy_used',
    'battery_depleted',
    'active_sensors',
    'active_memory',
    'epsilon',
    'hardware_cost',
)


EVALUATION_SUMMARY_METRIC_KEYS = (
    'fitness',
    'time_taken',
    'path_cost',
    'energy_used',
    'collisions',
    'repeated',
    'repeated_action_steps',
    'backtrack_steps',
    'random_actions',
    'stationary_steps',
    'no_progress_steps',
    'unique_positions',
    'revisit_ratio',
    'closest_distance',
    'active_sensors',
    'active_memory',
    'epsilon',
    'hardware_cost',
    *MOEA_OBJECTIVE_NAMES,
)


EVALUATION_DIAGNOSTIC_SUMMARY_KEYS = (
    'final_distance',
    'final_progress_fraction',
    'closest_progress_fraction',
    'unique_position_ratio',
    'map_coverage',
    'repeated_position_rate',
    'repeated_action_rate',
    'backtrack_rate',
    'stationary_rate',
    'no_progress_rate',
    'collision_rate',
    'random_action_rate',
    'movement_cost_per_step',
    'loop_score',
    'near_goal_delay',
    'near_goal_regressions',
    'near_goal_exit_steps',
    'local_goal_opportunities',
    'missed_local_goal_opportunities',
    'local_goal_regressions',
    'local_goal_exit_steps',
    'local_goal_idle_steps',
)


BEHAVIOR_SUMMARY_MEAN_KEYS = (
    'closest_progress_fraction',
    'final_progress_fraction',
    'loop_score',
    'backtrack_rate',
    'stationary_rate',
    'collision_rate',
    'near_goal_delay',
    'missed_local_goal_opportunities',
    'local_goal_opportunities',
    'unique_position_ratio',
    'map_coverage',
)


PARETO_SUMMARY_FIELD_SPECS = (
    ('success_rate', 'success_rate', float, 0.0),
    ('mean_fitness', 'mean_fitness', float, 0.0),
    ('mean_active_sensors', 'mean_active_sensors', float, 0.0),
    ('mean_active_memory', 'mean_active_memory', float, 0.0),
    ('mean_hardware_cost', 'mean_hardware_cost', float, 0.0),
    ('mean_closest_progress_fraction', 'mean_closest_progress_fraction', float, 0.0),
    ('mean_final_progress_fraction', 'mean_final_progress_fraction', float, 0.0),
    ('mean_loop_score', 'mean_loop_score', float, 0.0),
    ('mean_collision_rate', 'mean_collision_rate', float, 0.0),
    ('mean_backtrack_rate', 'mean_backtrack_rate', float, 0.0),
    ('mean_stationary_rate', 'mean_stationary_rate', float, 0.0),
    ('mean_near_goal_delay', 'mean_near_goal_delay', float, 0.0),
    ('mean_near_goal_regressions', 'mean_near_goal_regressions', float, 0.0),
    ('mean_near_goal_exit_steps', 'mean_near_goal_exit_steps', float, 0.0),
    ('mean_local_goal_opportunities', 'mean_local_goal_opportunities', float, 0.0),
    ('mean_missed_local_goal_opportunities', 'mean_missed_local_goal_opportunities', float, 0.0),
    ('mean_local_goal_regressions', 'mean_local_goal_regressions', float, 0.0),
    ('mean_local_goal_exit_steps', 'mean_local_goal_exit_steps', float, 0.0),
    ('mean_local_goal_idle_steps', 'mean_local_goal_idle_steps', float, 0.0),
    ('degenerate_map_rate', 'degenerate_map_rate', float, 0.0),
    ('valid_navigation', 'valid_navigation', bool, False),
    ('validity_reason', 'validity_reason', str, 'unknown'),
    ('behavior_label_counts', 'behavior_label_counts', dict, {}),
)


PARETO_SUMMARY_JSON_KEYS = (
    'training_behavior_label_counts',
    'test_behavior_label_counts',
)


PARETO_DIAGNOSTIC_COMPACT_KEYS = (
    'pareto_position',
    'population_index',
    'representative_role',
    'representative_selection_pool',
    *MOEA_OBJECTIVE_NAMES,
    'balanced_score',
    *(
        f'{prefix}_{spec[0]}'
        for prefix in ('training', 'test')
        for spec in PARETO_SUMMARY_FIELD_SPECS
        if spec[0] != 'behavior_label_counts'
    ),
)


PARETO_DIAGNOSTIC_JSON_KEYS = (
    *PARETO_DIAGNOSTIC_COMPACT_KEYS,
    *PARETO_SUMMARY_JSON_KEYS,
    'training_results',
    'test_results',
    'training_summary',
    'test_summary',
)


CURRICULUM_HISTORY_SUMMARY_FIELD_SPECS = (
    ('success_rate', 'success_rate', float, 0.0),
    ('progress_fraction', 'mean_closest_progress_fraction', float, 0.0),
    ('final_progress_fraction', 'mean_final_progress_fraction', float, 0.0),
    ('degenerate_map_rate', 'degenerate_map_rate', float, 1.0),
    ('loop_score', 'mean_loop_score', float, 0.0),
    ('stationary_rate', 'mean_stationary_rate', float, 0.0),
    ('collision_rate', 'mean_collision_rate', float, 0.0),
    ('backtrack_rate', 'mean_backtrack_rate', float, 0.0),
    ('near_goal_delay', 'mean_near_goal_delay', float, 0.0),
    ('near_goal_regressions', 'mean_near_goal_regressions', float, 0.0),
    ('near_goal_exit_steps', 'mean_near_goal_exit_steps', float, 0.0),
    ('local_goal_opportunities', 'mean_local_goal_opportunities', float, 0.0),
    ('missed_local_goal_opportunities', 'mean_missed_local_goal_opportunities', float, 0.0),
    ('local_goal_regressions', 'mean_local_goal_regressions', float, 0.0),
    ('local_goal_exit_steps', 'mean_local_goal_exit_steps', float, 0.0),
    ('local_goal_idle_steps', 'mean_local_goal_idle_steps', float, 0.0),
    ('ready_map_rate', 'curriculum_ready_map_rate', float, 0.0),
    ('unready_map_count', 'curriculum_unready_map_count', int, 0),
)


CURRICULUM_HISTORY_CONSTRAINT_FIELD_SPECS = (
    ('constraint_violation', 'constraint_violation', float, np.inf),
    ('navigation_violation', 'navigation_violation', float, np.inf),
)


CONSTRAINT_HISTORY_MEAN_KEYS = (
    'navigation_violation',
    'collision_violation',
    'backtrack_violation',
)


def _prefixed_fields(prefix: str, source: Dict[str, object], specs) -> Dict[str, object]:
    return {
        f'{prefix}_{suffix}': converter(source.get(source_key, default))
        for suffix, source_key, converter, default in specs
    }


def simulation_evaluation_row(map_name: str, world: GridWorld, result: Dict[str, object]) -> Dict[str, object]:
    progress = _simulation_progress_components(world, result)
    goal_diagnostics = _simulation_goal_diagnostics(world, result)
    objectives = simulation_objective_components(
        world,
        result,
        progress=progress,
        goal_diagnostics=goal_diagnostics,
    )
    diagnostics = simulation_diagnostic_components(
        world,
        result,
        progress=progress,
        goal_diagnostics=goal_diagnostics,
    )
    row = {
        'map': map_name,
        **{key: result[key] for key in SIMULATION_RESULT_ROW_KEYS},
        'fitness': score_simulation_result(world, result, progress=progress),
        **objectives,
        **diagnostics,
        'path_length': len(result['path']),
    }
    row['behavior_label'] = classify_map_behavior(row)
    return row


def evaluate_genome_on_worlds(worlds: List[GridWorld], genome: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
    if len(worlds) == 0:
        raise ValueError('At least one map is required for objective evaluation.')
    rows = []
    objective_vectors = []
    for index, world in enumerate(worlds):
        result = simulate_controller(world, genome)
        row = simulation_evaluation_row(f'evaluation_map_{index}', world, result)
        rows.append(row)
        objective_vectors.append(objective_dict_to_vector(row))
    return np.mean(objective_vectors, axis=0), evaluation_summary(rows)


def evaluate_controller_on_maps(maps: Dict[str, GridWorld], genome: np.ndarray) -> List[Dict[str, float]]:
    results = []
    for name, world in maps.items():
        result = simulate_controller(world, genome)
        results.append(simulation_evaluation_row(name, world, result))
    return results


def mean_metric(results: List[Dict[str, float]], key: str, default: float = 0.0) -> float:
    return float(np.mean([float(row.get(key, default)) for row in results]))


def mean_metrics(results: List[Dict[str, float]], keys, default: float = 0.0) -> Dict[str, float]:
    return {
        key: mean_metric(results, key, default=default)
        for key in keys
    }


def behavior_label_counts(results: List[Dict[str, float]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in results:
        label_text = str(row.get('behavior_label', 'unlabeled'))
        for label in label_text.split(','):
            label = label.strip() or 'unlabeled'
            counts[label] = counts.get(label, 0) + 1
    return counts


def curriculum_map_ready(
    row: Dict[str, float],
    min_progress_fraction: float = MOEA_CURRICULUM_PER_MAP_PROGRESS_FRACTION,
    min_final_progress_fraction: float = MOEA_CURRICULUM_PER_MAP_FINAL_PROGRESS_FRACTION,
    max_loop_score: float = MOEA_CURRICULUM_PER_MAP_MAX_LOOP_SCORE,
    max_stationary_rate: float = MOEA_CURRICULUM_PER_MAP_MAX_STATIONARY_RATE,
    max_collision_rate: float = MOEA_CURRICULUM_PER_MAP_MAX_COLLISION_RATE,
    max_backtrack_rate: float = MOEA_CURRICULUM_PER_MAP_MAX_BACKTRACK_RATE,
) -> bool:
    reached = bool(row.get('reached', False))
    closest_progress = float(row.get('closest_progress_fraction', 0.0))
    final_progress = float(row.get('final_progress_fraction', 0.0))
    progress_gate = reached or (
        closest_progress >= min_progress_fraction
        and final_progress >= min_final_progress_fraction
    )

    return bool(
        progress_gate
        and float(row.get('loop_score', np.inf)) <= max_loop_score
        and float(row.get('stationary_rate', np.inf)) <= max_stationary_rate
        and float(row.get('collision_rate', np.inf)) <= max_collision_rate
        and float(row.get('backtrack_rate', np.inf)) <= max_backtrack_rate
        and not bool(row.get('battery_depleted', False))
    )


def curriculum_map_readiness(results: List[Dict[str, float]]) -> Dict[str, object]:
    if not results:
        return {
            'curriculum_ready_map_count': 0,
            'curriculum_ready_map_rate': 0.0,
            'curriculum_unready_map_count': 0,
            'curriculum_unready_maps': [],
        }

    ready_flags = [curriculum_map_ready(row) for row in results]
    unready_maps = [
        str(row.get('map', f'evaluation_map_{index}'))
        for index, (row, ready) in enumerate(zip(results, ready_flags))
        if not ready
    ]
    return {
        'curriculum_ready_map_count': int(sum(ready_flags)),
        'curriculum_ready_map_rate': float(np.mean(ready_flags)),
        'curriculum_unready_map_count': int(len(unready_maps)),
        'curriculum_unready_maps': unready_maps,
    }


def controller_behavior_summary(
    results: List[Dict[str, float]],
    min_success_rate: float = MIN_VALID_SUCCESS_RATE,
    min_partial_success_rate: float = MIN_VALID_PARTIAL_SUCCESS_RATE,
    min_closest_progress_fraction: float = MIN_VALID_CLOSEST_PROGRESS_FRACTION,
    min_strong_progress_fraction: float = MIN_VALID_STRONG_PROGRESS_FRACTION,
    max_loop_score: float = MAX_VALID_LOOP_SCORE,
    max_stationary_rate: float = MAX_VALID_STATIONARY_RATE,
    max_degenerate_map_rate: float = MAX_VALID_DEGENERATE_MAP_RATE,
    max_collision_rate: float = MAX_VALID_COLLISION_RATE,
    max_backtrack_rate: float = MAX_VALID_BACKTRACK_RATE,
    max_partial_missed_local_goal_opportunities: float = MAX_VALID_PARTIAL_MISSED_LOCAL_GOAL_OPPORTUNITIES,
    behavior_means: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    if not results:
        return {}

    success_rate = float(np.mean([row.get('reached', False) for row in results]))
    if behavior_means is None:
        behavior_means = mean_metrics(results, BEHAVIOR_SUMMARY_MEAN_KEYS)
    else:
        behavior_means = {
            key: (
                float(behavior_means[key])
                if key in behavior_means
                else mean_metric(results, key)
            )
            for key in BEHAVIOR_SUMMARY_MEAN_KEYS
        }

    label_counts = behavior_label_counts(results)
    degenerate_labels = {
        'no_progress',
        'weak_progress',
        'tiny_region',
        'mostly_stationary',
        'gap_backtracking',
        'looping',
        'collision_prone',
        'missed_local_goal',
        'battery_depleted',
    }
    degenerate_maps = 0
    for row in results:
        labels = set(str(row.get('behavior_label', '')).split(','))
        if labels.intersection(degenerate_labels) and not row.get('reached', False):
            degenerate_maps += 1

    success_gate = success_rate >= min_success_rate
    partial_success_gate = (
        success_rate >= min_partial_success_rate
        and behavior_means['closest_progress_fraction'] >= min_strong_progress_fraction
        and behavior_means['missed_local_goal_opportunities'] <= max_partial_missed_local_goal_opportunities
    )
    navigation_gate = success_gate or partial_success_gate
    loop_gate = behavior_means['loop_score'] <= max_loop_score
    stationary_gate = behavior_means['stationary_rate'] <= max_stationary_rate
    collision_gate = behavior_means['collision_rate'] <= max_collision_rate
    backtrack_gate = behavior_means['backtrack_rate'] <= max_backtrack_rate
    degenerate_map_rate = float(degenerate_maps / len(results))
    degenerate_gate = degenerate_map_rate <= max_degenerate_map_rate
    valid_navigation = bool(
        navigation_gate
        and loop_gate
        and stationary_gate
        and collision_gate
        and backtrack_gate
        and degenerate_gate
    )

    failure_reasons = []
    if not navigation_gate:
        failure_reasons.append('insufficient_success_or_direct_progress')
    if not loop_gate:
        failure_reasons.append('looping_or_revisiting')
    if not stationary_gate:
        failure_reasons.append('mostly_stationary')
    if not collision_gate:
        failure_reasons.append('collision_prone')
    if not backtrack_gate:
        failure_reasons.append('excessive_backtracking')
    if not degenerate_gate:
        failure_reasons.append('too_many_degenerate_maps')

    return {
        'maps': len(results),
        'success_rate': success_rate,
        **{f'mean_{key}': value for key, value in behavior_means.items()},
        'degenerate_map_rate': degenerate_map_rate,
        'valid_navigation': valid_navigation,
        'validity_reason': 'valid' if valid_navigation else ','.join(failure_reasons),
        'success_gate': bool(success_gate),
        'partial_success_gate': bool(partial_success_gate),
        'behavior_label_counts': label_counts,
    }


def evaluation_summary(results: List[Dict[str, float]]) -> Dict[str, float]:
    if not results:
        return {}

    metric_means = mean_metrics(results, EVALUATION_SUMMARY_METRIC_KEYS)
    diagnostic_keys = [
        key for key in EVALUATION_DIAGNOSTIC_SUMMARY_KEYS
        if key in results[0]
    ]
    diagnostic_means = mean_metrics(results, diagnostic_keys)
    summary = {
        'maps': len(results),
        'success_rate': float(np.mean([row['reached'] for row in results])),
        **{f'mean_{key}': value for key, value in metric_means.items()},
        **{f'mean_{key}': value for key, value in diagnostic_means.items()},
    }
    behavior_summary = controller_behavior_summary(
        results,
        behavior_means={
            key: diagnostic_means[key]
            for key in BEHAVIOR_SUMMARY_MEAN_KEYS
            if key in diagnostic_means
        },
    )
    for key, value in behavior_summary.items():
        if key not in {'maps', 'success_rate'}:
            summary[key] = value
    summary.update(curriculum_map_readiness(results))
    return summary
