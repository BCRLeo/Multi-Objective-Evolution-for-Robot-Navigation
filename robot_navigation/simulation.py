"""Controller sensing and grid-world simulation."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import numpy as np

from .actions import DIAGONAL_ACTIONS, MOVEMENT_ACTIONS
from .controller import (
    BASE_ENERGY_PER_ACTION,
    BATTERY_CAPACITY,
    DIRECTION_OFFSETS_8,
    MAX_MEMORY_SLOTS,
    MEMORY_ENERGY_WEIGHT,
    MOVEMENT_ENERGY_WEIGHT,
    OBSTACLE_SENSOR_SPECS,
    SENSOR_ENERGY_WEIGHT,
    controller_step,
    decode_controller,
)
from .maps import GridWorld


def direction_index(orientation: int, relative_direction: int) -> int:
    return (orientation * 2 + relative_direction) % 8


def blocked_within_depth(world: GridWorld, position: Tuple[int, int], direction: int, depth: int) -> float:
    dx, dy = DIRECTION_OFFSETS_8[direction]
    for distance in range(1, depth + 1):
        test_pos = (position[0] + dx * distance, position[1] + dy * distance)
        if not world.is_free(test_pos):
            return 1.0
    return 0.0


def relative_goal_features(world: GridWorld, position: Tuple[int, int], orientation: int) -> Tuple[float, float, float]:
    goal_dx = world.goal[0] - position[0]
    goal_dy = world.goal[1] - position[1]
    norm = max(math.hypot(world.width, world.height), 1.0)

    forward_dx, forward_dy = DIRECTION_OFFSETS_8[orientation * 2]
    right_dx, right_dy = DIRECTION_OFFSETS_8[(orientation * 2 + 2) % 8]

    goal_forward = (goal_dx * forward_dx + goal_dy * forward_dy) / norm
    goal_right = (goal_dx * right_dx + goal_dy * right_dy) / norm
    goal_distance = world.distance(position, world.goal) / norm
    return goal_forward, goal_right, goal_distance


def opening_features(obstacle_values: List[float]) -> List[float]:
    front_blocked_depth_1 = obstacle_values[0]
    front_blocked_depth_2 = obstacle_values[1]
    front_right_blocked_depth_1 = obstacle_values[2]
    right_blocked_depth_1 = obstacle_values[4]
    front_left_blocked_depth_1 = obstacle_values[6]
    left_blocked_depth_1 = obstacle_values[8]

    front_clear_depth_1 = 1.0 - front_blocked_depth_1
    front_clear_depth_2 = 1.0 - front_blocked_depth_2
    left_clear_depth_1 = 1.0 - left_blocked_depth_1
    right_clear_depth_1 = 1.0 - right_blocked_depth_1
    narrow_forward_passage = front_clear_depth_1 * max(
        front_left_blocked_depth_1 * front_right_blocked_depth_1,
        left_blocked_depth_1 * right_blocked_depth_1,
    )
    return [front_clear_depth_1, front_clear_depth_2, left_clear_depth_1, right_clear_depth_1, narrow_forward_passage]


def sensor_bank(world: GridWorld, position: Tuple[int, int], orientation: int) -> np.ndarray:
    obstacle_values = []
    for _, relative_direction, depth, _ in OBSTACLE_SENSOR_SPECS:
        direction = direction_index(orientation, relative_direction)
        obstacle_values.append(blocked_within_depth(world, position, direction, depth))

    values = list(obstacle_values)
    values.extend(relative_goal_features(world, position, orientation))
    values.extend(opening_features(obstacle_values))
    return np.array(values, dtype=float)


def simulate_controller(world: GridWorld, genome: np.ndarray, rng=None) -> Dict[str, object]:
    if rng is None:
        rng = random
    controller = decode_controller(genome)
    position = world.start
    orientation = 1  # start facing right
    memory = np.zeros(MAX_MEMORY_SLOTS, dtype=float)

    visited = [position]
    orientations = [orientation]
    actions = []
    collisions = 0
    repeated = 0
    repeated_action_steps = 0
    backtrack_steps = 0
    random_actions = 0
    diagonal_moves = 0
    stationary_steps = 0
    no_progress_steps = 0
    path_cost = 0.0
    energy_used = 0.0
    reached = False
    battery_depleted = False
    time_taken = 0
    closest_distance = world.distance(position, world.goal)
    previous_distance = closest_distance
    action_streak = 0

    for time_taken in range(1, world.max_steps + 1):
        sensors = sensor_bank(world, position, orientation)
        action, memory, used_random_action = controller_step(controller, sensors, memory, rng=rng)
        next_position, orientation, movement_cost = world.step(position, orientation, action)
        next_distance = world.distance(next_position, world.goal)

        step_energy = (
            BASE_ENERGY_PER_ACTION
            + MOVEMENT_ENERGY_WEIGHT * movement_cost
            + SENSOR_ENERGY_WEIGHT * controller.sensor_cost
            + MEMORY_ENERGY_WEIGHT * controller.memory_cost
        )
        energy_used += step_energy

        if next_position == position and action in MOVEMENT_ACTIONS:
            collisions += 1
        elif action in DIAGONAL_ACTIONS:
            diagonal_moves += 1
        if used_random_action:
            random_actions += 1
        if actions and action == actions[-1]:
            action_streak += 1
        else:
            action_streak = 1
        if action_streak > 2:
            repeated_action_steps += 1
        if len(visited) >= 2 and next_position == visited[-2]:
            backtrack_steps += 1
        if next_position == position:
            stationary_steps += 1
        if next_distance >= previous_distance - 1e-9:
            no_progress_steps += 1
        closest_distance = min(closest_distance, next_distance)
        previous_distance = next_distance

        path_cost += movement_cost
        position = next_position
        visited.append(position)
        orientations.append(orientation)
        actions.append(action)

        if visited.count(position) > 2:
            repeated += 1

        if position == world.goal:
            reached = True
            break

        if energy_used > BATTERY_CAPACITY:
            battery_depleted = True
            break

    return {
        'reached': reached,
        'time_taken': time_taken,
        'path_cost': path_cost,
        'diagonal_moves': diagonal_moves,
        'collisions': collisions,
        'repeated': repeated,
        'repeated_action_steps': repeated_action_steps,
        'backtrack_steps': backtrack_steps,
        'random_actions': random_actions,
        'stationary_steps': stationary_steps,
        'no_progress_steps': no_progress_steps,
        'unique_positions': len(set(visited)),
        'revisit_ratio': 1.0 - len(set(visited)) / max(1, len(visited)),
        'closest_distance': closest_distance,
        'path': visited,
        'orientations': orientations,
        'actions': actions,
        'energy_used': energy_used,
        'battery_depleted': battery_depleted,
        'sensor_cost': controller.sensor_cost,
        'memory_cost': controller.memory_cost,
        'hardware_cost': controller.hardware_cost,
        'active_sensors': controller.active_sensors,
        'active_memory': controller.active_memory,
        'epsilon': controller.epsilon,
    }
