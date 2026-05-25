"""Genome layout and recurrent controller decoding."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .actions import NUM_ACTIONS


DIRECTION_OFFSETS_8 = {
    0: (0, -1),   # north
    1: (1, -1),   # north-east
    2: (1, 0),    # east
    3: (1, 1),    # south-east
    4: (0, 1),    # south
    5: (-1, 1),   # south-west
    6: (-1, 0),   # west
    7: (-1, -1),  # north-west
}


RELATIVE_SENSOR_DIRECTIONS = [
    ('front', 0),
    ('front_right', 1),
    ('right', 2),
    ('front_left', -1),
    ('left', -2),
]


SENSOR_DEPTHS = [1, 2]


OBSTACLE_SENSOR_SPECS = [
    (f'{name}_blocked_depth_{depth}', relative_direction, depth, 1.0 if depth == 1 else 1.8)
    for name, relative_direction in RELATIVE_SENSOR_DIRECTIONS
    for depth in SENSOR_DEPTHS
]


GOAL_SENSOR_SPECS = [
    ('goal_forward_relative', 0.6),
    ('goal_right_relative', 0.6),
    ('goal_distance_normalized', 0.4),
]


OPENING_SENSOR_SPECS = [
    ('front_clear_depth_1', 0.4),
    ('front_clear_depth_2', 0.4),
    ('left_clear_depth_1', 0.4),
    ('right_clear_depth_1', 0.4),
    ('narrow_forward_passage', 0.6),
]


SENSOR_NAMES = (
    [name for name, _, _, _ in OBSTACLE_SENSOR_SPECS]
    + [name for name, _ in GOAL_SENSOR_SPECS]
    + [name for name, _ in OPENING_SENSOR_SPECS]
)


SENSOR_COSTS = np.array(
    [cost for _, _, _, cost in OBSTACLE_SENSOR_SPECS]
    + [cost for _, cost in GOAL_SENSOR_SPECS]
    + [cost for _, cost in OPENING_SENSOR_SPECS],
    dtype=float,
)


NUM_SENSOR_INPUTS = len(SENSOR_NAMES)


MAX_MEMORY_SLOTS = 4


MEMORY_COSTS = np.ones(MAX_MEMORY_SLOTS, dtype=float)


CONTROLLER_INPUTS = NUM_SENSOR_INPUTS + MAX_MEMORY_SLOTS


EPSILON_GENES = 1


EPSILON_MAX = 0.0


GENOME_SIZE = (
    NUM_SENSOR_INPUTS
    + MAX_MEMORY_SLOTS
    + MAX_MEMORY_SLOTS * NUM_SENSOR_INPUTS
    + MAX_MEMORY_SLOTS * MAX_MEMORY_SLOTS
    + MAX_MEMORY_SLOTS
    + NUM_ACTIONS * CONTROLLER_INPUTS
    + NUM_ACTIONS
    + EPSILON_GENES
)


SENSOR_ENERGY_WEIGHT = 0.02


MEMORY_ENERGY_WEIGHT = 0.03


BASE_ENERGY_PER_ACTION = 1.0


MOVEMENT_ENERGY_WEIGHT = 0.05


BATTERY_CAPACITY = 320.0


@dataclass
class DecodedController:
    sensor_gates: np.ndarray
    memory_gates: np.ndarray
    sensor_to_memory: np.ndarray
    memory_to_memory: np.ndarray
    memory_bias: np.ndarray
    action_weights: np.ndarray
    action_bias: np.ndarray
    epsilon: float

    @property
    def sensor_cost(self) -> float:
        return float(np.dot(self.sensor_gates, SENSOR_COSTS))

    @property
    def memory_cost(self) -> float:
        return float(np.dot(self.memory_gates, MEMORY_COSTS))

    @property
    def hardware_cost(self) -> float:
        return self.sensor_cost + self.memory_cost

    @property
    def active_sensors(self) -> int:
        return int(np.sum(self.sensor_gates > 0.5))

    @property
    def active_memory(self) -> int:
        return int(np.sum(self.memory_gates > 0.5))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def decode_controller(genome: np.ndarray) -> DecodedController:
    if len(genome) != GENOME_SIZE:
        raise ValueError(f'Expected genome of length {GENOME_SIZE}, got {len(genome)}.')
    index = 0
    sensor_gates = sigmoid(genome[index:index + NUM_SENSOR_INPUTS])
    index += NUM_SENSOR_INPUTS

    memory_gates = sigmoid(genome[index:index + MAX_MEMORY_SLOTS])
    index += MAX_MEMORY_SLOTS

    sensor_to_memory = genome[index:index + MAX_MEMORY_SLOTS * NUM_SENSOR_INPUTS].reshape(MAX_MEMORY_SLOTS, NUM_SENSOR_INPUTS)
    index += MAX_MEMORY_SLOTS * NUM_SENSOR_INPUTS

    memory_to_memory = genome[index:index + MAX_MEMORY_SLOTS * MAX_MEMORY_SLOTS].reshape(MAX_MEMORY_SLOTS, MAX_MEMORY_SLOTS)
    index += MAX_MEMORY_SLOTS * MAX_MEMORY_SLOTS

    memory_bias = genome[index:index + MAX_MEMORY_SLOTS]
    index += MAX_MEMORY_SLOTS

    action_weights = genome[index:index + NUM_ACTIONS * CONTROLLER_INPUTS].reshape(NUM_ACTIONS, CONTROLLER_INPUTS)
    index += NUM_ACTIONS * CONTROLLER_INPUTS

    action_bias = genome[index:index + NUM_ACTIONS]
    index += NUM_ACTIONS

    epsilon = EPSILON_MAX * float(sigmoid(np.array([genome[index]]))[0])

    return DecodedController(
        sensor_gates=sensor_gates,
        memory_gates=memory_gates,
        sensor_to_memory=sensor_to_memory,
        memory_to_memory=memory_to_memory,
        memory_bias=memory_bias,
        action_weights=action_weights,
        action_bias=action_bias,
        epsilon=epsilon,
    )


def controller_step(controller: DecodedController, sensors: np.ndarray, memory: np.ndarray, rng=None) -> Tuple[int, np.ndarray, bool]:
    if rng is None:
        rng = random
    gated_sensors = controller.sensor_gates * sensors
    gated_memory = controller.memory_gates * memory
    next_memory = np.tanh(
        controller.sensor_to_memory.dot(gated_sensors)
        + controller.memory_to_memory.dot(gated_memory)
        + controller.memory_bias
    )
    next_memory = controller.memory_gates * next_memory
    controller_input = np.concatenate([gated_sensors, next_memory])
    scores = controller.action_weights.dot(controller_input) + controller.action_bias
    deterministic_action = int(np.argmax(scores))
    if controller.epsilon > 0.0 and rng.random() < controller.epsilon:
        return int(rng.randrange(NUM_ACTIONS)), next_memory, True
    return deterministic_action, next_memory, False
