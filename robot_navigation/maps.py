"""Grid-world map model, JSON loading, and built-in map collections."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .actions import NUM_ACTIONS


@dataclass
class GridWorld:
    width: int = 10
    height: int = 10
    start: Tuple[int, int] = (0, 0)
    goal: Tuple[int, int] = (9, 9)
    obstacles: List[Tuple[int, int]] = field(default_factory=lambda: [(3, 3), (3, 4), (3, 5), (6, 5), (6, 6), (6, 7)])
    max_steps: int = 200

    def __post_init__(self):
        self.obstacle_set = set(self.obstacles)
        self.d0 = self.distance(self.start, self.goal)

    def in_bounds(self, position: Tuple[int, int]) -> bool:
        x, y = position
        return 0 <= x < self.width and 0 <= y < self.height

    def is_free(self, position: Tuple[int, int]) -> bool:
        return self.in_bounds(position) and position not in self.obstacle_set

    @staticmethod
    def distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def step(self, position: Tuple[int, int], orientation: int, action: int) -> Tuple[Tuple[int, int], int, float]:
        offsets = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
        movement_cost = 0.0

        if action == 1:
            orientation = (orientation - 1) % 4
        elif action == 2:
            orientation = (orientation + 1) % 4

        if action in {0, 3, 4}:
            forward_dx, forward_dy = offsets[orientation]
            if action == 0:
                dx, dy = forward_dx, forward_dy
                candidate_cost = 1.0
            else:
                side_orientation = (orientation - 1) % 4 if action == 3 else (orientation + 1) % 4
                side_dx, side_dy = offsets[side_orientation]
                dx, dy = forward_dx + side_dx, forward_dy + side_dy
                candidate_cost = math.sqrt(2)

            candidate = (position[0] + dx, position[1] + dy)
            if self.is_free(candidate):
                position = candidate
                movement_cost = candidate_cost

        return position, orientation, movement_cost

    def render(self, path: Optional[List[Tuple[int, int]]] = None):
        grid = np.zeros((self.height, self.width), dtype=int)
        for ox, oy in self.obstacles:
            if 0 <= ox < self.width and 0 <= oy < self.height:
                grid[oy, ox] = 1
        grid[self.goal[1], self.goal[0]] = 2
        grid[self.start[1], self.start[0]] = 3

        plt.figure(figsize=(6, 6))
        plt.imshow(grid, cmap='tab20', origin='upper')
        if path is not None and len(path) > 0:
            xs, ys = zip(*path)
            plt.plot(xs, ys, marker='o', color='red')
        plt.xticks(range(self.width))
        plt.yticks(range(self.height))
        plt.grid(True, color='black', linewidth=0.5)
        plt.title('Grid World')
        plt.show()


def map_point_from_json(value, field_name: str) -> Tuple[int, int]:
    if isinstance(value, dict):
        if 'x' not in value or 'y' not in value:
            raise ValueError(f'{field_name} must contain x and y fields.')
        x, y = value['x'], value['y']
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        x, y = value
    else:
        raise ValueError(f'{field_name} must be an object with x/y fields or a two-item list.')

    return int(x), int(y)


def grid_world_to_map_dict(world: GridWorld, name: Optional[str] = None) -> Dict[str, object]:
    payload: Dict[str, object] = {
        'format': 'grid_world_map_v1',
        'width': int(world.width),
        'height': int(world.height),
        'start': {'x': int(world.start[0]), 'y': int(world.start[1])},
        'goal': {'x': int(world.goal[0]), 'y': int(world.goal[1])},
        'obstacles': [
            {'x': int(x), 'y': int(y)}
            for x, y in sorted(world.obstacles, key=lambda point: (point[1], point[0]))
        ],
        'max_steps': int(world.max_steps),
    }
    if name is not None:
        payload['name'] = str(name)
    return payload


def grid_world_from_map_dict(data: Dict[str, object]) -> GridWorld:
    width = int(data.get('width', 10))
    height = int(data.get('height', 10))
    max_steps = int(data.get('max_steps', data.get('maxSteps', 200)))
    start = map_point_from_json(data.get('start', (0, 0)), 'start')
    goal = map_point_from_json(data.get('goal', data.get('end', (width - 1, height - 1))), 'goal')

    if width < 1 or height < 1:
        raise ValueError('Map width and height must be positive.')

    for field_name, point in [('start', start), ('goal', goal)]:
        if not (0 <= point[0] < width and 0 <= point[1] < height):
            raise ValueError(f'{field_name} point {point} is outside the map bounds.')
    if start == goal:
        raise ValueError('Start and goal points must be different cells.')

    protected = {start, goal}
    obstacles = []
    seen = set()
    for index, raw_obstacle in enumerate(data.get('obstacles', [])):
        obstacle = map_point_from_json(raw_obstacle, f'obstacles[{index}]')
        if not (0 <= obstacle[0] < width and 0 <= obstacle[1] < height):
            raise ValueError(f'Obstacle {obstacle} is outside the map bounds.')
        if obstacle in protected:
            raise ValueError(f'Obstacle {obstacle} overlaps the start or goal point.')
        if obstacle not in seen:
            obstacles.append(obstacle)
            seen.add(obstacle)

    return GridWorld(width=width, height=height, start=start, goal=goal, obstacles=obstacles, max_steps=max_steps)


def load_map_json(path: Path) -> GridWorld:
    return grid_world_from_map_dict(json.loads(Path(path).read_text(encoding='utf-8')))


def load_maps_from_folder(
    folder: Optional[Path] = None,
    names: Optional[List[str]] = None,
    exclude_names=(),
) -> Dict[str, GridWorld]:
    folder = Path(__file__).resolve().parent.parent / 'maps' if folder is None else Path(folder)
    if not folder.exists():
        if names is not None:
            raise FileNotFoundError(f'Map folder does not exist: {folder}')
        return {}
    if names is not None:
        maps: Dict[str, GridWorld] = {}
        missing_names = []
        for name in names:
            map_path = folder / f'{name}.json'
            if not map_path.exists():
                missing_names.append(name)
                continue
            maps[name] = load_map_json(map_path)
        if missing_names:
            raise FileNotFoundError(f'Missing map JSON file(s): {", ".join(missing_names)}')
        return maps

    excluded = set(exclude_names)
    return {
        map_path.stem: load_map_json(map_path)
        for map_path in sorted(folder.glob('*.json'))
        if map_path.stem not in excluded
    }


BUILTIN_TRAINING_MAP_NAMES = [
    'train_01_open_10x10',
    'train_02_light_barrier_10x10',
    'train_basic_01_vertical_single_gap_10x10',
    'train_basic_02_vertical_two_gaps_10x10',
    'train_basic_03_horizontal_single_gap_10x10',
    'train_basic_04_horizontal_two_gaps_10x10',
    'train_drill_center_entry_west_10x10',
    'train_drill_center_entry_north_10x10',
    'train_drill_center_entry_east_10x10',
    'train_drill_center_entry_south_10x10',
    'train_drill_center_gap_west_10x10',
    'train_drill_center_gap_north_10x10',
    'train_drill_center_gap_east_10x10',
    'train_drill_center_gap_south_10x10',
    'train_basic_05_vertical_double_barrier_12x10',
    'train_basic_06_horizontal_double_barrier_12x10',
    'train_03_top_block_10x10',
    'train_04_lower_wall_10x10',
    'train_05_edge_clutter_10x10',
    'train_06_center_goal_west_10x10',
    'train_07_center_goal_north_12x10',
    'train_08_wide_channels_12x10',
    'train_09_tall_channels_10x12',
    'train_10_center_goal_east_12x12',
    'train_11_edge_clutter_14x12',
    'train_12_center_goal_south_14x14',
    'train_13_multi_wall_16x12',
    'train_14_tall_edge_12x16',
    'train_15_wide_edge_18x12',
    'train_16_center_goal_west_16x16',
    'train_17_dense_corridors_18x14',
    'train_18_large_edge_clutter_20x14',
    'train_19_center_goal_south_20x16',
    'train_20_maze_20x20',
]


TEST_MAP_NAMES = [
    'test_edge_clutter_10x10',
    'test_center_goal_west_10x10',
    'test_center_goal_north_12x10',
    'test_center_goal_east_14x14',
    'test_tall_edge_channels_10x16',
    'test_wide_edge_channels_16x10',
    'test_large_edge_clutter_20x12',
    'test_center_goal_south_18x14',
    'test_dense_maze_20x20',
    'test_center_goal_south_20x16',
]


MOEA_CURRICULUM_BASE_MAP_ORDER = [
    'train_01_open_10x10',
    'Vertical_path_10x10',
    'Diagonal_10x10',
    'train_basic_01_vertical_single_gap_10x10',
    'train_basic_03_horizontal_single_gap_10x10',
    'train_basic_02_vertical_two_gaps_10x10',
    'train_basic_04_horizontal_two_gaps_10x10',
    'train_drill_center_entry_west_10x10',
    'train_drill_center_entry_north_10x10',
    'train_drill_center_entry_east_10x10',
    'train_drill_center_entry_south_10x10',
    'train_drill_center_gap_west_10x10',
    'train_drill_center_gap_north_10x10',
    'train_drill_center_gap_east_10x10',
    'train_drill_center_gap_south_10x10',
    'Vertical_path_harder_10x10',
    'train_02_light_barrier_10x10',
    'train_03_top_block_10x10',
    'train_04_lower_wall_10x10',
    'train_basic_05_vertical_double_barrier_12x10',
    'train_basic_06_horizontal_double_barrier_12x10',
    'Diagonal_obstacles_10x10',
    'Vertical_path_hard_7x30',
    'train_08_wide_channels_12x10',
    'train_09_tall_channels_10x12',
    'train_05_edge_clutter_10x10',
    'train_06_center_goal_west_10x10',
    'train_07_center_goal_north_12x10',
    'train_10_center_goal_east_12x12',
    'train_11_edge_clutter_14x12',
    'train_12_center_goal_south_14x14',
    'train_13_multi_wall_16x12',
    'train_14_tall_edge_12x16',
    'train_15_wide_edge_18x12',
    'train_16_center_goal_west_16x16',
    'train_19_center_goal_south_20x16',
    'train_18_large_edge_clutter_20x14',
    'train_17_dense_corridors_18x14',
    'train_20_maze_20x20',
]


TRAINING_MAPS: Dict[str, GridWorld] = load_maps_from_folder(names=BUILTIN_TRAINING_MAP_NAMES)


TEST_MAPS: Dict[str, GridWorld] = load_maps_from_folder(names=TEST_MAP_NAMES)


CUSTOM_TRAINING_MAPS: Dict[str, GridWorld] = load_maps_from_folder(
    exclude_names=[*BUILTIN_TRAINING_MAP_NAMES, *TEST_MAP_NAMES]
)


def ordered_moea_training_maps() -> Dict[str, GridWorld]:
    available_maps = {**TRAINING_MAPS, **CUSTOM_TRAINING_MAPS}
    ordered_maps: Dict[str, GridWorld] = {}
    for name in MOEA_CURRICULUM_BASE_MAP_ORDER:
        if name in available_maps:
            ordered_maps[name] = available_maps[name]
    for name in sorted(available_maps):
        if name not in ordered_maps:
            ordered_maps[name] = available_maps[name]
    return ordered_maps


_MOEA_ORDERED_TRAINING_MAPS = ordered_moea_training_maps()


MOEA_CURRICULUM_MAP_ORDER = list(_MOEA_ORDERED_TRAINING_MAPS.keys())


MOEA_CURRICULUM_TRAINING_MAPS: Dict[str, GridWorld] = dict(_MOEA_ORDERED_TRAINING_MAPS)


def shortest_action_plan(world: GridWorld, start_orientation: int = 1) -> Optional[List[int]]:
    if not world.is_free(world.start) or not world.is_free(world.goal):
        return None

    start_state = (world.start, start_orientation % 4)
    queue = deque([start_state])
    previous = {start_state: (None, None)}

    while queue:
        position, orientation = queue.popleft()
        state = (position, orientation)
        if position == world.goal:
            actions = []
            while previous[state][0] is not None:
                state, action = previous[state]
                actions.append(action)
            actions.reverse()
            return actions

        for action in range(NUM_ACTIONS):
            next_position, next_orientation, _ = world.step(position, orientation, action)
            next_state = (next_position, next_orientation)
            if next_state not in previous:
                previous[next_state] = (state, action)
                queue.append(next_state)

    return None
