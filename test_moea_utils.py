import csv
import json
import random
import shutil
import unittest
from pathlib import Path

import numpy as np

import robot_navigation_helpers as rn


class MoeaUtilityTests(unittest.TestCase):
    def test_custom_map_dict_converts_to_grid_world(self):
        world = rn.grid_world_from_map_dict({
            'width': 5,
            'height': 4,
            'start': {'x': 1, 'y': 0},
            'goal': {'x': 4, 'y': 3},
            'obstacles': [{'x': 2, 'y': 1}, {'x': 2, 'y': 2}],
            'max_steps': 77,
        })

        self.assertEqual(world.width, 5)
        self.assertEqual(world.height, 4)
        self.assertEqual(world.start, (1, 0))
        self.assertEqual(world.goal, (4, 3))
        self.assertEqual(world.obstacles, [(2, 1), (2, 2)])
        self.assertEqual(world.max_steps, 77)

    def test_grid_world_exports_to_editor_map_schema(self):
        payload = rn.grid_world_to_map_dict(
            rn.GridWorld(width=3, height=3, start=(0, 1), goal=(2, 1), obstacles=[(1, 1)]),
            name='custom_one',
        )

        self.assertEqual(payload['format'], 'grid_world_map_v1')
        self.assertEqual(payload['name'], 'custom_one')
        self.assertEqual(payload['start'], {'x': 0, 'y': 1})
        self.assertEqual(payload['goal'], {'x': 2, 'y': 1})
        self.assertEqual(payload['obstacles'], [{'x': 1, 'y': 1}])

    def test_dominance_handles_mixed_directions_and_ties(self):
        self.assertTrue(rn.dominates([10, 1, 1, 1], [9, 1, 1, 1]))
        self.assertTrue(rn.dominates([10, 1, 1, 1], [10, 2, 1, 1]))
        self.assertFalse(rn.dominates([10, 1, 1, 1], [10, 1, 1, 1]))
        self.assertFalse(rn.dominates([9, 1, 1, 1], [10, 2, 2, 2]))

    def test_non_dominated_sort_keeps_duplicate_objectives_together(self):
        objectives = np.array([
            [10, 1, 1, 1],
            [10, 1, 1, 1],
            [9, 2, 2, 2],
            [8, 3, 3, 3],
        ], dtype=float)

        self.assertEqual(rn.non_dominated_sort(objectives), [[0, 1], [2], [3]])

    def test_non_dominated_sort_handles_all_non_dominated(self):
        objectives = np.array([
            [10, 10, 10, 10],
            [9, 1, 10, 10],
            [8, 10, 1, 10],
            [7, 10, 10, 1],
        ], dtype=float)

        self.assertEqual(rn.non_dominated_sort(objectives), [[0, 1, 2, 3]])

    def test_non_dominated_sort_handles_single_best_individual(self):
        objectives = np.array([
            [10, 1, 1, 1],
            [9, 2, 2, 2],
            [8, 3, 3, 3],
            [7, 4, 4, 4],
        ], dtype=float)

        self.assertEqual(rn.non_dominated_sort(objectives), [[0], [1], [2], [3]])

    def test_crowding_distance_handles_identical_values(self):
        objectives = np.array([
            [10, 1, 1, 1],
            [10, 1, 1, 1],
            [10, 1, 1, 1],
        ], dtype=float)

        distances = rn.crowding_distance(objectives, [0, 1, 2])
        self.assertFalse(np.any(np.isnan(distances)))
        self.assertTrue(np.isinf(distances[0]))
        self.assertTrue(np.isinf(distances[2]))

    def test_crowding_distance_marks_boundaries(self):
        objectives = np.array([
            [10, 4, 4, 4],
            [9, 3, 3, 3],
            [8, 2, 2, 2],
            [7, 1, 1, 1],
        ], dtype=float)

        distances = rn.crowding_distance(objectives, [0, 1, 2, 3])
        self.assertTrue(np.isinf(distances[0]))
        self.assertTrue(np.isinf(distances[3]))

    def test_survivor_selection_preserves_requested_population_size(self):
        population = [np.array([index], dtype=float) for index in range(5)]
        objectives = np.array([
            [10, 1, 1, 1],
            [9, 2, 2, 2],
            [8, 0, 0, 0],
            [7, 3, 3, 3],
            [6, 4, 4, 4],
        ], dtype=float)

        selected_population, selected_objectives = rn.select_nsga2_survivors(population, objectives, 3)
        self.assertEqual(len(selected_population), 3)
        self.assertEqual(len(selected_objectives), 3)

    def test_epsilon_gene_is_present_but_disabled_for_deterministic_runs(self):
        genome = np.zeros(rn.GENOME_SIZE, dtype=float)
        genome[-1] = 100.0

        controller = rn.decode_controller(genome)

        self.assertEqual(rn.EPSILON_GENES, 1)
        self.assertEqual(rn.EPSILON_MAX, 0.0)
        self.assertAlmostEqual(controller.epsilon, rn.EPSILON_MAX)

    def test_final_hardware_limited_constants_are_active(self):
        self.assertEqual(rn.EPSILON_MAX, 0.0)
        self.assertAlmostEqual(rn.SENSOR_ENERGY_WEIGHT, 0.02)
        self.assertAlmostEqual(rn.MEMORY_ENERGY_WEIGHT, 0.03)
        self.assertAlmostEqual(rn.HARDWARE_COMPLEXITY_WEIGHT, 1.0)
        self.assertAlmostEqual(rn.MOEA_COMPLEXITY_FREE_HARDWARE_BUDGET, 8.0)

    def test_controller_step_uses_epsilon_random_action(self):
        class RandomFavoringRng:
            def random(self):
                return 0.0

            def randrange(self, _upper):
                return 4

        controller = rn.DecodedController(
            sensor_gates=np.ones(rn.NUM_SENSOR_INPUTS),
            memory_gates=np.zeros(rn.MAX_MEMORY_SLOTS),
            sensor_to_memory=np.zeros((rn.MAX_MEMORY_SLOTS, rn.NUM_SENSOR_INPUTS)),
            memory_to_memory=np.zeros((rn.MAX_MEMORY_SLOTS, rn.MAX_MEMORY_SLOTS)),
            memory_bias=np.zeros(rn.MAX_MEMORY_SLOTS),
            action_weights=np.zeros((rn.NUM_ACTIONS, rn.CONTROLLER_INPUTS)),
            action_bias=np.array([0.0, 2.0, 1.0, 0.0, -1.0]),
            epsilon=1.0,
        )

        action, _memory, used_random_action = rn.controller_step(
            controller,
            np.zeros(rn.NUM_SENSOR_INPUTS),
            np.zeros(rn.MAX_MEMORY_SLOTS),
            rng=RandomFavoringRng(),
        )

        self.assertEqual(action, 4)
        self.assertTrue(used_random_action)

    def test_controller_step_uses_argmax_when_epsilon_roll_misses(self):
        class DeterministicFavoringRng:
            def random(self):
                return 1.0

            def randrange(self, _upper):
                return 4

        controller = rn.DecodedController(
            sensor_gates=np.ones(rn.NUM_SENSOR_INPUTS),
            memory_gates=np.zeros(rn.MAX_MEMORY_SLOTS),
            sensor_to_memory=np.zeros((rn.MAX_MEMORY_SLOTS, rn.NUM_SENSOR_INPUTS)),
            memory_to_memory=np.zeros((rn.MAX_MEMORY_SLOTS, rn.MAX_MEMORY_SLOTS)),
            memory_bias=np.zeros(rn.MAX_MEMORY_SLOTS),
            action_weights=np.zeros((rn.NUM_ACTIONS, rn.CONTROLLER_INPUTS)),
            action_bias=np.array([0.0, 2.0, 1.0, 0.0, -1.0]),
            epsilon=1.0,
        )

        action, _memory, used_random_action = rn.controller_step(
            controller,
            np.zeros(rn.NUM_SENSOR_INPUTS),
            np.zeros(rn.MAX_MEMORY_SLOTS),
            rng=DeterministicFavoringRng(),
        )

        self.assertEqual(action, 1)
        self.assertFalse(used_random_action)

    def test_constraint_metrics_flag_collision_and_backtracking(self):
        summary = {
            'valid_navigation': False,
            'success_rate': 1.0,
            'mean_closest_progress_fraction': 1.0,
            'mean_loop_score': 0.0,
            'mean_stationary_rate': 0.0,
            'mean_collision_rate': rn.MAX_VALID_COLLISION_RATE * 2.0,
            'mean_backtrack_rate': rn.MAX_VALID_BACKTRACK_RATE * 2.0,
            'degenerate_map_rate': 0.0,
        }

        metrics = rn.constraint_metrics_from_summary(summary)

        self.assertFalse(metrics['valid_navigation'])
        self.assertGreater(metrics['collision_violation'], 0.0)
        self.assertGreater(metrics['backtrack_violation'], 0.0)
        self.assertGreater(metrics['constraint_violation'], 0.0)

    def test_constrained_selection_prefers_valid_navigation_over_better_objectives(self):
        population = [np.array([0.0]), np.array([1.0])]
        objectives = np.array([
            [1.0, 100.0, 100.0, 100.0],
            [10.0, 1.0, 1.0, 1.0],
        ])
        constraints = [
            {'valid_navigation': True, 'constraint_violation': 0.0},
            {'valid_navigation': False, 'constraint_violation': 1.0},
        ]

        selected_population, selected_objectives, selected_constraints = rn.select_constrained_nsga2_survivors(
            population,
            objectives,
            constraints,
            1,
        )

        self.assertEqual(float(selected_population[0][0]), 0.0)
        self.assertEqual(len(selected_objectives), 1)
        self.assertTrue(selected_constraints[0]['valid_navigation'])

    def test_curriculum_graduation_requires_success_progress_and_low_degeneracy(self):
        summary = {
            'success_rate': rn.MOEA_CURRICULUM_GRADUATION_SUCCESS_RATE,
            'mean_closest_progress_fraction': rn.MOEA_CURRICULUM_GRADUATION_PROGRESS_FRACTION,
            'degenerate_map_rate': rn.MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE,
            'mean_loop_score': rn.MAX_VALID_LOOP_SCORE,
            'mean_stationary_rate': 0.0,
            'mean_collision_rate': 0.0,
            'mean_backtrack_rate': 0.0,
            'mean_missed_local_goal_opportunities': 0.0,
            'curriculum_ready_map_rate': 1.0,
        }

        self.assertEqual(rn.MOEA_CURRICULUM_GRADUATION_MAX_MISSED_LOCAL_GOAL_OPPORTUNITIES, 3.0)
        self.assertTrue(rn.curriculum_graduation_ready(summary))
        self.assertTrue(rn.curriculum_graduation_ready({
            **summary,
            'mean_missed_local_goal_opportunities': 3.0,
        }))
        self.assertFalse(rn.curriculum_graduation_ready({
            **summary,
            'success_rate': rn.MOEA_CURRICULUM_GRADUATION_SUCCESS_RATE - 0.01,
        }))
        self.assertFalse(rn.curriculum_graduation_ready({
            **summary,
            'mean_missed_local_goal_opportunities': 3.01,
        }))
        self.assertFalse(rn.curriculum_graduation_ready({
            **summary,
            'degenerate_map_rate': rn.MOEA_CURRICULUM_GRADUATION_MAX_DEGENERATE_RATE + 0.01,
        }))
        self.assertFalse(rn.curriculum_graduation_ready({
            **summary,
            'mean_stationary_rate': rn.MAX_VALID_STATIONARY_RATE + 0.01,
        }))
        self.assertFalse(rn.curriculum_graduation_ready({
            **summary,
            'curriculum_ready_map_rate': 0.75,
        }))

    def test_moea_history_row_exposes_curriculum_local_goal_diagnostics(self):
        summary = {
            'success_rate': 0.7,
            'mean_closest_progress_fraction': 0.9,
            'mean_final_progress_fraction': 0.8,
            'degenerate_map_rate': 0.1,
            'mean_loop_score': 0.2,
            'mean_stationary_rate': 0.3,
            'mean_collision_rate': 0.04,
            'mean_backtrack_rate': 0.05,
            'mean_near_goal_delay': 6.0,
            'mean_near_goal_regressions': 2.0,
            'mean_near_goal_exit_steps': 3.0,
            'mean_local_goal_opportunities': 10.0,
            'mean_missed_local_goal_opportunities': 4.0,
            'mean_local_goal_regressions': 1.0,
            'mean_local_goal_exit_steps': 2.0,
            'mean_local_goal_idle_steps': 5.0,
            'curriculum_ready_map_rate': 0.5,
            'curriculum_unready_map_count': 2,
        }

        row = rn.moea_history_row(
            generation=0,
            objective_vectors=np.array([[1.0, 2.0, 3.0, 4.0]]),
            active_map_count=2,
            evaluated_map_count=2,
            controller_evaluations=4,
            best_curriculum_summary=summary,
        )

        self.assertEqual(row['best_curriculum_final_progress_fraction'], 0.8)
        self.assertEqual(row['best_curriculum_missed_local_goal_opportunities'], 4.0)
        self.assertEqual(row['best_curriculum_near_goal_regressions'], 2.0)
        self.assertEqual(row['best_curriculum_local_goal_exit_steps'], 2.0)
        self.assertEqual(row['best_curriculum_local_goal_idle_steps'], 5.0)

    def test_local_goal_missed_penalty_grows_exponentially(self):
        self.assertEqual(rn.local_goal_missed_opportunity_penalty(0), 0.0)
        self.assertEqual(rn.local_goal_missed_opportunity_penalty(1), rn.MOEA_LOCAL_GOAL_MISSED_WEIGHT)
        self.assertEqual(
            rn.local_goal_missed_opportunity_penalty(2),
            rn.MOEA_LOCAL_GOAL_MISSED_WEIGHT * 3.0,
        )
        self.assertGreater(
            rn.local_goal_missed_opportunity_penalty(3),
            rn.MOEA_LOCAL_GOAL_MISSED_WEIGHT * 3.0,
        )

    def test_moea_curriculum_starts_with_basic_gaps_and_center_entry_drills(self):
        self.assertEqual(rn.MOEA_CURRICULUM_GRADUATION_SUCCESS_RATE, 0.60)
        self.assertEqual(list(rn.MOEA_CURRICULUM_TRAINING_MAPS.keys())[:16], [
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
        ])
        self.assertLess(
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_basic_01_vertical_single_gap_10x10'),
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_basic_02_vertical_two_gaps_10x10'),
        )
        self.assertLess(
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_basic_02_vertical_two_gaps_10x10'),
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_drill_center_entry_west_10x10'),
        )
        self.assertLess(
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_drill_center_entry_west_10x10'),
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_drill_center_gap_west_10x10'),
        )
        self.assertLess(
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_drill_center_gap_south_10x10'),
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_basic_05_vertical_double_barrier_12x10'),
        )
        self.assertLess(
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_basic_05_vertical_double_barrier_12x10'),
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_06_center_goal_west_10x10'),
        )
        self.assertLess(
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_06_center_goal_west_10x10'),
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('train_16_center_goal_west_16x16'),
        )
        self.assertLess(
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('Diagonal_obstacles_10x10'),
            list(rn.MOEA_CURRICULUM_TRAINING_MAPS).index('Vertical_path_hard_7x30'),
        )
        self.assertEqual(
            set(rn.MOEA_CURRICULUM_TRAINING_MAPS),
            set(rn.TRAINING_MAPS) | set(rn.CUSTOM_TRAINING_MAPS),
        )
        for custom_name in [
            'Diagonal_10x10',
            'Diagonal_obstacles_10x10',
            'Vertical_path_10x10',
            'Vertical_path_harder_10x10',
            'Vertical_path_hard_7x30',
        ]:
            self.assertIn(custom_name, rn.MOEA_CURRICULUM_TRAINING_MAPS)

    def test_curriculum_map_readiness_requires_each_active_map_to_work(self):
        ready_row = {
            'map': 'ready',
            'reached': True,
            'closest_progress_fraction': 1.0,
            'final_progress_fraction': 1.0,
            'loop_score': 0.0,
            'stationary_rate': 0.0,
            'collision_rate': 0.0,
            'backtrack_rate': 0.0,
            'battery_depleted': False,
        }
        unready_row = {
            **ready_row,
            'map': 'unready',
            'reached': False,
            'closest_progress_fraction': rn.MOEA_CURRICULUM_PER_MAP_PROGRESS_FRACTION - 0.01,
        }

        readiness = rn.curriculum_map_readiness([ready_row, unready_row])

        self.assertEqual(readiness['curriculum_ready_map_count'], 1)
        self.assertEqual(readiness['curriculum_unready_map_count'], 1)
        self.assertEqual(readiness['curriculum_unready_maps'], ['unready'])

    def test_basic_barrier_training_maps_have_expected_gaps(self):
        vertical_single = rn.TRAINING_MAPS['train_basic_01_vertical_single_gap_10x10']
        self.assertTrue(vertical_single.is_free((4, 5)))
        self.assertFalse(vertical_single.is_free((4, 4)))
        self.assertFalse(vertical_single.is_free((4, 6)))

        vertical_two = rn.TRAINING_MAPS['train_basic_02_vertical_two_gaps_10x10']
        self.assertTrue(vertical_two.is_free((4, 3)))
        self.assertTrue(vertical_two.is_free((4, 7)))
        self.assertFalse(vertical_two.is_free((4, 5)))

        horizontal_single = rn.TRAINING_MAPS['train_basic_03_horizontal_single_gap_10x10']
        self.assertTrue(horizontal_single.is_free((5, 4)))
        self.assertFalse(horizontal_single.is_free((4, 4)))
        self.assertFalse(horizontal_single.is_free((6, 4)))

        horizontal_two = rn.TRAINING_MAPS['train_basic_04_horizontal_two_gaps_10x10']
        self.assertTrue(horizontal_two.is_free((3, 4)))
        self.assertTrue(horizontal_two.is_free((7, 4)))
        self.assertFalse(horizontal_two.is_free((5, 4)))

        vertical_double = rn.TRAINING_MAPS['train_basic_05_vertical_double_barrier_12x10']
        self.assertTrue(vertical_double.is_free((4, 3)))
        self.assertFalse(vertical_double.is_free((4, 4)))
        self.assertTrue(vertical_double.is_free((8, 6)))
        self.assertTrue(vertical_double.is_free((8, 7)))
        self.assertFalse(vertical_double.is_free((8, 5)))

        horizontal_double = rn.TRAINING_MAPS['train_basic_06_horizontal_double_barrier_12x10']
        self.assertTrue(horizontal_double.is_free((4, 3)))
        self.assertFalse(horizontal_double.is_free((5, 3)))
        self.assertTrue(horizontal_double.is_free((8, 6)))
        self.assertTrue(horizontal_double.is_free((9, 6)))
        self.assertFalse(horizontal_double.is_free((7, 6)))

    def test_center_goal_entry_drills_have_expected_openings(self):
        cases = {
            'west': {
                'entry': (4, 5),
                'approach': (3, 5),
                'gap_blocked': {(3, 4), (3, 6)},
            },
            'north': {
                'entry': (5, 4),
                'approach': (5, 3),
                'gap_blocked': {(4, 3), (6, 3)},
            },
            'east': {
                'entry': (6, 5),
                'approach': (7, 5),
                'gap_blocked': {(7, 4), (7, 6)},
            },
            'south': {
                'entry': (5, 6),
                'approach': (5, 7),
                'gap_blocked': {(4, 7), (6, 7)},
            },
        }
        goal_neighbors = {
            (5 + dx, 5 + dy)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if not (dx == 0 and dy == 0)
        }

        for side, expected in cases.items():
            with self.subTest(side=side):
                blocked = goal_neighbors - {expected['entry']}
                entry_drill = rn.TRAINING_MAPS[f'train_drill_center_entry_{side}_10x10']
                self.assertEqual(set(entry_drill.obstacles), blocked)
                self.assertTrue(entry_drill.is_free(expected['entry']))
                self.assertTrue(entry_drill.is_free(expected['approach']))
                for neighbor in blocked:
                    self.assertFalse(entry_drill.is_free(neighbor))

                gap_drill = rn.TRAINING_MAPS[f'train_drill_center_gap_{side}_10x10']
                self.assertEqual(
                    set(gap_drill.obstacles),
                    blocked | expected['gap_blocked'],
                )
                self.assertTrue(gap_drill.is_free(expected['entry']))
                self.assertTrue(gap_drill.is_free(expected['approach']))
                for blocked_cell in blocked | expected['gap_blocked']:
                    self.assertFalse(gap_drill.is_free(blocked_cell))

    def test_all_training_custom_and_test_maps_are_action_reachable(self):
        unreachable = []
        too_long = []
        map_groups = {
            'training': rn.TRAINING_MAPS,
            'custom_training': rn.CUSTOM_TRAINING_MAPS,
            'test': rn.TEST_MAPS,
        }

        for group_name, maps in map_groups.items():
            for map_name, world in maps.items():
                label = f'{group_name}:{map_name}'
                plan = rn.shortest_action_plan(world)
                if plan is None:
                    unreachable.append(label)
                elif len(plan) > world.max_steps:
                    too_long.append((label, len(plan), world.max_steps))

        self.assertEqual(unreachable, [])
        self.assertEqual(too_long, [])

    def test_early_curriculum_map_geometry_matches_current_training_intent(self):
        map_02 = rn.TRAINING_MAPS['train_02_light_barrier_10x10']
        self.assertFalse(map_02.is_free((9, 5)))
        self.assertFalse(map_02.is_free((9, 6)))
        self.assertFalse(map_02.is_free((9, 7)))
        self.assertTrue(map_02.is_free((7, 6)))
        self.assertFalse(map_02.is_free((6, 6)))
        self.assertFalse(map_02.is_free((8, 6)))

        map_05 = rn.TRAINING_MAPS['train_05_edge_clutter_10x10']
        self.assertTrue(map_05.is_free((3, 5)))
        self.assertTrue(map_05.is_free((3, 6)))
        self.assertFalse(map_05.is_free((3, 4)))
        self.assertFalse(map_05.is_free((3, 7)))
        self.assertTrue(map_05.is_free((6, 3)))
        self.assertTrue(map_05.is_free((6, 4)))
        self.assertFalse(map_05.is_free((6, 2)))
        self.assertFalse(map_05.is_free((6, 5)))

        map_07 = rn.TRAINING_MAPS['train_07_center_goal_north_12x10']
        self.assertTrue(map_07.is_free((3, 3)))
        self.assertTrue(map_07.is_free((3, 4)))
        self.assertFalse(map_07.is_free((3, 2)))
        self.assertFalse(map_07.is_free((3, 5)))

    def test_gated_moea_curriculum_holds_maps_when_graduation_threshold_is_unreachable(self):
        rn.set_random_seed(151)
        result = rn.run_moea_evolution(
            list(rn.TRAINING_MAPS.values())[:3],
            population_size=4,
            generations=2,
            tournament_size=2,
            curriculum_start_maps=1,
            curriculum_add_every=1,
            curriculum_add_maps=1,
            curriculum_graduation_success_rate=1.1,
            curriculum_graduation_patience=1,
        )

        self.assertEqual(result.curriculum_sizes, [1, 1])
        self.assertFalse(any(row['curriculum_graduated'] for row in result.history))
        self.assertTrue(all(row['next_active_training_maps'] == 1 for row in result.history))

    def test_nsga2_tournament_prefers_rank_then_crowding(self):
        population = [np.array([index], dtype=float) for index in range(3)]
        ranks = np.array([1, 0, 0])
        crowding_distances = np.array([100.0, 1.0, 10.0])

        selected = rn.nsga2_tournament_selection(population, ranks, crowding_distances, tournament_size=3)
        self.assertEqual(float(selected[0]), 2.0)

    def test_moea_evolution_smoke_returns_population_and_front(self):
        rn.set_random_seed(202)
        result = rn.run_moea_evolution(
            list(rn.TRAINING_MAPS.values())[:1],
            population_size=4,
            generations=1,
            tournament_size=2,
        )

        self.assertEqual(len(result.population), 4)
        self.assertEqual(result.objective_vectors.shape, (4, len(rn.MOEA_OBJECTIVE_NAMES)))
        self.assertGreaterEqual(len(result.pareto_indices), 1)
        self.assertEqual(len(result.history), 1)

    def test_parallel_population_evaluation_matches_serial(self):
        rn.set_random_seed(252)
        worlds = list(rn.TRAINING_MAPS.values())[:2]
        population = [rn.random_weights(rn.GENOME_SIZE) for _ in range(3)]

        serial_objectives, serial_summaries, serial_constraints = rn.evaluate_population_on_worlds(
            worlds,
            population,
        )
        try:
            parallel_objectives, parallel_summaries, parallel_constraints = rn.evaluate_population_on_worlds(
                worlds,
                population,
                parallel=True,
                evaluation_workers=2,
                evaluation_chunk_size=1,
            )
        except PermissionError as error:
            self.skipTest(f'ProcessPoolExecutor is blocked in this environment: {error}')

        np.testing.assert_allclose(parallel_objectives, serial_objectives)
        self.assertEqual(
            [row['success_rate'] for row in parallel_summaries],
            [row['success_rate'] for row in serial_summaries],
        )
        self.assertEqual(
            [row['constraint_violation'] for row in parallel_constraints],
            [row['constraint_violation'] for row in serial_constraints],
        )

    def test_parallel_scalar_fitness_evaluation_matches_serial(self):
        rn.set_random_seed(253)
        worlds = list(rn.TRAINING_MAPS.values())[:2]
        population = [rn.random_weights(rn.GENOME_SIZE) for _ in range(3)]

        serial_fitnesses = rn.evaluate_population_fitnesses(worlds, population)
        try:
            parallel_fitnesses = rn.evaluate_population_fitnesses(
                worlds,
                population,
                parallel=True,
                evaluation_workers=2,
                evaluation_chunk_size=1,
            )
        except PermissionError as error:
            self.skipTest(f'ProcessPoolExecutor is blocked in this environment: {error}')

        np.testing.assert_allclose(parallel_fitnesses, serial_fitnesses)

    def test_moea_navigation_wrapper_smoke_returns_best_controller(self):
        training_maps = dict(list(rn.TRAINING_MAPS.items())[:1])
        test_maps = dict(list(rn.TEST_MAPS.items())[:1])

        run = rn.run_moea_navigation_experiment(
            experiment_seed=303,
            population_size=4,
            generations=1,
            tournament_size=2,
            training_maps=training_maps,
            test_maps=test_maps,
            save_artifacts=False,
        )

        self.assertEqual(run.best_controller.shape, (rn.GENOME_SIZE,))
        self.assertEqual(run.pareto_objectives.shape[1], len(rn.MOEA_OBJECTIVE_NAMES))
        self.assertEqual(len(run.training_results), 1)
        self.assertEqual(len(run.test_results), 1)
        self.assertGreaterEqual(len(run.pareto_diagnostics), 1)
        self.assertGreaterEqual(len(run.representatives), 1)

    def test_artifact_json_uses_nulls_and_csv_blanks_for_shared_schema_fields(self):
        training_maps = dict(list(rn.TRAINING_MAPS.items())[:1])
        test_maps = dict(list(rn.TEST_MAPS.items())[:1])

        output_root = Path('artifact_test_output')
        if output_root.exists():
            shutil.rmtree(output_root, ignore_errors=True)
        output_root.mkdir(exist_ok=True)
        try:
            scalar_run = rn.run_navigation_experiment(
                experiment_seed=606,
                population_size=4,
                generations=1,
                tournament_size=2,
                training_maps=training_maps,
                test_maps=test_maps,
                save_artifacts=True,
                output_dir=str(output_root),
            )
            moea_run = rn.run_moea_navigation_experiment(
                experiment_seed=607,
                population_size=4,
                generations=1,
                tournament_size=2,
                training_maps=training_maps,
                test_maps=test_maps,
                save_artifacts=True,
                output_dir=str(output_root),
            )

            scalar_metadata = json.loads((scalar_run.run_dir / 'metadata.json').read_text(encoding='utf-8'))
            scalar_history = json.loads((scalar_run.run_dir / 'history.json').read_text(encoding='utf-8'))
            scalar_results = json.loads((scalar_run.run_dir / 'training_results.json').read_text(encoding='utf-8'))
            moea_metadata = json.loads((moea_run.run_dir / 'metadata.json').read_text(encoding='utf-8'))
            moea_history = json.loads((moea_run.run_dir / 'history.json').read_text(encoding='utf-8'))
            moea_results = json.loads((moea_run.run_dir / 'training_results.json').read_text(encoding='utf-8'))
            with (scalar_run.run_dir / 'history.csv').open(newline='', encoding='utf-8') as handle:
                scalar_history_csv = list(csv.DictReader(handle))
            with (moea_run.run_dir / 'history.csv').open(newline='', encoding='utf-8') as handle:
                moea_history_csv = list(csv.DictReader(handle))
            moea_objectives = json.loads(
                (moea_run.run_dir / 'best_controller_objectives.json').read_text(encoding='utf-8')
            )
        except PermissionError as error:
            self.skipTest(f'Artifact output is blocked in this environment: {error}')
        finally:
            shutil.rmtree(output_root, ignore_errors=True)

        self.assertIsNone(scalar_metadata['model']['objectives'])
        self.assertFalse(scalar_metadata['parameters']['parallel_evaluation'])
        self.assertIsNone(scalar_metadata['parameters']['evaluation_workers'])
        self.assertIsNone(scalar_metadata['artifacts']['pareto_summary'])
        self.assertIn('pareto_front_size', scalar_history[0])
        self.assertIsNone(scalar_history[0]['pareto_front_size'])
        self.assertEqual(scalar_history_csv[0]['pareto_front_size'], '')
        self.assertEqual(scalar_metadata['parameters']['estimated_controller_evaluations_per_generation'], 4)
        self.assertEqual(scalar_metadata['parameters']['estimated_training_map_evaluations'], 4)
        self.assertEqual(scalar_history[0]['evaluated_maps'], 1)
        self.assertEqual(scalar_history[0]['controller_evaluations'], 4)
        self.assertEqual(scalar_history[0]['map_evaluations'], 4)
        self.assertEqual(scalar_history_csv[0]['map_evaluations'], '4')
        self.assertIn('navigation_performance', scalar_results[0])
        self.assertIn('local_goal_idle_steps', scalar_results[0])

        self.assertEqual(moea_metadata['model']['objectives'], list(rn.MOEA_OBJECTIVE_NAMES))
        self.assertIn('best_fitness', moea_history[0])
        self.assertIsNone(moea_history[0]['best_fitness'])
        self.assertEqual(moea_history_csv[0]['best_fitness'], '')
        self.assertIn('navigation_performance', moea_results[0])
        self.assertEqual(set(moea_objectives), set(rn.MOEA_OBJECTIVE_NAMES))

    def test_representative_selection_prefers_success_for_balanced_default(self):
        low_success_high_balance = {
            'pareto_position': 0,
            'training_valid_navigation': True,
            'training_success_rate': 0.30,
            'test_success_rate': 0.10,
            'training_mean_closest_progress_fraction': 0.90,
            'training_degenerate_map_rate': 0.20,
            'training_mean_missed_local_goal_opportunities': 0.0,
            'navigation_performance': 900.0,
            'safety_cost': 10.0,
            'efficiency_cost': 10.0,
            'complexity_cost': 1.0,
            'balanced_score': 1.0,
        }
        higher_success_lower_balance = {
            **low_success_high_balance,
            'pareto_position': 1,
            'training_success_rate': 0.50,
            'test_success_rate': 0.30,
            'navigation_performance': 800.0,
            'balanced_score': 0.1,
        }

        representatives = rn.select_pareto_representatives([
            low_success_high_balance,
            higher_success_lower_balance,
        ])

        self.assertEqual(representatives['balanced']['pareto_position'], 1)

    def test_compact_pareto_row_keeps_local_goal_aggregate_diagnostics(self):
        row = {
            'pareto_position': 0,
            'population_index': 1,
            'representative_role': 'highest_navigation',
            'representative_selection_pool': 'valid',
            'navigation_performance': 10.0,
            'safety_cost': 2.0,
            'efficiency_cost': 3.0,
            'complexity_cost': 4.0,
            'balanced_score': 0.5,
            'training_success_rate': 0.6,
            'test_success_rate': 0.4,
            'training_mean_fitness': 1.0,
            'test_mean_fitness': 0.5,
            'training_mean_closest_progress_fraction': 0.9,
            'test_mean_closest_progress_fraction': 0.7,
            'training_mean_final_progress_fraction': 0.8,
            'test_mean_final_progress_fraction': 0.6,
            'training_mean_near_goal_regressions': 2.0,
            'test_mean_near_goal_regressions': 1.0,
            'training_mean_local_goal_regressions': 3.0,
            'test_mean_local_goal_regressions': 1.5,
            'training_mean_local_goal_exit_steps': 4.0,
            'test_mean_local_goal_exit_steps': 2.0,
            'training_mean_local_goal_idle_steps': 5.0,
            'test_mean_local_goal_idle_steps': 2.5,
        }

        compact = rn.compact_pareto_diagnostic_row(row)

        self.assertEqual(compact['training_mean_final_progress_fraction'], 0.8)
        self.assertEqual(compact['training_mean_near_goal_regressions'], 2.0)
        self.assertEqual(compact['training_mean_local_goal_regressions'], 3.0)
        self.assertEqual(compact['training_mean_local_goal_exit_steps'], 4.0)
        self.assertEqual(compact['training_mean_local_goal_idle_steps'], 5.0)

    def test_moea_evolution_is_reproducible_under_fixed_seed(self):
        worlds = list(rn.TRAINING_MAPS.values())[:1]

        rn.set_random_seed(404)
        first = rn.run_moea_evolution(
            worlds,
            population_size=4,
            generations=1,
            tournament_size=2,
        )
        rn.set_random_seed(404)
        second = rn.run_moea_evolution(
            worlds,
            population_size=4,
            generations=1,
            tournament_size=2,
        )

        np.testing.assert_allclose(first.objective_vectors, second.objective_vectors)
        self.assertEqual(first.pareto_indices, second.pareto_indices)

    def test_evaluation_rows_include_behavior_diagnostics(self):
        rn.set_random_seed(505)
        genome = rn.random_weights(rn.GENOME_SIZE)
        maps = dict(list(rn.TRAINING_MAPS.items())[:1])

        row = rn.evaluate_controller_on_maps(maps, genome)[0]

        for key in [
            'final_progress_fraction',
            'closest_progress_fraction',
            'map_coverage',
            'backtrack_rate',
            'stationary_rate',
            'loop_score',
            'collision_rate',
            'near_goal_delay',
            'local_goal_opportunities',
            'missed_local_goal_opportunities',
            'behavior_label',
        ]:
            self.assertIn(key, row)

    def test_local_goal_diagnostics_penalize_missed_visible_opportunity(self):
        world = rn.GridWorld(width=4, height=3, start=(0, 1), goal=(2, 1), obstacles=[], max_steps=20)
        result = {
            'path': [(0, 1), (0, 1)],
            'orientations': [1, 0],
            'actions': [1],
        }

        diagnostics = rn.local_goal_diagnostics(world, result)

        self.assertEqual(diagnostics['local_goal_opportunities'], 1)
        self.assertEqual(diagnostics['missed_local_goal_opportunities'], 1)
        self.assertEqual(diagnostics['local_goal_idle_steps'], 1)

    def test_local_goal_diagnostics_do_not_penalize_blocked_goal(self):
        world = rn.GridWorld(
            width=4,
            height=3,
            start=(0, 1),
            goal=(2, 1),
            obstacles=[(1, 0), (1, 1), (1, 2)],
            max_steps=20,
        )
        result = {
            'path': [(0, 1), (0, 1)],
            'orientations': [1, 0],
            'actions': [1],
        }

        diagnostics = rn.local_goal_diagnostics(world, result)

        self.assertEqual(diagnostics['local_goal_opportunities'], 0)
        self.assertEqual(diagnostics['missed_local_goal_opportunities'], 0)

    def test_near_goal_diagnostics_flag_delayed_completion(self):
        world = rn.GridWorld(width=3, height=3, start=(0, 0), goal=(2, 2), obstacles=[], max_steps=20)
        result = {
            'reached': True,
            'path': [
                (0, 0),
                (1, 1),
                (1, 2),
                (1, 1),
                (1, 2),
                (2, 2),
            ],
        }

        diagnostics = rn.near_goal_diagnostics(world, result)

        self.assertEqual(diagnostics['first_near_goal_step'], 1)
        self.assertGreater(diagnostics['near_goal_delay'], 0)
        self.assertGreater(diagnostics['near_goal_regressions'], 0)

    def test_controller_behavior_summary_flags_degenerate_looping(self):
        rows = [
            {
                'reached': False,
                'fitness': -10.0,
                'time_taken': 100,
                'path_cost': 0.0,
                'energy_used': 100.0,
                'collisions': 0,
                'repeated': 95,
                'repeated_action_steps': 95,
                'backtrack_steps': 95,
                'random_actions': 0,
                'stationary_steps': 95,
                'no_progress_steps': 95,
                'unique_positions': 2,
                'revisit_ratio': 0.98,
                'closest_distance': 10.0,
                'active_sensors': 1,
                'active_memory': 1,
                'epsilon': 0.0,
                'hardware_cost': 2.0,
                'navigation_performance': 0.0,
                'safety_cost': 100.0,
                'efficiency_cost': 10.0,
                'complexity_cost': 2.0,
                'closest_progress_fraction': 0.0,
                'final_progress_fraction': 0.0,
                'unique_position_ratio': 0.02,
                'map_coverage': 0.02,
                'backtrack_rate': 0.95,
                'stationary_rate': 0.95,
                'loop_score': 0.95,
                'behavior_label': 'no_progress,tiny_region,mostly_stationary,gap_backtracking,looping',
            }
        ]

        summary = rn.controller_behavior_summary(rows)
        self.assertFalse(summary['valid_navigation'])
        self.assertIn('insufficient_success_or_direct_progress', summary['validity_reason'])

    def test_behavior_summary_rejects_progress_without_success(self):
        rows = [
            {
                'reached': False,
                'closest_progress_fraction': 0.90,
                'final_progress_fraction': 0.70,
                'loop_score': 0.10,
                'backtrack_rate': 0.0,
                'stationary_rate': 0.0,
                'collision_rate': 0.0,
                'near_goal_delay': 0,
                'missed_local_goal_opportunities': 0,
                'local_goal_opportunities': 1,
                'unique_position_ratio': 0.80,
                'map_coverage': 0.30,
                'behavior_label': 'exploratory_failure',
            }
            for _ in range(10)
        ]

        summary = rn.controller_behavior_summary(rows)

        self.assertFalse(summary['valid_navigation'])
        self.assertFalse(summary['success_gate'])
        self.assertFalse(summary['partial_success_gate'])

    def test_behavior_summary_allows_partial_success_with_strong_direct_progress(self):
        rows = []
        for index in range(10):
            reached = index < 3
            rows.append({
                'reached': reached,
                'closest_progress_fraction': 0.80,
                'final_progress_fraction': 0.70,
                'loop_score': 0.10,
                'backtrack_rate': 0.0,
                'stationary_rate': 0.0,
                'collision_rate': 0.0,
                'near_goal_delay': 0,
                'missed_local_goal_opportunities': 0,
                'local_goal_opportunities': 1,
                'unique_position_ratio': 0.80,
                'map_coverage': 0.30,
                'behavior_label': 'reached' if reached else 'exploratory_failure',
            })

        summary = rn.controller_behavior_summary(rows)

        self.assertTrue(summary['valid_navigation'])
        self.assertFalse(summary['success_gate'])
        self.assertTrue(summary['partial_success_gate'])

    def test_moea_efficiency_penalizes_stationary_no_progress_behavior(self):
        world = rn.GridWorld()
        stationary_result = {
            'reached': False,
            'path': [world.start] * 201,
            'time_taken': 200,
            'path_cost': 0.0,
            'collisions': 0,
            'repeated': 198,
            'repeated_action_steps': 198,
            'backtrack_steps': 198,
            'stationary_steps': 200,
            'no_progress_steps': 200,
            'random_actions': 0,
            'unique_positions': 1,
            'revisit_ratio': 1.0,
            'closest_distance': world.d0,
            'energy_used': 220.0,
            'battery_depleted': False,
            'hardware_cost': 2.0,
        }
        reached_result = {
            **stationary_result,
            'reached': True,
            'path': [world.start, world.goal],
            'time_taken': 2,
            'path_cost': world.d0,
            'repeated': 0,
            'repeated_action_steps': 0,
            'backtrack_steps': 0,
            'stationary_steps': 0,
            'no_progress_steps': 0,
            'unique_positions': 2,
            'revisit_ratio': 0.0,
            'closest_distance': 0.0,
            'energy_used': 3.0,
        }

        stationary = rn.simulation_objective_components(world, stationary_result)
        reached = rn.simulation_objective_components(world, reached_result)

        self.assertGreater(stationary['efficiency_cost'], reached['efficiency_cost'])
        self.assertGreater(stationary['efficiency_cost'], 1000.0)

    def test_moea_complexity_objective_has_free_hardware_budget(self):
        world = rn.GridWorld()
        result = {
            'reached': False,
            'path': [world.start],
            'time_taken': 1,
            'path_cost': 0.0,
            'collisions': 0,
            'repeated': 0,
            'repeated_action_steps': 0,
            'backtrack_steps': 0,
            'stationary_steps': 0,
            'no_progress_steps': 0,
            'random_actions': 0,
            'unique_positions': 1,
            'revisit_ratio': 0.0,
            'closest_distance': world.d0,
            'energy_used': 1.0,
            'battery_depleted': False,
            'hardware_cost': rn.MOEA_COMPLEXITY_FREE_HARDWARE_BUDGET - 0.5,
        }

        moderate = rn.simulation_objective_components(world, result)
        expensive = rn.simulation_objective_components(
            world,
            {**result, 'hardware_cost': rn.MOEA_COMPLEXITY_FREE_HARDWARE_BUDGET + 2.0},
        )

        self.assertEqual(moderate['complexity_cost'], 0.0)
        self.assertAlmostEqual(expensive['complexity_cost'], 2.0)

    def test_scalar_ga_smoke_still_runs(self):
        rn.set_random_seed(101)
        best, best_history, avg_history = rn.run_evolution(
            list(rn.TRAINING_MAPS.values())[:1],
            population_size=4,
            generations=1,
            tournament_size=2,
        )

        self.assertEqual(best.shape, (rn.GENOME_SIZE,))
        self.assertEqual(len(best_history), 1)
        self.assertEqual(len(avg_history), 1)


if __name__ == '__main__':
    unittest.main()
