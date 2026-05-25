"""Notebook-oriented tables, plots, and controller replay helpers."""

from __future__ import annotations

import json
import time
import uuid
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, clear_output, display

from .actions import ACTION_NAMES
from .artifacts import to_jsonable
from .controller import GENOME_SIZE, MAX_MEMORY_SLOTS, NUM_SENSOR_INPUTS
from .maps import GridWorld
from .runs import EvolutionRun, MoeaRun
from .scoring import (
    MOEA_CURRICULUM_GRADUATION_MAX_MISSED_LOCAL_GOAL_OPPORTUNITIES,
    evaluation_summary,
    objective_vector_to_dict,
    simulation_diagnostic_components,
)
from .simulation import simulate_controller


def print_evaluation_table(results: List[Dict[str, float]], title: str):
    print(title)
    print('map                       reached   time    cost   eps rand uniq  rev  back  repeated  fitness')
    print('-' * 118)
    for row in results:
        print(
            f"{row['map']:<25} {str(row['reached']):<7} "
            f"{row['time_taken']:>6} {row['path_cost']:>7.2f} {row['epsilon']:>5.3f} "
            f"{row['random_actions']:>4} {row['unique_positions']:>4} {row['revisit_ratio']:>4.2f} "
            f"{row['backtrack_steps']:>5} {row['repeated']:>9} {row['fitness']:>8.2f}"
        )
    success_rate = np.mean([row['reached'] for row in results])
    mean_fitness = np.mean([row['fitness'] for row in results])
    print(f'Success rate: {success_rate:.0%} | Mean fitness: {mean_fitness:.2f}')


def print_behavior_diagnostic_table(results: List[Dict[str, float]], title: str, limit: Optional[int] = None):
    rows = sorted(
        results,
        key=lambda row: (
            (
                bool(row.get('reached', False))
                and row.get('near_goal_delay', 0) <= 5
                and row.get('missed_local_goal_opportunities', 0) == 0
            ),
            row.get('closest_progress_fraction', 0.0),
            -row.get('missed_local_goal_opportunities', 0),
            -row.get('near_goal_delay', 0),
            -row.get('loop_score', 0.0),
        )
    )
    if limit is not None:
        rows = rows[:limit]

    print(title)
    print('map                       reached  prog  cover  loop  coll  back  stat near miss  uniq  label')
    print('-' * 124)
    for row in rows:
        print(
            f"{row['map']:<25} {str(row.get('reached', False)):<7} "
            f"{row.get('closest_progress_fraction', 0.0):>5.2f} "
            f"{row.get('map_coverage', 0.0):>6.2f} "
            f"{row.get('loop_score', 0.0):>5.2f} "
            f"{row.get('collision_rate', 0.0):>5.2f} "
            f"{row.get('backtrack_rate', 0.0):>5.2f} "
            f"{row.get('stationary_rate', 0.0):>5.2f} "
            f"{row.get('near_goal_delay', 0):>4} "
            f"{row.get('missed_local_goal_opportunities', 0):>4} "
            f"{row.get('unique_positions', 0):>5} "
            f"{row.get('behavior_label', 'unknown')}"
        )


def print_pareto_diagnostic_table(
    pareto_diagnostics: List[Dict[str, object]],
    title: str = 'Pareto controller diagnostics',
    limit: Optional[int] = 12,
):
    print(title)
    print('front valid train test prog  loop  coll  back  stat near miss degen nav_perf safety  efficiency complexity reason')
    print('-' * 144)
    rows = sorted(
        pareto_diagnostics,
        key=lambda row: (
            not bool(row.get('training_valid_navigation', False)),
            -float(row.get('training_success_rate', 0.0)),
            -float(row.get('training_mean_closest_progress_fraction', 0.0)),
            float(row.get('training_mean_loop_score', 0.0)),
        )
    )
    if limit is not None:
        rows = rows[:limit]

    for row in rows:
        print(
            f"{row['pareto_position']:>5} "
            f"{str(row.get('training_valid_navigation', False)):<5} "
            f"{row.get('training_success_rate', 0.0):>5.0%} "
            f"{row.get('test_success_rate', 0.0):>4.0%} "
            f"{row.get('training_mean_closest_progress_fraction', 0.0):>5.2f} "
            f"{row.get('training_mean_loop_score', 0.0):>5.2f} "
            f"{row.get('training_mean_collision_rate', 0.0):>5.2f} "
            f"{row.get('training_mean_backtrack_rate', 0.0):>5.2f} "
            f"{row.get('training_mean_stationary_rate', 0.0):>5.2f} "
            f"{row.get('training_mean_near_goal_delay', 0.0):>4.0f} "
            f"{row.get('training_mean_missed_local_goal_opportunities', 0.0):>4.1f} "
            f"{row.get('training_degenerate_map_rate', 0.0):>6.0%} "
            f"{row.get('navigation_performance', 0.0):>8.1f} "
            f"{row.get('safety_cost', 0.0):>7.1f} "
            f"{row.get('efficiency_cost', 0.0):>11.1f} "
            f"{row.get('complexity_cost', 0.0):>10.2f} "
            f"{row.get('training_validity_reason', 'unknown')}"
        )


def print_representative_summary(representatives: Dict[str, Dict[str, object]]):
    print('Selected Pareto representatives')
    print('role                    front pool          train test prog  loop  coll  back near miss nav_perf safety  efficiency complexity')
    print('-' * 142)
    for role, row in representatives.items():
        print(
            f"{role:<23} "
            f"{row['pareto_position']:>5} "
            f"{row.get('representative_selection_pool', 'unknown'):<13} "
            f"{row.get('training_success_rate', 0.0):>5.0%} "
            f"{row.get('test_success_rate', 0.0):>4.0%} "
            f"{row.get('training_mean_closest_progress_fraction', 0.0):>5.2f} "
            f"{row.get('training_mean_loop_score', 0.0):>5.2f} "
            f"{row.get('training_mean_collision_rate', 0.0):>5.2f} "
            f"{row.get('training_mean_backtrack_rate', 0.0):>5.2f} "
            f"{row.get('training_mean_near_goal_delay', 0.0):>4.0f} "
            f"{row.get('training_mean_missed_local_goal_opportunities', 0.0):>4.1f} "
            f"{row.get('navigation_performance', 0.0):>8.1f} "
            f"{row.get('safety_cost', 0.0):>7.1f} "
            f"{row.get('efficiency_cost', 0.0):>11.1f} "
            f"{row.get('complexity_cost', 0.0):>10.2f}"
        )


ORIENTATION_MARKERS = {0: '^', 1: '>', 2: 'v', 3: '<'}


def world_grid(world: GridWorld) -> np.ndarray:
    grid = np.zeros((world.height, world.width), dtype=int)
    for ox, oy in world.obstacles:
        if 0 <= ox < world.width and 0 <= oy < world.height:
            grid[oy, ox] = 1
    grid[world.goal[1], world.goal[0]] = 2
    grid[world.start[1], world.start[0]] = 3
    return grid


def draw_world_frame(world: GridWorld, path: List[Tuple[int, int]], orientation: Optional[int] = None, title: str = 'Robot navigation'):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(world_grid(world), cmap='tab20', origin='upper')

    if len(path) > 0:
        xs, ys = zip(*path)
        ax.plot(xs, ys, marker='o', color='red', linewidth=2, markersize=4)
        robot_x, robot_y = path[-1]
        ax.scatter([robot_x], [robot_y], s=220, color='white', edgecolor='black', zorder=3)
        if orientation is not None:
            ax.text(robot_x, robot_y, ORIENTATION_MARKERS[orientation], ha='center', va='center', fontsize=13, fontweight='bold', zorder=4)

    ax.set_xticks(range(world.width))
    ax.set_yticks(range(world.height))
    ax.grid(True, color='black', linewidth=0.5)
    ax.set_title(title)
    return fig, ax


def trace_controller(world: GridWorld, genome: np.ndarray) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    result = simulate_controller(world, genome)
    return result['path'], result['orientations'], result['actions']


def replay_controller_live(world: GridWorld, genome: np.ndarray, delay: float = 0.25) -> List[Tuple[int, int]]:
    result = simulate_controller(world, genome)
    path = result['path']
    orientations = result['orientations']

    for time_taken, position in enumerate(path):
        clear_output(wait=True)
        status = f'Time {time_taken}'
        if result['reached'] and position == world.goal:
            status += ' | reached goal'
        if result['battery_depleted'] and time_taken == len(path) - 1:
            status += ' | battery depleted'
        fig, _ = draw_world_frame(world, path[:time_taken + 1], orientations[time_taken], status)
        display(fig)
        plt.close(fig)
        time.sleep(delay)

    return path


def _animation_world_payload(
    world: GridWorld,
    path: List[Tuple[int, int]],
    orientations: Optional[List[int]] = None,
    actions: Optional[List[str]] = None,
    metrics: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    path_payload = [
        {'x': int(x), 'y': int(y), 'orientation': None if orientations is None else int(orientations[index])}
        for index, (x, y) in enumerate(path)
    ]
    payload = {
        'width': world.width, 'height': world.height,
        'start': {'x': world.start[0], 'y': world.start[1]},
        'goal': {'x': world.goal[0], 'y': world.goal[1]},
        'obstacles': [{'x': x, 'y': y} for x, y in world.obstacles],
        'path': path_payload,
    }
    if actions is not None:
        payload['actions'] = actions
    if metrics is not None:
        payload['metrics'] = metrics
    return payload


def robot_animation_html(root_id: str, payload_json: str) -> str:
    return '''
<div id="%s"></div>
<script>
(function(){
const payload=%s,root=document.getElementById("%s"),names=Object.keys(payload.maps);
const markers={'0':'^','1':'>','2':'v','3':'<'};
let selectedName=payload.selectedName||names[0],frame=0,timer=null;
function key(x,y){return String(x)+','+String(y);}
function cellStyle(background,color){return [
  'width:'+payload.cellSize+'px','height:'+payload.cellSize+'px','background:'+background,
  'color:'+color,'display:flex','align-items:center','justify-content:center',
  'font-weight:700','font-family:monospace','font-size:20px','user-select:none'
].join(';');}
function statusText(data){
  if(!data.metrics){return 'Time '+frame+' of '+(data.path.length-1);}
  const m=data.metrics,action=frame===0?'start':(data.actions||[])[frame-1];
  return 'Time '+frame+' of '+(data.path.length-1)+' | action: '+action
    +' | reached: '+m.reached+' | total time: '+m.timeTaken+' | cost: '+m.pathCost
    +' | epsilon: '+m.epsilon+' | random: '+m.randomActions
    +' | local goal missed: '+m.missedLocalGoal+'/'+m.localGoalOpportunities
    +' | near delay: '+m.nearGoalDelay+' | backtracks: '+m.backtracks
    +' | repeated: '+m.repeated+' | repeated actions: '+m.repeatedActions
    +' | energy: '+m.energy+' | sensors: '+m.sensors+' | memory: '+m.memory
    +' | diagonals: '+m.diagonals+' | collisions: '+m.collisions;
}
function renderGrid(data){
  const robot=data.path[frame],obstacles=new Set(data.obstacles.map(p=>key(p.x,p.y))),pathKeys=new Set();
  for(let i=0;i<=frame;i+=1){pathKeys.add(key(data.path[i].x,data.path[i].y));}
  let cells='';
  for(let y=0;y<data.height;y+=1){for(let x=0;x<data.width;x+=1){
    let background='#f8fafc',color='#111827',label='',cellKey=key(x,y);
    if(obstacles.has(cellKey)){background='#374151';color='#ffffff';}
    if(x===data.start.x&&y===data.start.y){background='#93c5fd';}
    if(x===data.goal.x&&y===data.goal.y){background='#86efac';}
    if(pathKeys.has(cellKey)){background='#fecaca';}
    if(robot.x===x&&robot.y===y){background='#ffffff';label=markers[String(robot.orientation)]||'R';}
    cells+='<div style='+cellStyle(background,color)+'>'+label+'</div>';
  }}
  const gridStyle='display:grid;grid-template-columns:repeat('+data.width+','+payload.cellSize+'px);gap:1px;width:max-content;background:#111827;padding:1px;';
  return '<div style="'+gridStyle+'">'+cells+'</div>';
}
function render(){
  const data=payload.maps[selectedName];
  document.getElementById(root.id+'-grid').innerHTML=renderGrid(data);
  document.getElementById(root.id+'-status').innerHTML=statusText(data);
}
function tick(){
  const data=payload.maps[selectedName];
  render();
  if(frame<data.path.length-1){frame+=1;}else if(timer!==null){clearInterval(timer);}
}
function startTimer(){if(timer!==null){clearInterval(timer);}timer=setInterval(tick,payload.interval);}
if(payload.showSelector){
  const options=names.map(name=>'<option value="'+name+'">'+name+'</option>').join('');
  root.innerHTML='<div style="margin-bottom:10px;"><label style="font-family:system-ui,sans-serif;font-weight:600;margin-right:8px;">'+payload.selectorLabel+'</label><select id="'+root.id+'-select" style="font-family:system-ui,sans-serif;">'+options+'</select></div><div id="'+root.id+'-grid"></div><div id="'+root.id+'-status" style="font-family:system-ui,sans-serif;margin-top:8px;"></div>';
  document.getElementById(root.id+'-select').addEventListener('change',function(event){
    selectedName=event.target.value;frame=0;render();startTimer();
  });
}else{
  root.innerHTML='<div id="'+root.id+'-grid"></div><div id="'+root.id+'-status" style="font-family:system-ui,sans-serif;margin-top:8px;"></div>';
}
tick();startTimer();
})();
</script>
''' % (root_id, payload_json, root_id)


def _robot_animation_html(root_id: str, payload: Dict[str, object]) -> HTML:
    payload_json = json.dumps(to_jsonable(payload))
    return HTML(robot_animation_html(root_id, payload_json))


def animate_trace(world: GridWorld, path: List[Tuple[int, int]], orientations: Optional[List[int]] = None, interval: int = 300, cell_size: int = 44):
    animation_id = f'robot-animation-{uuid.uuid4().hex}'
    payload = {
        'maps': {'trace': _animation_world_payload(world, path, orientations=orientations)},
        'interval': interval,
        'cellSize': cell_size,
        'showSelector': False,
    }
    return _robot_animation_html(animation_id, payload)


def animate_map_selector(
    maps: Dict[str, GridWorld],
    weights: np.ndarray,
    interval: int = 300,
    cell_size: int = 44,
    selector_label: str = 'Map',
):
    selector_id = f'robot-map-selector-{uuid.uuid4().hex}'
    maps_payload = {}

    for name, world in maps.items():
        result = simulate_controller(world, weights)
        path = result['path']
        orientations = result['orientations']
        actions = result['actions']
        time_taken = result['time_taken']
        path_cost = result['path_cost']
        diagonal_moves = result['diagonal_moves']
        diagnostics = simulation_diagnostic_components(world, result)
        metrics = {
            'reached': bool(result['reached']),
            'timeTaken': int(time_taken),
            'pathCost': round(float(path_cost), 2),
            'diagonals': int(diagonal_moves),
            'collisions': int(result['collisions']),
            'repeated': int(result['repeated']),
            'repeatedActions': int(result['repeated_action_steps']),
            'backtracks': int(result['backtrack_steps']),
            'randomActions': int(result['random_actions']),
            'missedLocalGoal': int(diagnostics.get('missed_local_goal_opportunities', 0)),
            'localGoalOpportunities': int(diagnostics.get('local_goal_opportunities', 0)),
            'nearGoalDelay': int(diagnostics.get('near_goal_delay', 0)),
            'epsilon': round(float(result['epsilon']), 3),
            'energy': round(float(result['energy_used']), 1),
            'sensors': int(result['active_sensors']),
            'memory': int(result['active_memory']),
        }
        maps_payload[name] = _animation_world_payload(
            world,
            path,
            orientations=orientations,
            actions=[ACTION_NAMES[action] for action in actions],
            metrics=metrics,
        )

    payload = {
        'maps': maps_payload,
        'interval': interval,
        'cellSize': cell_size,
        'selectorLabel': selector_label,
        'showSelector': True,
    }
    return _robot_animation_html(selector_id, payload)


def plot_evolution_history(best_history: List[float], avg_history: List[float], curriculum_sizes: Optional[List[int]] = None):
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(best_history, label='Best fitness')
    ax1.plot(avg_history, label='Average fitness')
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Fitness on current curriculum stage')

    if curriculum_sizes is not None:
        ax2 = ax1.twinx()
        ax2.step(
            range(len(curriculum_sizes)),
            curriculum_sizes,
            where='post',
            color='tab:green',
            alpha=0.55,
            label='Active training maps',
        )
        ax2.set_ylabel('Active training maps')
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
    else:
        ax1.legend(loc='best')

    plt.title('Curriculum Evolution Progress')
    plt.tight_layout()
    return fig, ax1


def print_run_summary(run: EvolutionRun):
    params = run.run_parameters
    print(f'Genome size: {GENOME_SIZE} parameters')
    print(f'Sensor inputs: {NUM_SENSOR_INPUTS} | Memory slots: {MAX_MEMORY_SLOTS}')
    print(
        'Curriculum: '
        f"start with {params['curriculum_start_maps']} maps, "
        f"add {params['curriculum_add_maps']} map every {params['curriculum_add_every']} generation(s)"
    )
    print(f'Final curriculum size: {run.curriculum_sizes[-1]} of {len(params["training_maps"])} maps')
    print(f'Final all-training fitness: {run.final_training_fitness:.2f}')
    if run.run_dir is not None:
        print(f'\nSaved run artifacts to: {run.run_dir}')


def print_moea_run_summary(run: MoeaRun):
    params = run.run_parameters
    best_objectives = objective_vector_to_dict(run.best_controller_objectives)
    selected_row = run.representatives.get(run.best_controller_role, {})
    if 'efficiency_cost' in selected_row:
        selected_efficiency = float(selected_row['efficiency_cost'])
    else:
        selected_efficiency = float(evaluation_summary(run.training_results).get('mean_efficiency_cost', 0.0))
    print(f'Genome size: {GENOME_SIZE} parameters')
    print(f'Sensor inputs: {NUM_SENSOR_INPUTS} | Memory slots: {MAX_MEMORY_SLOTS}')
    print(
        'Evaluation: '
        f"{'parallel' if params.get('parallel_evaluation', False) else 'serial'}"
        + (
            f" ({params.get('evaluation_workers')} worker(s))"
            if params.get('parallel_evaluation', False) and params.get('evaluation_workers') is not None
            else ''
        )
        + (
            f", native threads/worker = {params.get('native_threads_per_worker')}"
            if params.get('native_threads_per_worker') is not None
            else ''
        )
    )
    print(
        'Curriculum: '
        f"start with {params['curriculum_start_maps']} maps, "
        f"add {params['curriculum_add_maps']} map every {params['curriculum_add_every']} generation(s)"
    )
    if params.get('curriculum_graduation_success_rate') is not None:
        print(
            'Graduation gate: '
            f"success >= {params['curriculum_graduation_success_rate']:.2f}, "
            f"closest progress >= {params['curriculum_graduation_progress_fraction']:.2f}, "
            f"degenerate maps <= {params['curriculum_graduation_max_degenerate_rate']:.2f}, "
            f"missed local-goal opportunities <= "
            f"{params.get('curriculum_graduation_max_missed_local_goal_opportunities', MOEA_CURRICULUM_GRADUATION_MAX_MISSED_LOCAL_GOAL_OPPORTUNITIES):.2f}, "
            f"all active maps ready, "
            f"patience = {params['curriculum_graduation_patience']} generation(s), "
            f"post-graduation training >= {params['curriculum_min_post_graduation_generations']} generation(s)"
        )
    print(f'Final curriculum size: {run.curriculum_sizes[-1]} of {len(params["training_maps"])} maps')
    print(f'Final population size: {len(run.population)}')
    print(f'Final non-dominated front size: {len(run.pareto_indices)}')
    print(
        f"Selected Pareto controller ({run.best_controller_role}): "
        f"navigation={best_objectives['navigation_performance']:.2f}, "
        f"safety={best_objectives['safety_cost']:.2f}, "
        f"diagnostic_efficiency={selected_efficiency:.2f}, "
        f"complexity={best_objectives['complexity_cost']:.2f}"
    )
    valid_count = sum(1 for row in run.pareto_diagnostics if row.get('training_valid_navigation', False))
    print(f'Valid final-front controllers: {valid_count} of {len(run.pareto_diagnostics)}')
    if run.run_dir is not None:
        print(f'Saved MOEA artifacts to: {run.run_dir}')
