"""Run result containers used by the notebook."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass
class EvolutionRun:
    run_name: str
    best_controller: np.ndarray
    best_history: List[float]
    avg_history: List[float]
    curriculum_sizes: List[int]
    final_training_fitness: float
    training_results: List[Dict[str, float]]
    test_results: List[Dict[str, float]]
    run_regime: Dict[str, object]
    run_parameters: Dict[str, object]
    run_dir: Optional[Path] = None
    evaluated_map_counts: List[int] = field(default_factory=list)


@dataclass
class MoeaRun:
    run_name: str
    population: List[np.ndarray]
    objective_vectors: np.ndarray
    pareto_indices: List[int]
    pareto_controllers: List[np.ndarray]
    pareto_objectives: np.ndarray
    best_controller: np.ndarray
    best_controller_objectives: np.ndarray
    best_controller_role: str
    pareto_diagnostics: List[Dict[str, object]]
    representatives: Dict[str, Dict[str, object]]
    representative_controllers: Dict[str, np.ndarray]
    history: List[Dict[str, float]]
    curriculum_sizes: List[int]
    training_results: List[Dict[str, float]]
    test_results: List[Dict[str, float]]
    run_regime: Dict[str, object]
    run_parameters: Dict[str, object]
    run_dir: Optional[Path] = None
