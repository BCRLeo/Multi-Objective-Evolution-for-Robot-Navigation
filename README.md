# Multi-Objective Evolution for Robot Navigation

Final project repository for a simulated robot-navigation controller design task.

The main report is `05_Final_Project_Robot_Navigation.ipynb`. It compares two final implemented evolutionary regimes:

- a hand-weighted scalar genetic algorithm baseline,
- a Pareto multi-objective evolutionary algorithm over navigation, safety, efficiency, and controller complexity.

The notebook loads saved artifacts from `Run_Results/` for reproducible tables, plots, and replay displays. Expensive full-run recreation cells are included in the notebook but are disabled by default.

## Included Artifacts

The repository includes only the saved runs needed by the final notebook:

- `Run_Results/final_three_seed_manifest.json`
- three final scalar GA runs,
- three final MOEA runs,
- two free-hardware diagnostic MOEA runs used by the side-result section.

Older exploratory runs and smoke-test outputs are intentionally omitted.

## Running

Install the Python dependencies, then open the notebook:

```bash
pip install -r requirements.txt
jupyter notebook 05_Final_Project_Robot_Navigation.ipynb
```

The report tables should load directly from the included JSON/CSV/NPY artifacts. To run the unit tests:

```bash
python -m unittest test_moea_utils.py
```
