# Project Structure

## `methods/`
Implementation of map generation algorithms.

- **`proposed_method/`**: Our core contribution (LaneID).
    - `src/`: Main logic for clustering and centerline extraction.
    - `utils/`: Helper functions for geometry and projection.
- **`baselines/`**:
    - `arman/`: Curve-clustering based baseline.
    - `deepmg/`: Deep learning based baseline (DeepMG).
    - `ahmed/`: Frechet-distance based map construction (Java implementation).

## `evaluation/`
Unified evaluation framework.

- `run_eval.py`: **Main Entry Point**. Runs evaluation for specified methods and datasets.
- `evaluate_against_gt.py`: Computes F1, precision, recall, and coverage metrics vs ground truth.
- `config.py`: Configuration for paths and constants.
- `runners/`: Helper scripts for individual model execution.

## `datasets/` (formerly `polys`)
Input data for experiments.

- `traj_data/`: Input trajectories (Pickle format).
    - `merged/`, `intersection/`, `curved/`: Subsets used in the paper.
- `shapefile/`: Ground truth definitions (Lane boundaries/centerlines).
