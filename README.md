# Replication Package for "Lane-level Road Map Generation"

This package contains the source code, datasets, and evaluation scripts necessary to replicate the experiments presented in the paper.

## Directory Structure

- `methods/`: Contains the implementation of the proposed method and baselines.
    - `proposed_method/`: The source code for our LaneID framework.
    - `baselines/`: Comparison models (Arman, DeepMG, Ahmed).
- `evaluation/`: Scripts for running quantitative evaluations and comparing methods.
- `datasets/`: Sample trajectory data and ground truth files.

See `STRUCTURE.md` for a detailed breakdown.

## Prerequisites

- Python 3.8+ (Managed via Conda recommended)
- Java 8+ (Required for Ahmed baseline)
- Conda environment: `laneID`

### Setup

1. Activate the environment:
   ```bash
   conda activate laneID
   ```

2. Compile Ahmed Baseline (if not already compiled):
   ```bash
   cd methods/baselines/ahmed
   javac -d bin src/mapconstruction2/*.java
   cd ../../../
   ```

## Running the Proposed Method

To run the LaneID framework on the sample "merge" dataset:

```bash
# Run from root of ReplicationPackage
python -m methods.proposed_method.src.main
```

## Running Standard Evaluation

To evaluate all methods (LaneID, Arman, Ahmed, DeepMG) against ground truth:

```bash
python evaluation/run_eval.py --dataset all --tolerance 10
```

Results will be saved to `evaluation/output/combined/unified_evaluation.csv`.

## Troubleshooting

- **Ahmed/Java Errors**: Ensure `javac` is in your PATH.
- **DeepMG Data**: Ensure `datasets/traj_data` contains the pickle files.
