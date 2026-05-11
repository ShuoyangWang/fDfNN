# Incremental Training Simulation Example

This repository contains an example Python script for one simulation setting of incremental neural-network training across multiple data sources. The script compares three approaches:

1. **Ascending source order**: sources are processed as `1, 2, 3, 4, 5`.
2. **Shuffled source order**: sources are processed in a random order for each simulation run.
3. **Pooled-data baseline**: all source-specific training data are pooled before training one model.

The code keeps the original simulation settings, including the number of sources, number of simulations, sample sizes, learning rate, epochs, network widths, dropout rates, and clamping parameters.

## Files

```text
incremental_training_simulation.py   # main simulation script
README.md                            # this file
```

## Dependencies

The script requires Python 3 and the following packages:

```bash
pip install numpy pandas torch
```

A GPU is used automatically if PyTorch detects CUDA; otherwise, the script runs on CPU.

## Expected data structure

Place the input CSV files in a data directory, for example:

```text
data/sim1/m=5/
├── testX1.csv
├── testY1.csv
├── trainX1_1.csv
├── trainY1_1.csv
├── trainX1_2.csv
├── trainY1_2.csv
├── ...
├── testX50.csv
├── testY50.csv
├── trainX50_5.csv
└── trainY50_5.csv
```

For each simulation index `sim = 1, ..., 50` and source index `sid = 1, ..., 5`, the script expects:

```text
testX{sim}.csv
testY{sim}.csv
trainX{sim}_{sid}.csv
trainY{sim}_{sid}.csv
```

For example, for simulation 1 and source 3, the files should be:

```text
trainX1_3.csv
trainY1_3.csv
```

## CSV format

- `trainX` and `testX` files should contain feature columns with a header row.
- `trainY` and `testY` files should contain binary labels coded as `0` or `1`, with a header row.
- By default, the script uses only the first 15 feature columns:

```python
NUM_FEATURES_TO_USE = 15
```

To use all feature columns, edit the script and set:

```python
NUM_FEATURES_TO_USE = None
```

## How to run

From the repository root, run:

```bash
python incremental_training_simulation.py \
  --data-dir data/sim1/m=5 \
  --out-dir results/sim1/m=5
```

The script will print simulation-level progress and save the result summary to:

```text
results/sim1/m=5/simulation_results_ascending_vs_shuffle.csv
```

You can also choose a different output file name:

```bash
python incremental_training_simulation.py \
  --data-dir data/sim1/m=5 \
  --out-dir results/sim1/m=5 \
  --output-file my_results.csv
```

## Main simulation settings

The following settings are preserved in the script:

```python
NUM_FEATURES_TO_USE = 15
NUM_SOURCES = 5
NUM_SIMULATIONS = 50
SAMPLE_SIZES = [50, 75, 100, 150, 175]
LEARNING_RATE = 1e-3
EPOCHS = 500
LAYER_NODES_PER_SOURCE = [[16, 16]] * NUM_SOURCES
DROPOUT_PER_SOURCE = [0.1] * NUM_SOURCES
CLAMP_DELTA_PER_SRC_ASC = [None, 0.1, 0.1, 0.1, 0.1]
CLAMP_DELTA_PER_SRC_SHUFFLE = [0.1] * NUM_SOURCES
POOLED_LAYER_NODES = [128, 128]
POOLED_DROPOUT = 0.30
```

## Output

The output CSV contains one row per simulation. The main columns are:

- `asc_train`: training accuracy after each source in ascending order.
- `asc_test`: test accuracy after each source in ascending order.
- `shuf_train`: training accuracy after each source in shuffled order.
- `shuf_test`: test accuracy after each source in shuffled order.
- `pooled_train`: training accuracy for the pooled-data baseline.
- `pooled_test`: test accuracy for the pooled-data baseline.

## Notes

- Local machine-specific file paths have been removed. Use `--data-dir` and `--out-dir` instead.
- The example assumes that the generated data files are already available.
- The code is intended as an example script for one simulation setting; it does not generate synthetic data.
