"""
Incremental training simulation with two source-ordering scenarios.

Scenarios
---------
1. Ascending source order: 1, 2, 3, 4, 5
2. Shuffled source order: random source permutation for each simulation

The global switch ``NUM_FEATURES_TO_USE`` keeps the first J columns from every
trainX/testX file without changing the label vectors. Set it to ``None`` to use
all feature columns.

Expected input files
--------------------
For each simulation index ``sim`` and source index ``sid``, the data directory
should contain files named as follows:

    testX{sim}.csv
    testY{sim}.csv
    trainX{sim}_{sid}.csv
    trainY{sim}_{sid}.csv

Example for simulation 1 and source 3:

    trainX1_3.csv
    trainY1_3.csv

Usage
-----
    python incremental_training_simulation.py \
        --data-dir data/sim1/m=5 \
        --out-dir results/sim1/m=5
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

# ────────────────────────────────────────────────────────────────────────
# 1 ░ Global simulation settings
# ────────────────────────────────────────────────────────────────────────
# Keep the first J feature columns. Use None to keep all columns.
NUM_FEATURES_TO_USE = 15

NUM_SOURCES = 5
NUM_SIMULATIONS = 50
SAMPLE_SIZES = [50, 75, 100, 150, 175]  # by source id 1, ..., 5
LEARNING_RATE = 1e-3
EPOCHS = 500
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LAYER_NODES_PER_SOURCE = [[16, 16]] * NUM_SOURCES
DROPOUT_PER_SOURCE = [0.1] * NUM_SOURCES

CLAMP_DELTA_PER_SRC_ASC = [None, 0.1, 0.1, 0.1, 0.1]
CLAMP_DELTA_PER_SRC_SHUFFLE = [0.1] * NUM_SOURCES

POOLED_LAYER_NODES = [128, 128]
POOLED_DROPOUT = 0.30

DEFAULT_OUTPUT_FILE = "simulation_results_ascending_vs_shuffle.csv"


# ────────────────────────────────────────────────────────────────────────
# 2 ░ Model definition
# ────────────────────────────────────────────────────────────────────────
class CustomNetwork(nn.Module):
    """Feed-forward neural network used for each source and pooled baseline."""

    def __init__(self, input_size: int, layer_nodes: list[int], dropout_rate: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_size

        for width in layer_nodes:
            layers.extend([nn.Linear(prev, width), nn.ReLU(), nn.Dropout(dropout_rate)])
            prev = width

        # Preserve the original output-layer structure.
        layers.extend([nn.Linear(prev, 1), nn.ReLU()])
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


# ────────────────────────────────────────────────────────────────────────
# 3 ░ Loss and accuracy helpers
# ────────────────────────────────────────────────────────────────────────
class HingeLoss(nn.Module):
    """Binary hinge loss for labels coded as 0/1."""

    def forward(self, out: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        y = 2 * tgt - 1.0
        return torch.mean(torch.clamp(1.0 - out * y, min=0))


@torch.no_grad()
def accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """Compute classification accuracy using the original 0.5 threshold."""

    model.eval()
    model_device = next(model.parameters()).device
    X = X.to(model_device)
    y = y.to(model_device)
    logits = model(X).squeeze(1)
    pred = (logits > 0.5).float()
    return (pred == y.squeeze()).float().mean().item()


# ────────────────────────────────────────────────────────────────────────
# 4 ░ Weight transfer and clamping helpers
# ────────────────────────────────────────────────────────────────────────
def partial_weight_transfer(src: nn.Module, dst: nn.Module) -> list[tuple[int, int]]:
    """
    Transfer overlapping linear-layer weights from ``src`` to ``dst``.

    This allows the destination network to inherit parameters from a previous
    source even if the layer dimensions differ. The returned overlap sizes are
    later used for clamping.
    """

    overlaps = []
    src_lin = [m for m in src.modules() if isinstance(m, nn.Linear)]
    dst_lin = [m for m in dst.modules() if isinstance(m, nn.Linear)]

    for src_layer, dst_layer in zip(src_lin, dst_lin):
        rows = min(src_layer.weight.size(0), dst_layer.weight.size(0))
        cols = min(src_layer.weight.size(1), dst_layer.weight.size(1))
        dst_layer.weight.data[:rows, :cols] = src_layer.weight.data[:rows, :cols]
        dst_layer.bias.data[:rows] = src_layer.bias.data[:rows]
        overlaps.append((rows, cols))

    return overlaps


def clamp_overlapping(
    net: nn.Module,
    w0: list[torch.Tensor],
    b0: list[torch.Tensor],
    overlaps: list[tuple[int, int]],
    delta: float,
) -> None:
    """Clamp transferred overlapping weights and biases within +/- delta."""

    linears = [m for m in net.modules() if isinstance(m, nn.Linear)]
    for lin, w_i, b_i, (rows, cols) in zip(linears, w0, b0, overlaps):
        lin.weight.data[:rows, :cols].clamp_(
            w_i[:rows, :cols] - delta, w_i[:rows, :cols] + delta
        )
        lin.bias.data[:rows].clamp_(b_i[:rows] - delta, b_i[:rows] + delta)


def train_model(
    net: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    epochs: int,
    lr: float,
    clamp_delta: float | None = None,
    overlaps: list[tuple[int, int]] | None = None,
) -> nn.Module:
    """Train a network, optionally clamping transferred overlapping weights."""

    net.to(DEVICE)
    X, y = X.to(DEVICE), y.to(DEVICE)
    optimizer = optim.Adam(net.parameters(), lr=lr)
    loss_fn = HingeLoss()

    if clamp_delta is not None:
        if overlaps is None:
            raise ValueError("overlaps must be provided when clamp_delta is not None")
        linears = [m for m in net.modules() if isinstance(m, nn.Linear)]
        w0 = [layer.weight.data.clone() for layer in linears]
        b0 = [layer.bias.data.clone() for layer in linears]

    for _ in range(epochs):
        net.train()
        optimizer.zero_grad()
        loss = loss_fn(net(X), y)
        loss.backward()
        optimizer.step()

        if clamp_delta is not None:
            clamp_overlapping(net, w0, b0, overlaps, clamp_delta)

    return net.cpu()


# ────────────────────────────────────────────────────────────────────────
# 5 ░ CSV loader
# ────────────────────────────────────────────────────────────────────────
def load_csv_pair(x_path: Path, y_path: Path, size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load a feature matrix and label vector from CSV files.

    Parameters
    ----------
    x_path:
        Path to a CSV file containing feature columns.
    y_path:
        Path to a CSV file containing labels coded as 0/1.
    size:
        Optional number of rows to sample without replacement.
    """

    X = pd.read_csv(x_path, header=0).values
    y = pd.read_csv(y_path, header=0).values

    if size is not None:
        idx = np.random.choice(len(X), size, replace=False)
        X, y = X[idx], y[idx]

    if NUM_FEATURES_TO_USE is not None:
        X = X[:, :NUM_FEATURES_TO_USE]

    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32).view(-1, 1),
    )


# ────────────────────────────────────────────────────────────────────────
# 6 ░ Main simulation
# ────────────────────────────────────────────────────────────────────────
def run_simulation(data_dir: Path, out_dir: Path, output_file: str) -> pd.DataFrame:
    """Run all simulations and save the summary CSV."""

    results = []

    for sim in range(1, NUM_SIMULATIONS + 1):
        test_X, test_y = load_csv_pair(
            data_dir / f"testX{sim}.csv",
            data_dir / f"testY{sim}.csv",
            size=2000,
        )

        # 6-A ░ Ascending source order: 1, 2, ..., NUM_SOURCES
        asc_rec = {"train": [], "test": []}
        prev_net = None

        for sid in range(1, NUM_SOURCES + 1):
            X, y = load_csv_pair(
                data_dir / f"trainX{sim}_{sid}.csv",
                data_dir / f"trainY{sim}_{sid}.csv",
                SAMPLE_SIZES[sid - 1],
            )

            if prev_net is None:
                input_sz = X.shape[1]

            net = CustomNetwork(
                input_sz,
                LAYER_NODES_PER_SOURCE[sid - 1],
                DROPOUT_PER_SOURCE[sid - 1],
            )

            overlaps = partial_weight_transfer(prev_net, net) if prev_net else None
            clamp_delta = (
                CLAMP_DELTA_PER_SRC_ASC[sid - 1]
                if overlaps and CLAMP_DELTA_PER_SRC_ASC[sid - 1]
                else None
            )

            net = train_model(net, X, y, EPOCHS, LEARNING_RATE, clamp_delta, overlaps)
            asc_rec["train"].append(accuracy(net, X, y))
            asc_rec["test"].append(accuracy(net, test_X, test_y))
            prev_net = net

        # 6-B ░ Shuffled source order: one random permutation per simulation
        order = list(range(1, NUM_SOURCES + 1))
        random.shuffle(order)
        shuf_rec = {"train": [], "test": []}
        prev_net = None
        prev_size = None

        for pos, sid in enumerate(order):
            X, y = load_csv_pair(
                data_dir / f"trainX{sim}_{sid}.csv",
                data_dir / f"trainY{sim}_{sid}.csv",
                SAMPLE_SIZES[sid - 1],
            )

            if prev_net is None:
                input_sz = X.shape[1]

            net = CustomNetwork(
                input_sz,
                LAYER_NODES_PER_SOURCE[sid - 1],
                DROPOUT_PER_SOURCE[sid - 1],
            )

            overlaps = partial_weight_transfer(prev_net, net) if prev_net else None
            if pos == 0:
                clamp_delta = None
            else:
                clamp_delta = (
                    CLAMP_DELTA_PER_SRC_SHUFFLE[sid - 1]
                    if overlaps and len(X) < prev_size
                    else None
                )

            net = train_model(net, X, y, EPOCHS, LEARNING_RATE, clamp_delta, overlaps)
            shuf_rec["train"].append(accuracy(net, X, y))
            shuf_rec["test"].append(accuracy(net, test_X, test_y))
            prev_net, prev_size = net, len(X)

        # 6-C ░ Pooled-data baseline
        pooled_pairs = [
            load_csv_pair(data_dir / f"trainX{sim}_{i}.csv", data_dir / f"trainY{sim}_{i}.csv")
            for i in range(1, NUM_SOURCES + 1)
        ]
        pooled_X = torch.cat([pair[0] for pair in pooled_pairs])
        pooled_y = torch.cat([pair[1] for pair in pooled_pairs])

        pooled_net = CustomNetwork(input_sz, POOLED_LAYER_NODES, POOLED_DROPOUT)
        pooled_net = train_model(pooled_net, pooled_X, pooled_y, EPOCHS, LEARNING_RATE)
        pooled_test = accuracy(pooled_net, test_X, test_y)
        pooled_train = accuracy(pooled_net, pooled_X, pooled_y)

        # 6-D ░ Store and print one-line simulation summary
        results.append(
            {
                "asc_train": asc_rec["train"],
                "asc_test": asc_rec["test"],
                "shuf_train": shuf_rec["train"],
                "shuf_test": shuf_rec["test"],
                "pooled_train": pooled_train,
                "pooled_test": pooled_test,
            }
        )

        print(
            f"[Sim {sim:02d}]  "
            f"ASC train: {[f'{a:.3f}' for a in asc_rec['train']]}  "
            f"| SHUF order {order} train: {[f'{a:.3f}' for a in shuf_rec['train']]}  "
            f"|| last ASC test {asc_rec['test'][-1]:.3f} "
            f"| last SHUF test {shuf_rec['test'][-1]:.3f} "
            f"| pooled test {pooled_test:.3f}"
        )

    results_df = pd.DataFrame(results)

    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / output_file, index=False)

    print("\nAverage last-source test (ASC)   : ", np.mean([r["asc_test"][-1] for r in results]).round(4))
    print("Average last-source test (SHUFF) : ", np.mean([r["shuf_test"][-1] for r in results]).round(4))
    print("Average pooled-data test         : ", np.mean([r["pooled_test"] for r in results]).round(4))
    print(f"\nSaved results to: {out_dir / output_file}")

    return results_df


# ────────────────────────────────────────────────────────────────────────
# 7 ░ Command-line interface
# ────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run incremental-training simulations with ascending, shuffled, and pooled-data baselines."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/sim1/m=5"),
        help="Directory containing trainX/trainY/testX/testY CSV files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/sim1/m=5"),
        help="Directory where the summary CSV will be saved.",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=DEFAULT_OUTPUT_FILE,
        help="Name of the output CSV file.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_simulation(args.data_dir, args.out_dir, args.output_file)
