from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load(name: str) -> dict:
    return json.load(open(METRICS / name))


def main() -> None:
    linear = load("synthetic_paper100_metrics.json")
    relu = load("synthetic_paper100_relu_metrics.json")
    field = load("field_notebook_full_field_comparison.json")
    open_names = [
        ("F3 2D", "open_f3_2d_metrics.json"),
        ("F3 3D", "open_f3_3d_metrics.json"),
        ("Volve 2D", "open_volve_2d_metrics.json"),
        ("Volve 3D", "open_volve_3d_metrics.json"),
        ("Stratton 2D", "open_stratton_2d_metrics.json"),
        ("Stratton 3D", "open_stratton_3d_metrics.json"),
        ("Marmousi2", "open_marmousi2_2d_metrics.json"),
    ]
    open_vals = [load(f)["ls_energy"] for _, f in open_names]
    open_labels = [n for n, _ in open_names]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.bar(["Linear", "ReLU"], [linear["output_snr_db"], relu["output_snr_db"]], color=["#4c72b0", "#c44e52"])
    ax.set_ylabel("Output S/N (dB)")
    ax.set_title("Synthetic 100-model output S/N")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[0, 1]
    labels = ["DDAE", "f-x deconv", "f-x SSA", "Paper DDAE"]
    vals = [field["dadae_ls_energy"], field["fxdecon_ls_energy"], field["fxssa_ls_energy"], 0.084]
    ax.bar(labels, vals, color=["#4c72b0", "#dd8452", "#55a868", "#8172b2"])
    ax.set_ylabel("Local-similarity energy")
    ax.set_title("Field example 2")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 0]
    ax.bar(open_labels, open_vals, color="#4c72b0")
    ax.set_ylabel("Local-similarity energy")
    ax.set_title("Open-data held-out sections")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 1]
    labels = ["Transfer", "Random init", "MSE self"]
    vals = [0.300, 0.299, 0.031]
    ax.bar(labels, vals, color=["#4c72b0", "#55a868", "#c44e52"])
    ax.set_ylabel("Residual RMS ratio")
    ax.set_title("Field ablations")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG / "summary_bars.png", dpi=220)
    plt.close(fig)
    print("wrote", FIG / "summary_bars.png")


if __name__ == "__main__":
    main()
