from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import local_similarity

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results" / "predictions"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TWO_D = [
    "open_f3_2d",
    "open_volve_2d",
    "open_stratton_2d",
    "open_marmousi2_2d",
]
THREE_D = [
    "open_f3_3d",
    "open_volve_3d",
    "open_stratton_3d",
]


def panel_2d(name: str) -> None:
    estimate = np.load(PRED / f"{name}_full_estimate.npy")
    noisy = np.load(PRED / f"{name}_full_noisy.npy")
    residual = np.load(PRED / f"{name}_full_residual.npy")
    clean_path = PRED / f"{name}_full_clean.npy"
    clean = np.load(clean_path) if clean_path.exists() else None
    ls = local_similarity(estimate, residual)
    vmin = float(np.percentile(noisy, 2))
    vmax = float(np.percentile(noisy, 98))
    panels = []
    if clean is not None:
        panels.append((clean, "Clean"))
    panels.extend([(noisy, "Noisy"), (estimate, "DDAE"), (residual, "Residual")])
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(3.1 * (len(panels) + 1), 4.2), sharey=True)
    for ax, (data, label) in zip(axes[:-1], panels):
        im = ax.imshow(data.T, aspect="auto", cmap="seismic", vmin=vmin, vmax=vmax)
        ax.set_title(label)
        ax.set_xlabel("Trace")
    axes[0].set_ylabel("Sample")
    im = axes[-1].imshow(ls.T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    axes[-1].set_title("Local similarity")
    axes[-1].set_xlabel("Trace")
    fig.colorbar(im, ax=axes[-1], fraction=0.046, pad=0.04)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}_panel.png", dpi=200)
    plt.close(fig)


def panel_3d(name: str) -> None:
    estimate = np.load(PRED / f"{name}_full_estimate.npy")
    noisy = np.load(PRED / f"{name}_full_noisy.npy")
    residual = np.load(PRED / f"{name}_full_residual.npy")
    i = noisy.shape[0] // 2
    j = noisy.shape[1] // 2
    t = noisy.shape[2] // 2
    slices = [
        (noisy[i, :, :], estimate[i, :, :], residual[i, :, :], f"Inline {i}"),
        (noisy[:, j, :], estimate[:, j, :], residual[:, j, :], f"Crossline {j}"),
        (noisy[:, :, t], estimate[:, :, t], residual[:, :, t], f"Time slice {t}"),
    ]
    vmin = float(np.percentile(noisy, 2))
    vmax = float(np.percentile(noisy, 98))
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for col, (nsl, esl, rsl, label) in enumerate(slices):
        for row, (data, title) in enumerate([(nsl, "Noisy"), (esl, "DDAE"), (rsl, "Residual")]):
            ax = axes[row, col]
            im = ax.imshow(data.T if data.ndim == 2 else data, aspect="auto", cmap="seismic", vmin=vmin, vmax=vmax)
            ax.set_title(f"{label}: {title}")
            if row == 2:
                ax.set_xlabel("Trace / crossline")
            if col == 0:
                ax.set_ylabel("Sample / inline")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    fig.suptitle(name)
    fig.savefig(FIG / f"{name}_panel.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    for name in TWO_D:
        panel_2d(name)
        print("wrote", name)
    for name in THREE_D:
        panel_3d(name)
        print("wrote", name)


if __name__ == "__main__":
    main()
