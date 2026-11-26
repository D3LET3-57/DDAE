from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    layers = [
        ("Input\n256", "input"),
        ("Dense\n512\nReLU", "transfer"),
        ("Dense\n256\nReLU", "transfer"),
        ("Dense\n128\nReLU", "transfer"),
        ("Dense\n128\nReLU", "transfer"),
        ("Dense\n256\nReLU", "transfer"),
        ("Dense\n512\nReLU", "transfer"),
        ("Output\n256\nlinear", "output"),
    ]
    fig, ax = plt.subplots(figsize=(13, 3.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3)
    ax.axis("off")
    width, height = 1.35, 1.35
    for i, (label, kind) in enumerate(layers):
        x = 0.35 + i * 1.55
        y = 0.85
        color = {"input": "#d9edf7", "transfer": "#fcf8e3", "output": "#dff0d8"}[kind]
        edge = {"input": "#31708f", "transfer": "#8a6d3b", "output": "#3c763d"}[kind]
        box = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.06,rounding_size=0.08",
            linewidth=1.6, edgecolor=edge, facecolor=color,
        )
        ax.add_patch(box)
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=9)
        if i < len(layers) - 1:
            arrow = FancyArrowPatch(
                (x + width + 0.04, y + height / 2),
                (x + 1.55 - 0.04, y + height / 2),
                arrowstyle="-|>", mutation_scale=14, linewidth=1.2, color="#444444",
            )
            ax.add_patch(arrow)
    ax.text(6.5, 2.62, "Synthetic DDAE: 256-512-256-128-128-256-512-256 (608,256 parameters)",
            ha="center", fontsize=10)
    ax.text(6.5, 2.28, "Field DDAE: 512-512-256-128-128-256-512-512 (870,656 parameters); layers 2–6 transferred",
            ha="center", fontsize=9)
    ax.text(6.5, 0.35, "Yellow: transferable hidden layers. Field input/output layers are shape-mismatched.",
            ha="center", fontsize=9, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "architecture.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "architecture.png")


if __name__ == "__main__":
    main()
