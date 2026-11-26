from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import evaluate_denoising, local_similarity, local_similarity_energy
from src.models import build_ddae
from src.train import load_config, prepare_windows, split_dataset
from src.window import overlap_add


def per_model_metrics(
    estimate: np.ndarray,
    clean: np.ndarray,
    noisy: np.ndarray,
    snrs: np.ndarray,
    n_traces: int,
) -> pd.DataFrame:
    n_models = clean.shape[0] // n_traces
    n_samples = clean.shape[1]
    est = estimate.reshape(n_models, n_traces, n_samples)
    cln = clean.reshape(n_models, n_traces, n_samples)
    nse = noisy.reshape(n_models, n_traces, n_samples)
    rows = []
    for i in range(n_models):
        row = evaluate_denoising(cln[i], nse[i], est[i])
        row["model"] = i
        row["target_snr_db"] = float(snrs[i])
        rows.append(row)
    return pd.DataFrame(rows)


def plot_snr_curve(frame: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(frame["target_snr_db"], frame["input_snr_db"], s=18, label="Input")
    ax.scatter(frame["target_snr_db"], frame["output_snr_db"], s=18, label="DDAE output")
    lo = min(frame["target_snr_db"].min(), frame["input_snr_db"].min(), frame["output_snr_db"].min())
    hi = max(frame["target_snr_db"].max(), frame["input_snr_db"].max(), frame["output_snr_db"].max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="Identity")
    ax.set_xlabel("Target input S/N (dB)")
    ax.set_ylabel("Measured S/N (dB)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_model_panel(
    clean: np.ndarray,
    noisy: np.ndarray,
    estimate: np.ndarray,
    path: Path,
    title: str,
) -> None:
    residual = noisy - estimate
    ls = local_similarity(estimate, residual)
    vmin = float(np.percentile(noisy, 2))
    vmax = float(np.percentile(noisy, 98))
    fig, axes = plt.subplots(1, 5, figsize=(15, 4), sharey=True)
    panels = [
        (clean, "Clean", vmin, vmax),
        (noisy, "Noisy", vmin, vmax),
        (estimate, "DDAE", vmin, vmax),
        (residual, "Residual", vmin, vmax),
        (ls, "Local similarity", -1.0, 1.0),
    ]
    for ax, (data, label, lo, hi) in zip(axes, panels):
        im = ax.imshow(data.T, aspect="auto", cmap="seismic" if label != "Local similarity" else "RdBu_r", vmin=lo, vmax=hi)
        ax.set_title(label)
        ax.set_xlabel("Trace")
        if label == "Local similarity":
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes[0].set_ylabel("Sample")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_field_comparison(
    noisy: np.ndarray,
    estimate: np.ndarray,
    fxdecon: np.ndarray,
    fxssa: np.ndarray,
    path: Path,
    title: str,
) -> None:
    methods = [
        ("DDAE", estimate),
        ("f-x deconv", fxdecon),
        ("f-x SSA", fxssa),
    ]
    vmin = float(np.percentile(noisy, 2))
    vmax = float(np.percentile(noisy, 98))
    fig, axes = plt.subplots(3, 3, figsize=(12, 11), sharex=True, sharey=True)
    for row, (name, denoised) in enumerate(methods):
        residual = noisy - denoised
        ls = local_similarity(denoised, residual)
        panels = [
            (denoised, "Denoised", "seismic", vmin, vmax),
            (residual, "Removed noise", "seismic", vmin, vmax),
            (ls, "Local similarity", "RdBu_r", -1.0, 1.0),
        ]
        for col, (data, label, cmap, lo, hi) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(data.T, aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
            ax.set_title(f"{name}: {label}")
            if row == 2:
                ax.set_xlabel("Trace")
            if col == 0:
                ax.set_ylabel("Sample")
            if col == 2:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--experiment", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    experiment = args.experiment or config["experiment"]
    results_dir = Path(config.get("results_dir", "results"))
    metrics_dir = results_dir / "metrics"
    predictions_dir = results_dir / "predictions"
    figures_dir = results_dir / "figures"
    for path in (metrics_dir, predictions_dir, figures_dir):
        path.mkdir(parents=True, exist_ok=True)

    data = split_dataset(config)
    if data["x_test"].size > 0:
        split = "test"
    elif data["x_val"].size > 0:
        split = "val"
    else:
        split = "train"
    x_eval = data[f"x_{split}"]
    x_windows, _, meta = prepare_windows(x_eval, config)
    model = build_ddae(
        int(config["window_size"]),
        hidden_sizes=tuple(int(x) for x in config.get("hidden_sizes", [512, 256, 128, 128, 256, 512])),
        output_activation=config.get("output_activation", "linear"),
        name=experiment,
    )
    weights = args.weights or str(results_dir / "weights" / f"{experiment}_best.weights.h5")
    model.load_weights(weights)
    prediction = model.predict(x_windows, batch_size=int(config["batch_size"]), verbose=0)
    estimate = overlap_add(prediction, meta)

    if split == "test":
        clean = data["clean_test"]
        noisy = data["noisy_test"]
    elif split == "val":
        clean = data["y_val"] if data["is_synthetic"] else None
        noisy = data["x_val"]
    else:
        clean = data["y_train"] if data["is_synthetic"] else None
        noisy = data["x_train"]

    metrics = evaluate_denoising(clean, noisy, estimate)
    metrics.update({"experiment": experiment, "split": split, "weights": weights})
    with open(metrics_dir / f"{experiment}_eval_metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)
    np.save(predictions_dir / f"{experiment}_estimate.npy", estimate.astype(np.float32))
    np.save(predictions_dir / f"{experiment}_noisy.npy", noisy.astype(np.float32))
    if clean is not None:
        np.save(predictions_dir / f"{experiment}_clean.npy", clean.astype(np.float32))

    if config["dataset"] == "field":
        field = data["field"]
        ma = float(field["ma"])
        fxdecon = field["fxdecon"] / ma
        fxssa = field["fxssa"] / ma
        comparison = {
            "dadae_ls_energy": float(metrics["ls_energy"]),
            "fxdecon_ls_energy": local_similarity_energy(fxdecon, field["dn1"] - fxdecon),
            "fxssa_ls_energy": local_similarity_energy(fxssa, field["dn1"] - fxssa),
        }
        with open(metrics_dir / f"{experiment}_field_comparison.json", "w") as handle:
            json.dump(comparison, handle, indent=2)
        plot_field_comparison(
            field["dn1"],
            estimate,
            fxdecon,
            fxssa,
            figures_dir / f"{experiment}_field_panels.png",
            "Field example 2: DDAE vs benchmarks",
        )
        print(json.dumps(comparison, indent=2))

    if data["is_synthetic"] and "snrs_test" in data and split == "test":
        snrs = np.asarray(data["snrs_test"], dtype=np.float32)
        frame = per_model_metrics(
            estimate,
            clean,
            noisy,
            snrs,
            int(config.get("n_traces", 48)),
        )
        frame.to_csv(metrics_dir / f"{experiment}_per_model.csv", index=False)
        summary = {
            "input_snr_mean_db": float(frame["input_snr_db"].mean()),
            "output_snr_mean_db": float(frame["output_snr_db"].mean()),
            "output_snr_std_db": float(frame["output_snr_db"].std()),
            "improvement_mean_db": float(frame["snr_improvement_db"].mean()),
            "improvement_std_db": float(frame["snr_improvement_db"].std()),
            "corr_mean": float(frame["corr_clean_estimate"].mean()),
            "ssim_mean": float(frame["ssim"].mean()),
            "ls_energy_mean": float(frame["ls_energy"].mean()),
        }
        with open(metrics_dir / f"{experiment}_per_model_summary.json", "w") as handle:
            json.dump(summary, handle, indent=2)
        plot_snr_curve(
            frame,
            figures_dir / f"{experiment}_snr_curve.png",
            "DDAE S/N versus input S/N",
        )
        target = float(frame.iloc[(frame["target_snr_db"] + 6.67).abs().argmin()]["target_snr_db"])
        idx = int(frame.iloc[(frame["target_snr_db"] - target).abs().argmin()]["model"])
        est = estimate.reshape(-1, int(config.get("n_traces", 48)), estimate.shape[-1])
        cln = clean.reshape(est.shape)
        nse = noisy.reshape(est.shape)
        plot_model_panel(
            cln[idx],
            nse[idx],
            est[idx],
            figures_dir / f"{experiment}_model_{idx}.png",
            f"Model {idx}, target S/N {target:.2f} dB",
        )
        print(json.dumps(summary, indent=2))

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
