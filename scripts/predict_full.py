from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data import add_gaussian_noise
from src.metrics import (
    evaluate_denoising,
    local_similarity_energy,
    pearson_corr,
    snr_db,
    snr_improvement,
)
from src.models import build_ddae
from src.train import load_config
from src.window import extract_windows, overlap_add


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    experiment = config["experiment"]
    results_dir = Path(config.get("results_dir", "results"))
    predictions_dir = results_dir / "predictions"
    metrics_dir = results_dir / "metrics"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    array = np.load(config["data_path"]).astype(np.float32)
    original_shape = array.shape
    flat = array.reshape(-1, array.shape[-1]) if array.ndim == 3 else array

    noise_snr = config.get("noise_snr_db")
    if noise_snr is not None:
        clean = flat
        noisy = add_gaussian_noise(flat, float(noise_snr), seed=int(config.get("seed", 42)))
    else:
        clean = None
        noisy = flat

    windows, _, meta = extract_windows(
        noisy,
        int(config["window_size"]),
        mode=config["window_mode"],
        hop=config.get("hop"),
    )
    model = build_ddae(
        int(config["window_size"]),
        hidden_sizes=tuple(int(x) for x in config.get("hidden_sizes", [512, 256, 128, 128, 256, 512])),
        output_activation=config.get("output_activation", "linear"),
        name=experiment,
    )
    weights = args.weights or str(results_dir / "weights" / f"{experiment}_best.weights.h5")
    model.load_weights(weights)
    prediction = model.predict(windows, batch_size=int(config["batch_size"]), verbose=0)
    estimate = overlap_add(prediction, meta)

    if array.ndim == 3:
        estimate = estimate.reshape(original_shape)
        noisy_full = noisy.reshape(original_shape)
        clean_full = clean.reshape(original_shape) if clean is not None else None
    else:
        noisy_full = noisy
        clean_full = clean

    residual = noisy_full - estimate
    np.save(predictions_dir / f"{experiment}_full_estimate.npy", estimate.astype(np.float32))
    np.save(predictions_dir / f"{experiment}_full_noisy.npy", noisy_full.astype(np.float32))
    np.save(predictions_dir / f"{experiment}_full_residual.npy", residual.astype(np.float32))
    if clean_full is not None:
        np.save(predictions_dir / f"{experiment}_full_clean.npy", clean_full.astype(np.float32))

    if estimate.ndim == 3:
        if clean_full is not None:
            metrics = {
                "input_snr_db": snr_db(clean_full, noisy_full),
                "output_snr_db": snr_db(clean_full, estimate),
                "snr_improvement_db": snr_improvement(clean_full, noisy_full, estimate),
                "corr_clean_estimate": pearson_corr(clean_full, estimate),
                "corr_input_estimate": pearson_corr(noisy_full, estimate),
            }
        else:
            metrics = {"corr_input_estimate": pearson_corr(noisy_full, estimate)}
        slices = [local_similarity_energy(estimate[i], residual[i]) for i in range(estimate.shape[0])]
        metrics["ls_energy"] = float(np.mean(slices))
    else:
        metrics = evaluate_denoising(clean_full, noisy_full, estimate)
        metrics["ls_energy"] = local_similarity_energy(estimate, residual)
    metrics.update({"experiment": experiment, "full": True, "weights": weights})
    with open(metrics_dir / f"{experiment}_full_metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
