from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import (
    local_similarity_energy,
    nrmse,
    pearson_corr,
    psnr,
    snr_db,
    snr_improvement,
    ssim_section,
)

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results" / "predictions"
FIG = ROOT / "figures"
METRICS = ROOT / "results" / "metrics"
FIG.mkdir(parents=True, exist_ok=True)
METRICS.mkdir(parents=True, exist_ok=True)

clean = np.load(PRED / "open_marmousi2_2d_clean.npy")
noisy = np.load(PRED / "open_marmousi2_2d_noisy.npy")
estimate = np.load(PRED / "open_marmousi2_2d_estimate.npy")

input_noise = noisy - clean
error = estimate - clean
noise_rms = float(np.sqrt(np.mean(input_noise ** 2)))
error_rms = float(np.sqrt(np.mean(error ** 2)))
noise_ratio = float(error_rms / (noise_rms + 1e-12))
noise_removed = float(1.0 - noise_ratio)

input_snr_trace = []
output_snr_trace = []
ratio_trace = []
corr_trace = []
for i in range(clean.shape[0]):
    n_i = noisy[i] - clean[i]
    e_i = estimate[i] - clean[i]
    input_snr_trace.append(
        10.0 * np.log10(np.sum(clean[i] ** 2) / (np.sum(n_i ** 2) + 1e-20))
    )
    output_snr_trace.append(
        10.0 * np.log10(np.sum(clean[i] ** 2) / (np.sum(e_i ** 2) + 1e-20))
    )
    ratio_trace.append(
        np.sqrt(np.mean(e_i ** 2)) / (np.sqrt(np.mean(n_i ** 2)) + 1e-12)
    )
    corr_trace.append(
        np.corrcoef(clean[i].ravel(), estimate[i].ravel())[0, 1]
    )

input_snr_trace = np.asarray(input_snr_trace)
output_snr_trace = np.asarray(output_snr_trace)
ratio_trace = np.asarray(ratio_trace)
corr_trace = np.asarray(corr_trace)

summary = {
    "dataset": "marmousi2_2d_held_out",
    "n_traces": int(clean.shape[0]),
    "n_samples": int(clean.shape[1]),
    "input_snr_db": snr_db(clean, noisy),
    "output_snr_db": snr_db(clean, estimate),
    "snr_improvement_db": snr_improvement(clean, noisy, estimate),
    "ssim": ssim_section(clean, estimate),
    "psnr_db": psnr(clean, estimate),
    "nrmse": nrmse(clean, estimate),
    "correlation_clean_estimate": pearson_corr(clean, estimate),
    "ls_energy": local_similarity_energy(estimate, noisy - estimate),
    "input_noise_rms": noise_rms,
    "residual_error_rms": error_rms,
    "noise_reduction_ratio": noise_ratio,
    "noise_removed_fraction": noise_removed,
    "per_trace_input_snr_mean_db": float(input_snr_trace.mean()),
    "per_trace_input_snr_median_db": float(np.median(input_snr_trace)),
    "per_trace_output_snr_mean_db": float(output_snr_trace.mean()),
    "per_trace_output_snr_median_db": float(np.median(output_snr_trace)),
    "per_trace_output_snr_std_db": float(output_snr_trace.std()),
    "per_trace_output_snr_min_db": float(output_snr_trace.min()),
    "per_trace_output_snr_max_db": float(output_snr_trace.max()),
    "noise_ratio_mean": float(ratio_trace.mean()),
    "noise_ratio_median": float(np.median(ratio_trace)),
    "noise_ratio_p10": float(np.percentile(ratio_trace, 10)),
    "noise_ratio_p90": float(np.percentile(ratio_trace, 90)),
    "per_trace_corr_mean": float(corr_trace.mean()),
    "per_trace_corr_median": float(np.median(corr_trace)),
}
with open(METRICS / "marmousi2_noise_stats.json", "w") as handle:
    json.dump(summary, handle, indent=2)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
ax = axes[0]
ax.scatter(input_snr_trace, output_snr_trace, s=12, alpha=0.65, color="#4c72b0")
lo = min(input_snr_trace.min(), output_snr_trace.min())
hi = max(input_snr_trace.max(), output_snr_trace.max())
ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="Identity")
ax.set_xlabel("Per-trace input S/N (dB)")
ax.set_ylabel("Per-trace output S/N (dB)")
ax.set_title("Improvement across held-out traces")
ax.grid(True, alpha=0.3)
ax.legend()

ax = axes[1]
ax.hist(ratio_trace, bins=30, color="#55a868", alpha=0.8, edgecolor="white")
for value, label, color in [
    (np.median(ratio_trace), "median", "k"),
    (np.percentile(ratio_trace, 10), "p10", "#c44e52"),
    (np.percentile(ratio_trace, 90), "p90", "#8172b2"),
]:
    ax.axvline(value, color=color, lw=1.5, label=f"{label} = {value:.3f}")
ax.set_xlabel("Noise-reduction ratio  ||e|| / ||n||")
ax.set_ylabel("Number of traces")
ax.set_title("Fraction of noise RMS remaining")
ax.grid(True, alpha=0.3)
ax.legend()
fig.suptitle("Marmousi2 controlled-noise test (held-out traces)")
fig.tight_layout()
fig.savefig(FIG / "marmousi2_noise_stats.png", dpi=220)
fig.savefig(ROOT / "results" / "figures" / "marmousi2_noise_stats.png", dpi=220)
plt.close(fig)

print(json.dumps(summary, indent=2))
print("wrote", FIG / "marmousi2_noise_stats.png")
