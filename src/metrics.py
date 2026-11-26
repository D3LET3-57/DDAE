from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity


def _as2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x[None, :]
    if x.ndim != 2:
        raise ValueError("expected a 1D or 2D array")
    return x


def snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    noise = clean - estimate
    den = np.sum(noise ** 2)
    if den <= 1e-20:
        return float("inf")
    return float(10.0 * np.log10(np.sum(clean ** 2) / den))


def snr_improvement(clean: np.ndarray, noisy: np.ndarray, estimate: np.ndarray) -> float:
    return snr_db(clean, estimate) - snr_db(clean, noisy)


def pearson_corr(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)) + eps
    return float(np.sum(a * b) / den)


def ssim_section(clean: np.ndarray, estimate: np.ndarray) -> float:
    c = _as2d(clean)
    e = _as2d(estimate)
    data_range = float(max(c.max() - c.min(), e.max() - e.min(), 1e-12))
    return float(structural_similarity(c, e, data_range=data_range))


def psnr(clean: np.ndarray, estimate: np.ndarray) -> float:
    c = _as2d(clean)
    e = _as2d(estimate)
    data_range = float(max(c.max() - c.min(), e.max() - e.min(), 1e-12))
    mse = float(np.mean((c - e) ** 2))
    return float(10.0 * np.log10((data_range ** 2) / (mse + 1e-20)))


def nrmse(clean: np.ndarray, estimate: np.ndarray) -> float:
    c = _as2d(clean)
    e = _as2d(estimate)
    return float(np.linalg.norm(c - e) / (np.linalg.norm(c) + 1e-20))


def local_similarity(
    a: np.ndarray,
    b: np.ndarray,
    sigma: float = 8.0,
    eps: float = 1e-8,
) -> np.ndarray:
    a = _as2d(a)
    b = _as2d(b)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    mu_a = gaussian_filter(a, sigma=sigma, mode="nearest")
    mu_b = gaussian_filter(b, sigma=sigma, mode="nearest")
    cov = gaussian_filter(a * b, sigma=sigma, mode="nearest") - mu_a * mu_b
    var_a = gaussian_filter(a * a, sigma=sigma, mode="nearest") - mu_a ** 2
    var_b = gaussian_filter(b * b, sigma=sigma, mode="nearest") - mu_b ** 2
    den = np.sqrt(np.maximum(var_a, 0.0) * np.maximum(var_b, 0.0)) + eps
    return np.clip(cov / den, -1.0, 1.0)


def local_similarity_energy(
    a: np.ndarray,
    b: np.ndarray,
    sigma: float = 8.0,
) -> float:
    return float(np.mean(np.abs(local_similarity(a, b, sigma=sigma))))


def evaluate_denoising(
    clean: np.ndarray | None,
    noisy: np.ndarray,
    estimate: np.ndarray,
    sigma: float = 8.0,
) -> dict:
    result = {
        "ls_energy": local_similarity_energy(estimate, noisy - estimate, sigma=sigma),
        "corr_input_estimate": pearson_corr(noisy, estimate),
    }
    if clean is not None:
        result.update(
            {
                "input_snr_db": snr_db(clean, noisy),
                "output_snr_db": snr_db(clean, estimate),
                "snr_improvement_db": snr_improvement(clean, noisy, estimate),
                "corr_clean_estimate": pearson_corr(clean, estimate),
                "ssim": ssim_section(clean, estimate),
                "psnr_db": psnr(clean, estimate),
                "nrmse": nrmse(clean, estimate),
            }
        )
    return result
