from __future__ import annotations

import numpy as np

from src.data import add_gaussian_noise


def ricker_wavelet(length: int = 81, dt: float = 0.002, f0: float = 25.0) -> np.ndarray:
    t = (np.arange(length) - length // 2) * dt
    a = (np.pi * f0 * t) ** 2
    w = (1.0 - 2.0 * a) * np.exp(-a)
    return (w / (np.max(np.abs(w)) + 1e-12)).astype(np.float32)


def _add_event(
    section: np.ndarray,
    wavelet: np.ndarray,
    t0: float,
    dip: float,
    amplitude: float,
) -> np.ndarray:
    n_traces, n_samples = section.shape
    half = len(wavelet) // 2
    for tr in range(n_traces):
        center = int(round(t0 + dip * tr))
        start = center - half
        end = start + len(wavelet)
        s = max(0, start)
        e = min(n_samples, end)
        if e <= s:
            continue
        w0 = s - start
        w1 = w0 + (e - s)
        section[tr, s:e] += amplitude * wavelet[w0:w1]
    return section


def generate_linear_events(
    n_traces: int = 48,
    n_samples: int = 496,
    dt: float = 0.002,
    f0: float = 25.0,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    section = np.zeros((n_traces, n_samples), dtype=np.float32)
    wavelet = ricker_wavelet(81, dt, f0)
    events = [
        (80.0, 0.55, 1.0),
        (150.0, -0.35, 0.9),
        (230.0, 0.25, 0.8),
        (310.0, -0.15, 0.7),
    ]
    for t0, dip, amp in events:
        section = _add_event(
            section,
            wavelet,
            t0 + rng.uniform(-5.0, 5.0),
            dip + rng.uniform(-0.02, 0.02),
            amp,
        )
    section /= np.max(np.abs(section)) + 1e-12
    return section


def make_synthetic_dataset(
    n_models: int = 100,
    n_traces: int = 48,
    n_samples: int = 496,
    snr_min: float = -20.0,
    snr_max: float = 20.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    clean = generate_linear_events(n_traces, n_samples, seed=seed)
    clean_models = np.repeat(clean[None, :, :], n_models, axis=0)
    noisy_models = np.empty_like(clean_models)
    snrs = rng.uniform(snr_min, snr_max, size=n_models)
    for i in range(n_models):
        noisy_models[i] = add_gaussian_noise(clean, float(snrs[i]), seed=seed + 1000 + i)
    return clean_models, noisy_models, snrs
