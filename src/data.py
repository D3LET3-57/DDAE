from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio

DEFAULT_SYN = Path("reference/ddae-original/DDAE_SYN.mat")
DEFAULT_FIELD = Path("reference/ddae-original/NEWREAL3_1.mat")


def load_ddae_syn(path: str | Path = DEFAULT_SYN) -> tuple[np.ndarray, np.ndarray]:
    mat = sio.loadmat(str(path))
    return (
        np.asarray(mat["d"], dtype=np.float32).T,
        np.asarray(mat["dn"], dtype=np.float32).T,
    )


def load_field(path: str | Path = DEFAULT_FIELD) -> dict:
    mat = sio.loadmat(str(path))
    return {
        "dn": np.asarray(mat["dn"], dtype=np.float32).T,
        "dn1": np.asarray(mat["dn1"], dtype=np.float32).T,
        "fxdecon": np.asarray(mat["fxdecon"], dtype=np.float32).T,
        "fxssa": np.asarray(mat["fxssa"], dtype=np.float32).T,
        "ma": float(mat["ma"][0, 0]),
    }


def add_gaussian_noise(clean: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    clean = np.asarray(clean, dtype=np.float32)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(clean.shape).astype(np.float32)
    signal_power = float(np.mean(clean ** 2))
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise *= np.sqrt(noise_power) / (np.std(noise) + 1e-12)
    return clean + noise


def snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    noise = clean - estimate
    den = np.sum(noise ** 2)
    if den <= 1e-20:
        return float("inf")
    return float(10.0 * np.log10(np.sum(clean ** 2) / den))


def split_traces(
    data: np.ndarray,
    val_frac: float = 0.2,
    test_frac: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.asarray(data)
    n_traces = data.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_traces)
    n_test = int(round(n_traces * test_frac))
    n_val = int(round(n_traces * val_frac))
    test = data[idx[:n_test]] if n_test else data[:0]
    val = data[idx[n_test:n_test + n_val]] if n_val else data[:0]
    train = data[idx[n_test + n_val:]]
    return train, val, test
