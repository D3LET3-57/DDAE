from __future__ import annotations

import numpy as np


def cosine_taper(n: int, taper_frac: float = 0.1) -> np.ndarray:
    w = np.ones(n, dtype=np.float32)
    k = int(max(0, min(n // 2, round(n * taper_frac))))
    if k > 0:
        t = np.linspace(0.0, np.pi / 2.0, k, dtype=np.float32)
        ramp = np.sin(t) ** 2
        w[:k] = ramp
        w[-k:] = ramp[::-1]
    return w


def _starts(mode: str, n_samples: int, window_size: int, hop: int | None) -> list[int]:
    if mode == "trace_mixing":
        return list(range(0, n_samples, window_size))
    if mode == "per_trace_cover":
        starts = list(range(0, max(n_samples - window_size, 0) + 1, window_size))
        if not starts:
            starts = [0]
        if starts[-1] + window_size < n_samples:
            starts.append(n_samples - window_size)
        return starts
    if mode == "per_trace_overlap":
        hop = window_size // 2 if hop is None else hop
        starts = list(range(0, max(n_samples - window_size, 0) + 1, hop))
        if not starts:
            starts = [0]
        if starts[-1] + window_size < n_samples:
            starts.append(n_samples - window_size)
        return starts
    raise ValueError(f"unknown window mode: {mode}")


def extract_windows(
    data: np.ndarray,
    window_size: int,
    mode: str = "per_trace_overlap",
    hop: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError("data must be 2D (n_traces, n_samples)")
    if window_size <= 0:
        raise ValueError("window_size must be positive")

    n_traces, n_samples = data.shape

    if mode == "trace_mixing":
        flat = data.reshape(-1)
        starts = _starts(mode, flat.size, window_size, hop)
        windows = np.zeros((len(starts), window_size), dtype=np.float32)
        weights = np.zeros_like(windows)
        for i, st in enumerate(starts):
            seg = flat[st:st + window_size]
            windows[i, :seg.size] = seg
            weights[i, :seg.size] = 1.0
        meta = {
            "mode": mode,
            "n_traces": n_traces,
            "n_samples": n_samples,
            "starts": np.asarray(starts, dtype=np.int64),
            "trace_idx": np.full(len(starts), -1, dtype=np.int64),
        }
        return windows, weights, meta

    starts = _starts(mode, n_samples, window_size, hop)
    windows = []
    weights = []
    trace_idx = []
    starts_all = []
    for tr in range(n_traces):
        for st in starts:
            seg = data[tr, st:st + window_size]
            win = np.zeros(window_size, dtype=np.float32)
            w = np.zeros(window_size, dtype=np.float32)
            win[:seg.size] = seg
            w[:seg.size] = 1.0
            windows.append(win)
            weights.append(w)
            trace_idx.append(tr)
            starts_all.append(st)
    meta = {
        "mode": mode,
        "n_traces": n_traces,
        "n_samples": n_samples,
        "starts": np.asarray(starts_all, dtype=np.int64),
        "trace_idx": np.asarray(trace_idx, dtype=np.int64),
    }
    return np.stack(windows), np.stack(weights), meta


def overlap_add(windows: np.ndarray, meta: dict, taper_frac: float = 0.1) -> np.ndarray:
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim != 2:
        raise ValueError("windows must be 2D (n_windows, window_size)")
    n_traces = int(meta["n_traces"])
    n_samples = int(meta["n_samples"])
    window_size = windows.shape[1]
    taper = np.maximum(cosine_taper(window_size, taper_frac), 1e-3)

    if meta["mode"] == "trace_mixing":
        acc = np.zeros(n_traces * n_samples, dtype=np.float32)
        wsum = np.zeros_like(acc)
        for win, st in zip(windows, meta["starts"]):
            n = min(window_size, acc.size - st)
            acc[st:st + n] += win[:n] * taper[:n]
            wsum[st:st + n] += taper[:n]
        out = acc / np.maximum(wsum, 1e-8)
        return out.reshape(n_traces, n_samples)

    acc = np.zeros((n_traces, n_samples), dtype=np.float32)
    wsum = np.zeros_like(acc)
    for win, tr, st in zip(windows, meta["trace_idx"], meta["starts"]):
        n = min(window_size, n_samples - st)
        acc[tr, st:st + n] += win[:n] * taper[:n]
        wsum[tr, st:st + n] += taper[:n]
    return acc / np.maximum(wsum, 1e-8)
