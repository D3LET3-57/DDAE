import numpy as np

from src.window import extract_windows, overlap_add


def test_trace_isolation():
    data = np.arange(5 * 100, dtype=np.float32).reshape(5, 100)
    windows, weights, meta = extract_windows(data, 32, mode="per_trace_cover")
    assert windows.shape[0] == 5 * 4
    assert set(meta["trace_idx"].tolist()) == set(range(5))
    for i, tr in enumerate(meta["trace_idx"]):
        st = int(meta["starts"][i])
        n = int(weights[i].sum())
        assert np.allclose(windows[i, :n], data[tr, st:st + n])


def test_overlap_add_reconstructs_all_modes():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(3, 100)).astype(np.float32)
    for mode in ("per_trace_cover", "per_trace_overlap", "trace_mixing"):
        windows, weights, meta = extract_windows(data, 32, mode=mode)
        rec = overlap_add(windows, meta)
        assert rec.shape == data.shape
        assert np.allclose(rec, data, atol=1e-4)


def test_window_counts():
    data = np.zeros((2, 496), dtype=np.float32)
    _, _, meta = extract_windows(data, 256, mode="per_trace_cover")
    assert len(meta["starts"]) == 4
    _, _, meta = extract_windows(data, 256, mode="per_trace_overlap")
    assert len(meta["starts"]) == 6
    _, _, meta = extract_windows(data, 256, mode="trace_mixing")
    assert len(meta["starts"]) == 4
