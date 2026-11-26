from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import segyio

ROOT = Path(__file__).resolve().parents[1]
OPEN = ROOT / "data" / "open"
OUT = ROOT / "data" / "processed" / "open"
OUT.mkdir(parents=True, exist_ok=True)

VOLVE = OPEN / "volve" / "ST0202R08_PS_PSDM_RAW_PP_TIME.MIG_RAW.POST_Stack.3D.JS-017534.segy"
STRATTON = OPEN / "stratton" / "Stratton3D_32bit.sgy"
MARMOUSI = OPEN / "marmousi2" / "extracted" / "NMOstack_time.segy"
F3 = OPEN / "f3" / "Seismic_data.sgy"


def normalize(data: np.ndarray) -> tuple[np.ndarray, float]:
    scale = float(np.percentile(np.abs(data), 99.9))
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.max(np.abs(data)))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return (data / scale).astype(np.float32), scale


def save(name: str, data: np.ndarray, meta: dict) -> dict:
    data, scale = normalize(data)
    path = OUT / f"{name}.npy"
    np.save(path, data)
    info = {
        "file": str(path.relative_to(ROOT)),
        "shape": list(data.shape),
        "dtype": str(data.dtype),
        "normalization_scale": scale,
        **meta,
    }
    print(name, data.shape, "scale", scale)
    return info


def prepare_volve() -> dict:
    with segyio.open(VOLVE, "r") as f:
        cube = segyio.tools.cube(f)
        ilines = np.asarray(f.ilines)
        xlines = np.asarray(f.xlines)
        dt_ms = float(f.samples[1] - f.samples[0])
    il0, il1 = 60, 124
    xl0, xl1 = 120, 184
    t0, t1 = 200, 712
    crop3d = cube[il0:il1, xl0:xl1, t0:t1]
    line3d = cube[96, :, t0:t1]
    meta = {
        "dataset": "volve",
        "source": str(VOLVE.relative_to(ROOT)),
        "license": "Equinor Open Data Licence",
        "citation": "Equinor Volve data set (OSDU open test data mirror)",
        "dt_ms": dt_ms,
        "crop_3d": {
            "inline_index": [il0, il1],
            "crossline_index": [xl0, xl1],
            "samples": [t0, t1],
            "inline_values": [int(ilines[il0]), int(ilines[il1 - 1])],
            "crossline_values": [int(xlines[xl0]), int(xlines[xl1 - 1])],
        },
        "crop_2d": {
            "inline_index": 96,
            "inline_value": int(ilines[96]),
            "samples": [t0, t1],
            "n_traces": int(cube.shape[1]),
        },
    }
    files = {
        "volve_3d": save("volve_3d", crop3d, meta),
        "volve_2d": save("volve_2d", line3d, meta),
    }
    return {"dataset": "volve", "meta": meta, "files": files}


def prepare_stratton() -> dict:
    with segyio.open(STRATTON, "r", ignore_geometry=True) as f:
        n_traces = f.tracecount
        n_samples = len(f.samples)
        dt_ms = float(f.samples[1] - f.samples[0])
        field = f.attributes(segyio.TraceField.FieldRecord)[:]
        cdp = f.attributes(segyio.TraceField.CDP)[:]
        flat = np.empty((n_traces, n_samples), dtype=np.float32)
        for i in range(n_traces):
            flat[i] = f.trace[i]
    n_lines = len(np.unique(field))
    n_cdps = len(np.unique(cdp))
    if n_lines * n_cdps != n_traces:
        raise ValueError("Stratton trace count does not match line/CDP product")
    if not (np.all(field[:n_cdps] == field[0]) and np.all(np.diff(cdp[:n_cdps]) > 0)):
        raise ValueError("unexpected Stratton trace ordering")
    cube = flat.reshape(n_lines, n_cdps, n_samples)
    l0, l1 = 100, 164
    c0, c1 = 60, 124
    t0, t1 = 300, 812
    crop3d = cube[l0:l1, c0:c1, t0:t1]
    line2d = cube[150, :, t0:t1]
    meta = {
        "dataset": "stratton",
        "source": str(STRATTON.relative_to(ROOT)),
        "license": "Public domain/non-proprietary; acknowledge Bureau of Economic Geology, UT Austin, and SEG Wiki",
        "dt_ms": dt_ms,
        "crop_3d": {
            "line_index": [l0, l1],
            "cdp_index": [c0, c1],
            "samples": [t0, t1],
        },
        "crop_2d": {
            "line_index": 150,
            "samples": [t0, t1],
            "n_traces": int(n_cdps),
        },
    }
    files = {
        "stratton_3d": save("stratton_3d", crop3d, meta),
        "stratton_2d": save("stratton_2d", line2d, meta),
    }
    return {"dataset": "stratton", "meta": meta, "files": files}


def prepare_marmousi2() -> dict:
    with segyio.open(MARMOUSI, "r", ignore_geometry=True) as f:
        n_traces = f.tracecount
        n_samples = len(f.samples)
        dt_ms = float(f.samples[1] - f.samples[0])
        flat = np.empty((n_traces, n_samples), dtype=np.float32)
        for i in range(n_traces):
            flat[i] = f.trace[i]
    alive = ~np.all(flat == 0, axis=1)
    live = flat[alive]
    t0, t1 = 0, n_samples
    section = live[:, t0:t1]
    meta = {
        "dataset": "marmousi2",
        "source": str(MARMOUSI.relative_to(ROOT)),
        "license": "Open/CC-BY-4.0; cite Martin et al. (2006) and University of Houston AGL",
        "dt_ms": dt_ms,
        "n_live_traces": int(live.shape[0]),
        "n_dead_traces_removed": int(n_traces - live.shape[0]),
        "crop_2d": {"samples": [t0, t1], "n_traces": int(live.shape[0])},
    }
    files = {"marmousi2_2d": save("marmousi2_2d", section, meta)}
    return {"dataset": "marmousi2", "meta": meta, "files": files}


def prepare_f3() -> dict:
    with segyio.open(F3, "r", ignore_geometry=True) as f:
        n_samples = len(f.samples)
        dt_ms = float(f.samples[1] - f.samples[0])
        il = f.attributes(segyio.TraceField.INLINE_3D)[:]
        xl = f.attributes(segyio.TraceField.CROSSLINE_3D)[:]
        i0, i1 = 300, 364
        x0, x1 = 600, 664
        mask3d = (il >= i0) & (il < i1) & (xl >= x0) & (xl < x1)
        trace_idx = np.where(mask3d)[0]
        linear_idx = (il[mask3d] - i0) * (x1 - x0) + (xl[mask3d] - x0)
        cube = np.zeros((i1 - i0, x1 - x0, n_samples), dtype=np.float32)
        flat_cube = cube.reshape(-1, n_samples)
        for k, tr in enumerate(trace_idx):
            flat_cube[int(linear_idx[k])] = f.trace[int(tr)]
        line_mask = (il == 330) & (xl >= 300) & (xl <= 900)
        line_idx = np.where(line_mask)[0]
        order = np.argsort(xl[line_mask])
        line = np.stack([f.trace[int(t)] for t in line_idx[order]])
    t0, t1 = 0, n_samples
    meta = {
        "dataset": "f3",
        "source": str(F3.relative_to(ROOT)),
        "original_archive": "../F3_Demo_2023.zip",
        "license": "CC BY-SA 3.0; acknowledge dGB Earth Sciences/TerraNubis and NAM/NLOG",
        "dt_ms": dt_ms,
        "crop_3d": {
            "inline_values": [i0, i1 - 1],
            "crossline_values": [x0, x1 - 1],
            "samples": [t0, t1],
            "n_traces": int(mask3d.sum()),
        },
        "crop_2d": {
            "inline_value": 330,
            "crossline_values": [300, 900],
            "samples": [t0, t1],
            "n_traces": int(line.shape[0]),
        },
    }
    files = {
        "f3_3d": save("f3_3d", cube[:, :, t0:t1], meta),
        "f3_2d": save("f3_2d", line[:, t0:t1], meta),
    }
    return {"dataset": "f3", "meta": meta, "files": files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["volve", "stratton", "marmousi2", "f3", "all"],
        default="all",
    )
    args = parser.parse_args()
    records = []
    if args.dataset in ("volve", "all"):
        records.append(prepare_volve())
    if args.dataset in ("stratton", "all"):
        records.append(prepare_stratton())
    if args.dataset in ("marmousi2", "all"):
        records.append(prepare_marmousi2())
    if args.dataset in ("f3", "all"):
        records.append(prepare_f3())
    with open(OUT / "metadata.json", "w") as handle:
        json.dump(records, handle, indent=2)
    print("wrote", OUT / "metadata.json")


if __name__ == "__main__":
    main()
