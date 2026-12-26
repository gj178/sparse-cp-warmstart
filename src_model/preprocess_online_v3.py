"""Convert exact accepted-call captures into online-consistent v3 sequences.

Features are exactly what the v3 Fortran sees: evolving gmatinv_t, actual
DSTRAN, previous committed global stress/SDV, and Hencky strain reconstructed
from current DFGRD.  Targets are stress increments represented in that same
evolving crystal frame.  Initial GRU state is zero; no artificial frame0 is
prepended.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data_processed" / "online_v3"
CAP = BASE / "capture"


def stress_mat(v):
    m = np.zeros(v.shape[:-1] + (3, 3), dtype=np.float64)
    m[..., 0, 0], m[..., 1, 1], m[..., 2, 2] = v[..., 0], v[..., 1], v[..., 2]
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3]
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4]
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5]
    return m


def stress_vec(m):
    return np.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2],
                     m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]], axis=-1)


def eng_rotate(v, G):
    m = stress_mat(v)
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3] / 2
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4] / 2
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5] / 2
    r = G @ m @ np.swapaxes(G, -1, -2)
    return np.stack([r[..., 0, 0], r[..., 1, 1], r[..., 2, 2],
                     2 * r[..., 0, 1], 2 * r[..., 0, 2], 2 * r[..., 1, 2]], axis=-1)


def tensor_rotate(v, G):
    return stress_vec(G @ stress_mat(v) @ np.swapaxes(G, -1, -2))


def hessian_from_F(dfgrd1):
    # dfgrd1 columns are dfgrd1_11..31? CSV stores (1,1),(1,2),(1,3),(2,1)...
    # Fortran cap write: dfgrd1((k-1)/3+1, mod(k-1,3)+1), so row-major.
    F = dfgrd1.reshape(dfgrd1.shape[:-1] + (3, 3))
    C = F @ np.swapaxes(F, -1, -2)
    w, vec = np.linalg.eigh(C)
    w = np.maximum(w, 1e-30)
    return (vec * np.log(w)[..., None, :]) @ np.swapaxes(vec, -1, -2)


def convert(split, pid, truth_stress):
    d = pd.read_csv(CAP / split / f"{pid}.csv").sort_values(["kinc", "npt"])
    # Intel Fortran ES24.16 can emit underflowed values such as
    # "1.2345-322" without the E.  Pandas leaves those columns as strings.
    pat = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d{3})\s*$")
    for col in d.columns:
        if col in {"kinc", "kstep", "noel", "npt"}:
            continue
        if d[col].dtype == object or str(d[col].dtype) == "string":
            d[col] = d[col].map(lambda s: float(s) if not isinstance(s, str) else float(
                s if "e" in s.lower() else pat.sub(lambda m: m.group(1) + "e" + m.group(2), s)
            ))
    T = len(truth_stress) - 1
    assert len(d) == T * 8, (pid, len(d), T)
    assert np.array_equal(d.kinc.to_numpy(int), np.repeat(np.arange(1, T + 1), 8))
    assert np.array_equal(d.npt.to_numpy(int), np.tile(np.arange(1, 9), T))
    G = d[[f"prev_gmat{i}{j}" for i in range(1, 4) for j in range(1, 4)]].to_numpy(float).reshape(T, 8, 3, 3)
    prev = d[[f"prev_sigma{i}" for i in range(1, 7)]].to_numpy(float).reshape(T, 8, 6)
    dst = d[[f"dstran{i}" for i in range(1, 7)]].to_numpy(float).reshape(T, 8, 6)
    sdv = d[[f"prev_sdv{i}" for i in range(1, 13)]].to_numpy(float).reshape(T, 8, 12)
    F1 = d[[f"dfgrd1_{i}{j}" for i in range(1, 4) for j in range(1, 4)]].to_numpy(float).reshape(T, 8, 9)
    H = hessian_from_F(F1)
    le = np.stack([H[..., 0, 0], H[..., 1, 1], H[..., 2, 2],
                   2 * H[..., 0, 1], 2 * H[..., 0, 2], 2 * H[..., 1, 2]], axis=-1)
    ps = tensor_rotate(prev, G)
    lec = eng_rotate(le, G)
    dstc = eng_rotate(dst, G)
    raw = np.concatenate([ps, lec, dstc, sdv], axis=-1).astype(np.float32)
    dglobal = truth_stress[1:] - truth_stress[:-1]
    target = tensor_rotate(dglobal, G).astype(np.float32)
    return raw, target, G.astype(np.float32), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--output-base", default=str(BASE))
    args = ap.parse_args()
    outbase = Path(args.output_base)
    manifest = json.loads((ROOT / "configs" / "formal_manifest_v1.json").read_text())["trajectories"]
    summary = {"version": "online_consistent_v3", "splits": {}}
    for split in args.splits:
        cases = [r for r in manifest if r["split"] == split]
        if args.max_cases:
            cases = cases[:args.max_cases]
        outdir = outbase / split
        outdir.mkdir(parents=True, exist_ok=True)
        h5name = "training_dataset_v1.h5" if split == "train" else f"{split}_dataset_v1.h5"
        stats = []
        with h5py.File(ROOT / "data_raw" / "formal_v1" / split / h5name, "r") as src, \
             h5py.File(outdir / "online_v3_sequences.h5", "w") as dst:
            root = dst.create_group("trajectories")
            for ii, c in enumerate(cases):
                pid = c["trajectory_id"]
                truth = src["trajectories"][pid]["stress_ip"][:].astype(np.float64)
                raw, target, G, d = convert(split, pid, truth)
                grp = root.create_group(pid)
                grp.create_dataset("input_raw", data=raw)
                grp.create_dataset("target_raw", data=target)
                grp.create_dataset("G", data=G)
                grp.attrs["family"] = c["family"]
                # Captured statev stress should equal prior accepted ODB stress.
                prev_truth = truth[:-1]
                captured_prev = d[[f"prev_sigma{i}" for i in range(1, 7)]].to_numpy(float).reshape(len(truth) - 1, 8, 6)
                stats.append({"id": pid, "rows": len(d), "prev_stress_max_abs_diff_MPa": float(np.max(np.abs(captured_prev - prev_truth))),
                              "all_finite": bool(np.isfinite(raw).all() and np.isfinite(target).all())})
                if (ii + 1) % 20 == 0:
                    print("PREPROCESS_V3", split, ii + 1, "/", len(cases), flush=True)
        summary["splits"][split] = {"trajectories": len(cases), "rows": sum(x["rows"] for x in stats),
                                    "all_finite": all(x["all_finite"] for x in stats),
                                    "max_captured_prev_vs_odb_MPa": max(x["prev_stress_max_abs_diff_MPa"] for x in stats)}
        (outdir / "preprocess_summary.json").write_text(
            json.dumps({"summary": summary["splits"][split], "trajectories": stats}, indent=2), encoding="utf-8"
        )
    outbase.mkdir(parents=True, exist_ok=True)
    (outbase / "preprocess_all_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
