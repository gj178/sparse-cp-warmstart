"""Compare all principal Abaqus field histories between two ODB files.

Run with Abaqus Python:
  abaqus python compare_odb_arrays.py --a first.odb --b second.odb --out report.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from abaqusConstants import INTEGRATION_POINT, NODAL
from odbAccess import openOdb


def collect(path: str):
    odb = openOdb(path, readOnly=True)
    out = {}
    times = []
    for step_name, step in odb.steps.items():
        frames = []
        for frame in step.frames:
            if not times:
                print("FIRST_FRAME_FIELD_KEYS", list(frame.fieldOutputs.keys()))
            times.append(float(frame.frameValue))
            row = {}
            keys = list(frame.fieldOutputs.keys())
            for name in ("S", "LE", "PE", "PEEQ", "U", "RF"):
                if name in keys:
                    position = NODAL if name in ("U", "RF") else INTEGRATION_POINT
                    subset = frame.fieldOutputs[name].getSubset(position=position)
                    row[name] = np.asarray([value.data for value in subset.values], dtype=float)
            sdv_names = sorted(key for key in keys if key.upper().startswith("SDV"))
            if sdv_names:
                columns = []
                for name in sdv_names:
                    subset = frame.fieldOutputs[name].getSubset(position=INTEGRATION_POINT)
                    raw = np.asarray([value.data for value in subset.values], dtype=float)
                    columns.append(raw.reshape(len(subset.values), -1))
                row["SDV"] = np.concatenate(columns, axis=1)
            frames.append(row)
        out[step_name] = frames
    odb.close()
    return out, np.asarray(times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    a, ta = collect(args.a)
    b, tb = collect(args.b)
    if set(a) != set(b):
        raise RuntimeError("step sets differ")
    report = {"files": [args.a, args.b], "max_abs_diff": {}, "identical": True,
              "frame_count": {}}
    for step in a:
        if len(a[step]) != len(b[step]):
            raise RuntimeError("frame counts differ")
        report["frame_count"][step] = len(a[step])
        for fa, fb in zip(a[step], b[step]):
            for name in sorted(set(fa) | set(fb)):
                if name not in fa or name not in fb or fa[name].shape != fb[name].shape:
                    raise RuntimeError("field presence or shape differs: " + name)
                diff = float(np.max(np.abs(fa[name] - fb[name]))) if fa[name].size else 0.0
                report["max_abs_diff"][name] = max(report["max_abs_diff"].get(name, 0.0), diff)
                report["identical"] = report["identical"] and bool(np.array_equal(fa[name], fb[name]))
    report["max_abs_time_diff"] = float(np.max(np.abs(ta - tb)))
    report["identical"] = report["identical"] and report["max_abs_time_diff"] == 0.0
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
