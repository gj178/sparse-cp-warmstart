# -*- coding: utf-8 -*-
"""Extract W4/W5 periodic-path macro and local evidence using Abaqus Python."""

from __future__ import print_function

import argparse
import hashlib
import json
import os
from collections import defaultdict, deque

import numpy as np
from odbAccess import openOdb


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def mises(stress):
    s11, s22, s33, s12, s13, s23 = stress.T
    return np.sqrt(
        0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2)
        + 3.0 * (s12**2 + s13**2 + s23**2)
    )


def node_id(ix, iy, iz, n):
    side = n + 1
    return 1 + ix + side * (iy + side * iz)


def periodic_edges(n):
    adjacency = defaultdict(list)
    boundary = set()
    for iz in range(n + 1):
        for iy in range(n + 1):
            for ix in range(n + 1):
                point = (ix, iy, iz)
                if not (ix in (0, n) or iy in (0, n) or iz in (0, n)):
                    continue
                boundary.add(point)
                coords = [ix, iy, iz]
                for axis in range(3):
                    if coords[axis] != 0:
                        continue
                    plus = list(coords)
                    plus[axis] = n
                    plus_point = (plus[0], plus[1], plus[2])
                    adjacency[point].append((plus_point, 1, axis))
                    adjacency[plus_point].append((point, -1, axis))
    for neighbors in adjacency.values():
        neighbors.sort(key=lambda item: (item[0], item[2], item[1]))
    visited = set()
    edges = []
    for root in sorted(boundary):
        if root in visited:
            continue
        visited.add(root)
        queue = deque([root])
        while queue:
            parent = queue.popleft()
            for child, sign, axis in adjacency[parent]:
                if child in visited:
                    continue
                visited.add(child)
                queue.append(child)
                edges.append((node_id(*child, n), node_id(*parent, n), sign, axis))
    return edges


def macro_rows(path):
    supplied = dict(((item["axis"].upper(), int(item["dof"])), item) for item in path["macro_prescriptions"])
    free = set(str(item).upper() for item in path.get("free_macro_dofs", []))
    rows = []
    for axis in ("X", "Y", "Z"):
        for dof in (1, 2, 3):
            item = supplied.get((axis, dof))
            if item is None:
                rows.append((axis, dof, 0.0, None, "%s%d" % (axis, dof) in free))
            else:
                rows.append((axis, dof, float(item["value"]), item.get("amplitude"), False))
    return rows


def expected_macro(rows, amplitudes, time):
    result = {}
    for axis, dof, value, name, is_free in rows:
        if is_free:
            continue
        factor = 1.0
        if name is not None:
            points = amplitudes[name]["points"]
            factor = float(np.interp(time, [p[0] for p in points], [p[1] for p in points]))
        result["%s%d" % (axis, dof)] = value * factor
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--odb", required=True)
    parser.add_argument("--specs", required=True)
    parser.add_argument("--path-id", required=True)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    n = args.resolution
    specs = json.load(open(args.specs, "r"))
    path = next(item for item in specs["paths"] if item["id"] == args.path_id)
    amplitudes = specs["amplitudes"]
    rows = macro_rows(path)
    regular_nodes = (n + 1) ** 3
    ref_ids = {"X": regular_nodes + 1, "Y": regular_nodes + 2, "Z": regular_nodes + 3}
    axis_ref = ["X", "Y", "Z"]
    edges = periodic_edges(n)
    odb = openOdb(path=args.odb, readOnly=True)
    try:
        step_names = list(odb.steps.keys())
        if len(step_names) != 1:
            raise RuntimeError("expected one step, got %r" % (step_names,))
        step = odb.steps[step_names[0]]
        frames = list(step.frames)
        instance = list(odb.rootAssembly.instances.values())[0]
        elements = len(instance.elements)
        nodes = len(instance.nodes)
        if elements != n**3 or nodes != regular_nodes + 3:
            raise RuntimeError("mesh/reference node count mismatch: %d elements %d nodes" % (elements, nodes))
        finite = True
        max_macro_error = 0.0
        max_equation_residual = 0.0
        times = []
        macro_u_history = []
        macro_rf_history = []
        mean_stress_history = []
        mean_mises_history = []
        final_local = None
        final_macro_u = None
        final_macro_rf = None
        for frame in frames:
            fields = frame.fieldOutputs
            stress_values = list(fields["S"].values)
            strain_values = list(fields["LE"].values)
            u_values = list(fields["U"].values)
            rf_values = list(fields["RF"].values)
            integration_points = len(stress_values)
            if integration_points != elements * 8:
                raise RuntimeError("integration point count mismatch")
            stress = np.asarray([list(map(float, val.data)) for val in stress_values], dtype=np.float64)
            strain = np.asarray([list(map(float, val.data)) for val in strain_values], dtype=np.float64)
            u = dict((int(val.nodeLabel), np.asarray(list(map(float, val.data)), dtype=np.float64)) for val in u_values)
            rf = dict((int(val.nodeLabel), np.asarray(list(map(float, val.data)), dtype=np.float64)) for val in rf_values)
            if len(u) != nodes or len(rf) != nodes:
                raise RuntimeError("node field count mismatch %d %d expected %d" % (len(u), len(rf), nodes))
            sdv_columns = []
            for component in range(1, 13):
                values = list(fields["SDV%d" % component].values)
                if len(values) != integration_points:
                    raise RuntimeError("SDV count mismatch")
                sdv_columns.append(np.asarray([float(val.data) for val in values], dtype=np.float64))
            sdv = np.column_stack(sdv_columns)
            finite = finite and bool(
                np.isfinite(stress).all()
                and np.isfinite(strain).all()
                and np.isfinite(sdv).all()
                and all(np.isfinite(vector).all() for vector in u.values())
                and all(np.isfinite(vector).all() for vector in rf.values())
            )
            time = float(frame.frameValue)
            expected = expected_macro(rows, amplitudes, time)
            actual = {}
            macro_f = {}
            for axis in ("X", "Y", "Z"):
                actual[axis] = u[ref_ids[axis]]
                macro_f[axis] = rf[ref_ids[axis]]
            error = max(abs(actual[key[0]][int(key[1]) - 1] - value) for key, value in expected.items())
            max_macro_error = max(max_macro_error, float(error))
            for child, parent, sign, axis in edges:
                residual = u[child] - u[parent] - float(sign) * actual[axis_ref[axis]]
                max_equation_residual = max(max_equation_residual, float(np.max(np.abs(residual))))
            point_mises = mises(stress)
            times.append(time)
            macro_u_history.append([float(actual[axis][dof]) for axis in ("X", "Y", "Z") for dof in range(3)])
            macro_rf_history.append([float(macro_f[axis][dof]) for axis in ("X", "Y", "Z") for dof in range(3)])
            mean_stress = np.mean(stress, axis=0)
            mean_stress_history.append([float(value) for value in mean_stress])
            mean_mises_history.append(float(np.mean(point_mises)))
            final_local = {
                "mean_cauchy_stress_components_MPa": [float(value) for value in mean_stress],
                "std_cauchy_stress_components_MPa": [float(value) for value in np.std(stress, axis=0)],
                "max_abs_deviation_cauchy_stress_components_MPa": [float(value) for value in np.max(np.abs(stress - mean_stress), axis=0)],
                "mean_pointwise_mises_MPa": float(np.mean(point_mises)),
                "std_pointwise_mises_MPa": float(np.std(point_mises)),
                "percentiles_pointwise_mises_MPa": {
                    "p50": float(np.percentile(point_mises, 50)),
                    "p90": float(np.percentile(point_mises, 90)),
                    "p95": float(np.percentile(point_mises, 95)),
                    "p99": float(np.percentile(point_mises, 99)),
                    "max": float(np.max(point_mises)),
                },
                "max_abs_log_strain": float(np.max(np.abs(strain))),
                "max_abs_sdv1_to_sdv12": float(np.max(np.abs(sdv))),
                "mean_abs_sdv1_to_sdv12": float(np.mean(np.abs(sdv))),
            }
            final_macro_u = dict((key, float(value)) for key, value in expected.items())
            final_macro_u["actual"] = dict(("%s%d" % (axis, dof), float(actual[axis][dof - 1])) for axis in ("X", "Y", "Z") for dof in (1, 2, 3))
            final_macro_rf = dict(("%s%d" % (axis, dof), float(macro_f[axis][dof - 1])) for axis in ("X", "Y", "Z") for dof in (1, 2, 3))
        summary = {
            "schema_version": "polycrystal_w45_periodic_odb_summary_v1",
            "source_odb": args.odb,
            "source_odb_sha256": sha256(args.odb),
            "path_id": args.path_id,
            "family": path["family"],
            "step": step_names[0],
            "resolution": n,
            "elements": elements,
            "nodes_including_three_macro_reference_nodes": nodes,
            "integration_points": integration_points,
            "periodic_forest_edges": len(edges),
            "periodic_equations_checked": 3 * len(edges),
            "accepted_frames_including_initial": len(frames),
            "time_first_last": [times[0], times[-1]],
            "all_requested_outputs_finite": finite,
            "max_abs_macro_reference_displacement_error": max_macro_error,
            "max_abs_periodic_equation_residual": max_equation_residual,
            "final_macro_displacements_expected": final_macro_u,
            "final_macro_reference_reactions": final_macro_rf,
            "final_local": final_local,
            "history": {
                "time": times,
                "macro_reference_U_order": ["X1", "X2", "X3", "Y1", "Y2", "Y3", "Z1", "Z2", "Z3"],
                "macro_reference_U": macro_u_history,
                "macro_reference_RF_same_order": macro_rf_history,
                "mean_cauchy_stress_components_MPa": mean_stress_history,
                "mean_pointwise_mises_MPa": mean_mises_history,
            },
            "interpretation": "Periodic reference-node kinematics, all constraint residuals, and finite element fields for one run. Local-vs-global scientific conclusions require the separate mesh/sampling analysis.",
        }
        directory = os.path.dirname(args.out)
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        with open(args.out, "w") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(json.dumps({"path": args.path_id, "frames": len(frames), "finite": finite, "macro_err": max_macro_error, "eq_res": max_equation_residual}))
    finally:
        odb.close()


if __name__ == "__main__":
    main()

