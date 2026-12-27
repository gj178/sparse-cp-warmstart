# -*- coding: utf-8 -*-
"""Extract W3 coarse-30 tension smoke evidence using Abaqus Python.

Run through ``abaqus python`` because odbAccess is provided by Abaqus.  The
summary checks boundary kinematics, finite response, UMAT slip activity, and
reaction force; it is an implementation smoke result, not convergence data.
"""

from __future__ import print_function

import argparse
import hashlib
import json
import math
import os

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


def node_id(ix, iy, iz, resolution):
    side = resolution + 1
    return 1 + ix + side * (iy + side * iz)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--odb", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resolution", type=int, default=12)
    parser.add_argument("--target-displacement", type=float, default=0.02)
    args = parser.parse_args()
    n = args.resolution
    xmax = set(node_id(n, iy, iz, n) for iy in range(n + 1) for iz in range(n + 1))
    xmin = set(node_id(0, iy, iz, n) for iy in range(n + 1) for iz in range(n + 1))
    ymin = set(node_id(ix, 0, iz, n) for ix in range(n + 1) for iz in range(n + 1))
    zmin = set(node_id(ix, iy, 0, n) for ix in range(n + 1) for iy in range(n + 1))

    odb = openOdb(path=args.odb, readOnly=True)
    try:
        step_names = list(odb.steps.keys())
        if len(step_names) != 1:
            raise RuntimeError("expected one step, got %r" % (step_names,))
        step = odb.steps[step_names[0]]
        frames = list(step.frames)
        if len(frames) < 2:
            raise RuntimeError("expected accepted frames, got %d" % len(frames))
        instance = list(odb.rootAssembly.instances.values())[0]
        element_count = len(instance.elements)
        node_count = len(instance.nodes)
        if element_count != n**3 or node_count != (n + 1) ** 3:
            raise RuntimeError("unexpected mesh counts %d elements %d nodes" % (element_count, node_count))

        times = []
        axial_disp = []
        axial_force = []
        max_disp_error = 0.0
        max_other_boundary_error = 0.0
        finite = True
        final_record = None
        integration_points = None
        for frame in frames:
            fields = frame.fieldOutputs
            stress_values = list(fields["S"].values)
            strain_values = list(fields["LE"].values)
            displacement_values = list(fields["U"].values)
            reaction_values = list(fields["RF"].values)
            if len(stress_values) != element_count * 8:
                raise RuntimeError("stress has %d values, expected 8 per element" % len(stress_values))
            integration_points = len(stress_values)
            stress = np.asarray([list(map(float, value.data)) for value in stress_values], dtype=np.float64)
            strain = np.asarray([list(map(float, value.data)) for value in strain_values], dtype=np.float64)
            displacement = {int(value.nodeLabel): np.asarray(list(map(float, value.data)), dtype=np.float64) for value in displacement_values}
            reaction = {int(value.nodeLabel): np.asarray(list(map(float, value.data)), dtype=np.float64) for value in reaction_values}
            if len(displacement) != node_count or len(reaction) != node_count:
                raise RuntimeError("node field count does not cover all nodes")
            sdvs = []
            for component in range(1, 13):
                component_values = list(fields["SDV%d" % component].values)
                if len(component_values) != integration_points:
                    raise RuntimeError("SDV%d count mismatch" % component)
                sdvs.append(np.asarray([float(value.data) for value in component_values], dtype=np.float64))
            sdv = np.column_stack(sdvs)
            finite_frame = bool(
                np.isfinite(stress).all()
                and np.isfinite(strain).all()
                and np.isfinite(sdv).all()
                and all(np.isfinite(vector).all() for vector in displacement.values())
                and all(np.isfinite(vector).all() for vector in reaction.values())
            )
            finite = finite and finite_frame

            time = float(frame.frameValue)
            expected = args.target_displacement * min(max(time, 0.0), 1.0)
            loaded = np.asarray([displacement[node][0] for node in xmax])
            error = float(np.max(np.abs(loaded - expected)))
            max_disp_error = max(max_disp_error, error)
            other_error = max(
                max(abs(displacement[node][0]) for node in xmin),
                max(abs(displacement[node][1]) for node in ymin),
                max(abs(displacement[node][2]) for node in zmin),
            )
            max_other_boundary_error = max(max_other_boundary_error, float(other_error))
            force_sum = np.sum(np.asarray([reaction[node] for node in xmax]), axis=0)
            point_mises = mises(stress)
            times.append(time)
            axial_disp.append(float(np.mean(loaded)))
            axial_force.append(float(force_sum[0]))
            final_record = {
                "frame_time": time,
                "mean_cauchy_stress_components_MPa": [float(value) for value in np.mean(stress, axis=0)],
                "mean_pointwise_mises_MPa": float(np.mean(point_mises)),
                "max_pointwise_mises_MPa": float(np.max(point_mises)),
                "max_abs_log_strain": float(np.max(np.abs(strain))),
                "max_abs_sdv1_to_sdv12": float(np.max(np.abs(sdv))),
                "mean_abs_sdv1_to_sdv12": float(np.mean(np.abs(sdv))),
                "reaction_sum_on_xmax": [float(value) for value in force_sum],
                "loaded_face_U1_min_max": [float(np.min(loaded)), float(np.max(loaded))],
                "loaded_face_node_count": len(xmax),
            }
        summary = {
            "schema_version": "polycrystal_w3_tension_smoke_v1",
            "source_odb": args.odb,
            "source_odb_sha256": sha256(args.odb),
            "step": step_names[0],
            "accepted_frames_including_initial": len(frames),
            "elements": element_count,
            "nodes": node_count,
            "integration_points": integration_points,
            "time_first_last": [float(times[0]), float(times[-1])],
            "all_requested_outputs_finite": finite,
            "max_abs_loaded_U1_path_error": max_disp_error,
            "max_abs_lower_symmetry_plane_error": max_other_boundary_error,
            "final_time": float(times[-1]),
            "final_loaded_face_mean_U1": float(axial_disp[-1]),
            "final_reaction_RF1_sum": float(axial_force[-1]),
            "final_axial_reaction_magnitude": abs(float(axial_force[-1])),
            "final": final_record,
            "history_time": [float(value) for value in times],
            "history_loaded_face_mean_U1": [float(value) for value in axial_disp],
            "history_reaction_RF1_sum": [float(value) for value in axial_force],
            "interpretation": "Implementation smoke test of one coarse 30-grain tension deck with the offline Oxford UMAT. Boundary kinematics, finite fields, and nonzero slip are checked. No convergence, mesh convergence, representative volume, or performance claim follows.",
        }
        directory = os.path.dirname(args.out)
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        with open(args.out, "w") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(json.dumps({"all_finite": finite, "frames": len(frames), "final_time": times[-1], "final_U1": axial_disp[-1], "max_sdv": final_record["max_abs_sdv1_to_sdv12"]}))
    finally:
        odb.close()


if __name__ == "__main__":
    main()

