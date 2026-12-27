"""Analyze calibrated gating and real Newton work without changing frozen final."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from .w8_newton_eval import W8, ROOT, parse_msg, sha


def select_gate(cold_record_label: str = "cal_rec") -> dict[str, Any]:
    evidence = W8 / "newton" / cold_record_label
    log = evidence / "predict_log.csv.gz"
    if not log.is_file():
        raise FileNotFoundError(log)
    frame = pd.read_csv(log)
    rve = "PC-RVE-CALIBRATION-A-001"
    h5 = ROOT / "data_polycrystal_w8/calibration/DEV_PLACEHOLDER"
    h5 = ROOT / f"data_polycrystal_w8/calibration/{rve}-UNIAXIAL-accepted-v1.h5"
    with h5py.File(h5, "r") as handle:
        truth = handle["trajectories"][rve]["truth_stress_global"][:].astype(np.float64)
    delta_truth = (truth[1:] - truth[:-1]).reshape(-1, 6)  # kinc-major, then element/IP
    pred = frame[[f"delta{i}" for i in range(1, 7)]].to_numpy(float)
    if len(pred) != len(delta_truth):
        raise AssertionError((len(pred), len(delta_truth)))
    diff = pred - delta_truth
    component_sq = np.mean(diff * diff, axis=1)
    stdmax = frame.stdmax.to_numpy(float)
    order = np.argsort(stdmax, kind="stable")
    # Predeclared calibration rule: median ensemble disagreement gives 50%
    # coverage by construction.  It is selected only from calibration; the
    # resulting scalar is frozen before opening the final Newton evidence.
    mid = len(order) // 2
    cutoff = float(stdmax[order[mid]])
    accepted = stdmax <= cutoff
    def stats(mask: np.ndarray) -> dict[str, Any]:
        return {
            "rows": int(mask.sum()), "coverage": float(mask.mean()),
            "accepted_component_RMSE_MPa": float(np.sqrt(np.mean(component_sq[mask]))),
            "accepted_vector_error_RMS_MPa": float(np.sqrt(np.mean(np.sum((pred[mask] - delta_truth[mask]) ** 2, axis=1)))),
        }
    record = {
        "schema_version": "polycrystal_w8_d06_gate_selection_v1",
        "status": "selected_on_calibration_only_before_final_newton",
        "calibration_rve": rve, "calibration_record_log": str(log.relative_to(ROOT)).replace("\\", "/"), "calibration_record_log_sha256": sha(log),
        "gate_variable": "max component population standard deviation across five poly-trained GRU predicted increments (MPa), logged by Fortran",
        "rule": "accept if stdmax <= median(stdmax on calibration accepted states)",
        "selected_std_cutoff_MPa": cutoff, "calibration_all": stats(np.ones(len(stdmax), dtype=bool)), "calibration_gate_open": stats(accepted),
        "final_rve_used_for_threshold": False, "final_newton_outcomes_seen": False,
        "interpretation": "The scalar threshold is a calibration-selected engineering gate, not a confirmatory power result. The same scalar is applied unchanged to final RVE.",
    }
    out = W8 / "gate_selection_calibration.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return record


def refresh_job_summaries() -> None:
    """Repair parseable solver fields and add stress checks to older summaries."""
    for job in sorted((W8 / "newton").glob("*/job_summary.json")):
        doc = json.loads(job.read_text(encoding="utf-8"))
        msg = job.parent / "analysis.msg"
        if msg.is_file():
            doc["abaqus_solver_summary"] = parse_msg(msg)
        label = job.parent.name
        rve = None
        if "PC-RVE-CALIBRATION-A-001" in doc.get("input", ""):
            rve, role = "PC-RVE-CALIBRATION-A-001", "calibration"
        elif "PC-RVE-FINAL-A-001" in doc.get("input", ""):
            rve, role = "PC-RVE-FINAL-A-001", "final"
        fgz = job.parent / "final_stress_ip.csv.gz"
        if rve and fgz.is_file():
            with gzip.open(fgz, "rt") as handle:
                stress = pd.read_csv(handle).sort_values(["element", "ip"])[["s1", "s2", "s3", "s4", "s5", "s6"]].to_numpy(float).reshape(1728, 8, 6)
            with h5py.File(ROOT / f"data_polycrystal_w8/{role}/{rve}-UNIAXIAL-accepted-v1.h5", "r") as handle:
                truth = handle["trajectories"][rve]["truth_stress_global"][-1].astype(float)
            diff = stress - truth
            doc.setdefault("solution_check", {})["max_abs_final_stress_vs_original_abaqus_capture_MPa"] = float(np.max(np.abs(diff)))
            doc["solution_check"]["rmse_final_stress_vs_original_abaqus_capture_MPa"] = float(np.sqrt(np.mean(diff * diff)))
            doc["solution_check"]["accepted_solution_unchanged_at_1e-6_MPa"] = bool(float(np.max(np.abs(diff))) <= 1e-6)
        job.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")


def summarize_newton() -> dict[str, Any]:
    refresh_job_summaries()
    jobs = {}
    for path in sorted((W8 / "newton").glob("*/job_summary.json")):
        jobs[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for label, doc in jobs.items():
        rve_role = "calibration" if "PC-RVE-CALIBRATION" in doc["input"] else "final"
        solver = doc["abaqus_solver_summary"]
        pred = doc.get("prediction_and_local_newton", {})
        rows.append({
            "label": label, "rve_role": rve_role, "kind": doc["kind"],
            "global_newton_iterations": solver.get("global_newton_iterations_including_contact"), "cutbacks": solver.get("cutbacks"),
            "total_cpu_s": solver.get("total_cpu_s"), "wallclock_reported_s": solver.get("wallclock_reported_s"),
            "used_calls": pred.get("used_calls"), "used_fraction": pred.get("used_fraction"), "local_newton_work_sum": pred.get("local_newton_work_sum"),
            "final_stress_max_abs_diff_MPa": doc["solution_check"].get("max_abs_final_stress_vs_original_abaqus_capture_MPa"),
        })
    payload = {"schema_version": "polycrystal_w8_real_newton_summary_v1", "rows": rows, "jobs": jobs,
               "definitions": {
                   "off": "precompiled online-enabled solver used with predictor off; no neural inference",
                   "record": "neural prediction computed and logged, but solver initial guess unchanged",
                   "hybrid": "accepted predicted stress used only as the inner crystal-plasticity Newton initial guess",
                   "global_newton_iterations": "Abaqus/Standard equilibrium iterations reported in analysis.msg, including contact category",
                   "local_newton_work_sum": "sum over accepted element/IP/increment states of inner CP_Dunne iteration counts accumulated by each Fortran UMAT call",
               }}
    out = W8 / "newton/real_newton_summary.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def validate_fortran_parity() -> dict[str, Any]:
    """Check exported five-model Fortran log against independent CPU/GPU replay."""
    import torch
    from .w8_evaluate import model_predict
    from .w8_poly_train import SEEDS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = json.loads((ROOT / "data_polycrystal_w8/normalizer_d03_train_only_v1.json").read_text(encoding="utf-8"))
    cases = []
    for label, role, rve in [("cal_rec", "calibration", "PC-RVE-CALIBRATION-A-001"), ("final_rec", "final", "PC-RVE-FINAL-A-001")]:
        path = W8 / "newton" / label / "predict_log.csv.gz"
        frame = pd.read_csv(path)
        with h5py.File(ROOT / f"data_polycrystal_w8/{role}/{rve}-UNIAXIAL-accepted-v1.h5", "r") as handle:
            tr = handle["trajectories"][rve]
            raw, g = tr["input_raw"][:], tr["G"][:].astype(np.float64)
        t, e, ip, _ = raw.shape
        x = raw.transpose(1, 2, 0, 3).reshape(e * ip, t, 30)
        preds = []
        for seed in SEEDS:
            model = ROOT / "models/polycrystal_w8" / f"gru_poly_seed{seed}" / "gru64.pt"
            preds.append(model_predict(model, x, norm, device).astype(np.float64))
        crystal = np.mean(np.stack(preds), axis=0).reshape(e, ip, t, 6).transpose(2, 0, 1, 3)
        # Crystal-frame vector -> symmetric tensor -> global by G^T d G.
        m = np.zeros(crystal.shape[:-1] + (3, 3), dtype=np.float64)
        m[..., 0, 0], m[..., 1, 1], m[..., 2, 2] = crystal[..., 0], crystal[..., 1], crystal[..., 2]
        m[..., 0, 1] = m[..., 1, 0] = crystal[..., 3]
        m[..., 0, 2] = m[..., 2, 0] = crystal[..., 4]
        m[..., 1, 2] = m[..., 2, 1] = crystal[..., 5]
        v = np.swapaxes(g, -1, -2) @ m @ g
        replayed = np.stack([v[..., 0, 0], v[..., 1, 1], v[..., 2, 2], v[..., 0, 1], v[..., 0, 2], v[..., 1, 2]], axis=-1).reshape(-1, 6)
        logged = frame[[f"delta{i}" for i in range(1, 7)]].to_numpy(float)
        diff = logged - replayed
        cases.append({
            "label": label, "rve_id": rve, "log_sha256": sha(path), "rows": len(frame), "components": int(logged.size),
            "max_abs_component_difference_MPa": float(np.max(np.abs(diff))), "RMSE_component_difference_MPa": float(np.sqrt(np.mean(diff * diff))),
            "mean_abs_component_difference_MPa": float(np.mean(np.abs(diff))),
            "pearson": float(np.corrcoef(logged.ravel(), replayed.ravel())[0, 1]), "all_finite": bool(np.isfinite(logged).all()),
            "passes_1e_minus_4_MPa": bool(np.max(np.abs(diff)) <= 1e-4),
        })
    payload = {
        "schema_version": "polycrystal_w8_fortran_parity_v1", "status": "compared_real_abaqus_record_to_python_ensemble_replay",
        "model": "five polycrystal-trained GRUs + D03 train-only normalizer exported through streaming ABI",
        "frame_conversion": "Python crystal-frame ensemble increment rotated to global with G^T d G, matching Fortran log", "cases": cases,
        "interpretation": "Checks asset export/normalizer/multi-member ABI before interpreting real Newton iterations. This is numerical parity, not accuracy or speed.",
    }
    (W8 / "fortran_poly_parity.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["select-gate", "summarize", "both", "parity"])
    args = ap.parse_args()
    if args.action in {"select-gate", "both"}:
        print(json.dumps(select_gate()))
    if args.action in {"summarize", "both"}:
        print(json.dumps(summarize_newton(), indent=2))
    if args.action == "parity":
        print(json.dumps(validate_fortran_parity(), indent=2))
