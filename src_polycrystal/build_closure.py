"""W17-W18 closure: claim ledger, statistical scope, mechanism figures, release candidate."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/polycrystal_closure"
FIG = OUT / "figures"


def sha(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as h:
        for b in iter(lambda: h.read(1024 * 1024), b""): d.update(b)
    return d.hexdigest()


def load(rel: str) -> Any:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def save_json(name: str, obj: Any) -> Path:
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return p


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    w16 = load("results/polycrystal_w16/w16_optimization_summary.json")
    routed = load("results/polycrystal_w16/routed_experts_newton_report.json")
    validation = load("results/polycrystal_w16/path_experts_validation_report.json")
    timing = load("results/polycrystal_w16/alternating_timing_report.json")
    matched = load("results/polycrystal_w19/tension_matched_timing_report.json")
    safe = load("results/polycrystal_w15/safe_predictor_optimization_report.json")
    w14 = load("results/polycrystal_w14/optimized_validation_report.json")
    w13 = load("results/polycrystal_w12/w13_multipath_gate_report.json")
    w8eval = load("results/polycrystal_w8/evaluation/increment_metrics.json")
    w8 = load("results/polycrystal_w8/newton/real_newton_summary.json")
    # ---- Claim ledger -------------------------------------------------
    def claim(cid: str, text: str, direction: str, strength: str, evidence: list[str], limits: str) -> dict[str, Any]:
        return {"id": cid, "claim": text, "direction": direction, "evidence_strength": strength, "evidence": [{"path": e, "sha256": sha(ROOT / e)} for e in evidence], "limits": limits, "review_status": "pending_R2_R3_R4"}
    claims = [
        claim("C01", "多晶专用train-only归一化和重训练改善单轴增量精度。", "positive", "exploratory_single_path_five_RVE", ["results/polycrystal_w8/evaluation/increment_metrics.json", "data_polycrystal_w8/normalizer_d03_train_only_v1.json"], "W8五GRU集成最终RVE 0.986 MPa；只有一个单轴路径；最终角色A001已用于方法开发。"),
        claim("C02", "路径专用紧凑GRU32专家在拉/压/剪validation上优于继承单胞五模型。", "positive", "one_validation_RVE_per_path", ["results/polycrystal_w16/path_experts_validation_report.json"], "五种子均值1.527/1.554/1.273 MPa；集成为1.435/1.465/1.184；validation RVE共享，不是五个独立RVE。"),
        claim("C03", "路径平衡教师蒸馏改善W13统一学生所有四路径，但仍不能作为统一部署模型。", "mixed", "validation_only_negative_boundary", ["results/polycrystal_w14/optimized_validation_report.json", "results/polycrystal_w12/w13_multipath_gate_report.json"], "W14相对W13下降14.6–37.6%，但拉/压/剪仍弱于继承模型，非比例尾部大。"),
        claim("C04", "四路径真实接受增量数据可闭合捕获到HDF5并用于无角色泄漏训练。", "positive", "dataset_engineering", ["results/polycrystal_w12/d09_multipath_registry.json", "data_polycrystal_w12/normalizer_multipath_train_only_v1.json"], "16条轨迹=4路径×4活性角色；前应力闭合0；最终RVE未进入。"),
        claim("C05", "W16已知路径路由在calibration真实hybrid中降低晶内Newton工作。", "positive_local", "calibration_single_RVE_paired", ["results/polycrystal_w16/routed_experts_newton_report.json", "results/polycrystal_w15/safe_predictor_optimization_report.json"], "拉伸/压缩/剪切−9.95/−9.95/−7.10%；非比例安全方案−0.87%；全部是一个calibration RVE的固定路径配对。"),
        claim("C06", "当前hybrid没有降低全局Newton迭代或自动切回次数。", "negative_global", "calibration_paired_descriptive", ["results/polycrystal_w16/routed_experts_newton_report.json"], "四路径record/hybrid全局迭代分别42/42、42/42、35/35、83/83；切回均1。"),
        claim("C07", "推理前SDV门控在模型计算前跳过非比例75%状态，并将全量预测的有害初值转为小幅局部收益。", "positive_mechanism", "calibration_only", ["results/polycrystal_w15/safe_predictor_optimization_report.json"], "全部α=1为+7.14%工作；α=.25+门控为−0.87%，使用25%状态；CPU64 s仍高于off 50 s。"),
        claim("C08", "开启逐状态诊断的W16非静默运行总CPU高于predictor off；该差值不是纯推理成本。", "negative_engineering", "calibration_nonsilent_descriptive_CPU", ["results/polycrystal_w16/routed_experts_newton_report.json"], "普通路径多7/7/8 s、非比例多14 s；predictor作业同时写诊断日志，不能把全部差值归于推理，也不能替代匹配静默计时。"),
        claim("C09", "实际W16拉伸路径专家的四对匹配静默计时未显示CPU或墙钟收益。", "negative_engineering", "one_RVE_one_path_four_counterbalanced_pairs", ["results/polycrystal_w19/tension_matched_timing_report.json"], "四轮固定计数均复现局部工作4,184,317；开启均值26.50 s CPU/30.50 s墙钟，off25.00 s/29.25 s，配对总净差均值+1.50 s/+1.25 s且四对方向均为正；仅是单RVE整数秒描述统计。"),
        claim("C10", "当前证据不足以支持普适多路径加速、总体置信区间、最终确认或生产并行签署。", "boundary", "explicit_scope_limit", ["results/polycrystal_w10/m07_evidence_review_packet.json", "results/polycrystal_w10/d07_power_report.json", "results/polycrystal_w15/w15_calibration_newton_report.json"], "最终池缺口、R2/R3/R4未签、S06重启/异常压力未关闭；E01/E02保持blocked。"),
        claim("C11", "W16目录原三对静默计时属于W9旧H32而非W16路径专家；非静默约+7 s与W19匹配静默约+1.5 s必须分口径报告。", "measurement_correction", "source_and_counter_identity_audit_plus_matched_repeats", ["results/polycrystal_w19/tension_matched_timing_report.json", "results/polycrystal_w16/alternating_timing_report.json", "src_polycrystal/w16_timing.py", "src_polycrystal/w10_s06.py"], "原W16计时局部工作3,846,334；W19实际专家四轮均为4,184,317。非静默差值包含诊断，W19完整静默总净差仍含推理、特征、缓存、固定计数与状态管理，二者都不是纯网络计算时间。"),
    ]
    ledger = {"schema_version": "polycrystal_w17_claim_ledger_v1", "generated_at_utc": datetime.now(timezone.utc).isoformat(), "claims": claims, "signatures": {r: {"reviewer": None, "decision": "pending", "date": None} for r in ["R2_mechanics", "R3_statistics_ML", "R4_scope"]}, "forbidden_phrases_without_new_evidence": ["general/universal speedup", "production-ready parallel predictor", "independent final confirmation", "population-significant improvement from one RVE", "integrated points or UMAT calls as independent replicates"]}
    save_json("claim_ledger.json", ledger)
    # ---- Cost decomposition ------------------------------------------
    cost_rows = []
    for r in routed["rows"]:
        off = r["off"]["cpu_s"]; rec = r["record"]["cpu_s"]; hyb = r["hybrid"]["cpu_s"]
        cost_rows.append({"path": r["path"], "expert": r["expert"], "off_cpu_s": off, "record_cpu_s": rec, "hybrid_cpu_s": hyb, "record_overhead_s": rec - off, "record_to_hybrid_delta_s": hyb - rec, "net_hybrid_over_off_s": hyb - off, "local_newton_change_percent": r["local_change_percent"], "global_iterations_record": r["record"]["global_iters"], "global_iterations_hybrid": r["hybrid"]["global_iters"], "note": "record-to-hybrid delta is a total CPU delta; nonprop also changes damping/gating and skips inference, so it is not purely local-Newton saving"})
    cost = {
        "schema_version": "polycrystal_w17_cost_decomposition_v2",
        "measurement_mode": "non-silent predictor jobs with per-state diagnostic logs",
        "rows": cost_rows,
        "matched_silent_w19_tension": {
            "candidate": matched["candidate"],
            "summary": matched["summary"],
            "report": "results/polycrystal_w19/tension_matched_timing_report.json",
        },
        "interpretation": (
            "The non-silent W16 totals include inference and per-state diagnostics; "
            "their +7/+7/+8/+14 s gaps over off cannot be labelled pure inference cost. "
            "The historical W16-directory silent rows belong to the W9 H32 model. "
            "W19 reran the actual W16 tension expert in silent mode and found a "
            "descriptive mean total overhead of +1.5 s CPU and +1.25 s wall time "
            "over off, with the candidate identity verified by the 4,184,317 local-work counter. "
            "That complete-implementation total is still not a pure network-compute decomposition."
        ),
    }
    save_json("cost_decomposition.json", cost)
    # ---- Statistical scope -------------------------------------------
    opt_cpu = np.array(matched["summary"]["on_cpu_s"], float); off_cpu = np.array(matched["summary"]["off_cpu_s"], float)
    opt_wall = np.array(matched["summary"]["on_wall_s"], float); off_wall = np.array(matched["summary"]["off_wall_s"], float)
    dcpu = opt_cpu - off_cpu; dwall = opt_wall - off_wall; tcpu = float(student_t.ppf(.975, len(dcpu) - 1))
    stats = {
        "schema_version": "polycrystal_w19_statistical_scope_v2", "independent_unit": "whole RVE; path conditions are paired within RVE; model seeds and integration points are nested repeated measurements",
        "inventory": {"captured_unique_RVEs": 4, "captured_trajectories_RVE_x_path": 16, "roles": {"train": ["PC-RVE-TRAIN-A-001", "PC-RVE-TRAIN-A-002"], "validation": ["PC-RVE-TRAIN-A-003"], "calibration": ["PC-RVE-CALIBRATION-A-001"]}, "real_Newton_RVEs": 1, "timing_RVEs": 1, "opened_final_RVEs_never_confirmatory": ["PC-RVE-FINAL-A-001", "PC-RVE-FINAL-A-002"], "untouched_final_RVEs_generated": 0},
        "matched_timing_repeated_pairs": {"candidate": matched["candidate"], "path": "tension", "n_pairs": 4, "orders": matched["design"]["orders"], "w16_silent_cpu_s": opt_cpu.tolist(), "off_cpu_s": off_cpu.tolist(), "paired_cpu_differences_s": dcpu.tolist(), "mean_cpu_difference_s": float(dcpu.mean()), "sd_cpu_difference_s": float(dcpu.std(ddof=1)), "descriptive_t95_interval_s": [float(dcpu.mean() - tcpu * dcpu.std(ddof=1) / math.sqrt(len(dcpu))), float(dcpu.mean() + tcpu * dcpu.std(ddof=1) / math.sqrt(len(dcpu)))], "w16_silent_wall_s": opt_wall.tolist(), "off_wall_s": off_wall.tolist(), "paired_wall_differences_s": dwall.tolist(), "mean_wall_difference_s": float(dwall.mean()), "note": "Four counterbalanced repeats on one RVE/path/hardware with one-second reported timing are measurement repeats, not independent RVE population draws. The t interval is only a descriptive noise summary and cannot support general speedup."},
        "historical_w9_h32_timing": {"n_pairs": len(timing["pairs"]), "actual_candidate": timing["actual_candidate"], "paired_cpu_differences_s": [p["optimized"]["total_cpu_s"] - p["off"]["total_cpu_s"] for p in timing["pairs"]], "note": "Filed under W16 historically but loaded the W9 distilled H32 asset; retained only as provenance and not combined with W19."},
        "permitted_statements": ["paired local and total work changes on the named calibration RVE/path", "validation RMSE for the named RVE(s) and seeds", "descriptive repeatability of the W19 matched W16 silent timing on the named calibration tension run", "zero automatic cutback increase / identical global iterations in observed runs"],
        "prohibited_statements": ["95% population CI of RVE mean from n=1 calibration RVE", "statistical power or final confirmation", "path effects independent of RVE", "five seeds or 345600 states as replicate count", "calling the non-silent W16 plus 7 seconds pure inference cost", "calling the W19 plus 1.5 seconds pure neural-network compute time"],
    }
    save_json("statistical_scope.json", stats)
    # ---- Source data tables ------------------------------------------
    data_dir = FIG / "data"; data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "cost_decomposition.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(cost_rows[0])); w.writeheader(); w.writerows(cost_rows)
    with (data_dir / "timing_pairs.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(["pair", "order", "w16_silent_cpu_s", "off_cpu_s", "w16_silent_wall_s", "off_wall_s"])
        for i, p in enumerate(matched["pairs"]): w.writerow([i + 1, "/".join(p["order"]), opt_cpu[i], off_cpu[i], opt_wall[i], off_wall[i]])
    # ---- Figure 1: validation accuracy -------------------------------
    paths = ["tension", "compression", "shear", "nonprop"]; labels = ["Tension", "Compression", "Shear", "Nonprop"]
    w13e = [w13["ensemble_baselines"][p]["W13_five_student_ensemble"]["component_RMSE_MPa"] for p in paths]
    w14e = [w14["student_ensemble"][p]["component_RMSE_MPa"] for p in paths]
    w16e = [validation["five_seed_ensemble"][p]["component_RMSE_MPa"] if p in validation["five_seed_ensemble"] else w14["student_ensemble"][p]["component_RMSE_MPa"] for p in paths]
    inh = [w13["ensemble_baselines"][p]["inherited_singlecell_five_ensemble"]["component_RMSE_MPa"] for p in paths]
    x = np.arange(4); width = .2
    fig, ax = plt.subplots(figsize=(9, 5)); ax.bar(x - 1.5 * width, w13e, width, label="W13 unified hard-target"); ax.bar(x - .5 * width, w14e, width, label="W14 unified distilled"); w16_bars = ax.bar(x + .5 * width, w16e, width, label="W16 path experts"); ax.bar(x + 1.5 * width, inh, width, label="Inherited single-cell ensemble")
    w16_bars[3].set_hatch("///"); w16_bars[3].set_facecolor("#A6DBA2")
    ax.set_yscale("log"); ax.set_ylabel("Validation component RMSE (MPa, log scale)"); ax.set_xticks(x, labels); ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8, ncol=2, loc="upper left"); ax.text(.50, .87, "Hatched green: W14 safe gate for nonprop", transform=ax.transAxes, ha="center", va="top", fontsize=8, bbox=dict(facecolor="white", alpha=.9, edgecolor="#BBBBBB")); ax.set_title("Validation accuracy by loading path"); fig.tight_layout(); fig.savefig(FIG / "fig1_validation_accuracy.png", dpi=180); fig.savefig(FIG / "fig1_validation_accuracy.pdf"); plt.close(fig)
    # ---- Figure 2: local Newton reduction and global invariant --------
    reductions = [-r["local_change_percent"] for r in routed["rows"]]
    fig, ax = plt.subplots(figsize=(8, 4.8)); colors = ["#2b8cbe"] * 3 + ["#41ab5d"]; bars = ax.bar(labels, reductions, color=colors); ax.axhline(0, color="black", lw=.8); ax.set_ylim(0, 11.2); ax.set_ylabel("Reduction in inner Newton work (%)"); ax.set_title("Calibration real Newton: inner work reduction, no global iteration change")
    for b, r in zip(bars, routed["rows"]): ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (.25 if b.get_height() >= 0 else -.75), f"{-r['local_change_percent']:.2f}%", ha="center", fontsize=9)
    ax.text(.99, .97, "Global iterations record = hybrid\n42, 42, 35, 83", transform=ax.transAxes, ha="right", va="top", fontsize=8, bbox=dict(facecolor="white", alpha=.8, edgecolor="#cccccc")); ax.grid(axis="y", alpha=.25); fig.tight_layout(); fig.savefig(FIG / "fig2_inner_newton_reduction.png", dpi=180); fig.savefig(FIG / "fig2_inner_newton_reduction.pdf"); plt.close(fig)
    # ---- Figure 3: CPU cost decomposition ----------------------------
    fig, ax = plt.subplots(figsize=(9, 5)); xx = np.arange(4); ax.bar(xx - .25, [r["off_cpu_s"] for r in cost_rows], .25, label="Predictor off"); ax.bar(xx, [r["record_cpu_s"] for r in cost_rows], .25, label="Record (inference + per-state diagnostics)"); ax.bar(xx + .25, [r["hybrid_cpu_s"] for r in cost_rows], .25, label="Hybrid initial guess (non-silent)")
    ax.set_xticks(xx, labels); ax.set_ylabel("Abaqus reported analysis CPU (s)"); ax.set_title("Non-silent W16 jobs: total CPU includes per-state diagnostics"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.25)
    for i, r in enumerate(cost_rows): ax.text(i + .25, r["hybrid_cpu_s"] + 1, f"+{r['net_hybrid_over_off_s']:.0f} s vs off", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig3_cpu_cost_decomposition.png", dpi=180); fig.savefig(FIG / "fig3_cpu_cost_decomposition.pdf"); plt.close(fig)
    # ---- Figure 4: W19 matched silent timing --------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9, 4)); idx = [1, 2, 3, 4]
    axes[0].plot(idx, opt_cpu, "o-", label="W16 expert (silent)"); axes[0].plot(idx, off_cpu, "s--", label="Predictor off"); axes[0].set_title("CPU seconds"); axes[0].set_xlabel("Counterbalanced pair"); axes[0].set_xticks(idx); axes[0].legend(); axes[0].grid(alpha=.25)
    axes[1].plot(idx, opt_wall, "o-", label="W16 expert (silent)"); axes[1].plot(idx, off_wall, "s--", label="Predictor off"); axes[1].set_title("Reported wall seconds"); axes[1].set_xlabel("Counterbalanced pair"); axes[1].set_xticks(idx); axes[1].legend(); axes[1].grid(alpha=.25)
    fig.suptitle("W19 matched silent timing: actual W16 tension expert on one calibration RVE"); fig.tight_layout(); fig.savefig(FIG / "fig4_alternating_timing.png", dpi=180); fig.savefig(FIG / "fig4_alternating_timing.pdf"); plt.close(fig)
    source_manifest = {"schema_version": "polycrystal_w17_figure_sources_v1", "figures": [{"file": f"results/polycrystal_closure/figures/{p}", "sha256": sha(FIG / p)} for p in ["fig1_validation_accuracy.png", "fig1_validation_accuracy.pdf", "fig2_inner_newton_reduction.png", "fig2_inner_newton_reduction.pdf", "fig3_cpu_cost_decomposition.png", "fig3_cpu_cost_decomposition.pdf", "fig4_alternating_timing.png", "fig4_alternating_timing.pdf"]], "data": [{"file": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(p)} for p in sorted(data_dir.glob("*.csv"))]}
    save_json("figure_source_manifest.json", source_manifest)
    # ---- Internal review / classification ----------------------------
    review = {"schema_version": "polycrystal_w19_internal_review_v2", "classification_proposed": "method and local-utility positive; engineering end-to-end boundary", "human_signatures": {r: "pending" for r in ["R2_mechanics", "R3_statistics_ML", "R4_scope"]}, "checks": {"claim_ledger_complete": True, "figures_have_source_data": True, "no_new_final_RVE_opened": True, "global_not_claimed_without_iteration_reduction": True, "seeds_not_counted_as_independent_RVE": True, "timing_not_generalized_beyond_one_RVE": True, "matched_w16_candidate_identity_verified": True, "nonsilent_and_silent_cost_separated": True, "S06_restart_fault_stress": "not_complete_disclosed", "production_mesh_parallel_claim": "not_made"}, "release_status": "internal_release_candidate_not_external_publication"}
    save_json("internal_review.json", review)
    # ---- Sanitized code/report release candidate ---------------------
    report = ROOT / "docs/polycrystal_closure/polycrystal_methods_boundary_report_zh.md"
    readme = ROOT / "docs/polycrystal_closure/RELEASE_README.md"
    selected: list[Path] = []
    selected += [report, readme, ROOT / "docs/polycrystal_post_w16_revised_plan_zh.md", ROOT / "docs/polycrystal_w19/w19_matched_silent_timing_zh.md", ROOT / "results/polycrystal_w19/tension_matched_timing_report.json"]
    selected += sorted(FIG.glob("*.png")) + sorted(FIG.glob("*.pdf")) + sorted(data_dir.glob("*.csv"))
    selected += [OUT / n for n in ["claim_ledger.json", "cost_decomposition.json", "statistical_scope.json", "figure_source_manifest.json", "internal_review.json"]]
    selected += sorted(p for p in (ROOT / "src_polycrystal").glob("*.py"))
    selected += sorted(p for p in (ROOT / "tests").glob("test_polycrystal*.py"))
    selected += sorted(p for p in (ROOT / "configs").glob("polycrystal*.json"))
    selected = [p for p in selected if p.is_file()]
    archive = OUT / "polycrystal_boundary_release_candidate.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        sums = []
        for p in selected:
            rel = str(p.relative_to(ROOT)).replace("\\", "/"); z.write(p, rel); sums.append(f"{sha(p)}  {rel}")
        z.writestr("SHA256SUMS.txt", "\n".join(sorted(sums)) + "\n")
    release = {"schema_version": "polycrystal_w18_release_candidate_v1", "status": "internal_sanitized_code_report_candidate_pending_R1_R4_review", "archive": str(archive.relative_to(ROOT)).replace("\\", "/"), "archive_bytes": archive.stat().st_size, "archive_sha256": sha(archive), "included_files": len(selected) + 1, "includes": ["closure report", "figures/source data", "closure JSON", "project-owned polycrystal source", "tests", "polycrystal configs"], "excludes": ["licensed/vendor Fortran source and binaries", "large H5/model weights", "dirty manuscript files", "private/internal raw logs"], "license_and_doi": {"vendor_sources_redistributed": False, "doi": None, "external_publication": False}, "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()}}
    save_json("release_candidate_manifest.json", release)
    closure_paths = [ROOT / "src_polycrystal/build_closure.py", ROOT / "tests/test_polycrystal_closure.py", REPORT := report, readme, ROOT / "docs/polycrystal_post_w16_revised_plan_zh.md", ROOT / "docs/polycrystal_w19/w19_matched_silent_timing_zh.md", ROOT / "src_polycrystal/w19_matched_silent_timing.py", ROOT / "tests/test_polycrystal_w19.py", ROOT / "results/polycrystal_w19/tension_matched_timing_report.json"]
    closure_paths += sorted(p for p in OUT.iterdir() if p.is_file() and p.name not in {"closure_manifest.json"})
    closure_paths += sorted(FIG.glob("*.png")) + sorted(FIG.glob("*.pdf")) + sorted(data_dir.glob("*.csv"))
    unique_closure = sorted({p.resolve() for p in closure_paths if p.is_file()}, key=lambda p: str(p.relative_to(ROOT)).replace("\\", "/"))
    closure_manifest = {"schema_version": "polycrystal_w18_closure_manifest_v1", "generated_at_utc": datetime.now(timezone.utc).isoformat(), "artifacts": [{"path": str(p.relative_to(ROOT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha(p)} for p in unique_closure], "note": "Manifest excludes itself; release-candidate ZIP SHA is also recorded in release_candidate_manifest.json."}
    save_json("closure_manifest.json", closure_manifest)
    print(json.dumps({"claims": len(claims), "figures": 8, "archive_bytes": archive.stat().st_size, "archive_sha256": release["archive_sha256"], "classification": review["classification_proposed"]}))


if __name__ == "__main__": main()
