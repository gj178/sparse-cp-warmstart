"""Build a SHA-256 manifest for the sparse-residual follow-up."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    explicit = [
        "README.md",
        "src_model/train_sparse_residual.py",
        "src_model/analyze_sparse_residual.py",
        "src_model/audit_sparse_residual.py",
        "src_model/render_sparse_residual_figures.py",
        "src_model/build_sparse_residual_manifest.py",
        "src_data/run_sparse_residual.py",
        "src_data/build_sparse_residual_final.py",
        "src_data/bench_sparse_residual.py",
        "experiments/sparse_residual_2026/sparse_model/online_predict.f",
        "experiments/sparse_residual_2026/sparse_model/sparseU.f",
        "experiments/sparse_residual_2026/sparse_model/build.console.log",
        "experiments/sparse_residual_2026/profile_model/online_predict.f",
        "manuscript/sparse_residual_report_2026-12-26.md",
        "manuscript/sparse_residual_paper_en.md",
        "manuscript/sparse_residual_paper_claim_map.csv",
        "manuscript/sparse_residual_figures/fig1_development_selection.png",
        "manuscript/sparse_residual_figures/fig1_development_selection.pdf",
        "manuscript/sparse_residual_figures/fig2_final_local_iterations.png",
        "manuscript/sparse_residual_figures/fig2_final_local_iterations.pdf",
        "models/sparse_residual_2026/mlp_step004_h24_seed20261226/residual_mlp.pt",
        "models/sparse_residual_2026/mlp_step004_h24_seed20261226/residual_mlp.bin",
        "models/sparse_residual_2026/mlp_step004_h24_seed20261226/metrics.json",
        "models/sparse_residual_2026/mlp_step004_h24_seed20261226/history.json",
        "models/sparse_residual_2026/mlp_step004_h24_seed20261226/asset_manifest.json",
        "results/sparse_residual_2026/summary.json",
        "results/sparse_residual_2026/final_by_trajectory.csv",
        "results/sparse_residual_2026/timing_v1/timing_by_trajectory.csv",
    ]
    globs = [
        "configs/sparse_residual_*.json",
        "results/sparse_residual_2026/final_v1/**/*.json",
        "results/sparse_residual_2026/final_v1/**/*.csv",
        "results/sparse_residual_2026/dev_base_v1/**/*.json",
        "results/sparse_residual_2026/dev_base_v1/**/*.csv",
        "results/sparse_residual_2026/dev_step_v1/**/*.json",
        "results/sparse_residual_2026/dev_step_v1/**/*.csv",
        "results/sparse_residual_2026/dev_residual_v1/**/*.json",
        "results/sparse_residual_2026/dev_residual_v1/**/*.csv",
        "results/sparse_residual_2026/dev_utility_gate_v1/**/*.json",
        "results/sparse_residual_2026/dev_utility_gate_v1/**/*.csv",
        "results/sparse_residual_2026/timing_v1/*.json",
        "results/sparse_residual_2026/profile_v1/**/*.json",
        "results/sparse_residual_2026/profile_v1/**/*.csv",
    ]
    paths = {Path(x) for x in explicit}
    for pattern in globs:
        paths.update(p.relative_to(ROOT) for p in ROOT.glob(pattern) if p.is_file())
    entries = []
    for rel in sorted(paths, key=lambda x: str(x).replace("\\", "/")):
        path = ROOT / rel
        if not path.exists():
            entries.append({"path": rel.as_posix(), "missing": True})
        else:
            entries.append({
                "path": rel.as_posix(), "bytes": path.stat().st_size,
                "sha256": sha(path),
            })
    manifest = {
        "version": "sparse_residual_2026",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": entries,
    }
    target = ROOT / "results/sparse_residual_2026/reproducibility_manifest.json"
    target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "files": len(entries),
        "missing": sum("missing" in x for x in entries),
        "manifest": str(target),
    }, indent=2))


if __name__ == "__main__":
    main()
