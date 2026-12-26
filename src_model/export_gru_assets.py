"""Export trained residual GRUs and their frozen normalizer for Fortran.

Tensor order is the streaming ABI consumed by ``online_predict.f``:
weight_ih, weight_hh, bias_ih, bias_hh, head.weight, head.bias.  PyTorch
float32 parameters are widened to little-endian float64 for native Fortran
stream reads.  An independent parity test must be run before deployment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
NORMALIZER_KEYS = [
    "prev_stress_mean", "prev_stress_scale",
    "current_LE_mean", "current_LE_scale",
    "delta_LE_mean", "delta_LE_scale",
    "prev_SDV_mean", "prev_SDV_scale",
    "delta_stress_mean", "delta_stress_scale",
]
STATE_KEYS = [
    "gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0",
    "gru.bias_hh_l0", "head.weight", "head.bias",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--normalizer",
        default=str(ROOT / "results" / "adjustment_v2_corrected" / "train_only_residual_normalizer.json"),
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"format": "residual_gru_fortran_v2_f64", "models": [], "normalizer": {}}
    for i, source in enumerate(args.models):
        src = Path(source)
        obj = torch.load(src, map_location="cpu", weights_only=False)
        sd = obj["state_dict"]
        arrays = [sd[k].detach().cpu().numpy().astype("<f8").ravel(order="C") for k in STATE_KEYS]
        assert [a.size for a in arrays] == [5760, 12288, 192, 192, 384, 6]
        flat = np.concatenate(arrays)
        dst = out / f"gru_model_{i}.bin"
        flat.tofile(dst)
        manifest["models"].append(
            {
                "order": i, "source": str(src.resolve()), "source_sha256": sha256(src),
                "export": str(dst.resolve()), "export_sha256": sha256(dst),
                "seed": obj.get("seed"), "best_epoch": obj.get("best_epoch"),
                "symmetry_version": obj.get("symmetry_version"),
            }
        )
    norm_src = Path(args.normalizer)
    norm_obj = json.loads(norm_src.read_text(encoding="utf-8"))
    assert norm_obj["fitted_split"] == "train"
    flat_norm = np.concatenate([np.asarray(norm_obj[k], dtype="<f8") for k in NORMALIZER_KEYS])
    assert flat_norm.size == 72
    norm_dst = out / "residual_normalizer.bin"
    flat_norm.tofile(norm_dst)
    manifest["normalizer"] = {
        "order": NORMALIZER_KEYS, "source": str(norm_src.resolve()),
        "source_sha256": sha256(norm_src), "export": str(norm_dst.resolve()),
        "export_sha256": sha256(norm_dst),
    }
    (out / "asset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out.resolve()), "models": len(manifest["models"])}, indent=2))


if __name__ == "__main__":
    main()
