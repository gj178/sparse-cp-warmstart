"""Export polycrystal-trained checkpoints to the Fortran streaming ABI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .w8_poly_train import ROOT, SEEDS

KEYS = ["gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "head.weight", "head.bias"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_gru(model_path: Path, target: Path, normalizer: dict) -> None:
    obj = torch.load(model_path, map_location="cpu", weights_only=False)
    flat = np.concatenate([obj["state_dict"][k].detach().cpu().numpy().astype("<f8").ravel() for k in KEYS])
    if flat.size != 18822:
        raise AssertionError(flat.size)
    flat.tofile(target)


def export_ensemble() -> dict:
    out = ROOT / "results/polycrystal_w8/assets/poly_gru_ensemble5"
    out.mkdir(parents=True, exist_ok=True)
    norm_path = ROOT / "data_polycrystal_w8/normalizer_d03_train_only_v1.json"
    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    im, isc, om, osc = [np.asarray(norm[k], dtype="<f8") for k in ["input_mean", "input_scale", "target_mean", "target_scale"]]
    normalizer = np.concatenate([im[0:6], isc[0:6], im[6:12], isc[6:12], im[12:18], isc[12:18], im[18:30], isc[18:30], om, osc])
    if normalizer.size != 72:
        raise AssertionError(normalizer.size)
    normalizer.astype("<f8").tofile(out / "residual_normalizer.bin")
    records = []
    for index, seed in enumerate(SEEDS):
        src = ROOT / "models/polycrystal_w8" / f"gru_poly_seed{seed}" / "gru64.pt"
        dst = out / f"gru_model_{index}.bin"
        write_gru(src, dst, norm)
        records.append({"fortran_index": index, "seed": seed, "checkpoint": str(src.relative_to(ROOT)).replace("\\", "/"), "checkpoint_sha256": sha(src), "binary_sha256": sha(dst)})
    manifest = {
        "schema_version": "polycrystal_w8_fortran_assets_v1", "kind": "poly_gru_ensemble5", "normalizer_source": str(norm_path.relative_to(ROOT)).replace("\\", "/"),
        "normalizer_sha256": sha(norm_path), "residual_normalizer_bin_sha256": sha(out / "residual_normalizer.bin"), "members": records,
        "note": "Runtime Fortran streams five independently seeded polycrystal-trained GRU states; it is not the inherited single-cell ensemble.",
    }
    (out / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def export_mlp() -> dict:
    seed = 20261226
    hidden = 24
    src = ROOT / "models/polycrystal_w8" / f"sparse_mlp{hidden}_seed{seed}.pt"
    obj = torch.load(src, map_location="cpu", weights_only=False)
    # Streaming order consumed by w8_sparse_predict.f.
    arrays = [obj["state_dict"][k].detach().cpu().numpy().astype("<f8").ravel() for k in ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]]
    flat = np.concatenate(arrays)
    if flat.size != hidden * 30 + hidden + 6 * hidden + 6:
        raise AssertionError(flat.size)
    out = ROOT / "results/polycrystal_w8/assets/poly_sparse_mlp24"
    out.mkdir(parents=True, exist_ok=True)
    flat.tofile(out / "mlp_model.bin")
    norm_path = ROOT / "data_polycrystal_w8/normalizer_d03_train_only_v1.json"
    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    # Same legacy streaming normalizer order as the GRU: six tensor normal
    # components, six engineering-shear components, twelve state variables,
    # then target mean/scale.
    im, isc, om, osc = [np.asarray(norm[k], dtype="<f8") for k in ["input_mean", "input_scale", "target_mean", "target_scale"]]
    normalizer = np.concatenate([im[0:6], isc[0:6], im[6:12], isc[6:12], im[12:18], isc[12:18], im[18:30], isc[18:30], om, osc])
    normalizer.tofile(out / "residual_normalizer.bin")
    manifest = {
        "schema_version": "polycrystal_w8_fortran_assets_v1", "kind": "poly_sparse_mlp24", "hidden": hidden, "seed": seed,
        "checkpoint": str(src.relative_to(ROOT)).replace("\\", "/"), "checkpoint_sha256": sha(src), "mlp_model_bin_sha256": sha(out / "mlp_model.bin"),
        "normalizer_sha256": sha(norm_path), "residual_normalizer_bin_sha256": sha(out / "residual_normalizer.bin"),
        "streaming_order": ["fc1.weight[24,30] row-major", "fc1.bias[24]", "fc2.weight[6,24] row-major", "fc2.bias[6]"],
    }
    (out / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    print(json.dumps(export_ensemble()))
    print(json.dumps(export_mlp()))
