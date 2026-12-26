"""Export one stateful online-consistent v3 GRU and its train-only normalizer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "head.weight", "head.bias"]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--normalizer", default=str(ROOT / "data_processed" / "online_v3" / "normalizer_v3.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    obj = torch.load(a.model, map_location="cpu", weights_only=False)
    if obj.get("kind") != "online_consistent_v3":
        raise RuntimeError("not a v3 checkpoint")
    arrays = [obj["state_dict"][k].detach().cpu().numpy().astype("<f8").ravel() for k in KEYS]
    flat = np.concatenate(arrays); assert flat.size == 18822
    w = out / "gru_model_0.bin"; flat.tofile(w)
    n = json.loads(Path(a.normalizer).read_text())
    im, isc, om, osc = [np.asarray(n[k], dtype="<f8") for k in ["input_mean", "input_scale", "target_mean", "target_scale"]]
    # Legacy streaming ABI: stress/LE/dLE/SDV means+scales, then target mean+scale.
    norm = np.concatenate([im[0:6], isc[0:6], im[6:12], isc[6:12], im[12:18], isc[12:18],
                           im[18:30], isc[18:30], om, osc]); assert norm.size == 72
    nb = out / "residual_normalizer.bin"; norm.tofile(nb)
    manifest = {"format": "online_consistent_v3", "model": str(Path(a.model).resolve()), "model_sha256": sha(a.model),
                "gru_model_0.bin_sha256": sha(w), "normalizer_source": str(Path(a.normalizer).resolve()),
                "normalizer_source_sha256": sha(a.normalizer), "residual_normalizer.bin_sha256": sha(nb),
                "initial_hidden": "exact zero; no artificial frame0", "target_frame": "evolving gmatinv_t crystal frame"}
    (out / "asset_manifest_v3.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
