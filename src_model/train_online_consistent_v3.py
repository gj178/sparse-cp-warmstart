"""Train online-consistent residual GRUs from exact accepted-call captures.

v3 differs from v2 in three substantive ways: features use evolving lattice
rotation and actual DSTRAN, targets use the same evolving crystal frame, and
each complete trajectory is trained statefully from zero initial hidden state
without artificial mid-course resets.  Cubic augmentation uses the audited
signed slip map.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import random
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("V3_DATA_BASE", str(ROOT / "data_processed" / "online_v3")))
OUT = Path(os.environ.get("V3_RESULT_DIR", str(ROOT / "results" / "online_consistent_v3")))
MODELS = Path(os.environ.get("V3_MODEL_DIR", str(ROOT / "models" / "online_consistent_v3")))


def mises_np(a):
    return np.sqrt(0.5 * ((a[..., 0] - a[..., 1]) ** 2 + (a[..., 1] - a[..., 2]) ** 2 +
                          (a[..., 2] - a[..., 0]) ** 2) + 3 * (a[..., 3] ** 2 + a[..., 4] ** 2 + a[..., 5] ** 2))


def vec_to_mat(v):
    m = np.empty(v.shape[:-1] + (3, 3), float)
    m[..., 0, 0], m[..., 1, 1], m[..., 2, 2] = v[..., 0], v[..., 1], v[..., 2]
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3]; m[..., 0, 2] = m[..., 2, 0] = v[..., 4]
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5]
    return m


def mat_to_vec(m):
    return np.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]], axis=-1)


def sample_increment(v, G):
    return mat_to_vec(np.swapaxes(G, -1, -2) @ vec_to_mat(v) @ G)


def build_tables():
    D = np.array([[1, -1, 0], [0, 1, -1], [1, 0, -1], [1, 1, 0], [0, 1, -1], [1, 0, 1],
                  [1, 1, 0], [0, 1, 1], [1, 0, -1], [1, -1, 0], [0, 1, 1], [1, 0, 1]], float)
    N = np.array([[1, 1, 1]] * 3 + [[-1, 1, 1]] * 3 + [[1, -1, 1]] * 3 + [[1, 1, -1]] * 3, float)
    D /= np.linalg.norm(D, axis=1)[:, None]; N /= np.linalg.norm(N, axis=1)[:, None]
    qs = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            q = np.zeros((3, 3)); 
            for j in range(3): q[perm[j], j] = signs[j]
            if np.linalg.det(q) > .5: qs.append(q)
    SM, EM, perms, signs_all = [], [], [], []
    for q in qs:
        M = np.zeros((6, 6))
        for j in range(6):
            b = np.zeros(6); b[j] = 1
            M[:, j] = mat_to_vec(q.T @ vec_to_mat(b) @ q)
        SM.append(M)
        E = np.zeros((6, 6))
        for j in range(6):
            b = np.zeros(6); b[j] = 1; ten = np.array([b[0], b[1], b[2], b[3] / 2, b[4] / 2, b[5] / 2])
            rr = M @ ten; E[:, j] = [rr[0], rr[1], rr[2], 2 * rr[3], 2 * rr[4], 2 * rr[5]]
        EM.append(E)
        Dp, Np = D @ q, N @ q; old_new = []
        for i in range(12):
            cand = []
            for j in range(12):
                dd = Dp[i] @ D[j]; nn = Np[i] @ N[j]
                if abs(abs(dd) - 1) < 1e-8 and abs(abs(nn) - 1) < 1e-8:
                    cand.append((j, int(np.sign(dd * nn))))
            assert len(cand) == 1; old_new.append(cand[0])
        perm = [j for j, _ in old_new]; inv = np.argsort(perm); sg = [0] * 12
        for i, (j, si) in enumerate(old_new): sg[j] = si
        perms.append(inv.tolist()); signs_all.append(sg)
    return qs, np.array(SM, np.float32), np.array(EM, np.float32), np.array(perms), np.array(signs_all, np.float32)


class ResidualGRU(nn.Module):
    def __init__(self):
        super().__init__(); self.gru = nn.GRU(30, 64, batch_first=True); self.head = nn.Linear(64, 6)
    def forward(self, x): return self.head(self.gru(x)[0])


class SeqData(Dataset):
    def __init__(self, h5path, mean, scale, ymean, yscale):
        self.x, self.y, self.ids = [], [], []
        with h5py.File(h5path, "r") as h:
            for pid in h["trajectories"]:
                raw = h["trajectories"][pid]["input_raw"][:]  # T,8,30
                tar = h["trajectories"][pid]["target_raw"][:]  # T,8,6
                for ip in range(8):
                    self.x.append(((raw[:, ip, :] - mean) / scale).astype(np.float32))
                    self.y.append(((tar[:, ip, :] - ymean) / yscale).astype(np.float32))
                    self.ids.append(pid)
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return torch.from_numpy(self.x[i]), torch.from_numpy(self.y[i])


def collate(batch):
    b = len(batch); T = max(x.shape[0] for x, _ in batch)
    x = torch.zeros(b, T, 30); y = torch.zeros(b, T, 6); mask = torch.zeros(b, T, dtype=torch.bool)
    for i, (xi, yi) in enumerate(batch):
        n = len(xi); x[i, :n] = xi; y[i, :n] = yi; mask[i, :n] = True
    return x, y, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--variant", choices=["cubic", "nonsym"], default="cubic")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{args.variant}_seed{args.seed}"; OUT.mkdir(parents=True, exist_ok=True); (MODELS / tag).mkdir(parents=True, exist_ok=True)
    # Train-only streamed statistics.
    s1 = np.zeros(30, np.float64); s2 = np.zeros(30, np.float64); c = 0
    t1 = np.zeros(6, np.float64); t2 = np.zeros(6, np.float64)
    with h5py.File(BASE / "train" / "online_v3_sequences.h5", "r") as h:
        for pid in h["trajectories"]:
            a = h["trajectories"][pid]["input_raw"][:].reshape(-1, 30); b = h["trajectories"][pid]["target_raw"][:].reshape(-1, 6)
            s1 += a.sum(0, dtype=np.float64); s2 += (a.astype(np.float64) ** 2).sum(0); t1 += b.sum(0, dtype=np.float64); t2 += (b.astype(np.float64) ** 2).sum(0); c += len(a)
    mean = s1 / c; scale = np.sqrt(np.maximum(s2 / c - mean ** 2, 0)); ymean = t1 / c; yscale = np.sqrt(np.maximum(t2 / c - ymean ** 2, 0))
    scale = np.maximum(scale, 1e-8); yscale = np.maximum(yscale, 1e-8)
    norm = {"version": "online_consistent_v3_train_only", "rows": int(c), "input_mean": mean.tolist(), "input_scale": scale.tolist(),
            "target_mean": ymean.tolist(), "target_scale": yscale.tolist()}
    (BASE / "normalizer_v3.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")
    train = SeqData(BASE / "train" / "online_v3_sequences.h5", mean, scale, ymean, yscale)
    val = SeqData(BASE / "validation" / "online_v3_sequences.h5", mean, scale, ymean, yscale)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=0)
    vx, vy, vmask = collate([val[i] for i in range(len(val))])
    # Validation HDF5 stress/G alignment for physical anchor metrics.
    with h5py.File(BASE / "validation" / "online_v3_sequences.h5", "r") as hv_ids:
        vids = list(hv_ids["trajectories"].keys())
    vtruth, vG = [], []
    with h5py.File(ROOT / "data_raw" / "formal_v1" / "validation" / "validation_dataset_v1.h5", "r") as h, \
         h5py.File(BASE / "validation" / "online_v3_sequences.h5", "r") as hv:
        for pid in vids:
            vtruth.append(h["trajectories"][pid]["stress_ip"][:].astype(np.float32)); vG.append(hv["trajectories"][pid]["G"][:])
    qs, SM0, EM0, SP0, SGN0 = build_tables()
    SM = torch.tensor(SM0, device=device); EM = torch.tensor(EM0, device=device); SP = torch.tensor(SP0, device=device); SGN = torch.tensor(SGN0, device=device)
    st = {n: torch.tensor(v, dtype=torch.float32, device=device) for n, v in {
        "xm": mean, "xs": scale, "ym": ymean, "ys": yscale}.items()}
    def rotate_tensor(v, q): return torch.einsum("bij,btj->bti", SM[q], v)
    def rotate_eng(v, q):
        t = torch.cat([v[..., :3], v[..., 3:] / 2], -1); r = rotate_tensor(t, q)
        return torch.cat([r[..., :3], r[..., 3:] * 2], -1)
    gen = torch.Generator(device=device); gen.manual_seed(args.seed + 9001)
    def augment(x, y):
        if args.variant != "cubic": return x, y
        B, T, _ = x.shape; q = torch.randint(0, 24, (B,), generator=gen, device=device)
        ident = next(i for i, m in enumerate(qs) if np.allclose(m, np.eye(3))); q[:B // 2] = ident
        raw = x * st["xs"] + st["xm"]
        pS = rotate_tensor(raw[..., :6], q); cur = rotate_eng(raw[..., 6:12], q); dd = rotate_eng(raw[..., 12:18], q)
        perm = SP[q].view(B, 1, 12).expand(B, T, 12)
        sv = raw[..., 18:30].gather(2, perm) * SGN[q].view(B, 1, 12)
        xx = torch.cat([(pS - st["xm"][:6]) / st["xs"][:6], (cur - st["xm"][6:12]) / st["xs"][6:12],
                        (dd - st["xm"][12:18]) / st["xs"][12:18], (sv - st["xm"][18:30]) / st["xs"][18:30]], -1)
        rawy = rotate_tensor(y * st["ys"] + st["ym"], q)
        return xx, (rawy - st["ym"]) / st["ys"]
    train_delta = np.concatenate([y * yscale + ymean for y in train.y], axis=0)
    md_rms = max(float(np.sqrt(np.mean(mises_np(train_delta) ** 2))), 1e-6)
    def mises_norm(z):
        raw = z * st["ys"] + st["ym"]; a11, a22, a33, a12, a13, a23 = [raw[..., i] for i in range(6)]
        return torch.sqrt(torch.clamp(.5 * ((a11 - a22) ** 2 + (a22 - a33) ** 2 + (a33 - a11) ** 2) + 3 * (a12 ** 2 + a13 ** 2 + a23 ** 2), min=1e-16)) / md_rms
    def predict_array(model, xin, maskin):
        model.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(xin), 64): outs.append(model(xin[i:i + 64].to(device)).cpu().numpy())
        p = np.concatenate(outs); delta_c = p * yscale + ymean
        n, L, _ = p.shape; pg = np.zeros((n, L, 6), np.float32); truth = np.zeros_like(pg); msk = maskin.numpy(); errs = []
        for i in range(n):
            pid_i = i // 8; ip = i % 8; truth_i = vtruth[pid_i]; G = vG[pid_i][:, ip].astype(np.float64); T = len(G)
            pred_inc = sample_increment(delta_c[i, :T].astype(np.float64), G)
            # v3 has no artificial frame0 output: output index0 is accepted
            # frame1, so its exact previous global stress is zero; output t>0
            # anchors on accepted truth frames 1..T-1.
            prev = np.zeros((L, 6)); prev[1:T] = truth_i[1:T, ip]
            pg[i, :T] = prev[:T] + pred_inc; pg[i, T:] = 0; truth[i, :T] = truth_i[1:T + 1, ip]
            dS_truth = truth_i[1:T + 1, ip] - truth_i[:T, ip]
            errs.append(delta_c[i, :T] - mat_to_vec(G @ vec_to_mat(dS_truth) @ np.swapaxes(G, 1, 2)))
        m = msk; e = (pg - truth)[m]; em = mises_np(pg[m]) - mises_np(truth[m])
        return pg, {"n_point_states": int(m.sum()), "component_RMSE_MPa": float(np.sqrt(np.mean(e * e))), "component_MAE_MPa": float(np.mean(np.abs(e))),
                    "P95_abs_MPa": float(np.percentile(np.abs(e), 95)), "P99_abs_MPa": float(np.percentile(np.abs(e), 99)), "max_abs_MPa": float(np.abs(e).max()),
                    "Mises_RMSE_MPa": float(np.sqrt(np.mean(em * em)))}
    model = ResidualGRU().to(device); opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=.5, patience=3)
    best = 1e9; bad = 0; hist = []; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0; nb = 0
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device); xb, yb = augment(xb, yb)
            pred = model(xb); w = mb.unsqueeze(-1).float(); denom = w.sum() * 6
            mse = ((pred - yb) ** 2 * w).sum() / denom; mres = ((mises_norm(pred) - mises_norm(yb)) ** 2 * mb).sum() / mb.sum()
            loss = mse + .15 * mres; opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss.detach()); nb += 1
        _, mm = predict_array(model, vx, vmask); vl = mm["component_RMSE_MPa"]; sched.step(vl)
        row = {"epoch": ep, "train_loss": tot / nb, "validation_component_RMSE_MPa": vl, "validation_Mises_RMSE_MPa": mm["Mises_RMSE_MPa"], "elapsed_s": time.time() - t0}; hist.append(row)
        print("V3_EPOCH", tag, json.dumps(row), flush=True)
        if vl < best: best = vl; bad = 0; best_state = copy.deepcopy(model.state_dict()); best_mm = mm; best_ep = ep
        else: bad += 1
        if bad >= args.patience: break
    model.load_state_dict(best_state); pg, mm = predict_array(model, vx, vmask)
    np.save(OUT / f"{tag}_validation_predictions_global.npy", pg.astype(np.float32))
    torch.save({"state_dict": model.state_dict(), "kind": "online_consistent_v3", "variant": args.variant, "seed": args.seed, "best_epoch": best_ep,
                "normalizer": str(BASE / "normalizer_v3.json")}, MODELS / tag / "gru64.pt")
    pd.DataFrame(hist).to_csv(OUT / f"{tag}_history.csv", index=False)
    result = {"version": "online_consistent_v3", "variant": args.variant, "seed": args.seed, "parameters": sum(p.numel() for p in model.parameters()),
              "best_epoch": best_ep, "elapsed_s": time.time() - t0, "normalizer_rows": int(c), "validation": mm}
    (OUT / f"{tag}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("V3_DONE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
