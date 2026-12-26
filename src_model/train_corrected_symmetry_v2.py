"""Corrected cubic-symmetry GRU experiment (signed-slip version 2).

This is a deliberately isolated successor to ``train_week9_variants.py``.
The archived week-9 script remains unchanged for audit.  The only modelling
change here is the correct transformation of signed FCC slip variables:
under a cubic change of crystal axes a slip channel is both permuted and,
when the mapped slip direction/normal pair reverses its Schmid orientation,
multiplied by -1.

All variants use formal train for fitting and validation for early stopping.
Calibration and formal test splits are never loaded.
"""
from __future__ import annotations

import copy
import itertools
import json
import math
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

ROOT = Path(r"D:\lunwen")
SEED = int(os.environ.get("WEEK9_SEED", "20261224"))
OUT = ROOT / "results" / "corrected_symmetry_v2" / f"seed_{SEED}"
MODELS = ROOT / "models" / "corrected_symmetry_v2" / f"seed_{SEED}"
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
WINDOW = 120
STRIDE = 60
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
manifest = json.loads((ROOT / "configs" / "formal_manifest_v1.json").read_text())["trajectories"]
case_by_id = {row["trajectory_id"]: row for row in manifest}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def oxford_matrix(e):
    p1, P, p2 = np.radians(e)
    c1, c2, s1, s2, cp, sp = np.cos(p1), np.cos(p2), np.sin(p1), np.sin(p2), np.cos(P), np.sin(P)
    return np.array([[c1*c2-s1*s2*cp, s1*c2+c1*s2*cp, s2*sp],
                     [-c1*s2-s1*c2*cp, -s1*s2+c1*c2*cp, c2*sp],
                     [s1*sp, -c1*sp, cp]], float)


def vec_to_mat(v):
    m = np.empty(v.shape[:-1] + (3, 3), float)
    m[..., 0, 0], m[..., 1, 1], m[..., 2, 2] = v[..., 0], v[..., 1], v[..., 2]
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3]
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4]
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5]
    return m


def mat_to_vec(m):
    return np.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2],
                     m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]], axis=-1)


def crystal_stress(v, R):
    return mat_to_vec(R.T @ vec_to_mat(v) @ R)


def crystal_strain_engineering(v, R):
    m = vec_to_mat(v)
    m[..., 0, 1] = m[..., 1, 0] = v[..., 3] / 2
    m[..., 0, 2] = m[..., 2, 0] = v[..., 4] / 2
    m[..., 1, 2] = m[..., 2, 1] = v[..., 5] / 2
    c = R.T @ m @ R
    return np.stack([c[..., 0, 0], c[..., 1, 1], c[..., 2, 2],
                     2*c[..., 0, 1], 2*c[..., 0, 2], 2*c[..., 1, 2]], axis=-1)


def sample_increment(v, R):
    return mat_to_vec(R @ vec_to_mat(v) @ R.T)


def mises_tensor(a):
    a11, a22, a33, a12, a13, a23 = a[..., 0], a[..., 1], a[..., 2], a[..., 3], a[..., 4], a[..., 5]
    return np.sqrt(.5*((a11-a22)**2+(a22-a33)**2+(a33-a11)**2)+3*(a12**2+a13**2+a23**2))


def load_raw(split):
    fname = "training_dataset_v1.h5" if split == "train" else split + "_dataset_v1.h5"
    result = []
    with h5py.File(ROOT / "data_raw" / "formal_v1" / split / fname, "r") as h:
        for pid in h["trajectories"]:
            c = case_by_id[pid]
            R = oxford_matrix(c["euler_deg"])
            g = h["trajectories"][pid]
            s = g["stress_ip"][:].astype(np.float64)
            le = g["log_strain_ip"][:].astype(np.float64)
            sdv = g["sdv_ip"][:].astype(np.float64)
            result.append({"id": pid, "family": c["family"], "R": R, "S_global": s,
                           "S_c": crystal_stress(s, R), "LE_c": crystal_strain_engineering(le, R), "SDV": sdv})
    return result


def stats(a, floor=1e-8):
    return a.mean(axis=0), np.maximum(a.std(axis=0), floor)


print("LOADING_TRAIN_VALIDATION", flush=True)
trainraw = load_raw("train")
valraw = load_raw("validation")

# Exactly reproduce the frozen v2 train-only normalizer; do not refit for variants.
frozen = json.loads((ROOT / "results" / "adjustment_v2_corrected" / "train_only_residual_normalizer.json").read_text())
m_ps, s_ps = np.array(frozen["prev_stress_mean"]), np.array(frozen["prev_stress_scale"])
m_le, s_le = np.array(frozen["current_LE_mean"]), np.array(frozen["current_LE_scale"])
m_dle, s_dle = np.array(frozen["delta_LE_mean"]), np.array(frozen["delta_LE_scale"])
m_sd, s_sd = np.array(frozen["prev_SDV_mean"]), np.array(frozen["prev_SDV_scale"])
m_ds, s_ds = np.array(frozen["delta_stress_mean"]), np.array(frozen["delta_stress_scale"])

# Auxiliary target: current increment of each of the 12 committed SDVs.
train_aux = []
for d in trainraw:
    sdv = d["SDV"]
    delta = np.zeros_like(sdv)
    delta[1:] = sdv[1:] - sdv[:-1]
    train_aux.append(delta.reshape(-1, 12))
train_aux = np.concatenate(train_aux)
m_sdv_delta, s_sdv_delta = stats(train_aux)


def make_sequences(raw):
    xs, ys, auxs, ids, lens, Rs = [], [], [], [], [], []
    for d in raw:
        sc, lec, sdv = d["S_c"], d["LE_c"], d["SDV"]
        F = len(sc)
        prevS = np.zeros_like(sc); prevS[1:] = sc[:-1]
        prevSDV = np.zeros_like(sdv); prevSDV[1:] = sdv[:-1]
        dlec = np.zeros_like(lec); dlec[1:] = lec[1:] - lec[:-1]
        target = np.zeros_like(sc); target[1:] = sc[1:] - sc[:-1]
        dsdv = np.zeros_like(sdv); dsdv[1:] = sdv[1:] - sdv[:-1]
        pS = (prevS - m_ps) / s_ps
        cur = (lec - m_le) / s_le
        dd = (dlec - m_dle) / s_dle
        sv = (prevSDV - m_sd) / s_sd
        tt = (target - m_ds) / s_ds
        aa = (dsdv - m_sdv_delta) / s_sdv_delta
        x = np.concatenate([pS, cur, dd, sv], axis=2).astype(np.float32)
        for ip in range(8):
            xs.append(x[:, ip, :]); ys.append(tt[:, ip, :].astype(np.float32))
            auxs.append(aa[:, ip, :].astype(np.float32)); ids.append(d["id"]); lens.append(F); Rs.append(d["R"])
    return xs, ys, auxs, ids, lens, Rs


print("BUILD_SEQUENCES", flush=True)
tx, ty, ta, tids, tlens, trs = make_sequences(trainraw)
vx, vy, va, vids, vlens, vrs = make_sequences(valraw)
starts = []
for si, a in enumerate(tx):
    L = len(a)
    s = list(range(0, L - WINDOW + 1, STRIDE)) if L >= WINDOW else []
    if not s or s[-1] != L - WINDOW:
        s.append(L - WINDOW)
    starts += [(si, int(k)) for k in s]


class WindowData(Dataset):
    def __init__(self, index, auxiliary=False):
        self.index, self.auxiliary = index, auxiliary
    def __len__(self):
        return len(self.index)
    def __getitem__(self, i):
        si, s = self.index[i]
        x = torch.from_numpy(tx[si][s:s+WINDOW]); y = torch.from_numpy(ty[si][s:s+WINDOW])
        return (x, y, torch.from_numpy(ta[si][s:s+WINDOW])) if self.auxiliary else (x, y)


class ResidualGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(30, 64, batch_first=True)
        self.head = nn.Linear(64, 6)
    def forward(self, x):
        return self.head(self.gru(x)[0])


class GroupNormRegime(nn.Module):
    """GRU followed by channel-group normalization at every material state."""
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(30, 64, batch_first=True)
        self.norm = nn.GroupNorm(8, 64)
        self.head = nn.Linear(64, 6)
    def forward(self, x):
        h = self.gru(x)[0]
        h = self.norm(h.reshape(-1, 64)).reshape(x.shape[0], x.shape[1], 64)
        return self.head(h)


class MultiTaskGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(30, 64, batch_first=True)
        self.head = nn.Linear(64, 18)
    def forward(self, x):
        return self.head(self.gru(x)[0])


# Exact FCC {111}<110> twelve-system definitions from the UMAT.
FCC_D = np.array([[1,-1,0],[0,1,-1],[1,0,-1],[1,1,0],[0,1,-1],[1,0,1],
                  [1,1,0],[0,1,1],[1,0,-1],[1,-1,0],[0,1,1],[1,0,1]], float)
FCC_N = np.array([[1,1,1]]*3 + [[-1,1,1]]*3 + [[1,-1,1]]*3 + [[1,1,-1]]*3, float)
FCC_D /= np.linalg.norm(FCC_D, axis=1)[:, None]; FCC_N /= np.linalg.norm(FCC_N, axis=1)[:, None]
cubic_Q = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product([-1, 1], repeat=3):
        Q = np.zeros((3, 3))
        for j in range(3):
            Q[perm[j], j] = signs[j]
        if np.linalg.det(Q) > .5:
            cubic_Q.append(Q)
assert len(cubic_Q) == 24


def tensor_rotation_matrix(Q):
    M = np.zeros((6, 6))
    for j in range(6):
        basis = np.zeros(6); basis[j] = 1
        M[:, j] = mat_to_vec(Q.T @ vec_to_mat(basis) @ Q)
    return M


eng_matrices, stress_matrices, sdv_perms, sdv_signs = [], [], [], []
for Q in cubic_Q:
    stress_matrices.append(tensor_rotation_matrix(Q))
    E = np.zeros((6, 6))
    for j in range(6):
        basis = np.zeros(6); basis[j] = 1
        tensor = np.array([basis[0], basis[1], basis[2], basis[3]/2, basis[4]/2, basis[5]/2])
        rot = tensor_rotation_matrix(Q) @ tensor
        E[:, j] = [rot[0], rot[1], rot[2], 2*rot[3], 2*rot[4], 2*rot[5]]
    eng_matrices.append(E)
    Dp, Np = FCC_D @ Q, FCC_N @ Q
    old_to_new = []
    for i in range(12):
        candidates = []
        for j in range(12):
            dot_d = Dp[i] @ FCC_D[j]
            dot_n = Np[i] @ FCC_N[j]
            if abs(abs(dot_d) - 1) < 1e-8 and abs(abs(dot_n) - 1) < 1e-8:
                # gamma_sum is signed: cpsolver.f integrates gammadot*dt.
                # The target channel j is the old channel i times
                # sign(dot_d*dot_n).  Both vectors reversing leaves the
                # Schmid tensor unchanged; reversing only one reverses it.
                candidates.append((j, int(np.sign(dot_d * dot_n))))
        if len(candidates) != 1:
            raise RuntimeError("invalid cubic slip-system permutation")
        old_to_new.append(candidates[0])
    perm = [j for j, _ in old_to_new]
    # perm maps old slip system i -> rotated system j.  For gather, row j
    # must return the old channel i that becomes new channel j: use inverse.
    inverse_perm = np.argsort(perm)
    sdv_perms.append(inverse_perm.tolist())
    # Sign attached to each *output* channel j.  Derive it from the old
    # channel i which gather moves into output j.
    signs_output_channel = [0] * 12
    for i, (j, sign_ij) in enumerate(old_to_new):
        if signs_output_channel[j] != 0:
            raise RuntimeError("cubic slip map is not bijective")
        signs_output_channel[j] = sign_ij
    sdv_signs.append(signs_output_channel)
identity = next(i for i, Q in enumerate(cubic_Q) if np.allclose(Q, np.eye(3)))
SM = torch.tensor(np.array(stress_matrices), dtype=torch.float32, device=device)
EM = torch.tensor(np.array(eng_matrices), dtype=torch.float32, device=device)
SP = torch.tensor(np.array(sdv_perms), dtype=torch.long, device=device)
SGN = torch.tensor(np.array(sdv_signs), dtype=torch.float32, device=device)


def rotate_tensor(v, matrices, q):
    return torch.einsum("bij,btj->bti", matrices[q], v)


def rotate_engineering(v, q):
    tensor = torch.cat([v[..., :3], v[..., 3:] / 2], dim=-1)
    rotated = rotate_tensor(tensor, SM, q)
    return torch.cat([rotated[..., :3], rotated[..., 3:] * 2], dim=-1)


stats_t = {name: torch.tensor(value, dtype=torch.float32, device=device)
           for name, value in {"mps": m_ps, "sps": s_ps, "mle": m_le, "sle": s_le,
                               "mdle": m_dle, "sdle": s_dle, "msd": m_sd, "ssd": s_sd,
                               "mds": m_ds, "sds": s_ds}.items()}


def augment_cubic(x, y, generator):
    B, T, _ = x.shape
    q = torch.randint(0, 24, (B,), generator=generator, device=device)
    q[:B//2] = identity  # retain an untransformed half in every mini-batch
    pS = rotate_tensor(x[..., 0:6] * stats_t["sps"] + stats_t["mps"], SM, q)
    cur = rotate_engineering(x[..., 6:12] * stats_t["sle"] + stats_t["mle"], q)
    dd = rotate_engineering(x[..., 12:18] * stats_t["sdle"] + stats_t["mdle"], q)
    raw_sdv = x[..., 18:30] * stats_t["ssd"] + stats_t["msd"]
    perm = SP[q].view(B, 1, 12).expand(B, T, 12)
    perm_sdv = raw_sdv.gather(2, perm) * SGN[q].view(B, 1, 12)
    xx = torch.cat([(pS-stats_t["mps"])/stats_t["sps"], (cur-stats_t["mle"])/stats_t["sle"],
                    (dd-stats_t["mdle"])/stats_t["sdle"], (perm_sdv-stats_t["msd"])/stats_t["ssd"]], dim=-1)
    raw_y = rotate_tensor(y * stats_t["sds"] + stats_t["mds"], SM, q)
    return xx, (raw_y-stats_t["mds"])/stats_t["sds"]


def pad_validation():
    N, Lmax = len(vx), max(map(len, vx))
    x = np.zeros((N, Lmax, 30), np.float32); y = np.zeros((N, Lmax, 6), np.float32)
    mask = np.zeros((N, Lmax), bool)
    for i, (a, b) in enumerate(zip(vx, vy)):
        n = len(a); x[i, :n] = a; y[i, :n] = b; mask[i, :n] = True; mask[i, 0] = False
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)


vX, vY, vMask = pad_validation()


@torch.no_grad()
def predict(model, variant, batch=64):
    model.eval(); outputs = []
    for i in range(0, len(vX), batch):
        output = model(vX[i:i+batch].to(device))
        if variant == "multitask_sdv":
            output = output[..., :6]
        outputs.append(output.cpu())
    p = torch.cat(outputs).numpy()
    pred_delta_c = p * s_ds.astype(np.float32) + m_ds.astype(np.float32)
    N, L, _ = pred_delta_c.shape
    pred_global = np.zeros((N, L, 6), np.float32)
    for i in range(N):
        R = vrs[i]; n = vlens[i]
        sg = valraw[i//8]["S_global"][:, i % 8, :]
        prev = np.zeros((L, 6), np.float32)
        if n > 1:
            prev[1:n] = sg[:-1]
        pred_global[i] = prev + sample_increment(pred_delta_c[i], R)
        pred_global[i, 0] = 0
    return pred_global


def metrics(pred):
    truth = np.zeros_like(pred); mask = vMask.numpy()
    for i in range(len(pred)):
        n = vlens[i]; truth[i, :n] = valraw[i//8]["S_global"][:, i % 8, :]
    err = (pred - truth)[mask]; y = truth[mask]
    ae = np.abs(err); vp, vt = mises_tensor(pred[mask]), mises_tensor(y); ve = vp - vt
    return {
        "n_point_states": int(mask.sum()),
        "overall_component_rmse_MPa": float(np.sqrt(np.mean(err**2))),
        "overall_component_mae_MPa": float(np.mean(ae)),
        "component_rmse_MPa": np.sqrt(np.mean(err**2, axis=0)).tolist(),
        "abs_error_p95_MPa": float(np.percentile(ae, 95)),
        "abs_error_p99_MPa": float(np.percentile(ae, 99)),
        "abs_error_max_MPa": float(ae.max()),
        "mises_rmse_MPa": float(np.sqrt(np.mean(ve**2))),
        "mises_mae_MPa": float(np.mean(np.abs(ve))),
    }


sds_t = torch.tensor(s_ds, dtype=torch.float32, device=device)
mds_t = torch.tensor(m_ds, dtype=torch.float32, device=device)
raw_delta_train = np.concatenate([y[1:].reshape(-1, 6) * s_ds.astype(np.float32) +
                                  m_ds.astype(np.float32) for y in ty])
mises_delta_rms = max(float(np.sqrt(np.mean(mises_tensor(raw_delta_train)**2))), 1e-6)


def mises_normalized(z):
    raw = z * sds_t + mds_t
    a11, a22, a33, a12, a13, a23 = raw[..., 0], raw[..., 1], raw[..., 2], raw[..., 3], raw[..., 4], raw[..., 5]
    return torch.sqrt(torch.clamp(.5*((a11-a22)**2+(a22-a33)**2+(a33-a11)**2) +
                                  3*(a12**2+a13**2+a23**2), min=1e-16)) / mises_delta_rms


def train_variant(variant, epochs=120, patience=15):
    set_seed(SEED)
    auxiliary = variant == "multitask_sdv"
    loader = DataLoader(WindowData(starts, auxiliary), batch_size=64, shuffle=True, num_workers=0)
    model = {"mse_only": ResidualGRU, "cubic_symmetry": ResidualGRU,
             "multitask_sdv": MultiTaskGRU, "groupnorm_regime": GroupNormRegime}[variant]().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=.5, patience=3)
    best, bad, history, t0 = 1e9, 0, [], time.time()
    aug_generator = torch.Generator(device=device); aug_generator.manual_seed(SEED + 9001)
    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0; n_batches = 0
        for batch in loader:
            if auxiliary:
                xb, yb = batch[0].to(device), batch[1].to(device)
                aux = batch[2].to(device)
            else:
                xb, yb = batch[0].to(device), batch[1].to(device); aux = None
            if variant == "cubic_symmetry":
                xb, yb = augment_cubic(xb, yb, aug_generator)
            opt.zero_grad(set_to_none=True)
            output = model(xb)
            if auxiliary:
                pred = output[..., :6]
                stress_loss = torch.mean((pred-yb)**2) + .15*torch.mean((mises_normalized(pred)-mises_normalized(yb))**2)
                aux_loss = torch.mean((output[..., 6:]-aux)**2)
                loss = stress_loss + .2*aux_loss
            else:
                pred = output
                mse = torch.mean((pred-yb)**2)
                loss = mse if variant == "mse_only" else mse + .15*torch.mean((mises_normalized(pred)-mises_normalized(yb))**2)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            total += float(loss.detach()); n_batches += 1
        pp = predict(model, variant); mm = metrics(pp); vloss = mm["overall_component_rmse_MPa"]
        row = {"epoch": epoch, "train_loss": total/n_batches, "val_component_rmse_MPa": vloss,
               "val_mises_rmse_MPa": mm["mises_rmse_MPa"], "elapsed_s": time.time()-t0}
        history.append(row); sched.step(vloss)
        print("WEEK9_EPOCH", variant, json.dumps(row), flush=True)
        if vloss < best:
            best, bad, best_epoch = vloss, 0, epoch
            best_state = copy.deepcopy(model.state_dict()); best_pred = pp; best_metrics = mm
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "kind": variant, "input_dim": 30,
                "output_dim": 18 if auxiliary else 6, "seed": SEED, "best_epoch": best_epoch,
                "normalizer": "adjustment_v2_corrected/train_only_residual_normalizer.json",
                "symmetry_version": "signed_sdv_v2",
                "sdv_delta_mean": m_sdv_delta.tolist(), "sdv_delta_scale": s_sdv_delta.tolist()},
               MODELS / (variant + ".pt"))
    pd.DataFrame(history).to_csv(OUT / (variant + "_history.csv"), index=False)
    np.save(OUT / (variant + "_validation_predictions_global.npy"), best_pred.astype(np.float32))
    return {"variant": variant, "parameters": int(sum(p.numel() for p in model.parameters())),
            "best_epoch": best_epoch, "elapsed_s": time.time()-t0, "validation": best_metrics}


if __name__ == "__main__":
    results = {}
    requested = os.environ.get("WEEK9_VARIANT")
    variants = [requested] if requested else ["mse_only", "cubic_symmetry", "multitask_sdv", "groupnorm_regime"]
    for variant_name in variants:
        set_seed(SEED)
        print("WEEK9_START", variant_name, flush=True)
        results[variant_name] = train_variant(variant_name)
        (OUT / "corrected_metrics.json").write_text(
            json.dumps({"seed": SEED, "variant": variant_name, "models": results}, indent=2),
            encoding="utf-8",
        )
        print("WEEK9_DONE", variant_name, json.dumps(results[variant_name]), flush=True)
