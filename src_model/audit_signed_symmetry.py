"""Independent audit of signed FCC slip-variable transformations.

The UMAT stores gammasum = integral(gammadot * dt), which is signed.  This
script verifies, for all 24 proper cubic rotations, which permutation/sign
map satisfies

    sum_i gamma_i Q^T (s_i outer m_i) Q
      = sum_j gamma'_j s_j outer m_j .

It compares the archived week-9 permutation-only convention (no sign) with
the corrected signed convention.  Results are written as JSON for the paper
audit trail; no model or source file is modified.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "corrected_symmetry_v2" / "signed_slip_symmetry_audit.json"

FCC_D = np.array(
    [[1, -1, 0], [0, 1, -1], [1, 0, -1], [1, 1, 0], [0, 1, -1], [1, 0, 1],
     [1, 1, 0], [0, 1, 1], [1, 0, -1], [1, -1, 0], [0, 1, 1], [1, 0, 1]],
    dtype=float,
)
FCC_N = np.array(
    [[1, 1, 1]] * 3 + [[-1, 1, 1]] * 3 + [[1, -1, 1]] * 3 + [[1, 1, -1]] * 3,
    dtype=float,
)
FCC_D /= np.linalg.norm(FCC_D, axis=1)[:, None]
FCC_N /= np.linalg.norm(FCC_N, axis=1)[:, None]


def cubic_rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            q = np.zeros((3, 3), dtype=float)
            for col in range(3):
                q[perm[col], col] = signs[col]
            if np.linalg.det(q) > 0.5:
                out.append(q)
    return out


def main():
    qs = cubic_rotations()
    assert len(qs) == 24
    rng = np.random.default_rng(20261226)
    # Signed history representative of training: both signs occur.
    gamma = rng.normal(size=12)
    records = []
    old_exact = corrected_exact = 0
    for qi, q in enumerate(qs):
        dp = FCC_D @ q
        np_ = FCC_N @ q
        old_to_new = []
        for i in range(12):
            cand = []
            for j in range(12):
                dd = dp[i] @ FCC_D[j]
                dn = np_[i] @ FCC_N[j]
                if abs(abs(dd) - 1) < 1e-8 and abs(abs(dn) - 1) < 1e-8:
                    cand.append((j, int(np.sign(dd * dn))))
            assert len(cand) == 1
            old_to_new.append(cand[0])
        old_perm_gamma = np.zeros(12)
        corrected_gamma = np.zeros(12)
        for i, (j, sgn) in enumerate(old_to_new):
            old_perm_gamma[j] = gamma[i]
            corrected_gamma[j] = sgn * gamma[i]
        lhs = sum(gamma[i] * (q.T @ np.outer(FCC_D[i], FCC_N[i]) @ q) for i in range(12))
        old_rhs = sum(old_perm_gamma[j] * np.outer(FCC_D[j], FCC_N[j]) for j in range(12))
        corrected_rhs = sum(corrected_gamma[j] * np.outer(FCC_D[j], FCC_N[j]) for j in range(12))
        scale = max(np.linalg.norm(lhs), 1e-30)
        old_rel = float(np.linalg.norm(lhs - old_rhs) / scale)
        corrected_rel = float(np.linalg.norm(lhs - corrected_rhs) / scale)
        old_exact += old_rel < 1e-12
        corrected_exact += corrected_rel < 1e-12
        records.append(
            {
                "rotation_index": qi,
                "Q": q.astype(int).tolist(),
                "old_to_new_zero_based": [[i, j] for i, (j, _) in enumerate(old_to_new)],
                "sign_on_target_channel": [s for _, s in old_to_new],
                "old_permutation_only_relative_residual": old_rel,
                "corrected_signed_relative_residual": corrected_rel,
            }
        )
    result = {
        "date": "2026-12-26",
        "state_definition": "gammasum = integral(gammadot*dt), signed",
        "rotations": 24,
        "old_permutation_only_exact_rotations": int(old_exact),
        "corrected_signed_exact_rotations": int(corrected_exact),
        "max_old_relative_residual": max(r["old_permutation_only_relative_residual"] for r in records),
        "max_corrected_relative_residual": max(r["corrected_signed_relative_residual"] for r in records),
        "records": records,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))
    assert corrected_exact == 24
    assert old_exact < 24


if __name__ == "__main__":
    main()
