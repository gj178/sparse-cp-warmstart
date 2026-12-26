from __future__ import annotations
import json, math, shutil
from pathlib import Path

ROOT = Path(r"D:\lunwen")
RUNS = ROOT / "abaqus" / "pilot_runs"
MANIFEST = ROOT / "configs" / "pilot_manifest.json"
RESULTS = ROOT / "results" / "week3"

ORIENT = {
    "O000": (0.0, 0.0, 0.0),
    "O045": (0.0, 45.0, 0.0),
    "O111": (0.0, 54.7356, 45.0),
    "R1": (131.57, 106.934, 219.914),
    "R2": (207.046, 89.158, 335.024),
    "R3": (178.061, 37.773, 321.494),
    "R4": (234.272, 107.927, 232.783),
}

NODES = {
    1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0),
    3: (1.0, 1.0, 0.0), 4: (0.0, 1.0, 0.0),
    5: (0.0, 0.0, 1.0), 6: (1.0, 0.0, 1.0),
    7: (1.0, 1.0, 1.0), 8: (0.0, 1.0, 1.0),
}

BASE_HEADER = """*Heading
** Third-week single-element CPFE pilot trajectory
** ID: {pid}
** Family: {family}; orientation: {orient}; Euler={euler}
*Preprint, echo=NO, model=NO, history=NO, contact=NO
**
*Node
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 0.0, 0.0, 1.0
6, 1.0, 0.0, 1.0
7, 1.0, 1.0, 1.0
8, 0.0, 1.0, 1.0
**
*Element, type=C3D8, elset=ALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*Nset, nset=BOTTOM
1, 2, 3, 4
*Nset, nset=LEFT
1, 4, 5, 8
*Nset, nset=FRONT
1, 2, 5, 6
*Nset, nset=RIGHT
2, 3, 6, 7
*Nset, nset=ALLNODES
1, 2, 3, 4, 5, 6, 7, 8
**
*Solid Section, elset=ALL, material=COPPER-FCC-KM
1.0,
*Material, name=COPPER-FCC-KM
*Depvar
12
*User Material, constants=6
{phi1:.10g}, {Phi:.10g}, {phi2:.10g}, 1.0, 11.0, 0.0
**
"""

OUTPUT_BLOCK = """*Output, field, frequency=1
*Node Output
U, RF, CF
*Element Output, directions=YES
S, LE, PE, PEEQ, SDV
*Output, history, frequency=1
*Node Output, nset=ALLNODES
RF1, U1, RF2, U2, RF3, U3
*End Step
"""


def amplitude(name, times, values):
    if len(times) != len(values):
        raise ValueError("amplitude length mismatch")
    rows = [f"*Amplitude, name={name}, time=STEP TIME"]
    for t, v in zip(times, values):
        rows.append(f"{t:.12g}, {v:.12g}")
    return "\n".join(rows) + "\n"


def step_block(duration, max_inc=None):
    initial = duration / 200.0
    if max_inc is None:
        max_inc = duration / 50.0
    minimum = duration * 1.0e-8
    return (
        "*Step, name=LOADING, nlgeom=YES, inc=10000\n"
        "*Static\n"
        f"{initial:.12g}, {duration:.12g}, {minimum:.12g}, {max_inc:.12g}\n"
        "**\n"
    )


def uniaxial_input(pid, fam, oname, duration, fractions, displacements):
    phi1, Phi, phi2 = ORIENT[oname]
    times = [duration * f for f in fractions]
    text = BASE_HEADER.format(pid=pid, family=fam, orient=oname, euler=ORIENT[oname], phi1=phi1, Phi=Phi, phi2=phi2)
    text += amplitude("AXIAL_LOAD", times, displacements)
    text += "**\n" + step_block(duration)
    text += "*Boundary\nBOTTOM, 3, 3, 0.0\nLEFT, 1, 1, 0.0\nFRONT, 2, 2, 0.0\n"
    text += "*Boundary, amplitude=AXIAL_LOAD\nRIGHT, 1, 1, 1.0\n"
    text += "**\n" + OUTPUT_BLOCK
    return text


def prescribed_input(pid, fam, oname, duration, fractions, displacement_by_node_dof):
    phi1, Phi, phi2 = ORIENT[oname]
    times = [duration * f for f in fractions]
    text = BASE_HEADER.format(pid=pid, family=fam, orient=oname, euler=ORIENT[oname], phi1=phi1, Phi=Phi, phi2=phi2)
    zeros = []
    nonzero = []
    for node in range(1, 9):
        for dof in range(1, 4):
            vals = displacement_by_node_dof[(node, dof)]
            if max(abs(v) for v in vals) < 1.0e-14:
                zeros.append(f"{node}, {dof}, {dof}, 0.0")
            else:
                amp = f"U_N{node}_D{dof}"
                text += amplitude(amp, times, vals)
                nonzero.append((amp, node, dof))
    text += "**\n" + step_block(duration)
    if zeros:
        text += "*Boundary\n" + "\n".join(zeros) + "\n"
    for amp, node, dof in nonzero:
        text += f"*Boundary, amplitude={amp}\n{node}, {dof}, {dof}, 1.0\n"
    text += "**\n" + OUTPUT_BLOCK
    return text


def simple_shear_input(pid, fam, oname, duration, gamma):
    fractions = [0.0, 1.0]
    vals_gamma = [0.0, gamma]
    by = {(n, d): [0.0, 0.0] for n in range(1, 9) for d in range(1, 4)}
    for n, (_, y, _) in NODES.items():
        by[(n, 1)] = [vals_gamma[0] * y, vals_gamma[1] * y]
    return prescribed_input(pid, fam, oname, duration, fractions, by)


def affine_nonprop_input(pid, fam, oname, duration, lamx, gamma):
    fractions = [0.0, 0.25, 0.5, 0.75, 1.0]
    if len(lamx) != len(fractions) or len(gamma) != len(fractions):
        raise ValueError("affine schedule length")
    lamy = [x ** -0.5 for x in lamx]
    by = {}
    for n, (x, y, z) in NODES.items():
        by[(n, 1)] = [(lx - 1.0) * x + g * y for lx, g in zip(lamx, gamma)]
        by[(n, 2)] = [(ly - 1.0) * y for ly in lamy]
        by[(n, 3)] = [(ly - 1.0) * z for ly in lamy]
    return prescribed_input(pid, fam, oname, duration, fractions, by)


def add_case(cases, family, oname, duration, path):
    cases.append({"family": family, "orientation": oname, "duration": duration, "path": path})


def main():
    cases = []
    # Monotonic tension: six orientations, 10% axial displacement.
    for oname in ["O000", "O045", "O111", "R1", "R2", "R3"]:
        add_case(cases, "M_tension", oname, 1.0, {"type": "uniaxial", "fraction": [0.0, 1.0], "ux_right": [0.0, 0.1]})
    # Monotonic compression.
    for oname in ["O000", "O111", "R1"]:
        add_case(cases, "MC_compression", oname, 1.0, {"type": "uniaxial", "fraction": [0.0, 1.0], "ux_right": [0.0, -0.08]})
    # Two fully reversed tension-compression cycles.
    cyc_f = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
    cyc_u = [0.0, 0.02, 0.0, -0.02, 0.0, 0.02, 0.0, -0.02, 0.0]
    for oname in ["O000", "O045", "O111", "R1", "R2", "R3"]:
        add_case(cases, "C_symmetric", oname, 4.0, {"type": "uniaxial", "fraction": cyc_f, "ux_right": cyc_u})
    # Asymmetric variable-amplitude block history.
    var_f = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    var_u = [0.0, 0.03, 0.03, 0.005, 0.04, 0.04, -0.01, -0.02, 0.05, 0.05, 0.0]
    for oname in ["O000", "O111", "R1", "R2"]:
        add_case(cases, "B_variable", oname, 5.0, {"type": "uniaxial", "fraction": var_f, "ux_right": var_u})
    # Two nominal rates to expose DTIME sensitivity.
    add_case(cases, "R_fast", "O111", 0.2, {"type": "uniaxial", "fraction": [0.0, 1.0], "ux_right": [0.0, 0.08]})
    add_case(cases, "R_slow", "O111", 5.0, {"type": "uniaxial", "fraction": [0.0, 1.0], "ux_right": [0.0, 0.08]})
    # Homogeneous simple shear, all DOFs prescribed as an affine field.
    for oname in ["O000", "O111", "R1"]:
        add_case(cases, "S_shear", oname, 2.0, {"type": "simple_shear", "gamma_end": 0.08})
    # Non-proportional axial-shear path with isochoric lateral stretches.
    lam = [1.0, 1.04, 1.03, 1.07, 1.05]
    gam = [0.0, 0.0, 0.04, 0.04, 0.08]
    for oname in ["O000", "O111", "R2"]:
        add_case(cases, "N_nonprop", oname, 4.0, {"type": "affine_nonprop", "lambda_x": lam, "gamma": gam})

    RUNS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    source_dir = ROOT / "abaqus" / "baseline_7grain"
    manifest = []
    for idx, case in enumerate(cases, 1):
        pid = f"p{idx:02d}_{case['family']}_{case['orientation']}"
        wd = RUNS / pid
        wd.mkdir(parents=True, exist_ok=True)
        if not (wd / "OXFORD-UMAT.f").exists():
            for src in source_dir.glob("*.f"):
                shutil.copy2(src, wd / src.name)
        path = case["path"]
        if path["type"] == "uniaxial":
            text = uniaxial_input(pid, case["family"], case["orientation"], case["duration"], path["fraction"], path["ux_right"])
        elif path["type"] == "simple_shear":
            text = simple_shear_input(pid, case["family"], case["orientation"], case["duration"], path["gamma_end"])
        elif path["type"] == "affine_nonprop":
            text = affine_nonprop_input(pid, case["family"], case["orientation"], case["duration"], path["lambda_x"], path["gamma"])
        else:
            raise ValueError(path["type"])
        inp = wd / f"{pid}.inp"
        inp.write_text(text, encoding="ascii")
        manifest.append({
            "index": idx, "id": pid, "job": pid, "family": case["family"],
            "orientation": case["orientation"], "euler_deg": list(ORIENT[case["orientation"]]),
            "duration_s": case["duration"], "path": path, "input": str(inp), "workdir": str(wd),
            "control": "traction-free uniaxial with axial displacement" if path["type"] == "uniaxial" else "fully prescribed homogeneous affine deformation",
        })
    MANIFEST.write_text(json.dumps({"pilot_version": "v0", "n_trajectories": len(manifest), "cases": manifest}, indent=2), encoding="utf-8")
    print(json.dumps({"n_trajectories": len(manifest), "families": {f: sum(1 for x in manifest if x["family"] == f) for f in sorted(set(x["family"] for x in manifest))}}, indent=2))

if __name__ == "__main__":
    main()
