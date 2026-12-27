# From stress accuracy to solver utility

This repository is the public software and evidence release accompanying the
three-stage crystal-plasticity warm-start study. It asks when a learned stress
prediction supplies useful Newton-solver initialization rather than merely
lowering prediction error.

The current release is **v2.0.1**. It adds a controlled 3D polycrystal study to
the corrected single-element recurrent and event-driven sparse-residual work
released in v1.0.1. The immutable v1.0.0 and v1.0.1 tags and releases remain
available.

## Main results

- On one C3D8 element, an online-consistent recurrent predictor improves
  stress accuracy yet increases local Newton work by 5.37% ± 1.32% across five
  seeds on 24 trajectories.
- A live cosine gate yields a small conditional benefit, but a cheap damped
  extrapolator is at least as good in aggregate; direct neural-minus-classical
  intervals include zero.
- A stateless 30–24–6 residual executes at 160 of 16,128 states. Its complete
  configuration uses 151,713 local iterations, but the residual adds only 484
  iterations beyond a strong step-scaled classical base and the corresponding
  95% interval crosses zero.
- In a periodic 30-grain polycrystal RVE, validation-selected compact W16
  GRU32 experts reduce calibration inner-Newton work by 9.95%, 9.95% and 7.10%
  on tension, compression and shear. A damped, pre-gated W14 ensemble reduces
  non-proportional work by 0.87%. Global equilibrium iterations and cutbacks do
  not change.
- Four counterbalanced silent measurements of the actual W16 tension expert
  reproduce its 4,184,317 local-work counter and show 26.50 versus 25.00 s
  reported CPU time and 30.50 versus 29.25 s wall time against predictor-off.
  This is a small single-RVE implementation boundary, not a general timing
  estimate.

No result establishes a universal or production-scale speedup. The matched
silent trial still has positive total overhead, and the positive polycrystal
Newton findings are limited to named validation and calibration RVEs, known
path routing, one material and a coarse mesh.

## Manuscript and review package

- `manuscript/warmstart_boundary_triptych_paper_en.pdf` — 30-page review copy.
- `manuscript/warmstart_boundary_triptych_paper_en.docx` — editable manuscript.
- `manuscript/warmstart_boundary_triptych_paper_en.md` — source text.
- `manuscript/warmstart_boundary_triptych_supplementary_information.md`,
  `.docx` and `.pdf` — two-page Supplementary Information containing the two
  development-only tables removed from the main article.
- `manuscript/warmstart_boundary_triptych_highlights.txt` — five highlights.
- `manuscript/graphical_abstract_triptych.png` and `.pdf` — three-stage
  graphical abstract.
- `manuscript/warmstart_boundary_triptych_claim_map.csv` — claim-to-evidence
  map.
- `manuscript/integrated_warmstart_paper_en.md` — corrected Stage I–II source
  draft retained from v1.0.1 and updated with journal-facing methods details.

Author names, affiliations, CRediT roles, funding, competing interests,
acknowledgements and final journal-specific declarations remain for the
accountable human authors. “The Authors” is a collective placeholder.

## Polycrystal code and evidence

- `src_polycrystal/` contains project-owned RVE construction, loading paths,
  live capture, training, evaluation, matched timing, analysis and figure code.
- `tests/test_polycrystal*.py` contains the regression and evidence-integrity
  suites.
- `configs/polycrystal*.json` contains model, role, protocol and analysis
  configurations.
- `models/polycrystal_w*/` contains small project-owned PyTorch checkpoints.
- `results/polycrystal_w16/` contains the final path-expert validation report,
  non-silent calibration Newton report and exported scalar assets.
- `results/polycrystal_w19/` contains all four matched silent on/off pairs,
  identity and solution checks and the aggregate report.
- `results/polycrystal_closure/` contains claims, statistical scope, figures,
  source data, the internal sanitized ZIP and release-candidate metadata.
- `docs/polycrystal_closure/` and `docs/polycrystal_w19/` provide the detailed
  methods/boundary report and the cost-accounting correction.

Earlier-week polycrystal results are included as compact JSON, CSV, PNG, PDF,
ZIP and manifest evidence. Some original manifests also describe local-only
raw logs that are intentionally absent from Git. Such a manifest is provenance
for the full private workspace, not a promise that every listed binary is in
this repository.

## Raw-data scope

The five HDF5 files from the single-element online-consistent study remain
stored with Git LFS and are available in v1.0.1 and later tags. The large
project-owned polycrystal accepted-state HDF5 files (about 1.4 GiB) are not
committed to Git history. They are deposited as 19 named HDF5 assets in the
versioned GitHub Release v2.0.1. The companion
`polycrystal_retrainable_metadata_v2.0.1.tar.gz` asset supplies the train-only
normalizers, compact checkpoints, exported W16 assets, project configurations
and generated inputs/working-state prototypes. `DATA_ASSET_MAP.csv` and
`polycrystal_retrainable_assets_v2.0.1.sha256` map every HDF5 download to its
repository path and pin every byte. The release assets and public v2.0.1
worktree form the retrainable polycrystal data/code package. Per-state gzip
prediction logs and commercial solver databases remain outside the release.
Reproducing solver jobs additionally requires separately licensed
Abaqus/Standard 2024, the Oxford crystal-plasticity UMAT, Intel Fortran Classic
2021.13, Visual Studio 2022 and Intel oneAPI.

No Oxford/Abaqus vendor source, compiled library, executable, object file or
ODB database is redistributed.

## Quick verification

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements_frozen.txt
.venv/Scripts/python -m src_model.audit_public_release
```

The public audit checks every entry in `PUBLIC_RELEASE_MANIFEST.json`, the
single-element headline totals, the three-stage manuscript package and the W19
counter/timing identity. It does not require Abaqus. Full polycrystal model
training and solver replay additionally require the local HDF5 datasets and
licensed tools described above.

## Architecture of the public snapshot

The original v1.0.0/v1.0.1 layout is preserved:

- `src_model/` and `src_data/` — single-element training, analysis and capture.
- `fortran/` — the authors' custom predictor modules.
- `archive/` — superseded standalone boundary draft retained for provenance.
- `results/` — compact single-element and polycrystal evidence.

The v2.0.x addition follows the actual research layout rather than flattening
it: project-owned polycrystal code remains under `src_polycrystal/`, while
models, results, docs, tests and configs use their W-week or closure names so
that a number in the manuscript can be traced to its exact artifact.

## Data and licensing

The authors' source code is released under the MIT License. Derived scientific
data, trained weights, figures and manuscripts are released under Creative
Commons Attribution 4.0 International, subject to the rights and licences of
third-party software used to generate them. See `LICENSE`, `DATA_LICENSE.md`
and `NOTICE.md`.

## Citation

Release metadata are provided in `CITATION.cff`. The collective placeholder
“The Authors” is used until accountable authors supply personal names,
affiliations and final article metadata. A persistent archive DOI is not yet
registered.
