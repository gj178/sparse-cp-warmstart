# From stress accuracy to solver utility: neural warm starts in crystal plasticity

This repository is the reproducible software, model and evidence release accompanying the integrated manuscript *From stress accuracy to solver utility: a controlled boundary study of recurrent and event-driven neural warm starts in crystal plasticity*. It studies when a neural initial guess changes the work of an implicit crystal-plasticity Newton solve and where the required inference is executed.

The first stage shows that an online-consistent recurrent predictor can be more accurate than persistence while increasing local Newton work. A live cosine gate recovers conditional local value, but a cheap classical extrapolator has a lower aggregate point estimate and the recurrent network still pays its inference cost at every state. The second stage therefore predicts a stress-space residual over a strong classical extrapolation. A stateless 30–24–6 network with 894 parameters is evaluated only at live strain reversals whose tensor cosine is at most 0.90. When the gate closes, feature rotations and network evaluation are skipped. The original constitutive Newton correction, tolerances and governing equations are retained.

## Main results

On 21 trajectories completed by all methods in the internally frozen held-out cohort:

| Method | Local Newton iterations |
|---|---:|
| Persistence | 159,791 |
| Fixed classical extrapolation, beta = 0.50 | 152,664 |
| Step-scaled classical base | 152,197 |
| Original GRU at every state | 173,514 |
| Original GRU with cosine write gate, full recurrence | 156,746 |
| Step-scaled base + event-driven sparse residual | **151,713** |

The sparse method used the residual network at 160 of 16,128 states. Relative to its step-scaled base it saved 484 local iterations (−0.318%; trajectory-bootstrap 95% CI −1,419 to +342). Relative to the gated recurrent comparator it saved 5,033 iterations (95% CI −7,542 to −2,805); the classical base alone already accounts for 4,549 iterations of that complete-method contrast. Across 21 alternating timing pairs, wall-time and Abaqus-CPU intervals included zero. The results establish compute-skipping sparse inference and a local-work advantage over the tested recurrent implementation; they do not establish resolved end-to-end acceleration or a resolved incremental neural benefit over the strong classical base.

## Repository layout

- `manuscript/`: integrated English submission draft, corrected standalone sparse-residual draft, Chinese research reports, claim maps, submission checklist and figures.
- `src_model/`: model training, residual-target construction, statistical analysis, auditing and figure rendering.
- `src_data/`: input rendering, Abaqus orchestration and timing scripts.
- `fortran/`: the authors' custom `online_predict.f` modules. Commercial/vendor UMAT sources and compiled libraries are not included.
- `configs/`: development, profiling and final frozen protocols.
- `models/`: train-only normalizers and trained model checkpoints/exported assets.
- `results/`: compact summaries, per-state evidence, timing measurements and manifests.
- `data/raw/`: extracted Abaqus histories for training, validation and calibration in HDF5 format.
- `data/processed/online_v3/`: live-UMAT feature sequences and train-only normalizer used to train the residual regressor.
- `docs/`: data context and literature review.
- `archive/`: corrected boundary-study draft and compact supporting summaries, retained for provenance.

The large HDF5 files are stored with Git LFS. A self-contained source-data snapshot is attached to the `v1.0.1` GitHub Release. Release `v1.0.0` remains available as the earlier standalone sparse-residual snapshot.

## Quick verification

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements_frozen.txt   # Windows
.venv/Scripts/python -m src_model.audit_public_release
.venv/Scripts/python -m src_model.render_sparse_residual_figures
```

The public-release audit checks every file in `PUBLIC_RELEASE_MANIFEST.json`, HDF5 metadata, model counts, held-out totals, direct paired contrasts and claim-map structure. The original workspace provenance manifest is retained in `results/sparse_residual_2026/` and documents the larger private working tree. Figures can be regenerated from `results/sparse_residual_2026/summary.json`.

Offline residual training can be restarted from the published data:

```bash
.venv/Scripts/python src_model/train_sparse_residual.py \
  --seed 20261226 --hidden 24 --epochs 500 --patience 60 --batch 256 \
  --lr 0.003 --weight-decay 0.0001 --beta 0.5 --base-rule step_size \
  --step-scale 0.004 --event-cos-max 0.99 \
  --out /tmp/sparse_residual_reproduction
```

Paths in the original frozen configuration files are retained as provenance. Re-running the commercial-solver experiments also requires licensed Abaqus/Standard 2024, the separately licensed Oxford crystal-plasticity UMAT, Intel Fortran Classic 2021.13, Visual Studio 2022 and Intel oneAPI. Users must obtain those components independently and adapt `fortran/run_abaqus_with_compilers.example.cmd` to their installation.

## What is deliberately excluded

This public release contains no Abaqus/Standard binaries, Abaqus database files, compiled `standardU.dll` libraries, vendor Oxford UMAT sources or licensed documentation. The custom Fortran predictor modules are included to document the online calculation, while the host constitutive implementation remains subject to its own licence.

## Data and licensing

The authors' source code is released under the MIT License. Derived scientific data, trained weights, figures and manuscripts are released under Creative Commons Attribution 4.0 International, subject to the rights and licences of third-party software used to generate them. See `LICENSE`, `DATA_LICENSE.md` and `NOTICE.md`.

## Citation

Release metadata are provided in `CITATION.cff`. It uses the collective placeholder “The Authors”; personal author names, affiliations and the final article citation remain reserved for the accountable manuscript authors. The software release is maintained under the authenticated GitHub account `gj178`.

