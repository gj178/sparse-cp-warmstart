# Changelog

## 2.0.1 — 2026-12-27

- Moves two development-only selection tables from the main article into a
  two-page Supplementary Information file; the main article now has 10 main
  tables and 10 figures.
- Adds Markdown, editable Word and PDF versions of the Supplementary
  Information while retaining the development record and its limitations.
- Deposits the retrainable polycrystal data in the versioned GitHub Release
  v2.0.1 as 19 named accepted-state HDF5 assets plus the compact
  `polycrystal_retrainable_metadata_v2.0.1.tar.gz` containing normalizers,
  project-owned checkpoints, W16 exported assets, configurations and generated
  inputs/working-state prototypes, with a machine-readable path/checksum map.
- Updates the public manifest and release package; vendor solver materials,
  compiled libraries, ODB databases and large per-state logs remain excluded.

## 2.0.0 — 2026-12-27

- Adds the three-stage English manuscript, editable Word file, PDF, highlights,
  graphical abstract, claim map and checksum-bound manuscript package.
- Adds the project-owned polycrystal RVE, capture, training, evaluation,
  closure and matched-timing code, tests, configs, documentation, small models
  and compact evidence.
- Publishes W19 counterbalanced silent timing of the actual W16 tension expert.
  All four runs reproduce the 4,184,317 local-work identity and show a
  descriptive mean total overhead of +1.50 s reported CPU and +1.25 s wall time.
- Corrects the cost narrative: non-silent W16 totals include per-state
  diagnostics; the timing historically filed under W16 actually loaded the W9
  H32 model and is now labelled accordingly.
- Corrects polycrystal figures: W14 non-proportional fallback is hatched,
  reduction labels are positive, and Figure 4 shows the matched W19 candidate.
- Clarifies the 94% attribution as 7,594 of 8,078 iterations saved by the
  sparse complete method relative to persistence, and updates the editable
  Word figure and second-cohort label.
- Retains the corrected v1.0.1 single-element materials and all v1 releases.
- Keeps vendor UMAT sources, binaries, databases and large polycrystal raw
  HDF5/per-state logs outside Git; compact summaries and SHA-256 provenance
  are published instead.

## 1.0.1 — 2026-12-26

- Adds the integrated recurrent-boundary and sparse-residual manuscript.
- Corrects the standalone sparse-residual equation so that the gated residual
  is added to, rather than multiplied by, the classical base.
- Updates public-archive statements and removes the dangling raw-run reference
  from the boundary claim map.
- Clarifies that the classical base alone accounts for 4,549 iterations of the
  5,033-iteration complete-method contrast with the gated recurrent baseline.
- Replaces the GitHub handle in citation-author metadata with the collective
  placeholder “The Authors”; accountable authors must still supply personal
  names and affiliations.
- Excludes all Oxford/Abaqus vendor UMAT files and retains only the authors'
  custom predictor modules.

## 1.0.0 — 2026-12-26

- Initial public release accompanying the sparse-residual manuscript.
- Includes training and analysis code, fitted 30–24–6 residual model, frozen
  protocols, live-UMAT HDF5 features, extracted stress histories, per-state
  evidence and held-out timing.
- Excludes proprietary Abaqus/Oxford UMAT sources, compiled libraries and
  commercial solver output databases.

