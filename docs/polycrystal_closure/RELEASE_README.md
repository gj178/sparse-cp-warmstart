# Polycrystal boundary report — internal release candidate

This candidate contains the Chinese methods/boundary report, generated figures and source data, closure claim/statistics/release JSON, project-owned `src_polycrystal` code, tests, and polycrystal configuration files. The post-closure W19 addendum contains the matched silent timing of the actual W16 tension expert and separates it from the earlier W9 H32 timing and the non-silent diagnostic runs.

It excludes licensed/vendor Oxford and Abaqus sources or binaries, large HDF5/model weights, raw diagnostic logs, and the user's pre-existing manuscript files. The report is an internal candidate pending R1/R4 review; it is not an external publication or DOI deposit.

The main result is limited to named validation/calibration RVEs and paths. It demonstrates improved incremental prediction and reduced inner Newton work. Four counterbalanced silent W16-tension pairs verify the actual candidate by its 4,184,317 local-work counter and still show a descriptive mean total overhead of +1.5 s CPU and +1.25 s wall time over predictor-off. That total is not a pure neural-network cost. Non-silent diagnostic runs include logging and must be reported separately. No new final RVE was opened after optimization.
