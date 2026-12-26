# Data files

The release includes five HDF5 files, stored using Git LFS in the repository
and as ordinary files in the attached release archive.

## Raw extracted histories

- `raw/train/training_dataset_v1.h5`: 640 accepted trajectories.
- `raw/validation/validation_dataset_v1.h5`: 160 accepted trajectories.
- `raw/calibration/calibration_dataset_v1.h5`: 160 accepted trajectories.

Each trajectory group contains Abaqus-extracted stress, strain, state-variable
and load histories at eight integration points. The training and validation
histories supply the converged stress targets used to construct residual labels.

## Online-consistent sequences

- `processed/online_v3/train/online_v3_sequences.h5`: 148.5 MB working-tree file
  on the development machine; 640 trajectories.
- `processed/online_v3/validation/online_v3_sequences.h5`: 160 trajectories.
- `processed/online_v3/normalizer_v3.json`: train-only input and stress-increment
  normalization statistics.

For each accepted call, `input_raw` contains 30 live-solver features in the
evolving crystal frame, `target_raw` contains the six-component converged
stress increment and `G` stores the crystal-frame rotation. The residual
training code reconstructs the step-scaled classical candidate from the raw
converged stress history and subtracts it from the target.

The original per-call CSV capture is omitted because it is redundant with the
processed HDF5 sequences. Compact per-state evaluation logs are retained under
`results/sparse_residual_2026/`.

