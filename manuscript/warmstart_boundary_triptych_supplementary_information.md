# Supplementary Information

## Development selection for the event-driven sparse residual

This supplement contains the two development-only tables that support Section
6.6 of the main article. The main text reports the selected policies, their
rationale, the complete later-cohort comparison and the final timing boundary.
These tables are retained here so that the main article can separate
development selection from final evaluation without discarding the auditable
model-selection record.

### Supplementary Table S1. Classical warm-start development

The 20 trajectories are the common completions repurposed from the first
boundary cohort. Persistence supplies the reference total. Negative changes
favour the classical candidate.

| Classical rule | Local iterations | Change vs persistence |
|---|---:|---:|
| Persistence | 154,772 | — |
| Fixed $\beta=0.25$ | 148,049 | −6,723 (−4.344%) |
| Fixed $\beta=0.50$ | 149,412 | −5,360 (−3.463%) |
| Fixed $\beta=0.75$ | 152,666 | −2,106 (−1.361%) |
| Fixed $\beta=1.00$ | 154,131 | −641 (−0.414%) |
| $\beta=0.5\max(c_t,0)^4$ | 148,284 | −6,488 (−4.192%) |
| Selected step-scaled base | 147,004 | −7,768 (−5.019%) |

*Supplementary Table S1. Classical warm-start development on the 20 common
completions of the first boundary cohort. This cohort is not used as the
unbiased final estimate. The selected step-scaled rule uses moderate damping
at small increments and stronger damping at large increments.*

### Supplementary Table S2. Residual development relative to the selected base

The residual was trained and its event policy selected relative to the
147,004-iteration step-scaled classical base. “Broad event” denotes the
training/supervision set $c_t\le0.99$; the selected risk gate uses
$c_t\le0.90$.

| Residual policy | $\alpha$ | Local iterations | Change vs selected base | Improved / worsened / unchanged trajectories |
|---|---:|---:|---:|---:|
| Broad event, $c_t\le0.99$ | 0.25 | 146,409 | −595 (−0.405%) | 5 / 5 / 10 |
| Broad event, $c_t\le0.99$ | 0.50 | 145,504 | −1,500 (−1.020%) | 6 / 7 / 7 |
| Broad event, $c_t\le0.99$ | 0.75 | 145,625 | −1,379 (−0.938%) | 7 / 6 / 7 |
| Broad event, $c_t\le0.99$ | 1.00 | 146,232 | −772 (−0.525%) | 6 / 7 / 7 |
| Selected risk gate, $c_t\le0.90$ | 0.75 | 145,482 | −1,522 (−1.035%) | 4 / 0 / 16 |

*Supplementary Table S2. Residual development relative to the selected
147,004-iteration classical base. All rows are development-selection
outcomes. The selected gate yields 172 network calls: 168 locally favourable,
three harmful and one unchanged. These outcomes are selection-optimistic by
construction and are not the final unbiased result.*

## Relation to the main article

Main-text Figure 4 visualizes these same development choices. Main-text Tables
1–3 report the Stage I boundary evidence; main-text Tables 4–6 report the
later sparse-residual evaluation, arithmetic attribution and calibration
drift; and main-text Tables 7–10 report the polycrystal validation, real
calibration Newton and matched cost evidence. No development outcome is
relabelled as a later held-out result.

## Evidence and reproducibility

The machine-readable sources are:

- `results/sparse_residual_2026/summary.json`;
- `results/sparse_residual_2026/reproducibility_manifest.json`;
- `configs/sparse_residual_final_v1.json`.

The public v2 release contains the compact summaries and manifests. Licensed
Abaqus/Oxford solver components and commercial databases are not
redistributed.
