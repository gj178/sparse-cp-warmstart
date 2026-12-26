# Prediction accuracy is not solver utility: a controlled boundary study of neural warm starts in crystal plasticity

> **Draft status.** Single-study technical draft retained for provenance. For submission, use the integrated manuscript `integrated_warmstart_paper_en.md`, which combines this boundary experiment with the event-driven sparse-residual follow-up. This draft narrows the central claim to what the frozen comparison supports, reports direct neural-versus-classical paired contrasts, and distinguishes an internal outcome-blind protocol freeze from public preregistration. Numerical claims are bound to the local evidence files listed in `boundary_paper_claim_map.csv`. Author names, affiliations, CRediT roles, funding, conflicts, acknowledgements and target-journal formatting must be completed by the accountable authors before submission.

## Abstract

Machine-learning initial guesses for crystal plasticity finite-element (CPFE) solvers are often judged by stress error, although a smaller error need not shorten the Newton trajectory or wall time. We study where prediction accuracy becomes solver utility in a real Abaqus/Oxford crystal-plasticity UMAT while retaining the full Newton correction. Two preparatory steps remove avoidable confounds: a signed cubic-rotation audit corrects the representation of accumulated slip, and a GRU is trained on features, target frames and complete histories captured from the live solver. Unconditional warm starts then illustrate the boundary: five symmetric seeds predict stress increments more accurately than persistence but increase total local iterations by 5.37%±1.32% on an independent 24-trajectory dense cohort. A counterfactual gain model distils activation to a live strain-increment cosine threshold of 0.99. Grid auditing shows that raw automatic-increment totals mix state-specific effects with changes in the accepted step schedule. On an internally outcome-blind frozen protocol using four held-out orientations and a fixed N=96 grid, 20 of 24 trajectories complete under persistence and every intervention; all four variable-amplitude histories fail. Among paired completions, five gated GRU seeds save 2,876–4,204 local iterations (mean −3,645±525; −2.36%±0.34%). A network-free damped stress extrapolator saves 5,360 iterations (−3.46%; trajectory-bootstrap 95% CI −8,543 to −1,803), giving a lower aggregate point estimate than every neural seed and a lower trajectory total in 15 of 20 cases. Direct paired bootstrap intervals for these five secondary contrasts all include zero, so the evidence supports comparable local gains and a lower classical point estimate, not statistical superiority. Favourable-case timing shows no robust wall-time acceleration, and the full GRU recurrence adds CPU cost. The study provides a controlled boundary result and an evaluation protocol for neural warm starts.

**Keywords:** crystal plasticity finite element; neural warm start; nonlinear solver; online consistency; counterfactual gating; classical extrapolation; reproducibility

## 1. Introduction

Implicit CPFE solves a tightly coupled nonlinear system at every loading increment. Each material point repeatedly updates plastic slip and internal variables, and the global Newton–Raphson (NR) iterations inherit the cost of those local solves. Neural surrogates can reduce this cost in three materially different ways: replacing the constitutive update, replacing a full-field solve, or supplying only an initial stress for an otherwise unchanged solver. The third route is conservative because equilibrium, constitutive tolerances and the final solution are still enforced by the existing code. Recent hybrid work has reported substantial gains when a learned initial state and physically constrained corrections allow larger load increments [Wang et al., 2027, online 2026]. A 2026 master's study likewise embedded compact neural predictors as local Newton initial guesses in a GPU-accelerated CPFEM framework and found gains only in restricted loading regimes [Romberg, 2026]. A broad body of CPFE surrogate work has also shown strong interpolation accuracy and large inference acceleration while exposing tail-order, path-history and distribution-shift failures [Ibragimova et al., 2022; Hu et al., 2024; Budnick et al., 2026].

Surrogate architectures address different parts of this problem. Convolutional, recurrent and temporal graph models represent localized deformation or loading histories [Bonatti et al., 2022; Ibragimova et al., 2022; Hu et al., 2024]. Equivariant graph representations target anisotropic homogenized response [Patel et al., 2024], while recurrent and operator-learning formulations encode internal variables, history dependence or physics-guided evolution [Liu et al., 2023; Liu et al., 2026; Raj et al., 2026]. Deep-learning CPFE models, large spatiotemporal datasets and Fourier operators extend the comparison to full-field prediction and local extremes [Mao et al., 2025; Budnick et al., 2026; Ramalingam et al., 2027, online 2026]. These studies establish the predictive value of surrogates; the present work asks a narrower downstream question: whether a predicted state actually changes the iterative solve for the better.

The application question is not whether a network can approximate stress. It is whether an initial guess changes the basin and cost of the subsequent nonlinear solve. Three distinctions are essential.

1. **Prediction error and initial-guess utility differ.** A prediction can be close in root-mean-square error (RMSE) yet displace a well-converged persistence guess into a slower NR branch. Conversely, a locally large correction at a sharp reversal may remove many iterations. Therefore RMSE, state-wise iteration count and wall time are distinct endpoints.
2. **A labelled state can cross domains between training and deployment.** Inputs built from stored ODB strain differences or a fixed lattice rotation differ from live `DSTRAN`, evolving `gmatinv_t` and the previous committed state inside the UMAT. Hidden-state resets create another mismatch. Online-consistent training is needed before a negative online result can be attributed to the method rather than a feature error.
3. **A learned gate must be compared with cheap, strong baselines.** Direction reversal is predictable from the strain history without a neural network. A damped extrapolation of the last stress increment costs only a handful of arithmetic operations and may capture much of the gain. Reporting only persistence as the control would overstate the value of learning.

Our study builds an evidence chain around one question: when does a lower prediction error become fewer solver iterations and, eventually, less computing time? The contributions are:

- auditable signed transformations and online-consistent training, used as preparation to remove representation and training–serving confounds from the solver comparison;
- symmetric and asymmetric multi-seed controls showing that improved stress prediction does not rescue unconditional warm starting on dense increments;
- a counterfactual iteration-gain model distilled to a cheap live cosine rule, with harmful writes, rejected proposals and the full GRU recurrence cost reported explicitly;
- a grid audit that separates state-specific initial-guess effects from changes of the accepted increment schedule; and
- an internally outcome-blind, fixed-N=96 boundary experiment on orientations absent from model and gate fitting, comparing five neural seeds with two network-free extrapolators under paired, trajectory-level uncertainty analysis.

The decisive result is a boundary rather than a performance claim. A direction-aware neural gate produces modest, repeatable local savings on the paired completions, while a network-free damped extrapolator attains a lower aggregate point estimate without training or neural inference. Direct paired intervals do not establish that the classical point-estimate advantage is statistically resolved. Three summary statistics therefore remain distinct throughout: prediction error, local Newton work and end-to-end cost. Large-increment hybrid successes answer a different regime in which the baseline initial state is deliberately weaker [Wang et al., 2027, online 2026]; the present study does not invalidate them.

## 2. Materials and methods

### 2.1 Crystal-plasticity model and data splits

Calculations use Abaqus/Standard 2024 with the Oxford FCC crystal-plasticity UMAT and a single C3D8 element subjected to homogeneous prescribed loading. The material is copper at one temperature and one fixed hardening parameter set. Each of eight integration points shares the macroscopic path but maintains its own stress, lattice rotation, slip history and Newton work. The underlying frozen manifest contains 1,440 trajectories over tension, compression, proportional/non-proportional symmetric and variable-amplitude cycles, simple shear, strain-rate variation and an affine non-proportional path. The primary splits are 640 training, 160 validation, 160 calibration and four 120-trajectory test groups. Models used for online adaptation observe only train gradients and validation early stopping. Gate-fitting labels came from 24 calibration trajectories comprising four orientations and six families, as specified in `configs/independent_online_v3_calibration.json`.

All interventions examined here alter only the initial stress passed to the unchanged constitutive Newton solver. The solver then performs its complete correction to its original tolerances. A changed iteration trajectory can therefore affect automatic time-step decisions, but no intervention changes the governing equations or target loading history.

### 2.2 Signed slip representation and symmetry audit

For FCC slip system \(i\) with unit direction \(\mathbf{s}_i\) and normal \(\mathbf{m}_i\), the stored accumulated slip \(\gamma^{\rm sum}_i\) is signed because the slip rate is signed. Under a proper cubic rotation \(Q\), the transformed geometry satisfies

\[
\mathbf{s}'_i=a\mathbf{s}_{\pi(i)},\qquad
\mathbf{m}'_i=b\mathbf{m}_{\pi(i)},\qquad a,b\in\{-1,+1\}.
\]

The Schmid tensor changes by \(ab\), so a consistent signed state transforms as

\[
\gamma'^{\rm sum}_{\pi(i)}=ab\,\gamma^{\rm sum}_i.
\]

Permutation without the relative sign mixes inequivalent internal states. An independent audit applied all 24 cubic rotations to signed 12-dimensional slip states. The old permutation-only rule held only for the identity (1/24); the corrected rule held for 24/24 with maximum relative tensor residual \(2.54\times10^{-16}\). Exact sample pairing after augmentation is not equivalent to architectural equivariance. A Reynolds group average over the 24 rotations enforces equivariance by construction, but requires 24 forward passes and is retained as an offline audit rather than deployed as the fast online model.

### 2.3 Online-consistent GRU v3

The deployed predictor is a single-layer 64-unit GRU with an affine output layer (18,822 parameters). Its 30 inputs at each accepted increment are: six stress components expressed in the evolving crystal frame; six Hencky strain components reconstructed from the current deformation gradient; six live strain increments; and twelve previously committed signed slip values. The target is the stress increment transformed to the same evolving crystal frame. The forward GRU starts from exact zero state and processes each complete accepted history. No artificial frame zero, truncated training window or reset hidden state is used at inference. Only the train split fits feature normalizers.

The primary v3 model uses signed cubic augmentation and seed 20261224. Four additional symmetric seeds (20261225–20261228) and five same-budget asymmetric seeds were trained with identical budgets. Early stopping uses validation only. Offline uncertainty resamples whole trajectories rather than treating eight integration points or adjacent increments as independent.

The exported Fortran module receives the actual live `DSTRAN`, current `DFGRD1`, evolving `gmatinv_t`, previous committed stress and slip state. In `record` mode it computes and logs without modifying the initial stress. In `hybrid` mode it replaces the initial stress with the prediction, and Abaqus retains the full Newton correction. Across the six diagnostic OR008 paths, unconditionally applying v3 decreased predicted stress error on every path relative to persistence, while total local NR iterations increased from 71,833 to 74,416 (+3.60%). The same decoupling persisted after five-seed retraining.

### 2.4 Counterfactual gain labels and the live cosine gate

For every accepted state \(s\) on the 24 gate-development trajectories, two real solver branches were compared: persistence `record` and the unconditionally predicted `hybrid`. The label was the observed paired iteration difference

\[
\Delta I_s=I^{\rm hybrid}_s-I^{\rm record}_s,
\]

where negative values favour the prediction. Cheap features available before the GRU are cosine and norms of successive strain increments, load progress, previous Mises stress and slip activity. A depth-3 regression tree and a larger boosted tree were evaluated; the former is simpler and less threshold-sensitive. The negative-response leaves of the shallow tree lay in the low-cosine subtree. For online deployment the rule was reduced to one tensor comparison: use the predicted initial stress only when the cosine between live successive strain increments is at most 0.99; the first increment gives cosine one and is rejected. This rule is independent of the model seed.

The actual Fortran gate evaluates live `DSTRAN` before deciding whether to write the prediction. It does not, however, skip the GRU: the recurrent state must still advance through every increment to remain consistent with the sequence on which the network was trained. We therefore call it a **benefit-use gate**, not a compute-skipping early exit. Two costs must be kept distinct: rejected writes and the unavoidable recurrent update.

### 2.5 Development large-increment and grid-audit studies

Motivated by the hypothesis that persistence is already too strong at dense increments, we requested coarser grids. In the automatic-increment cohort the `*Static` line requested an initial and maximum increment equal to duration/N while leaving Abaqus free to cut back or grow. For each accepted state we logged increment index, integration point, iteration count and activation. Audit compared the complete accepted `(kinc, npt)` key sets of baseline and intervention runs. A trajectory was paired only if those sets agreed exactly.

Development fixed-grid studies then requested initial=maximum=minimum=duration/N. N=72 was tested first and exposed a gate-specific nonconvergence. A subsequent N=96 grid was frozen after those failures and completed 23 paired trajectories without a gate-specific failure. This sequence is development evidence and was used to choose the aggressive but operable fixed-grid regime for confirmation; it is not presented as an independent test.

### 2.6 Internally frozen confirmatory cohort

According to the local audit trail, the confirmatory protocol was written to disk before any confirmatory outcome was read (`configs/boundary_confirmatory_fixed96_v1.json`). The recorded times are consistent with that sequence: the protocol records a freeze at 2026-12-26T10:47:46 UTC, the configuration file was written at 10:47:55 UTC, and the outcome summary was written at 11:00:57 UTC. The protocol and outcomes first entered version control in the same final commit, however. We therefore describe this as an **internal outcome-blind protocol freeze**, not public preregistration; an external reader cannot independently authenticate the claimed freeze from the repository alone.

The protocol selects, from the calibration split, four orientations absent from both v3 training/early stopping and the 24 gate-fitting trajectories: OR042, OR046, OR060 and OR063. Their raw Abaqus records already existed in the calibration split. Only split, orientation, family, duration and manifest metadata were used for selection under the stated internal procedure. Within each of six family-by-orientation cells, the first eligible trajectory in the frozen manifest order was chosen. This gives 24 trajectories: FV1_0805–0808, 0835–0838, 0859–0862, 0891–0894, 0923–0926 and 0947–0950. The final manifest hash is recorded in the protocol. This is a held-out orientation analysis, not a newly generated prospective cohort.

Each trajectory uses a constant requested step `duration/96`, producing 768 accepted integration-point states for a completed run. The following eight methods were run on exactly these inputs:

1. **Persistence:** previous committed stress, the unmodified baseline (`record`).
2. **Linear extrapolation, \(\beta=1\):**
   \[
   \sigma^*_t=\sigma_t+\beta(\sigma_t-\sigma_{t-1}).
   \]
3. **Damped extrapolation, \(\beta=0.5\):** the same zero-learning predictor with half the last global stress increment.
4. **Cosine-gated GRU:** the fixed trace rule above instantiated with each of five independently trained symmetric v3 models, seeds 20261224–20261228.

The extrapolators use only the previous two converged stress vectors already held by the UMAT, perform no rotation or feature network, and fall back to persistence for the first two increments. They were implemented in a separately compiled UMAT module (`experiments/boundary_method_2026/classical_model/online_predict.f`). The damping coefficient 0.5 was selected on a development trajectory before the confirmatory run; both the standard \(\beta=1\) and damped controls are reported to expose baseline sensitivity. No confirmatory completion, threshold, coefficient or seed selection was used to alter the protocol.

The primary estimand is the paired total local-iteration difference among complete trajectories with exactly aligned accepted keys. Safety is evaluated on all 24 trajectories, because excluding failed runs would hide solver attrition. Uncertainty uses 10,000 paired trajectory bootstrap samples and, separately, an orientation-cluster bootstrap that resamples the four orientation blocks. Leave-one-trajectory-out totals diagnose concentration of the effect. The two classical and five neural interventions are all reported. Direct neural-minus-damped paired contrasts are then computed for all five seeds on the same 20 completions; they are labeled secondary and descriptive, with unadjusted intervals and no superiority claim.

### 2.7 End-to-end timing

Local iterations count constitutive Newton work accumulated at eight integration points. End-to-end utility additionally includes residual assembly, linear solves, I/O, predictor feature construction, recurrent inference and gating. Alternating isolated runs with one Abaqus CPU measured three outcomes: process wall time, `standard` process CPU sampled at 10 ms, and Abaqus-reported total CPU. Two favourable-case audits are reported: the previously frozen neural development case FV1_0890 at N=96, and confirmatory trajectory FV1_0861 selected post hoc as the largest damped-extrapolation saving. Each uses eight alternating baseline/intervention pairs. These selected cases illustrate cost propagation; they are not cohort-average speed claims.

## 3. Results

### 3.1 Prediction accuracy is not iteration benefit

[Figure 1](boundary_figures/fig1_accuracy_is_not_iteration_benefit.png) shows the six-path online-consistent diagnostic. On every path, v3 stress-increment RMSE is well below persistence: 0.714–6.038 MPa versus 1.494–13.079 MPa. Nevertheless, all six paths require more local iterations under unconditional use. The totals increase from 71,833 to 74,416 (+3.596%); the variable-amplitude increase is smallest (+0.26%), while tension, compression, symmetric cycling, shear and rate change worsen by 10.76%, 2.25%, 3.44%, 2.72% and 7.31%. A cheaper 120-epoch version also worsens overall (+2.756%). Thus the decoupling is not caused by one training budget or by a poor absolute stress fit.

The independent dense cohort strengthens this result. On 24 trajectories from four other orientations, the primary seed increases local iterations from 283,665 to 302,510 (+18,845, +6.643%; trajectory-bootstrap 95% CI +13,224 to +24,779); 21 trajectories worsen and three improve. The five symmetric seeds all increase total iterations: +18,845, +15,057, +12,254, +19,118 and +10,865, mean +15,228±3,746 (+5.37%±1.32%). All five asymmetric controls also worsen, with mean +35,627±3,167 (+12.56%±1.12%). Symmetry reduces the relative harm by 20,400 iterations on average across paired seeds, but does not make unconditional warm starting beneficial. Table 1 summarises the endpoints.

| Setting | Offline/online stress error | Local-iteration outcome | Interpretation |
|---|---|---|---|
| v3 seed 24, OR008 dense diagnostic | increment RMSE 0.714–6.038 MPa vs persistence 1.494–13.079 | 71,833→74,416, +3.596% | more accurate, more iterations |
| v3 120-epoch seed 24 | validation RMSE 3.605 MPa | +2.756% | not a training-budget accident |
| independent dense, seed 24 | all trajectories accurate relative to persistence | +18,845, +6.643%; CI +13,224 to +24,779 | external dense boundary confirmed |
| independent dense, five symmetric seeds | validation RMSE 3.425±0.152 MPa | mean +15,228±3,746; every seed worse | initialisation-robust negative result |
| independent dense, five asymmetric seeds | validation RMSE 4.275±0.147 MPa | mean +35,627±3,167; every seed worse | symmetry mitigates harm but cannot create net benefit |

### 3.2 Counterfactual gating has conditional value but does not remove recurrent cost

Among cheap pre-GRU features, direction change was the informative signal. On the development counterfactual labels the shallow tree retained 910 of 31,200 states in leave-one-orientation-out prediction and saved 4,854 local iterations, with 571 beneficial, 196 harmful and 143 unchanged activated states. Distillation to cosine≤0.99 accepted 878 states and saved 5,036 iterations on in-sample rule evaluation; the externally meaningful check is OR008.

On the six OR008 trajectories the full shallow tree predicted 315 accepted states and saved 1,249 iterations offline. The deployed single-cosine rule accepted 268 of 7,800 live states (3.44%), reducing local iterations from 71,833 to 70,823 (−1,010, −1.406%). Of those accepted writes, 164 were beneficial, 46 harmful and 58 unchanged. Against the offline cosine calculation, every online acceptance was also an offline acceptance; 27 offline acceptances were lost near the threshold and none was gained. The mean absolute cosine difference was \(7.44\times10^{-4}\). This check separates actual solver behavior from optimistic offline reconstruction.

In the development large-increment studies, raw automatic-grid totals were initially striking but not state-paired. Applying the gate at requested N=40 and N=60 produced apparent savings of 7,344 and 6,753 iterations. In each cohort, however, three variable-amplitude trajectories accepted different increment grids. Restricting to exact aligned subsets of 21 trajectories reduced the effects to −1,898 (−1.903%; CI −4,836 to +324) at N=40 and −3,112 (−2.600%; CI −6,611 to −966) at N=60. The N=60 conditional effect survives grid control; the raw magnitude does not equal a state-specific gain. The corresponding unconditional aligned subsets remain harmful.

For constant requested grids, N=72 gave a positive complete-case result but one gate-specific failure (FV1_0890) and one trajectory rescued only under the gate (FV1_0887). The subsequent development N=96 grid completed 23 pairs with exact alignment, saving 5,638 local iterations (−2.987%; CI −9,993 to −2,154), with 18 trajectories improved, one worsened and four unchanged. That result motivated the internally frozen confirmation on orientations held out from fitting. It also demonstrates why completion and tail outcomes must accompany a favourable average.

### 3.3 Internally frozen confirmation: modest local gains and a lower classical point estimate

All eight methods completed the same 20 of 24 trajectories. The four failures were the entire B_variable family on held-out orientations OR042, OR046, OR060 and OR063. FV1_0891 and FV1_0894 failed at the first increment; FV1_0892 and FV1_0893 failed at increments 49 and 71 after negative-eigenvalue attempts. No method rescued a failed baseline, so the paired analysis contains 20 trajectories and 15,360 state pairs. The all-attempt completion rate is 20/24 = 83.3%, with Wilson 95% interval 6.7–35.9% failure risk. This is a safety boundary, not a reason to delete the four cases.

[Figure 2](boundary_figures/fig2_confirmatory_iteration_effects.png) and Table 2 give the primary local-iteration results. Persistence requires 154,772 local iterations on the paired completions.

| Method | Completed / paired | Local iterations | Delta vs persistence | Relative | Trajectory-bootstrap 95% CI | Improved / worsened / equal |
|---|---:|---:|---:|---:|---:|---:|
| Linear extrapolation, β=1.0 | 20 / 20 | 154,131 | −641 | −0.414% | −9,620 to +10,429 | 15 / 5 / 0 |
| **Damped extrapolation, β=0.5** | **20 / 20** | **149,412** | **−5,360** | **−3.463%** | **−8,543 to −1,803** | **17 / 3 / 0** |
| Cosine gate, seed 20261224 | 20 / 20 | 151,302 | −3,470 | −2.242% | −6,567 to −1,185 | 15 / 1 / 4 |
| Cosine gate, seed 20261225 | 20 / 20 | 151,896 | −2,876 | −1.858% | −6,974 to −72 | 14 / 2 / 4 |
| Cosine gate, seed 20261226 | 20 / 20 | 150,568 | −4,204 | −2.716% | −8,762 to −1,320 | 15 / 1 / 4 |
| Cosine gate, seed 20261227 | 20 / 20 | 151,149 | −3,623 | −2.341% | −6,923 to −1,268 | 15 / 1 / 4 |
| Cosine gate, seed 20261228 | 20 / 20 | 150,719 | −4,053 | −2.619% | −8,103 to −1,252 | 15 / 1 / 4 |

Three findings are immediate. First, conditional local gains are supported within this paired cohort: both the damped extrapolator and every neural seed have trajectory-bootstrap intervals below zero relative to persistence. Second, the standard full-step extrapolator is unstable: its overall interval crosses zero widely because it badly harms two symmetric trajectories, and leaving out one trajectory can change its total from negative to positive. Third, damping matters. β=0.5 improves 17 of 20 trajectories; its orientation-cluster bootstrap interval remains negative (−10,528 to −212), and omitting any single trajectory leaves totals between −6,344 and −4,270.

The five neural seeds save 2,876–4,204 iterations, mean 3,645.2±524.7, or −2.36%±0.34%. All five total effects and bootstrap intervals are negative. Thus a live cosine gate provides conditional local benefit on orientations held out from model and gate fitting. Damped extrapolation has a lower aggregate point estimate: it saves 5,360 iterations, and its total is lower than each neural seed's by 1,156–2,484 iterations. For every seed, the ordering across trajectories is the same: the neural gate is better on five of 20 trajectories and worse on 15. The five neural advantages are two symmetric-cycle, two rate and one tension histories; the damped predictor is better on all four shear histories, where the live cosine rule never activates.

To test how resolved that point-estimate ordering is, Table 3 reports all five direct paired contrasts using the difference in intervention iterations on the same 20 runs. These contrasts are secondary and descriptive; they were not used to alter the frozen protocol or seed selection. Positive values mean that the neural method uses more local iterations than damped extrapolation. Every trajectory-bootstrap and orientation-cluster interval includes zero. Because none of the unadjusted intervals is resolved, an adjustment for multiplicity cannot create evidence of superiority here; the full set is nevertheless reported to avoid seed selection. The defensible conclusion is that the two approaches achieve comparable local gains on this cohort, with a descriptively lower total for damping.

| Neural seed | Neural minus damped iterations | Trajectory-bootstrap 95% CI | Orientation-cluster 95% CI | Neural better / worse |
|---|---:|---:|---:|---:|
| 20261224 | +1,890 | −3,098 to +5,840 | −3,052 to +7,122 | 5 / 15 |
| 20261225 | +2,484 | −2,107 to +6,057 | −1,260 to +7,128 | 5 / 15 |
| 20261226 | +1,156 | −4,661 to +5,671 | −3,628 to +6,485 | 5 / 15 |
| 20261227 | +1,737 | −3,078 to +5,624 | −2,582 to +6,729 | 5 / 15 |
| 20261228 | +1,307 | −4,402 to +5,770 | −3,406 to +6,625 | 5 / 15 |

Tail and activation statistics sharpen the comparison. The damped predictor is active on every state and has no inference network. It has 3,930 net-beneficial, 689 harmful and 10,741 zero-change state updates. Each neural seed activates only 458 of 15,360 states (2.982%), with 321–357 beneficial, 81–108 harmful and the remainder unchanged; rejected states can still experience small downstream iteration changes, which are included in the totals. Thus the gate substantially reduces the number of harmful writes, but its full recurrent cost is paid on all states. A lower harmful-write count is not equivalent to a lower solver cost.

Family and orientation decomposition in the evidence file shows that the damped predictor has negative totals in all five completed families: tension −800, compression −1,228, symmetric cycle −731, shear −1,536 and rate −1,065. Neural seed 24 is beneficial in tension, compression, symmetric, and rate, but exactly zero in shear because the rule rejects every state. For the damped predictor, OR046 has a positive total (+455; two trajectories improved and three worsened), whereas OR042, OR060 and OR063 are negative (−1,577, −3,145 and −1,093). The paired design therefore retains heterogeneity; the overall interval, orientation-cluster interval and leave-one-out audit, rather than a claim of uniform improvement, define the finding.

### 3.4 Utility does not follow automatically from local savings

[Figure 3](boundary_figures/fig3_local_savings_and_end_to_end_cost.png) compares two favourable-case timing audits and Table 4 lists the values. For the neural development case FV1_0890, local iterations fell by 10.62%, but wall-time reduction was only 0.431% and not statistically distinguishable from zero; Abaqus-reported CPU increased by 3.98% (paired p=0.006). The complete GRU recurrence on every state is the dominant explanation.

The confirmatory classical candidate FV1_0861 had a local reduction of 9.80% under β=0.5. Across eight alternating pairs, process wall time was unchanged: 14.474±0.100 s for persistence versus 14.521±0.121 s for damped extrapolation (+0.330%; Welch p=0.405; paired p=0.425). OS-sampled CPU decreased from 3.947±0.086 to 3.863±0.123 s (−2.128%; Welch p=0.139; paired p=0.0219), and Abaqus-reported CPU decreased from 2.188±0.083 to 2.125±0.089 s (−2.857%; Welch p=0.169; paired p=0.217). The CPU point estimates point in the expected direction but are not consistent across tests, while the wall-time result shows no acceleration. The classical module has negligible arithmetic relative to the UMAT, so the residual difference is dominated by the surrounding solver, I/O and timing noise. Consequently, neither a lower local iteration count nor the absence of a neural network establishes practical speedup on this one-element benchmark. Utility must be measured with the complete implementation and reported with uncertainty.

| Case | Local iterations | Process wall time | OS-sampled CPU | Abaqus-reported CPU |
|---|---:|---:|---:|---:|
| Neural gate, development FV1_0890, N=96 | −10.621% | −0.431% (p=0.353) | +1.857% | +3.977% (paired p=0.0062) |
| Damped extrapolation, confirm FV1_0861, N=96 | −9.802% | +0.330% (Welch p=0.405) | −2.128% (paired p=0.0219) | −2.857% (Welch p=0.169) |

### 3.5 Tail and safety boundary

The confirmation reveals three separate tail risks.

- **Nonconvergence at the aggressive fixed grid:** four of 24 trajectories, all variable-amplitude with held-out orientations, fail under persistence and every intervention. The result does not cover those histories. A smaller grid or automatic cutbacks may recover them, but that is a different operating regime and cannot be substituted post hoc into the primary table.
- **Harmful activated states:** none of the gates is an oracle. Depending on seed, 81–108 accepted neural states worsen the solve, and the network-free predictor produces 689 harmful state updates. Net positive totals arise because larger beneficial tails outweigh them.
- **Trajectory and orientation concentration:** seed 24 gains are largest on FV1_0859 (−1,194), while its worst trajectory is FV1_0808 (+14). The damped predictor ranges from −1,090 on FV1_0861 to +984 on FV1_0860. Reporting only overall RMSE or aggregate totals would conceal these local reversals.

## 4. Discussion

### 4.1 What the confirmation changes

The confirmatory outcome is more informative than simply reporting another positive average. First, it finds a conditional local benefit of direction-aware neural gating for orientations held out from fitting, with five seeds and trajectory-bootstrap intervals below zero relative to persistence. Second, a damped extrapolation that requires no training data or neural inference attains a lower aggregate point estimate than each neural seed. Third, it shows the value of a strong classical control: the full-step predictor has unstable tail behaviour, while half-step damping is stable across leave-one-out and orientation-cluster checks. "Neural exceeds persistence" is too weak a scientific claim when local and end-to-end utility are the target.

The direct contrasts also prevent an overcorrection. The damped predictor's aggregate advantage is 1,156–2,484 iterations, and every direct trajectory-bootstrap or orientation-cluster interval includes zero. The cohort therefore supplies evidence for comparable local gains, not for resolved classical superiority. The methods also differ by history: the neural gate has a lower point total on five trajectories under every seed and changes only about 3% of states, whereas damping is better on 15. These are states where a learned history-dependent correction is most plausible. A productive next method would retain a strong classical initial guess and learn a sparse residual correction only where a cheaply computed reversal detector fires. It would also require a hard compute budget: skip the recurrent evaluation, distil a feed-forward residual, or update hidden state sparsely. Otherwise its locally positive effect may not dominate inference overhead.

### 4.2 Why raw automatic-grid savings overstate state-specific gains

Automatic time stepping makes iterations inform the next increment size. A warm start that lowers iterations can therefore cause the solver to take larger increments; an unfavourable guess can force cutbacks. Both are meaningful algorithm-level outcomes, but neither is a paired intervention on the same state grid. Our key audit compares accepted increment keys and finds that only 21 of 24 trajectories remain aligned in the coarse development gates. The raw N=60 reduction of 6,753 becomes 3,112 on the aligned subset, while the N=40 result becomes nonsignificant. These two estimands answer different questions and should always be named separately.

For a mechanistic/ML paper, fixed-grid paired experiments are the cleaner counterfactual. Automatic-grid experiments are closer to deployment but require reporting the resulting discretisation and convergence. Reporting both, rather than choosing whichever is larger, is the reproducible standard demonstrated here.

### 4.3 Relation to previous work

The literature contains both positive hybrid results and evidence of regime dependence. HMD-CPFE reported up to order-of-magnitude average acceleration on selected large-increment titanium cases when a phase-specific LSTM supplied an initial state and Newton corrections retained physical consistency [Wang et al., 2027, online 2026]. Romberg's 2026 master's study investigated compact neural predictors as initial guesses for local Newton updates in a GPU-accelerated CPFEM framework. It reported substantial reductions near yielding for well-controlled histories but limited gains as loading complexity increased, including when switching dynamically between conventional and neural initializations [Romberg, 2026]. The present work differs in solver implementation, stress-based predictor, engineered feature capture, counterfactual cosine gate and classical extrapolation control. It should be cited as closely related prior evidence, not as a peer-reviewed journal article.

Our study does not contradict the positive HMD-CPFE finding. It differs in material, baseline, increment regime and burden of proof. We deliberately include a strong persistence baseline already well inside the local convergence basin on dense increments, and add a network-free extrapolator on coarse increments. Together, the studies delimit distinct regimes instead of establishing a universal ordering between learned and conventional initial guesses.

The broader surrogate literature motivates the other boundaries. CPFE neural surrogates can reproduce fields accurately within their training domain [Ibragimova et al., 2022], temporal graph models encode evolving microstructure histories [Hu et al., 2024], and physics-updated recurrent representations reduce drift at the material-point level [Liu et al., 2026]. Very large offline datasets have produced impressive full-field inference speedups but retain error accumulation and distribution-shift limitations [Budnick et al., 2026]. Studies of CP-FFT and RVE surrogates also show that mean accuracy can conceal local extreme errors [Ramalingam et al., 2027, online 2026]. Our contribution is complementary: even a low-dimensional, well-trained, online-consistent predictor must be judged by the downstream algorithm and against cheap controls.

### 4.4 Scope and threats to validity

The claims are deliberately limited to one FCC copper parameter set, one Oxford UMAT, one Abaqus version, one single-element geometry, homogeneous loading and desktop-scale execution. The five seeds share data and architecture; their spread quantifies optimization sensitivity, not independent epistemic replication. Confirmatory orientations were absent from model fitting, but their raw Abaqus records existed in the calibration split. The protocol was internally frozen before outcomes were read according to the local audit trail; because protocol and results were committed together after the runs, the freeze is not externally authenticated. This is a held-out analysis, not a publicly preregistered or newly collected prospective experiment.

The classical comparator is intentionally simple. More sophisticated zero-shot predictors, such as tangent-consistent extrapolation with clipping or an uncertainty-triggered blend, could improve it further. The present comparison therefore establishes performance against one cheap damped predictor, not against an optimized classical ceiling. Conversely, a different neural architecture with explicit strain-rate/frame equivariance, a large-increment training set, or learned sparse residuals could outperform the controls. The current gate uses a hand-distilled threshold and only one-shot use/no-use decisions. It does not optimize expected utility or risk. The damping coefficient and neural threshold were selected during development, and all confirmatory methods are reported without claiming multiplicity-adjusted pairwise superiority.

Finally, the confirmatory failure of all four variable-amplitude histories at fixed N=96 is part of the conclusion. It shows that local gains among 20 survivors cannot be generalized to arbitrary coarse loading. The N=96 result applies only to completed, aligned cases; deployment requires an automatic fallback or adaptive grid when the solver signals negative eigenvalues or repeated cutbacks.

## 5. Conclusions

1. **Signed-state audit and online-consistent training matter.** Cubic rotations of FCC accumulated slip require a relative sign; the old permutation-only rule fails on 23 of 24 rotations. A GRU trained from live solver features and complete histories predicts stress better than persistence, yet unconditional warm starting increases local iterations across independent seeds and orientations.
2. **A cheap direction gate recovers a conditional local benefit.** Live strain-increment cosine≤0.99 targets a small subset of reversal states. On the internally frozen, held-out fixed-N=96 cohort it improves total local iterations relative to persistence for every one of five seeds, with a mean reduction of 2.36%±0.34%.
3. **The classical point estimate is lower, with unresolved direct uncertainty.** A network-free damped extrapolation saves 3.46% on the same paired cohort. Its total is lower than every neural seed's by 1,156–2,484 iterations and is lower on 15 of 20 trajectories for every seed, but all direct paired 95% bootstrap intervals include zero. The study supports comparable local gains and motivates classical baselines; it does not establish statistical superiority of damping or absence of task-specific neural value.
4. **Grid and completion accounting are essential.** Raw automatic-grid savings mix state gains with changed discretisation. At fixed N=96, four hard variable-amplitude histories fail under every method. Fixed-grid local gains coexist with harmful state updates and do not guarantee convergence.
5. **Local iteration savings do not guarantee end-to-end acceleration.** Favourable-case timings reveal negligible wall-time effects or increased CPU once the full implementation is timed. Prediction RMSE is therefore an insufficient selection target; solver utility should be assessed at the state and implementation levels.

## Declarations

**Authorship and CRediT.** To be completed by the accountable human authors; generative AI is not an author.

**Authors and affiliations.** To be supplied by the accountable human authors. Submission metadata, corresponding-author details, order and CRediT contributions remain unresolved in this working draft.

**Funding.** To be confirmed by the authors.

**Competing interests.** To be confirmed by the authors.

**Data and code availability.** The research workspace contains source code, frozen protocols, per-state solver logs, summary JSON/CSV files, generated figures and SHA-256 manifests. The corrected recurrent evidence manifest records 144 files, all of which matched during the present audit. A sanitized public snapshot is available at https://github.com/gj178/sparse-cp-warmstart and https://github.com/gj178/sparse-cp-warmstart/releases/tag/v1.0.1; it includes the boundary and integrated manuscripts and custom predictor modules while excluding vendor UMAT sources and commercial solver output databases. A persistent archive DOI remains outstanding. Raw Abaqus/ODB files and vendor UMAT sources remain subject to their licences, and the accountable authors must confirm those terms and update this statement to the final versioned archive before submission.

**Generative-AI disclosure.** Generative AI assisted code implementation, numerical analysis and drafting in this workspace. All numerical statements must be checked against the bound evidence files by the accountable authors; AI use must be disclosed according to the target journal's policy.

## References

Journal metadata were checked against Crossref records on 26 December 2026; the thesis record was checked against the TU/e Research Portal. The accountable authors remain responsible for a final publisher proof and target-journal reference style.

1. Bonatti, C., Berisha, B., & Mohr, D. (2022). From CP-FFT to CP-RNN: Recurrent neural network surrogate model of crystal plasticity. *International Journal of Plasticity*, **158**, 103430. https://doi.org/10.1016/j.ijplas.2022.103430
2. Budnick, D., Amirian, B., Brahme, A., El-Kadiri, H., & Inal, K. (2026). U-PolyConformer: Spatiotemporal machine learning for microstructure engineering. *International Journal of Plasticity*, **197**, 104597. https://doi.org/10.1016/j.ijplas.2025.104597
3. Hu, Y., Zhou, G., Lee, M.-G., Wu, P., & Li, D. (2024). A temporal graph neural network for cross-scale modelling of polycrystals considering microstructure interaction. *International Journal of Plasticity*, **179**, 104017. https://doi.org/10.1016/j.ijplas.2024.104017
4. Ibragimova, O., Brahme, A., Muhammad, W., Connolly, D., Lévesque, J., & Inal, K. (2022). A convolutional neural network based crystal plasticity finite element framework to predict localised deformation in metals. *International Journal of Plasticity*, **157**, 103374. https://doi.org/10.1016/j.ijplas.2022.103374
5. Liu, B., Ocegueda, E., Trautner, M., Stuart, A. M., & Bhattacharya, K. (2023). Learning macroscopic internal variables and history dependence from microscopic models. *Journal of the Mechanics and Physics of Solids*, **178**, 105329. https://doi.org/10.1016/j.jmps.2023.105329
6. Liu, W., Weng, H., Cui, Y., & Liu, Y. (2026). A multiscale physics guided deep learning framework for predicting microscopic evolution of crystal plasticity considering finite deformations. *Journal of the Mechanics and Physics of Solids*, **214**, 106694. https://doi.org/10.1016/j.jmps.2026.106694
7. Mao, Y., Keshavarz, S., Kilic, M. N. T., Wang, K., Li, Y., Reid, A. C. E., Liao, W.-K., Choudhary, A., & Agrawal, A. (2025). A deep learning-based crystal plasticity finite element model. *Scripta Materialia*, **254**, 116315. https://doi.org/10.1016/j.scriptamat.2024.116315
8. Patel, R., Safta, C., & Jones, R. E. (2024). Equivariant graph convolutional neural networks for the representation of homogenized anisotropic microstructural mechanical response. *Computer Methods in Applied Mechanics and Engineering*, **432**, 117334. https://doi.org/10.1016/j.cma.2024.117334
9. Raj, M., Cao, L., Stuart, A., & Bhattacharya, K. (2026). A neural-network framework to learn history-dependent constitutive laws and identifiability of internal variables. *Journal of the Mechanics and Physics of Solids*, **217**, 106807. https://doi.org/10.1016/j.jmps.2026.106807
10. Ramalingam, A., Fehlemann, N., & Münstermann, S. (2027; first available online in 2026). Predicting stress hotspots in crystal plasticity with Fourier neural operator surrogates. *Computer Methods in Applied Mechanics and Engineering*, **463**, 119361. https://doi.org/10.1016/j.cma.2026.119361
11. Romberg, L. A. (2026). *Accelerating constitutive updates for crystal plasticity finite element simulations with neural networks* [Master's thesis, Eindhoven University of Technology]. TU/e Research Portal. https://research.tue.nl/en/studentTheses/accelerating-constitutive-updates-for-crystal-plasticity-finite-e/
12. Wang, Z., Duan, C., Wu, C., & Cai, Y. (2027; first available online in 2026). A hybrid mechanism-data driven framework for crystal plasticity simulation: Synergistic enhancement of convergence and efficiency via deep learning-assisted Newton–Raphson under large increments. *Computational Materials Science*, **277**, 115206. https://doi.org/10.1016/j.commatsci.2026.115206
