# From stress accuracy to solver utility: a controlled single-element and polycrystal boundary study of neural warm starts in crystal plasticity

> **Draft status.** Three-stage journal manuscript prepared for author review. Stage I–II integrate the controlled single-element recurrent and event-driven boundary studies; Stage III adds the 3D polycrystal data chain, path-specific recurrent experts, five-seed controls, real calibration Newton measurements and matched silent timing. Author names, affiliations, corresponding author, CRediT roles, funding, competing interests and acknowledgements must be completed and approved by the accountable authors. Target-journal formatting, a final publisher-style reference check and a persistent archive DOI remain outstanding.

## Abstract

Neural initial guesses for implicit crystal-plasticity solvers are often selected by stress error, although smaller error need not reduce Newton work or total cost. We report a controlled three-stage study using Abaqus/Standard 2024 and the Oxford crystal-plasticity UMAT while retaining the complete Newton correction. On one C3D8 element, signed cubic symmetry, live feature capture and online-consistent training form a representation audit. Unconditionally applying the resulting recurrent predictor increases local iterations by 5.37% ± 1.32% across five seeds on 24 trajectories. A cosine gate saves 2.36% ± 0.34%, but a classical extrapolator saves 3.46% and direct neural-minus-classical intervals include zero. A stateless 30–24–6 residual over a step-scaled classical base executes at 160 of 16,128 states; its 484-iteration increment beyond the classical base remains unresolved and no wall-time or CPU-time gain is resolved. We then translate the problem to a periodic 30-grain RVE. Path-specific GRU32 experts reduce calibration inner-Newton work by 9.95%, 9.95% and 7.10% on tension, compression and shear; a damped, pre-gated W14 ensemble reduces non-proportional work by 0.87%. Global iterations and cutbacks are unchanged. Four counterbalanced silent measurements of the actual tension expert give 26.50 versus 25.00 reported CPU seconds and 30.50 versus 29.25 wall seconds against predictor-off; local-work counters verify the exact candidate. These studies separate predictive accuracy, local Newton utility and implementation cost across element and RVE scales.

**Keywords:** crystal plasticity finite element; neural warm start; Newton–Raphson solver; event-driven inference; classical extrapolation; polycrystal RVE; reproducibility

## 1. Introduction

Implicit crystal-plasticity finite-element (CPFE) calculations repeatedly solve stiff local constitutive problems inside global and material-point Newton–Raphson iterations. Machine learning can intervene in at least three materially different places: replace the constitutive update, replace part or all of the full-field solve, or supply only an initial state to an otherwise unchanged solver [Bonatti et al., 2022; Mao et al., 2025]. The last route is conservative because equilibrium, constitutive tolerances and the converged solution remain controlled by the original numerical method. Its practical value nevertheless depends on how the nonlinear iteration responds to the initial guess.

Recent hybrid work demonstrates both the promise and regime dependence of this idea. HMD-CPFE reported large average accelerations for near-$\beta$ titanium under deliberately large loading increments when a phase-specific long short-term memory network supplied an initial state and Newton corrections retained physical consistency [Wang et al., 2027]. A 2026 master's study embedded compact neural predictors as local Newton initial guesses in a GPU-accelerated CPFEM framework and found substantial gains near yielding for controlled histories, with more limited gains as loading complexity increased [Romberg, 2026]. These positive results do not establish a universal ordering between learned and conventional initial guesses because solver implementation, baseline quality, increment size, material response and inference cost all change the comparison.

A lower stress error is not sufficient evidence of solver utility. At dense increments, persistence—the previous committed stress—is often already inside a good convergence basin. A statistically more accurate stress prediction can still move the iterate onto a slower Newton branch, alter tangent evaluations or add inference work. At coarse increments, a learned prediction may instead be useful precisely at sharp reversals where a simple history rule fails. Root-mean-square error measures approximation quality but does not identify which of these outcomes will occur.

Four further problems determine whether a learned warm start is credible.

1. **Representation and serving consistency.** FCC accumulated slip is a signed state variable. Applying a cubic rotation as a permutation without the induced slip signs mixes inequivalent internal states. Likewise, features assembled from stored ODB differences, a fixed crystal frame or reset hidden states differ from the variables available in a live UMAT call. Online-consistent training and symmetry audits must precede interpretation of an online result.
2. **Baseline strength and computation placement.** A predictor compared only with persistence can appear valuable when a cheap classical extrapolator already captures the same smooth history. In addition, a gate that suppresses a harmful prediction write is not necessarily energy-efficient: a recurrent network may still advance its hidden state at every accepted increment. The benefit-use decision must be distinguished from whether inference itself can be skipped.
3. **Counterfactual alignment.** When automatic time incrementation is enabled, a changed initial guess can alter accepted increments. Raw iteration totals then combine state-specific warm-start effects with a changed discretization and schedule. Exact accepted-state alignment or a fixed increment grid is required for a local Newton comparison, while convergence and completion must still be reported over all attempted trajectories.
4. **Translation from an isolated point to a representative volume.** Grain interactions, spatial heterogeneity and evolving crystal frames change the input distribution and expose path-dependent failure modes that a homogeneous single-element benchmark cannot reveal. Conversely, element points, integration points and random seeds nested within one RVE are not independent microstructural replicates. Evidence must therefore be organised by hierarchy: development screens, validation selection, calibration diagnostics and genuinely untouched confirmation units. Implementation timing must also identify the exact model, logging mode and complete software path being measured.

We address these issues in three sequential stages. Stage I asks whether an accurate online-consistent recurrent predictor supplies solver utility on one C3D8 element, whether a live gain gate can recover conditional value, and how conventional extrapolators and accepted-step alignment change the conclusion. Stage II starts from the resulting design problem: the benefit-use gate reduces harmful writes but does not skip the recurrent cost. We therefore replace it with a stateless residual over a strong classical base and execute the learned correction only at selected strain reversals. Stage III asks whether these lessons survive a change of spatial scale. We capture accepted states from a three-dimensional polycrystal RVE, show why a single unified predictor allocates capacity poorly across loading paths, train compact path-specific experts under a strict hierarchy of RVE roles, and evaluate their conditional inner-Newton utility with real calibration Newton work. We then isolate implementation cost through counterbalanced silent runs of the exact deployed W16 tension expert.

The study makes six contributions:

- an auditable signed-slip transformation and live-solver feature pipeline that remove avoidable representation and training-to-serving confounds;
- symmetric and asymmetric multi-seed controls showing that better stress prediction does not rescue unconditional recurrent warm starts on dense increments;
- a fixed-grid, internally outcome-blind boundary experiment that compares five gated neural seeds with classical extrapolators and separates local iteration work from end-to-end cost;
- an automatic-grid audit that distinguishes state-specific effects from changes of the accepted increment schedule; and
- an event-driven sparse-residual architecture whose closed gate skips feature rotation and neural inference, followed by a new internally frozen held-out evaluation that reports both its resolved advantage over the tested recurrent method and its unresolved incremental benefit over the strong classical base; and
- a leakage-audited polycrystal extension with a real-UMAT capture chain, five-seed path expert controls, a safe non-proportional fallback, paired calibration Newton diagnostics and matched silent timing whose local-work counters identify the evaluated model.

The result is intentionally narrower than a general acceleration claim. Across a single element and a three-dimensional RVE, it identifies repeated boundaries at which predictive accuracy, local solver work and complete implementation cost diverge. Better classical initialization explains most of the Stage II saving, path specialization converts modest recurrent accuracy into larger inner-Newton reductions in Stage III, and matched silent timing still does not establish an engineering speedup. The contribution is an auditable account of what learned warm starts achieved, what they displaced, and which quantities a credible acceleration claim must report.

## 2. Shared benchmark, state representation and reproducibility

### 2.1 Crystal-plasticity solver and data splits

All calculations use Abaqus/Standard 2024 with the Oxford FCC crystal-plasticity UMAT on one C3D8 element under homogeneous prescribed loading. The material is copper with one fixed set of elastic, plastic and hardening parameters. Each of the eight integration points retains its own stress, lattice rotation, accumulated slip and Newton work, although the points share the macroscopic loading path. The setup isolates local constitutive-update and Newton behaviour inside a commercial finite-element solver; it does not test grain interactions, spatial heterogeneity or a structural component.

The frozen formal manifest contains 1,440 trajectories spanning tension, compression, proportional and non-proportional symmetric cycles, variable-amplitude cycles, simple shear, strain-rate variation and an affine non-proportional path. The primary split comprises 640 training, 160 validation, 160 calibration and four groups of 120 test trajectories. Models and normalizers used for fitting observe training gradients only; early stopping uses validation. Calibration was used for gate fitting and for selecting final cohorts whose raw records already existed in that split. No physical specimens were collected, and the held-out analyses are numerical reuses of pre-existing calibration records rather than newly generated experimental observations.

Every intervention examined here changes only the initial stress passed to the unchanged constitutive Newton solver. The solver then performs its complete correction to the original tolerances. A changed initial guess may therefore change the iteration path and, under automatic time stepping, the accepted loading schedule, but it does not change the governing constitutive equations.

### 2.2 Signed cubic symmetry

For FCC slip system $i$ with unit direction $\mathbf{s}_i$ and normal $\mathbf{m}_i$, the stored accumulated slip $\gamma^{\rm sum}_i$ is signed because the slip rate is signed. Under a proper cubic rotation $Q$, the transformed geometry satisfies

\[
\mathbf{s}'_i=a\mathbf{s}_{\pi(i)},\qquad
\mathbf{m}'_i=b\mathbf{m}_{\pi(i)},\qquad a,b\in\{-1,+1\},
\]

so the Schmid tensor changes by $ab$. A consistent internal state therefore transforms as

\[
\gamma'^{\rm sum}_{\pi(i)}=ab\,\gamma^{\rm sum}_i.
\]

Permutation without the relative sign mixes inequivalent states. An independent tensor audit applied all 24 cubic rotations to signed 12-dimensional slip states. The old permutation-only rule held only for the identity (1/24); the corrected rule held for 24/24 rotations with maximum relative tensor residual $2.54\times10^{-16}$. Exact sample pairing after augmentation is not architectural equivariance. A Reynolds group average over all 24 rotations enforces equivariance by construction, but it requires 24 forward passes and was retained only as an offline audit of the recurrent predictor.

### 2.3 Online-consistent live features

The recurrent predictor uses 30 inputs at each accepted increment: six stress components in the evolving crystal frame, six Hencky strain components reconstructed from the current deformation gradient, six live `DSTRAN` components and twelve previously committed signed slip values. Its target is the stress increment represented in the evolving crystal frame. The exported Fortran module receives the actual live `DSTRAN`, current deformation gradient, evolving crystal-to-global rotation and previous committed stress and slip state. Complete histories start from exact zero state at the beginning of a trajectory; artificial frame-zero inputs, truncated history windows and hidden-state resets are not used at inference. Only the training split fits feature normalizers.

The same live, rotation-consistent state representation is available to the sparse residual in Stage II. Because the sparse model is stateless and consumes only the current event features, closed-gate states do not require construction or rotation of the feature vector.

### 2.4 Software environment and versioned training records

All neural components were implemented in PyTorch 2.5.1+cu121 under Python 3.12.10; the counterfactual gate models used scikit-learn 1.5.2. Data handling used NumPy 2.1.3, pandas 2.2.3, h5py 3.12.1 and joblib 1.6.0. Training and inference ran on Windows 11 with an NVIDIA RTX 3050 Laptop GPU (4 GiB). The frozen environment is recorded in `requirements_frozen.txt`.

The deployed recurrent checkpoint is tagged `online_consistent_v3`; the sparse checkpoint is `mlp_step004_h24_seed20261226`; and the shallow and boosted gate audits are stored as scikit-learn joblib artifacts. Random seeds and model-selection records are retained with each checkpoint. Input and target normalizers are fitted on the training split only. Validation data control learning-rate scheduling and early stopping, whereas calibration data provide solver-outcome labels for gate fitting. Neither the first nor the second final cohort is used to optimize network weights or learning rates.

## 3. Stage I: recurrent warm starts, a gain gate and the solver-utility boundary

### 3.1 Online-consistent GRU and multi-seed controls

The recurrent predictor is a single-layer, unidirectional gated recurrent unit (GRU) with 64 hidden units (`nn.GRU(30, 64)`), followed by an affine layer (`nn.Linear(64, 6)`). It contains 18,822 trainable parameters and maps each complete 30-component live history to a six-component stress increment in the evolving crystal frame. Inputs and targets are z-score standardized with means and standard deviations fitted to the training split. The primary symmetric seed is 20261224. Four additional symmetric seeds, 20261225–20261228, and five same-budget asymmetric controls with the same seed identifiers were trained. Symmetric models use the signed cubic augmentation and corrected slip transformation defined above; asymmetric controls omit that augmentation. Uncertainty on offline results resamples whole trajectories rather than treating eight integration points or adjacent increments as independent.

Training uses complete trajectory histories, batch size 64, AdamW with initial learning rate $8\times10^{-4}$ and weight decay $10^{-5}$, and gradient-norm clipping at 1.0. The masked training objective is normalized component mean-squared error plus 0.15 times the squared error of the von Mises residual after normalization by the training-target von Mises root-mean-square scale. Validation component RMSE controls both learning-rate reduction and early stopping: `ReduceLROnPlateau` halves the learning rate after three non-improving epochs, training is capped at 300 epochs, and early stopping uses a patience of 40 epochs. The best validation state is restored. The primary seed selected epoch 154; the saved backbone is exported to the Fortran online predictor without changing its weights. A separate 120-epoch recurrent control is reported only as a training-budget sensitivity check.

In `record` mode the deployed module computes and logs the prediction without modifying the solver state. In `hybrid` mode it replaces the initial stress with the predicted stress while Abaqus retains the full Newton correction. A `record` run therefore supplies the persistence baseline against which an unconditional warm start is evaluated.

### 3.2 Counterfactual gain labels and the live cosine gate

A learned gate was fitted to actual paired solver outcomes rather than offline stress error. For every accepted state $s$ on 24 gate-development trajectories, two branches were compared: persistence in `record` mode and the unconditionally predicted state in `hybrid` mode. The label was

\[
\Delta I_s=I_s^{\rm hybrid}-I_s^{\rm record},
\]

where negative values favour the prediction. Gate inputs were restricted to cheap quantities available before the GRU executes.

The gate-development table contains 31,200 states from 24 calibration trajectories. Each state was described by eight pre-GRU quantities: the tensor cosine and norm of the current strain increment, its maximum absolute component, load progress, previous von Mises stress, and the norms and maximum absolute component of slip-state activity. Two regression gates were fitted to the measured paired iteration difference: a `DecisionTreeRegressor` with maximum depth 3, minimum leaf size 100, squared-error splitting and `random_state=1`, and a comparison `HistGradientBoostingRegressor` with 250 iterations, maximum depth 5, learning rate 0.04, minimum leaf size 40, L2 regularization 1.0 and `random_state=20261226`. Shallow-tree performance was estimated with leave-one-orientation-out prediction; a final tree fitted to all development labels was retained only for structural audit.

The deployed live gate is not a recurrent network or the boosted tree. It is the transparent single-threshold rule distilled from the low-cosine, negative-response subtree of the shallow model:

\[
\text{write prediction only if}\quad c_t\le 0.99,
\]

where $c_t$ is the cosine between successive live `DSTRAN` tensors. The first increment has cosine one and is rejected. This rule is independent of the recurrent model seed.

The deployed Fortran gate evaluates `DSTRAN` before writing the predicted stress. It does not skip the GRU: the recurrent state must still advance at every increment to remain consistent with the full history on which the network was trained. This is therefore a **benefit-use gate** that suppresses harmful writes, not a compute-skipping inference gate.

### 3.3 Automatic-grid audit and first fixed-grid boundary cohort

Motivated by the hypothesis that persistence is already strong at dense increments, coarser automatic increments were requested. The requested `*Static` initial and maximum increment was duration/N while Abaqus remained free to cut back or grow. For each accepted state the study logged increment index, integration point, iteration count and activation. Baseline and intervention were paired only when their complete accepted `(kinc,npt)` key sets agreed exactly.

Fixed-grid development first requested initial = maximum = minimum = duration/N. N = 72 exposed one gate-specific nonconvergence and one trajectory rescued only under the gate. After those outcomes, N = 96 was fixed for the first internally frozen boundary cohort. The N = 96 development comparison completed 23 aligned pairs and was used only as development evidence.

The first frozen protocol selected four calibration orientations—OR042, OR046, OR060 and OR063—absent from recurrent-model fitting, early stopping and the 24 gate-fitting trajectories. Only split, orientation, family, duration and manifest metadata were used to select the first eligible trajectory within each of six family-by-orientation cells. This produced 24 trajectories at a constant requested increment of duration/96. An internal protocol audit records that the protocol was written before the boundary outcomes were read. Because protocol and outcomes first entered version control together, this is an **internal outcome-blind protocol freeze**, not a publicly verifiable preregistration.

Eight recurrent/classical configurations were evaluated on these inputs:

1. persistence, the previous committed stress in the unmodified `record` run;
2. full-step linear extrapolation,
   \[
   \sigma_t^*=\sigma_t+(\sigma_t-\sigma_{t-1});
   \]
3. damped extrapolation,
   \[
   \sigma_t^*=\sigma_t+0.5(\sigma_t-\sigma_{t-1});
   \]
4. the cosine-gated GRU for each of five independently trained symmetric seeds.

The two extrapolators use only the previous two converged stress vectors already held by the UMAT, perform no rotation or network evaluation and fall back to persistence for the first two increments. The damping coefficient 0.5 was selected on a development trajectory before the frozen run. All five neural seeds and both network-free comparators are reported without seed selection.

The primary local estimand is the paired total local-iteration difference among trajectories completed by all relevant methods with aligned accepted-state keys. Safety is evaluated over all 24 trajectories. Uncertainty uses 10,000 paired trajectory-bootstrap samples and, separately, a four-orientation cluster bootstrap. Leave-one-trajectory-out totals diagnose concentration. Direct neural-minus-damped contrasts are secondary, descriptive and unadjusted.

### 3.4 Endpoints and timing

Local iterations count constitutive Newton work accumulated over eight integration points. End-to-end utility additionally includes residual assembly, linear solves, I/O, predictor feature construction, recurrent inference and gating. Alternating isolated runs with one Abaqus CPU measured process wall time, operating-system-sampled CPU at 10 ms and Abaqus-reported total CPU.

Two favourable-case timing audits are reported: a previously frozen neural development case, FV1_0890 at N = 96, and the confirmatory trajectory FV1_0861 selected post hoc as the largest damped-extrapolation saving. Each uses eight alternating baseline/intervention pairs. These selected cases test whether a local saving can propagate through the implementation; they are not cohort-average timing estimates.

## 4. Stage II: from a benefit-use gate to event-driven sparse residual inference

### 4.1 Why a new architecture is needed

Stage I separates two mechanisms by which a gated recurrent predictor can appear or fail to be useful. The write gate can avoid a harmful initial stress, but the GRU still performs inference at every accepted state. The complete GRU recurrence therefore remains part of the end-to-end cost even when relatively few states are accepted by the gate. Removing this cost requires a predictor that either has no recurrent state or can update that state without evaluating the full history at every increment.

Stage II uses the first confirmatory cohort only as a development resource. Its 20 common completions were used to select a stronger classical base, a residual scale and a utility threshold. None of those development results is treated as independent evidence for the final sparse method. A new set of orientations then supplies the final internally frozen evaluation.

### 4.2 Classical warm-start candidates

Let $\sigma_t,\sigma_{t-1}\in\mathbb{R}^6$ be the current and preceding committed stress vectors maintained by the host UMAT. After two accepted increments, the classical candidate is

\[
\sigma_t^{\rm base}=\sigma_t+\beta_{{\rm eff},t}(\sigma_t-\sigma_{t-1}).
\]

Four fixed coefficients, $\beta_{\rm eff}\in\{0.25,0.50,0.75,1.00\}$, were compared with two cheap adaptive rules. The first was

\[
\beta_{\rm eff}=0.5\max(c_t,0)^4,
\]

where $c_t$ is the tensor cosine between successive engineering strain increments under the metric that gives shear components half weight. The second, selected as the final base, was

\[
\beta_{{\rm eff},t}=
\frac{0.5}{1+\|\Delta\varepsilon_t\|/0.004}.
\]

Both adaptive rules use only live quantities already present in the constitutive call. The selected rule applies moderate damping to small increments and stronger damping to large increments.

### 4.3 Stateless residual over the classical base

Let $G_t$ rotate global tensors into the evolving crystal frame. The residual target is

\[
y_t=G_t\left(
\sigma_{t+1}^{\rm conv}
-\sigma_t-\beta_{{\rm eff},t}(\sigma_t-\sigma_{t-1})
\right),
\]

where $\sigma_{t+1}^{\rm conv}$ is the converged stress obtained from the original UMAT. Two committed increments are required for a nonzero base, so training and evaluation events begin at the third increment.

The supervised event set is $c_t\le0.99$. It contains 28,334 integration-point states from the 640 training trajectories and 6,945 states from the 160 validation trajectories. Inputs use train-only online-consistent standardization. The network is

\[
f_\theta(x)=W_2\tanh(W_1x+b_1)+b_2,
\]

with $x\in\mathbb{R}^{30}$, 24 hidden units and a six-component output. The architecture is therefore `Linear(30, 24) → tanh → Linear(24, 6)` with bias terms and 894 trainable parameters; it has no dropout, normalization layer or recurrent state. The single reported seed is 20261226. Inputs and residual targets are standardized separately with train-only statistics. Training used AdamW with initial learning rate $3\times10^{-3}$, weight decay $10^{-4}$, batch size 256, gradient clipping at L2 norm 5 and smooth-L1 loss with transition point 1.0 on standardized residuals. The maximum budget was 500 epochs with early-stopping patience 60 on validation loss; the selected checkpoint came from epoch 219 and its weights were restored before evaluation. At inference the six-component residual norm is capped at 60 MPa in the crystal frame, rotated to global coordinates and scaled by $\alpha$. No second seed or alternative sparse architecture was trained for the primary final evaluation.

The complete candidate is

\[
\sigma_t^{\rm guess}
=\sigma_t^{\rm base}
+\mathbf 1(c_t\le0.90)\,\alpha f_\theta(x_t).
\]

There is no hidden state and no cross-increment latent update. When the indicator is zero, residual feature rotation, network evaluation and output rotation are not executed.

### 4.4 Utility calibration of the residual

The residual was first trained on the broad event set $c_t\le0.99$. It was then evaluated against actual paired Newton outcomes. For a development state $s$,

\[
\Delta I_s=I_s^{\rm residual}-I_s^{\rm classical\ base},
\]

where negative values favour the residual. Residual scales $\alpha\in\{0.25,0.50,0.75,1.00\}$ were explored with the broad threshold. The same predictions were then evaluated at a tighter threshold of 0.90.

This distinction is a utility decision. At $\alpha=0.50$, development states with $c_t\le0.90$ saved a net 1,473 iterations with nine locally worsening states. States in $0.90<c_t\le0.99$ saved only 130 iterations but contained 48 worsening states. The broad threshold defines the training event set; the tighter threshold defines the selected risk gate. The final pair $(\alpha,c_{\max})=(0.75,0.90)$ was fixed at the end of development, before the final cohort was evaluated.

### 4.5 New internally frozen cohort and comparators

After the final configuration was written to local storage, six method configurations were fixed in `configs/sparse_residual_final_v1.json`. Selection used metadata only. Among calibration orientations absent from training, validation, the recurrent gate-fitting set and the four orientations of the Stage I boundary cohort, OR080, OR082, OR097 and OR114 were the first four eligible orientations. For each orientation, the first manifest trajectory in each of six loading families was selected. This produced a new 24-trajectory, fixed-N = 96 cohort.

The protocol and analysis choices were written locally before any new-method final outcome was read. They were not publicly registered or externally timestamped, and protocol and outcomes remained in the same local workspace. The evaluation is therefore called **internally frozen**, not publicly preregistered. Raw calibration records already existed; the new element is the held-out orientation analysis and method evaluation.

Six configurations were run on identical inputs:

1. persistence;
2. fixed classical extrapolation, $\beta=0.50$;
3. the development-selected step-scaled classical base;
4. the unconditional 64-unit recurrent warm start, used at every state;
5. the seed-20261224 recurrent network with the Stage I cosine write gate at $c_t\le0.99$, while its hidden state still advances at every state;
6. the step-scaled classical base plus the stateless residual at $\alpha=0.75$ and $c_t\le0.90$.

The recurrent comparator was frozen before this follow-up; no new recurrent seed or threshold search was performed. Comparisons with it evaluate complete changes in initialization, event threshold and inference architecture, not the isolated causal effect of replacing recurrence.

The local endpoint again sums UMAT-local Newton iterations over eight integration points. A trajectory enters a paired local-work comparison only when the relevant runs complete with identical accepted `(kinc,npt)` key sets. Completion and failure are reported for all 24 trajectories. Total-difference uncertainty uses 10,000 trajectory-bootstrap samples with seed 20261226; a four-orientation cluster bootstrap is secondary and descriptive. Direct contrasts with all comparators are reported without a multiplicity-adjusted superiority claim.

End-to-end timing was measured for all 21 trajectories completed by both the strong classical base and the sparse method. Each trajectory contributed one baseline–sparse pair. Run order alternated, predictor logging was silenced to remove I/O contamination and jobs ran serially. Wall time covered the complete process. CPU time was parsed from the Abaqus job summary at its reported 0.1 s resolution. A separately compiled instrumented build accumulated gate, residual-feature, network and output-rotation time with 1 ms clock resolution and was verified to preserve every per-state local iteration count.

## 5. Stage III: a three-dimensional polycrystal RVE

### 5.1 Microstructure, loading paths and accepted-state capture

The polycrystal benchmark uses a periodic 30-grain Voronoi tessellation discretised as a $12^3$ voxel RVE with 1,728 C3D8 elements, eight integration points per element and 30 grains. The constitutive family is the same copper crystal-plasticity model used above, now evaluated inside Oxford UMAT at every integration point of a spatially heterogeneous microstructure. The active development cohort uses A-uniform orientations, a coarse serial mesh and four homogeneous macroscopic paths: uniaxial tension, uniaxial compression, simple shear and a non-proportional cycle. Tension, compression and shear contain 25 accepted increments; the non-proportional path contains 45. A separate 30-grain periodic-tension mesh study solved $12^3$, $18^3$ and $24^3$ versions of the same geometry. The medium mesh was closer than the coarse mesh to the fine-mesh values on eight prespecified aggregate indicators, but extrema and local pointwise values remained sensitive to resolution. The active neural cohort therefore retains the coarse mesh and does not claim local mesh convergence.

Accepted states were captured from the live UMAT rather than reconstructed from post-processing differences. At every element, integration point and accepted increment, the 30-component input contains six stress components in the evolving crystal frame, six Hencky strain components defined from the current deformation gradient as $\tfrac12\log(FF^{\mathsf T})$, six live `DSTRAN` components and twelve previously committed signed slip-state variables. The six-component target is the accepted global-stress increment rotated into the same evolving crystal frame. The capture was checked for finite values, element/integration-point ordering and exact continuity between the stress after one accepted increment and the preceding stress stored for the next one; the maximum closure error was zero.

The frozen multipath registry contains 16 active trajectories arranged over four RVE roles. Two training RVEs each contribute all four paths (eight trajectories), one validation RVE contributes four trajectories for early stopping and model selection, and one calibration RVE contributes four trajectories for solver-utility diagnostics. The training trajectories contain 3,317,760 accepted element/integration-point states. Roles have no RVE overlap. Two earlier final-role RVEs, FINAL-A-001 and FINAL-A-002, were opened during method development and are therefore excluded from confirmatory interpretation. No new final-role RVE was opened after the Stage III candidate was selected.

The frozen protocol and analysis files are part of the local audit trail. They were written before the corresponding outcomes were read, but they were not publicly registered or externally timestamped. All Stage III validation, calibration and timing results are consequently reported as named-RVE evidence rather than population estimates. The independent experimental unit is the RVE; model seeds, paths, increments, element points and UMAT calls are nested measurements.

### 5.2 Online transfer, unified students and path-specific experts

The first polycrystal pilot transferred the five online-consistent single-element GRU64 models without tuning on polycrystal data. It established that accepted-state capture and train-only rescaling were technically possible, but it also exposed distribution shift between the homogeneous element and the RVE. A compact distilled GRU32 reduced inference cost and achieved an increment RMSE of about 1 MPa on a single uniaxial path. Those early final-role pilot outcomes motivated a leakage-safe multipath redesign and were not reused as confirmation.

Two stages of model development then tested whether one shared recurrent predictor could serve all loading paths. The first unified student, W13, was trained on a common multipath scale with hard accepted targets. Its errors on tension, compression and shear remained well above the inherited single-element ensemble, and its validation gate failed. The second student, W14, retained train-only normalization but balanced paths using a frozen inherited five-teacher soft target on the ordinary paths, real targets for the non-proportional path and inverse target-energy weights. It improved over W13 on every path, yet still did not beat the inherited model on the three ordinary paths. The negative unified-student results were retained: they showed that reducing parameter count without respecting path-specific signal scales sacrificed useful capacity.

The final W16 candidate therefore uses one compact expert per ordinary path. Each expert is a single-layer, unidirectional `GRU(30, 32)` followed by an affine mapping to six stress-increment components, with 6,342 trainable parameters. For path $p$, inputs and targets are standardised using moments fitted only to the two training RVEs of that path. Complete 25-increment histories are sampled every fourth element/integration-point trajectory, and five paired seeds 20261224–20261228 are trained with identical budgets.

For a standardised accepted target $y$ and prediction $\hat y$, the objective is

\[
\mathcal L_p=
\operatorname{MSE}(\hat y,y)
+0.15\,\frac{[q_{\mathrm M}(\hat y\odot s_y+m_y)-q_{\mathrm M}(y\odot s_y+m_y)]^2}{q_{\mathrm M,rms}^{2}}
+0.10\,\operatorname{MSE}(\hat y,\hat y_{\mathrm{teacher}}),
\]

where $q_{\mathrm M}$ is the von Mises stress, $q_{\mathrm M,rms}$ is its training-target RMS and $\hat y_{\mathrm{teacher}}$ is the training-only average of the five inherited online-consistent single-element GRU64 teachers for the same path. A proper cubic rotation is sampled during training; stress and strain tensors are rotated normally and the twelve signed slip channels use both the induced permutation and relative sign. This augmentation applies the transformation audited in Section 2.2. Training uses AdamW with initial learning rate $10^{-3}$, weight decay $10^{-5}$, batch size 128, gradient clipping at norm 1.0 and at most 90 epochs. `ReduceLROnPlateau` halves the learning rate after four non-improving epochs, and early stopping has patience 15. The validation RVE controls learning-rate reduction and restoring the best checkpoint only; calibration and final-role predictions never enter fitting or early stopping.

For each ordinary path, the validation seed with the lowest component RMSE is exported for online evaluation: seed 20261224 for tension, 20261228 for compression and 20261225 for shear. The five-seed ensemble is reported as a robustness summary; it is not substituted post hoc for the validation-selected online single model. The non-proportional path is excluded from W16 expert training and uses the separate safe fallback described next.

### 5.3 Safe non-proportional fallback and indexed inference

The unified W14 student improved non-proportional accuracy relative to the inherited model but its raw prediction could worsen Newton work. The deployed fallback therefore uses the five W14 distilled GRU32 members as an ensemble, scales the predicted amplitude by $\alpha=0.25$, and applies a pre-inference gate on the mean absolute committed slip state,

\[
\overline{|\gamma^{\mathrm{sum}}|}\leq 4.7842\times10^{-4}.
\]

The threshold and damping factor were selected on calibration data only. A state above the threshold bypasses Hencky/rotation feature construction, cache update and every member of the ensemble, leaving the solver's default initial stress unchanged. In the calibration non-proportional run this gate accepted approximately one quarter of states. A damped prediction that passes the gate is written as the Newton initial guess and is followed by the complete constitutive correction.

The production-safe silent source used for timing derives from the frozen compact GRU implementation. Argument state, live `DSTRAN`, cache, trial hidden state, committed hidden state and iteration accumulators are indexed by `(noel,npt)`; predictor weights are read-only after initialisation. The first UMAT call for an element/integration point at an accepted increment performs the model evaluation. Other Newton trials at that accepted increment reuse the prediction and trial hidden state. Silent mode writes no per-state CSV and emits one fixed-format final record containing accepted states, accepted local work, cache hits, misses and predictor calls. The source is functionally checked within a two-CPU run, but restart recovery and forced-failure stress remain incomplete and are not claimed as production certification.

### 5.4 Real calibration Newton endpoints and routing assumption

For each of the four calibration paths, an Abaqus run in `record` mode computed the prediction and diagnostic log without changing the initial stress. A paired `hybrid` run used the path-selected expert or safe non-proportional fallback as the Oxford inner-Newton initial guess. All constitutive residuals, tolerances, tangent evaluations and global equilibrium iterations remained unchanged. The ordinary paths used their validation-selected W16 experts; the non-proportional path used the W14 ensemble with $\alpha=0.25$ and the pre-inference slip gate. Routing used the known prescribed loading class. It is an oracle condition that isolates the value of path-specific prediction and does not claim a deployable autonomous path classifier.

The local endpoint is the sum of UMAT-internal Newton iterations accumulated for every call. Global Newton iterations and automatic cutbacks are parsed from the Abaqus analysis summary. These diagnostic predictor jobs wrote per-state logs, so their CPU and wall time jointly reflect model inference, diagnostic I/O and solver changes. They are analysed as local Newton evidence and as non-silent total-cost diagnostics, never as a measurement of pure neural-network compute. With one calibration RVE per path, paired changes are descriptive; no RVE-population interval or power claim is constructed.

### 5.5 Counterbalanced silent timing of the actual W16 expert

Cost attribution requires the same model in the solver-work and timing comparisons. An earlier timing record stored with W16 loaded the W9 distilled GRU32 cache model; its counter was 3,846,334 local iterations. It is retained as historical evidence but excluded from W16 expert timing. The matched W19 experiment loaded the exported validation-best W16 tension assets, seed 20261224, and verified the candidate through its local-work counter and final solution.

Four pairs were run serially on `PC-RVE-CALIBRATION-A-001` tension with `cpus=1`. Pair order was counterbalanced as on/off, off/on, on/off and off/on. An `on` job recreated the production-safe indexed source from frozen text, loaded the W16 asset and ran in silent hybrid mode without a per-state CSV; an `off` job used the same input with the precompiled predictor-off baseline. Compilation occurred before Abaqus analysis and is excluded from the Abaqus-reported analysis CPU and wall time; process wall time including compilation is retained separately. Reported CPU and wall time have one-second resolution.

The W16 on identity check required the fixed counter to reproduce the 4,184,317 local iterations of the non-silent W16 tension hybrid, distinct from the W9 historical counter, and required terminal stress to agree with the original capture within $10^{-5}$ MPa. The measured `on - off` difference is the complete silent implementation's descriptive net total difference. It can include neural evaluation, feature construction, cache logic, fixed counters, state management and changed solver effort; it is not a pure decomposition of matrix-compute time. No new final RVE and no external pre-registration are introduced by this timing analysis.

## 6. Results

### 6.1 Better stress prediction can increase Newton work

Figure 1 shows the six-path online-consistent recurrent diagnostic. On every path, v3 stress-increment RMSE is below persistence: 0.714–6.038 MPa versus 1.494–13.079 MPa. Nevertheless, all six paths require more local iterations under unconditional use. The totals increase from 71,833 to 74,416 (+3.596%). Tension, compression, symmetric cycling, shear and rate change worsen by 10.76%, 2.25%, 3.44%, 2.72% and 7.31%, respectively, while the variable-amplitude path is nearly unchanged (+0.26%). A cheaper 120-epoch version also worsens the total by 2.756%, so the decoupling is not specific to one training budget.

![Accuracy is not iteration benefit](boundary_figures/fig1_accuracy_is_not_iteration_benefit.png)

*Figure 1. Online stress accuracy and local Newton work for the recurrent warm start. Lower prediction error does not imply a shorter solver trajectory.*

The independent dense cohort strengthens this boundary. Across 24 trajectories from four other orientations, the primary seed increases local iterations from 283,665 to 302,510: +18,845 or +6.643%, with trajectory-bootstrap 95% CI +13,224 to +24,779. Twenty-one trajectories worsen and three improve. All five symmetric seeds increase aggregate iterations, with mean change +15,228 ± 3,746 (+5.37% ± 1.32%). All five asymmetric controls also worsen, with mean +35,627 ± 3,167 (+12.56% ± 1.12%). Symmetry reduces the relative harm by 20,400 iterations on average across paired seeds but does not create net utility.

| Setting | Stress prediction | Local-iteration outcome | Interpretation |
|---|---:|---:|---|
| v3 seed 24, six-path diagnostic | increment RMSE 0.714–6.038 MPa vs 1.494–13.079 MPa for persistence | 71,833 → 74,416, +3.596% | more accurate, more iterations on every path |
| v3 120-epoch control | validation RMSE 3.605 MPa | +2.756% | not a single-budget accident |
| independent dense, seed 24 | all 24 trajectories more accurate than persistence | +18,845, +6.643%; 95% CI +13,224 to +24,779 | boundary reproduced on held-out orientations |
| independent dense, five symmetric seeds | validation RMSE 3.425 ± 0.152 MPa | +15,228 ± 3,746, +5.37% ± 1.32% | every seed worsens |
| independent dense, five asymmetric seeds | validation RMSE 4.275 ± 0.147 MPa | +35,627 ± 3,167, +12.56% ± 1.12% | symmetry mitigates harm but does not change the sign |

*Table 1. Recurrent prediction accuracy and solver work.*

### 6.2 A live gain gate recovers conditional value but does not skip recurrent inference

Direction change was the informative signal among the cheap pre-GRU features. On the counterfactual development labels, a depth-3 tree retained 910 of 31,200 states in leave-one-orientation-out prediction and saved 4,854 local iterations, with 571 beneficial, 196 harmful and 143 unchanged activated states. Distillation to the live cosine rule $c_t\le0.99$ accepted 878 states in the in-sample rule evaluation. The externally meaningful check is the six-path OR008 cohort.

On those six live paths the shallow tree predicted 315 accepted states and saved 1,249 iterations offline. The deployed single-cosine rule accepted 268 of 7,800 states (3.44%), reducing local iterations from 71,833 to 70,823: −1,010 or −1.406%. Of the accepted writes, 164 lowered local work, 46 increased it and 58 left it unchanged. Every online acceptance was also an offline acceptance; 27 offline acceptances were lost near the threshold, and none were gained. The mean absolute cosine difference was $7.44\times10^{-4}$, separating actual solver behaviour from optimistic offline reconstruction.

This result establishes a conditional local effect of direction-aware gating relative to persistence, while also showing why the gate cannot be interpreted as skipped inference. The GRU still processes every accepted state.

### 6.3 Automatic-grid savings require accepted-state alignment

In the automatic-increment development studies, raw totals were initially much larger. Applying the gate at requested N = 40 and N = 60 produced apparent savings of 7,344 and 6,753 local iterations. In each cohort, however, three variable-amplitude trajectories accepted different increment grids. Restricting the comparison to the 21 trajectories with exact key alignment reduced the effects to −1,898 (−1.903%; 95% CI −4,836 to +324) at N = 40 and −3,112 (−2.600%; 95% CI −6,611 to −966) at N = 60. Only the N = 60 aligned conditional effect survives interval uncertainty, and its magnitude is substantially smaller than the raw total. The corresponding unconditional aligned subsets remain harmful.

For requested constant grids, N = 72 gave one gate-specific failure and one trajectory rescued only by the gate. The subsequent N = 96 development comparison completed 23 aligned pairs and saved 5,638 local iterations (−2.987%; 95% CI −9,993 to −2,154), with 18 trajectories improved, one worsened and four unchanged. This development result motivated, but was not included in, the first frozen boundary evaluation.

### 6.4 First frozen boundary evaluation: neural and classical local gains are comparable

All eight Stage I methods completed the same 20 of 24 trajectories. The four failures were the entire variable-amplitude family on the four held-out orientations. FV1_0891 and FV1_0894 failed at the first increment; FV1_0892 and FV1_0893 failed at increments 49 and 71 after negative-eigenvalue attempts. No intervention rescued a failed baseline. The paired analysis therefore contains 20 trajectories and 15,360 state pairs. Across all attempts, the completion rate is 20/24 = 83.3%, with Wilson 95% interval for failure risk 6.7%–35.9%.

Figure 2 and Table 2 give the primary local-iteration results. Persistence requires 154,772 local iterations on the paired completions.

| Method | Completed / paired | Local iterations | Change vs persistence | Relative | Trajectory-bootstrap 95% CI | Improved / worsened / equal |
|---|---:|---:|---:|---:|---:|---:|
| Full-step extrapolation, $\beta=1.0$ | 20 / 20 | 154,131 | −641 | −0.414% | −9,620 to +10,429 | 15 / 5 / 0 |
| Damped extrapolation, $\beta=0.5$ | 20 / 20 | 149,412 | −5,360 | −3.463% | −8,543 to −1,803 | 17 / 3 / 0 |
| Cosine-gated GRU, seed 20261224 | 20 / 20 | 151,302 | −3,470 | −2.242% | −6,567 to −1,185 | 15 / 1 / 4 |
| Cosine-gated GRU, seed 20261225 | 20 / 20 | 151,896 | −2,876 | −1.858% | −6,974 to −72 | 14 / 2 / 4 |
| Cosine-gated GRU, seed 20261226 | 20 / 20 | 150,568 | −4,204 | −2.716% | −8,762 to −1,320 | 15 / 1 / 4 |
| Cosine-gated GRU, seed 20261227 | 20 / 20 | 151,149 | −3,623 | −2.341% | −6,923 to −1,268 | 15 / 1 / 4 |
| Cosine-gated GRU, seed 20261228 | 20 / 20 | 150,719 | −4,053 | −2.619% | −8,103 to −1,252 | 15 / 1 / 4 |

*Table 2. Stage I local Newton work on the first internally frozen fixed-N = 96 cohort. Negative changes favour the intervention.*

![First boundary confirmation](boundary_figures/fig2_confirmatory_iteration_effects.png)

*Figure 2. Paired local-iteration effects in the first frozen boundary cohort. The neural gate has conditional benefit relative to persistence; the damped classical extrapolator has a lower aggregate point estimate.*

Three findings follow directly. First, conditional local gains are supported within this cohort: every neural seed and the damped extrapolator have trajectory-bootstrap intervals below zero relative to persistence. Second, the full-step extrapolator is unstable in the tail; omitting one trajectory can change its aggregate total from negative to positive. Third, damping matters. The half-step rule improves 17 of 20 trajectories and has an orientation-cluster bootstrap interval of −10,528 to −212; omitting any single trajectory leaves totals between −6,344 and −4,270.

The five neural seeds save 2,876–4,204 iterations, with mean saving 3,645.2 ± 524.7 (−2.36% ± 0.34%). All five intervals are below zero relative to persistence. The damped predictor saves 5,360 iterations and therefore has a lower aggregate point estimate than every neural seed. For each seed, the ordering is identical across trajectories: the neural gate is better on 5 of 20 trajectories and worse on 15. Its five advantages occur on two symmetric-cycle, two rate and one tension histories; damping is better on all four shear histories, where the live neural write rule never activates.

This descriptive ordering is not statistically resolved. The five paired contrasts of gated GRU minus damped extrapolation are +1,890, +2,484, +1,156, +1,737 and +1,307 iterations, all positive but with every trajectory-bootstrap and orientation-cluster interval spanning zero. The evidence therefore supports comparable local gains and a lower classical point estimate, not neural or classical superiority.

Tail and heterogeneity reinforce the boundary. The damped predictor is evaluated at every state and produces 3,930 net-beneficial, 689 harmful and 10,741 zero-change state updates. Each neural seed activates only 458 of 15,360 states (2.982%), with 321–357 beneficial, 81–108 harmful and the remainder unchanged; rejected states can still experience small downstream iteration changes. The damping total is negative in all five completed loading families, but orientation OR046 has a positive total (+455), while OR042, OR060 and OR063 have negative totals. The aggregate result is therefore an average over heterogeneous trajectories and orientations.

### 6.5 Local savings do not yet propagate to resolved wall-time acceleration

Figure 3 and Table 3 compare the two favourable-case timing audits from Stage I with the cohort-level Stage II timing result discussed below. For the neural development case FV1_0890, local iterations fall by 10.62%, but process wall time changes by only −0.431% and is not distinguishable from zero; Abaqus-reported CPU increases by 3.98% (paired $p=0.006$). The complete GRU recurrence at every state is the main explanation.

The confirmatory damping case FV1_0861 has a local reduction of 9.80% under $\beta=0.5$. Across eight alternating pairs, process wall time is unchanged: 14.474 ± 0.100 s for persistence versus 14.521 ± 0.121 s for damping (+0.330%; Welch $p=0.405$; paired $p=0.425$). OS-sampled CPU decreases from 3.947 ± 0.086 to 3.863 ± 0.123 s (−2.128%; Welch $p=0.139$; paired $p=0.0219$), and Abaqus-reported CPU changes from 2.188 ± 0.083 to 2.125 ± 0.089 s (−2.857%; Welch $p=0.169$; paired $p=0.217$). The CPU point estimates point in the expected direction but are inconsistent across timing methods and significance tests. The classical module adds negligible arithmetic, so the residual difference is dominated by the surrounding solver, I/O and timing noise. Neither favourable case establishes practical speedup on the one-element benchmark.

| Case or cohort | Endpoint | Local iterations | Process wall time | OS-sampled CPU | Abaqus-reported CPU |
|---|---|---:|---:|---:|---:|
| Stage I neural gate, development FV1_0890, N = 96 | 8 alternating pairs | −10.621% | −0.431% ($p=0.353$) | +1.857% | +3.977% (paired $p=0.0062$) |
| Stage I damped extrapolation, confirm FV1_0861, N = 96 | 8 alternating pairs | −9.802% | +0.330% (Welch $p=0.405$) | −2.128% (Welch $p=0.139$; paired $p=0.0219$) | −2.857% (Welch $p=0.169$; paired $p=0.217$) |
| Stage II sparse residual vs step-scaled base | 21 paired trajectories | −0.318% | −0.223%, 95% CI −0.603% to +0.181% | not measured | −1.219%, 95% CI −4.116% to +1.574% |

*Table 3. Propagation from local iteration work to implementation cost. Positive percentages indicate greater cost. The two Stage I cases are selected favourable examples and the Stage II result is the complete paired cohort.*

![Local savings and end-to-end cost](boundary_figures/fig3_local_savings_and_end_to_end_cost.png)

*Figure 3. Local-iteration savings are much larger than the observed end-to-end timing changes. Local Newton work alone is therefore insufficient to claim acceleration.*

### 6.6 Development of the compute-skipping residual

Offline, the residual reduces stress error strongly. Its validation component RMSE at the broad event threshold is 15.405 MPa versus 35.770 MPa for the base candidate, a 56.93% reduction; vector-norm RMSE falls from 87.62 to 37.74 MPa. The correction is not uniformly better: 37.60% of validation events have a larger vector error after correction. Large error reductions at rare reversals dominate aggregate RMSE and can conceal harmful ordinary corrections, which is why solver outcome, rather than stress error, selects the execution gate.

On the 20 development trajectories repurposed from the Stage I confirmation, persistence requires 154,772 iterations. Table 4 compares the classical candidates.

| Classical rule | Local iterations | Change vs persistence |
|---|---:|---:|
| Persistence | 154,772 | — |
| Fixed $\beta=0.25$ | 148,049 | −6,723 (−4.344%) |
| Fixed $\beta=0.50$ | 149,412 | −5,360 (−3.463%) |
| Fixed $\beta=0.75$ | 152,666 | −2,106 (−1.361%) |
| Fixed $\beta=1.00$ | 154,131 | −641 (−0.414%) |
| $\beta=0.5\max(c_t,0)^4$ | 148,284 | −6,488 (−4.192%) |
| Selected step-scaled base | 147,004 | −7,768 (−5.019%) |

*Table 4. Classical warm-start development on the 20 common completions of the first boundary cohort. This cohort is not used for the final unbiased estimate.*

The original full-step extrapolator is weak and tail-sensitive; fixed $\beta=0.50$ is better, while fixed $\beta=0.25$ is stronger still. The selected step-scaled rule reaches the lowest classical total by using moderate damping at small increments and stronger damping at large increments. It is retained as the base because a residual trained against a weaker reference would overstate the incremental value of learning.

Table 5 reports residual policies relative to this selected base.

| Residual policy | $\alpha$ | Local iterations | Change vs selected base | Improved / worsened / unchanged trajectories |
|---|---:|---:|---:|---:|
| Broad event, $c_t\le0.99$ | 0.25 | 146,409 | −595 (−0.405%) | 5 / 5 / 10 |
| Broad event, $c_t\le0.99$ | 0.50 | 145,504 | −1,500 (−1.020%) | 6 / 7 / 7 |
| Broad event, $c_t\le0.99$ | 0.75 | 145,625 | −1,379 (−0.938%) | 7 / 6 / 7 |
| Broad event, $c_t\le0.99$ | 1.00 | 146,232 | −772 (−0.525%) | 6 / 7 / 7 |
| Selected risk gate, $c_t\le0.90$ | 0.75 | 145,482 | −1,522 (−1.035%) | 4 / 0 / 16 |

*Table 5. Residual development relative to the 147,004-iteration step-scaled classical base. All outcomes are development-selection results.*

Figure 4 summarizes development selection. At the broad event threshold, every residual scale reduces aggregate local work but trajectory counts reveal heterogeneous effects. At the selected risk gate, 172 network calls on the development cohort produce 168 locally favourable, three harmful and one unchanged outcomes; no development trajectory worsens in total. These selection results are optimistic by construction and motivate the separate final cohort.

![Sparse residual development selection](sparse_residual_figures/fig1_development_selection.png)

*Figure 4. Development-stage selection of the classical base and residual utility gate. The selected step-scaled base and deep-reversal risk gate are frozen before Stage II final evaluation.*

### 6.7 Final sparse-residual evaluation: strong classical initialization explains most of the observed saving

The six final methods do not have identical completion sets. Persistence, the step-scaled base and the sparse method complete 21 of 24 trajectories and fail on FV1_0895, FV1_0896 and FV1_0897. Fixed $\beta=0.50$ and both recurrent configurations complete FV1_0895 but still fail on FV1_0896 and FV1_0897. The sparse intervention does not rescue the additional trajectory failed by persistence. The sparse/base failure rate is 3/24 = 12.5%, with Wilson 95% interval 4.3%–31.0%.

Table 6 reports all six methods on the 21 common completions.

| Method | Local iterations | Change vs persistence | Relative change | Bootstrap 95% CI vs persistence |
|---|---:|---:|---:|---:|
| Persistence | 159,791 | — | — | — |
| Fixed $\beta=0.50$ | 152,664 | −7,127 | −4.460% | −10,785 to −4,090 |
| Step-scaled classical base | 152,197 | −7,594 | −4.752% | −11,107 to −4,552 |
| GRU, every state | 173,514 | +13,723 | +8.588% | +8,716 to +18,407 |
| Gated GRU, $c_t\le0.99$, full recurrence | 156,746 | −3,045 | −1.906% | −5,522 to −1,175 |
| Step-scaled base + sparse residual, $c_t\le0.90$, $\alpha=0.75$ | 151,713 | −8,078 | −5.055% | −12,256 to −4,618 |

*Table 6. Stage II local Newton work on the 21 trajectories completed by all six methods in the new internally frozen cohort.*

![Final sparse-residual local iterations](sparse_residual_figures/fig2_final_local_iterations.png)

*Figure 5. Final Stage II local-iteration effects. Panel A compares each method with persistence; panel B reports complete sparse-minus-comparator contrasts, with negative values favouring the sparse method.*

The unconditional recurrent network increases aggregate local work by 8.59% despite its stress-prediction accuracy. The original cosine-gated version avoids most harmful writes and saves 1.906% relative to persistence, but uses 4,549 more iterations than the step-scaled classical base (trajectory-bootstrap 95% CI +2,592 to +6,693). The proposed sparse complete method has the lowest aggregate total and saves 8,078 iterations relative to persistence.

The decisive direct contrast is against the strong classical base. The sparse method uses 484 fewer local iterations, a relative change of only −0.318%; the trajectory-bootstrap 95% interval is −1,419 to +342. Four trajectories improve, three worsen and 14 are unchanged. A four-orientation cluster bootstrap is entirely below zero (−958 to −120), but four clusters are insufficient to replace trajectory-level uncertainty. The incremental benefit of the learned residual over its own classical base therefore remains unresolved.

Relative to the gated recurrent comparator, the sparse complete method uses 5,033 fewer iterations (95% CI −7,542 to −2,805; lower on 18 of 21 trajectories). Relative to unconditional recurrence it uses 21,801 fewer (95% CI −25,709 to −17,709; lower on 21 of 21). These direct contrasts favour the complete sparse configuration over the tested recurrent implementations. They do not isolate the residual network: the classical base, residual architecture and event threshold all change. Quantitatively, the classical base alone uses 4,549 fewer iterations than the gated recurrent method, whereas the residual adds 484 beyond that base. The contrast with the recurrent comparator is therefore resolved, while the specific value of learning over strong classical initialization is not.

Table 7 makes this arithmetic attribution explicit. The shares are ratios of paired point-estimate differences arranged as a telescoping sequence; they are not causal variance components or independently identified effects.

| Attribution question | First difference | Second difference | Interpretation |
|---|---:|---:|---|
| Sparse method versus persistence: where do the 8,078 saved iterations come from? | Classical base: saves 7,594, or **94.0%** of the total | Sparse residual over the base: saves 484, or **6.0%** of the total; 95% CI for the incremental difference −1,419 to +342 | Almost all local saving relative to persistence is already obtained without learning; the learned increment is unresolved. |
| Sparse method versus gated recurrence: where do the 5,033 fewer iterations come from? | Classical base relative to gated recurrence: 4,549 fewer, or **90.4%** of the gap | Sparse residual over the base: 484 fewer, or **9.6%** of the gap; 95% CI −1,419 to +342 | Replacing the recurrent configuration by the complete classical-base method explains most of the apparent sparse advantage; the specific residual increment remains unresolved. |

*Table 7. Point-estimate attribution of the final-cohort differences. Positive saving denotes fewer local iterations. The two rows decompose different complete-method contrasts and share the same 484-iteration residual step.*

### 6.8 Event activation, tail behaviour and compute placement

The final common set contains 16,128 accepted integration-point states. The sparse predictor writes a residual at exactly 160 states, or 0.992%. Of these activations, 128 lower local iterations, 20 increase them and 12 leave them unchanged. Favourable activity is concentrated in four symmetric-cycle trajectories. One variable-amplitude trajectory activates the predictor 64 times and adds 231 iterations; this trajectory turns a larger apparent gain into the modest net estimate. No tension, compression, shear or rate-variation trajectory activates the predictor at $c_t\le0.90$.

Activation outcomes also deteriorate from development to the second internally frozen cohort. Table 8 reports the selected risk gate in both cohorts. Development estimates are selection-optimistic by construction, but their contrast with the later cohort quantifies how much the favourable activation profile shrinks on new orientations.

| Cohort | Network calls | Favourable / harmful / unchanged calls | Favourable share | Trajectory-level net change vs selected base |
|---|---:|---:|---:|---:|
| Development selection, 20 trajectories | 172 | 168 / 3 / 1 | 97.7% | −1,522 (−1.035%) |
| Internally frozen final cohort, 21 common completions | 160 | 128 / 20 / 12 | 80.0% | −484 (−0.318%) |

*Table 8. Calibration drift of the selected deep-reversal gate. Percentages and iterations are descriptive; the final trajectory-level interval crosses zero. The net trajectory change includes downstream Newton effects and is not obtained by summing the call outcomes.*

![Attribution of local savings and calibration drift of the sparse gate](integrated_figures/fig6_attribution_and_gate_calibration.png)

*Figure 6. Data-derived synthesis of the two attribution questions. (a) The paired point-estimate differences are written as two consecutive steps: the classical-base stage and the additional residual stage. The residual stage contributes 484 iterations to both decompositions and has a trajectory-bootstrap interval crossing zero. These are arithmetic shares, not a causal variance decomposition. (b) Outcomes of selected-gate calls in development and the second internally frozen cohort. The favourable share decreases from 97.7% to 80.0%, while harmful calls increase from 3/172 to 20/160. Development outcomes are selection-optimistic; the trajectory-level net changes are descriptive.*

Ten non-activated states show small iteration differences between independently run base and sparse jobs, with total difference zero. Two trajectories with no activations differ by +2 and +1 iterations, respectively, indicating a small amount of solver-run stochasticity. A post-hoc paired-state oracle that could choose the better observed branch at every one of the 16,128 states would change the total by −869 rather than the deployed −484, leaving 385 iterations of local headroom. This uses realized outcomes and ignores feedback through later Newton states; it is a diagnostic of imperfect selection, not an executable policy.

The activation counts and component timers establish that the Fortran implementation skips neural computation when the gate is closed. Across the 21 paired profiling runs, coarse system-clock accumulation records approximately 12 ms in the gate/base path and 2 ms in residual-feature construction. Network forward evaluation and output rotation each sum to zero after 1 ms rounding. The timers therefore establish millisecond-scale or smaller aggregate learned overhead over the cohort, in contrast with recurrent inference at every state. They do not establish a statistically resolved wall-time improvement.

Across the 21 paired timing runs, process wall time is 14.320 s for the base and 14.288 s for the sparse method, a paired mean change of −0.0323 s (−0.223%; bootstrap 95% CI −0.603% to +0.181%). Abaqus-reported CPU is 1.948 s for the base and 1.919 s for the sparse method, a change of −0.0286 s (−1.219%; 95% CI −4.116% to +1.574%). Fourteen wall-time pairs are lower under the sparse method and seven higher; CPU pairs comprise 10 lower, eight higher and three equal after rounding. Both intervals include zero. Together with the selected favourable-case audits in Table 3, the evidence supports controlled inference cost and local work changes, but not practical speedup over the strong classical base.

### 6.9 Path specialization recovers accuracy that unified students lose

The polycrystal development sequence produced a clear model-selection result before any calibration Newton claim was made. Table 9 reports validation component RMSE on the single validation RVE. The W13 unified hard-target student improved dramatically over zero-increment persistence on the non-proportional path but was substantially worse than the inherited single-element ensemble on tension, compression and shear. W14 balanced the loss and reduced every path relative to W13, yet the ordinary paths still trailed the inherited model. Only the W16 path-specific GRU32 experts beat the inherited ensemble on all three ordinary paths.

| Method | Tension | Compression | Shear | Non-proportional |
|---|---:|---:|---:|---:|
| Persistence (zero increment) | 4.823 | 4.826 | 3.533 | 100.111 |
| Inherited single-element GRU64 ensemble | 1.647 | 1.667 | 1.396 | 69.104 |
| W13 unified hard-target GRU32 ensemble | 3.556 | 3.500 | 3.295 | 6.937 |
| W14 unified distilled GRU32 ensemble | 2.768 | 2.779 | 2.196 | 6.390 |
| W16 ordinary path experts, five-seed mean ± SD | 1.527 ± 0.072 | 1.554 ± 0.034 | 1.273 ± 0.033 | 7.268 ± 0.078 (W14) |
| Deployed five-member ensemble | **1.435** | **1.465** | **1.184** | **6.390** (W14) |

*Table 9. Validation component RMSE in MPa on the named validation RVE. Ordinary W16 entries use path-specific experts; non-proportional entries use the W14 safe expert because no W16 expert was trained for that path. The deployed ensemble column is descriptive and the online model is the validation-selected single seed.*

The practical improvement is modest but consistent across seeds. For tension, the five W16 seeds span 1.424–1.585 MPa and the ensemble reaches 1.435 MPa; compression spans 1.501–1.593 MPa with a 1.465 MPa ensemble; shear spans 1.241–1.324 MPa with a 1.184 MPa ensemble. Relative to persistence, the ensembles reduce component RMSE by 70.2%, 69.6% and 66.5% on the three ordinary paths. Relative to the inherited single-element ensemble, the reductions are 12.9%, 12.1% and 15.2%. The non-proportional path remains intrinsically harder: W14 improves its RMSE from 69.104 MPa for the inherited ensemble to 6.390 MPa, but the ensemble still has a 66.8 MPa maximum component error. For the ordinary W16 ensembles, maximum component errors remain 20.8–21.8 MPa. Improved aggregate RMSE therefore does not establish uniformly safe pointwise prediction.

The seed dispersion also has a restricted meaning. Five seeds trained on the same two training RVEs and selected on the same validation RVE measure optimisation sensitivity under one data configuration. They do not estimate between-RVE or between-material generalisation. The large W14 non-proportional tail and the ordinary-path pointwise errors motivate gating and damping rather than replacing the constitutive solve with the network.

![Validation accuracy by polycrystal loading path](../results/polycrystal_closure/figures/fig1_validation_accuracy.png)

*Figure 7. Polycrystal validation accuracy by path. W13 denotes the unified hard-target student and W14 the path-balanced distilled student. Solid green bars are W16 ordinary-path experts; the hatched non-proportional bar is the W14 safe expert used as the fallback, not a W16 result.*

### 6.10 Real calibration Newton work improves without a global iteration change

The W16 and W14 candidates were evaluated in real Abaqus `record` and `hybrid` pairs on the four paths of the calibration RVE. `Record` runs the same predictor and diagnostic output but does not replace the predictor-off initial stress; its local-work counter therefore provides the matched cold-path counterfactual. Table 10 reports the paired results.

| Path | Deployed predictor | Record local work | Hybrid local work | Local change | Global iterations off / record / hybrid | Cutbacks |
|---|---|---:|---:|---:|---:|---:|
| Tension | W16 GRU32, seed 20261224 | 4,646,879 | 4,184,317 | **−9.95%** | 42 / 42 / 42 | 1 |
| Compression | W16 GRU32, seed 20261228 | 4,654,561 | 4,191,290 | **−9.95%** | 42 / 42 / 42 | 1 |
| Shear | W16 GRU32, seed 20261225 | 3,779,288 | 3,511,099 | **−7.10%** | 35 / 35 / 35 | 1 |
| Non-proportional | W14 five-GRU ensemble, $\alpha=0.25$, slip gate | 10,235,377 | 10,146,098 | **−0.87%** | 83 / 83 / 83 | 1 |

*Table 10. Real calibration Newton work for the deployed W16/W14 conditional predictor. Local work is the UMAT-internal Newton-iteration sum. Record and hybrid runs are paired by accepted state; the predictor-off runs have identical global iteration and cutback summaries.*

All eight paired jobs completed the required 25 ordinary or 45 non-proportional increments without error. Every run, including predictor-off, had one automatic cutback. The terminal stress of hybrid agreed with the original accepted capture to $3.8\times10^{-6}$–$1.53\times10^{-5}$ MPa, below the pre-specified $10^{-4}$ MPa check. Thus conditional use changed the inner solution trajectory without changing the converged constitutive state beyond tolerance. It did not reduce global equilibrium iterations or automatic cutbacks.

The path-specific result is larger than the earlier single-model polycrystal probe, where inherited models produced inner-work reductions of only about 1.4–2.5% on ordinary paths. W16 obtains −7.10% to −9.95%, and the conditional non-proportional fallback moves from a small worsening to −0.87%. This is the clearest positive Stage III result: after appropriate data, model and safety design, learned initialization can change the constitutive Newton path inside a three-dimensional polycrystal solve.

![Calibration inner Newton work reduction](../results/polycrystal_closure/figures/fig2_inner_newton_reduction.png)

*Figure 8. Percentage reduction in inner Newton work for the four real calibration paths. Positive bars denote lower hybrid work; global iterations are unchanged for every path. Each bar is one paired measurement on the calibration RVE, and the non-proportional entry uses the W14 safe fallback.*

This local result cannot be read as broad validation. All four paths share one calibration RVE, validation consists of one RVE per path, and the two earlier final-role RVEs are not unused confirmatory replicates. The calibration outcomes justify a boundary statement about these named simulations and motivate external replication; they do not supply a population confidence interval for the mean polycrystal response.

### 6.11 Matched silent timing separates local utility from complete implementation cost

The non-silent diagnostic runs expose an important cost-accounting distinction. Table 11 reports Abaqus analysis CPU and reported wall time for predictor-off, record and hybrid jobs. The W16 predictor jobs wrote per-state diagnostic CSV data, so their excess over predictor-off includes inference, feature and state work, diagnostic I/O and any change in solver effort. It is a total non-silent difference, not a decomposition that assigns every excess second to the GRU.

| Path | Off CPU / wall (s) | Record CPU / wall (s) | Hybrid CPU / wall (s) | Hybrid − off CPU / wall (s) |
|---|---:|---:|---:|---:|
| Tension | 26 / 31 | 34 / 38 | 33 / 37 | +7 / +6 |
| Compression | 26 / 30 | 34 / 38 | 33 / 37 | +7 / +7 |
| Shear | 22 / 25 | 31 / 34 | 30 / 33 | +8 / +8 |
| Non-proportional | 50 / 59 | 80 / 88 | 64 / 72 | +14 / +13 |

*Table 11. Non-silent calibration cost diagnostics at one-second Abaqus report resolution. Predictor jobs include per-state diagnostic output. Differences are descriptive measurements on one calibration RVE; they are not pure inference times or population estimates.*

All four hybrid totals exceed predictor-off: +7 s CPU for tension and compression, +8 s for shear and +14 s for the gated non-proportional ensemble. Within the ordinary non-silent pairs, record-to-hybrid differences are only about one second in the opposite direction. The much lower non-proportional hybrid total relative to record reflects both the pre-inference gate and the different prediction mode, so it also cannot be treated as a pure local-Newton saving.

![Non-silent W16 calibration CPU cost](../results/polycrystal_closure/figures/fig3_cpu_cost_decomposition.png)

*Figure 9. Abaqus-reported CPU for predictor-off, record and hybrid calibration runs. Record and hybrid predictor jobs include diagnostic output; the title and legend retain that scope. These differences cannot be interpreted as pure neural-network compute time.*

The W19 experiment removes per-state logging and measures the exact validation-best W16 tension expert. Four independent reconstructions of the production-safe source, each loaded with the exported seed-20261224 asset, produced the same fixed counters: 345,600 accepted states, 4,184,317 accepted-state local work, 552,960 cache hits, 345,600 misses and 898,560 total predictor calls. The local-work count exactly reproduces the W16 non-silent tension hybrid in Table 10. The earlier W9 cache model in the historical timing record produced 3,846,334 local work and is therefore not the same candidate. All four W19 on runs also completed 25 increments with one cutback and 42 global iterations, and their final stress differed from the original capture by $3.8147\times10^{-6}$ MPa.

Table 12 gives the four counterbalanced timing pairs. The order alternates between predictor-on first and predictor-off first, which balances potential first-position drift across the experiment.

| Pair | Order | W16 expert on CPU / wall (s) | Predictor off CPU / wall (s) | Paired difference CPU / wall (s) |
|---:|---|---:|---:|---:|
| 1 | On → off | 27 / 31 | 25 / 30 | +2 / +1 |
| 2 | Off → on | 26 / 30 | 25 / 29 | +1 / +1 |
| 3 | On → off | 27 / 31 | 25 / 29 | +2 / +2 |
| 4 | Off → on | 26 / 30 | 25 / 29 | +1 / +1 |
| Mean |  | **26.50 / 30.50** | **25.00 / 29.25** | **+1.50 / +1.25** |

*Table 12. W19 matched silent timing of the actual W16 tension expert on one calibration RVE, serial `cpus=1`. Compilation is excluded from Abaqus-reported analysis CPU and wall time. All four on runs pass the candidate identity and terminal-solution checks.*

![Matched silent timing of the actual W16 tension expert](../results/polycrystal_closure/figures/fig4_alternating_timing.png)

*Figure 10. Four counterbalanced silent pairs for the exact W16 tension expert and predictor-off. The actual expert remains higher in reported CPU and wall time in every pair; the counter identity and solution checks connect the timing to the same model used in Table 10.*

The descriptive mean complete-implementation difference is +1.50 s CPU and +1.25 s wall time. All four paired differences are positive. This is much smaller than the +7 s non-silent hybrid excess for tension, showing that diagnostic output and mode differences account for an important part of the latter. It is still not a decomposition of pure neural-network cost: the silent on job includes feature construction, the compact GRU, cache logic, fixed counters, state management and any feedback on solver work. With one RVE, one loading path, serial execution and one-second report resolution, these repeats establish direction and candidate identity for this experiment, not a general timing distribution. Compression, shear and the non-proportional fallback have no equally matched silent timing result.

The combined Stage III evidence is therefore asymmetric and useful. Path-specific and conditional predictors substantially improve prediction and inner Newton work on the calibration paths, but the actual silent expert remains slower in total CPU and reported wall time on the single path for which matched timing exists. There is neither a global-iteration gain nor a demonstrated end-to-end engineering gain.

## 7. Discussion

### 7.1 What the three stages establish together

Stage I establishes that a recurrent predictor can be stress-accurate, online-consistent and symmetry-correct while still increasing total local Newton work. It also shows that a learned gate can convert reversal sensitivity into conditional local benefit relative to persistence. The gate is not sufficient for a method claim because a simple damped extrapolator matches or descriptively exceeds its aggregate performance, and because the recurrent network continues to pay its inference cost even when the gate rejects a write.

Stage II changes both the initialization and the placement of learned computation. A strong classical extrapolator supplies most of the local gain. A small stateless residual then corrects that base only at deep reversals, and the production Fortran path executes no network outside those events. The resulting complete method has the lowest observed local total in the new cohort and a resolved local-work advantage over the tested recurrent implementations. Yet the direct contrast with the classical base is small and unresolved. This prevents attributing the observed improvement to the neural residual with the confidence that a method-acceleration paper would require.

The development-to-confirmation change sharpens this interpretation. The favourable share of selected-gate calls falls from 97.7% to 80.0%, while the trajectory-level saving shrinks from 1,522 iterations over the development cohort to 484 over the larger final cohort. These are descriptive selection and confirmation results rather than a same-cohort causal contrast, but they show why utility gates selected on a small development set require fresh-orientation evaluation and why development activation precision should not be reported as expected deployment performance.

Stage III changes the spatial and modelling problem. A recurrent model trained on an isolated homogeneous element does not transfer without a distribution audit, and one unified compact student sacrifices the ordinary loading paths while fitting the large non-proportional increments. Path-specific train-only scaling, compact recurrent experts and conditional safety logic repair much of that accuracy loss. The same changes increase the fraction of inner Newton work removed in real polycrystal solves from the small ordinary-path effects of early pilots to 7–10% on tension, compression and shear, with a smaller favourable effect on the non-proportional fallback. This is evidence that solver utility can improve when model allocation follows the structure of the physical loading problem.

The polycrystal cost result prevents that positive local result from becoming an acceleration claim. Global equilibrium iterations and cutbacks remain unchanged, non-silent totals include diagnostic output, and the actual W16 tension expert still costs more reported CPU and wall time than predictor-off in every matched silent pair. W19 also demonstrates why candidate identity belongs in a benchmark: a plausible-looking timing file pointed to a prior model, while its replacement verifies the deployed expert through an exact local-work counter and terminal solution. Across all three stages, the robust unit of evidence is therefore a complete, matched method implementation evaluated on the same problem, not a low stress error or an isolated component timer.

### 7.2 Why prediction accuracy is the wrong sole endpoint

An initial stress acts through the subsequent nonlinear solve. It can lie close to the converged stress in a global norm and still alter the Newton path because the local tangent, active slip systems, hardening history and trial-state evolution determine convergence. Conversely, a larger stress-space correction at a sharp reversal can remove repeated local solves. Prediction RMSE and vector-norm error are therefore diagnostics of the predictor, not direct measurements of solver work. The dense recurrent results supply a controlled counterexample in both directions: a lower-error prediction can worsen the iteration path, while a learned gate can select a subset where a particular correction helps even though aggregate error does not characterize utility. Stage III makes the point quantitative at RVE scale: the W16 experts reduce component RMSE by roughly 12–15% relative to their inherited single-element ensemble and reduce calibration inner work by roughly three to four times the corresponding early single-model percentage. Conversely, the non-proportional W14 ensemble is far more accurate than the inherited model yet needs damping and a pre-inference gate to convert its prediction into even a small positive local effect.

The solver-specific interpretation also explains the apparently conflicting literature. HMD-CPFE [Wang et al., 2027] and the thesis of Romberg [2026] operate with different baselines, increments, materials and implementations. Persistence can be far from the local solution at very large increments, whereas it is often already inside a good basin at dense increments. The present results do not invalidate positive hybrid work. They delimit a regime in which a strong previous-state or classical extrapolated guess leaves little room for a learned correction, and they require any claimed value to survive that baseline.

### 7.3 What a direct comparison can and cannot identify

Several contrasts in this study are paired and randomized only at the level of numerical runs, not at the level of independently generated physical data. Pairing removes trajectory composition from the comparison. It does not make a complete-method contrast into a component ablation.

In Stage I, the direct neural-minus-damped contrast changes both initialization family and inference mechanism. Its point estimates favour the classical predictor, but every unadjusted interval includes zero. It is therefore evidence that the neural method has not demonstrated superiority, not evidence that the classical method is statistically superior or that neural history dependence has no task-specific value.

In Stage II, the direct sparse-minus-gated-recurrent contrast is resolved, but most of its aggregate difference already exists between the gated recurrent method and the strong classical base. The sparse residual contributes the remaining modest reduction, with a trajectory interval crossing zero. The defensible summary is that the complete sparse configuration is preferable in local work to the tested recurrent implementations in this benchmark, while the added value of learning over its strong classical initialization remains open.

### 7.4 Benefit-use gates versus compute-skipping inference

The two gated mechanisms answer different engineering questions. A recurrent benefit-use gate asks whether writing a prediction is expected to reduce harmful solver moves. Skipping a write can shorten a Newton trajectory while the full recurrent inference cost remains. The Stage I timing audits demonstrate that this cost can dominate the small local gain.

Event-driven inference asks whether the learned computation can be omitted entirely between selected events. Statelessness makes that control flow possible: no hidden state is required to remain synchronized while the gate is closed. This is a genuine architectural improvement in cost placement and is confirmed by the live activation log and instrumented timings. It does not guarantee that the remaining neural computation improves solver work, and it does not by itself produce a measurable wall-time benefit when job start-up, I/O and the surrounding solver dominate on a small problem.

Stage III adds a third mechanism: conditional suppression can avoid an unfavourable write and all downstream inference for a recurrent ensemble. The non-proportional slip gate closes approximately 75% of states before feature construction and materially lowers the hybrid job relative to ungated record computation. Yet a skipped write is useful only when the retained default initial stress is the safer choice, and the accepted states still pay cache, bookkeeping and any remaining inference. W19 shows separately that removing per-state diagnostics reduces the tension expert's reported excess from about +7 to +1.5 s CPU, while the complete silent implementation remains above predictor-off. These are three distinct quantities—write utility, inference placement and total solver cost—and none should be used as a proxy for another.

### 7.5 Grid alignment is part of the estimand

An automatic time-integrated solve can respond to a better initial guess by accepting larger increments and to a worse guess by cutting back. Such a change in the accepted discretization is a legitimate algorithmic outcome, but it is not a paired state-specific effect. The automatic-grid audit demonstrates the difference: the N = 60 raw reduction is nearly twice the reduction on exactly aligned states, and the N = 40 aligned interval includes zero. Fixed-grid experiments then isolate initial-guess effects at the cost of exposing convergence limits. Four Stage I and three Stage II coarse fixed-grid trajectories fail under the baseline, and some failures depend on the grid or method. Both completion and aligned-conditioned results are therefore required. Reporting only aggregate savings among survivors would conceal solver fragility.

### 7.6 Relation to prior work

The broader CPFE literature uses learned models to replace constitutive updates or predict fields. Convolutional, recurrent, temporal-graph and equivariant models encode microstructure or history-dependent response [Bonatti et al., 2022; Ibragimova et al., 2022; Hu et al., 2024; Patel et al., 2024]. Physics-guided recurrent models and learned internal-variable formulations address drift and finite-deformation evolution [Liu et al., 2023; Liu et al., 2026; Raj et al., 2026], while operator and large-data surrogates extend prediction to fields and local extremes [Budnick et al., 2026; Ramalingam et al., 2027]. These studies establish the predictive value and limitations of surrogates.

The present work addresses a narrower downstream question: whether a predicted state changes the work of an otherwise unchanged Newton solver for the better, first in a controlled element and then in a genuine three-dimensional grain aggregate. Its signed-state audit, live capture and grid alignment are preparation rather than claims of a new constitutive law. Its contribution is the controlled separation of stress error, local iteration work and complete implementation cost, together with both a compute-skipping architecture for reversal-dominated histories and path-specific conditional experts for polycrystal loading. The polycrystal result also transfers an evaluation principle from single-cell ablations: strong simple controls, hierarchical data roles and exact candidate identity are as important as predictive accuracy.

### 7.7 Scope, provenance and threats to validity

Stage I–II are limited to one FCC copper parameter set, one Oxford UMAT, Abaqus/Standard 2024, one C3D8 element and homogeneous prescribed loading. Eight integration points exercise realistic local constitutive state, but grain interactions, spatial gradients and representative-volume effects are absent from those stages. Stage III removes that particular boundary by solving an interacting grain aggregate, but its positive evidence is limited to one A-uniform periodic 30-grain RVE geometry, a coarse $12^3$ mesh using 1,728 C3D8 elements, four prescribed paths, one validation RVE and one calibration RVE. Mesh-level summaries demonstrate a meaningful coarse-to-finer trend but do not establish local convergence at every integration point. Generality to other textures, grain counts, three-dimensional RVEs beyond the named units, other metals, twinning, damage, creep, temperature dependence or structural-scale response remains untested.

The single-element recurrent boundary includes multiple symmetric and asymmetric seeds, but they share data and architecture. Seed variation measures optimisation sensitivity, not independent replication of a scientific population. The sparse residual is one seed of one architecture selected on validation and development data; no multi-seed sensitivity estimate or systematic hyperparameter study is available. Its residual scale, step-size normalization and cosine threshold are benchmark-specific, and its final gain is concentrated in a small subset of loading histories. The W16 ordinary-path experts each have five seeds, but those seeds share two training RVEs and one validation RVE and therefore do not estimate between-RVE uncertainty. The W14 non-proportional ensemble, its $\alpha=0.25$ damping and its slip threshold are calibration-development choices; their held-out robustness across independent RVEs is unknown. Path routing uses the known loading prescription, and no autonomous predictor of the loading class was evaluated.

Both Stage I–II held-out cohorts are internally frozen analyses. Their calibration records pre-existed, and protocol plus outcomes did not receive an external timestamp before evaluation. The second cohort uses orientations absent from earlier fitting and development but does not constitute a new public preregistration. The first boundary cohort was subsequently used as development for the second stage, as explicitly stated throughout this article. Consequently, the second-stage development selection is not an independent validation of the sparse residual. Stage III uses a separate polycrystal hierarchy and adds no external confirmation unit.

The uncertainty analysis is trajectory-level and retains trajectories as the resampling unit. Orientation-cluster bootstraps contain only four clusters and are treated descriptively. Direct comparisons are secondary and unadjusted; the study makes no multiplicity-adjusted claim that one neural seed, architecture or comparator is universally superior. The absence of resolved superiority is not equivalence. In particular, the sparse residual confidence interval includes both modest harm and meaningful benefit.

Timing has limited precision for sub-percent effects. Stage I favourable-case audits cover eight pairs for each of two selected trajectories. Stage II covers one alternating pair per completed trajectory, with Abaqus CPU rounded to 0.1 s and process wall time containing fixed start-up overhead many times larger than the main-job CPU. Component timers establish order of magnitude and verify control flow rather than resolving microsecond-level inference cost. Stage III non-silent calibration totals are single jobs containing per-state diagnostics. Its matched silent result covers only W16 tension, with four counterbalanced pairs on one RVE and one-second Abaqus resolution; compression, shear and non-proportional loading lack equally matched silent timing. A positive non-silent difference is not pure inference time, and the positive silent difference is not a decomposition into GRU arithmetic and surrounding implementation. Training amortization, energy, memory, parallel scalability, production meshes and process-restart reliability are outside the supported claims.

### 7.8 Consequences for evaluating learned warm starts

The combined evidence yields a concrete reporting standard:

- report prediction error and solver work separately, and select models or gates by paired solver outcomes when solver utility is the target;
- compare against strong cheap classical rules already available inside the solver;
- distinguish a gate that suppresses a harmful write from one that skips feature computation and inference;
- preserve failures and harmful events, and report both aggregate and trajectory-level effects;
- align accepted increment keys on automatic grids or use fixed grids for state-specific estimands, while reporting convergence in every attempted case;
- report direct paired contrasts among complete methods and avoid attributing a whole-method difference to the learned component without a component-isolating design;
- report the favourable, harmful and null outcome rates of a learned utility gate in both development and held-out cohorts, together with the corresponding trajectory-level effect; and
- measure the complete implementation, because local iterations do not determine wall time or CPU time;
- identify the exact model, weight hash and execution mode in every timing comparison, using an independent work or solution counter when models share an architecture; and
- separate diagnostic I/O from silent deployment cost, and report local-work gains, global convergence changes and matched total CPU or wall-time changes as distinct endpoints.

## 8. Conclusions

1. **Accuracy and online consistency do not imply solver utility.** The recurrent predictor is more accurate than persistence and is trained on live features, yet unconditional warm starting increases local Newton work in both the online-consistent diagnostic and the independent dense five-seed cohort.
2. **Direction-aware gating has conditional value but a strong classical baseline narrows its advantage.** In the first internally frozen fixed-grid cohort, five gated seeds save 2.36% ± 0.34% local iterations relative to persistence. A network-free damped extrapolator saves 3.46% and has a lower aggregate point estimate; direct neural-minus-classical intervals all include zero.
3. **Grid and completion accounting change the conclusion.** Raw automatic-grid totals mix local warm-start effects with changes of accepted increments. Four hard variable-amplitude histories fail under every Stage I method, and the final sparse cohort retains a 12.5% baseline failure rate. Conditional local gains do not establish convergence rescue or universal coarse-step robustness.
4. **A write gate does not remove recurrent inference cost.** The GRU still updates its hidden state at every accepted increment and can increase total CPU even when a favourable trajectory saves local iterations. The event-driven sparse design closes this inference-cost loophole through a stateless residual that is executed at only 0.992% of final states.
5. **The complete sparse method improves local work over the tested recurrent implementations, but its learned increment over the strong classical base remains unresolved.** The sparse method uses 5,033 fewer local iterations than the gated recurrent method and 21,801 fewer than unconditional recurrence. Relative to its own strong base it saves only 484 iterations (−0.318%; 95% CI −1,419 to +342). Most of the difference from the gated recurrent comparator is already supplied by the classical initialization and different event policy.
6. **Path specialization converts recurrent prediction into larger polycrystal local utility.** One unified student loses accuracy on ordinary paths. Three path-specific GRU32 experts reduce validation RMSE relative to the inherited single-element ensemble by 12.9%, 12.1% and 15.2% on tension, compression and shear, and reduce real calibration inner-Newton work by 9.95%, 9.95% and 7.10%. The damped, pre-gated non-proportional fallback adds a smaller 0.87% local reduction. Global equilibrium iterations and cutbacks do not change.
7. **A matched silent implementation can still fail to yield net savings.** Four counterbalanced runs of the exact W16 tension expert reproduce its 4,184,317 local-work counter and show mean reported CPU of 26.50 versus 25.00 s and wall time of 30.50 versus 29.25 s against predictor-off. Non-silent diagnostic jobs exaggerate the excess because they also write per-state logs; the silent result is smaller but remains non-negative on this RVE and path.
8. **Practical acceleration is not established at either scale.** Neither the selected Stage II favourable cases, its paired sparse timing cohort, the Stage III non-silent calibration jobs nor the matched Stage III silent pairs demonstrate a resolved wall-time or Abaqus-CPU improvement over the relevant strong baseline. The integrated study therefore supports a controlled boundary result, a compute-efficiency architecture for selected events and a useful path-specialized polycrystal local-utility result, not a general acceleration claim.

The next scientific test is not another isolated accuracy benchmark. It is a prospectively frozen evaluation on multiple genuinely untouched polycrystal RVEs and loading paths, with externally timestamped protocols, autonomous path identification where claimed, matched silent timing of the exact W14 and W16 candidates on every path, and component ablations that separate neural arithmetic, feature construction, caching and fixed counters. The decisive endpoints are local Newton work, global iterations and completion together with complete CPU and wall time over independent RVE units. Only if those endpoints move in the same favourable direction should the method be described as an engineering acceleration.

## Data, code and reproducibility

The working repository contains formal manifests, train-only normalizers, signed-slip audits, recurrent and sparse model checkpoints, exported Fortran assets, internally frozen configurations, per-state CSV logs, summary JSON/CSV files, generated figures and SHA-256 evidence manifests. The corrected single-element recurrent evidence manifest records 144 entries and the sparse-residual manifest 540 entries. The polycrystal W16 manifest records 149 artifacts; the post-closure W19 matched timing manifest records 41 artifacts including all four on/off runs, candidate identity checks, analysis summaries and derived figures. All were checked during workspace auditing with no missing file or hash mismatch. Raw Abaqus databases, compiled vendor libraries and vendor UMAT sources are subject to software licences and are not redistributed. Reproduction of the solver experiments requires licensed Abaqus 2024, Intel Fortran Classic 2021.13, Visual Studio 2022, Intel oneAPI and the Python environment recorded in `requirements_frozen.txt`.

A public worktree and data release are recorded in `README.md` at https://github.com/gj178/sparse-cp-warmstart and https://github.com/gj178/sparse-cp-warmstart/releases/tag/v1.0.1. Release v1.0.1 archives the Stage I–II integrated draft, corrected standalone source drafts, shareable single-element models and compact evidence. It predates the Stage III polycrystal extension and therefore does not contain W16/W19 artifacts as an external release. The polycrystal code, reports, compact summaries and sanitized internal release candidate are present locally and checksum-bound; accountable-author review and a new versioned public release are still required before this three-stage manuscript is submitted. A persistent archive DOI was outstanding at the time of this draft. The authors must verify the final journal version, licence terms, data-availability statement, archive identifier and target-journal data policy before submission.

## Declarations

**Authorship and CRediT.** To be completed and approved by the accountable human authors.

**Authors and affiliations.** To be supplied by the accountable authors. Author order, corresponding author, affiliations and CRediT contributions remain unresolved in this working draft.

**Funding.** To be confirmed by the accountable authors.

**Competing interests.** To be confirmed by the accountable authors.

**Acknowledgements.** To be confirmed by the accountable authors.

**Protocol provenance.** Both Stage I–II final cohorts were written to local storage before their corresponding final outcomes were read according to the local audit trail. Neither protocol received public registration or an independently timestamped external freeze. The first boundary cohort later served as development data for the sparse-residual stage, and this reuse is stated explicitly in the methods and limitations. The polycrystal roles and W16/W19 candidate definitions were likewise frozen in the local research record, but they are not an externally registered confirmatory trial. No public-preregistration claim is made.

**Generative-AI disclosure.** Generative AI assisted code implementation, numerical analysis, figure generation, literature organisation and drafting in this workspace. The accountable human authors must independently verify every numerical and bibliographic statement, approve the interpretation and add the disclosure required by the target journal.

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
