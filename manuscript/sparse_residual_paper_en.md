# Event-driven sparse neural residuals for Newton warm starts in crystal plasticity

> **Manuscript status.** Single-study draft retained for provenance. For submission, use the integrated manuscript `integrated_warmstart_paper_en.md`, which combines this study with the preceding boundary experiment and corrects the residual-combination equation. Target journal, author order, affiliations, corresponding author, CRediT roles, funding, competing interests, acknowledgements and journal-specific formatting remain unresolved and must be supplied and approved by the accountable human authors. Key numerical claims in this draft are mapped in `sparse_residual_paper_claim_map.csv`.

## Abstract

Implicit crystal-plasticity finite-element simulations repeatedly solve stiff local constitutive problems within Newton–Raphson iterations. Neural warm starts can reduce the error of the initial stress guess, yet a smaller error need not shorten the Newton trajectory or reduce total computing time. We develop an event-driven, stateless residual network that corrects a strong classical warm start only at selected strain reversals. The base guess extrapolates the previous committed stress increment with a step-size-dependent damping coefficient. A 30–24–6 feed-forward network, containing 894 parameters and no recurrent state, predicts the remaining six-component stress residual in the evolving crystal frame. Training labels are converged stresses minus classical candidates. The residual is evaluated only when the cosine between successive live strain increments is at most 0.90, a threshold selected from actual paired Newton outcomes rather than stress error. When the gate closes, feature rotations and neural inference are skipped. On the validation event set, the residual reduced component RMSE from 35.77 to 15.41 MPa. In a held-out, internally frozen 24-trajectory study, 21 trajectories completed under persistence, the classical base and the sparse method. On these common completions, persistence required 159,791 local Newton iterations, the strong classical base 152,197, an unconditional recurrent network 173,514, its cosine-gated variant 156,746, and the proposed sparse method 151,713. The sparse method used the network at 160 of 16,128 accepted states. Relative to the strong base it saved 484 iterations (−0.318%; trajectory-bootstrap 95% CI −1,419 to +342), a modest local point estimate whose overall benefit remains unresolved. Relative to the gated recurrent network it saved 5,033 iterations (95% CI −7,542 to −2,805). Across 21 alternating paired timing runs, wall time changed by −0.223% (95% CI −0.603% to +0.181%) and Abaqus-reported CPU time by −1.219% (95% CI −4.116% to +1.574%). Event-driven residuals therefore close the inference-cost loophole of benefit-use gates and improve local work over the tested recurrent baseline, while practical speedup over a strong classical warm start remains unproven.

**Keywords:** crystal plasticity finite element; neural warm start; Newton–Raphson; event-driven inference; classical extrapolation; solver utility; reproducibility

## 1. Introduction

Implicit crystal-plasticity finite-element (CPFE) models resolve coupled equilibrium and constitutive evolution at every loading increment. A single macroscopic increment can require repeated local Newton–Raphson (NR) updates of slip, hardening variables, plastic deformation and stress, so the global iteration cost inherits the work of thousands of local constitutive solves. Surrogates can reduce this burden by replacing the constitutive update, replacing a full-field solve, or supplying an initial state to an otherwise unchanged numerical method [Bonatti et al., 2022; Mao et al., 2025]. The last route is attractive because balance equations, constitutive tolerances and the converged solution remain controlled by the original solver. Its practical value nevertheless depends on the response of the nonlinear iteration, not only on output error.

Recent work has demonstrated both the promise and regime dependence of learned warm starts. HMD-CPFE coupled a phase-specific long short-term memory network with NR correction and reported large average accelerations for near-β titanium under deliberately large loading increments [Wang et al., 2027]. In a different, GPU-accelerated CPFEM setting, Romberg embedded compact neural predictors as local Newton initial guesses and found substantial gains near yielding for controlled histories, with more limited gains as loading complexity increased [Romberg, 2026]. These results do not define a universal advantage because solver implementation, baseline initialization, increment size, material response and inference cost all change the comparison.

The distinction between predictive accuracy and solver utility is fundamental to implicit integration. Persistence, the previous converged stress, is often already inside a good local convergence basin at dense increments. A statistically more accurate stress estimate can still move the iterate onto a slower branch, alter tangent evaluations or add inference work. Conversely, a correction that looks imperfect in stress space may remove several iterations at a sharp reversal. Root-mean-square error (RMSE) therefore diagnoses the predictor but does not identify the expected work of the downstream algorithm.

Evaluation also has to account for where learning is computed. A “benefit-use” gate may decide whether a prediction is written to the constitutive solver while the network still advances hidden state at every accepted increment. Such a gate can reduce harmful writes without reducing neural computation. Event-driven inference requires a stronger property: closed-gate states must skip the predictive model entirely. This favors stateless feed-forward corrections or explicitly redesigned sparse-state models over ordinary recurrent architecture that assumes uninterrupted history.

Finally, persistence is an insufficient control. A one-step extrapolation of the last committed stress increment is almost free and can capture much of the gain from a smooth warm start. The damping coefficient should be chosen on development data, and a learned method should be compared with that stronger rule on identical states. When automatic time incrementation is allowed, changing the initial guess can also change the accepted increment schedule. A state-specific comparison then requires either an exact accepted-state audit or a fixed increment grid.

We address these issues with an event-driven sparse residual over a classical warm start. The classical component extrapolates stress with a coefficient scaled by the current strain-increment magnitude. The learned component is a small stateless network trained to predict the converged stress minus that classical candidate. Its utility threshold is calibrated from paired Abaqus runs of the classical and residual-corrected guesses. Because the model has no recurrent state, a closed gate skips feature construction, network evaluation and output rotation.

The study makes four contributions:

1. **A compute-skipping residual architecture.** A 30–24–6 tanh network with 894 parameters corrects only deep reversals over a step-scaled classical base. Unlike a write gate on a recurrent network, closed gates execute no neural forward pass.
2. **Utility calibration with actual solver outcomes.** The classical rule, residual scale and activation threshold are selected on development trajectories using paired local Newton iterations. Offline stress error is used only to train the residual regressor and is not treated as evidence of solver benefit.
3. **A frozen held-out protocol with strong comparators.** Four orientations not used for model, gate or classical-rule fitting are evaluated on a fixed grid against persistence, two classical rules, unconditional recurrent inference, the original cosine-gated recurrent network and the proposed sparse method. We report completion, failures, direct paired contrasts and state-level activation counts.
4. **A bounded engineering conclusion.** The sparse method reduces local iterations relative to the tested recurrent baseline and closes its inference loophole, but its additional gain over the development-selected classical base is small and statistically unresolved. Isolated timing also fails to demonstrate robust wall-time or CPU acceleration on this single-element benchmark.

The paper is organized as follows. Section 2 defines the solver, data and study design. Section 3 describes the classical candidates, residual network, utility calibration, comparators and analysis. Section 4 reports offline, development, held-out and timing results. Section 5 interprets the findings and bounds their generality.

## 2. Problem setup and study design

### 2.1 Crystal-plasticity benchmark

Calculations use Abaqus/Standard 2024 with the Oxford FCC crystal-plasticity UMAT on one C3D8 element under homogeneous prescribed loading. The material is copper with one fixed set of elastic, plastic and hardening parameters. Each of the eight integration points retains its own stress, lattice rotation, accumulated slip and Newton work, although all points share the macroscopic loading path. The study therefore isolates constitutive-update and local Newton behaviour inside a real commercial finite-element solver; it does not test a polycrystalline finite-element mesh or a structural component.

The frozen formal manifest contains 1,440 trajectories spanning tension, compression, symmetric and variable-amplitude cycles, proportional and non-proportional paths, simple shear, rate variation and an affine non-proportional path. The primary data split comprises 640 training, 160 validation, 160 calibration and four 120-trajectory test groups. Residual-network gradients use only the training split, and early stopping uses only validation. All final local-iteration experiments use a constant requested increment, initial = maximum = minimum = duration/96. A completed trajectory has 768 accepted integration-point states.

### 2.2 Live features and state representation

Training and inference use features captured from the actual UMAT call. The 30 inputs are six previously committed stress components in the evolving crystal frame, six Hencky strain components reconstructed from the current deformation gradient, six live `DSTRAN` components and twelve previously committed signed slip variables. The target frame is supplied by the evolving `gmatinv_t` stored in the UMAT. Complete histories start from zero state for recurrent comparators; artificial frame-zero inputs and hidden-state resets are not used.

Accumulated slip is signed. For an FCC slip system with direction \(\mathbf{s}_i\) and normal \(\mathbf{m}_i\), a proper cubic rotation \(Q\) maps the geometry to

\[
\mathbf{s}'_i=a\mathbf{s}_{\pi(i)},\qquad
\mathbf{m}'_i=b\mathbf{m}_{\pi(i)},\qquad a,b\in\{-1,+1\}.
\]

The accumulating state therefore transforms as

\[
\gamma'^{\rm sum}_{\pi(i)}=ab\,\gamma^{\rm sum}_i.
\]

An independent tensor audit applied all 24 cubic rotations: a permutation-only rule held only for the identity, whereas the signed rule held for 24/24 rotations with maximum relative residual \(2.54\times10^{-16}\). This preparatory correction removes a representation confound from the learned comparators. The sparse residual itself is stateless, but it consumes the same live, rotation-consistent feature vector.

## 3. Methods

### 3.1 Classical warm-start candidates

Let \(\sigma_t,\sigma_{t-1}\in\mathbb{R}^6\) be the current and preceding committed stress vectors maintained by the host UMAT. After two accepted increments, the classical candidate is

\[
\sigma_t^{\rm base}=\sigma_t+\beta_{\rm eff,t}(\sigma_t-\sigma_{t-1}),
\]

with persistence \(\sigma_t\) used for the first two increments. Four fixed coefficients \(\beta_{\rm eff}\in\{0.25,0.50,0.75,1.00\}\) were compared with two cheap adaptive rules. The first was \(\beta_{\rm eff}=0.5\max(c_t,0)^4\), where

\[
c_t=
\frac{\langle\Delta\varepsilon_t,\Delta\varepsilon_{t-1}\rangle_T}
{\|\Delta\varepsilon_t\|_T\|\Delta\varepsilon_{t-1}\|_T}
\]

is the tensor cosine between successive engineering strain increments under the metric that gives shear components half weight. The second, tested as a magnitude-dependent alternative, was

\[
\beta_{\rm eff,t}=
\frac{0.5}{1+\|\Delta\varepsilon_t\|/0.004}.
\]

Both rules require only live quantities already present in the constitutive call. Candidate selection used the development cohort described below. The selected rule is called the **step-scaled classical base**.

### 3.2 Residual target relative to the classical base

Let \(G_t\) rotate global tensors into the evolving crystal frame. The residual target is

\[
y_t=G_t\left(
\sigma_{t+1}^{\rm conv}
-\sigma_t-\beta_{{\rm eff},t}(\sigma_t-\sigma_{t-1})
\right),
\]

where \(\sigma_{t+1}^{\rm conv}\) is the actual converged stress obtained by the original UMAT. The six-component output predicts this residual rather than the total stress increment. Two committed increments are required for a nonzero base, so training and evaluation events begin at the third increment.

The event set used for supervised training is \(c_t\le0.99\). It contains 28,334 integration-point states from 640 training trajectories and 6,945 states from 160 validation trajectories. Input features are standardized with the train-only online-consistent statistics. Residual outputs are standardized separately by their training mean and standard deviation. The network is a single tanh hidden layer,

\[
f_\theta(x)=W_2\tanh(W_1x+b_1)+b_2,
\qquad
x\in\mathbb{R}^{30},\quad
h\in\mathbb{R}^{24},\quad
f_\theta\in\mathbb{R}^6,
\]

with \(30\times24+24+24\times6+6=894\) trainable parameters. It was optimized with AdamW, batch size 256, initial learning rate \(3\times10^{-3}\), weight decay \(10^{-4}\), gradient-norm clipping at 5, and a smooth-L1 loss on standardized residuals. The maximum budget was 500 epochs with patience 60; validation loss selected epoch 219. At inference, the residual norm is capped at 60 MPa in the crystal frame, rotated to global coordinates with \(G_t^\top(\cdot)G_t\), and scaled by \(\alpha\).

The complete candidate is

\[
\sigma_t^{\rm guess}
=\sigma_t^{\rm base}
+\mathbf 1(c_t\le0.90)\,\alpha f_\theta(x_t).
\]

There is no hidden state and no cross-increment latent update. If the indicator is zero, the residual feature rotation and network evaluation are not executed.

### 3.3 Calibration from paired Newton outcomes

For development states \(s\), persistence record runs, classical-only runs and residual-corrected runs are matched by increment index and integration point. The solver-work label is

\[
\Delta I_s=I_s^{\rm method}-I_s^{\rm classical\ base},
\]

where the negative direction favors the method. The residual scale was initially explored at \(\alpha\in\{0.25,0.50,0.75,1.00\}\) with the event threshold 0.99. The same predictions were then evaluated at the tighter threshold 0.90.

The threshold change is a utility decision. On the development cohort at \(\alpha=0.50\), the 172 states with \(c\le0.90\) saved a net 1,473 iterations with nine local worsening states. The 202 states in \(0.90<c\le0.99\) saved only 130 iterations but contained 48 worsening states. Thus 0.99 defines the event set for which the network was trained, while 0.90 is the calibrated risk threshold for executing it. The final pair \((\alpha, c_{\max})=(0.75,0.90)\) was selected at the end of development and fixed before the final cohort was evaluated.

### 3.4 Development and held-out cohorts

The development cohort reuses the 24 trajectories of an earlier confirmation study, of which 20 complete under the relevant classical and sparse interventions. It is used only to select the classical rule, residual scale and utility threshold. It is not part of the final estimate.

After those choices were fixed, six method configurations were written to `configs/sparse_residual_final_v1.json`. Selection used metadata only. Among calibration-split orientations, OR080, OR082, OR097 and OR114 were the first four that were absent from the existing training/validation splits, the 24 trajectories previously used for recurrent-gate fitting and the four orientations of the earlier confirmation cohort. For each orientation, the first manifest trajectory in each of six families—tension, compression, symmetric cycle, variable-amplitude cycle, shear and rate variation—was selected. The result is a 24-trajectory, fixed-\(N=96\) final cohort.

The protocol and analysis choices were written to local storage before any new-method final outcome was read. They were not submitted to a public registry or an independently timestamped external service; protocol and outcomes remain in the same local, uncommitted research workspace. We therefore call the final evaluation **internally frozen**, not publicly preregistered. Raw material-point records already existed in the calibration split; this is a held-out numerical experiment rather than newly collected physical data.

### 3.5 Comparator methods

Six methods were run on identical final input files:

1. **Persistence:** previous committed stress, with no predictor override.
2. **Fixed classical extrapolation:** \(\beta=0.50\), the original cheap damped baseline.
3. **Step-scaled classical base:** \(\beta_{\rm eff}=0.5/(1+\|\Delta\varepsilon\|/0.004)\), selected on development data.
4. **Unconditional recurrent warm start:** the previously trained one-layer, 64-unit v3 GRU with 18,822 parameters, used at every accepted state.
5. **Cosine-gated recurrent warm start:** the same GRU at seed 20261224. Its live write rule activates predictions at \(c_t\le0.99\), but its hidden state advances at every state.
6. **Proposed sparse residual:** the step-scaled base plus the \(\alpha=0.75\), \(c_t\le0.90\) stateless residual.

The recurrent comparator was the primary model frozen before this sparse follow-up; no new recurrent seed or threshold search was performed here. Comparisons against it measure the complete change in initialization and inference architecture and are not isolated tests of one component.

### 3.6 Endpoints and statistical analysis

The local work endpoint is the sum of UMAT-local Newton iterations over eight integration points. It includes plasticity and inverse-solve iterations accumulated by the host constitutive routine. A trajectory enters a paired local-iteration comparison only if the baseline and intervention both complete and their complete accepted `(kinc,npt)` key sets are identical. Completion and failure counts are reported for all 24 trajectories, independently of the paired analysis.

Uncertainty for total paired differences uses 10,000 trajectory-bootstrap samples (seed 20261226). A second bootstrap resamples the four orientation blocks and is reported as a sensitivity analysis; with only four clusters it is descriptive. Direct contrasts are reported for all comparators on the common completions. They are secondary descriptive comparisons without a multiplicity-adjusted superiority claim. Because all direct intervals relevant to the proposed method are presented, no seed or comparator is selected after inspecting the final outcomes.

End-to-end timing was measured on every final trajectory completed by both the step-scaled base and the sparse method. Each trajectory contributed one baseline–sparse pair. Run order alternated by trajectory, the predictor log was silenced to remove logging I/O, and Abaqus jobs ran serially. Wall time was measured around the complete job process. Solver CPU time was parsed from the Abaqus job summary, whose reported resolution is 0.1 s. Paired mean differences and their trajectory-bootstrap intervals are reported.

To verify that the gate skipped computation and that profiling did not alter results, a separately compiled instrumented build was run on the 21 paired trajectories. `system_clock` accumulated gate, residual-feature, network and output-rotation time. Its observed tick resolution was 1 ms; component totals below that resolution can only be reported as rounded.

## 4. Results

### 4.1 Offline residual learning

The training event set was imbalanced in residual magnitude: the residual norm relative to the step-scaled base ranged from values near zero to hundreds of MPa at sharp variable-amplitude reversals. The large displacements motivated output clipping rather than allowing an unbounded correction outside the validation envelope. Table 1 summarizes the learned model.

| Property | Value |
|---|---:|
| Input features | 30 |
| Hidden units | 24, tanh |
| Outputs | 6 stress components in crystal frame |
| Trainable parameters | 894 |
| Recurrent state | none |
| Training events, \(c_t\le0.99\) | 28,334 |
| Validation events, \(c_t\le0.99\) | 6,945 |
| Selected epoch | 219 |
| Validation base component RMSE | 35.77 MPa |
| Validation corrected component RMSE | 15.41 MPa |
| Relative component-RMSE reduction | 56.93% |
| Events with lower vector error | 62.40% |
| Output norm cap | 60 MPa |

The corrected component RMSE was 15.405 MPa, compared with 35.770 MPa for the base candidate, a reduction of 56.93%. Vector-norm RMSE over the six components fell from 87.62 to 37.74 MPa. The correction was not uniformly better: 37.60% of validation events had a larger vector error after correction. This result shows that the network learned a useful stress-space residual, not that every event should execute it. In particular, large error reductions at rare reversals dominate aggregate RMSE and can conceal harmful corrections at ordinary states. Solver outcomes are therefore necessary for the activation policy.

### 4.2 Development selection of the base and utility gate

The development cohort contained 20 trajectories completed by the classical candidates. Persistence required 154,772 local iterations. Table 2 reports the candidate totals.

| Classical rule | Local iterations | Change vs persistence |
|---|---:|---:|
| Persistence | 154,772 | — |
| Fixed \(\beta=0.25\) | 148,049 | −6,723 (−4.344%) |
| Fixed \(\beta=0.50\) | 149,412 | −5,360 (−3.463%) |
| Fixed \(\beta=0.75\) | 152,666 | −2,106 (−1.361%) |
| Fixed \(\beta=1.00\) | 154,131 | −641 (−0.414%) |
| \(\beta=0.5\max(c_t,0)^4\) | 148,284 | −6,488 (−4.192%) |
| **Step-scaled \(\beta=0.5/(1+\|\Delta\varepsilon\|/0.004)\)** | **147,004** | **−7,768 (−5.019%)** |

The original full-step extrapolator was unstable in aggregate; fixed half damping was better, but the smaller fixed coefficient 0.25 was stronger still. The step-scaled rule combined moderate damping at small increments with stronger damping at large increments and produced the lowest development total. It was frozen as the base because a neural correction trained against a weaker fixed-\(\beta\) reference would overstate the value of learning.

Relative to this 147,004-iteration base, the residual network at the broad event threshold \(c_t\le0.99\) changed totals as shown in Table 3.

| Residual policy | \(\alpha\) | Local iterations | Change vs strong base | Improved / worsened / unchanged trajectories |
|---|---:|---:|---:|---:|
| Event \(c_t\le0.99\) | 0.25 | 146,409 | −595 (−0.405%) | 5 / 5 / 10 |
| Event \(c_t\le0.99\) | 0.50 | 145,504 | −1,500 (−1.020%) | 6 / 7 / 7 |
| Event \(c_t\le0.99\) | 0.75 | 145,625 | −1,379 (−0.938%) | 7 / 6 / 7 |
| Event \(c_t\le0.99\) | 1.00 | 146,232 | −772 (−0.525%) | 6 / 7 / 7 |
| **Risk gate \(c_t\le0.90\)** | **0.75** | **145,482** | **−1,522 (−1.035%)** | **4 / 0 / 16** |

The broad-threshold results already had positive aggregate point estimates, but trajectory counts exposed heterogeneous effects. At \(\alpha=0.50\), the paired outcome labels showed that \(c_t\le0.90\) was associated with a net saving of 1,473 iterations over 172 activations and only nine locally harmful states. The remaining 202 activations in \(0.90<c_t\le0.99\) saved 130 iterations net but contained 48 worsening states. Restricting execution to the deeper reversals improved risk concentration. At the selected \(\alpha=0.75\), 172 network calls produced 168 locally favorable, three harmful and one unchanged outcome, and no development trajectory worsened in total. These are development selection results and are not used as an unbiased estimate.

![Development selection](sparse_residual_figures/fig1_development_selection.png)

*Figure 1. Development-stage selection. (A) Classical candidates relative to persistence. (B) Ungated event residuals and the risk-gated residual across scales relative to the selected step-scaled base. Colors and bar positions distinguish policies; values are paired local-iteration changes.*

### 4.3 Final held-out completion and local solver work

The six methods did not have identical completion sets. Persistence, the step-scaled base and the sparse method completed 21/24 trajectories and failed on FV1_0895, FV1_0896 and FV1_0897. Fixed \(\beta=0.50\), the unconditional GRU and the cosine-gated GRU completed FV1_0895 but still failed on FV1_0896 and FV1_0897. Thus the sparse method did not rescue the additional trajectory failed by persistence. All methods share a failure risk of at least 2/24=8.3%; the sparse/base failure rate is 3/24=12.5% (Wilson 95% interval 4.3–31.0%). The primary local comparison uses the 21 trajectories completed by all six methods.

Table 4 reports the final totals. A negative change indicates fewer local Newton iterations than persistence, and all intervals are paired trajectory bootstraps over the 21 common completions.

| Method | Local iterations | Change vs persistence | Relative change | Bootstrap 95% CI |
|---|---:|---:|---:|---:|
| Persistence | 159,791 | — | — | — |
| Fixed \(\beta=0.50\) | 152,664 | −7,127 | −4.460% | −10,785 to −4,090 |
| Step-scaled base | 152,197 | −7,594 | −4.752% | −11,107 to −4,552 |
| GRU, every state | 173,514 | +13,723 | +8.588% | +8,716 to +18,407 |
| Gated GRU, \(c_t\le0.99\), full recurrence | 156,746 | −3,045 | −1.906% | −5,522 to −1,175 |
| **Step-scaled base + sparse residual, \(c_t\le0.90\)** | **151,713** | **−8,078** | **−5.055%** | **−12,256 to −4,618** |

The original unconditional GRU increased aggregate local work by 8.59%, even though it was trained to estimate the next stress better than persistence. The original cosine-gated version avoided most harmful writes and achieved a positive average relative to persistence, but remained 4,549 iterations above the step-scaled classical base (trajectory-bootstrap 95% CI 2,592 to 6,693). The proposed sparse method had the lowest aggregate total. Relative to its step-scaled base it saved 484 iterations, or 0.318%. This direct difference had a trajectory-bootstrap 95% interval of −1,419 to +342; four trajectories improved, three worsened and 14 were unchanged. The four-orientation cluster bootstrap was entirely below zero (−958 to −120), but four clusters cannot substitute for the trajectory-level uncertainty.

Relative to the original gated GRU, the sparse method used 5,033 fewer iterations (95% CI −7,542 to −2,805; sparse lower on 18/21 trajectories). Relative to unconditional GRU it used 21,801 fewer (95% CI −25,709 to −17,709; lower on 21/21). These direct contrasts favor the complete sparse method over the tested recurrent implementations. They do not isolate the residual network alone, because the classical initialization, event threshold and inference architecture also differ.

![Final local iterations](sparse_residual_figures/fig2_final_local_iterations.png)

*Figure 2. Internally frozen held-out results on 21 paired completions. (A) Each comparison with persistence, showing paired total difference as a percentage and the trajectory-bootstrap 95% interval. (B) Direct sparse-minus-comparator differences, which isolate the complete-method contrasts; negative values favor the sparse method.*

### 4.4 Which states executed the network?

The final common set contains 16,128 accepted integration-point states. The sparse predictor wrote a residual at exactly 160 states, or 0.992%. Of these activations, 128 lowered local iterations, 20 increased them and 12 left them unchanged. The favorable activity was concentrated in four symmetric-cycle trajectories. One variable-amplitude trajectory activated the predictor 64 times and added 231 iterations; this single trajectory explains why the net result is a modest average rather than uniform improvement. No tension, compression, shear or rate-variation trajectory activated the predictor at \(c_t\le0.90\).

Ten non-activated states showed small iteration differences between the independently run base and sparse jobs, with total difference zero. Two trajectories with no activations differed by +2 and +1 iterations, respectively, indicating a small amount of solver-run stochasticity. This variation is absent from the paired control trajectory but should be considered when interpreting single-iteration effects.

A post-hoc paired-state calculation replaced the deployed action by the better observed branch at each of the 16,128 states. Its aggregate change relative to the base was −869 iterations, compared with the deployed −484, leaving 385 iterations of local headroom. This quantity is an oracle-like description of observed paired labels, not an executable policy: it uses future outcomes and ignores feedback through subsequent Newton states. It nevertheless shows that the selected one-feature risk gate is conservative and that state-level discrimination remains incomplete.

### 4.5 End-to-end cost and component timing

Silent, alternating jobs were run for all 21 trajectories completed by both the step-scaled base and sparse method. Table 5 reports the paired timing result.

| Metric | Classical base | Sparse residual | Paired mean change | Bootstrap 95% CI | Direction counts |
|---|---:|---:|---:|---:|---:|
| Process wall time | 14.320 s | 14.288 s | −0.0323 s (−0.223%) | −0.603% to +0.181% | 14 lower / 7 higher |
| Abaqus-reported CPU | 1.948 s | 1.919 s | −0.0286 s (−1.219%) | −4.116% to +1.574% | 10 lower / 8 higher / 3 equal |

Both intervals include zero. Wall time also contains solver start-up, file handling and fixed software overhead that are several times larger than the reported Abaqus CPU time. CPU values are rounded to 0.1 s in the job summary. The observed percentage estimates cannot be distinguished from run order and timing noise. We therefore find no demonstrated end-to-end acceleration over the step-scaled base in this benchmark.

The instrumented build produced identical per-state local iterations in all 21 profiling runs. Over the 21-run cohort, coarse system-clock accumulation recorded approximately 12 ms in the gate/base path and 2 ms in residual feature construction. Network forward evaluation and output rotation each summed to zero after rounding to the 1 ms clock resolution. These values establish that residual overhead is at most millisecond-scale over the cohort, in contrast to recurrent inference at every state. They do not support a claim of statistically resolved wall-time improvement.

## 5. Discussion

### 5.1 Three forms of utility

The results separate predictive error, local solver work and end-to-end cost. The residual network reduced validation stress error strongly, yet unconditional execution on an earlier cohort and the recurrent comparator in the final cohort did not translate accuracy into lower work. Conversely, the sparse policy produced the lowest final local total while executing only 160 times. The decisive variable for a warm start is not the distance between its guess and the converged stress in an arbitrary norm, but whether it enters a faster Newton basin while paying acceptable inference cost.

This distinction also explains why the best classical base changed the interpretation of learning. Fixed \(\beta=0.50\) reduced development local iterations by 3.46% relative to persistence, but fixed \(\beta=0.25\) improved that to 4.34%, and the cheap step-scaled rule reached 5.02%. A neural method compared only with persistence could report a large improvement without adding value over arithmetic already available in the UMAT. Against the selected base, the final sparse increment was only 0.318% and its trajectory interval included zero.

### 5.2 Why event-driven residual inference changes the cost structure

The earlier gated GRU is a benefit-use, not a compute-skipping, predictor. At the final \(c_t\le0.99\) threshold it wrote at few states but still updated 64 hidden units at every accepted state. Its lower total relative to unconditional use shows that selective writes reduce harmful initialization changes. It cannot recover the cost of recurrent evaluation.

The sparse network inverts the design order. A cheap classical rule always supplies a credible base. A stateless residual improves that base only at deep reversals. Because no hidden state depends on uninterrupted evaluation, a closed gate skips all learned computation. The final 160 activations recorded in the host log confirm that this control flow was implemented in Fortran/Abaqus rather than inferred from offline timing. Component instrumentation also confirmed that the profiling build preserved every local-iteration count.

This compute design makes the sparse method preferable to the tested recurrent implementations for the present solver setting. At the same time, removing inference from most states does not reduce the number of Newton iterations relative to a strong classical guess. The final sparse advantage over the gated GRU therefore answers an architecture and cost-placement question; it does not establish that learned residuals add a large solver benefit over the best zero-learning rule.

### 5.3 What the development Newton labels reveal

Stress-space training and utility-space calibration identify different reversals. The network was fit at \(c_t\le0.99\), where stress residuals can be large. Actual local iteration changes showed that deep reversals below 0.90 yielded almost all of the net development savings with comparatively few harmful states. Near-threshold reversals generated most of the harmful executions. Raising the execution threshold therefore improved the risk profile: at \(\alpha=0.75\), the development intervention had no worsened trajectories, and the final intervention still had a positive aggregate point estimate.

The final variable-amplitude path shows the limitation of a one-feature risk gate. A mean threshold cannot distinguish every harmful deep reversal, especially when the history changes amplitude and the classical base itself is strongest. The oracle-like paired calculation suggests 385 additional local iterations could be saved by perfect state selection, but those labels are post hoc. A future risk model should estimate expected iteration benefit and tail loss directly, with explicit inference cost and a conservative fallback. It must still make its decision from live pre-network features if it is to skip the network.

### 5.4 Relation to previous work

HMD-CPFE reported strong hybrid acceleration for titanium under large increments when the baseline initial state was farther from the local solution [Wang et al., 2027]. The present final grid is aggressive relative to dense training, but the selected classical base remains effective and three variable-amplitude paths still fail at the common persistence baseline. Our results do not contradict HMD-CPFE; they show that learned warm-start value depends on the baseline and numerical regime.

Romberg's master's study used compact neural predictors as local Newton initial guesses and observed gains concentrated in restricted loading regimes [Romberg, 2026]. The present work differs in its live Abaqus/Oxford UMAT implementation, residual-over-classical formulation, event-driven stateless inference, actual-Newton risk gate and paired frozen evaluation. Together, the two studies support a regime-dependent view: neural initial guesses can be valuable, but their utility should be measured against the solver work they replace and the additional work they introduce.

The broader surrogate literature provides the predictive context. Convolutional and temporal models represent local deformation and microstructure history [Ibragimova et al., 2022; Hu et al., 2024; Budnick et al., 2026]; recurrent and graph formulations learn history-dependent or symmetry-aware response [Bonatti et al., 2022; Patel et al., 2024]; operator and recurrent models address internal variables and extremes [Liu et al., 2023; Liu et al., 2026; Raj et al., 2026; Ramalingam et al., 2027]. The present question is narrower: once a constitutive guess is formed, how much solver work does it change, and where is learning evaluated?

### 5.5 Generality, limitations and reporting boundaries

The evidence supports conclusions about one FCC copper parameter set, one Oxford crystal-plasticity UMAT, Abaqus/Standard 2024, one C3D8 element and homogeneous prescribed loading. The eight integration points exercise realistic local constitutive state and Newton work, but spatial heterogeneity, grain interactions, global equilibrium path changes and thousands of material points are absent. Generality to polycrystalline representative volume elements, structural components, other metals, twinning, damage, creep or temperature-dependent behaviour is untested.

The sparse network is one seed of one architecture selected on validation and development data. No multi-seed sensitivity estimate or hyperparameter study is available for the proposed model. The step-size scale 0.004, tight cosine threshold 0.90 and residual scale 0.75 are benchmark-specific. The final orientation-cluster bootstrap contains only four clusters. The final protocol was internally frozen and locally timestamped but not publicly registered; an external reader cannot authenticate the time of freezing independently. Raw calibration records pre-existed the final run.

The final cohort is also small in effective predictive diversity. Only four orientations and six loading families were selected, and 21 trajectories enter the common paired estimate. The observed sparse gain concentrates in four symmetric-cycle paths and is counterbalanced by one variable-amplitude path. Although the full-method contrast with the gated GRU is resolved by the trajectory bootstrap, this result includes differences in classical initialization, network architecture and event threshold. It should not be read as the causal effect of replacing recurrence alone.

Finally, timing covers one serial pair per trajectory with alternating run order. Abaqus CPU is rounded to 0.1 s, and process wall time includes a largely fixed start-up cost. The data are adequate to reject a claimed resolved wall-time gain in this benchmark, but they are not a high-powered measurement of sub-percent changes. Component timers establish order of magnitude only. Production energy measurements, parallel execution, memory use and training amortization are outside this study.

### 5.6 Implications for warm-start reporting

The following practices follow directly from the evidence. A warm-start study should report a strong classical baseline, state whether a gate skips computation or only suppresses writes, evaluate actual local Newton work, preserve failures, confirm accepted-state alignment on automatic grids, report direct paired contrasts rather than only comparisons with persistence, and measure the complete implementation. For a negative or boundary claim, the absence of an effect must itself have an interval; a point estimate alone cannot establish equivalence. For an engineering acceleration claim, local savings must propagate into resolved wall-time or CPU savings.

## 6. Conclusions

We developed and evaluated an event-driven sparse neural residual over a strong classical warm start for implicit crystal plasticity. The network is small, stateless and executed only at calibrated deep reversals. This design changes neural inference from an every-state recurrent cost into a rare-state residual while retaining the original constitutive correction and final solution tolerances.

In the internally frozen held-out cohort, the sparse method reduced local Newton iterations relative to persistence and relative to the tested unconditional and gated recurrent networks. These local results establish method feasibility and a favorable placement of learned computation. The additional improvement over the development-selected classical base was modest and unresolved by trajectory-level uncertainty, and isolated wall-time and CPU measurements did not demonstrate end-to-end acceleration. The appropriate conclusion is therefore bounded: event-driven residuals remove a real inference-cost limitation and outperform the tested recurrent warm-start implementation in local work, while their practical advantage over an optimized strong classical initialization remains open for broader multi-seed and full-field validation.

## Data, code and reproducibility

The research workspace contains formal manifests, train-only normalizers, signed-slip audits, model checkpoints, exported Fortran assets, frozen protocols, per-state CSV logs, summary JSON/CSV files, generated figures and SHA-256 manifests. The sparse-residual manifest records 540 entries and the corrected-v2 evidence manifest records 144; both were checked after workspace cleanup with no missing files or hash mismatch. A public code and data release is available at https://github.com/gj178/sparse-cp-warmstart and https://github.com/gj178/sparse-cp-warmstart/releases/tag/v1.0.1. Release v1.0.0 retains the earlier standalone snapshot and its residual-combination typography; v1.0.1 includes this corrected equation, the integrated manuscript and the updated provenance statements. Raw Abaqus database files and vendor UMAT sources are subject to software licences and are not publicly redistributed. A persistent archive DOI remains outstanding. Reproduction is possible with licensed Abaqus 2024, Intel Fortran Classic 2021.13, Visual Studio 2022, Intel oneAPI and the Python environment recorded in `requirements_frozen.txt`.

## Declarations

**Authors and affiliations.** To be supplied and approved by the accountable human authors. Author order, corresponding author and CRediT contributions are unresolved.

**Funding.** To be confirmed by the authors.

**Competing interests.** To be confirmed by the authors.

**Acknowledgements.** To be confirmed by the authors.

**Protocol provenance.** Development analyses and the choice of classical rule, residual scale and utility threshold were performed before final-cohort outcomes were generated. The final configuration and outcome files carry local timestamps, but no public preregistration is claimed.

**Generative-AI disclosure.** Generative AI assisted code implementation, numerical analysis, figure generation and drafting. The accountable human authors must independently verify all numerical statements, approve the interpretation and add the disclosure required by the target journal.

## References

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


