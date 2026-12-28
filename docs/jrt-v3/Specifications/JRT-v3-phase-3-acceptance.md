# JRT v3 · Acceptance specification

**Phase 3   /   22 December 2026   /   Proposed definition of done**

## 1. What counts as a pass?

An implementation passes this specification when it satisfies every required case, preserves the Phase 1 package boundaries and produces evidence for the Phase 2 interfaces. A plausible loss curve cannot certify a correct answer. Compare the quantities, keys and transitions that the researcher asked for.

| Evidence | What it establishes |
|---|---|
| Document checks | The eight Phase 2 documents satisfy the schema. Fifteen independent edits must fail. The companion catalogue links each case to its comparison rule and inputs. |
| Component checks | Tiny examples with independent answers expose incorrect signs, units, masks, update order or reductions without relying on a trained model. |
| Integration checks | The public path reaches the correct components and returns keyed answers. Each named experiment must run with a controlled test dataset. |
| Recovery checks | Under pinned deterministic conditions, resumed execution takes the same next step and retains the same selected result. |

### How to read the catalogue

`JRT-v3-phase-3-cases.yaml` is a test specification. Its fixture records provide full-precision inputs and expected values. Each test row in sections 2–10 has a stable ID. Prefixes identify the group. A single case can require several observations. All its assertions must pass.

Small component fixtures deliberately replace selected parts of a study. For instance, the linear fixture replaces the housing design with one feature. The eight integration cases separately require the designated real components. The examples control configuration and wiring. The fixture values control numerical correctness.

### Decision rule

A failed assertion fails its case. Missing implementations, skipped cases and unavailable evidence remain open. Record any approved scope change against specific IDs. A negative case passes only when it fails for the intended reason at the required stage.

**Current evidence.** The 64 case IDs include eight public workflows. The 15 schema variants belong to CFG-02. The documents, structural examples and reference arithmetic have been checked. All JRT runtime cases are pending. This phase defines the tests and their expected outcomes. It does not report trained models or repository test results.

## 2. Architecture and declaration checks

Use the Phase 1 direct-import table and the Phase 2 schema version `3.0-draft.2`. Count each directed package edge once. A valid order exists for the 12 library packages plus the external research projects. The allowlist contains 53 permitted edges including those from projects. Implementations may use fewer.

| Case | Setup and required observation |
|---|---|
| ARC-01 | Inspect every explicit import, including relative, local, type-checking and initialiser imports. Reject forbidden package edges and module cycles. A deliberate `run → ml` edge and a two-module cycle within one package must each fail independently. |
| ARC-02 | Execute a direct job and an iterative job supplied as ordinary callables with a finite iterator. The host needs only `utils` inside JRT. Importing catalogue, problem and representation declarations must leave the device runtime uninitialised. |
| CFG-01 | Parse each of the eight YAML documents by unique name. Validate against the Draft 2020-12 schema. Check answer references, monitor names, model roles and declared batch sums. Each named document must be selectable independently. |
| CFG-02 | Apply NEG-01 through NEG-15 independently to fresh copies. Each must violate the structural schema. The JRT validator must emit `CONFIG_SHAPE` with a path to the affected field or containing rule. |
| CFG-03 | Duplicate a YAML mapping key. Separately load the whole multi-document file without a name, then request a missing name. Require `CONFIG_SOURCE` before constructing a declaration in each case. |
| CFG-04 | In `housing_mlp` replace `learning_rate` by `learning_rae`. The general schema permits selector options. The registered Adam signature must reject this spelling with `REGISTRY_OPTION` and name the valid option. |
| CFG-05 | Pair QR with a known nonlinear MLP. Separately point RMSE at a missing request and bind an energy estimator to ordinary MSE. Require `INCOMPATIBLE` for each before construction. |
| CFG-06 | Validate the same declarations twice with counters on factories, source opens, seed draws and logger starts. All counters remain zero. Alias and canonical selectors resolve to equivalent entries. Deferred checks state when they will run. |

**Registry control.** For CFG-04, first register Adam with a declared learning rate and show the unchanged document resolves. For CFG-05, make the incompatible properties available as metadata. A missing test registration cannot count as successful rejection.

**Negative input format.** Each mutation supplies a document name, a slash-separated mapping path and a value. Add or replace the final field as a whole. Keep the original file unchanged. An unknown option inside a selector belongs to registry validation.

## 3. Identities, readings and execution

Use a small in-memory catalogue with explicit partitions. Reordering storage must preserve logical answers. The test harness can count opens, closes and updates without exposing those counters to the algorithm.

| Case | Setup and required observation |
|---|---|
| KEY-01 | Use waves A, B and C with events s1 A→B, s2 A→B and s3 A→C. Three distinct events survive row reversal. The binary view has two links and the count view has weights 2 and 1. Reconstruct event IDs from retained records. |
| KEY-02 | For the proposed graph contract, omit direction and expect undirected. Use an invalid endpoint field and require catalogue failure without reading data. Then supply an event ending at an unknown node. Bound validation identifies that event. |
| KEY-03 | Read the same keyed values from two physical layouts. Distinguish a recorded zero, an unavailable measurement and a missing key. Duplicate addresses require an occurrence ID or declared multiplicity. Reject ambiguous alignment. |
| KEY-04 | Use errors [0, 2, 1000] with validity [true, true, false]. Expect count 2, MAE 1 and RMSE sqrt(2). Change the padded value and require identical statistics and gradients. |
| LIFE-01 | Prepare twice with the same settings and snapshot. Initial values agree. Updating one preparation leaves the other unchanged. Inspect the first twice and compare its next key and draw with an untouched control. |
| LIFE-02 | Run once, then attempt a second execution of that preparation. Require rejection without consuming data. Closing twice is harmless. A fresh preparation remains available. A fitted export still works after its source closes. |
| LIFE-03 | Introduce an unavailable coordinate mapping. Preparation fails with `BINDING`, closes opened resources and starts no logger. Inject an invalid mask during a later run. Require `STEP_FAILED`, a failed run record and preservation of the prior checkpoint. |
| LIFE-04 | Mask the entire required group. Default behaviour fails before any update. With a declared skip rule, record the reason and consumption, advance no optimiser or completed-step count, and fail an entirely skipped finite epoch. |

**Inspection control.** Construct two independent controls with the same seed. Call describe and state_summary on only one. Compare their next readings before applying any updates. For the isolation check, then update only that preparation and inspect the untouched control again.

**Comparison.** Keys, statuses, booleans, effect counts and ordering guarantees are exact. Compare numerical values after aligning by key. A permutation test must actually change at least one row position.


## 4. Regression · Confirm the objective

**Base documents.** `housing_linear` and `housing_mlp`. For the analytic comparison use one unscaled feature, an intercept and a fixed split. Train on A (0, 3), B (1, 5) and C (2, 7). Hold out D (4, 11). Use float64 for this fixture.

| Case | Setup and required observation |
|---|---|
| LIN-01 | Fit by QR. Expect intercept 3, slope 2, training MSE 0 and prediction 11 at D. Require absolute error at most 1e−10 on each. Count zero optimiser constructions, training steps and trainer callbacks. |
| LIN-02 | Replace the direct procedure by full-batch SGD. Start both parameters at zero. Minimise mean squared error with learning rate 0.1, no momentum and 1,000 updates. Match the QR coefficients and D prediction within 1e−4 absolute. |
| LIN-03 | Fit ridge by both paths with λ = 2/3 on the squared slope only. Expect intercept 4, slope 1, prediction 8 and penalised training objective 4/3. Use the same direct and iterative tolerances as above. |
| LIN-04 | Refit with D’s reference changed to 1,100. Compare parameters, train statistics, stop step and D prediction to the original run. All remain unchanged. The evaluation error must change. |
| REG-01 | Fit the target transform on CAD 350,000 and 450,000 using population variance. Expect mean 400,000 and scale 50,000. Inject model output 0.5. Return CAD 425,000 and absolute error CAD 25,000 against 450,000. Tolerance is CAD 0.01 absolute. |
| REG-02 | Fit the input vocabulary on three cities. Verify six features in resolved order from three numeric inputs and three indicators. An unseen city raises the configured error. A test-only city never enters the vocabulary. |
| REG-03 | Submit an already encoded batch with a matching layout ID. Inspect the adapter to verify one encoding and one decode in total. Reject a conflicting layout. Reload a fitted export in a fresh process and compare keyed CAD answers. |

### Why the ridge answer is different

With a free intercept, the training mean of x is 1 and of y is 5. The centred sums are 2 for squared x and 4 for x times y. For the mean-loss objective the direct denominator is `2 + 3 × (2/3) = 4`. The fitted slope is 1. Using λ against unnormalised sums instead gives 1.5 and must fail.

## 5. Classification and forecasting · Check meaning

**Base documents.** `digit_probabilities` and `station_forecast`. Each test controls one common source of false success. A correctly shaped tensor can carry an incorrect class order, station identity or eligible time.

| Case | Setup and required observation |
|---|---|
| CLS-01 | Use classes 0 through 9. Set the logit for class 7 to ln(9), all others to zero. Give truth 7. Expect probability 1/2 for 7, 1/18 for every other class, accuracy 1 and negative log likelihood ln(2). Probabilities sum to 1. |
| CLS-02 | Permute class columns and the vocabulary together. The named probabilities and winning class stay fixed. A nine-output model against ten known classes fails compatibility checking. The loss receives original logits. |
| CLS-03 | Reorder the 784 keyed pixels and reconstruct the original 28 by 28 grid. Remove the position mapping and require rejection before a model runs. The feature count alone cannot select an arrangement. |
| FC-01 | For the same observation, two revisions publish at 09:00 and 09:15 with 284 K and 290 K. At 09:05 choose 284 K. Predict for 15:05. Alter only the late revision. Neither eligible input nor fixed-model prediction changes. |
| FC-02 | Use six stations at longitudes 0, 1, 2, 4, 6 and 8 degrees on the equator, IDs A–F. Choose four nearest other stations by great-circle distance, breaking ties by ID. For D, A and F tie for the last place. Require A, B, C and E as its neighbours. |
| FC-03 | Reorder all station rows, remap the directed edges and permute keys and masks consistently. A permutation-equivariant model must preserve keyed forecasts. Use distinct features and verify that deliberately mismatching one key is detected by the comparison. |
| FC-04 | A has 100 errors of zero. B has one error of 10. Expect station-weighted RMSE sqrt(50) and observation-weighted RMSE sqrt(100/101). Repeat with B alone in a final batch and with shuffled partitions. Require both exact counts and the respective numerical values. |
| FC-05 | Remove a required history value and verify the configured window drop. Report exclusions. When a requested station loses every eligible reference, apply the declared error policy before reporting a population score. |

**Availability control.** Set the shared measurement time to 08:00. Keep both revisions in the fit archive but enforce publication time for the 09:05 request. The future target may only enter scoring or the appropriate training reference path.

**Scoring.** Compute station means before combining stations. Train and score under the declared measures. A different training weighting is allowed only when the resolved record identifies it.

## 6. Heat equation · Verify both derivative paths

**Base documents.** `forward_heat` and `inverse_heat`. Use the dimensionless unit square. At the controlled point x = 0.5, t = 0.5, evaluate the analytic field with fixed true diffusivity 0.1. The reference field remains fixed while varying the trial coefficient in the isolated gradient check.

```text
u(x, t) = sin(πx) exp(−0.1 π²t)
r(α)    = ∂u/∂t − α ∂²u/∂x²
α       = exp(a)
d(r²)/da = 2 r(α) (−α ∂²u/∂x²)
```

| Case | Setup and required observation |
|---|---|
| HEAT-01 | At the controlled point expect u ≈ 0.61049803, time derivative ≈ −0.60253740 and second spatial derivative ≈ −6.02537400. Require zero residual at α = 0.1 within the absolute tolerance. Also check both zero boundaries and the initial sine profile. |
| HEAT-02 | Draw 32 initial and 32 boundary records for the forward case. Generate 256 interior points separately per step. Verify interior membership, fresh stream position and unchanged observation keys. Coordinates receive no optimiser state. |
| HEAT-03 | For the inverse case use 16 initial, 16 boundary and 32 interior observations plus 256 generated points. Supply constant residuals 1, 2, 3 and 4 by term with unit weights. Sum the four mean squares to get 30. Doubling the number of identical generated points leaves 30 unchanged. |
| HEAT-04 | At trial α = 0.2, expect residual ≈ 0.60253740 and derivative of its square with respect to log diffusivity ≈ 1.45220527. Compare the derivative to the analytic value. The positive sign must cause a small descent step to reduce α. |
| HEAT-05 | With biases in the 2 → 64 → 64 → 1 network, require 4,417 adjustable field values. The inverse model adds one log coefficient, giving 4,418. No reference coefficient enters the numerical step. |
| HEAT-06 | Request three distinct points for one system. Return three keyed temperatures and one positive diffusivity. Against truth 0.1 a controlled estimate 0.2 gives absolute error 0.1 with count 1. Repeating field evaluations cannot increase that count. |

**Interpretation.** The catalogue contains full precision. These checks establish correct wiring and local mathematics. Accuracy of a trained inverse solution needs its own research evidence.


## 7. Generation · Check which variables move

**Base documents.** `digit_generation` and `point_generation`. A test double may supply known logits or chain positions for an isolated arithmetic test. The public workflow must also exercise real generator, discriminator, energy and sampler implementations.

| Case | Setup and required observation |
|---|---|
| GAN-01 | Run 100 completed logical steps with five discriminator updates and one generator update each. Expect 100 consumed real batches, 500 discriminator updates, 100 generator updates and 600 distinct noise draw events. Check the order within each step. |
| GAN-02 | Capture parameter values at every substep. An update may touch only its selected group. Each group must actually change under a controlled nonzero gradient. Verify independent optimiser counters. |
| GAN-03 | Use a scalar generator output g and discriminator logit 2g. At g = 0 the derivative of the non-saturating generator loss log(1 + exp(−2g)) is −1. Hold discriminator parameters fixed while preserving differentiation through its input. |
| GAN-04 | Reload the generator export and draw with a fixed seed. Reproduce the keyed draws using its noise law and decoder. The discriminator and training optimiser are unnecessary for this operation. |
| EBM-01 | For E(z, θ) = θ times half the squared norm, use observed points (1, 0), (0, 1) and fixed negatives (0, 0), (1, 1), (1, 0), (0, 0). Compute means separately. Expect 0.5 minus 0.375, giving gradient 0.125. |
| EBM-02 | Feed that gradient directly to plain SGD at θ = 1 with rate 0.1. Require θ = 0.9875 after one update. The coefficient gradient holds negatives fixed. A surrogate value must never be reported as measured likelihood. |
| EBM-03 | For the bounded square [−2, 2] per axis, inject an overshoot proposal (2.25, −2.5). Reflection gives (1.75, −1.5). Check all real sampled points stay in support. Verify the next training step starts from the previous final positions. |
| EBM-04 | Draw 1,000 evaluation points with fresh starts using the declared evaluation sampler. Check unique draw IDs, 500 transitions per evaluation chain and unchanged training chain positions, model state and training stream counters. |

**Negative control.** Pooling all six points under a common denominator instead of subtracting the two means changes EBM-01. Reversing the sign of the gradient moves θ above 1. Either result fails.

**Distributional comparison.** Never join generated draw IDs to arbitrary observation IDs. Compare the two populations. A matching mean or covariance alone cannot establish sample fidelity.

## 8. State and recovery · Prove continuation

**Baseline.** Pin code, component versions, configuration, data snapshot, device, precision and deterministic execution settings. Observe the next transition without advancing a stream to inspect it. Use a fresh process for the restore path.

| Case | Setup and required observation |
|---|---|
| STATE-01 | Tie an encoder weight W to the transpose used by a decoder. Evaluate the scalar sum of every entry of W and of its transpose. Each entry has gradient 2. SGD at rate 0.1 subtracts 0.2 once. Require one logical checkpoint entry and restored sharing. |
| STATE-02 | Select the same live variable through two aliases for unordered competing updates. Expect `STATE_CONFLICT` before training, naming both selectors and the shared owner. Equal arrays owned by independent objects remain distinct. |
| SAVE-01 | Present validation scores [4, 2, 2, 3] in min mode. Save each epoch. Best is epoch 2 by the earlier-tie rule. Latest is 4. Restore latest, retain 2 as best and export the state for 2. No test score enters the choice. |
| SAVE-02 | Interrupt writing after a new snapshot is captured but before publication. Reopen the store. The last complete checkpoint and best pointer are usable. A partial GAN update cannot be advertised as completed. |
| SAVE-03 | Change the data fingerprint, one provider version and the alias map in separate trials. Require `RESUME_MISMATCH` before applying state or reading a batch. A provider failure during restore discards the new preparation. |
| SAVE-04 | Insert one extra observational validation during training. With stopping and scheduling unaffected, match the next training draw, batch keys, updates and parameters. Validation can advance its own streams. |
| SAVE-05 | Interrupt the energy run after step 4,000. All 64 chains have made 80,000 transitions each. Restore, complete step 4,001 and compare against uninterrupted execution. Expect 80,020 per chain and 4,001 Adam updates. |
| SAVE-06 | Repeat a short restore with prefetch enabled and a partially consumed epoch. Require the same next unread keys, including ordering and multiplicity. If the source cannot replay, reject exact resume and label any weight-only restart as a new run. |

**Comparison for SAVE-05.** Require exact equality of the next keys, random values, particle coordinates, gradient, optimiser state, weights and counters on the pinned deterministic reference path. An environment that cannot support this path must report the limitation.

## 9. Public workflows · Exercise all eight declarations

Use the Phase 2 YAML names. Provide controlled, registered datasets with the declared keys and partitions. For each row, exercise loading by name, validation, inspection, execution, export, reload and use. Run the actual selected method. Disable external logging and use a temporary artifact store.

**Small-run policy.** Cap iterative examples at two complete epochs or two logical steps to match the configured budget type. Keep batch sizes, component choices, inner transition counts and answer definitions. Keep enough observations to complete each requested batch. Record every override. Run the longer schedule and recovery cases separately.

| Case | Document and minimum observable result |
|---|---|
| RUN-01 | `housing_linear`. Supply full-rank numerical houses. Fit QR without a trainer and return one keyed price per held-out house. Match a separate least-squares reference on the identical design. |
| RUN-02 | `housing_mlp`. Verify training-only statistics, finite decoded CAD scores and validation selection. The exported predictor accepts raw held-out rows after the reader closes. |
| RUN-03 | `digit_probabilities`. Use ten labelled classes and known pixel addresses. Return ten finite, nonnegative probabilities per image, summing to one. Report accuracy and negative log likelihood. |
| RUN-04 | `station_forecast`. Supply complete eligible hourly histories across six stations. Produce the requested station, issue and valid-time keys. Verify the station-weighted score from exported predictions. |
| RUN-05 | `forward_heat`. Execute the coordinate and parameter derivatives, report finite residual terms and return field values on independent evaluation points. |
| RUN-06 | `inverse_heat`. Use interior evidence at positive times. Observe gradient connectivity to the scalar, positive decoded diffusivity and separate point and system metrics. |
| RUN-07 | `digit_generation`. After two steps require 10 discriminator updates and two generator updates. Draw the configured 1,000 examples and report the pixel discrepancy. |
| RUN-08 | `point_generation`. After two steps require 40 transitions per training chain. Run independent evaluation, report both moment errors and reject an unsupported class prediction with `CAPABILITY`. |

**Short versus long.** A two-step energy workflow need not reach its configured checkpoint interval. SAVE-05 uses the original schedule. A shorter replay comparison can give faster feedback during development.

**Common outcome.** Store the effective declaration, selected state, output keys, coverage and score records. Compare exported and in-memory answers on the same inputs and seed. For a stochastic answer, reuse the same sampler settings. A finite score is a wiring check only.


## 10. Evidence and release decision

**Numerical rule.** Unless a case gives a tighter or different limit, require the absolute difference to be at most `atol + rtol × abs(reference)` for every compared scalar. Use the actual declared precision. Reject unexpected NaN or infinity before comparing. Keep the full reference values until after the assertion.

```text
float64     atol = 1e−10       rtol = 1e−9
float32     atol = 1e−5        rtol = 1e−5
identities, validity, counts and deterministic replay     exact
```

These proposed limits apply to the small, well-conditioned fixtures. Compare class and item labels before values. Use exact equality for a declared discrete prediction. Do not compare fitted parameters across equivalent but non-unique neural solutions. Record precision or backend limitations rather than silently changing the tolerance.

| Case | Required evidence |
|---|---|
| REPORT-01 | For every case record ID, status, build revision, fixture or document, effective settings, seed, precision, environment, expected and observed values, comparison rule and artifact reference. A failed comparison identifies the first differing key or state path. |
| REPORT-02 | For expected failures record stage, issue code, original path and message where specified. Check side effects against the case. A parser failure cannot satisfy a test intended to reach the optimiser. Redact credentials and unrequested data. |
| REPORT-03 | Repeat the controlled suite in a fresh process. Check identical discrete outcomes, deterministic replay and numerical limits. Summarise pass, fail, blocked and unrun cases separately. Missing evidence never counts as a pass. |

### Scope of sign-off

- **Document verification.** Check the schema itself, the eight good documents and all 15 single-fault mutations. Recompute the reference answers independently. This can be performed before implementation.
- **Implementation acceptance.** All required case IDs and mutation variants must pass on the reference environment. Retain the existing Layer 0 regression suite. Record the exact tested checkout and any unresolved regression.
- **Scientific claims.** Convergence, generalisation, sample quality and parameter recovery require separate evidence on appropriate data. Small-run acceptance establishes none of those claims.

**Traceability.** Phase 1 supplies the import rules. Phase 2 supplies the proposed interfaces, schema and example declarations. The companion case catalogue provides test inputs and expected observations. Phase 4 can assign implementation milestones directly to these case IDs.
