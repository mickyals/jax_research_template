# JRT v3 · Implementation plan

**Phase 4   /   28 December 2026   /   Proposed Codex handoff**

## 1. Build one working path first

**First deliverable.** By M04 a researcher can select `housing_linear`, validate and inspect the declaration, fit a real QR solution, score keyed answers and reload the fitted artifact. This exercises every major package boundary before the first iterative trainer is required.

| Milestones | Observable result |
|---|---|
| M00–M03 · Establish boundaries | Protect existing behaviour. Prove graph identity, configuration validation and a host loop that accepts plain callables. |
| M04–M05 · Fit the same problem twice | Compare direct and iterative fits on fixed evidence. Match both the unregularised and ridge reference solutions. |
| M06–M07 · Preserve a working fit | Recover a complete step and distinguish best from latest. Train the MLP and decode prices from the saved result. |
| M08–M11 · Change the scientific task | Preserve image and station keys. Evaluate the heat equation and estimate one physical coefficient per system. |
| M12–M14 · Exercise multiple updates | Verify the GAN schedule, persistent energy estimation and an exact next-step comparison after restoration. |
| M15 · Decide acceptance | Reconcile all 64 cases, 15 schema variants and eight public workflows with evidence from the tested checkout. |

### Starting point and scope

Use [v3-layer0 at the reviewed revision](https://github.com/mickyals/jax_research_template/tree/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8) as the comparison baseline. Read the target checkout’s instructions, build map, test configuration and actual source before editing. Record drift and reuse compatible work. Preserve local changes. Work from the actual checkout. Treat the earlier build-map results as historical.

**Scope.** The owner can delegate any agreed scope directly. Begin the milestone programme with M00. A separate digit view exercise may recover the notebook’s 784 named pixels, split, key and label and expose an undeclared transpose. This earns no milestone credit.

**Reading guide.** Sections 2–9 contain two work orders each. Section 10 explains closure and handoff. The milestone YAML expands every case ID, direct dependency, primary work area and example selector. Work areas are relative to src/jrt, except for repository-level tests. The evidence ledger starts unrun.

## 2. Protect the baseline and graph identity

### M00 · Baseline and import rules

Record the actual revision, local changes, environment and pre-change results. Read the build map. The existing guard allows run to import ml. For the adopted Phase 1 policy, revise the guard and its tests together. Keep the case ledger separate from the baseline.

**First test.** Document the existing permission. Under the new policy, isolate a run-to-ml import. Require both packages and the source location in the diagnostic.

| Delivery | Requirement |
|---|---|
| Requires | The owner’s implementation request and the target checkout |
| Work areas | `tests/architecture.py`, `tests/test_layers.py`, `tests/acceptance/` |
| Case IDs | ARC-01 |
| Evidence | Package guard, baseline transcript, 64-row unrun ledger |

**Exit test.** Reject the forbidden edge and a separate cycle within one package independently. Retain unrelated Layer 0 checks and explain prior failures separately.

### M01 · Network identity and binding

Reuse Network, Tree and the bound tables. Preserve node and link keys in two layouts. Check declarations before opening sources and node membership on the bound values.

**First test.** Declare the network without direction and expect undirected. Use distinct endpoint fields for a legal self-loop. Under the proposed M01 rule, reject a repeated field name before I/O.

| Delivery | Requirement |
|---|---|
| Requires | M00 |
| Work areas | `datamodel/`, `tests/datamodel/` |
| Case IDs | KEY-01, KEY-02, KEY-03 |
| Evidence | Catalogue diagnostics, layout comparison and preserved event keys |

**Exit test.** Reverse events and preserve s1 and s2 separately. Recover all event IDs behind aggregate views. Reject a missing field before I/O and an unknown node after binding. Distinguish zero, unavailable and absent keys.

**Proposed contract.** Use ordered fields [parent, child] for single-column wave keys. Distinct names are stricter than the inspected constructor. Equal node values remain legal in a general network. Keep tree checks separate. Leave composite endpoint syntax open.

## 3. Validate intent and isolate the host

### M02 · Declarations and static validation

Implement safe source selection, schema validation, request and mapping declarations, registry resolution and a structured issue report. Use controlled metadata for components still awaiting their implementations.

**First test.** Select housing_linear from the multi-document file. Fail a duplicate name at parse time before creating a dataset.

| Delivery | Requirement |
|---|---|
| Requires | M00 |
| Work areas | `problem/`, `representation/`, `experiment/`, `tests/experiment/` |
| Case IDs | CFG-01, CFG-02, CFG-03, CFG-04, CFG-05, CFG-06 plus NEG-01 through NEG-15 |
| Selectors due | observed_samples |
| Evidence | Resolution reports, mutation outcomes and side-effect counts |

**Exit test.** Resolve the eight named documents, reject all 15 independent mutations, and show zero builds, opens, draws and logger starts during repeated validation. Exercise the actual registry.

### M03 · Independent host runner

Define the host job interfaces, execution record, progress and cleanup. Drive a direct callable and an iterative callable with a finite iterator. Add observational events and an in-memory recorder.

**First test.** Pass a direct callable whose iterator and training hooks deliberately raise if touched. Check that execution calls solve once.

| Delivery | Requirement |
|---|---|
| Requires | M00 |
| Work areas | `run/`, `tests/run/` |
| Case IDs | ARC-02 |
| Evidence | Import trace, event order and cleanup record |

**Exit test.** Execute both job kinds without imports from data, ml, evaluation or experiment. Confirm declaration imports leave the device runtime uninitialised.

**Two independent checks.** For M02, register the observed-sample evidence declaration used by both generative examples. Keep temporary metadata in tests. Missing implementations must fail honestly in production. For M03, use small ordinary jobs to prove the runner can close resources on failure without importing a scientific package.

## 4. Reach the first usable experiment

### M04 · First end-to-end fit

Bind the housing reading and partitions. Implement a real iterator, training-only transforms, direct QR solve, keyed metrics and a reloadable fitted export. Route execution through the host adapter.

**First test.** Feed the three labelled points in shuffled order. Check prediction D through the public fitted object after closing its source.

| Delivery | Requirement |
|---|---|
| Requires | M01, M02, M03 |
| Work areas | `data/`, `ml/`, `evaluation/`, `experiment/`, `tests/integration/` |
| Case IDs | LIN-01, LIFE-02, RUN-01 |
| Selectors due | housing, identity, least_squares, linear, mae, mse, paired, random, rmse, uniform_items, vector, empirical_risk |
| Evidence | QR reference comparison, keyed predictions and reloaded artifact |

**Exit test.** Return 11 at x = 4 on the one-feature fixture. Also run the separate full-rank housing workflow. Consume each preparation once and predict after closing it.

### M05 · Iterative equivalence and masks

Build the NNX linear module, supervised estimator, optimiser updates, train and evaluation steps, budgets, mask reductions and skip policy. Add ridge to both fitting paths.

**First test.** Set all data masks false. An invalid update must leave both parameter and optimiser state unchanged.

| Delivery | Requirement |
|---|---|
| Requires | M04 |
| Work areas | `ml/`, `data/`, `evaluation/`, `run/`, `experiment/`, `tests/integration/` |
| Case IDs | LIN-02, LIN-03, LIN-04, KEY-04, LIFE-01, LIFE-04 |
| Selectors due | supervised, trainer, gradient |
| Evidence | Convergence table, leakage comparison, skip and counter traces |

**Exit test.** Hold the design fixed. Match predictions 11 and 8 for ordinary and ridge fits. Change only the held-out reference. Check fresh preparations, read-only inspection and padded gradients.

**Avoid a misleading comparison.** Use Phase 3’s one-feature split for LIN cases and a separate full-rank three-feature design for RUN-01. In the ridge fixture use mean squared error and an unpenalised intercept. A solver using unnormalised sums adds Nλ to the slope diagonal. The controller stops at the declared budget without reading D’s answer.

## 5. Make state and fitted answers durable

### M06 · State and durable recovery

Bind state providers by identity, including iterator buffers and random streams. Capture consistent boundaries, publish complete checkpoints, separate best from latest, and validate restoration in a fresh process.

**First test.** Mutate one preparation’s tied weight. Its decoder must see the change and a separate preparation must remain unchanged.

| Delivery | Requirement |
|---|---|
| Requires | M05 |
| Work areas | `run/`, `experiment/`, `ml/`, `data/`, `tests/recovery/` |
| Case IDs | STATE-01, STATE-02, SAVE-01, SAVE-03, SAVE-04, SAVE-06, LIFE-03 |
| Evidence | Alias map, checkpoint manifest, fault-injection log and replay comparison |

**Exit test.** Verify a tied matrix updates once. Restore epoch 4 while selecting epoch 2. Compare next unread keys after prefetch. Inject binding and step failures, provider mismatches and a failed write.

### M07 · Housing MLP and fitted transforms

Register reusable MLP, GELU, tanh and Adam for downstream workflows. Fit the training vocabulary and population scale. Carry layout identities through fitting, metric decoding, selection and export.

**First test.** Insert a test-only city and inspect the training vocabulary before fitting. Verify that the new category cannot enter it.

| Delivery | Requirement |
|---|---|
| Requires | M06 |
| Work areas | `data/`, `representation/`, `ml/`, `experiment/`, `evaluation/`, `tests/integration/` |
| Case IDs | REG-01, REG-02, REG-03, RUN-02 |
| Selectors due | adam, gelu, mlp, standardize, catalogue, tanh |
| Evidence | Transform inventory, decoded price table and export round trip |

**Exit test.** Decode 0.5 once to CAD 425,000. Reject unknown cities and incompatible layouts. Match prices from a reloaded artifact on raw inputs.

**Checkpoint and export have different jobs.** The training checkpoint carries the model, optimiser, streams, pending controls, selection and iterator position. The fitted export carries only the selected inference dependencies. Exercise a generic interrupted write in M06. Repeat with the actual GAN before closing SAVE-02 in M12.

## 6. Preserve keys across image and graph views

### M08 · Image classification

Add keyed pixel reconstruction, class vocabularies, the CNN, logits-based training and labelled probability answers. Reuse the established supervised step.

**First test.** Permute the ten class labels with their logit positions. Check the probability for digit 7 by name.

| Delivery | Requirement |
|---|---|
| Requires | M07 |
| Work areas | `data/`, `representation/`, `ml/`, `evaluation/`, `tests/integration/` |
| Case IDs | CLS-01, CLS-02, CLS-03, RUN-03 |
| Selectors due | accuracy, class_index, cnn, cross_entropy_logits, digits, grid, negative_log_likelihood |
| Evidence | Pixel map, probability table and class-alignment failures |

**Exit test.** Reconstruct shuffled pixels. Recover p(7) = 0.5 and NLL = ln(2) on the controlled logits. Preserve class identity through column reordering.

### M09 · Station forecasting

Bind the publication cutoff, revision rule, history windows and topology. Implement neighbour selection, the temporal GNN and mergeable per-station reduction. Restore answer keys after graph operations.

**First test.** Publish a revised measurement ten minutes after issue time. Confirm that only the earlier revision supplies evidence.

| Delivery | Requirement |
|---|---|
| Requires | M07 |
| Work areas | `problem/`, `data/`, `representation/`, `geoscience/`, `ml/`, `evaluation/`, `experiment/`, `tests/integration/` |
| Case IDs | FC-01, FC-02, FC-03, FC-04, FC-05, RUN-04 |
| Selectors due | chronological, forecast_history, nearest_neighbours, node_scalar, station_graph, temporal_gnn, uniform_station, weather_archive |
| Evidence | As-of trace, edge list, key alignment and sufficient statistics |

**Exit test.** Exclude the late reading. Check the distance tie and a consistent station permutation. Show both population scores, drop counts and empty-station handling.

**A controlled comparison.** A graph batch may reorder stations. Match by station, issue time and valid time after decoding. Freeze the evidence and snapshot while changing storage order. If a model gains access to additional neighbouring measurements, record that as a change of evidence. Keep training weights separate from evaluation weights.

## 7. Move from known physics to an inverse problem

### M10 · Forward heat equation

Supply the domain and stratified observation sampler. Add the smooth field model, callable residual and generated-coordinate estimator. Separate coordinate derivatives from parameter updates.

**First test.** Evaluate an analytic field at the controlled interior point before fitting a network. Compare each partial derivative independently.

| Delivery | Requirement |
|---|---|
| Requires | M07 |
| Work areas | `maths/`, `problem/`, `data/`, `ml/`, `experiment/`, `tests/integration/` |
| Case IDs | HEAT-01, HEAT-02, RUN-05 |
| Selectors due | constrained_residual, coordinates, field_rmse, heat_1d, heat_observations, residual_mean, stratified, uniform_interior, unit_heat |
| Evidence | Derivative comparison, stream counts and held-out field answers |

**Exit test.** Match analytic derivatives and zero residual. Draw 32 initial and 32 boundary observations plus 256 fresh interior points. Leave coordinate values outside optimiser ownership.

### M11 · Inverse heat equation

Compose the field with one adjustable log coefficient. Bind the interior observations and separate field and coefficient requests. Reduce the four residual groups independently.

**First test.** Vary only the log coefficient with the analytic field fixed. Check the gradient sign and magnitude before joint optimisation.

| Delivery | Requirement |
|---|---|
| Requires | M10 |
| Work areas | `ml/`, `evaluation/`, `experiment/`, `tests/integration/` |
| Case IDs | HEAT-03, HEAT-04, HEAT-05, HEAT-06, RUN-06 |
| Selectors due | coefficient_error, heat_model, positive_scalar |
| Evidence | Parameter filters, analytic derivative comparison and both answer tables |

**Exit test.** Obtain loss 30 on constant residuals. Check the positive derivative near 1.45220527, 4,418 adjustable values and one coefficient score per system.

**Separate the derivative paths.** Use the same 2 → 64 → 64 → 1 field architecture in both cases. The forward model has 4,417 adjustable values. Model the extra inverse coefficient as exp(a). Hold the analytic reference field fixed for the isolated derivative check. Score the coefficient once for the system, regardless of the number of points.

## 8. Verify adversarial and energy updates

### M12 · Alternating adversarial updates

Bind generator and discriminator roles with independent optimisers. Implement the ordered update schedule, noise law, generator-only export and interrupted checkpoint scenario.

**First test.** Take one generator substep. Check the scalar gradient of −1 while keeping the discriminator weights fixed.

| Delivery | Requirement |
|---|---|
| Requires | M08 |
| Work areas | `ml/`, `experiment/`, `run/`, `tests/integration/`, `tests/recovery/` |
| Case IDs | GAN-01, GAN-02, GAN-03, GAN-04, SAVE-02, RUN-07 |
| Selectors due | adversarial, logistic_discriminator, mean_pixel_discrepancy, mlp_discriminator, mlp_generator, non_saturating_generator, standard_normal |
| Evidence | Phase-level change trace, interruption evidence and generator reload |

**Exit test.** Check 500 discriminator and 100 generator updates in 100 logical steps. Interrupt a substep and a checkpoint write separately. Restore the prior complete boundary.

### M13 · Persistent energy estimation

Add reflected Langevin transitions and estimator-owned persistent chains. Consume the direct gradient once. Give the fitted sampler independent evaluation streams and implement population metrics.

**First test.** Use two positive and four negative points. The separate means must yield a positive gradient of 0.125.

| Delivery | Requirement |
|---|---|
| Requires | M07 |
| Work areas | `maths/`, `ml/`, `evaluation/`, `experiment/`, `tests/integration/` |
| Case IDs | EBM-01, EBM-02, EBM-03, EBM-04, RUN-08 |
| Selectors due | bounded_domain, bounded_points, covariance_error, energy_likelihood, energy_mlp, langevin, mean_vector_error, persistent_negative_phase |
| Evidence | Gradient trace, support checks, chain continuity and metric records |

**Exit test.** Check gradient 0.125 and one SGD update to 0.9875. Verify reflection, continuity and 1,000 independent-start evaluation draws with training state unchanged.

**Preserve two distinct schedules.** A short GAN workflow executes two logical steps. GAN-01 requires 100 and 600 fresh noise draw events. A short energy run advances each chain 40 times. Evaluation draws 1,000 new samples using separate streams. Check movement of the intended variable, as well as isolation of the inactive state.

## 9. Prove replay and reconcile the suite

### M14 · Long deterministic replay

Run the original energy schedule through step 4,001 on a pinned reference environment. Restore a checkpoint at 4,000 in a fresh process and repeat just the next transition.

**First test.** Trace a short uninterrupted and restored run to verify the comparison harness before paying for the full schedule.

| Delivery | Requirement |
|---|---|
| Requires | M13 |
| Work areas | `tests/recovery/` |
| Case IDs | SAVE-05 |
| Evidence | Environment manifest and matched step 4,001 evidence |

**Exit test.** Match batch, draws, gradient, chain coordinates, moments, parameters and counters exactly. Require 80,020 transitions per chain. Preserve a first-difference report on failure.

### M15 · Full-suite acceptance

Replace temporary metadata controls on the public paths with real component registrations. Rerun the full controlled suite and Layer 0 baseline from a clean checkout. Repeat in a fresh process.

**First test.** Remove one case result in a copy of the ledger. The reporting check must count it as unrun and refuse a complete verdict.

| Delivery | Requirement |
|---|---|
| Requires | M09, M11, M12, M14 |
| Work areas | `tests/acceptance/`, `tests/architecture/`, `tests/integration/` |
| Case IDs | REPORT-01, REPORT-02, REPORT-03 |
| Evidence | Complete case ledger, clean-run transcripts and regression comparison |

**Exit test.** Collect every case and mutation, diagnostic paths and side effects. Verify the eight public workflows and reproducibility rules. Distinguish unrun, blocked, pass and fail.

**Interpreting a mismatch.** Start with unread keys, then random positions, particles, gradient, update state and controls. Record the first divergence. If exact replay is unavailable, retain the limitation as a blocked gate. A successful weight-only restart cannot satisfy SAVE-05. Include the final pass of all implementation cases in a fresh process.

## 10. Close a milestone with evidence

Follow the numbered sequence for one implementer. The dependency list allows independent work where interfaces are stable. A shared file still needs an explicit owner. The milestone order constrains delivery. The Phase 1 package matrix separately constrains Python imports.

### Execution rules

1. Open the assigned milestone in the YAML. Check its predecessors and inspect the actual code. Add a failing test for the smallest missing behaviour. Confirm the failure identifies the expected problem before changing its implementation.
2. Implement the narrow behaviour and run the relevant case. Add the complementary failure or preservation check. Rerun the import guard and affected regressions. Keep fixture-only functions outside production packages.
3. Update the evidence ledger with the actual revision, environment, effective configuration, expected result, observed result and a reproducible artifact or test reference. Retain evidence of past failures when recording a later pass.
4. Close only when every assigned case and variant passes, there is no new regression, and the delivered behaviour works through its intended boundary. If blocked, identify the failed prerequisite and continue independent authorised work.

### Dependencies that affect scheduling

| Ready when | Eligible work |
|---|---|
| M00 passes | M01, M02 and M03 may proceed independently. M04 needs all three. |
| M04 passes | M05 then M06 then M07 establish the numerical and recovery path. |
| M07 passes | M08, M09, M10 and M13 can proceed independently. M12 needs M08, M11 needs M10, and M14 needs M13. |
| M09, M11, M12 and M14 pass | M15 closes the complete set. All earlier milestones are reachable through these four prerequisites. |

**Do not weaken the oracle.** The frozen foundation governs data meaning. Phase 1 governs imports, Phase 2 governs interfaces and Phase 3 governs expected results. Phase 4 schedules the work. Report any conflict with its case ID and preserve the original threshold pending a decision. Recovery, accuracy and experimental validity are distinct claims.

**Release report.** Summarise pass, fail, blocked and unrun counts. List remaining differences from the baseline and link the evidence for all eight workflows. Report the 15 structural variants separately from the 64 case totals.
