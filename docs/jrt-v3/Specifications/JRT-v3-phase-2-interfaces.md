# JRT v3 · Interface specification

**Phase 2   /   Draft 2   /   22 December 2026**

## 1. Run an experiment from a declaration

**Design status.** These are proposed calls, records and failure rules for the Phase 1 package architecture. The companion JSON Schema and YAML examples are usable for design validation. The JRT methods and example registry entries await implementation.

A researcher can run a declaration immediately or inspect the exact objects that will participate. Both paths use the same preparation logic. Import `Experiment` and `Fitted` from `jrt.experiment`. The following is proposed notebook usage.

```python
study = Experiment.from_config(
    "JRT-v3-phase-2-examples.yaml", name="housing_mlp"
)
report = study.validate()
prepared = study.prepare()
prepared.describe()
prepared.state_summary()
run = prepared.run()
prices = run.fitted.predict(houses)["prediction"]
```

| Proposed signature | Observable contract |
|---|---|
| `Experiment.from_config(source, *, name=None) → Experiment` | Accept a path or one parsed mapping. Select one YAML document by unique name. Parse and snapshot settings without reading a dataset. |
| `study.describe() → Description` | Return declarations, defaults that can already be resolved and outstanding dependencies. |
| `study.validate() → Report` | Collect structural and static compatibility issues. Construct no components and start no logger. |
| `study.prepare() → Prepared` | Validate again as needed, bind data and initialise fresh live components. Invalid declarations fail before construction. |
| `study.run() → Run` | Equivalent to preparing afresh and executing once. Each call gets independent mutable state. |
| `study.resume(path) → Run` | Restore a compatible training checkpoint into a fresh execution. Preserve its progress and record the parent checkpoint. |

**Navigation.** Sections 2–3 define configuration. Sections 4–8 specify the five boundary contracts. Sections 9–10 cover errors, extension points, migration and verification.

## 2. Configuration and the Python entry point

Use the same scientific fields from Python or YAML. A new declaration takes an immutable snapshot of the supplied settings. This signature uses the current schema version. A Python factory may replace a selector at a compatible slot if it supplies a construction contract.

```python
Experiment(*, name, seed, precision, tol=0.0, tier, data, problem,
           representation, algorithm, evaluation, monitor=None)
```

**File format.** Validate each parsed document against `JRT-v3-phase-2.schema.json` using JSON Schema Draft 2020-12. Require `schema_version: 3.0-draft.2`. Use safe YAML with string mapping keys and reject duplicates before conversion. A file with several documents requires an explicit name. Reject unknown or repeated names. The examples use tier 1 for small checks.

| Field | Meaning and required content |
|---|---|
| `name`, `seed`, `precision`, `tier` | Nonblank study name, unsigned 32-bit seed, float32 or float64 and tier 1, 2 or 3. Check effective precision before fitting. |
| `tol` | Optional finite nonnegative comparison tolerance, independent of precision. Record the effective experiment value and each applicable component value. An explicit component override, including zero, wins. See the [M08b amendment](../../jrt-v3-design.md#comparison-tolerance). |
| `data` | Dataset selector, split selector and positive batch size. An optional sampler selects source items. Optional bindings map logical names to catalogue names. Derived values require an explicit operation. |
| `problem` | Evidence selector, one or more named requests and optional constraints. Each request gives the quantity, ordered key fields and estimand. Declare measure and unit where relevant. |
| `representation` | Input selector and optional target transforms keyed by request name. Missing transforms leave values in their declared space. Decoding a model output remains explicit in the resolved plan. |
| `algorithm` | Model, cost and procedure. Use named roles when multiple models or costs participate. See section 3. |
| `evaluation` | Split and named metrics. Each entry binds one metric selector to one answer. Generation can declare positive draws and a separate sampler. |
| `monitor` | Optional lists of callback, logger and figure selectors. The host receives resolved callbacks. |

**Two sampling slots.** `data.sampler` selects from permitted records. For the inverse heat experiment it allocates 16 initial, 16 boundary and 32 interior observations. `algorithm.procedure.estimator.sampler` generates 256 independent interior coordinates for the residual. These points do not count against the 64 observed records. Changes to the sampling law require a check against the target measure.

**Meaning of a key.** In the inverse heat case the field request uses `[system_id, x, t]` and the coefficient uses `[system_id]`. A request name routes a result. Its key identifies each result within that request. The two requests need no shared row count.

## 3. Resolve components and choose a fitting path

A selector is a mapping with `_target_` and explicit options. The schema checks the outer document and built-in procedure shapes. Each component registry checks its own options against its signature. This lets authors add registered components without editing the document schema.

### Configuration rules

| Slot | Resolution and rejection rules |
|---|---|
| `model` or `models` | Supply exactly one form. Singular creates role `default`. Multiple named models require explicit update groups with a trainer. |
| `cost` or `costs` | Supply exactly one form. The shorthand `loss` plus optional `penalties` resolves to empirical risk. A full selector permits equation residuals and likelihood criteria. |
| `procedure` | A least-squares job can select QR or normal equations. A trainer requires a module, exactly one budget and exactly one update form. Custom procedures declare which job they supply. |
| `optimiser` or `updates` | A single optimiser selects the sole model’s adjustable state. An update list selects a model role, optional narrower filter, optimiser and optional schedule per entry. |
| `estimator` | Bind to the procedure independently. A documented module preset may supply a default. Validate the returned quantity and variable selection before training. |
| `checkpoint` | Optional positive step interval. Selection requires both a validation monitor and min or max mode. The metric and validation split must exist. Test selection is forbidden. |

### Same problem, different procedure

In `housing_linear` replace only `algorithm.procedure` with the following mapping. Keep the design, intercept, data and evaluation population fixed. This change exercises the iterative path. The epoch budget by itself makes no accuracy guarantee.

```yaml
_target_: trainer
module: {_target_: supervised}
optimiser: {_target_: adam, learning_rate: 0.001}
max_epochs: 100
```

**Runtime binding.** A proposed model factory accepts `(input_spec, output_spec, rngs)` followed by declared options. A configured function retains these leading arguments for preparation. A native NNX constructor can sit behind that adapter. The runner never imports NNX. A direct solver requests the design and response without instantiating an optimiser.

**Resolution order.** Inspect every selector, role reference and allowed child link before invoking factories. Store canonical names and effective options. Traverse role maps and lists in the consuming configuration layer. Defer runtime arguments such as input specification, output specification and random streams until preparation. Reject ambiguous duplicate declarations.


## 4. Reading · Keep identities through batching

**Producer.** The experiment binds the request to the catalogue. The data module materialises eligible readings. **Consumers.** The experiment adapter passes numerical inputs to ML and retains the information needed to attach answer keys during evaluation.

```text
bind(problem, representation, catalogue) → ReadingPlan
data.setup(plan, *, stage, snapshot) → DataAccess
access.batches(split, *, epoch) → BatchStream
stream.next() → Reading or end of iteration
```

| Record field | Contract |
|---|---|
| `ReadingPlan` | Selected logical fields, source bindings, fit and inference eligibility, reference access, target keys, layouts, transforms and training partition. |
| `Reading.inputs` | Named arrays or nested arrays. Record feature order and leading item axes. Independent groups can have different leading sizes. |
| `Reading.references` | Values grouped by request or constraint term. Optional for unlabelled or generated cases. Never concatenate held-out answers into predictor inputs. |
| `Reading.keys` | Ordered column arrays per group. A source key, forecast key and generated draw key may all differ. Retain the declared relation or a reversible alignment map. |
| `Reading.masks` | Boolean validity by group and logical position. True means eligible. If absent, every position in that group must be valid. Preserve reasons for exclusion in metadata. |
| `Reading.meta` | Snapshot, split, layout identity, units, and any time, revision or grouping metadata needed for alignment. Keep string keys off the compiled numerical path unless encoded explicitly. |

### Forecast example

At issue time 09:05, a six-hour forecast requests 15:05. Select the latest revision available by 09:05. A reading published at 09:15 is ineligible even when its measurement time is earlier. The graph can reorder stations internally if the inverse map restores the original keys.

A padded position contributes zero weight. A zero temperature remains a valid value. An unexpected missing target at inference is harmless when references are optional. A required training group with no eligible contributions fails before its update unless a declared skip policy applies. A skipped group cannot silently advance its optimiser.

**Failure.** Detect missing catalogue fields during validation. Detect ambiguous revision matches, incompatible masks and duplicate unqualified observation keys at the earliest stage with records available. A repeated sample needs an occurrence index in its batch map.

## 5. Prepared job · Keep the host independent

**Producer.** The `jrt.experiment` adapter assembles a job implementing the runner’s interfaces. **Consumer.** `jrt.run` invokes that behaviour. It needs no imports from data, ML, evaluation or experiment packages. The job can carry live component references privately.

```text
prepared.describe() → ResolvedDescription
prepared.state_summary() → StateSummary
prepared.run() → Run
prepared.close() → None
execute(job, *, resume=None) → ExecutionRecord
```

| Host-facing operation | Contract supplied by the adapter |
|---|---|
| `job.kind` | Either `direct` or `iterative`. Both supply evaluation, export and cleanup. The host dispatches once on this field. |
| `job.solve() → FitReport` | Direct only. Consume the permitted design and response, fit once, and expose the fitted state. No optimiser or training loop. |
| `job.batches(epoch) → Iterator` | Iterative only. Request ordered training batches. The iterator reports exhaustion and supports the declared continuation policy. |
| `job.step(batch) → StepResult` | Iterative only. Carry out one logical transition. The adapter keeps input and output alignment details local. |
| `job.evaluate(split) → MetricReport` | Evaluate a permitted split with separate random streams. The host checks the schedule and selection policy. |
| `job.providers() → Providers` | Named owners for checkpoint capture and restoration. The host contributes its own progress and selection state. |
| `job.export() → Fitted` | Export the selected inference state and necessary transformations. `job.close()` releases readers and temporary resources. |

**Host control.** `Trainer.fit(job, *, progress) → FitReport` drives iterative execution. Progress contains the budget, current counters and stopping state. A fit report records termination reason, final counters and selection reference. The job carries schedule and evaluation settings as resolved data. An execution record adds status, measurements and artifact references. Observational callbacks receive `on_event(event)` with read-only progress. State changes require an explicit control policy.

**Lifetime.** A preparation starts ready. A run consumes it even if the run fails. Closing is idempotent. A closed or consumed preparation rejects a second execution. Inspection cannot advance the iterator, numerical state or any random stream. A fitted result must remain usable after cleanup.

**Order.** Prepare first. Open the run record only after binding succeeds. Fit, validate, select, evaluate the designated final split and export. The adapter converts the host record into the public `Run`. Always close execution resources. Where final evaluation needs the best model, preserve the latest resumable state before switching.

## 6. Numerical step · Make updates explicit

**Producer.** The numerical module owns the order of computations. Component owners retain live state. **Consumer.** The job adapter exposes a small result to the trainer. The trainer controls the budget, reporting cadence and checkpoint boundaries.

```text
estimator.estimate(request, context) → Estimate
module.train_step(batch, streams) → StepResult
module.eval_step(batch, streams) → EvaluationOutput
```

An estimate identifies its target and its form. A differentiable scalar may be differentiated once by the module. A parameter gradient is already an update input. Match its identities, shapes and dtypes to the selected variables. A gradient surrogate cannot be reported as a measured likelihood.

| StepResult field | Meaning |
|---|---|
| `status` | Completed or skipped. A completed result advances the host step by one. A skip records its reason and consumed observations, with no optimiser advance. |
| `updates` | Nonnegative count by update rule. Update groups own independent schedule counters. |
| `draws` | Counts by stream or sampler and named units, such as transitions per chain. Counts describe work. Replay needs the stream positions or equivalent reconstruction. |
| `statistics` | Named scalar contributions, counts or mergeable totals, with explicit reductions. Buffer device values until a reporting or control boundary. |
| `diagnostics` | Optional numerical flags and summaries. Values needed for control must be checked before publishing a checkpoint or accepting the affected result. |

### What counts as one step?

- **Supervised.** Compute a paired loss, estimate the gradient and apply one update. The callable loss convention accepts `y_true` and `y_pred` before configured options.
- **Heat.** Evaluate coordinate derivatives using a callable field, average each term separately, then differentiate with respect to adjustable parameters. Generated points consume their own stream.
- **GAN.** Reuse one real batch for five discriminator updates followed by one generator update. Each substep draws fresh noise. Preserve the inactive parameter group.
- **Energy.** Move 64 persistent chains by 20 transitions each. Hold generated coordinates fixed while estimating the parameter gradient, then apply it once.

**EvaluationOutput** carries keyed alignment indices, predictions or required metric contributions and masks. Evaluation must preserve the training state and its random streams.

**Budget.** An epoch ends when its iterator exhausts. A step limit counts completed logical steps across epochs. Reject epoch budgets for unbounded streams. Fail on an exhausted epoch with no completed update unless the stopping policy already terminated the run.


## 7. Snapshots · Restore one consistent boundary

**Producer.** Each state owner exposes a provider through the experiment adapter. **Consumer.** The host checkpoint service captures every provider at the same completed boundary. The unified view gives access to existing state without creating a second mutable copy.

```text
provider.describe() → StateEntries
provider.capture() → Snapshot
provider.check(snapshot) → Report
provider.restore(snapshot) → None
checkpoint.save(manifest, snapshots) → CheckpointRef
checkpoint.load(ref) → ManifestAndSnapshots
```

| Record | Required fields and rules |
|---|---|
| State entry | Stable owner ID and local name, aliases, shape, dtype, phase-specific writers, lifetime and export policy. Use live identity to detect shared variables within one preparation. |
| Snapshot | Provider ID, format version, payload and reconstruction metadata. Protect captured values from later mutation until writing finishes. |
| Manifest | Resolved settings and component versions, data fingerprint, partitions, transform identity, precision, stream derivation, progress, provider inventory and replay capability. |
| Progress | Epoch, completed logical steps, per-rule counts, next unread position, validation schedule, best reference and score, patience, pending controls and relevant partial totals. |

### Capture and recovery

1. Complete all substeps. Apply due validation, scheduler and stopping decisions. A half-completed GAN step is never a resume point.
2. Capture the model, mutable statistics, optimiser, fitted preprocessing, estimator state, streams, iterator and host progress. Save each shared variable once and preserve its aliases.
3. Write a new checkpoint. Publish the latest pointer only after a successful complete write. Keep the best selection independently addressable. Use a data-only format with explicitly supported versions.
4. On resume, check every provider and the data snapshot before changing live state. Restore into a fresh preparation. If any restore fails, discard that preparation. Do not consume an input batch to inspect it.

**Exact continuation.** For the energy case, step 4,000 implies 80,000 transitions per chain. Compare the next batch, random draws, chain positions, gradient and update with uninterrupted step 4,001 under deterministic conditions. Preserve prefetched data or reconstruct its order. If exact replay cannot be supported, reject exact resume and permit a separately labelled fresh run from selected weights.

## 8. Keyed answers · Separate fitting from use

**Producer.** The experiment assembles the fitted component, decoding, any required sampling mechanism and per-request key maps. **Consumers.** A researcher and the evaluator call the same answer path. Report capabilities in the fitted description.

```text
Fitted.load(path) → Fitted
fitted.save(path) → ArtifactRef
fitted.predict(evidence) → Answers
fitted.sample(n, *, seed, context=None) → Answers
fitted.energy(points) → Values
run.fitted, run.predictions, run.metrics, run.history, run.artifacts
```

| Result | Public guarantee |
|---|---|
| `Answers[request]` | Key columns in declared order, values, validity, unit and layout or class labels. Each valid key occurs once within a request. Distinguish generated draw indices from observed case IDs. |
| `run.fitted` | Selected state and transforms, available after cleanup. Unsupported operations raise a capability error. A sample call uses its explicit seed and records the sampler configuration. |
| `run.predictions` | Keyed final answers where retained. Use an absent result with a stated retention reason when predictions were streamed away. |
| `run.metrics` | Namespaced scores with numerator or other sufficient statistics where available, population, eligible counts, exclusions and evaluation split. |
| `run.history` and `run.artifacts` | Ordered reports with step and update counters. References identify the manifest, fitted export and any retained checkpoints. |

### Evaluation contract

`align(answers, references, request)` matches valid keys and checks units. Duplicate or missing required matches fail unless an explicit coverage rule permits exclusions. A distributional comparison consumes two populations. It must not join generated draw IDs to unrelated observation IDs.

`reducer.update(contribution)` accumulates evidence. `merge(other)` combines compatible summaries. `finalize()` produces the metric once. An exact metric requiring every score declares a collection strategy. Masked padding contributes neither value nor weight.

**Applying the heat result.** A prediction call can request multiple points in one system. Its field answer has one row per point. Its coefficient answer contains a single positive scalar under the system ID. Score that coefficient once, even if a presentation table repeats it across all points.

**Worked example.** For equal station weighting, compute each station’s MSE over all its eligible forecasts, average those MSEs, then take a square root. A station with 100 zero errors and one with a single error of 10 give RMSE 7.07. Equal observation weighting gives 1.00 after rounding. Never average the two batch RMSEs.

## 9. Diagnostics and extensions

**One issue format.** `Issue(stage, code, path, message, expected, actual, hint)` uses a stable code and a path into the original declaration or the relevant runtime record. Sanitize values and omit credentials. A report exposes errors, warnings and deferred checks. Warnings require visibility. A deferred check must name its next validation stage.

| Stage and example code | Trigger and response |
|---|---|
| Parse · `CONFIG_SOURCE` | Malformed YAML, duplicate keys or ambiguous name. Raise a configuration error with source location before a declaration exists. |
| Validate · `CONFIG_SHAPE` | Both budgets supplied, an empty request key or a test monitor. Show the conflicting paths and the allowed forms. |
| Validate · `REGISTRY_OPTION` | Unknown selector, option or missing argument. Report valid alternatives using the component registry. Collect independent failures together. |
| Validate · `INCOMPATIBLE` | A known nonlinear model paired with least squares, a missing answer role, or a likelihood estimator receiving the wrong criterion. Fail before construction. |
| Prepare · `BINDING` | Unavailable evidence, absent coordinate mapping, unresolved units or unsupported precision. Close any opened sources. |
| Prepare · `STATE_CONFLICT` | Missing update target or overlapping writers on a shared variable. Show the canonical variable and both selections. |
| Execute · `STEP_FAILED` | Misaligned masks, no eligible required records or an invalid numerical result. Mark the active run failed. Preserve the last valid checkpoint. |
| Restore · `RESUME_MISMATCH` | Data, provider, alias or progress metadata differ. Explain the mismatch before applying the snapshot. |
| Inference · `CAPABILITY` | The fitted result lacks the requested operation. Return the supported operation names in the error. |

### Extension without a new runner

A custom registered component publishes its required input roles, output meaning, build arguments, state and permitted effects as applicable. An explicit Python factory also needs a fresh-construction policy. A prebuilt mutable object belongs to one preparation. Mark unreconstructible declarations before saving or asking for replay.

The Layer 0 registry validates options and resolves child selectors. Experiment adapters handle lists, references and cross-component compatibility. A callable that requires a new host operation needs a deliberate contract revision.

## 10. Migration and coverage

**Companions.** The schema defines one parsed document. The YAML file contains eight named documents. The selectors reference illustrative catalogue and component entries. Implementations must register them before these cases can execute. Tier 1 examples make no research claims.

| YAML document | Change from the first API candidate |
|---|---|
| `housing_linear` | Declare house ID, the mean and CAD explicitly. Select a direct QR fit. Section 3 supplies a trainer substitution. |
| `housing_mlp` | Bind each metric to the declared prediction. The validation monitor selects minimum RMSE in CAD after decoding. |
| `digit_probabilities` | Require a probability answer by digit ID. Preserve the class vocabulary. Use logits for the loss and apply softmax once for answers. |
| `station_forecast` | Use the Phase 1 equal-station evaluation example. Retain observation weighting for the training criterion. Record this deliberate difference. |
| `forward_heat` | Move the collocation sampler into a residual estimator. Draw 256 points, separately from 32 initial and 32 boundary observations. |
| `inverse_heat` | Declare separate field and coefficient keys. Use 16 initial, 16 boundary and 32 interior observations per step. The coefficient reference is for synthetic evaluation only. |
| `digit_generation` | Name the two model roles, costs and update selections. Step order belongs to the adversarial module. Compare generated and observed populations. |
| `point_generation` | Use a gradient module with an explicit persistent estimator. Separate training chains from the evaluation sampler. |

### Defaults and evidence

Stateless input mappings may be reused. Fit vocabularies and normalisation only on eligible training records. A monitor runs at each finite epoch end unless an explicit validation step interval is supplied. Require such an interval for monitored unbounded streams. On ties keep the earlier best. Without a monitor, export the final successful state.

The eight examples passed the structural schema and selected cross-reference checks. Fifteen deliberately invalid configurations failed structural validation. These checks exercise the document format. Runtime behaviour, numerical convergence and checkpoint replay require implementation tests.

**Schema boundary.** A misspelling inside an arbitrary registered component is a registry error. A metric that names an undeclared request fails validation with `INCOMPATIBLE`. Both errors can pass the structural schema. Load one document at a time and apply the full validation sequence before running it.

**Basis.** Phase 1 package architecture, the API candidate and the [Layer 0 registry](https://github.com/mickyals/jax_research_template/blob/aa239f92b0fff51e4c98a8b8e0d9733326369d28/src/jrt/utils/registry.py) at `aa239f9`. Phase 3 turns these contracts into acceptance cases.
