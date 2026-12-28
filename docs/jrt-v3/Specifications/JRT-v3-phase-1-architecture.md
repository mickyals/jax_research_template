# JRT v3 · Package architecture

**Phase 1   /   28 December 2026   /   Proposed boundaries for the reviewed branch**

## 1. Separate scientific decisions from execution

**Recommendation.** Give `jrt.experiment` responsibility for turning a scientific declaration into a runnable experiment. Give `jrt.run` responsibility for executing the work it receives. Keep the data reader and numerical method independently usable.

Consider switching a six-hour station forecast from a table to a graph. The binding has to preserve station identities, publication cutoffs, forecast horizon and answer units. The training loop still needs batches, a step, validation and a stopping policy. This change should leave the loop untouched.

### What the proposal changes

| Previous design responsibility | Proposed home | Reason |
|---|---|---|
| Intent expressed through a reading and algorithm | `problem` | Declare the question before choosing a reader or model. |
| Views and transforms concentrated in the data pipeline | `representation` plus implementations in `data` and `ml` | Describe one mapping whether it is fixed, fitted or learned. |
| Evaluation under ML | `evaluation` | Compare a numerical solver and a network by the same answer keys. |
| One trainer handling the loop and numerical steps | `run` and `ml` | Isolate host effects from numerical updates. |
| Configuration, binding and execution under `run` | `experiment` and `run` | Validate and inspect the work before starting a run. |

### What stays settled

Preserve the frozen data model, independent estimators, component-owned state, a unified inspection view and the NNX-first numerical design. Keep the existing registry and its `_target_` convention. A direct solver remains a first-class fitting path.

**Keep the top layer small.** A new loss belongs in ML. A new metric belongs in evaluation. Either should plug into an existing experiment through registration alone when its inputs and outputs match existing contracts. Change the experiment package only when the way components must connect changes.

**Status.** This is a proposal for review. It supersedes the package placements suggested in the earlier architecture review where they differ. It preserves the scientific decisions. No implementation or repository change is included.

## 2. Proposed package tree

These are proposed homes under `src/jrt/`. Only `utils` and `datamodel` exist at the reference revision. Add a module when a consumer needs it. An entry in this table alone is insufficient reason.

| Directory | Proposed contents | Owns |
|---|---|---|
| `utils/` | registry, schema, hashing | Generic selection, validation and identity helpers |
| `maths/` | linalg, stats, sampling | Numerical primitives, domains and sampling kernels |
| `datamodel/` | attribute, table, spatial, network, access, dataset, _display | Catalogue, keys, constraints, declared relationships and bound observations |
| `geoscience/` | coordinates, domain operators | Physical conventions and reusable domain calculations |
| `problem/` | request, evidence, constraints, measure | Answer identity, estimand, admissibility and population |
| `representation/` | mapping, composition, guarantees | Index correspondence, layouts, units, encoding and decoding requirements |
| `plotting/` | figures, presets | Figures from labelled data or arrays |
| `data/` | stores, items, views, transforms, fitted, splits, pipeline, module | Physical access, eligible reads, fitted preprocessing and iteration |
| `ml/` | modules, models, costs, estimators, optimisers, procedures, inference | Native numerical operators, fitting rules and model-specific use |
| `evaluation/` | alignment, metrics, reducers | Answer matching, weighting, aggregation and comparison |
| `run/` | execution, trainer, events, state, checkpoints, records, loggers | Host loop, stopping, snapshots, persistence and reporting |
| `experiment/` | config, binding, preparation, adapters, fitted, results | Public entry point, compatibility, construction, inspection and fitted answers |

**Outside the library.** Keep `experiments/<group>/<study>/` for research declarations, notebooks and extensions. Keep `tests/` at the repository root, with package tests, import checks and cross-package scenarios. Singular `jrt.experiment` is reusable library code. Plural `experiments/` contains research projects.

**Existing names.** Preserve `Dataset`, `BoundDataset`, `Network`, `Tree` and keyed access. Start with the public objects on the branch. The proposed mapping contract can begin as a single consumer test.

## 3. Enforce the dependency graph

This proposed matrix replaces part of the rule in `tests/architecture.py`. The current guard allows `run` to import `ml`. Capture the old rule first. Under the proposal a consumer may directly import only the JRT packages in its row.

| Level | Consumer | Allowed direct imports |
|---|---|---|
| 0 | `utils` | None |
| 0 | `maths` | utils |
| 0 | `datamodel` | utils, maths |
| 1 | `geoscience` | utils, maths, datamodel |
| 1 | `problem` | utils, maths, datamodel |
| 1 | `representation` | utils, maths, datamodel |
| 1 | `plotting` | utils, maths, datamodel, geoscience |
| 2 | `data` | utils, maths, datamodel, geoscience, representation |
| 2 | `ml` | utils, maths, geoscience, representation |
| 2 | `evaluation` | utils, maths, datamodel, problem |
| 3 | `run` | utils |
| 4 | `experiment` | utils, maths, datamodel, geoscience, problem, representation, plotting, data, ml, evaluation, run |
| 5 | `experiments` | All library packages |

### Enforcement rules

- Apply the allowlist to explicit imports, including relative imports, package initialisers, local imports and type-checking blocks. Reject cycles at module level even within an allowed package. Keep the library independent of research folders.
- `run` accepts a prepared job through its own narrow interfaces. Adapters in `experiment` supply the concrete iterator, numerical step, metric reducer and snapshot providers. Runtime calls to those objects require no reverse import.
- Keep JAX and NNX out of catalogue, problem and mapping declarations. Limit JAX exceptions outside ML to `data/pipeline.py` and the domain, MCMC and Langevin sampling modules in `maths`. Only `ml` imports those JAX sampling kernels. Keep worker imports free of device runtime initialisation.
- Keep registry lookup explicit. Lazy imports and extension registration must respect the same boundaries. Static checks alone cannot verify dynamic loading.

**Main trade-off.** Passing behaviour into `run` requires a small amount of adapter code. It makes the host loop testable with a finite iterator and an ordinary callable, without a dataset backend or accelerator.


## 4. Trace a forecast through the packages

**Question.** At 09:05, estimate mean temperature six hours ahead at every eligible station using the previous 24 hours of observations. Score stations equally. Assume a fixed station catalogue and known coordinates.

| Responsibility | What crosses the boundary |
|---|---|
| `datamodel` describes the archive | Observation keys distinguish station, valid time and revision. Publication time identifies when a revision became available. |
| `problem` specifies the request | Answer key is station, issue time and target time. The 15:05 reference is for scoring. A 09:15 publication cannot inform the 09:05 prediction. |
| `representation` describes two alternatives | An ordered station table or a graph with four nearest neighbours. Both retain the row-to-station map. The graph declares distance, tie handling and edge direction. |
| `experiment` binds the choice | Match variables and units to the catalogue. Derive the reading, split policy, eligible revisions, required shapes and output mapping. Reject contradictory declarations. |
| `data` supplies readings | Use the latest eligible revision per observation, apply the history policy, fit statistics on training records and yield arrays with keys and masks. |
| `ml` computes | A table model or graph model returns one scalar per retained station. The supervised update can be shared when both supply aligned predictions and references. |
| `evaluation` judges the answer | Decode to physical units, align by answer key, then compute each station’s mean squared error. Take the square root of the mean of those station errors. |
| `run` controls execution | Iterate, request validation, save consistent progress and report results using the behaviour supplied by the experiment. |

### The comparison that catches a silent change

Station A has 100 eligible predictions, all with zero error. Station B has one prediction with error 10 degrees. Equal-station RMSE is `sqrt((0 + 100) / 2) = 7.07` degrees. Equal-observation RMSE is `sqrt(100 / 101) = 1.00` degrees after rounding.

**Changing representations.** Hold the station population, available evidence and output keys fixed when comparing the two views. If the graph exposes neighbouring readings the table model could never access, record a change of evidence too. A new source of information can otherwise look like an architectural improvement.

**Implication.** The problem chooses the population. The evaluator implements that choice. A trainer averaging batch scores cannot recover either definition in general. If the training objective weights observations differently, record that choice explicitly. Report counts and the policy for stations with no eligible references.

## 5. Put each operation in one place

### The representation boundary

A mapping declaration states what enters, what leaves, which identities correspond and what can be recovered. Place its implementation where its dependencies live. The experiment resolves those choices once and records where each stage runs.

| Operation | Implementation | State and reuse |
|---|---|---|
| Table to grid | `data.views` applies the declared index map | Retain axes, missing positions and inverse key map. No fitted weights. |
| Price standardisation | `data.fitted` estimates statistics and a transform uses them | Fit once on permitted training records. Persist the statistics for decoding. |
| Learned encoder | `ml.modules` supplies the NNX computation | Frozen or trainable according to the procedure. Include the fitted encoder when serving predictions. |
| Field basis | `maths` evaluates basis functions and `ml` estimates coefficients | Retain the basis convention and fitted coefficients together. |

**One transformation, one application.** The fitted result records how to accept raw input and decode an answer. An already encoded batch carries its layout identity so the adapter can reject incompatible input or skip a completed stage. A log transform that changes the recovered mean requires an explicit scientific decision.

### The fitting boundary

The cost states the criterion. An estimator supplies the requested value or derivative. A numerical `TrainerModule` performs one logical update. The host `Trainer` advances counters, handles validation and manages the execution budget. A closed-form solver receives its data through a direct fitting job and bypasses the loop.

A supervised preset can supply a default estimator. An explicit `algorithm.procedure.estimator` replaces that default. For persistent energy training, the estimator owns the negative chains, the sampler advances them and the module consumes the gradient once. Record the approximation. Do not label a surrogate as a measured likelihood.

### The registry boundary

Keep registries with the packages that own their components. `experiment.config` resolves all selectors, including named roles and lists, before any factory runs. Use deferred callables where dimensions or random streams arrive during preparation. Repeated declarations create separate instances. A composite factory creates intentional sharing.

## 6. Own state locally and restore it together

**Who sees the whole run?** The prepared experiment knows the concrete components. It presents a read-only state summary and supplies named snapshot providers to the run. The run controls when a consistent checkpoint is captured and published. Each provider knows how to restore its own state.

| Boundary | Owner | Required behaviour |
|---|---|---|
| Declaration | `experiment` | Validate names, units, output meaning and resolvable capabilities without constructing components. Record checks requiring data. |
| Preparation | `experiment` with providers | Bind the snapshot, fit preprocessing, construct objects and verify parameter ownership. Inspection leaves the next batch and random draws unchanged. |
| Logical step | `ml` | Coordinate estimator, sampler and optimiser updates. Return numerical measurements and counters. |
| Completed step | `run` | Apply due validation and stopping decisions. Capture providers at one boundary, then publish a complete checkpoint. |
| Restore | `experiment` and `run` | Verify settings, data and sharing layout. Reconstruct components and restore progress before asking for the next batch. |
| Fitted answer | `experiment.fitted` | Bundle the selected model, relevant transforms, key map and inference operations. Give the researcher only the supported capabilities. |

### Rules that constrain the implementation

- A tied weight used by an encoder and decoder has one logical state identity. Save its alias relationship. Two independent preparations must share no mutable weights.
- Preserve model statistics, optimiser moments, persistent particles, random stream positions, iterator progress, relevant buffers and stopping state wherever they affect continuation. Keep training and observational validation streams independent.
- Keep the best selection separate from the latest checkpoint. A failed save must leave the previous complete checkpoint usable. The persistence backend belongs behind `run.checkpoints`. Numerical providers handle their own state formats.

**Replay check.** At step 4,000 an energy estimator using 20 transitions per chain per step has advanced each chain 80,000 times. Restore and compare step 4,001 with uninterrupted execution, including batch keys, particles, parameter updates and counters. Report any limit on replay imposed by the data source or runtime.

**Failure boundary.** An invalid declaration produces a diagnostic before logging starts. An execution failure closes the active record with its error. A fitted export carries enough to answer its declared question. Full continuation needs the checkpoint.


## 7. Move responsibilities in a controlled order

**Baseline.** The [pinned branch tree](https://github.com/mickyals/jax_research_template/tree/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/src/jrt) contains `utils` and `datamodel`. The implementation already covers declarations, key lookup, binding and relationship checks. Inspect actual callers before adding a missing guarantee.

| Branch or earlier draft | Proposed disposition |
|---|---|
| Layer 0 registry, schema and hashing | Retain implementation and tests. Keep the factory and configured-function distinction. |
| Network, Tree and bound tables | Preserve independent link IDs, legal network loops and tree constraints. Exercise the existing objects against KEY-01 to KEY-03. |
| Planned maths, geoscience and plotting | Preserve domain primitives and plotting. The experiment supplies figure callbacks to the runner. |
| Reading, views and transforms in data | Move scientific eligibility to `problem` and mapping declarations to `representation`. Keep reads, split construction and fitted data transforms in `data`. |
| Planned ML costs and procedures | Keep numerical fitting in `ml`. Make estimators selectable. Move the host loop and checkpoint publication to `run`. |
| Planned ML evaluation | Move alignment, metric definitions and whole-split reductions to `evaluation`. Allow ML to emit numerical contributions through prepared adapters. |
| Planned run configuration and runner | Move config validation, compatibility, construction and fitted result assembly to `experiment`. Keep execution, logging, callbacks, checkpoint publication and progress in `run`. |
| Experiment folders and tests | Keep them outside the library. Research projects depend on public packages. Library code never imports a project. |

### First integration sequence

1. Reproduce Layer 0. Test declarations and bound endpoints separately. A useful first view exercise is to recover the notebook digit after vector, image and coordinate conversions.
2. Bind a small regression declaration to a real iterator. Fit a direct solver, decode and score by key. This checks binding, execution and reporting without an iterative trainer.
3. Add the iterative path, then compare it with the direct fit. Add state inspection and deterministic continuation before introducing persistent estimators.
4. Exercise the remaining cases in section 8. Expand packages only when a case needs the behaviour.

**Compatibility.** Preserve the candidate’s user-facing preparation and run workflow. Route convenience calls through the experiment entry point. Avoid re-exporting the experiment from `jrt.run`, which would introduce a cycle.

## 8. Review the architecture against eight cases

These are proposed checks for the package boundaries. The examples describe what a future implementation should demonstrate.

| Experiment | Evidence that the boundary works |
|---|---|
| 1. Linear regression | Replace the procedure only. For training pairs (0, 3), (1, 5), (2, 7), predict 11 at 4 within 0.0001. Keep the held-out answer out of stopping decisions. |
| 2. Housing MLP | Train in standardised space. A prediction of 0.5 with mean 400,000 and scale 50,000 decodes once to CAD 425,000. |
| 3. Digit probabilities | Use logits for the loss and labelled probabilities for the answer. Changing the reader preserves image and class identity. |
| 4. Station forecast | Reorder node data, edges and keys together. Verify keyed equivariant predictions, publication cutoff and the requested station weighting. |
| 5. Forward heat problem | Generate interior coordinates without adding observations or trainable coordinate state. Check derivatives on the known field. |
| 6. Inverse heat problem | Introduce one adjustable log diffusivity. Score temperatures by point and the recovered coefficient once per system. |
| 7. Adversarial training | With five discriminator updates and one generator update per step, 100 logical steps yield 500 and 100 updates respectively. |
| 8. Energy model | Continue persistent chains through a checkpoint. Independent evaluation cannot advance the training chains. |

### Architectural checks

The dependency table must be acyclic. The host runner must execute a supplied job without importing any Layer 2 package. A declaration must be inspectable without constructing a model or opening a store. The same problem must be usable with two representations where their evidence and answer contracts agree.

**What moves into Phase 2.** Specify the reading with keys and masks, the prepared job supplied to the runner, the numerical step result, the snapshot provider and the keyed fitted answer. Each needs one producer, named consumers and explicit failure behaviour.

### Basis and scope

This proposal uses the [v3 design, sections 3–8 and 10–11](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/docs/jrt-v3-design.md), [build map](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/docs/build-map.md) and [registry source](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/src/jrt/utils/registry.py) at `ce7c1cf`. The frozen foundation governs identity. The mathematical framework informs the proposed separation of problem, mapping, numerical method and host.

**Phase 1 ends here.** Package ownership, import directions and migration are specified for review. Phase 2 defines signatures, configuration schemas and adapter contracts. No implementation tests are claimed.
