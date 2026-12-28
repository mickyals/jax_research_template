# JRT v3 · Design and implementation review

**JAX Research Template  /  28 December 2026  /  Prepared for Mickell Als**

From one keyed observation to a fitted model. A single reading edition of the frozen data model, the four proposed JRT phases and all eight configuration examples.

**Review copy.** Start at docs/jrt-v3/README.md. Use the reformulation brief to compare the proposal with the checkout. Your request sets the scope.

## Contents

**Start with the change you want to make.** To judge everyday use, read the housing comparison and inspect the complete configuration. To review the design in order, follow the chapters below. Page references refer to this PDF edition.

| Chapter | What to inspect | Pages |
|---|---|---|
| [Project review](#r01--what-should-change-between-projects) | The user workflow, a grid calculation, a two-file experiment and the findings. | 3–7 |
| [Frozen data model](#f01--collections-and-observations) | Keys, observations, missingness, relations, views and reconstruction. | 8–11 |
| [1 · Architecture](#p101--separate-scientific-decisions-from-execution) | Package roles, allowed imports, registry ownership and migration. | 12–19 |
| [2 · Interfaces](#p201--run-an-experiment-from-a-declaration) | The public API, configuration, binding, fitting, state and answers. | 20–29 |
| [3 · Acceptance](#p301--what-counts-as-a-pass) | The 64 cases, reference calculations and evidence standards. | 30–39 |
| [4 · Implementation](#p401--build-one-working-path-first) | The 16 milestones, beginning with M00 and ending with the M15 rerun. | 40–49 |
| [Eight declarations](#e01--direct-price-regression) | One complete YAML document per example, in RUN case order. | 50–57 |

### Short routes through the design

- **Everyday setup.** [Change one file](#r03--one-study-two-files-one-model-change) · [Inspect the MLP](#e02--neural-price-regression) · [Check the fitted output](#p208--keyed-answers--separate-fitting-from-use).
- **Execution.** [Choose a procedure](#p203--resolve-components-and-choose-a-fitting-path) · [Follow the trainer](#p205--prepared-job--keep-the-host-independent) · [Inspect a step](#p206--numerical-step--make-updates-explicit) · [Check recovery](#p308--state-and-recovery--prove-continuation).
- **Review and handoff.** [Read the findings](#r04--what-the-review-established) · [Take the specification to Codex](#r05--take-the-specification-directly-to-codex) · [Inspect M00](#p402--protect-the-baseline-and-graph-identity) · [See the first fit](#p404--reach-the-first-usable-experiment).

### How to read the status labels

The foundation records the agreed definitions. R01–R05 give commentary. See the companion architecture update for the digit example and branch review. P1–P4 contain the proposed specifications. In each phase, local section numbers refer to that phase. E01–E08 reproduce the eight named YAML examples. Earlier API drafts remain in the review archive for comparison only.

## R01 · What should change between projects?

**A researcher should be able to change where the data live, how a model sees them, or how it fits, and tell exactly which scientific decision changed.** This is the practical test of the JAX Research Template.

Start with the question. For each house, estimate its mean price in Canadian dollars using only the permitted features. The same house must receive the same key when a file is reordered. A new architecture may change the predicted price. It must still answer for the right house, in the right unit, on the same evaluation population.

### What the configuration has to say

| Decision | In the housing study | Who acts on it |
|---|---|---|
| What is one item? | A house in this snapshot, identified by `house_id`. | The catalogue declares the key. The reader preserves it. |
| What may the model see? | Area, bedrooms, location and age. The price is a training or scoring reference. | The problem defines eligibility. Binding resolves the fields. |
| How does it see them? | Numeric inputs and location indicators. Fit the vocabulary and scales on training houses. | The representation specifies the layout. The data pipeline materialises it. |
| What is fitted? | An MLP estimates a conditional mean under squared loss. | The model provides predictions. The numerical module computes updates. |
| What is reported? | Decoded prices in CAD, RMSE and MAE over held-out houses. | Evaluation matches keys. The fitted export preserves the transforms. |

### Where reuse comes from

**For a familiar source**, select the dataset, map names and choose a compatible model. **For a new format**, supply a reader that exposes the same catalogue and key guarantees. **For a new architecture**, register a factory with the input, output and state information that preparation needs.

The runner can then accept the same job interface in all three cases. The reusable part is the agreement about what crosses each boundary. A loader still needs to know how to read its storage format, and a researcher still decides what counts as admissible evidence.

**A useful first review.** Read the housing declaration at [E02](#e02--neural-price-regression), then the public calls at [P2.01](#p201--run-an-experiment-from-a-declaration). For each setting, ask whether changing it should also change the meaning of the answer.

## R02 · From six readings to one computation

**One row is one position in a single scan.** The key is the pair (east, north), in metres. Each cell below holds the recorded temperature in kelvin. This small example connects the frozen model to the proposed API.

| North / East | 0 m | 10 m | 20 m |
|---|---|---|---|
| 20 m | 291 K | **293 K** | 295 K |
| 0 m | 290 K | 292 K | 294 K |

The same six observations fit a table with columns `east`, `north` and `temperature`. The grid adds axis order and a complete index map. Connect adjacent horizontal and vertical positions and the graph has seven undirected edges. Retain the coordinates and units to reconstruct the grid. A continuous field between positions needs an interpolation rule or another model.

### How different is the reading at (10, 20) from its neighbours?

Take the root mean square difference from its three neighbours, weighting each equally. The result has one value per position. The original position keys survive even though the operation loses information about the individual temperatures.

```text
Centre                         293 K
Neighbours                     291 K      292 K      295 K
Squared differences              4 K²       1 K²       4 K²
Mean squared difference        (4 + 1 + 4) / 3 = 3 K²
Root mean square difference    sqrt(3) K, about 1.73 K
```

Equal neighbour weights are a scientific choice. The vertical neighbour lies twice as far away as either horizontal one. A derivative per metre would answer a different question.

### What can a declaration establish?

- **Accept the composition.** A mean of squared differences is nonnegative, so its square root has a valid real domain.
- **Reject it early.** Averaging over north first removes an axis required by this two-dimensional neighbourhood operation.
- **Defer a check.** Taking the reciprocal of the mean requires a nonzero value. A constant plate violates that condition at every position.

The same distinction guides `validate()` and `prepare()`. A known shape conflict can fail early. A value-dependent condition needs the relevant values. A reference calculation checks that the implementation computes the intended quantity.

## R03 · One study, two files, one model change

**Worked proposal for review.** The eight declarations select datasets by name. They leave physical file access to the selected component. Here is one way to make that last step visible without adding a new top-level field.

### 1. Point the study at a file

Use [E02](#e02--neural-price-regression) and replace its `data` block with this one. The Worked-example folder contains the complete example and two synthetic files. Both expose `sale_price_cad` as the catalogue name for the logical quantity `price`.

```yaml
data:
  dataset: {_target_: housing, path: houses-a.csv}
  bindings: {price: sale_price_cad}
  split: {_target_: random, train: 0.8, validation: 0.1, test: 0.1}
  batch_size: 64
```

The proposed `housing` registration would resolve a relative `path` beside the configuration file. The outer schema permits that option. Only a registration that declares it can use it. A bare `data.path` fails the existing schema. No source option has been added to the eight baseline declarations.

### 2. Change storage alone

Switch the filename to `houses-b.csv`. Both rows and columns move. Find `H0001` in both files. Its price is CAD 327,900 and it belongs to the training set. All 640 houses should match by ID. Use the supplied membership list for this comparison so the same 512, 64 and 64 houses stay in train, validation and test.

A random split over file positions can change the training population under reordering even with a fixed seed. The membership list is an independent reference for this example. The current YAML has no instruction to load that list.

### 3. Change architecture alone

Return to the first file. Change `algorithm.model.hidden_dims` from `[128, 128]` to `[64, 64]`. Hold the partition, feature order, transforms, optimiser, training budget, validation selection and metric definitions fixed. Expect the same answer keys and units. Values and scores may change.

**Why this comparison matters.** Comparing `housing_linear` with `housing_mlp` directly also changes the inputs, precision, target transform and procedure. That comparison measures two recipes together. The width edit isolates one architecture choice.

## R04 · What the review established

**The specification is internally traceable.** The checks below concern files, formulas and cross-references. Evidence that a JRT implementation satisfies the cases must come from a tested checkout.

| Checked in this edition | Result |
|---|---|
| Package graph | 12 library packages plus the research projects form an acyclic allowlist of 53 directed edges. The host imports only `utils` inside JRT. |
| Declarations | All eight configurations satisfy the Draft 2020-12 schema. Each of the 15 independent invalid edits fails schema validation. |
| Numerical examples | Independent calculations reproduce the direct and ridge predictions of 11 and 8, the price decode, class probabilities, station scores, heat derivatives, adversarial gradient, energy update and replay counts. |
| Delivery order | All 64 case IDs have exactly one primary milestone. The 15 invalid edits belong to CFG-02. The eight RUN cases are already included in the 64. All 16 milestones lead to M15. |
| Editorial correction | [P2.10](#p210--migration-and-coverage) now agrees with [P2.09](#p209--diagnostics-and-extensions) and CFG-05. A metric naming an undeclared answer fails static validation with `INCOMPATIBLE`. A missing physical mapping can surface during preparation as `BINDING`. |

### Three choices worth reviewing

**Source location · M04 and M07.** I would let each dataset registration declare its own locator. Test unknown options without opening a file, then test missing files at preparation. This keeps paths out of the scientific problem.

**Split identity · M04.** I would record partition membership by logical key when resolving a split. Reorder the source and compare the keys before comparing scores. KEY-03 covers values across layouts. Split membership deserves its own comparison.

**Edge direction · M09.** The forecast specifies four neighbours and `directed: true`. It leaves the sender convention implicit. I would send from each neighbour to the station being predicted. With the FC-02 fixture, D receives A, B, C and E. Check that direction explicitly. Reversing every edge can still pass a permutation test.

These recommendations are separate from the baseline requirements. The eight declarations, numerical thresholds and test counts remain unchanged.

## R05 · Take the specification directly to Codex

**Choose the scope.** For reformulation, start with the brief in `docs/jrt-v3/`. Review the existing code and the mathematical contracts before settling the architecture. The following example is for a later implementation request after adopting those choices.

```text
I adopt the agreed JRT v3 boundaries for this task. Implement M00
through M04 in this checkout, starting with the first incomplete
milestone. Read docs/jrt-v3/README.md and the active instructions first.
Preserve my existing work. Compare the current branch with the
reviewed revision. Follow the milestone dependencies, run the
assigned checks and report evidence, failures and unrun cases.
Show me the first end-to-end fit and the reloaded predictions.
```

M00–M04 reaches the first fit if you adopt the proposed boundaries. You can also delegate only the digit view in the architecture update. Specify any changes to the proposed import and endpoint rules. The complete collection includes the mathematical framework.

### What to look for in the first result

| Milestone | Demonstration |
|---|---|
| M00 | The original test baseline is recorded. The import guard catches an invalid dependency and a cycle independently. |
| M01–M03 | Graph identities survive a storage change. Validation has no construction side effects. The host can run plain jobs. |
| M04 | Select `housing_linear` by name, inspect the declaration, solve by QR, score held-out houses by key and reuse the fitted export after the source closes. |
| M05–M07 | If included, compare iterative and direct fits, demonstrate recovery, then inspect and reload the MLP with its fitted transforms. |

**What travels with the collection.** The mathematical framework, reformulation brief, handbook templates, starting records, architecture update, frozen definitions, four phases, schema, examples, milestones and evidence templates. Historical material stays compressed.

**Scope of this edition.** No implementation has been run or sent to Codex. A passed document check leaves the corresponding runtime evidence open.

## F01 · Collections and observations

**What does one item represent, and how would you find that same item if the data were stored differently?**

Start with a sentence. For a plate scanned once, one item is *one temperature reading at one position*. Its identity is the pair of east and north coordinates. Reordering the file should leave the temperature at that position unchanged.

### What exists?

```text
D = (C, R, K, M)
```

| Component | Definition | Plate example |
|---|---|---|
| C · Collections | Sets of distinguishable elements, including domains of admissible values | Readings, east coordinates, north coordinates, temperatures |
| R · Relations | Associations among elements of one or more collections. These include observed properties | Each reading has an east coordinate, a north coordinate and a temperature |
| K · Constraints | Conditions a valid instance must satisfy | At most one reading per coordinate pair in this scan |
| M · Semantics | Meanings, units, conventions and reference frames | Coordinates in metres from a common origin, temperature in kelvin |

A **declaration** specifies the kinds of items, relations, constraints and meanings. An **instance** supplies their actual members and observations. A declaration can be inspected before the source is available. Only an instance can establish whether the recorded values satisfy it.

### What is observed?

```text
x : Ω → V,    Ω ⊆ D₁ × … × Dₖ
```

- A **dimension** is a collection serving as an indexing axis. Its admissible indices can depend on other indices.
- An **index** addresses an element. A **coordinate** situates it in a reference domain. The same number can serve both roles.
- The **observation domain** Ω contains the actual addresses. The full Cartesian product describes possible addresses when the axes are independent.
- The **value space** V describes admissible outcomes. An outcome can be a scalar, category, vector, tensor, record or collection.
- The **observation function** *x* associates each complete address with one outcome. A repeat needs an identifying index or an outcome that preserves multiplicity.

## F02 · How does this become an m × n table?

Choose the **granularity** by completing *one row represents …*. Then name the attributes shared by those items. Let I be the item set and A the attribute set. For item *i* and the *j*th attribute, the cell holds one value from that attribute’s value space.

```text
m = |I|,    n = |A|,    X[i,j] = x(i,aⱼ) ∈ V(aⱼ)
```

Here *x* is the observation function and *X* is its tabular representation. A whole row belongs to a product of value spaces, so columns can have different types.

```text
x_row : I → ∏ (a ∈ A) V(a)
```

Count each declared key column once. An implicit row index adds no measurement column.

| Role | Meaning | Consequence |
|---|---|---|
| Item | Element described at the chosen granularity | A pixel or a whole image can be one item |
| Attribute | A property of an item | Its values can later serve as indices |
| Key | One or more attributes that jointly identify an item, or a declared indexing convention | Equal measurements do not imply equal identity |
| Relationship | Association within or across collections | A journey can be a link and an item with its own ID |
| Structure S | Organisation expressed by relations and constraints | Order, membership, connectivity and neighbourhoods can apply to rows or columns |
| Shape | Cardinality of each array axis | Shape alone cannot establish proximity, ordering or meaning |

The earlier notation (I, A, *x*, S) describes one collection through an item–attribute view. The general model accommodates several collections and the links between them.

**Granularity is a choice.** For an RGB image of height *H*, width *W* and *C* = 3 channels, we can count one item with *H × W × C* components, *H × W* pixels with three channels each, or *H × W × C* scalar measurements. Preserve the position and channel mapping in all three. Channel storage order alone supplies no metric on colours.

## F03 · Assumptions and invariants

**Working assumption.** A finite recorded dataset admits a representation in one or more tables if we retain its keys, values, links, ordering information and interpretation. The tables can be conceptual. A finite sample table by itself cannot determine an arbitrary continuous field between samples.

**Identity has two uses.** The native representation describes how the source presents the dataset. An item key distinguishes observations within a collection. A grid may be the native representation while a coordinate pair is the key. A row number identifies an item only within a stable ordering unless the source guarantees more.

| Scope | What must hold |
|---|---|
| Valid collection | Items are distinguishable. Keys are unique within scope and references resolve to declared members. |
| Valid observation | The complete address is admissible. Each value conforms to its declared space and missingness convention. |
| Valid declaration | Names resolve, constraints are explicit and the meanings of units, axes and components are consistent. |
| Storage change | Reading the same logical key from equivalent sources recovers the same observation and relationships. |
| Particular view | Each view adds its own requirements to the collection constraints. A complete grid needs every coordinate combination exactly once. A simple undirected tree needs connectivity and acyclicity. |
| Lossless transformation | Keep enough information to recover the original observations, keys, relationships and meanings. |

A transformation *T* is lossless for the full dataset if a reconstruction *R* satisfies

```text
R(T(D)) = D
```

### Absence, missingness and multiplicity

| Situation | Logical interpretation | Example encoding |
|---|---|---|
| No sample taken | No observation at this address | Absent key |
| Sample taken, result unavailable | Key exists, value unavailable | Declared nullable value or validity mask |
| Recorded zero | Key exists with a valid value | Numeric zero |
| Several readings at one position | Position alone is insufficient for individual readings | Add a scan or replicate ID |

The number of readings at a location may be zero. The maximum observed in one snapshot is a property of that snapshot. An upper bound becomes a constraint only when declared. An infinity sentinel is safe only if the source reserves it and the binding decodes it unambiguously.

## F04 · Relations, views and storage

For a relation *R* between collections *A* and *B*, let *R(a)* be the set of targets associated with *a*.

```text
R ⊆ A × B,    R(a) = { b ∈ B | (a,b) ∈ R }
```

A cardinality constraint limits the number of targets for each *a*. Exactly one target gives a function. At most one gives a partial function. A key is injective over its collection. Several targets can be represented as a collection, with ordering or distinct occurrence IDs when needed.

For a simple undirected graph with binary adjacency matrix *A*, a node’s degree is the sum of its row.

```text
d[i] = Σⱼ A[i,j]
```

Degree alone cannot recover the neighbours. A node table can append adjacency columns if each column identifies its target. If several journeys connect the same endpoints, give each journey its own row and key. Binary adjacency would collapse the individual journeys.

### Representation and storage

A direct **view** specifies an address space, a value space, a mapping to observations and structural rules, in that order.

```text
P = (Ω_P, V_P, φ, S_P)
```

For a pure reindexing, the mapping φ takes a view address *u* to its original address.

```text
x_P(u) = x(φ(u))
```

If φ is bijective, its inverse restores the original addresses. Aggregating a neighbourhood requires an additional operation and generally loses information.

Structure can concern items, attributes or both. A neighbourhood among pixels becomes a neighbourhood among features when an entire image occupies one row. A view must retain the mapping that moves that relationship across roles.

A **binding** tells the model how to retrieve observations from storage. A view can be described without rearranging bytes. A consumer may still allocate memory when requesting a concrete array.

Keep the origin of structure visible. Coordinates may come from the source, neighbours from a deterministic rule, feature order from a learning procedure, and a proposed layout from the researcher. A reversible feature permutation preserves values even when the new neighbourhoods have no scientific justification.

## P1.01 · Separate scientific decisions from execution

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

## P1.02 · Proposed package tree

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

## P1.03 · Enforce the dependency graph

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

## P1.04 · Trace a forecast through the packages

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

## P1.05 · Put each operation in one place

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

## P1.06 · Own state locally and restore it together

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

## P1.07 · Move responsibilities in a controlled order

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

## P1.08 · Review the architecture against eight cases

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

## P2.01 · Run an experiment from a declaration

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

## P2.02 · Configuration and the Python entry point

Use the same scientific fields from Python or YAML. A new declaration takes an immutable snapshot of the supplied settings. This signature uses the current schema version. A Python factory may replace a selector at a compatible slot if it supplies a construction contract.

```python
Experiment(*, name, seed, precision, tier, data, problem,
           representation, algorithm, evaluation, monitor=None)
```

**File format.** Validate each parsed document against `JRT-v3-phase-2.schema.json` using JSON Schema Draft 2020-12. Require `schema_version: 3.0-draft.2`. Use safe YAML with string mapping keys and reject duplicates before conversion. A file with several documents requires an explicit name. Reject unknown or repeated names. The examples use tier 1 for small checks.

| Field | Meaning and required content |
|---|---|
| `name`, `seed`, `precision`, `tier` | Nonblank study name, unsigned 32-bit seed, float32 or float64 and tier 1, 2 or 3. Check effective precision before fitting. |
| `data` | Dataset selector, split selector and positive batch size. An optional sampler selects source items. Optional bindings map logical names to catalogue names. Derived values require an explicit operation. |
| `problem` | Evidence selector, one or more named requests and optional constraints. Each request gives the quantity, ordered key fields and estimand. Declare measure and unit where relevant. |
| `representation` | Input selector and optional target transforms keyed by request name. Missing transforms leave values in their declared space. Decoding a model output remains explicit in the resolved plan. |
| `algorithm` | Model, cost and procedure. Use named roles when multiple models or costs participate. See section 3. |
| `evaluation` | Split and named metrics. Each entry binds one metric selector to one answer. Generation can declare positive draws and a separate sampler. |
| `monitor` | Optional lists of callback, logger and figure selectors. The host receives resolved callbacks. |

**Two sampling slots.** `data.sampler` selects from permitted records. For the inverse heat experiment it allocates 16 initial, 16 boundary and 32 interior observations. `algorithm.procedure.estimator.sampler` generates 256 independent interior coordinates for the residual. These points do not count against the 64 observed records. Changes to the sampling law require a check against the target measure.

**Meaning of a key.** In the inverse heat case the field request uses `[system_id, x, t]` and the coefficient uses `[system_id]`. A request name routes a result. Its key identifies each result within that request. The two requests need no shared row count.

## P2.03 · Resolve components and choose a fitting path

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

## P2.04 · Reading · Keep identities through batching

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

## P2.05 · Prepared job · Keep the host independent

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

## P2.06 · Numerical step · Make updates explicit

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

## P2.07 · Snapshots · Restore one consistent boundary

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

## P2.08 · Keyed answers · Separate fitting from use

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

## P2.09 · Diagnostics and extensions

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

## P2.10 · Migration and coverage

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

## P3.01 · What counts as a pass?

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

## P3.02 · Architecture and declaration checks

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

## P3.03 · Identities, readings and execution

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

## P3.04 · Regression · Confirm the objective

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

## P3.05 · Classification and forecasting · Check meaning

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

## P3.06 · Heat equation · Verify both derivative paths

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

## P3.07 · Generation · Check which variables move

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

## P3.08 · State and recovery · Prove continuation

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

## P3.09 · Public workflows · Exercise all eight declarations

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

## P3.10 · Evidence and release decision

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

## P4.01 · Build one working path first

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

## P4.02 · Protect the baseline and graph identity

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

## P4.03 · Validate intent and isolate the host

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

## P4.04 · Reach the first usable experiment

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

## P4.05 · Make state and fitted answers durable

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

## P4.06 · Preserve keys across image and graph views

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

## P4.07 · Move from known physics to an inverse problem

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

## P4.08 · Verify adversarial and energy updates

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

## P4.09 · Prove replay and reconcile the suite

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

## P4.10 · Close a milestone with evidence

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

## E01 · Direct price regression

**housing_linear  /  RUN-01  /  M04**  ·  The QR fit has no training loop. Compare predictions using the same design and held-out keys.

```yaml
# Case 1
schema_version: 3.0-draft.2
name: housing_linear
seed: 42
precision: float64
tier: 1
data:
  dataset: {_target_: housing}
  split: {_target_: random, train: 0.8, validation: 0.1, test: 0.1}
  batch_size: 64
problem:
  evidence: {_target_: paired, inputs: [area, bedrooms, age], reference: price}
  requests:
    prediction:
      quantity: price
      key: [house_id]
      estimand: mean
      measure: {_target_: uniform_items}
      unit: CAD
representation:
  inputs: {_target_: vector, standardize: [area, bedrooms, age]}
  targets:
    prediction: {_target_: identity}
algorithm:
  model: {_target_: linear, intercept: true}
  cost:
    loss: {_target_: mse}
  procedure: {_target_: least_squares, solver: qr}
evaluation:
  split: test
  metrics:
    rmse:
      answer: prediction
      metric: {_target_: rmse}
    mae:
      answer: prediction
      metric: {_target_: mae}
```

## E02 · Neural price regression

**housing_mlp  /  RUN-02  /  M07**  ·  Fit transforms on training data. Select on validation RMSE in CAD. Reload the predictor on raw rows.

```yaml
# Case 2
schema_version: 3.0-draft.2
name: housing_mlp
seed: 42
precision: float32
tier: 1
data:
  dataset: {_target_: housing}
  split: {_target_: random, train: 0.8, validation: 0.1, test: 0.1}
  batch_size: 64
problem:
  evidence:
    _target_: paired
    inputs: [area, bedrooms, location, age]
    reference: price
  requests:
    prediction:
      quantity: price
      key: [house_id]
      estimand: mean
      measure: {_target_: uniform_items}
      unit: CAD
representation:
  inputs:
    _target_: vector
    standardize: [area, age]
    one_hot: [location]
    unknown_category: error
  targets:
    prediction: {_target_: standardize}
algorithm:
  model: {_target_: mlp, hidden_dims: [128, 128], activation: {_target_: gelu}}
  cost:
    loss: {_target_: mse}
  procedure:
    _target_: trainer
    module: {_target_: supervised}
    optimiser: {_target_: adam, learning_rate: 0.001}
    max_epochs: 100
    checkpoint: {monitor: val/rmse, mode: min}
evaluation:
  split: test
  metrics:
    rmse:
      answer: prediction
      metric: {_target_: rmse}
    mae:
      answer: prediction
      metric: {_target_: mae}
```

## E03 · Digit probabilities

**digit_probabilities  /  RUN-03  /  M08**  ·  Keep class order and pixel positions explicit. Only the probability decoder converts logits for reporting.

```yaml
# Case 3
schema_version: 3.0-draft.2
name: digit_probabilities
seed: 42
precision: float32
tier: 1
data:
  dataset: {_target_: digits}
  split: {_target_: catalogue, partition: standard}
  batch_size: 128
problem:
  evidence: {_target_: paired, inputs: [intensity], reference: digit}
  requests:
    prediction:
      quantity: digit
      key: [digit_id]
      estimand: probabilities
      measure: {_target_: uniform_items}
representation:
  inputs: {_target_: grid, axes: [row, column], channels: [intensity]}
  targets:
    prediction: {_target_: class_index}
algorithm:
  model: {_target_: cnn, channels: [32, 64], output: logits}
  cost:
    loss: {_target_: cross_entropy_logits}
  procedure:
    _target_: trainer
    module: {_target_: supervised}
    optimiser: {_target_: adam, learning_rate: 0.001}
    max_epochs: 20
evaluation:
  split: test
  metrics:
    accuracy:
      answer: prediction
      metric: {_target_: accuracy}
    negative_log_likelihood:
      answer: prediction
      metric: {_target_: negative_log_likelihood}
```

## E04 · Station forecasting

**station_forecast  /  RUN-04  /  M09**  ·  Check publication time and station identity. Training weights observations. The evaluation measure weights stations equally.

```yaml
# Case 4
schema_version: 3.0-draft.2
name: station_forecast
seed: 42
precision: float32
tier: 1
data:
  dataset: {_target_: weather_archive}
  split: {_target_: chronological, by: valid_time, partition: study_periods}
  batch_size: 8
problem:
  evidence:
    _target_: forecast_history
    inputs: [temperature, pressure]
    history: 24h
    horizon: 6h
    available_by: issue_time
    publication: published_at
    incomplete_history: drop_window
    reference: temperature
  requests:
    prediction:
      quantity: temperature
      key: [station_id, issue_time, valid_time]
      estimand: mean
      measure: {_target_: uniform_station, key: station_id, empty: error}
      unit: K
representation:
  inputs:
    _target_: station_graph
    node_key: station_id
    edges:
      _target_: nearest_neighbours
      count: 4
      coordinates: [latitude, longitude]
      distance: great_circle
      tie_break: station_id
      directed: true
  targets:
    prediction: {_target_: node_scalar, key: station_id}
algorithm:
  model: {_target_: temporal_gnn, hidden_dim: 64, layers: 2}
  cost:
    _target_: empirical_risk
    loss: {_target_: mse}
    weighting: per_observation
  procedure:
    _target_: trainer
    module: {_target_: supervised}
    optimiser: {_target_: adam, learning_rate: 0.001}
    max_epochs: 50
evaluation:
  split: test
  metrics:
    rmse:
      answer: prediction
      metric: {_target_: rmse}
```

## E05 · Forward heat equation

**forward_heat  /  RUN-05  /  M10**  ·  The coefficient is known. Draw 64 observed records and generate 256 interior coordinates independently.

```yaml
# Case 5
schema_version: 3.0-draft.2
name: forward_heat
seed: 42
precision: float32
tier: 1
data:
  dataset: {_target_: unit_heat, observations: boundary_and_initial}
  split: {_target_: catalogue, partition: physics}
  batch_size: 64
  sampler:
    _target_: stratified
    per_batch: {initial: 32, boundary: 32}
problem:
  evidence:
    _target_: heat_observations
    coordinates: [x, t]
  requests:
    field:
      quantity: temperature
      key: [system_id, x, t]
      estimand: field_value
      measure: {_target_: uniform_items}
  constraints: [{_target_: heat_1d, diffusivity: 0.1}]
representation:
  inputs: {_target_: coordinates, order: [x, t]}
  targets:
    field: {_target_: identity}
algorithm:
  model: {_target_: mlp, hidden_dims: [64, 64], activation: {_target_: tanh}}
  cost:
    _target_: constrained_residual
    terms: {initial: 1, boundary: 1, interior: 1}
  procedure:
    _target_: trainer
    module: {_target_: gradient}
    optimiser: {_target_: adam, learning_rate: 0.001}
    max_steps: 5000
    estimator:
      _target_: residual_mean
      sampler: {_target_: uniform_interior, count: 256, refresh: per_step}
evaluation:
  split: test
  metrics:
    field_rmse:
      answer: field
      metric: {_target_: field_rmse}
```

## E06 · Inverse heat equation

**inverse_heat  /  RUN-06  /  M11**  ·  Return one temperature per point and one positive coefficient per system. Count the coefficient once.

```yaml
# Case 6
schema_version: 3.0-draft.2
name: inverse_heat
seed: 42
precision: float32
tier: 1
data:
  dataset: {_target_: unit_heat, observations: boundary_initial_and_interior}
  split: {_target_: catalogue, partition: physics}
  batch_size: 64
  sampler:
    _target_: stratified
    per_batch: {initial: 16, boundary: 16, observations: 32}
problem:
  evidence:
    _target_: heat_observations
    coordinates: [x, t]
  requests:
    field:
      quantity: temperature
      key: [system_id, x, t]
      estimand: field_value
      measure: {_target_: uniform_items}
    coefficient:
      quantity: diffusivity
      key: [system_id]
      estimand: parameter
  constraints: [{_target_: heat_1d, diffusivity: unknown_positive}]
representation:
  inputs: {_target_: coordinates, order: [x, t]}
  targets:
    field: {_target_: identity}
algorithm:
  model:
    _target_: heat_model
    field: {_target_: mlp, hidden_dims: [64, 64], activation: {_target_: tanh}}
    coefficient: {_target_: positive_scalar, initial_value: 0.2}
  cost:
    _target_: constrained_residual
    terms: {initial: 1, boundary: 1, interior: 1, observations: 1}
  procedure:
    _target_: trainer
    module: {_target_: gradient}
    optimiser: {_target_: adam, learning_rate: 0.001}
    max_steps: 5000
    estimator:
      _target_: residual_mean
      sampler: {_target_: uniform_interior, count: 256, refresh: per_step}
evaluation:
  split: test
  metrics:
    field_rmse:
      answer: field
      metric: {_target_: field_rmse}
    coefficient_error:
      answer: coefficient
      metric: {_target_: coefficient_error}
```

## E07 · Adversarial digit generation

**digit_generation  /  RUN-07  /  M12**  ·  One step consumes one real batch and makes six updates with fresh noise. Score populations of images.

```yaml
# Case 7
schema_version: 3.0-draft.2
name: digit_generation
seed: 42
precision: float32
tier: 1
data:
  dataset: {_target_: digits}
  split: {_target_: catalogue, partition: standard}
  batch_size: 64
problem:
  evidence: {_target_: observed_samples, inputs: [intensity]}
  requests:
    draw:
      quantity: intensity
      key: [draw_id]
      estimand: sample
representation:
  inputs: {_target_: vector, order: [row, column], scale: unit_interval}
algorithm:
  models:
    generator: {_target_: mlp_generator, latent_dim: 128, output: unit_interval}
    discriminator: {_target_: mlp_discriminator, output: logit}
  costs:
    generator: {_target_: non_saturating_generator}
    discriminator: {_target_: logistic_discriminator}
  procedure:
    _target_: trainer
    module:
      _target_: adversarial
      noise: {_target_: standard_normal}
      discriminator_steps: 5
      generator_steps: 1
      real_batch: reuse_within_step
    updates:
      - parameters: {model: discriminator}
        optimiser: {_target_: adam, learning_rate: 0.0004}
      - parameters: {model: generator}
        optimiser: {_target_: adam, learning_rate: 0.0001}
    max_steps: 10000
evaluation:
  split: test
  metrics:
    mean_pixel_discrepancy:
      answer: draw
      metric: {_target_: mean_pixel_discrepancy}
  draws: 1000
```

## E08 · Energy-based point generation

**point_generation  /  RUN-08  /  M13**  ·  Persistent chains estimate the training gradient. Evaluation starts its own chains and leaves training state untouched.

```yaml
# Case 8
schema_version: 3.0-draft.2
name: point_generation
seed: 42
precision: float32
tier: 1
data:
  dataset: {_target_: bounded_points}
  split: {_target_: catalogue, partition: standard}
  batch_size: 64
problem:
  evidence: {_target_: observed_samples, inputs: [point]}
  requests:
    draw:
      quantity: point
      key: [draw_id]
      estimand: sample
  constraints:
    - _target_: bounded_domain
      lower: [-2, -2]
      upper: [2, 2]
      base_measure: uniform
representation:
  inputs: {_target_: vector, order: [x, "y"]}
algorithm:
  model: {_target_: energy_mlp, hidden_dims: [64, 64], activation: {_target_: tanh}}
  cost: {_target_: energy_likelihood, inverse_temperature: 1}
  procedure:
    _target_: trainer
    module: {_target_: gradient}
    optimiser: {_target_: adam, learning_rate: 0.0001}
    max_steps: 10000
    estimator:
      _target_: persistent_negative_phase
      sampler: {_target_: langevin, step_size: 0.005, boundary: reflect}
      chains: 64
      initialise: uniform
      transitions_per_update: 20
    checkpoint: {every_steps: 1000}
evaluation:
  split: test
  metrics:
    mean_vector_error:
      answer: draw
      metric: {_target_: mean_vector_error}
    covariance_error:
      answer: draw
      metric: {_target_: covariance_error}
  draws: 1000
  sampler:
    _target_: langevin
    step_size: 0.001
    boundary: reflect
    initialise: uniform
    transitions: 500
```
