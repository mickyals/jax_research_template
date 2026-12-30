# JRT v3 design

**What stays fixed when a researcher changes one part of a study?** JRT should
let a researcher answer that question by inspecting the observations, eligible
evidence, requested answers and evaluation, then testing the change.

**Reformulated 28 December 2026.** This is the agreed direction for the JAX
Research Template. The checkout supports [direct QR](guides/experiment.md#fit-a-housing-study),
[iterative linear fitting](guides/experiment.md#train-the-linear-model) and
[an MLP with fitted transforms](guides/experiment.md#train-the-housing-mlp)
through the [host](guides/run.md) to a reloaded predictor. The [scalar regression adapter](guides/experiment.md#fit-a-scalar-response-from-a-bound-table)
supports [local run records and continuation](guides/experiment.md#recover-a-run). See the
[current handoff](build-map.md#current-handoff) for acceptance evidence.

- **Starting a study** — [Workflow](#the-research-workflow) · [What counts as an answer](#the-population-to-account-for) · [Configuration](#10-registry-and-configs)
- **Changing a component** — [Imports](#3-layers-and-the-tree) · [Responsibilities](#4-responsibilities-and-checks) · [Contracts](#5-contracts-between-packages) · [Execution](#6-one-run-end-to-end)
- **Following an observation** — [Reading and representation](#7-from-observations-to-readings) · [Fitting and evaluation](#8-learning-and-evaluation) · [Plotting](#9-plotting) · [Records](#11-run-records)
- **Maintaining JRT** — [Migration](#12-repository-plan) · [Build order](#13-build-order) · [Earlier findings](#14-known-issues) · [Numbered decisions and open questions](#15-open-questions)

## What changed since design v2 (2026-12-11)

The original v3 design of 15 December replaced v1 and v2. The table below
records the decisions of **28 December 2026** and dated additions.
The [earlier decisions](#earlier-decisions) retain their dates and original terms.
Where choices changed, use the later decision. An agreed design still needs
implementation evidence.

| Problem and alternative | Decision and consequence | Discriminating check |
|---|---|---|
| 29 December 2026 · Another model-specific training path would repeat assumptions about labels, arrays and loss. | [Consolidate before M08g](#consolidation-before-m08g). Retain the mathematical formulation and let researchers supply compatible NNX models and choose which operations to expose. | [Review findings](build-map.md#review-before-consolidation) across regression, classification and masked reconstruction. Check that a withheld value cannot affect predictor inputs. |
| 29 December 2026 · A storage layout, spelling or implicit unit could determine which study runs. | [Bind the catalogue first](#71-stores). Supply the key, evidence, quantitative inputs and units explicitly. Preserve the original price exports. | [Reorder and rename the source](guides/experiment.md#fit-a-scalar-response-from-a-bound-table), then [change an input unit](../tests/integration/test_housing_mlp.py) with the values held fixed. |
| 29 December 2026 · A passing example can hide a missing mathematical condition. | [Trace the guarantee](#tracing-a-guarantee) in the existing design and tests. Build a [searchable handbook](../CONTRIBUTING.md#verify-the-research-handbook) from those sources. | Render documented signatures, run both tutorials separately and exercise each counterexample in the owning package. |
| A second catalogue in the loader could assign different identities to the same journey. | Keep [Dataset and its bindings](#catalogue-ownership). Carry the source key through every exact mapping. | KEY-01–03, [network tests](../tests/datamodel/test_network.py) |
| A repeated endpoint name forces every event to loop. Two endpoint values can legitimately coincide. | Require distinct roles by name for [M01](#structural-declarations). Keep the general constructor policy explicit in Q19. Retain directed and undirected trees. | Declaration failure, legal loop and invalid tree orientation |
| A reader can drop the same station from both predictions and references. | Declare [the question and population](#the-population-to-account-for) before selecting a method. Check coverage independently in `evaluation`, outside ML. | FC-04–05 plus removal from both inputs |
| Shape alone cannot identify an image or a fitted transform. | Start [representation](#72-views) with a mapping and a recovery test. Carry the fitted state needed for reuse. | Digit check, CLS-03, REG-03 |
| 29 December 2026 · Expanding a digit into pixels can change split membership. | Keep [views and statistical units](#72-views) explicit. Share [named dimensions](#attribute-axes) in the collection. | Reassemble by image ID and check every pixel, split and answer key. |
| 29 December 2026 · Inferring axes from lengths loses the difference between rows and columns of a square image. | Resolve [ordered attribute axes](#attribute-axes) by name within a table. Keep the key and row count independent of shape. | [Scalar versus one component](../tests/datamodel/test_attribute.py), [shared lengths and reversed axes](../tests/datamodel/test_table.py) |
| 29 December 2026 · Storage order can change without moving a pixel in the original image. | [GridView](#72-views) resolves each channel and destination index to a named scalar column. Keep the native table accessible. | [CLS-03](../tests/representation/test_grid.py), a rectangular image and a missing map before inference. |
| 29 December 2026 · A formula alone cannot specify its operands or scientific interpretation. | Separate [operations and their applications](#operations-and-their-applications). Researchers choose which steps JRT sees. | [Use one attribute twice](../tests/representation/test_application.py) with distinct time maps. Alter an ineligible revision. |
| 29 December 2026 · Taking the key from a housing column broke the same stream for images. | [Keep dataset choices in declarations](#keep-dataset-choices-in-declarations). Name shared code for the behaviour it implements. | [Read drawings and digits](../tests/data/test_images.py) with different IDs, channels, labels and partitions. |
| 29 December 2026 · Training counts and tensor positions can both obscure class identity. | Preserve [catalogue order and logit order](#class-probabilities) separately. Interpret ties independently of scoring. | CLS-01–02, a missing training class and a tied maximum under permutation. |
| 29 December 2026 · Precision alone cannot prescribe when two predictions count as tied. | Allow a [comparison tolerance](#comparison-tolerance) with component overrides. | [An explicit zero restores exact comparison](../tests/experiment/test_classification.py). Phase 3 limits stay fixed. |
| A fixed seed applied to row numbers can move houses between splits. | Preserve [membership by logical key](#75-splits-and-fitted-statistics). Track occurrence order separately. | Repack the same 640 houses and compare the assigned keys |
| Resolving selectors again after a notebook edit can change the executed study. | [Replace the immutable declaration](#notebook-experiments-and-explicit-replacement) for each variant. Keep registry replacement separate. | CFG-01–06, nested edits and invalid aliases |
| Reimplementing the Draft 2020-12 rules in Python could diverge from the Phase 2 document. | Use the approved [JSON Schema validator](#configuration-stages) and package a byte-identical schema resource. Keep option validation with the registry owner. | CFG-02, all 15 mutations and the wheel resource check |
| One sampler can hide a change in the population or numerical target. | Separate [observation, domain, model and evaluation draws](#76-virtual-points) with explicit laws and state. | HEAT-02–03, EBM-03–04, SAVE-04 |
| The old normal equations sketch left loss scaling and the intercept ambiguous. | Start with [QR and a matching iterative fit](#83-fitting-and-using). Keep SVD for other numerical uses. | LIN-01–04, RUN-01 |
| The original TrainerModule combined numerical updates, orchestration and persistence. | Use [NNX first](#84-models) for iterative models, subject to compatibility checks. Separate a logical transition from the host loop. | STATE-01–02, GAN-01–03, EBM-01–02 |
| A runner importing ML would couple even a direct solve to training machinery. | Adopt the [Phase 1 boundaries](#3-layers-and-the-tree). A small adapter in `experiment` lets `run` execute ordinary callables. | ARC-01–02 and direct versus iterative jobs |
| Reloading weights can give a good prediction while losing the next batch. | Distinguish [export, rerun, restart and exact continuation](#11-run-records). Keep selected and latest states independently accessible. | Original M1 rerun, SAVE-01–06 |
| 29 December 2026 · Identical selected answers can hide a different next update. Requiring the same hardware for every use would also limit prediction portability. | Distinguish [exact and best-effort continuation](#exact-and-best-effort-continuation). Record the settings needed to reproduce a run and enforce the requirements of the requested guarantee. | [Same-device replay and cross-device prediction](evidence/2026-12-29-supplement/replay.txt) |
| 29 December 2026 · Real files expose source and layout errors, but lack the independent answers of the controlled exercises. | Run [supplementary checks](build-map.md#supplementary-dataset-checks) separately. Preserve the Phase 3 fixtures and leave research choices with the study owner. | [Archive](../tests/real_data/test_mnist.py), [records](../tests/real_data/test_records.py), [binding](../tests/real_data/test_binding.py) and [reader recovery](../tests/real_data/test_recovery.py) |
| A fitted model can survive cleanup while the inputs needed to recreate its predictions disappear. | The researcher [chooses whether to retain predictions](#prediction-retention-and-recomputation). Show what can be recovered before the choice takes effect. | Keep the selected fit, then withdraw the original inputs or scoring references independently. |
| The old plan required reproducing a historical cyclone implementation before new research. | Retire that requirement. [Precursors](#87-external-reproduction) is the researcher's first external use, with its own evidence. | The internal suite stands alone. Research results belong in the external study. |

**29 December 2026 · Local recovery.** Saving the physical read position
can skip a prefetched batch. Writing separate latest and best pointers can
publish a mixed pair. The [finite reader](../src/jrt/data/stream.py)
reconstructs from seed, epoch, ordered membership and the first unread
occurrence. The [host](../src/jrt/run/checkpoint.py) publishes one index
after a complete versioned JSON snapshot. A best reference resolves within
the same directory. A child run copies the boundaries it depends on.
The [recovery checks](../tests/recovery/test_continuation.py) cover pending
exhaustion, competing scores and interrupted publication. These choices
apply to a single writer on a local filesystem and a deterministic finite
reader. Distributed storage and streaming readers need their own guarantees.

### How to read the specifications

[General data model §§1–2](jrt-v3/Specifications/datamodel-v0.1.md) are frozen.
[Framework p. 36](jrt-v3/JRT-v3-mathematical-framework.md#36-status-sources-and-open-choices)
distinguishes the foundations from discussion models, derivations and examples.
The [architecture update](jrt-v3/JRT-v3-architecture-update.md) and
[decision index](jrt-v3/Specifications/DECISIONS.md) explain the proposed changes.
Use this design for the decisions made after the review. The combined review
and PDFs are reading copies.

| Reference | Use |
|---|---|
| [Phase 1](jrt-v3/Specifications/JRT-v3-phase-1-architecture.md) | Adopted dependency directions and ownership. §5 below explains how to pass information without reverse imports. |
| [Phase 2](jrt-v3/Specifications/JRT-v3-phase-2-interfaces.md) | Target behaviour and draft interface names. Validate the [eight example studies](jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml) under the versioned contract. Additional checks below leave the example files intact. |
| [Phase 3](jrt-v3/Specifications/JRT-v3-phase-3-acceptance.md) | Required case IDs and assertions. Use the [catalogue](jrt-v3/Specifications/JRT-v3-phase-3-cases.yaml) for full-precision fixtures and comparison rules. Report conflicts by ID before revising a threshold. |
| [Phase 4](jrt-v3/Specifications/JRT-v3-phase-4-implementation-plan.md) | Work sequence and test locations. The [build map](build-map.md#3-the-order-layer-by-layer) records additional checks, prerequisites and actual progress. |

### Earlier decisions

The [original decision table](archive/2026-12-28-pre-reformulation/jrt-v3-design.md#what-changed-since-design-v2-2026-12-11)
records the decisions of 15–20 December. The [archive](archive/2026-12-28-pre-reformulation/README.md)
preserves the two documents at `29ea834`. Its prototype APIs, instructions and
build order describe that point in time. Decisions that still govern the
project appear below.

## 1. Purpose and scope

JRT is a template for starting a research project and an installable Python
library. A researcher should be able to bring an existing dataset, describe
it once and compare methods without rewriting the reader, loop or scoring
code for each comparison. Inspection, statistics, plotting and scientific
computing can use the catalogue without training a model.

### The research workflow

1. **Describe one observation.** State what one item represents, its complete
   identity, the measurement, its units and the source snapshot. Inspect the
   declaration offline. Bind actual observations and check the claims that
   require data.
2. **Write the question.** Give the requested answers, eligible evidence at
   each stage, estimand, constraints and population. Choose the comparison,
   baseline, best attainable score and evaluation protocol before looking
   at results.
3. **Choose a representation and method.** Inspect one keyed reading, its
   mapped values and a batch. Check a known answer or an inverse. Inspect the
   resolved settings, outstanding checks and state ownership before fitting.
4. **Fit and evaluate.** Select using permitted validation evidence. Preserve
   coverage alongside scores, then use the exported fit on an identifiable
   example after the source has closed.
5. **Change one choice.** Compare the effective declarations, partitions,
   permitted evidence and evaluation inputs. Document any other difference
   before interpreting the results.

For a worked example, trace the first declaration in the
[example file](jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml), `housing_linear`.

| Study choice | What a researcher should be able to inspect |
|---|---|
| `problem` | One conditional mean price in CAD per `house_id`. Area, bedrooms and age are evidence. Price is a reference. |
| `data` | The snapshot, membership of each split and the keys available for fitting and scoring. |
| `representation` | Three features in that order, standardised with training statistics. Prices remain in CAD. |
| `algorithm` | A linear model with an intercept, mean squared error and a direct QR solve. |
| `evaluation` | One answer per expected test house. Compute RMSE and MAE with equal weight per house. |

Keep this design fixed and replace QR with iterative optimisation to compare
procedures. The second declaration, `housing_mlp`, also adds location, changes
precision and transforms the target. It demonstrates a different workflow.
For a controlled change in model dimensions use the
[width comparison](jrt-v3/Worked-example/README.md).

Keep a study's question, configurations, extensions, notebooks and
[research record](../experiments/README.md) together, conventionally under
`experiments/<group>/<study>/`. A compatible new loss can start there with a
hand-calculated example and a registration. The library changes only when a
reusable behaviour or a new way of connecting components is needed. See
[contributing](../CONTRIBUTING.md#extend-the-template).

### Where JRT starts

Researchers choose how to explore, prepare and store their sources. JRT
starts when they can state the identities and relationships they want to
assert. Report a dangling link with its event ID. Silently dropping the link
would change the dataset. Treat an inferred association, an interpolated
position or a chosen neighbourhood as a separate derived result with its
own assumptions and provenance.

## 2. Principles

Use the [mathematical framework](jrt-v3/JRT-v3-mathematical-framework.md)
to distinguish the following responsibilities. Several may share a function.

| Description | What must remain explicit |
|---|---|
| Dataset `D = (C, R, K, M)` | Collections, relations, constraints and meanings. A declaration describes admissible instances. Binding supplies observations. |
| Observation `x : Ω → V` | Each actual address in Ω identifies one outcome in the value space V. Addresses may be sparse or dependent. Repeats need an identifying index or an outcome preserving multiplicity. |
| Problem `P = (Q, E, F, K, μ)` | Q names requests and their answer spaces. E selects evidence by request and stage. F identifies the estimand. K constrains admissible solutions or inputs. μ determines which cases count and how much. |
| Representation | Source and destination spaces, direction of correspondence, computation, any fitted state and the promised recovery or sufficiency. |
| Computation and learning | Participating indices, units, interaction, order, randomness and state. Distinguish the criterion, estimate and procedure used to obtain a fitted answer. |
| Evaluation and execution | Evaluation implements the approved comparison. Execution invokes prepared behaviour and records when state changes. |

A lossless transformation T of the full dataset admits a reconstruction R
with `R(T(D)) = D`, including keys, multiplicity, order where meaningful,
relationships and interpretation. An exact view of a subset states its scope.
A finite table can represent recorded values while leaving the field between
samples undetermined. A hard constraint limits admissible solutions. A finite
penalty can still admit a violating solution.

### Keep dataset choices in declarations

Access observations through the JRT data model and the abstractions built
on it. Start with the catalogue and its bound sources. Reuse the existing
access, mapping and sampling operations. Apply this to real data and test
fixtures alike. Only a researcher may explicitly add dataset-specific
functionality. Keep it with the study.

In `src/jrt/`, implement the behaviour needed by the current consumer
using the roles it declares. Keep dataset names, field spellings,
units, class levels, dimensions and scientific choices in the catalogue,
study or its explicit bindings. A required example selector such as
`digits` can register a reusable reader. Its spelling supplies no grid
geometry, reference name or scaling policy.

Try the same operation with an unrelated catalogue. Change the names
and values supplied by the caller. Check the result by key and make one
incompatible binding fail. Exercise available real observations through
the same path. State any limitation of the operation, such as one channel
or a scalar target. Add only what a consumer needs. Researchers choose
which operations to expose individually.

Apply this rule from the first implementation. The
[review of existing housing assumptions](build-map.md#review-of-dataset-assumptions)
identifies earlier exceptions. Preserve the checks on old fitted formats
and continuation until a migration has been agreed and verified.

### Consolidation before M08g

**Agreed direction, 29 December 2026.** Keep the [frozen data model](jrt-v3/Specifications/datamodel-v0.1.md)
and the existing separation of [problem](jrt-v3/JRT-v3-mathematical-framework.md#20-describe-the-question-before-the-model),
[objective, estimator and procedure](jrt-v3/JRT-v3-mathematical-framework.md#22-objective-estimator-and-procedure).
Use regression, classification and masked reconstruction to test the same
interfaces. Supervised, self-supervised and unsupervised studies can differ
in evidence, objectives and updates. An external label is optional at the
framework level. Each method declares what it requires.

The researcher supplies or selects the model factory, input and output
requirements, state description and loss or other criterion. JRT prepares
the data, coordinates numerical transitions, optimisation, evaluation and
recovery. Support a compatible NNX model as a whole. Let the researcher
expose reusable components individually when needed. Keep the host
independent of ML and preserve the boundary between concrete NumPy batches
and differentiable JAX operations. The [current scalar trainer](../src/jrt/ml/training.py)
and [model construction](../src/jrt/ml/_nnx.py) still need work for this.
The earlier Linen components under `old-dir/legacy/jrt/core/` are optional
historical context. A fresh checkout can proceed without them.

#### First discussion — properties, statistics and transformations

**Which information describes an observation, which depends on the
selected population, and which belongs to the researcher's method?**
Test the following distinction against the [data guarantees](datamodel-guide.md)
and [operations and their applications](#operations-and-their-applications).

| Role | Example | What to establish |
|---|---|---|
| Intrinsic property | Unit, period, named axes or a declared physical limit | A new sample can change the observed extrema while the declaration stays fixed. [Attribute](../src/jrt/datamodel/attribute.py) currently has no general physical bounds field. |
| Statistic | A mean over permitted training items or a monthly climatology by location | Identify the source, eligible keys, reduction axes, retained coordinates, weights, method and units. Can a stored result use the existing catalogue and binding? |
| Transformation | Centre a measurement using an agreed reference | Specify the operation, where its parameters came from, what survives and what must be retained for prediction and continuation. |

For example, a study could supply a centre, estimate it from training
observations or bind a separate reference product. Trace all three through
one operation. Test whether an intermediate can remain local, a reusable
result can be ordinary data and a fitted mapping can keep its own state.
[Application](../src/jrt/representation/application.py) currently resolves
arguments per occurrence. [Standardize](../src/jrt/representation/__init__.py)
fits scalar statistics. Identify the first guarantee those operations
cannot express before adding abstractions or moving responsibilities.

Keep [fit support](#75-splits-and-fitted-statistics) separate from the
evidence visible to the predictor and to the objective. Resolve the
treatment of repeats, missing values, constant coordinates and external
references with the researcher. Keep padding out of the population.
The source encoding supplies no default scaling rule. CNN details and
intensity scaling remain [open](#decisions-needed-by-particular-consumers).
The [build map](build-map.md#next-behaviour) owns the order and checks.

### Tracing a guarantee

Use these paths to inspect the behaviour behind an example. The
[build map](build-map.md#current-handoff) records what has passed and
what remains open. A rendered equation or a successful example alone
cannot establish the guarantee.

| Definition | Invariant and implementation | Counterexample | Executable example |
|---|---|---|---|
| [Data model §§1–2](jrt-v3/Specifications/datamodel-v0.1.md#2-assumptions-and-invariants) | [Bind and project](../src/jrt/data/__init__.py) the selected quantities by logical key. | [Change the key and units](../tests/integration/test_housing.py) independently of storage order. | [Fit a bound table](guides/experiment.md#fit-a-scalar-response-from-a-bound-table) |
| [§09 Representation](jrt-v3/JRT-v3-mathematical-framework.md#09-what-must-a-representation-preserve) | [Map coordinates by name](../src/jrt/representation/grid.py) and preserve the source key. | [Permute columns or remove a map](../tests/representation/test_grid.py). | [Recover named pixels](guides/experiment.md#recover-named-pixels-from-a-grid) |
| [§17 Occurrences](jrt-v3/JRT-v3-mathematical-framework.md#17-a-batch-contains-occurrences) | [Preserve repeats and mask padding](../src/jrt/data/classification.py) independently of partition membership. | [Repeat an item with target zero before a padded zero](../tests/data/test_images.py). | [Prepare batches](guides/experiment.md#prepare-keyed-digit-batches) |
| [§20 Evidence](jrt-v3/JRT-v3-mathematical-framework.md#20-describe-the-question-before-the-model) | [Check all paired inputs](../src/jrt/experiment/compatibility.py) before reading. | [Append the label or partition as an extra predictor](../tests/experiment/test_classification.py). | [Inspect the study](guides/experiment.md#inspect-what-is-available) |
| [§23 Answers](jrt-v3/JRT-v3-mathematical-framework.md#23-an-answer-is-more-than-an-array) | [Align by key and unit](../src/jrt/evaluation/__init__.py) against the expected population. | [Drop the same key from predictions and references](../tests/evaluation/test_prices.py). | [Use the selected fit](guides/experiment.md#use-the-selected-fit) |
| [§26 Logits](jrt-v3/JRT-v3-mathematical-framework.md#26-from-logits-to-class-probabilities) | [Gather the declared target](../src/jrt/ml/__init__.py) from the original logits. | [Supply an index that would wrap to zero if narrowed](../tests/ml/test_classification.py). | [Score probabilities](guides/experiment.md#score-labelled-class-probabilities) |
| [§34 Continuation](jrt-v3/JRT-v3-mathematical-framework.md#34-state-ownership-and-exact-continuation) | [Restore fitted coordinates](../src/jrt/experiment/preparation.py) from the saved boundary. | [Make any second fit fail](../tests/recovery/test_continuation.py). | [Recover a run](guides/experiment.md#recover-a-run) |

### The population to account for

For each request, establish the expected keys **independently of prediction
success**. A deterministic enumeration, index or keyed record can provide
that evidence. It need not materialise an extra copy of every observation.

```text
question + snapshot + split
          |
          +--> requested keys --> eligibility, reference access, weights
          |                              |                 |
          |                       expected keys       exclusions
          |                              |                 |
          +--> permitted evidence        |                 |
                   |                     |                 |
            mapping + method             |                 |
                   |                     v                 v
              keyed answers --------> coverage check --> scores + counts
```

| Stage | Owner and check |
|---|---|
| Requested | `problem` defines the population and answer identity. `experiment` binds them to the study's source and split before a model-dependent filter can act. |
| Eligible | `data` applies the resolved rules and retains reasons for exclusion. Distinguish eligibility to receive a prediction from availability of a scoring reference. |
| Predicted | The adapter maps numerical outputs back to request keys, including invalid results. A failed prediction cannot make its own request ineligible. |
| Scored | `evaluation` compares expected and actual identities across the whole split. Account for missing, unexpected, repeated and invalid results, then report actual mass, counts and exclusions under the declared rule. |

An observation, an occurrence in a batch, an answer and a reference can all
have different keys. Resolve their relationships explicitly. One reference
can serve several issue times. A generated draw has its own identity and
belongs to a population comparison. A reference withheld at inference must
stay out of the model inputs, even when it is available to the evaluator.

**Counterexample.** A has 100 zero errors. B has one error of 10 K. Equal
station weighting gives RMSE `√50 K`. Losing B from both answers and references
would give zero on the surviving keys. Remove B from both streams **after**
establishing the population. Require the declared error or an independently
justified exclusion. Repeat with an unexpected station replacing B so equal
counts alone cannot pass. See [evaluation](#86-evaluation) and FC-04–05.

### 2.1 Applying the project principles

The [research commandments](research-commandments.md) take precedence over
the [engineering principles](engineering.md). The researcher owns scientific
assumptions, evaluation and architectural direction.

| In practice | Where to check |
|---|---|
| Preserve scope and expose unresolved choices (C1, C4, E4–6, E12). | Give alternatives and consequences in [§15](#15-open-questions). Keep working on independent behaviour. |
| Hold the comparison fixed (C2, C6–8). | Review population, split, features, fitting assumptions, benchmark and evaluation tier. Tier 1 checks computation. Tier 2 explores a real subset. Only tier 3 supports reported research conclusions. |
| Preserve failures and identify evidence (C3, C5, C9–10, E7–8, E13–14). | Link each claim to its source or check. Record the first difference, limitations and next action. Verify a handoff from a clean checkout. |
| Give each fact and mutable value one owner (E1–3, E11). | Trace the contracts, state transitions and failure boundaries below. Check the actual caller and consumer together. |
| Protect the boundaries (E9–10). | Use trusted registrations, validated data-only inputs, reviewed dependency pins and records free of credentials. |
| Apply parsimony (E15). | Name a consumer and what would fail with an existing object, a mapping or a local function. Add a package, type, registry slot or configuration option only to solve that problem. |

## 3. Layers and the tree

The [Phase 1 matrix](jrt-v3/Specifications/JRT-v3-phase-1-architecture.md#3-enforce-the-dependency-graph)
is the adopted direct-import policy. Each row lists all other JRT packages
allowed to that consumer. A package can use fewer. Create modules as their
first consumers arrive.

| Layer | Consumer | Allowed direct imports within JRT |
|---|---|---|
| 0 | `utils` | None |
| 0 | `maths` | `utils` |
| 0 | `datamodel` | `utils`, `maths` |
| 1 | `geoscience` | `utils`, `maths`, `datamodel` |
| 1 | `problem` | `utils`, `maths`, `datamodel` |
| 1 | `representation` | `utils`, `maths`, `datamodel` |
| 1 | `plotting` | `utils`, `maths`, `datamodel`, `geoscience` |
| 2 | `data` | `utils`, `maths`, `datamodel`, `geoscience`, `representation` |
| 2 | `ml` | `utils`, `maths`, `geoscience`, `representation` |
| 2 | `evaluation` | `utils`, `maths`, `datamodel`, `problem` |
| 3 | `run` | `utils` |
| 4 | `experiment` | `utils`, `maths`, `datamodel`, `geoscience`, `problem`, `representation`, `plotting`, `data`, `ml`, `evaluation`, `run` |
| 5 | `experiments/` outside the library | All library packages |

A **layer** constrains imports. A module's **depth** is zero for a leaf
or one plus the greatest depth of its direct JRT dependencies. For example,
this path runs entirely inside Layer 0. Each arrow means “imports”.

```text
datamodel.dataset (4) -> access (3) -> network (2) -> table (1) -> attribute (0)
```

Check module cycles independently of package permissions. Include relative,
local, conditional, type-checking and initialiser imports. Protect
`utils.registry`, `utils.schema`, `utils.hashing` and `datamodel.attribute`
even from imports within their own package. Library code cannot import a
research project. Trusted study code registers extensions at the outer edge.

**Enforcement.** The [guard](../tests/architecture.py) uses the table above.
It removes the earlier `run → ml` permission. The [package tests](../tests/test_layers.py)
allow `evaluation → datamodel` and reject the former exception for
`ml.evaluation`. [ARC-01](../tests/acceptance/test_arc_01.py) checks the
host restriction and a cycle inside one package independently.
[ARC-02](../tests/run/test_imports.py) traces imports while running both
job kinds and separately loading the real declarations.

**Runtime boundaries.** Keep catalogue, problem and mapping declarations
independent of JAX and NNX. Outside ML, permit JAX only in the main process
of `data/pipeline.py` and the domain, MCMC and Langevin sampling modules
under `maths/sampling/`. Only ML imports those JAX kernels. Keep package
initialisers and worker imports safe for a fresh process. Load figure
backends lazily. Check dynamic discovery, external imports and runtime
initialisation separately from the static graph.

## 4. Responsibilities and checks

The [data model reference](datamodel-guide.md) describes present guarantees.
The following allocation identifies where an extension belongs and the
behaviour that would justify it.

### 4.1 `maths/` (layer 0)

Keep reusable operations on numbers and arrays here. Define each symbol,
shape, axis, unit convention and precision assumption at the point of use.
Where two backends need the same primitive, check their results before
claiming portability.

| Need | First useful check |
|---|---|
| Linear algebra in `maths/linalg` | QR solves the controlled full-rank problem in §8.3. SVD supports projection, reconstruction and low-rank approximation. Recover a known subspace even when singular vectors differ by sign or rotate within a repeated singular value. |
| Statistics | Merge weighted totals across unequal partitions and compare with one pass. An angular mean of 350° and 10° is 0° modulo 360° under circular averaging. |
| Sampling kernels | Check a named domain, ordered axes, units, support, draw law and reproducible state. A longitude interval crossing from 170° to −170° spans 20° under the stated eastward convention. |

Keep the choice of rank, scaling, population, fitting window and interpretation
with the consumer. A full SVD basis may permit recovery. A truncated basis
requires an approximation criterion. Avoid a common decomposition framework
until consumers demonstrate shared requirements (Q15).

### 4.2 `utils/` (layer 0)

Retain the existing [registry](guides/registry.md), [schema helpers](guides/schema.md)
and [fingerprints](../src/jrt/utils/hashing.py). The shared
[Issue](../src/jrt/utils/issues.py) lets the host and experiment report
the same diagnostic fields independently. The caller chooses what a
digest represents. Reordering dictionary keys preserves a configuration
fingerprint. Represent order-sensitive axes, features, levels, keys and
updates as sequences. File digests cover exact bytes. Defer BLAS thread
control until a measured CPU workload needs it.

### 4.3 `geoscience/` (layer 1)

Keep reusable physical calculations and coordinate conventions separate
from study choices. Give angle units, coordinate order and frame explicitly.
A spherical conversion of `(1, 0, 1)` should give latitude 45° and recover the
original vector including its length on inversion. Uniform latitude and
uniform surface area require different laws.

### 4.4 `datamodel/` (layer 0)

#### Catalogue ownership

`Dataset` owns named declarations. Attribute names are local to their table
or field. `Dataset.bind()` pairs them with borrowed, already available
sources and shares the bound tables with relationships. Keep display and
binding free of observation reads. A full `check()` scans parts before
relationships and reports the first violation. `items()` does no uniqueness
check. Explicit `at()` scans for another match. See the [access contracts](datamodel-guide.md#binding-validation-and-retrieval).

A source may be dynamic and a fixed archive may describe time-varying items.
The caller guarantees a stable finite snapshot per operation. The planned
reader must establish a coherent snapshot over the whole study. Equal
column lengths cannot catch a separately shuffled label array. Require
native co-registration, an explicit common ordering or a key map. Test a
deliberately mismatched label with unchanged shape and class counts.

#### Attribute axes

An `Attribute` describes a scalar or an indexed value with a common
meaning, value type, levels and unit. An implicit table key is a row
index within its ordering. An explicit key can include several fields and
need not cover a Cartesian product. Use typed labels consistently across
lookups and joins. Test a Boolean label against a numerically equal integer.

**M08c.** Declare shared dimensions once on the table. Each attribute
names the dimensions it uses in indexing order. Omitted axes and
`axes=()` both mean scalar. One component on a named axis gives shape
`(1,)`. A [fixed-shape cell](datamodel-guide.md#indexed-attributes)
covers every component position. A missing item stays absent. We can
reuse grid names and lengths without assigning physical coordinates
to arbitrary components. A field still measures scalars at grid positions.
The same [array check](../src/jrt/datamodel/attribute.py) can validate
either layout. Table keys, network endpoints and single-class targets
keep their scalar contracts. No separate dimension type is needed.

**Coordinate roles for future consumers.** Assign coordinate roles to
ordinary attributes on the collection. An attribute may have several
roles and depend on one or several dimensions.
Coordinates can label dimensions without uniquely identifying observations.
Allow multiple named coordinate systems with their frames. For example,
GOES scanning angles in radians can each depend on one axis. Derived
latitude and longitude depend jointly on both axes and projection metadata.
An image position remains valid where Earth coordinates are unavailable.
Transforming coordinates changes their description, reindexing changes
addresses and resampling obtains values on a different sampling domain.

#### Structural declarations

- **Grid axes and coordinates.** A uniform grid maps ordered indices to
  coordinates in a frame using origin and signed step. The field's arrays
  cover those indices. Vector components keep their order and units.
  A coordinate period alone cannot create a wraparound neighbour. A polyline
  preserves vertex order without requiring a measured value at each vertex.
- **Stored graphs.** A `Network` reuses node and link tables. Preserve isolated
  nodes, self-loops and independent link IDs. Use keyed link records for exact
  recovery, including when row-only traversal would omit an implicit key.
  A binary adjacency loses parallel events, and counts lose IDs. Reverse
  already keyed records to check the correspondence.
- **Trees.** `Tree` requires connectivity and acyclicity. A directed tree also
  needs one root and a single parent for each other node. A single node with
  no links is valid. A triangle plus an isolated node has the right edge
  count but fails connectivity.

For M01, `Dataset` calls [`Network.validate`](../src/jrt/datamodel/network.py)
to require two distinct field names before I/O. Equal values in those
fields still allow a general network loop. Standalone construction continues
to accept repeated names (Q19). A dangling endpoint requires bound data
and a diagnostic naming the offending event and node. See the
[declaration and binding tests](../tests/datamodel/test_network.py).

### 4.5 Decisions that belong above the catalogue

| Consumer | Responsibility | Failure that distinguishes it |
|---|---|---|
| `problem` | Define answers, evidence, constraints, estimands and weights. | A later issue time can admit a revision without editing the archive. |
| `representation` | Specify correspondence, input and output conventions, and what survives. | A transpose preserves shape while changing a named pixel. |
| `plotting` | Present labelled data and predictions. | A panel mean computed before selection uses other panels' data (§9). |
| `data` | Resolve physical reads, apply eligibility, fit permitted preprocessing and supply occurrences. | A random split by row position can change membership under row reversal (§7). |
| `ml` | Implement numerical models, costs, estimators, direct solvers and updates. | Differentiating an estimated gradient again changes the requested quantity (§8). |
| `evaluation` | Align answers, establish coverage and reduce under the declared measure. | Averaging batch RMSEs changes the answer with batch boundaries. |
| `run` | Schedule prepared work, progress, events, logs and checkpoint publication. | A direct job must work with training hooks that raise if called. |
| `experiment` | Validate, bind, prepare fresh components, adapt host calls and expose the selected fit. | A second run must start independently and a fitted answer must survive cleanup. |
| `experiments/` | Supply study assumptions, components, comparison and research evidence. | A neighbour exposing a new input changes the evidence available to one method. |

## 5. Contracts between packages

The following arrows describe runtime calls. The host never needs a reverse
import to reach a prepared operation.

```text
research declaration
        |
        v
experiment  --> problem + representation + catalogue
        |            |
        |       resolved requirements
        |            v
        +-----> data access --> keyed readings --> adapter --> numerical method
        |                                           |                |
        |                                    keys and masks     numerical output
        |                                           |                |
        |                                           +--> decoded answers --> evaluation
        v
run.execute(job) --> prepared operations, providers and events
        |
        +--> execution record --> experiment --> public run and fitted answer
```

The draft [Phase 2 interfaces](jrt-v3/Specifications/JRT-v3-phase-2-interfaces.md)
name observable results. Put a contract with its consumer. Use plain values
or a small callable when a dedicated shared type would create a reverse import.

| Boundary | Contract |
|---|---|
| Binding to reader | `experiment` compiles the problem into reader requirements. `data` accepts resolved fields, keys, eligibility, partition, reference access and transforms through its own interface. It need not interpret a problem object. |
| Reader to numerical method | The adapter retains source and answer maps on the host. Supply only requested arrays, alignment indices, masks, weights and numerical context. Identifiers used for joining can reveal a target if sent as features. |
| Numerical method to host | The adapter turns a solve result or numerical step into a host report. ML supplies step status, update counts, draw counts, diagnostics and reducible contributions. The host owns the progress counters and event format. |
| Answer to evaluation | Use the same selected inference and decoding path as a researcher. Pass labelled values, keys, units, validity, expected population and independently permitted references. |
| Providers to host | The adapter exposes named owners. The host coordinates a common boundary. Each provider describes, captures, checks and restores its own state. |
| Host to caller | Export is opaque to the host. `experiment` assembles a public `Run` with metrics, history, artifacts, retained predictions or a reason for absence, and a `Fitted` result. |

## 6. One run, end to end

The [declaration entry point](guides/experiment.md) is `jrt.experiment.Experiment`. A declaration can
come from Python or a named YAML document. Both paths use the same validation
and preparation. The [example configurations](jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml)
are design fixtures until their registered components exist.

1. **Describe and validate.** Show known defaults, selected roles, assumptions
   and deferred checks without constructing a model, opening an observation
   source, taking a draw or starting a logger. See [§10](#10-registry-and-configs).
2. **Prepare.** Bind a snapshot, establish the requested population and
   partition, resolve evidence, fit training-only transformations and
   initialise the required components. Confirm effective precision, dimensions,
   parameter ownership and supported operations. Close opened resources on
   failure. A restore uses the [restore path](#restoration) before consuming data.
3. **Inspect.** Each preparation owns fresh mutable state. Descriptions and
   state summaries read existing information. Show [what remains available
   after cleanup](#prediction-retention-and-recomputation) before the researcher
   relies on recomputation. Derive shapes from declarations
   or a separate, replay-safe preview. Compare the next key and draw with
   an independent expected schedule as well as an untouched preparation.
4. **Execute once.** Open an active run record only after successful preparation.
   Dispatch a direct job to `solve()` exactly once. An iterative job supplies
   `batches(epoch)` and `step(batch)` to the host Trainer. The prepared job
   carries the control schedule. Passive callbacks receive read-only events.
5. **Select and evaluate.** Keep test evidence out of selection, stopping and
   schedules. Preserve the latest resumable state before switching
   to the selected state. Evaluate the designated final split and export that
   same selection. Recompute the score from the export as a control.
6. **Close.** Preserve success, stopping reason or failure. An invalid mask
   during a step must produce `STEP_FAILED`, mark the run failed and preserve
   the last good checkpoint. Release owned resources even on failure. Closing
   twice is harmless. A consumed or closed preparation cannot run again. Calling the
   original declaration's `run()` prepares afresh.

The host owns epochs, completed logical steps, validation, patience and
checkpoint cadence. Each update rule owns its optimiser and schedule counter.
The owner of each random stream records its position. Keep device contributions
buffered until reporting or control requires them. Check invalid numerical
results before accepting a transition or publishing state.

A step limit counts completed logical steps across epochs. Reject an epoch
budget on an unbounded stream. An empty required group fails before updating
unless a declared skip rule applies. A skip records consumption and reason
without advancing the affected optimiser or completed-step count. Fail a
finite epoch with no completed step unless already stopped. An unbounded
stream that can skip forever needs an explicit progress policy (§15).

## 7. From observations to readings

### 7.1 Stores

Reuse `Dataset.bind()` for accessible sources. Add physical adapters for
specific formats when required. The reader owns opening, physical indexing,
resource lifetime and snapshot verification. An explicit-key scan is a useful
correctness reference. Repeated full scans for each item in a large epoch
justify a snapshot-specific index. Compare indexed results with keyed scans.

Preserve the logical description, physical layout, source version or digest,
and correspondence as distinct information. A repack can change the file
digest while preserving every observation. A change of units or reassignment
of a label can change the study even if array shapes match. Fully check a
store when building it. Identify the scope of any sample check on later reads.
A catalogue location remains descriptive. The housing reader opens a CSV
or consumes Python rows as specified below.

**29 December 2026 · Housing sources.** Support both `prepare(source=rows)`
and `data.dataset.path` so that a notebook and a configuration-driven run
can share a binding check. A declaration with both sources is ambiguous and
fails. Resolve a relative dataset path against the YAML parent, preserved
through edits. Require an explicit `base_dir` for relative paths from a
Python mapping to prevent a later working-directory change selecting
different observations. The [layout test](../tests/integration/test_housing.py)
uses two physical CSV layouts and one logical price binding. Capture an
owned, finite snapshot and close opened streams even on binding failure.
The sorted-key shuffle uses a local seeded generator. Round cumulative
partition boundaries to the nearest integer, with ties to even.

**29 December 2026 · Scalar regression.** The `table` selector takes
a bound table, one explicit sortable string or integer key, a vector
of inputs and a single uniformly weighted mean request named
`prediction`. The paired reference supplies the requested quantity.
The existing `housing` declaration supplies its original roles and units
for CSV or Python rows. Both routes bind before the shared projection.
Check separate roles, types and units before fitting. A raw row supplied
later to a predictor carries no unit declaration. The caller must use
the units of the fit.

The [export](../src/jrt/experiment/fitted.py) retains the request and
ordered input units for bound tables in `jrt.linear-scalar.float64.v1`
or `jrt.mlp-scalar.float32.v1`. A changed input unit invalidates reuse
even when all numerical values match. The original price formats retain
their conventions and layout identities. Restore fitted statistics when
continuing a run, including linear standardisation.

### 7.2 Views

The dataset's native organisation is its implicit default view. Alternative
views are independently inspectable declarations in `representation`.
Reuse the catalogue structures for the view domain, value space, address
map and structure, as in the [frozen definition](jrt-v3/Specifications/datamodel-v0.1.md#representation-and-storage).

For a lossless view, granularity follows the division of indexing
dimensions between item identity and components within an item. On a
complete domain, a measurement on `K × A` equivalently assigns each
item in `K` a value indexed by `A`. Preserve the admissible addresses
for sparse or dependent domains. Group named attributes into dimensions
or expand them through explicit correspondences. Retain heterogeneous
types, units and meanings. A layout change alone need not change
granularity or imply scientific structure.

Distinguish observation identity, view item identity, sampling, partition,
prediction and evaluation units. Reuse keys and relationships. Pixels may
have keys `(image_id, row, column)` while sampling, predicting and scoring
by image. A study can hold out writers by `writer_id`. Changing the view
must preserve that policy and the intended statistical unit.

A pure view maps a **destination address back to the source**. A bijection
on the declared addresses recovers the original layout. More general mappings
can retain a relation or auxiliary information. Choose the guarantee before
selecting a representation.

**M08d.** [GridView](../src/jrt/representation/grid.py) covers a complete
two-dimensional grid per item. Its destination is an indexed table, with
one attribute per channel and the ungrouped columns retained. The mapping
for one channel is `(i, j) → source name`. The part and row key pass through
unchanged. The [example](guides/experiment.md#recover-named-pixels-from-a-grid)
shows a projected read and the inverse of a complete row. A separate
pixel collection would change the item key and needs its own correspondence.

The existing `grid` selector specifies axis order and channel names.
The source supplies the actual grid and maps at binding. A channel
requires equal scalar declarations, keeping different units, meanings
or levels in separate attributes. A bijection verifies recoverability
under the declared map. An independent value at a known position can
expose a wrong convention, even when the round trip succeeds.

| Promise | Example | What to compare |
|---|---|---|
| Exact recovery | Flatten a labelled grid, rearrange channels or form non-overlapping patches. | Invert the mapping for every key, value, component, unit and convention in scope. |
| Approximate recovery | Truncate a fitted basis. | Bound the error under a stated metric and domain. |
| Sufficiency for a question | Store degree for a degree query. | Derive that answer. Equal degrees can conceal different neighbours. |
| Estimation | Reconstruct an hourly position between reports. | Compare with independent evidence and retain the method and uncertainty of the claim. |

Record whether structure is measured, chosen, derived or learned. A reversible
learned permutation can induce unhelpful neighbours. Reversibility alone
cannot validate a geometric prior.

**First consumer.** The [digit tutorial](../notebooks/tutorials/01_datamodel.ipynb)
uses one-based pixel names. For row `r`, column `c` and width `W`, the array
index is `(r−1, c−1)` and the row-major offset is `k = (r−1)W + c−1`.
Recover the name using `r = floor(k/W)+1` and `c = (k mod W)+1`.
The notebook grid assigns one-based coordinates to those zero-based indices.

| Name | Index | Coordinate | Offset at width 28 | Training row 0 |
|---|---|---|---:|---:|
| `6x13` | `(5, 12)` | `(6, 13)` | 152 | 3 |
| `13x6` | `(12, 5)` | `(13, 6)` | 341 | 0 |

Preserve archive identity, member, split, row key and label separately from
features. Recover the original keyed pixels under a vector, image and shuffled
coordinate–value pairs. A different convention works when declared with
its inverse. The [consumer check](build-map.md#independent-digit-check)
uses the Python view. Source-specific configuration syntax remains open.

#### Operations and their applications

**Agreed direction.** An attribute describes a
property of an item. A computational quantity may supply an intermediate
result without becoming a visible attribute. A pure view reorganises
unchanged measurements. A representation can also calculate, fit,
aggregate or derive values. Keep the calculations outside Layer 0 and
preserve their origin even when results come from a stored product.

The researcher defines or selects an operation independently of each
application. A study can call a geoscience package, another trusted
package or local Python code as one operation. The researcher decides
which steps to expose individually, which outputs become attributes,
their scientific meaning, method and assumptions. A single operation
can produce several outputs, such as latitude, longitude and validity.
Do not infer a calculation graph from a function body.

For each application name the arguments, their source quantities and the
destination-to-source correspondence for each role. For example, a
difference can use the same temperature twice at two distinct times.
Preserve occurrences and order. A set of column names would lose the
roles. Resolve dependencies backwards from requested outputs, then
execute in dependency order. Reject known incompatibilities offline and
defer checks requiring observations to binding or application.

**M08e.** A [Python application](../src/jrt/representation/application.py)
pairs an ordinary callable with source and destination tables. For each
role it owns the source attribute name and a map from destination keys
to source keys. Roles can share an attribute or even an address. A
single map per column would lose the two time choices in the
[temperature example](guides/experiment.md#apply-a-function-to-keyed-observations).
Destination keys describe distinct items. The request sequence separately
preserves order and repeated occurrences.

```text
requested keys -> check every role and permission -> one projected scan
               -> match records by key -> call by role -> check named results
```

The caller resolves the problem's rule for the stage and snapshot.
Each check sees the request, role, bound part, attribute and source
key. A missing permission blocks the read. The bound scanner checks
projected values across the source. Only requested, eligible cells
reach the operation. The result table checks the declared output
structure. The researcher verifies the scientific method and units.
The first implementation covers one application on a finite table,
including a bound grid view. It leaves multi-step dependency resolution
and fitted export to the adapters that need them.

Use existing `data.bindings` for names. Keep physical reads in `data`.
The problem sets evidence permissions. Experiment preparation resolves
them for every dependency, including fitted statistics and external
lookups. Supply aligned, eligible arguments or scoped retrieval access.
Record source versions, operations, effective parameters, mappings, fit
support and guarantees. Trusted code can still perform undeclared I/O.
Validate the resulting keys, units, validity and coverage independently.

Use ordinary callables and existing trusted registrations first. Today's
scalar regression adapter checks factory identities before opening data. Future
adapters need to establish compatible inputs, effects and export behaviour
for study-supplied operations. Preserve the safety check until then.
Distinguish independent blocks, neighbourhoods crossing block boundaries
and population reductions. Keep concrete host blocks separate from future
Dask scheduling, and differentiable work in ML. Defer a generic executor,
operation hierarchy and dedicated derived-attribute type.

### 7.3 Source items and learning samples

A reading can group several observations into one forecast window, one image
into many pixels, or one system into several independent request groups.
Keep ordered source and answer keys, their correspondence, references by role,
units, validity, layout and exclusion reasons. Different groups can have
different lengths. The heat coefficient has one key per system even when
the field has many point keys.

| Situation | Required interpretation |
|---|---|
| No observation | Absent address. A lookup can raise `KeyError`. |
| Observation with unavailable measurement | Existing key with a declared validity convention. Decode a sentinel only if unambiguously reserved. |
| Recorded zero | Valid observation with value zero. |
| Padded position | No source occurrence and zero contribution. |

Start with explicit validity in the binding where needed. A separate validity
relation avoids widening every scalar attribute. Reject ambiguous duplicate
addresses. Distinguish replicated observations by their source key and sampled
repetitions by occurrence. Drawing A, C, A from values 3 and 7 gives mean
`13/3`. Deduplicating before reduction gives 5.

### 7.4 The pipeline (Grain)

Keep `DataModule` as the reader's preparation and teardown interface. Its
constructor can hold names and options. Setup binds the resolved reading,
partition and preprocessing for the preparation. Restore saved transforms
without refitting. A direct solver can consume an in-memory design without
workers. Check it against the same eligible, ordered stream of unshuffled rows.

**29 December 2026 · Finite training.** Use the in-memory key index for
the first iterative consumer. Traverse the partition in order unless the
study selects `data.sampler: {_target_: shuffle}`. That reader permutes the
training keys once using a private generator seeded with
`jrt/train/{seed}/{epoch}`. Explicit epoch numbers make inspection
independent of draws. Pad within an epoch, keeping the physical item count
and validity separate. [Check both orders and tails](../tests/data/test_housing.py).

For iterative reading, keep Grain as the planned pipeline backend. The host
requests **one traversal for an explicit epoch**. The reader owns the ordering,
sampling, tail policy, padding and prefetch within it. Repeating three items
twice before batching by two can mix the end of one epoch with the beginning
of another. Verify the actual occurrence sequence, epoch boundaries, dropped
items and next unread position. A prefetch cursor can be ahead of consumption.
A worker failure must propagate to the run.

**M08f · Classification batches.** [ClassBatches](../src/jrt/data/classification.py)
reads a finite bound table with one explicit ID and one quantitative
attribute, scalar or indexed. Native attributes and grid views supply
their own axis order. It checks the requested key, reference and
partition against the declaration before a projected scan. The source
must already align its pixels and labels. Count each training member once
in catalogue order, independently of later sampling. Group the requested
IDs before fetching their records so a repeat keeps its own position.

The [example](guides/experiment.md#prepare-keyed-digit-batches) returns
one unscaled float32 NumPy block in item and grid axis order, int32
logit positions and a Boolean mask. A padded zero and a valid class
position zero share a value. Only the valid one has a key. Keep the
classifier's channel layout and any intensity transform open for the
researcher.

### 7.5 Splits and fitted statistics

- Partition logical keys. Keep grouped holdouts intact. For chronological
  studies check the footprint of each input, derived feature, target and
  fit. An event beyond the boundary needs the study's policy (Q3).
- Retain the split manifest or a reproducible rule and key ordering. The
  [housing layouts](jrt-v3/Worked-example/README.md) reverse row order
  and rearrange columns. Compare membership independently of
  the seed. For exact replay also compare occurrence order.
- Fit statistics, categories, class weights and bases only on permitted
  training evidence. Record the fitted values, supporting keys, units and
  time of availability. A transform fitted later can leak information even
  when all raw features predate the cutoff.
- Keep the identity of the **fitted transformation** with the layout and
  completed stages. Equal feature order with two different training means
  must fail an encoded-input compatibility check. Raw and matching encoded
  inputs should each reach a single decode. REG-01 maps 0.5 back to CAD 425,000
  using mean 400,000 and scale 50,000.
- Check the estimand separately from invertibility. For equally likely prices
  1 and 9, exponentiating the mean log price yields 3. The arithmetic mean
  is 5. That difference requires a scientific decision.

**29 December 2026 · Housing MLP.** A batch of six numbers can carry
the wrong city order or the wrong training mean. Expand each categorical
coordinate in place, sorting the training labels so row order cannot
choose the columns. The [fitted vector](../src/jrt/representation/__init__.py)
owns this vocabulary and the numerical coordinates. The [scalar regression adapter](../src/jrt/experiment/fitted.py)
identifies the complete mapping with a versioned fingerprint of raw feature
order, fitted means, scales, categories and the target transform. Reuse an
encoded matrix only with that identity. It describes the mapping and does
not authenticate caller-supplied values. The [controls](../tests/integration/test_housing_mlp.py)
hold width fixed while changing one mean, and separately hold transforms
fixed while changing model width.

Fit the population statistics over the full training partition for this
fixture (Q4). Keep key projection, categorical expansion and concrete NumPy
batches on the host. The [NNX transition](../src/jrt/ml/_nnx.py) uses the
study seed for dense layer initialisation, float32 parameters and a scalar
linear head. The two GELU layers use the JAX default approximation.
Training uses standardised prices. Evaluation and raw inference share
the same forward and CAD decoding operations. Checkpoints retain the
mapping with the source identity, partition and live state inventory.
Reloading a predictor requires only the selected parameters, architecture
and mapping. Exact MLP continuation reconstructs the saved mapping and
checks its identity before applying any state.

For SVD, the numerical decomposition belongs in `maths/linalg`. A fitted
preprocessor keeps the training mean, basis, scaling, rank and channel map.
Scores have item and mode identities. Restore units when projecting back
to physical fields. A learned basis belongs with its numerical model.

For data larger than memory, consult the [SVD-ROM implementation
reference](https://svdrom.readthedocs.io/en/stable/contents/svd.html)
(documentation checked 28 December 2026). It illustrates how a Dask-backed
Xarray array can retain named dimensions through a truncated SVD. Its
direct and randomised methods have different chunking and approximation
constraints. Keep those choices visible to the consumer. This reference
leaves JRT's backend and dependencies open.

### 7.6 Virtual points

Record the target measure and draw law separately. For values 0 and 10,
a uniform population has mean 5. Sampling with probabilities 0.9 and 0.1
gives an expected unweighted mean of 1. Any correction needs adequate
support and an explicit estimator. A deliberate change to the training
criterion must be visible alongside the evaluation measure.

| Purpose | State owner | Control |
|---|---|---|
| Select eligible observations | Reader or observation sampler | Preserve occurrence identity and the partition. |
| Approximate a domain integral | Numerical estimator | Specify bounds, coordinate order, units, target measure, proposal and refresh schedule. Generated coordinates are separate from measured records. |
| Sample a model | Model sampler or estimator | Preserve chain state where required. Check the transition itself and the stationary target assumptions. |
| Evaluate a fitted model | Evaluation procedure using the fitted sampler | Use independent starts or streams as declared. Leave training chains, statistics and draws unchanged. |

A numerical sampler can serve several roles. It acquires no authority to
choose the scientific measure. The heat residual uses generated points.
The persistent negative phase advances model particles. Their stream
positions and state have different meanings.

### 7.7 Where it runs

Keep host reading, fitted preprocessing and worker imports independent of
device initialisation. Transfer numerical leaves at the main-process boundary.
Use string identifiers on the host unless explicitly encoded. Test Linux
parallel reading, Windows spawn and prefetch, string IDs through batching,
and deterministic continuation with a partly consumed epoch before claiming
portability. Whole-array work may justify a separate backend later.

### 7.8 Forecast example

For a six-hour forecast at 09:05, request `(station, issue 09:05, valid 15:05)`.
An 08:00 reading publishes as 284 K at 09:00 and 290 K at 09:15. Under
`published_at ≤ issue_time`, select the earlier revision. Change the later
value alone. Eligible inputs, fitted features available at issue and the
fixed-method prediction must stay unchanged. Move the issue to 09:15 to
check inclusion. Retain both revisions in the archive.

In the six-station fixture the four selected neighbours for D are A, B, C
and E. Use the agreed example direction **from selected neighbour into the
forecast station**. All five other stations select D among their four nearest.
Reversing the edges can give D five incoming messages and still pass a
permutation test. Check incoming identities, the distance tie, consistent
permutation of keys, masks and edges, and a deliberately mismatched key.
Other studies choose their own geometry and direction.

A graph that gains neighbouring evidence unavailable to a table method
changes the comparison. Establish the permitted evidence for both methods
before comparing them. The time grid, tied revisions, final reference and
history policy for a real archive require explicit study choices (§15).

## 8. Learning and evaluation

### 8.1 What a method must specify

A model supplies a candidate computation. A cost defines the criterion.
An estimator supplies the requested value or derivative and describes its
approximation. An optimiser changes selected variables. A procedure orders
these operations or solves directly. A supervised preset can supply the
ordinary estimator. An explicit estimator replaces that default. A direct
solve needs no optimiser.

For any computation identify the participating indices, units, interaction,
boundary convention and order of reduction. For example, a centre at 293 K
and neighbours at 291, 292 and 295 K give an equally weighted RMS difference
of `√3 K`. With horizontal spacing 10 m and vertical spacing 20 m, a spatial
derivative needs distances and a different unit. Make that a separate
operation. See [framework pp. 10–15](jrt-v3/JRT-v3-mathematical-framework.md#10-quantities-and-operations).

### 8.2 The parts declare what they need

A component exposes the input and output roles, supported representations,
precision, required state, effects and adjustable variables relevant to its
caller. Resolve only the contracts needed by the chosen method. Reject a
known nonlinear model with least squares before constructing it. Verify
dimensions and live variable ownership when they become available. A
classification loss receives logits with the intended vocabulary. Decode
probabilities once when answering. Reorder vocabulary and columns together
to check that named probabilities survive.

#### Class probabilities

Use the explicit categorical levels from the catalogue, including classes
absent from training. Report training counts by declared label. Representation
owns the reversible mapping between typed labels and logit positions.
Preserve both orders in fitted exports. Check output width against the
whole vocabulary. Keep the original logits for cross-entropy. Decode the
full distribution once for answering and retain stable log probabilities
for negative log likelihood.

By default return every winner in catalogue order. A label wins when
`p_max − p_label ≤ tol`. The optional `first_declared` interpretation
returns the first such label in the original declaration. Accuracy makes
its own choice. The default awards `1/k` when the truth is among the
`k` winners and zero otherwise. Its `first_declared` alternative awards
one only for the first. Neither decision alters probabilities or negative
log likelihood. Avoid random tie breaking. Permute labels and logits
together while holding catalogue order fixed.

### 8.3 Fitting and using

For the controlled linear fixture, let `n = 3` observations have scalar
features `x = (0,1,2)` and responses `y = (3,5,7)`. Let `X` be the `n × 2`
design with columns `1` and `x`, and `θ = (b,w)` the intercept and slope.
For nonnegative penalty weight `λ`, minimise

$$
J(\theta)=\frac{1}{n}\lVert X\theta-y\rVert_2^2+\lambda w^2.
$$

Use **reduced QR factorisation** for the first full-rank direct solve.
For `p` independent columns of an `n × p` design, `X = QR` with orthonormal columns of the
`n × p` matrix Q and upper triangular `p × p` matrix R. Solve `Rθ = Qᵀy`.
This avoids forming `XᵀX`, which squares the condition number in the
2-norm. Normal equations can accumulate small sufficient statistics over
a stream but require separate stability and scaling checks.

For ridge, append the row `[0, √(nλ)]` to X and a zero to y before QR.
The intercept remains unpenalised. Centering gives `b = 5 − w` and
`w = 4/(2 + 3λ)`.

| Case | Intercept | Slope | Prediction at 4 | Training objective |
|---|---:|---:|---:|---:|
| Ordinary least squares | 3 | 2 | 11 | 0 |
| Ridge, λ = 2/3 | 4 | 1 | 8 | 4/3 |

These are analytic targets. Adding `λ` to the slope diagonal of the
unnormalised equations gives 1.5 instead. Penalising a standardised slope
also changes the objective. For `z = (x−1)/√(2/3)`, the same weight on the
squared z coefficient gives raw slope 1.2 and prediction 8.6. Record the
penalised variables, coordinate space and reduction. Optimiser weight decay
needs its own interpretation.

LIN-01–04 compare direct and iterative fits with this **unscaled** design.
RUN-01 uses a separate, full-rank housing design with three transformed
features. A rank-deficient design needs an explicit solution policy.
Choosing SVD for a different task commits nobody to a particular rank
threshold or minimum-norm solution.

### 8.4 Models

Use Flax NNX first for new numerical modules. Establish compatibility with
a small supervised transition, evaluation and state recovery before porting
older code (Q17). Preserve reusable numerical primitives and test custom
model implementations independently. Each new preparation gets fresh
mutable variables, statistics, optimiser state and randomness.

Use live identity to identify a shared variable. Record stable owner and
alias paths for restoration. Equal arrays may belong to different owners.
If an encoder uses W and a decoder its transpose, summing all entries of
both gives derivative 2 per entry. SGD at 0.1 must subtract 0.2 **once**.
Require one checkpoint entry with restored sharing. Reject unordered
competing writers before training, naming the conflicting selections
(STATE-01–02).

### 8.5 Procedures

`ml.TrainerModule` performs one logical numerical transition. A custom
operation can supply its own update sequence without inheriting a host
training loop. The module returns contributions and diagnostics. The host
`run.Trainer` handles iteration and controls described in [§6](#6-one-run-end-to-end).

| Procedure | What moves and what stays fixed | Control |
|---|---|---|
| Supervised | Differentiate a scalar estimate once for selected parameters. Preserve inactive state. | Change padding values, including invalid values, and compare valid statistics and gradients (KEY-04). |
| Heat | Take coordinate derivatives of the callable field, then differentiate the criterion in parameter space. Generated points have no optimiser state. | Four constant residuals 1, 2, 3, 4 give a sum of separate mean squares of 30 even when generated points double. Keep the reference coefficient out of training (HEAT-03–06). |
| Adversarial | Reuse one real batch for five discriminator updates then one generator update. Draw fresh noise each time. Preserve inactive parameters and differentiation through the discriminator input. | At generator output zero with discriminator logit twice the input, the specified generator derivative is −1 (GAN-03). |
| Persistent energy | The estimator owns negative chains. The kernel advances points with parameters fixed. Hold negatives fixed for the parameter gradient. Consume that gradient once. | Separate means give `0.5 − 0.375 = 0.125`. SGD from 1 at rate 0.1 gives 0.9875 (EBM-01–02). A surrogate cannot establish a measured likelihood. |

Inspect model statistics, stochastic layers and training streams before and
after evaluation. An observational validation may consume its own randomness.
It must leave the next training transition and subsequent scheduled selection
unchanged. Use separately identified streams when these draws affect control.

**29 December 2026 · Linear updates.** The [supervised
module](../src/jrt/ml/training.py) defaults to a paired mean squared
error. The general gradient module requires a declared scalar estimator.
For both paths, remove invalid operands before matrix multiplication and
differentiation. Empty groups fail unless `on_empty: skip` is declared.
[The compiled transition](../src/jrt/ml/_nnx.py) computes the next
parameters and Optax buffers as candidates. Check finiteness before
publishing either. Each preparation owns its state. The
[masked transition tests](../tests/ml/test_training.py) use populated
Adam buffers so an accidental reset is visible. The scalar regression adapter
converts numerical reports to host events. The host has no backend dependency.

For the unscaled comparison apply one `ridge` penalty to all slopes,
with `strength` denoting λ in §8.3. Record the objective separately from
the data MSE. Reject ambiguous standardised penalty coordinates until
a consumer chooses their interpretation. Both paths export the same
logical price predictor for evaluation and inference.

### 8.6 Evaluation

Keep evaluation usable for direct, iterative and non-learning answers.
Compare by request and complete key, resolve the reference relation, check
units and labels, then enforce [coverage](#the-population-to-account-for).
Detect duplicates across batches and workers. Resolve invalid positions
before arithmetic. Multiplying a NaN by zero can still spoil a result.

For eligible observations with scalar errors `eᵢ` and nonnegative weights
`wᵢ`, merge the sums `Σ wᵢ eᵢ²` and `Σ wᵢ`. With positive weight, divide
once and take the square root. With equal station weighting, accumulate
those totals **per station**, average station MSEs and take one square
root. FC-04 gives `√50` by station and `√(100/101)` by observation. Moving
the singleton station into the last batch must preserve both quantities.
Enforce the requested empty-station rule, including stations without any
remaining row. An exact metric needing all scores must specify how to
collect them.

The forecast example deliberately trains per observation and scores per
station. Record both choices. Count a system coefficient once even if a
display repeats it at every field point. Compare generated and observed
populations without joining draw IDs to observed IDs. Matching means and
covariances alone cannot establish sample quality.

Use only validation metrics for metric-based selection or early stopping.
The draft schedule validates at finite epoch end unless a step interval
is specified. A monitored unbounded stream needs an explicit interval.
Keep the earlier best on ties.
Without a monitor export the last successful state. Capture improvements
even between periodic checkpoint writes. A monitor with no possible
observation needs a declared policy before use (§15).

### 8.7 External reproduction

The researcher's first external application is to reproduce their existing
results in the **Precursors repository**. The researcher owns the reference
results, inputs, evaluation and evidence there. The external study and JRT's
internal acceptance programme can proceed independently. The earlier
`cyclone_jax` reproduction requirement is retired. Historical failures
remain useful [regression examples](#14-known-issues).

The [track example](jrt-v3/JRT-v3-architecture-update.md#5-what-the-precursors-study-would-test)
illustrates a separate design question. Keep native reports and revisions,
ERA5 values and conventions, proposed track associations and requested
hourly positions distinguishable. An hourly axis supplies requests. It
cannot establish the intervening positions. Withholding a report also
requires excluding inputs derived from it. A retrospective reconstruction
using later anchors and an issue-time forecast use different evidence.
The example sets no protocol for the external reproduction.

## 9. Plotting

```text
labelled observations or answers --> prepare --> frame --> cells --> marks
                                                            |
                                                          camera
```

Preserve the earlier division of work. The frame selects subsets. Apply
panel-level operations to those subsets. Marks display the values. Camera
settings control the projection or view angles without altering observations.
Use declared labels, units, keys and provenance or require them from a caller
supplying plain arrays. A valid-looking map with shuffled locations is still
wrong. Compare rendered positions and panel values with keyed examples.

Keep physical bounds, normalisation ranges and display limits distinct.
For a class contrast check the two subsets, the sign and unit of their
difference, finite colour limits in the presence of missing values and
the diverging centre. A metric figure includes the approved baseline and
best value. Label tier 1 and 2 figures “not for conclusions”.

Researchers make post-run figures in notebooks. For a requested training
figure the experiment supplies a prepared callback with the chosen preset,
items and cadence. The host schedules it. The numerical method and host
need no plotting import.

## 10. Registry and configs

Retain the [existing registry](../src/jrt/utils/registry.py) and
[Python schema helpers](../src/jrt/utils/schema.py). Each package describes
its components. `experiment` coordinates validation and binding. A new
compatible implementation needs a registration and a configuration change.
An ordinary function used internally needs neither.

### Registry and schema invariants

- Require nonblank unique names and aliases, inspectable signatures and
  explicit options. Reserve leading runtime inputs in contract order for
  functions. A signed error exposes reversed `y_true` and `y_pred` where
  squared error cannot. Use the agreed truth-first convention.
- Keep registration atomic. A validator or caller-supplied iterable cannot
  write to the same registry mid-operation. Validate metadata at registration.
  Check option **values** separately when resolving a declaration. A negative
  width can satisfy a Python signature.
- Keep schema rules read-only and registry and schema independent. Pass
  validators from the caller. Check the [registry tests](../tests/utils/test_registry.py)
  and [schema tests](../tests/utils/test_schema.py).
- Limit discovery to trusted modules. The current registry can import
  modules on lookup. Arrange discovery explicitly before pure validation.
  The configuration cannot name arbitrary modules to import. A study
  registers from its own entry point, respecting any module allowlist.

### Registry selection

Only `_target_` selects an entry. `name` remains a normal option. The current
`resolve()` fills defaults and canonicalises declared children, omitting the
root selector. It passes ordinary mappings through, and mutable defaults
can be shared. `build()` resolves again, builds children first and either
calls a factory or binds a function's options. See the
[resolution tests](../tests/utils/test_registry_build.py).

The experiment must also canonicalise the root, walk role maps and lists
at the appropriate slots and own the effective options, including nested
values. Preserve source paths for diagnostics. Use a deferred callable
for a model needing `(input_spec, output_spec, rngs)` at preparation.
Record intentional sharing in a composite factory. Repeating a declaration
creates independent instances. Do not allow a late keyword override to
silently change a resolved experiment.

### Notebook experiments and explicit replacement

**Changing settings.** Edit a study by replacing its immutable declaration
with a new one. For example, replace the hidden widths `[128, 128]` with
`[64, 64]` and validate the resulting study. The original declaration, its
prepared objects and its record must still describe the first widths. A
rejected edit leaves the original usable. No registry write is necessary.

**Changing an implementation.** Register variants under distinct names.
Only the registry's `replace()` may update an
entry. It preserves the canonical name and omitted fields. Supplying aliases,
metadata or child components replaces the corresponding field as a whole.
Previously built instances retain their bindings.

An experiment owns an immutable snapshot of the supplied settings. Compare
effective component versions and identities at preparation with those
validated. A changed registration requires fresh resolution and validation
before use. Test a modified nested width list and a replaced entry between
validation and preparation. Never attribute changed behaviour to the old
resolution. An explicit Python factory must declare runtime requirements
and fresh construction. Expose any limit on reconstruction before asking
for replay.

### Backend options

A wrapper names JRT options explicitly and can expose a mapping for a
backend's own settings. The registry checks the outer name, the owning
wrapper or backend checks nested settings. Keep them in the resolved
record after sanitising sensitive information.

### Comparison tolerance

**M08b · 29 December 2026.** The [Phase 2 schema](jrt-v3/Specifications/JRT-v3-phase-2.schema.json)
accepts a finite nonnegative `tol` alongside `seed` and `precision`. Its
default is `0.0` for exact comparison at either precision. A component
can opt in through its registration. This keeps an unrelated solver's
stopping rule independent even if it has an option with the same name.

The [resolver](../src/jrt/experiment/resolution.py) checks the submitted
selector for an explicit value, including zero. Registry defaults alone
would lose this distinction. Resolve children before validating the
[parent's effective options](../tests/experiment/test_validation.py).
Keep the declaration intact and record the experiment and component
values in the [effective settings](guides/experiment.md#set-a-comparison-tolerance).
Accuracy uses an absolute probability gap. Scientific thresholds belong
to their quantities. Verification tolerances remain independent, including
every Phase 3 limit.

### Configuration stages

Use the [Phase 2 schema](jrt-v3/Specifications/JRT-v3-phase-2.schema.json)
as the single structural specification for version `3.0-draft.2`. The current
Python helpers cover a different job. On 28 December 2026 the researcher
approved `jsonschema==4.26.0` and its installation in Conda `jrt`.
The [resource test](../tests/experiment/test_structure.py) checks that
the wheel carries exactly the agreed schema. A Python declaration and a file should resolve to the same
scientific settings when they describe the same study.

| Stage | Contract and discriminating failure |
|---|---|
| Parse | Safe YAML, string keys and duplicate detection before conversion. Select one document by unique name. Ambiguous or missing names fail with `CONFIG_SOURCE`. |
| Shape | Apply Draft 2020-12 to the parsed document. Both budgets, both update forms or an invalid test monitor must give `CONFIG_SHAPE` at the original path or containing rule. Preserve all CFG-02 variants. |
| Resolve | Check every registered selector, default, option and child. A misspelled learning rate gives `REGISTRY_OPTION`. Retain the canonical identity and reapply the built-in structural constraints to known aliases. |
| Compatibility | Match roles, batch sums, keys, requests, units, output meaning, estimators and validation monitors. Known incompatibilities fail with `INCOMPATIBLE` before any factory. |
| Prepare | Resolve deferred source and state facts as soon as available. Report missing mappings as `BINDING` and competing updates as `STATE_CONFLICT`. Close acquired resources. |

The schema's custom procedure branch accepts selectors other than literal
`trainer` and `least_squares`. An alias could therefore bypass the trainer's
exclusive budgets or multi-model update requirements. Apply those rules on
the canonical declaration too. Repeat NEG-07 with a registered alias and
preserve the path to the user's edit. Check test exclusion for all selection
controls, including early stopping.

`describe()` and repeated `validate()` must leave factory, source, draw and
logger counters at zero. Collect independent issues with stage, stable code,
original path, expected and actual values and a useful hint. Redact secrets.
Name when each deferred check will run. Follow the [Phase 2 diagnostics](jrt-v3/Specifications/JRT-v3-phase-2-interfaces.md#9-diagnostics-and-extensions).

The draft requires a positive batch size even for QR. Honour that schema.
A direct reader can use it for chunking without implying training batches.
Relaxing the field would require an explicit schema revision.

## 11. Run records

Distinguish the operation and the guarantee requested when describing a result.

| Capability | What must survive | Verification |
|---|---|---|
| Reload fitted inference | Selected parameters and mutable inference statistics, fitted encoders and decoders, vocabulary, units, mappings and any inference sampler. | Reload in a fresh process after reader cleanup. Compare keyed predictions or seeded draws, and report `CAPABILITY` for unsupported calls. |
| Rerun an experiment | Effective declaration, component code, accessible source, partition, stream derivation and environment. | Start from the original ridge run record and fit again. Compare the design, keys, objective, answers and scores. |
| Restart from weights | Selected parameters and a reference to their origin. | Record a new run with fresh optimisation state and an explicit parent. |
| Resume on a best-effort basis (design only) | A compatible complete training checkpoint and a record of the original and current settings. | Verify the restored state and next input. Report environment differences and measure subsequent numerical agreement where a reference exists. |
| Resume exactly | A complete consistent checkpoint and compatible deterministic environment. | Compare the next unread input and actual transition with uninterrupted execution. |

### Exact and best-effort continuation

**29 December 2026 · Agreed policy.** A researcher may want to reproduce a
result as closely as the available device permits, or require every training
transition to agree exactly. State the requested guarantee and the evidence
for the outcome separately. Recording settings helps reconstruct a run.
Matching recorded settings alone cannot establish determinism.

- **Exact continuation** requires a verified execution environment. Check
  its replay requirements before restoring state. If they cannot be met,
  report the mismatch or unsupported guarantee. Never silently downgrade.
  Test the next unread occurrence and the actual update, including model
  state, optimiser buffers, random streams, counters, and independent best
  and latest references. A matching selected prediction can hide a changed
  latest checkpoint.
- **Best-effort continuation** allows the researcher to accept differences
  in execution settings explicitly. Verify source, partitions, mappings,
  procedure, compatible state formats and the full checkpoint as usual.
  Restore all training state, record what changed and preserve the parent.
  Compare subsequent results against a reference when one exists. Small
  differences can accumulate or change selection. A successful restore
  gives no bound on that drift. Missing optimisation state still requires
  a separately labelled restart.
- **Fitted prediction** uses the selected state. Record the inference
  precision and execution requirements with the export. Verify exact
  reload in a supported deterministic setting. Check numerical portability
  on another backend with the same export and keyed inputs, using the
  existing Phase 3 limits and exact keys, validity, layout and units.
  Passing that check establishes only the tested prediction path.

Keep a small record of requested and effective settings, including the
backend and device, numerical and matrix precision, JIT, CPU affinity,
GPU autotuning, driver, CUDA runtime, plugin and library versions where
applicable. Enforce the subset required for the chosen operation. A
single logical CPU and disabled GPU autotuning were useful controls on
[one host](build-map.md#cpu-and-gpu-verification-on-2026-12-29). They
remain local to that verification. No global threading policy follows.

**Current implementation.** [Execution settings](../src/jrt/ml/training.py)
and [run identity](../src/jrt/experiment/record.py) cover only part of
that record. CPU affinity and GPU autotuning are absent. The [fitted MLP](../src/jrt/experiment/fitted.py)
does not set inference precision. The existing `resume` checks the
recorded identity and rejects a backend change. There is no best-effort
switch today. This decision leaves the API, artifact formats and exact
acceptance requirements unchanged.

### Prediction retention and recomputation

The researcher chooses whether to keep keyed predictions when storage
allows or regenerate them from the selected fit. Storage pressure alone
must never change that choice. Show the consequences for each requested
answer before discarding any output.

| Later task | What the researcher needs |
|---|---|
| Inspect the original predictions | Retained values with request keys, validity, units and class or layout information. |
| Recompute predictions without refitting | The selected inference artifact, fitted transforms and key maps, recoverable inputs for the original requests, and a compatible execution environment. For stochastic answers, include the sampler, seed or stream position and context. |
| Recompute a score | Retained or reproducible answers plus the original reference values, population, eligibility, weights and metric definition. Some existing scores can also be recovered from sufficient statistics alone. |

At declaration time, show known limits and identify checks that require
binding. During preparation, report what the reader and planned export can
reproduce, what remains unverified and why. For example, a temporary input
stream with no durable copy can support evaluation today while preventing
regeneration tomorrow. A fingerprint alone cannot restore those inputs.
Make the limitation visible while the researcher can still choose retention.

Record the chosen policy and the actual outcome. When `run.predictions` is
absent, explain why and list the prerequisites for recomputation or what
prevents it. Recheck those prerequisites on use. Never substitute a newer
snapshot or the latest training state for the original inputs or selected
fit. Retain output identities, coverage and metric records under either
policy. [Phase 2 §8](jrt-v3/Specifications/JRT-v3-phase-2-interfaces.md#8-keyed-answers--separate-fitting-from-use)
describes the result.

**29 December 2026 · Housing retention.** Choose `retain_predictions` on
`prepared.run()` after inspecting input recovery. The default keeps keyed
prices. The same option is available on `study.run()`. This preserves the
YAML studies and lets the user see one-use stream limits before opting out.
The [recovery checks](../tests/integration/test_housing.py) verify the
selected artifact and the two independent evaluation digests when the
original logical rows are resupplied. The selected fit alone carries no
historical input values or references.

### Run contents

The local run folder is the common evidence source for all logging backends.
Keep an effective configuration and manifest with the run ID, revision and
local changes, dependency versions, device, requested and effective precision,
tier and deterministic settings. Include component identities, source and
catalogue fingerprints, physical mappings, partition membership, eligibility,
ordered features, fitted state and provenance, draw laws and stream derivation.
A digest identifies an input. Rerunning still requires access to its contents.

Retain progress, selection history, exclusions, actual counts and weights,
metrics with sufficient statistics where available, outcome, failures and
artifact references. Preserve hyperparameters across logger calls. Record
retention limits explicitly. Keep credentials and environment variable dumps
out of records. A future Optuna trial is one identified run with its own
effective settings. Keep the study's hypothesis, interpretation, comparisons
and next steps in the [experiment record](../experiments/README.md).

### Consistent snapshots

Each provider owns its mutable state. The experiment presents a read-only
inventory with stable names, aliases, shapes, dtypes, writers, lifetimes
and export policy. Capture shared state once. Never keep a second mutable
copy for inspection.

1. Finish all numerical substeps and required checks. Apply due validation,
   selection, scheduling and stopping decisions. A partial GAN step cannot
   become a resume point.
2. Capture model statistics, parameters, optimiser moments, estimator state,
   particles, fitted transforms, streams, next unread occurrence, pending
   buffers or their reconstruction, and host progress at this boundary.
   Include patience, partial reductions and the next control events.
3. Protect snapshots from later mutation or buffer donation. Write versioned,
   data-only payloads without pickle. Publish a complete manifest and latest
   pointer atomically. An interrupted write must preserve the previous
   complete checkpoint and the independent best reference.

### Restoration

Check the manifest, source identity, partitions, provider versions, precision,
stream scheme and sharing layout before applying state or reading a batch.
A repack can preserve logical observations while invalidating exact cursor
replay. Report `RESUME_MISMATCH` for incompatible inputs. Reconstruct into a
fresh preparation, restore every owner and discard it if a provider fails.
Leave the parent's record intact. If exact continuation is unsupported,
report the limit and label any weight-only restart separately.

For validation scores `[4, 2, 2, 3]` in min mode, retain epoch 2 as best
and epoch 4 as latest. Resume from 4 and export 2 if nothing improves.
The [recovery cases](jrt-v3/Specifications/JRT-v3-phase-3-acceptance.md#8-state-and-recovery--prove-continuation)
also require a fresh-process comparison with prefetch and a long deterministic
energy-model run.

## 12. Repository plan

### Migrating names from the original design

The [current public API](datamodel-guide.md) and [migration walkthrough](guides/datamodel.md#moving-from-the-previous-jrt-declarations)
govern today's calls. No automatic conversion of old YAML is assumed.

| Earlier term | Current or intended responsibility |
|---|---|
| `Spec`, variable `kind`, `StructuralRole` | Use `Attribute(value_type, meaning=...)` for scalars. For indexed values name the `axes` and supply `Table.dimensions`. Keys and structures establish roles. |
| `ItemSet`, `Model`, `Model.structures` | A `Table` states granularity and ordered keys. `Dataset.parts` holds named declarations. Names can be local to a part. |
| `key="position"` | Use `key="index"` or omit it for implicit rows. An explicit column named position still uses `("position",)`. |
| `Graph`, `Tree(Graph)` | Use `Network` and `Tree` with node and link table names and ordered endpoints. |
| `Grid.dims` and draft grid topologies | `Grid.uniform` takes ordered `axes`, origin, signed step, frame and unit. A `Field` associates named arrays with the grid. |
| `Loaded`, `available_at`, `reference_time` | Use `Dataset.bind()` for data. Record clocks as attributes. Eligibility belongs to the problem and its applied reading. A row offset needs a known relation to elapsed time. |
| `Loaded → Loaded` operations | Preserve labelled correspondence and provenance. Place reusable numerical work with its dependencies and derived study choices with their consumer. |
| `Housing`, `LabelledImages` | [TableSource](../src/jrt/data/__init__.py) reads scalar coordinates. [ClassBatches](../src/jrt/data/classification.py) accepts a native or viewed bound table. The example selectors remain available. |
| `evaluation.prices`, implicit CAD | Pass `key=` and `unit=` to `evaluation.scalars` and `evaluate`. Omitted units on `masked_scores` remain unspecified. |
| `ml.evaluation`, monolithic TrainerModule, `run(cfg)` | [`run.execute(job)`](guides/run.md) drives prepared work. The scalar regression adapter assembles `ml` and `evaluation` in `experiment`. `ml.TrainerModule` owns the numerical transition. |

Legacy formats may contain additional assumptions about timing anchors,
physical ranges, complex values, unit vocabularies and layout. Preserve
these requirements when migrating a real use case. A whole-model YAML
reader, a generic operation hierarchy and automatic scientific inference
from a file type would each need separate justification.

### Dependencies

Keep catalogue use free of optional data and numerical stacks. The
[project metadata](../pyproject.toml) specifies Python 3.12+, PyYAML,
jsonschema, a build backend and optional test, numerical and training extras.

**29 December 2026 · Numerical backend.** Start with NumPy for full-rank
float64 QR and check an independent dense least-squares solve. This avoids
maintaining a decomposition in Python and keeps JAX optional for later
differentiable implementations. Import NumPy only on numerical use.
[Block reductions](../src/jrt/maths/linalg.py) accept materialised chunks
and compose by stacking the small triangular systems with their projected
responses. [Check](../tests/maths/test_linalg.py) a separate reduction tree,
short chunks and rejection of implicit lazy conversions. Preserve this
boundary for Dask and compare any JAX variant on identical coordinates.
The current reader indexes the entire selected snapshot in memory.
A Dask-backed reader, scheduling and memory measurements remain open.

**29 December 2026 · Training dependencies.** Pin JAX and jaxlib
0.11.2, Flax 0.12.12 and Optax 0.2.9 alongside NumPy 2.6.0. A resolver
accepted JAX 0.12.2 but importing NNX failed. The [training tests](../tests/ml/test_training.py)
exercise the compatible stack with local float64 contexts. Use the
separate `cuda13` extra alongside `training` on an NVIDIA machine.
Keep CUDA libraries off the CPU installation. Verify hardware execution
separately from dependency resolution.

Grain, plotting and storage backends need their own
approved dependency choices before use. Preserve the intent to lock
known-good versions, including transitive dependencies, from a verified
environment. Review optional imports and worker startup as well as pins.

## 13. Build order

The [build map](build-map.md#3-the-order-layer-by-layer) owns sequencing,
case assignments and evidence. Start with one consumer and its negative
control. A useful first end-to-end result is a reloaded QR fit. The original
M1 additionally requires matching ridge procedures and a fresh rerun from
the record. Wider applications should exercise a new constraint or failure
mode before expanding shared abstractions.

## 14. Known issues

The [historical issue tables](archive/2026-12-28-pre-reformulation/jrt-v3-design.md#14-known-issues)
preserve the original 19 pre-v3 findings and the earlier Precursors grades,
including unverified claims. The old proposed destinations have changed.
Use the following as counterexamples when a corresponding consumer arrives.

| Earlier failure | Check on the new design |
|---|---|
| Shape inspection consumed an epoch in the old cyclone stream. | Compare the first occurrence against an independently derived seed and epoch schedule. Two equally shifted preparations could agree (LIFE-01). |
| The old trainer averaged batch summaries by batch length. | Move a high-error singleton group between batches and compare against a whole-population calculation (FC-04). |
| Resume could treat latest as best. Replacing a checkpoint could delete the last good one. | Assert the actual selected predictions after resume and interrupt publication (SAVE-01–02). |
| Positional encoding could collapse permutations of coordinates. A spherical conversion could lose radius. | Check distinct inputs with the same coordinate sum and a non-unit vector round trip. |
| A colour range, missing-value convention or repeated time offset could silently change interpretation. | Preserve zero, check whole-period selections, combine availability of all inputs and apply each reporting delay once. |

Source inspection of historical revision `a27ba38` located the training
preview at `jrt/training/trainer.py` line 825 and epoch advancement at
`jrt/experiments/cyclone_jax/data/interface.py` lines 124–127. The earlier
trainer's reductions, save order and resume selection are at lines 570–579,
604–608 and 836–842. These observations concern older code. The current
checkout has no training implementation.

## 15. Open questions

The numbers preserve the earlier decision history. This table incorporates
the researcher's review of 28 December 2026. The middle column records what
JRT can rely on. The last column identifies what still needs a consumer,
evidence or a study decision. Only work depending on that choice needs to wait.

| Q | Agreed direction | Remaining choice or evidence |
|---|---|---|
| 1 | **Units.** Preserve source spellings. | Compare a CF-aware parser with a maintained conversion layer for geoscience. Check compatibility and seek lab input for other disciplines. |
| 2 | **Calendars.** Distinguish elapsed durations from discrete steps. | Defer month and year arithmetic until the calendar and support convention are explicit. |
| 3 | **Boundary labels.** Report affected keys and require the study's rule. | Dropping, reassigning or enforcing a gap changes which events count. |
| 4 | **Statistics pass.** Record the method and supporting observations. | The study chooses a full permitted pass, a recorded seeded subset or declared physical ranges where appropriate. |
| 5 | **Symmetries.** Separate intrinsic facts from chosen priors. | The first consumer determines which facts belong in catalogue and representation reports. |
| 6 | **Configuration.** [Replace immutable declarations](#notebook-experiments-and-explicit-replacement) when editing a study. | Verify that a nested change or rejected edit leaves earlier preparations intact. |
| 7 | **Plotting names.** Confirm public names with the researcher. | At the first port, retain compatibility or document the rename in the migration table. |
| 8 | **Metrics.** Align by key and reduce over the declared population. The study chooses metrics and baselines. | Evaluate reusable terms, capability descriptions or versioned suites against actual consumers. |
| 9 | **Cyclic values.** Preserve the declared period or cyclic order. | Encoding, distance, scaling and reduction are separate choices. Compare explicit per-variable choices with a reusable treatment when needed. |
| 10 | **Clocks.** Leave eligibility unresolved without a validated relation between clocks. | A study may supply an agreed lag or a per-item mapping. |
| 11 | **Other algorithms.** Defer non-JAX integration. | A concrete consumer must establish fitting, input and export requirements. |
| 12 | **MCMC and Langevin.** The energy fixture requires persistent model sampling. | Defer the transition convention for a focused sampling review. Adaptive sampling of a residual domain is a separate question. |
| 13 | **Uncertainty.** Leave the method to the study. | Group or time-block resampling, perturbations and repeated runs quantify different effects. |
| 14 | **Predictions.** The researcher [chooses retention or recomputation](#prediction-retention-and-recomputation) with recovery limits visible. | The scalar regression adapter accepts `retain_predictions` at execution. Extend the controls to selected and stochastic states when needed. |
| 15 | **Decompositions.** Keep SVD as a reusable numerical primitive. Consult [SVD-ROM for out-of-core work](#75-splits-and-fitted-statistics). | Rank, weighting and preprocessing belong with the use. FFT scope, backend and any common interface remain open. |
| 16 | **Generated edges.** Keep observed links separate from chosen connectivity. Preserve the forecast fixture's neighbour-to-recipient direction. | Defer a general edge-building interface until a concrete view establishes what needs reuse. |
| 17 | **Flax.** Use NNX first for new modules. | Verify variable sharing, compiled transitions, statistics, evaluation and recovery before deciding whether to migrate older Linen components. |
| 18 | **Physical layout.** Check the digit correspondence before choosing public syntax. | One packed array can share an axis order. Separate arrays may require per-variable references and fixed indices. |
| 19 | **Stored networks and trees.** Keep bound endpoint checks and both tree orientations. Require distinct field names at the M01 boundary. | Extending the restriction to the general constructor or supporting composite endpoints requires a separate decision. |
| 20 | **Cross-item anchors.** A shared column name cannot establish correspondence. | Repeating a local value simplifies access. A keyed relationship must define missing and ambiguous matches. |
| 21 | **Scalar and incomplete declarations.** [Omitted or empty axes mean scalar](#attribute-axes). Declared axes need lengths. | [M08c](build-map.md#m08c-verification-on-2026-12-29) verifies scalar and length-one values and rejects undeclared dimensions. |
| 22 | **Cardinality and identity.** Empty and unspecified counts differ. Preserve table keys and single-node trees. | Independent arrays still need a declared alignment or keyed correspondence. |
| 23 | **Grid and attribute axes.** Preserve mapping direction and distinguish dependency from component order. | [M08d](#72-views) addresses components of an image attribute. A change to pixel items still needs a grouping and partition policy. |
| 24 | **Variable length.** Grouped frames with explicit membership and order can represent variable clips. Padding concerns batching. | A new source declaration must establish what can be checked before reading. |

### Decisions needed by particular consumers

| Before | Choice and consequence |
|---|---|
| Training a digit classifier | Decide intensity scaling and CNN details including kernels, padding, stride, pooling, activation, head and initialisation. Preserve the Phase 2 choices and acceptance inputs. |
| Opening another configured source | The [housing reader](#71-stores) defines local CSV and mapping paths. Specify any additional locator semantics with the next reader. |
| Fitting outside the full-rank fixture | Choose rejection or an explicitly specified solution for non-unique designs. |
| Running a monitored or skippable stream | For a budget of two steps with validation every three, decide between a required final validation and rejecting the schedule. Define a progress bound or failure rule for unbounded skips. |
| Applying the forecast beyond its fixture | Resolve tied publications, history anchoring, reference revisions and the meaning of a 15:05 request on an hourly archive. Unobserved times require an explicit method. |
| Evaluating heat or generation | Specify the residual target measure independently of its sampler. Set the Langevin drift and noise convention, repeated overshoot handling, discrepancy norms and covariance convention before interpreting these comparisons. |
| Designing a track study | Association criteria, competing matches, gaps, issue-time evidence, baseline and scoring protocol remain research decisions outside JRT acceptance. |

## 16. Sources

- [Frozen definitions](jrt-v3/Specifications/datamodel-v0.1.md) and
  [mathematical framework](jrt-v3/JRT-v3-mathematical-framework.md), especially
  pp. 4–9 for identity and recovery, 10–19 for computation and sampling,
  20–23 for problems and 32–34 for state.
- [Reformulation brief](jrt-v3/REFORMULATION.md), [engineering review](jrt-v3/JRT-v3-review.md)
  and [specification index](jrt-v3/Specifications/README.md). The agreed
  amendments and original alternatives are indexed in the
  [decision table](#what-changed-since-design-v2-2026-12-11).
- [Original bibliography and dated reading notes](archive/2026-12-28-pre-reformulation/jrt-v3-design.md#16-sources).
  External library behaviours discussed in the earlier design still need
  checks against the versions chosen for implementation.
