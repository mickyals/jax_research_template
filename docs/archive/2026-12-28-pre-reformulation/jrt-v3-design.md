# JRT v3 design

**Describe a dataset once. Change the experiment through configuration.
Register new research components where they are needed.**

Start with [the research workflow](#the-research-workflow), the
[shared vocabulary](datamodel-guide.md#vocabulary) and the
[current handoff](build-map.md#current-handoff). The decision table
records what has been settled. [Open questions](#15-open-questions)
identify choices that examples and implementation sketches leave open.

Design v3, 2026-12-15. It replaces `jrt-design.md` (v1 and v2, both 2026-12-11).
This document describes the planned architecture. Check the [build map](build-map.md)
for current implementation status and the [quick start](../README.md#try-a-custom-loss)
for a working example. Code blocks below illustrate design choices.

The [data model guide](datamodel-guide.md) describes the researcher's
inputs and the guarantees to test. This document explains why they belong
together and what passes between packages. The [build map](build-map.md)
owns the implementation sequence, verification record and next behaviour.

Each choice carries a status:

- **Decided**: the user's choice, with the date.
- **Proposed**: a recommendation, waiting for review.
- **Open**: needs a decision; listed again in section 15.
- **Deferred**: wanted later; v3 only keeps room for it.

## What changed since design v2 (2026-12-11)

The [build map](build-map.md) tracks the active rebuild. Implementation and test results dated
December 16 refer to the prototype. The design decisions and open questions carry forward.

| Change | Status |
|---|---|
| [Inspect declarations offline](datamodel-guide.md#inspecting-a-declaration). Expanding every MNIST column overwhelms the notebook. Show five attributes per distinct ordered schema and keep the complete Markdown report. Display the declared location and counts when supplied. Only a full check verifies row counts. [Inspection tests](../tests/datamodel/test_inspection.py) | Decided 2026-12-20 |
| [Research workflow](#the-research-workflow). Supply the dataset description and location once. Configure readings, transformations, models, evaluation and figures. Extend the study with registered components. | Goal reaffirmed 2026-12-19 |
| Use [attribute, axis, shape, rank and cardinality](datamodel-guide.md#vocabulary) consistently. A column can contain an entire array in each cell. | Decided 2026-12-19 |
| [Attribute axes](#attribute-axes) belong to `Spec`. Each declared axis has a length. Derive shape and rank for one value, independently of item count. | Decided 2026-12-19, planned |
| Use `axes` consistently. [Rename `Grid.dims`](#migrating-names-from-the-original-design) separately from introducing attribute axes. | Decided 2026-12-19, planned |
| [Grid coordinates](#grid-axes-and-coordinates) are optional. Associate an axis with a collection of coordinate names, even for one name. Omit unassociated axes. | Decided 2026-12-19, planned |
| [Grid axes](#grid-axes-and-coordinates) are ordered and unique within each grid. An axis needs no coordinate variable. | Decided 2026-12-19 |
| [Where JRT starts](#where-jrt-starts) follows the researcher's initial exploration and preparation. Check this boundary when reviewing new behaviour. | Decided 2026-12-19 |
| [Named structures](#structural-declarations) share item sets. `Model.structures` defaults to an empty read-only mapping. Custom declarations promise immutability. Views check their own requirements. | Decided 2026-12-19 |
| [Trees](#trees) are undirected graphs with a connectivity and acyclicity guarantee. The researcher declares the guarantee. Verifying it needs data. | Decided 2026-12-19 |
| [Stored graphs](#stored-graphs) use an ordered pair of endpoint names. Researchers choose weights. Self-loops and isolated nodes are valid. [Graph tests](../tests/datamodel/test_structure.py) cover declarations and catalogue references. Checking node IDs awaits data access. | Decided 2026-12-19 |
| [Structural declarations](#structural-declarations) use a public abstract `Structure`. Each concrete child validates its named references against read-only mappings. `Graph` defaults to undirected. `Tree` specialises `Graph` (question 19). | Decided 2026-12-19 |
| Source models describe intrinsic relationships. Record generated connectivity on the derived model. Experiments choose geometric priors. Reporting symmetries and assigning the edge-building step remain open (questions 5 and 16). | Decided 2026-12-19 |
| [Item sets](datamodel-guide.md#51-item-sets) hold names. `Model` owns the spec and optional item-set mappings. Whenever item sets are declared, their union must cover exactly the catalogue ([tests](../tests/datamodel/test_model.py)). | Decided 2026-12-19 |
| [Variable declarations](datamodel-guide.md#4-describing-one-variable-ten-questions) separate value type from item identity and geometry. Remove `StructuralRole`. Only `value_type` may be positional, so an old role cannot silently become a unit ([tests](../tests/datamodel/test_spec.py)). | Decided 2026-12-19 |
| [Timing expressions](#catalogue-ownership) name their anchors directly. Remove `reference_time` and treat `t` as an ordinary name in declarations and queries. Keep `self` and `always_known`. | Decided 2026-12-19 |
| [Catalogue ownership](#catalogue-ownership) keeps one frozen `Spec` per logical name. Accept complete field mappings and existing specs. Timing-only callers use `resolve_anchor_references()` ([tests](../tests/datamodel/test_model.py)). | Decided 2026-12-19 |
| [E14](engineering.md#handing-work-to-another-developer) makes a clean checkout the handoff. The [build map](build-map.md#current-handoff) records the next observable behaviour, outstanding decisions and verification limits. | Decided 2026-12-18 |
| Function contracts define the positional input order. Checking names alone can reverse a signed error. Reject mismatches before registration or replacement. Protect the whole write while collecting aliases and validating entries ([tests](../tests/utils/test_registry.py)). | Decided 2026-12-18 |
| [Variable identity](datamodel-guide.md#4-describing-one-variable-ten-questions) distinguishes label types across specs and rejects labels that collide in one vocabulary. Normalise signed numerical zero in specs. Generic configuration hashing retains the supplied encoding ([tests](../tests/datamodel/test_spec.py)). | Decided 2026-12-18 |
| The December 18 rule requiring an explicit reference clock for `t` was replaced by direct anchor lookup. | Superseded 2026-12-19 |
| [`Spec`](datamodel-guide.md#4-describing-one-variable-ten-questions) validates one variable, stores canonical timing and keeps provenance descriptive. Numerical anchors govern normalisation and colour. `is_anchor` grants permission for time references. `to_dict()` exports a fresh mapping for the current catalogue. | Decided 2026-12-18 |
| A quantitative variable can declare a positive finite [`period`](datamodel-guide.md#4-describing-one-variable-ten-questions) in its own unit. The period is independent of the sampled extent. Cyclic categories remain open (question 9). | Decided 2026-12-18 |
| [Category membership and ordering](datamodel-guide.md#4-describing-one-variable-ten-questions) are separate. An explicit order supplies the permitted categories. A sorting direction can use declared or later observed labels. Experiments select subsets. | Decided 2026-12-18 |
| Physical `bounds` constrain every declared endpoint of `data_range` and `display_range` independently (guide Q4). Min-max normalisation can use two distinct finite physical limits when `data_range` is absent. | Decided 2026-12-18 |
| `Spec.unit` and `Spec.dtype` are independent optional strings. Omission means unspecified. The catalogue preserves declarations and leaves unit interpretation and precision enforcement to downstream code. | Decided 2026-12-18 |
| The December 18 two-field constructor required both `ValueType` and `StructuralRole`. See the [migration table](#migrating-names-from-the-original-design) for current declarations. | Superseded 2026-12-19 |
| Keep experimental roles out of variable specs. A [View](#72-views) can expose a position as a channel while the source catalogue still describes it as a position. | Decided 2026-12-18 |
| Programmatically adding a derived variable means extending the catalogue with a spec and its provenance (guide Q9). Keep this separate from calculating availability across inputs (Q7). | Deferred 2026-12-18 |
| [Catalogue availability](datamodel-guide.md#31-reading-the-model-as-a-catalogue-entry) answers what is known at a chosen point independently of ML roles. Preserve undetermined comparisons in the table. Feature eligibility is a separate question. | Decided 2026-12-18 |
| [Availability anchors](datamodel-guide.md#4-describing-one-variable-ten-questions) require `is_anchor: true` and an explicit `available`. Reference permission is independent of position and timing. `self` names the owning variable. | Decided 2026-12-18 |
| [Object displays](../CONTRIBUTING.md#make-objects-easy-to-inspect) use current state only. Inspecting a registry leaves pending imports alone. A schema shows one level at a time. | Decided 2026-12-18 |
| A valid zero availability offset reduces to the bare anchor for equality and serialization (guide Q7). The coordinate specification carries its unit. | Decided 2026-12-18 |
| Reserve `always_known` for values known at every decision point (guide Q7). Values can vary over time. The keyword takes no offset and cannot be inferred from missing availability. | Decided 2026-12-18 |
| [Availability (guide Q7)](datamodel-guide.md#4-describing-one-variable-ten-questions) separates offset arithmetic from the data model's interpretation of coordinates. Start with discrete steps and fixed durations. Defer calendar arithmetic. | Decided 2026-12-18 |
| [Package layers and module depths](#3-layers-and-the-tree) are separate. Layer 0 contains utils, maths and datamodel. Check import direction and cycles independently. | Decided 2026-12-18 |
| [BLAS thread control](#42-utils-layer-0) waits for a workload that needs it. | Deferred 2026-12-18 |
| [Engineering principle E13](engineering.md#maintaining-the-test-suite) asks what defect each test would catch that existing checks miss. | Decided 2026-12-18 |
| [Protect registry names and schema rules](#registry-and-schema-invariants). Reject blank selectors and writes to a registry during its metadata validation. Keep schema rules read-only after construction. | Decided 2026-12-18 |
| Start again from the leaves on `v3-layer0` at `28b805d`. Keep the earlier code and December 16 prototype as local references. | Decided 2026-12-17 |
| Researchers choose how to organise extensions. Starting in the experiment is recommended. Moving reusable code into the library is optional. Registry contracts and layer boundaries still apply (section 4.9). | Decided 2026-12-17 |
| Run tests by architectural layer. Each level owns its tests, examples and import checks. The full suite remains available for integration (section 4.10). | Decided 2026-12-17 |
| Registered functions and classes declare their JRT options explicitly. Backend settings travel in a named mapping. This replaces the prototype's `open=True` exception (section 10). | Decided 2026-12-17 |
| Keep experimental variants under separate names. Use `replace()` to update one entry explicitly, inheriting omitted fields (section 10). This supersedes automatic re-registration by qualified name. | Decided 2026-12-17 |
| Use `_target_` for registry selection at every level. Keep `name` available as a normal parameter of a registered callable (section 10). | Decided 2026-12-17 |
| A model is a catalogue entry. Read, validate and display its description as a notebook table without NumPy or dataset access. Preview the effect of config edits before opening a store (guide §3.1). | Decided 2026-12-17 |
| The model document can describe where to find each logical variable, including identifiers and coordinates. Physical layout contributes to store identity and stays outside the model fingerprint. Coordinate values live in the data (guide §3.2). | Decided 2026-12-17 |
| `Loaded` pairs the model with data the researcher has opened, including plain NumPy arrays. The experiment chooses tensor channels independently of stored variable order (guide §§6.1 and 10). | Decided 2026-12-17 |
| How to express physical mappings and bind them to objects supplied in memory (question 18). | Open 2026-12-17 |
| The December 15 package grouping was superseded by the [layer and depth rules](#3-layers-and-the-tree). | Superseded 2026-12-18 |
| The data model leaves `data/` and becomes the foundation (`jrt/datamodel/`), so plotting and evaluation can use it without seeing `data/` | Decided 2026-12-15 |
| The guide is version 1 of jrt's own data model, agnostic to data, with no version history; files start with `datamodel: 1`; precursors' model files are carried over by the table in section 12 | Decided 2026-12-15 |
| Operations on arrays (a mean along a direction, a scale, a reshape) are data-model operations: `Loaded -> Loaded` with derived specs, shared by figures, views and features | Decided 2026-12-15 |
| Plotting has four layers: prepare (operations), frame, marks, camera (pitch, yaw, roll) | Decided 2026-12-15 |
| `maths/` holds array math and samplers (domain, MCMC, Langevin); `utils/` keeps infrastructure only; `geoscience/` leaves `utils/` | Decided 2026-12-15 |
| `ml/` is organised by the four parts of a learning algorithm (Goodfellow et al. 2016, section 5.10): `models/`, `costs/`, `procedures/`, with `evaluation/` beside them and outside the algorithm (section 8). An algorithm config follows that recipe | Decided 2026-12-15 |
| Baselines are no longer a category: a linear model is a model, ridge is a cost with a penalty, closed form is a procedure | Decided 2026-12-15 |
| The logger protocol sits in `ml/procedures/`; its backends sit in `run/loggers/` | Decided 2026-12-15 |
| No figures are drawn automatically after a run: plotting evaluates a trained model's results, so those figures are made in notebooks from the predictions. `run/reporters/` is dropped. Figures worth watching during training (typically one fixed set of reconstructions, for image generation) are named in the config and logged by a trainer callback built in `run/` | Decided 2026-12-15 |
| Virtual points: `data/` describes them (a `Box` from `Field.domain`, and the bounds and sampling measure from the config); training draws them | Decided 2026-12-15 |
| Complex data (FFT outputs) is supported | Decided 2026-12-15 |
| SVD modes carry units once reprojected; scores leave `data/` as plain features | Decided 2026-12-15 |
| No `prediction` role: a model's outputs are a dataset whose `y_hat` specs derive from the labels' | Decided 2026-12-15 |
| One model fingerprint (the description only); the data's identity is the store's fingerprint | Decided 2026-12-15 |
| Configs and run records carry the evaluation `tier`; runs that fail close their record as failed; a reproduction run precedes new experiments | Decided 2026-12-15 |
| Every leaf names its test (section 4) | Decided 2026-12-15 |
| Encodings are modelling choices: positional encodings are chosen in the config; cyclic variables get their own treatment, specified in configs, never the processing of ordinary variables (its structure is open question 9) | Decided 2026-12-15 |
| From the review of the annotated digest: experiments grouped as `experiments/<group>/<experiment>/`; networks get input and output shapes; figures accept a dataset or plain arrays; jax allowed in the loader as a declared exception; open questions show potential directions instead of a recommendation; additions are asked about before they are written in. In the guide: two anchors (`data_anchor`, `display_anchor`), an explicit `missing: none`, availability anchored on named time variables | Decided 2026-12-15 |
| Layers, not tiers (the user, 2026-12-15): information flows up and down between layers, with limited side to side; package imports follow the directions in section 3. "Tier" now means only the evaluation tier | Decided 2026-12-15 |
| Views: data can be viewed in multiple ways, and each view holds its own properties, symmetries and limitations (7.2); `identity` and `tokenise` views added | Decided 2026-12-15 |
| The gradient procedure stays a Lightning-style `TrainerModule`, as in the UvA notebooks; the four-part recipe fills it rather than replacing it | Decided 2026-12-15 |
| A Lightning-style `DataModule` (`data/module.py`) is the interface and orchestrator for the data. `run/` passes its loaders to the trainer; its config check reads only data models; statistics are fitted in `setup`, Lightning's default, for now | Decided 2026-12-15 |
| `procedures/` splits into `closed_form/` (solved exactly, in one pass) and `iterative/` (repeated updates until a stopping rule: the trainer, its optimisers and checkpoints) | Decided 2026-12-15 |
| MCMC and Langevin are algorithms for drawing points in space-time and stay in `maths/sampling/`; the posterior-sampling procedure (`procedures/sampling.py`, an addition) is removed; how they are used is open question 12 | Decided 2026-12-15 |
| `external/` moves from `procedures/` to `ml/external/`: an algorithm from another library bundles model, cost and procedure, so it is not one kind of procedure. Still Deferred | Decided 2026-12-15 |
| `models/assembled/` is renamed `models/architectures/` | Decided 2026-12-15 |
| Uncertainty on metrics is not decided (the user, 2026-12-15). `bootstrap.py` ("intervals by group") is withdrawn: design v2 proposed resampling by group but never decided it, and it describes precursors' `bootstrap` as working by perturbation, not by group. Open question 13 | Decided 2026-12-15 |
| Tests on synthetic data show that code runs and computes what it states (tier 1); they never validate a design or evaluation choice (the user, 2026-12-15; commandment 7). The coverage test on synthetic data proposed for `bootstrap.py` is withdrawn with it | Decided 2026-12-15 |
| Views are orderings of axes, a reshape of a sort (patches split H and W into H/h and W/w; frames are (T, H, W, C)); a view merges, splits or moves axes, or appends coordinates as values, and never changes a value; channels may hold attributes derived in the data model; each declares the source types it accepts, and the check refuses the rest | Decided 2026-12-15 |
| `fft`, `rasterise` and `to_absolute` are removed from the views (additions, not the user's); `maths/spectral.py` waits with them: spectral transforms and decompositions are open question 15; graph's placement is open question 16 | Decided 2026-12-15 |
| jrt is a template people copy and change as they need, whose code can also be installed as a package; first for the user's geoscience work, then the CS and astrophysics lab (JAX) | Decided 2026-12-16 |
| Numerical precision is chosen per experiment in its config (32-bit by default, 64-bit when needed); the run record keeps it | Decided 2026-12-16 |
| Units beyond geoscience (astronomy's conventions, CS datasets) wait for a lab discussion: question 1 | Deferred 2026-12-16 |
| The Flax API: the code is Linen today and the user expects to move to NNX: question 17 | Open 2026-12-16 |
| The six provided files are rebuilt into the v3 layout (`src/jrt/`); 140 tests pass, and the parts needing jax, pint or dask are written but untested where they were written (not installed) | Done 2026-12-16 |
| The registry uses strict options, `resolve` before `build`, resolved options for the run record, metadata and contract checks at registration, and a module allowlist. | Decided 2026-12-16 |
| `datamodel/units.py` uses plain pint, as `facet_grid.py` did, until question 1 is settled; A18 is marked as expected to fail | Decided 2026-12-16 |
| Choices the rebuild made that this design did not settle are listed in `docs/build-map.md`, section 7, to confirm or change | Proposed 2026-12-16 |
| Build a thin first slice of each layer and one end-to-end run (M1) before widening any layer (`docs/build-map.md`) | Proposed 2026-12-16 |
| `engineering.md` and `research-commandments.md` updated by the user's request: E4 now lays out directions without picking one; E5 asks about unrequested additions before they are written in; C7 says a synthetic-data test never validates a design or evaluation choice | Decided 2026-12-16 |
| Kept on request: `utils/hashing.py`; one tuner trial per GPU, with Optuna for searches; the `power` operation. Struck: random features; guide guarantees on declared availability, nested ranges and operation outputs | Decided 2026-12-15 |
| Every commandment and engineering principle mapped to where jrt builds it in (2.1) | Decided 2026-12-15 |
| Security at the seams: an allowlist of modules a config may import, a full check when a store is built, no environment variables in records, no pickle in checkpoints | Decided 2026-12-15 |
| Pinned, known-good dependency versions in a lock file | Decided 2026-12-15 |
| How evaluation metrics are computed over a split | Open (2026-12-15) |
| XGBoost and other algorithms outside JAX | Deferred (2026-12-15) |
| 2D rotation augmentation | Deferred (2026-12-15) |

---

## 1. Purpose and scope

JRT is a JAX research template and an installable Python library. Its
first users work in geoscience, computer science and astrophysics. The
researcher should be able to implement, inspect and compare techniques
without rebuilding the infrastructure for each study.

### The research workflow

Most dataset-specific work should go into describing the source and
telling JRT where to find it. A researcher can write the description by
hand or generate it with an external parser. For a supported source,
the same description and data location should serve a new experiment
without another dataset class or dataloader.

```text
dataset description + location       model and experiment settings
              |                                    |
              +----------- check together ---------+
                                |
                  inspect a sample and a batch
                                |
                 fit, monitor validation and log
                                |
                evaluate on the held-out test set
                                |
                 inspect predictions and examples
```

| Researcher's question | Who supplies the answer? |
|---|---|
| What does one observation contain? | The catalogue describes attributes, item identity and declared relationships. The reader resolves the physical layout. |
| Which observations form a sample? | The chosen reading selects items or groups them, subject to the split and timing constraints. |
| How should a model see them? | A View arranges values. The experiment chooses input channels, targets, transformations and augmentation. |
| What should be fitted and how? | The experiment chooses model, cost and procedure. A new layer or architecture can start in the study and enter through a [registry](#10-registry-and-configs). |
| What did the run produce? | The logger records settings, metrics, selected training figures and failures. Evaluation pairs predictions with their source items for inspection. |

For example, the [same image](datamodel-guide.md#one-image-and-its-label)
could supply a flat vector to an MLP, a spatial array to a CNN or
positions and values to an implicit model. The original measurements
and their meaning stay fixed. Record each reading in the [run record](#11-run-records).
Changing both representation and architecture exercises compatibility.
A controlled comparison needs a single deliberate change.

The [checks on reuse](build-map.md#checks-on-reuse) are proposed ways
to test this goal. The ability to describe variables alone does not
establish that a shared loader can serve these workflows.

Geography belongs in declarations and `geoscience/`. JRT leaves the
choice of dataset, physical store format and external vocabulary profiles
such as CF and STAC to the researcher.

### Where JRT starts

Researchers explore and prepare the source with their own tools. JRT starts
when they can describe what the variables mean, which items they identify
and which relationships they want to assert. They can start with specs
alone and add item sets and relationships as needed.

During review, ask **who supplied the scientific assumption?** If a change
would infer a relationship from column names, choose a neighbourhood or
silently repair data to make a declaration hold, flag it for discussion.
For example, report a broken endpoint with its location when checking
loaded data. Dropping the link or inventing a node would change the sample.
Researchers can explicitly choose a transformation and record its provenance.
Exploration can continue after a model exists.

The user's research commandments and engineering principles apply throughout; where this design
puts one of them into code, the section says so.

---

## 2. Principles

These are the rules every later section applies. When a choice is unclear, these decide it.

1. **Think in layers: information flows up and down, with limited side to side** (section 3).
   Down go configs, calls and arguments; up come results, records and figures. Code follows
   the import rules in section 3. For example, `data/` and `ml/` never import each other and exchange batches, shapes and a `Box`
   only through `run/`, one layer up. A test enforces the imports.
2. **The data model is the foundation.** Anything that needs to know what a value is (its unit,
   its period, when it exists) asks the model. Nothing reads it from a file name, an array
   shape or a habit.
3. **Each package receives only what it needs.** A procedure gets a `Box`, not a data model. A
   network gets its input and output shapes, not a spec. A figure gets a dataset or plain
   arrays, never a store.
4. **Facts in the model, choices in the config, fitted numbers in the run record.** A range is a
   fact (spec); the normalisation method is a choice (config); a mean fitted on train is a
   number (run record, with the split's fingerprint).
5. **Every change makes a new pair.** An operation, a view, a transform or a fit returns new data
   with a new model and provenance (guide rules 2, 3 and 12). Nothing is changed in place.
6. **Names in configs, things in registries.** A config names an entry; the registry is the one
   home of every fact about it (section 10).
7. **Everything that can fail fails before the logger starts** (section 6). What fails after it
   is recorded as a failure, never dropped (commandment 9).
8. **One home per fact.** Units live in `datamodel/units.py`, colours in `plotting/scales.py`,
   an entry's options in its signature, the plan in this document. A fact written in two places
   will one day disagree.
9. **An algorithm is four parts; evaluation is not one of them.** A dataset specification, a
   cost, an optimisation procedure and a model (section 8). Metrics judge the result. Changing
   a cost is a modelling choice; changing a metric is changing the evaluation (commandment 2),
   so they never share a home.
10. **Every leaf has its test.** A claim about behaviour points at the test that checks it
    (engineering principle 8).

### 2.1 The commandments and engineering principles, in jrt

The user's research commandments (C1 to C10, with their two sections on compute-heavy and
mathematical work) and engineering principles (E1 to E14) apply to every project. Most can be
left to discipline; this table shows where jrt builds each into its machinery, so that keeping
it is the default rather than an effort.

| Rule | Where jrt builds it in |
|---|---|
| C1 Keep every stated intention | Deferred items carry their reason (rotation, algorithms outside JAX); nothing is dropped silently |
| C2 Never manipulate evaluation | Metrics live apart from costs; no modelling choice has a hidden default (sampling measure, event-label handling, class weights, encodings are named in the config or refused) |
| C3 Never fabricate a citation | Sources carry the date they were checked; code described without being read says so |
| C4 Finish what needs no input | Each build step ends in a test, so a step is finished or it is not |
| C5 A crash is a bug | A run that fails after the logger starts closes its record as failed, with the error |
| C6 One variable per experiment | The README's method names the one variable that differs; a reproduction run comes before new experiments (8.7) |
| C7 Evaluate in tiers | Configs and records carry `tier`; tier 1 and 2 figures say "not for conclusions"; a synthetic-data test shows only that code runs (part of C7 since 2026-12-16) |
| C8 Bound expectations | Every metric figure shows the no-skill baseline and the best value |
| C9 Record everything | Run records; READMEs in the goal-to-next-steps template; a living list of open questions and unverified claims (section 15) |
| C10 Verify before claiming | Every leaf names its test; claims about existing code were graded by script (section 14) |
| Compute-heavy work | The tuner runs Optuna searches with one independent trial per GPU or node, long output in log files |
| Mathematical work | `maths/` docstrings define every symbol with its shape |
| E1 One home for each truth | Units, colours, options and the plan each have one file (principle 8) |
| E2 Map both sides of a bridge | Section 5 lists the only objects that cross package lines |
| E3 Four questions for every change | State: one home per fact and the contracts of section 5. Feedback: the Test column of section 4. What breaks if deleted: the contracts. Timing: atomic checkpoint writes and the iterator state saved with each checkpoint |
| E4 Ambiguity is never code | Every open question lays out its potential directions and what each implies, without picking one (the user's note, 2026-12-15, written into E4 on 2026-12-16; section 15) |
| E5 Stay in scope | Additions nobody asked for are asked about before they are written in (part of E5 since 2026-12-16); the rebuild's unasked choices are listed for confirmation in `docs/build-map.md`, section 7 |
| E6 Reason first, code second | The design is reviewed before code; the py files are rebuilt only after it |
| E7 Survive your own attempt to break it | Tests aim at edge cases (a whole-period selection, falsy values in a round trip); claims about existing code were attacked by script before being written down |
| E8 A test is the oracle | The Test column of section 4 pairs each file with its test |
| E9 Security is design | A module allowlist; full checks when stores are built; safe YAML; no pickle; no environment variables in records |
| E10 Pin known-good versions | A lock file; installing anything needs approval (section 12) |
| E11 Draw it | Layouts and data flow are drawn as ASCII diagrams |
| E12 Ask the user to think aloud | A rule for design conversations rather than code: a hard-to-read request goes back to the user, and the reasoning lands in section 15 |
| E13 Every test should catch a specific defect | [Review each case](../CONTRIBUTING.md#connect-invariants-to-tests) for a distinct failure mode, including each parameter in a table of examples. |
| E14 Development must survive the loss of conversation history | [Verify a handoff](../CONTRIBUTING.md#verify-a-handoff) from the checkout using the tracked guide, tests and build map. |

---

## 3. Layers and the tree

**Architectural layer** belongs to the package. It describes the package's
role and constrains which other packages it can use. **Dependency depth**
belongs to the module. Derive it from explicit JRT imports, including
relative imports, imports inside functions and imports in `__init__.py`.
External libraries do not contribute to this depth.

For illustration, suppose `model` imports `spec`, and `spec` imports two leaves.
Each arrow below means “imports”. All four modules are in Layer 0.

```text
datamodel.model (2) --> datamodel.spec (1) --+--> datamodel.availability (0)
                                             |
                                             +--> utils.hashing (0)
```

A **topological order** puts every dependency before its consumers. Here we
could build `availability`, `hashing`, `spec`, then `model`. We can swap the
first two because they are independent. A module with no JRT imports has
depth 0. Every other module has depth one greater than the maximum depth of
its dependencies. Adding a dependency can change depths without moving a
package to a new layer.

A **cycle** would require a module to come before itself. For example,
if `spec` also imported `model`, the chain `model -> spec -> model` would
have no valid order. Reject cycles even within a single package. Separately,
reject a forbidden import even when it would leave the graph acyclic.

| Layer | Role | Packages |
|---|---|---|
| 0 | Foundations | `utils`, `maths`, `datamodel` |
| 1 | Domain functionality | `geoscience`, `plotting` |
| 2 | Data and learning | `data`, `ml` |
| 3 | Orchestration | `run` |
| 4 | Research | `experiments` |

**Import directions.** A module can import another module in its own
package if the graph remains acyclic. Keep explicitly independent leaves
free of all JRT imports. Across packages, use the following directions.
The [architecture checks](../tests/architecture.py) track explicit JRT
imports under `src/jrt` and reject library imports from top-level `experiments`. Dynamic imports, implicit loading of parent packages
and third-party import restrictions are outside this graph.

| Consumer | Other JRT packages it may import | Additional constraints |
|---|---|---|
| `utils` | None | Keep registry, schema and hashing independent. |
| `maths` | `utils` | NumPy, SciPy and the sampling exception below. |
| `datamodel` | `utils`, `maths` | Keep availability independent. No JAX or Matplotlib. Optional array and table libraries only where needed (§4.4). |
| `geoscience` | Layer 0 | Use plain arrays and documented units. |
| `plotting` | Layer 0, `geoscience` | Load Matplotlib and Cartopy lazily in `camera.py`. |
| `data` | Layer 0, `geoscience` | Grain, Dask and Zarr are allowed. Restrict JAX to `pipeline.py`. |
| `ml` | `utils`, `maths`, `geoscience`, plus `datamodel` from `evaluation/` only | JAX, Flax and Optax. |
| `run` | Layers 0–2 | Connects `data` and `ml`. |
| `experiments` | Library packages | Register extensions and call `run` from notebooks. |

**The loader exception** (2026-12-15) permits JAX only in `data/pipeline.py`
within `data/`, so the loader can hand batches to the device. Keep Grain's
worker processes free of JAX. Within `maths/`, only `sampling/domain.py`,
`sampling/mcmc.py` and `sampling/langevin.py` may import JAX. Only `ml/`
imports those samplers. Keep `maths/sampling/__init__.py` empty so that
`data/` can import `maths/sampling/box.py` without loading JAX.

```
src/jrt/
├── maths/                    layer 0 foundations for array calculations
│   ├── linalg.py             sign rule, projection, reconstruction, captured share, angles
│   ├── (spectral.py)         Open: FFT and spectral tools wait on question 15
│   ├── stats.py              nan-aware, circular and weighted reductions; mergeable moments
│   └── sampling/             algorithms that draw points in space-time; usable on their own
│       ├── box.py            Box: names, bounds, periods, measure (no jax)
│       ├── domain.py         uniform, area-uniform, LHS over a Box (jax; LHS on the host)
│       ├── mcmc.py           your MCMC code: points by Markov chain Monte Carlo (jax)
│       └── langevin.py       your Langevin code: points by Langevin dynamics (jax)
├── utils/                    layer 0 utilities
│   ├── registry.py           the strict Registry (section 10)
│   ├── schema.py             nested shape checks (from precursors)
│   ├── (parallel.py)         deferred CPU BLAS thread control
│   └── hashing.py            fingerprints of files and JSON-compatible values
├── geoscience/               layer 1: physics on plain arrays
├── datamodel/                layer 0: the guide, in code
│   ├── availability.py       when a value can first be computed
│   ├── spec.py               Spec, value_type, dtype families (+ complex)
│   ├── itemset.py            ItemSet, keys and variable membership
│   ├── structure.py          Structure and its concrete implementations
│   ├── (field.py)            proposed: sampling, support and reconstruction
│   ├── model.py              Model: readings, domain symmetries, availability table
│   ├── loaded.py             Loaded, check
│   ├── units.py              the CF unit parser behind one interface
│   ├── io.py                 YAML in and out; the fingerprint
│   └── ops/                  Loaded -> Loaded, specs derived (OPS registry)
│       ├── select.py         select, isel, where
│       ├── reduce.py         mean, max, min, sum, std along a position
│       ├── arith.py          convert, scale, anomaly, difference
│       ├── complex.py        abs, phase, real, imag, power
│       ├── reshape.py        transpose, stack, unstack, flatten, unflatten, stack_vars
│       └── reconstruct.py    fields back from modes and scores
├── plotting/                 layer 1: how a Loaded is seen
│   ├── prepare.py            operation lists per figure and per panel
│   ├── frame.py              facet_grid: the wireframe
│   ├── camera.py             plain, map projection, 3D pitch/yaw/roll
│   ├── scales.py             colour scales, palettes, colorbars
│   ├── marks/                field_map, line, scatter, parity, curve, bars
│   └── presets/              contrast_grid, parity_grid, curves, modes
├── data/                     layer 2, JAX only in pipeline.py
│   ├── module.py             DataModule: the interface and orchestrator for the data
│   ├── stores/               the store contract; memory, zarr, netCDF, parquet
│   ├── views/                arrange selected values: identity, points, tokenise, patches, frames,
│   │                         channels, flatten; graph (question 16)
│   ├── items/                select a sample: row, window, group, frame, patch, subgraph
│   ├── transforms/           normalise (augment/ later)
│   ├── fitted/               stats, class_weights, svd
│   ├── splits.py             groups whole, time gaps, event labels at boundaries
│   ├── virtual_points.py     a Box from Field.domain and the config
│   └── pipeline.py           stream(split) for Grain; arrays(split) for whole-array work
├── ml/                       layer 2: the algorithm (model, cost, procedure) and its evaluation
│   ├── jax_core/             jax helpers (from utils/jax_core)
│   ├── models/               the model: architectures and their initialisation
│   │   ├── core/             activations, attention, embeddings, inits, norms, pooling, spectral
│   │   ├── nets/             blocks built from core only
│   │   ├── linear.py         Dense with no activation
│   │   └── architectures/    full models, registered (MODELS)
│   ├── costs/                the cost: what the procedure minimises
│   │   ├── losses.py         LOSSES
│   │   ├── penalties.py      L1, L2, model terms
│   │   └── residuals.py      PDE residuals; draw virtual points from the Box
│   ├── procedures/           the optimisation procedure
│   │   ├── closed_form/      solved exactly, in one pass over the data
│   │   │   └── least_squares.py   least squares and ridge from summed XᵀX and Xᵀy
│   │   ├── iterative/        repeated updates until a stopping rule
│   │   │   ├── trainer.py    TrainerModule: Lightning style, as in the UvA notebooks
│   │   │   ├── optimisers.py OPTIMISERS, SCHEDULES (optax, by name)
│   │   │   └── checkpoints.py atomic writes; iterator state; no pickle
│   │   └── logger.py         the Logger protocol and NullLogger (shared)
│   ├── (external/)           Deferred: algorithms from other libraries (XGBoost and the like),
│   │                         model, cost and procedure bundled in one object
│   └── evaluation/           judges the algorithm; not part of it
│       ├── metrics.py        whole-set metrics (precursors' contract)
│       ├── evaluate.py       predictions over a split, as a Loaded
│       └── (intervals)       Open: whether and how uncertainty on metrics is reported (question 13)
└── run/                      layer 3 connects data/ and ml/
    ├── config.py             load, check, set, table
    ├── runner.py             build, record, fit, evaluate
    ├── tuner.py              Optuna searches over dotted paths
    ├── records.py            the run record (section 11)
    ├── figures.py            training figures as trainer callbacks
    └── loggers/              wandb, tensorboard, null
```

The study and test trees sit beside `src/` at the repository root.

```
experiments/
    └── <group>/<experiment>/ configs/, notebooks/, README.md
tests/
    ├── test_layers.py        static import directions, independent leaves and cycles
    ├── test_registries.py    planned checks with explicit build inputs
    └── <one folder per package, mirroring the tree>
```

---

## 4. Leaf by leaf: what to write, and its test

Each package starts with three lines (what it owns, what it knows, what it never does), then
one row per leaf (where each leaf stands, built or not, is tracked in `docs/build-map.md`): its responsibility, what to write, the test that shows it works, and where the
code comes from today. "New" means nothing exists yet; "not read here" means the source exists
but this design was written without reading it.

### 4.1 `maths/` (layer 0)

- **Owns:** what the code computes on plain arrays.
- **Knows:** arrays, shapes, axes, keys.
- **Never:** units, specs, files, configs.

Write against the Python array API (`xp = x.__array_namespace__()`) where you can, so the same
function runs with numpy in data workers and with `jax.numpy` in models (numpy 2 supports it,
checked 2026-12-15; `jax.numpy` unverified). The dask SVD fit is not array-API code and stays
in `data/fitted/svd.py`; only the small math it uses lives here. Docstrings define every symbol
with its shape (commandments, mathematical work).

| Leaf | Responsibility | Write | Test | From |
|---|---|---|---|---|
| `linalg.py` | the algebra of orthonormal bases | `sign_rule(Vt)`; `project(x, Vt, mean)`; `reconstruct(z, Vt, mean)`; `captured_share(a, r, axis)`; `principal_angles(A, B)` | known modes recovered; a vector in the span has captured share 1; angles between a basis and itself are 0 | `decompose.py` |
| (`spectral.py`) | Fourier transforms and spectral tools | Open (question 15): nothing is written until it is decided | Open | new (my addition) |
| `stats.py` | reductions that respect NaN, circularity and weights | `circular_mean(x, period, axis)`, `circular_std`; `weighted_mean(x, w, axis)`; `Moments` with `update` and `merge` | the circular mean of 350 and 10 degrees is 0; merging two `Moments` equals one pass over both | the math inside `StatsAccumulator` |
| `sampling/box.py` | a region to sample | frozen `Box(names, lo, hi, period, units, measure, latitude)`, `measure` being `uniform` or `area` (`latitude` names the latitude axis the area measure needs: a rebuild choice, to confirm); `width` with wrap; validation (no jax) | `(170, -170)` with period 360 has width 20; a box without a measure is refused | the bounds tuples of `spatial.py` |
| `sampling/domain.py` | points in a Box | `draw(key, box, n, method="uniform")` -> `(n, d)` in the Box's order and units; area measure via arcsin on latitude; periodic wrap; `method="lhs"` runs scipy on the host and is not jittable | the six `spatial.py` samplers are reproduced; area draws match area shares; draws stay inside the Box | `spatial.py`: six functions become one |
| `sampling/mcmc.py` | points in space-time by Markov chain Monte Carlo | port your current MCMC code as it is, free of the data model; which density it draws from is open question 12 | a chain on a standard normal recovers its mean and variance | your MCMC code (not read here) |
| `sampling/langevin.py` | points in space-time by Langevin dynamics | port your current Langevin code; same rules | the same test | your Langevin code (not read here) |

### 4.2 `utils/` (layer 0)

- **Owns:** how the code runs.
- **Knows:** names, dicts, files.
- **Never:** results, units, jax.

| Leaf | Responsibility | Write | Test | From |
|---|---|---|---|---|
| `registry.py` | the single door from names to things | `register`, `replace`, `get`, `resolve`, `build`, `describe`, `select`, aliases and lazy imports from allowlisted modules (section 10) | A typo suggests the closest match. Callers outside the allowlist and duplicate registrations fail. A rejected replacement leaves the original entry and aliases intact. | jrt and precursors' registries, rewritten |
| `schema.py` | Check nested configurations and metadata | `Field`, `Schema`, `ValidationError` | All reachable field errors include their paths. Validation preserves the input. | [schema guide](guides/schema.md) |
| `parallel.py` (deferred) | CPU BLAS thread limits | `one_blas_thread()` | Limit BLAS to one thread inside the block and restore previous limits on success and failure | `precursor.utils.parallel` |
| `hashing.py` | fingerprints for provenance | `sha256_file(path)`, `fingerprint(obj)` (canonical JSON, then sha256) | the same object hashes the same across runs; key order does not matter | new |

For `fingerprint(obj)`, JRT uses compact JSON with recursively sorted string
keys and preserves list order. It encodes Unicode directly as UTF-8 and rejects
non-finite numbers. The [known digest test](../tests/utils/test_hashing.py)
fixes this format so changes that would invalidate earlier fingerprints are visible.
The caller chooses what to include, such as the scientific description in
[guide §3.2](datamodel-guide.md#32-finding-a-variable-in-the-data).
The data model normalises numeric fields before calling `fingerprint`
(guide A2). The utility preserves the distinction between `1000` and `1000.0`.
For provenance, `sha256_file(path)` hashes the original file bytes, including
line endings, independently of the file name.

**Deferred 2026-12-18.** No current JRT module needs `one_blas_thread()`.
Revisit it when a CPU workload such as a Dask-backed SVD shows contention
between concurrent tasks and BLAS threads. Check the worker configuration
first. GPU placement and memory management are separate concerns.

### 4.3 `geoscience/` (layer 1)

- **Owns:** physics on plain arrays in documented SI units: thermodynamics, coordinates, Earth
  constants.
- **Knows:** `maths/`.
- **Never:** unit factors written by hand (`met_conversions` retires; conversions go through
  `datamodel/units.py`).

Fix issue 4 and pick one convention for coordinate order and angle units across the package
(issue 15). Test: `cartesian_to_spherical((1, 0, 1))` gives a latitude of 45 degrees; a round
trip through spherical and back returns the input.

### 4.4 `datamodel/` (layer 0)

- **Owns:** what the data is, and every operation that changes it.
- **Knows** the model YAML, declared layout and logical names. Operations on values may
  use `maths/` and the relevant array, table or unit library.
- **Never** opens the underlying dataset, imports JAX or draws figures.

Reading the catalogue entry must work in an environment without NumPy or a table library.
This includes importing the package, constructing and validating a model, fingerprinting
it and inspecting its variables and availability. A notebook can render the rows
without requiring a pandas DataFrame. Only working with the data requires its backend.

```text
model YAML  ->  Model  ->  catalogue table  ->  experiment input checks
                  |
                  +  already opened data  ->  Loaded  ->  checks on values
```

#### Catalogue ownership

Copying only the outer dictionaries let a caller change a variable's bounds
after construction. Requiring callers to build every `Spec` first would also
solve this, but researchers working in Python would need to convert their
field dictionaries by hand. Instead, `Model` accepts either form for each
variable and delegates field validation to `Spec`. File parsing belongs to
`io.py`.

`Model` owns the read-only mapping in declaration order. Names distinguish
variables even when they share a frozen spec. The [catalogue](datamodel-guide.md#31-reading-the-model-as-a-catalogue-entry)
resolves timing in context, so an anchor named `observation_time` can retain
`self+1H` while a query returns `observation_time+1H`. A timing-only mapping lacks
the information needed to describe a variable. The standalone resolver can
check it without inventing a value type.

Named anchors keep a declaration's meaning stable when a researcher adds
another clock. A query at `t+1H` requires an anchor literally named `t`.
For a clock called `time`, use `time+1H`. The resolver checks names and
permissions across the catalogue. Question 20 covers how to relate an
anchor in one item set to an observation in another.

#### Attribute axes

**Decided 2026-12-19, ahead of implementation.** An attribute is a
column, and one cell may contain an array. Its [specification](datamodel-guide.md#vocabulary)
describes one value. A plotter needs to distinguish height from width
even if the items have no declared relationships. Putting this fact
only on `Grid` would require a topology to describe a single image.

```text
one image      height 24 -> width 32 -> channel 3
               shape (24, 32, 3)          rank 3
one label      no internal axes
               scalar shape ()            rank 0
```

Declare the axes in logical order with a length for each. Shape follows
the lengths, rank counts the axes. A shape supplied independently could
contradict the declaration. The [10,000-item example](datamodel-guide.md#one-image-and-its-label)
shows why the collection's cardinality belongs outside that calculation.

| Where a fact is known | What can be checked |
|---|---|
| `Spec` alone | Read the ordered axes, shape and rank without data. The declaration remains frozen when the caller changes its original inputs. |
| `Model` construction | Specs supplied directly or as field mappings describe the same values. Item membership and structural references resolve in context. |
| `Loaded` with data (planned) | Resolve storage axes and indices, then compare the observed value with the declared shape. A transposed file may still describe the same image. |
| A sample or batch (planned) | A View can flatten the image. Batching adds a count of selected examples. Preserve the source declaration through both changes. |

Changing the declared order of equal-length axes can change the meaning
without changing the shape. The [generic fingerprint](../tests/utils/test_hashing.py)
ignores mapping key order. Preserve logical axis order through export,
round trips and scientific identity (A3, A19). Repacking storage alone
preserves that identity. See [the layout example](datamodel-guide.md#32-finding-a-variable-in-the-data).

The first test covers only the ordered shape (A20). The concrete
interface, scalar spelling, validation details and representation of
variable-length observations remain for review (§15, questions 21–24).
Existing `Spec` declarations still work as documented today.

#### Structural declarations

In a vertical profile, height can identify a sample. In a station list,
height can describe a station. The same frozen `Spec` works in both.
[`ItemSet`](../src/jrt/datamodel/itemset.py) records the ordered, nonempty
key and the ordered additional names as disjoint tuples. Its derived
`membership` is their frozen union. The view chooses channel order.

`Model` exposes read-only snapshots of the specs and any item sets. With
`items=None`, a researcher can inspect a catalogue before describing its
structure. With a mapping, even an empty one, every name must have a spec
and every spec must occur in at least one item set. A name can occur in
multiple sets. The physical layout and the correspondence between rows
need their own descriptions.

One item set can participate in several relations. `Model.structures`
defaults to an empty mapping, including when item sets are omitted.
Each named structure requires declared item sets. A model snapshots the
mapping in declaration order and shares the objects. Built-in declarations
are frozen. Authors of custom [structures](../src/jrt/datamodel/structure.py)
are responsible for keeping their declarations immutable.

```text
construct child             -> check local declaration
Model checks specs + items  -> child.validate(specs, items)
Loaded checks (planned)     -> verify actual links and other data constraints
```

Only the first two steps can run without data. The model calls each
validator with the same read-only catalogue and item sets. A child keeps
logical names and uses the supplied mappings only during validation.
Replacing item sets rechecks the relationships and leaves the original
model intact. Constraints spanning several declarations belong with the model.

##### Grid axes and coordinates

The current [`Grid(items, dims)`](../src/jrt/datamodel/structure.py)
names an item set and one or more distinct axes. Each axis has an ordered
index. The frozen tuple preserves logical order independently of storage
and traversal. The [pixel test](../tests/datamodel/test_structure.py)
requires no coordinate variables. The public [rename to `axes`](#migrating-names-from-the-original-design)
is pending.

An image attribute can have height, width and channel axes. A grid of
pixels can relate rows and columns. Naming a channel axis does not
make channels neighbours in space. A grid may also describe time or
another domain. How a grid refers to axes within an attribute is open
(question 23). Avoid copying lengths into two declarations by assumption.

**Planned, after the attribute review.** The researcher starts from
an axis and lists its associated coordinates. Omit an axis to leave it
indexed without a coordinate. Use a collection even for one name.

```text
grid axes        (time, y, x)          (y, x)          (y, x)
declarations     time -> timestamp     y -> latitude   y -> latitude, longitude
                                       x -> longitude  x -> latitude, longitude
```

These are three independent examples. In the first, `y` and `x` have no
coordinate declarations. In the last, latitude and longitude both use
both axes. The spelling of a variable alone establishes no dependency.

`Grid` can check an axis reference locally. During `Model` construction
its validator can check that each coordinate belongs to the grid item
set's key or additional variables (A9). Values and observed lengths
await `Loaded`. The experiment chooses channel order independently of
the coordinate declaration.

##### Stored graphs

The researcher decides what each node and link represents. In the
[wave genealogy](datamodel-guide.md#84-a-network), a link records one
parent–child relationship. A single split may therefore yield two links.
When `split_id` uniquely identifies a link row, it can serve as the key
on its own. It still cannot tell us which waves the link connects.

`Graph` names the node and link item sets and keeps both endpoint names
together in `endpoints`. Separate `source` and `target` fields would suggest
an orientation even for undirected links. The default is `directed=False`.
For directed links the first endpoint is the source and the second is the
target. A graph can have self-loops. Using the same name twice makes every
link a loop. Two different names can also hold the same node ID in a row.

JRT checks the declaration at three stages.

| Stage | Guarantee |
|---|---|
| Construction | The frozen graph owns an ordered pair of names and a boolean direction. It holds no rows or adjacency matrix. |
| `Graph.validate` | Both item sets exist. Each endpoint belongs to the link key or additional variables. A name elsewhere in the catalogue is insufficient. |
| `Loaded` (planned) | Let `V` be the set of node IDs and `U` the union of the IDs in the two endpoint columns. Require `U ⊆ V`. IDs in `U − V` are broken references. IDs in `V − U` are isolated nodes and are valid. |

Store measurements such as distance or traffic volume as ordinary link
variables with their own specs. Different analyses can use different
variables as weights or derive new ones. `Graph` has no weight field or
implicit weighting rule. Stronger structural constraints belong to
specialisations such as [`Tree`](#trees).

If a researcher explicitly generates links from a neighbourhood rule,
record the rule and resulting connectivity in the derived description
with provenance. A field describes samples
on a domain. Its support and reconstruction are separate from connectivity.
Domain geometry can suggest priors, including approximate ones. Experiments
choose which to impose and test how well they describe the process
([guide §5.4](datamodel-guide.md#54-readings-and-symmetries)).

##### Trees

`Tree(Graph)` declares a connected, acyclic undirected graph. It uses
the same node set, link set and endpoints as `Graph`. It rejects
`directed=True` at construction. The declaration specifies no root.
For a finite tree with `n >= 1` nodes there are `n - 1` links. A triangle
and an isolated vertex also have three links on four nodes, so counting
alone cannot verify the claim. A single vertex with zero links is valid.
Checking connectivity and cycles, including self-loops, needs actual data.
If a future traversal needs a root, its caller can select one.

#### Data model leaves

[Appendix A of the guide](datamodel-guide.md#appendix-a-acceptance-criteria-by-module)
lists the guarantees and their tests. The Test column refers to them as A1 to A20.

| Leaf | Responsibility | Write | Test | From |
|---|---|---|---|---|
| `availability.py` | Parse `available` and manipulate compatible offsets independently of any dataset | `parse_available`, `str(availability)`, `shift_available`, `is_available_by`, `Footprint(lo, hi)` (guide Q7) | Preserve the anchor and step count, compare equivalent durations, and keep steps separate from elapsed time. A11 follows with calendar support. | `datamodel.py` 43-143 |
| `spec.py` | one variable | Frozen `Spec` with [ordered attribute axes](#attribute-axes) (planned), value type, unit, dtype family, ranges, categories, order, period, colour scale, numerical anchors, availability, missingness and descriptive metadata (guide §4). `to_dict()` exports plain fields. Calendar support is deferred. | A2, A14 dtype family, A20 shape and rank. `Loaded` checks the modulus. | `datamodel.py` `Spec` |
| `itemset.py` | item identity and membership | Frozen `ItemSet` with ordered keys and additional variables, and their combined membership | A1 | `datamodel.py` |
| `structure.py` | relations among items | Abstract `Structure`, `Graph`, `Tree(Graph)` and [`Grid`](#grid-axes-and-coordinates). Planned classes include `Mesh`, `Geometry` and `Membership`. Grid `origin` is proposed. Preserve `0` on export. | A1, A3, A9, A10 | `datamodel.py` |
| `field.py` (proposed) | sampled quantities | `Support`, `Reconstruction` and `Field` over a declared sampling topology | A1, A3, A12, A13 with `Model` | `datamodel.py` |
| `model.py` | the frozen catalogue entry and its checks | `Model`, `readings()`, `domain_symmetries()`, `available(var)`, `available_at(at)`, `availability_table(at)`, `with_specs`, `evolve` | A1, A7, A9, A13 and the fixed-duration preview in guide §3.1. The monthly preview awaits calendar support. | `datamodel.py` |
| `loaded.py` | pair the model with open data and resolve logical names | `Loaded`, `has`, `values`, `names`, `n_items`, `check(full=False)` with sampling for lazy data | A5, A6, A14 and the per-item shapes of packed and named arrays in guide §3.2 | `datamodel.py` |
| `units.py` | the one home of units | `parse`, `compatible`, `convert`, `delta_unit`, `label` (mathtext); hides the parser choice (Open 1) | A18 | `facet_grid.py` |
| `io.py` | models in and out of text | `from_dict`, `from_yaml` (`yaml.safe_load`), `to_dict`, `to_yaml` (utf-8); reads `datamodel: 1`, refuses precursors' files (`schema_version`) with a pointer to section 12; `fingerprint()` of the description | A3, A4, A8, A19 | `datamodel.py` |
| `ops/select.py` | fewer items, unchanged scientific meaning and a recorded selection | `select(loaded, selector)`, `isel`, `where`; ranges wrap with `period`; a whole period selects everything | A16 | `facet_grid.select`, `_mask` |
| `ops/reduce.py` | statistics along a position | `reduce(loaded, how, over, vars=None)`: a periodic variable only with the treatment its config names (open question 9), refused otherwise; sum only for extensive values or counts; updates support, `available`, key and grid | A15; a seasonal mean is available at the season's end | new |
| `ops/arith.py` | values in new units, or relative to something | `convert`, `scale(by, unit)`, `anomaly`, `difference` (every event kept) | A17; converting K to degC moves both anchors and the ranges with the values | `difference_spec`, `spec_in_unit`, `delta_unit` |
| `ops/complex.py` | real views of complex values | `abs`, `phase` (rad, period 2π), `real`, `imag`, `power` | the phase of `i` is π/2 with period 2π | new |
| `ops/reshape.py` | same values, new arrangement | `transpose`, `stack`, `unstack`, `flatten` (records its inverse), `unflatten`, `stack_vars` | `unflatten(flatten(x))` returns `x` and its model | new; replaces `svd.modes(shape)` |
| `ops/reconstruct.py` | fields back from a basis | `reconstruct(modes, scores, k=None, members=None)` | all modes rebuild a row in their span exactly | `decompose.reconstructions` |

### 4.5 `plotting/` (layer 1)

- **Owns:** how a `Loaded` is seen.
- **Knows:** `datamodel/` (specs for axis text, units, colours, hindsight daggers), `maths/`.
- **Never:** changes the data it draws (operations happen in `prepare`, through
  `datamodel/ops`), reads stores, computes metrics.

The four layers (**Decided** 2026-12-15): **prepare** (operations on the arrays), **frame** (the
wireframe), **marks** (what fills a cell), **camera** (how a cell is seen).

| Leaf | Responsibility | Write | Test | From |
|---|---|---|---|---|
| `prepare.py` | operations before drawing | `prepare(loaded, ops)`; figure-level lists before faceting, panel-level lists after the cell's selection | a panel-level time mean averages only the cell's subset | new |
| `frame.py` | the wireframe | `facet_grid` and its config; y shared per (row group, column); letters past 26; axes made by the camera | today's class-term figure is redrawn from a config; a 27th cell gets a letter | `facet_grid.py` |
| `camera.py` | how a cell is seen | frozen `Camera(kind="plain" or "map" or "3d", projection, extent, pitch, yaw, roll)`; `make_axes(fig, slot, camera)`; pitch, yaw, roll map to `Axes3D.view_init(elev, azim, roll)` (checked in matplotlib 3.11.2) | a 3D cell's view angles equal the config's; the data arrays are unchanged | new; `geo.add_map_features` |
| `scales.py` | colours from specs | `colour_scale` (config, then `spec.display_range`, then a robust percentile; `bounds` only clips); `PALETTE`; colorbar factor; NaN-safe limits; one hue colour per value, warning past 10 | one NaN does not make the limits NaN; a diverging scale is symmetric about its `display_anchor`; `bounds` never sets the floor | `class_term_grid_spec.py`, `_style.py` |
| `marks/` | what fills a cell | `field_map`, `line`, `scatter`, `parity`, `curve`, `bars`: each `draw(ax, cell)` | each draws a synthetic cell and returns its artist | `class_term_grid_spec.field_map`, jrt `fields.py` |
| `presets/` | named figures on the frame | `contrast_grid` (a class contrast, or truth against prediction), `parity_grid`, `curves`, `modes` | `contrast_grid`'s third row equals the first minus the second | `class_term_grid_spec.py` |

### 4.6 `data/` (layer 2)

- **Owns:** the dataset specification in code: turning a stored dataset into items, splits,
  fitted statistics and batches.
- **Knows** the permitted dependencies in layers 0 and 1, Grain, Dask and Zarr.
- **Never:** models or costs. Grain workers stay JAX-free. Only the main process in `pipeline.py` may import JAX (§3).

| Leaf | Responsibility | Write | Test | From |
|---|---|---|---|---|
| `module.py` | the interface and orchestrator for the data | `DataModule`, Lightning style: a lazy `__init__` that stores names only (the config check reads data models alone); `setup(stage)` opens stores, checks fingerprints, builds the reading and the splits, fits statistics on train, builds the pipelines and the `Box`; `train_dataloader()`, `val_dataloader()`, `test_dataloader()`, `predict_dataloader()` (Grain iterators); `state_dict()`, `load_state_dict()` (iterator state, fitted statistics); `teardown()`; `transfer_batch_to_device()` (delegates device transfer to `pipeline.py`); plus `arrays(split)`, `shapes()`, `box()`, `record()` | `setup` on a synthetic dataset gives loaders whose batches match `shapes()`; constructing one reads no data | jrt `datasets/` DataModule, reworked |
| `stores/` | read stored datasets | `Store` protocol: `model()`, `layout()`, `read(key)`, `fingerprint()` (section 7.1); readers `memory` (tests), `zarr`, `netcdf`, `parquet`; a full `check()` when a store is built | the memory and zarr stores give the same item for the same key; a store that fails its full check is not written | cyclone_jax's volume store (superseded) |
| `views/` | reshape the source, never change a value | `View` protocol (Proposed: built on `ops/reshape.py`): `accepts(src)` (form, topology, required axes), `model(src) -> Model` (checked before data is read), `apply(item) -> item`; `identity`, `points`, `tokenise`, `patches`, `frames`, `channels`, `flatten`, and `graph` (question 16), each declaring what its output keeps, gains and loses; `VIEWS` registry | each view's output model passes `check()`; a source type a view does not accept is refused at check time; `flatten` and `points` invert exactly | new |
| `items/` | select the source items for one sample | `ITEMS` registry: `row`, `window`, `group`, `frame`, `patch`, `subgraph`; each declares `topologies`, `ragged`; `index(loaded, split)`, `read(store, key)` | an item kind is refused on a model without its topology; a ragged kind requires `pad_to` | new |
| `transforms/` | values changed for a model | `normalise`, its method chosen per variable by the config: `unit`, `sym`, `stndrd`, `none`; reads `data_range` and `data_anchor`; returns specs with unit `1`. Periodic variables are not normalised this way: they get their own treatment (open question 9). `augment/` later | `data_range` maps onto each method's interval; specs come back with unit `1` | `utils/normalise.py` |
| `fitted/` | numbers fitted on train | `Fitted` protocol: `fit(train) -> result` with the train split's fingerprint and availability; `stats.py`, `class_weights.py`, `svd.py` | a fit records the split's fingerprint; a fitted statistic is refused on a group split over interleaved years | `StatsAccumulator`, `datasets/class_weights.py`, `decompose.py` |
| `splits.py` | which items go where | groups kept whole; time splits with a gap derived from footprints; the event-label boundary report; a fingerprint per index | no group in two splits; a gap shorter than the footprints is refused; the report counts the boundary items | `datasets/splitting.py` |
| `virtual_points.py` | describe the domain for virtual points | `box(loaded, field, config) -> Box`: order, units, periods from `Field.domain`; bounds and measure from the config, no default | the Box matches `Field.domain`; a config without a measure is refused | new |
| `pipeline.py` | items into batches | `stream(split)`: Grain source, views, transforms, `{X, y, meta}`, shuffle, batch, prefetch, iterator state; `arrays(split)`: the same steps, unshuffled, collected (or dask for whole-array work) | a resumed iterator continues the same order; `arrays(split)` equals the unshuffled stream concatenated | `datasets/` ArrayLoader, superseded |

### 4.7 `ml/` (layer 2)

- **Owns:** the algorithm (model, cost, procedure) and its evaluation, kept apart (section 8).
- **Knows:** arrays, batches `{X, y, meta}`, build arguments, a `Box`; `datamodel/` from
  `evaluation/` only.
- **Never:** `data/`, stores, specs inside `models/` (**Decided** 2026-12-11, refined
  2026-12-15: a network learns its input and output shapes because the experiment passes them).

| Leaf | Responsibility | Write | Test | From |
|---|---|---|---|---|
| `jax_core/` | jax helpers | tree utilities, dtype policy, device helpers | today's tests | `utils/jax_core` |
| `models/core/` | primitives | activations, attention, embeddings (positional and Fourier encodings, chosen in the model's config, each declaring the unit it expects), inits, norms, pooling, spectral layers; fix issues 1, 2, 12, 14 | `(0.1, 0.3)` and `(0.3, 0.1)` encode differently; BatchNorm's running statistics follow flax's convention | jrt `core/` |
| `models/nets/` | blocks built from core only | MLP, SIREN, attention, convolution and graph blocks; fix issue 3 | an import test: nets import only core | jrt `core/nets/` |
| `models/linear.py` | linear models | `Linear` (Dense, no activation) | recovers known weights from noiseless data | new |
| `models/architectures/` | full models | `MODELS` entries whose factories take build arguments (input shape, output shape, grid edges, a `Box`) | each entry builds with required inputs supplied explicitly and declared defaults elsewhere | cyclone_jax's model factories (not read here) |
| `costs/losses.py` | per-batch losses | `LOSSES` registry; each declares what it needs (label `value_type`, mask); class weights passed in, never computed here | check each loss against an independent example and its declared differentiability | jrt's loss stacks |
| `costs/penalties.py` | penalties added to the cost | L1, L2, model terms | the penalty of zero weights is 0 | jrt's model terms |
| `costs/residuals.py` | PDE residual costs | residuals at virtual points drawn from the `Box` each step with the step's key (uniform), or a host-drawn LHS set per epoch; derivatives by `jax.grad` or `jax.jvp` | the residual of an exact solution is 0 at every drawn point | new |
| `procedures/iterative/trainer.py` | the gradient procedure, Lightning style | `TrainerModule` as in the UvA notebooks (Guide 4): `init_model` (with `run_model_init`), `init_optimizer` (from the configured optimiser and schedule), `create_functions` (by default the train and eval steps built from the configured cost; a custom step subclasses and overrides it), `create_jitted_functions`, `train_model(train, val, test)`, `train_epoch`, `eval_model`, `is_new_model_better`, the callbacks `on_training_start`, `on_training_epoch_end`, `on_validation_epoch_end`, `save_model`, `load_model`, `bind_model`, `load_from_checkpoint`; with jrt's buffer donation, profiler hook, early stopping, and the cost accumulated on the device and synced at the logging cadence | a resumed fit gives the same parameters as an uninterrupted one | jrt `training/`, revamped |
| `procedures/iterative/optimisers.py` | optimisers and schedules by name | `OPTIMISERS`, `SCHEDULES` over optax | an unknown option is refused | jrt |
| `procedures/closed_form/least_squares.py` | exact fits | least squares and ridge from XᵀX and Xᵀy summed over the stream; registry name `least_squares` | agrees with `numpy.linalg.lstsq`, and with the trainer on the same ridge problem | new |
| `procedures/logger.py` | the logger interface | `Logger` protocol: `log_metrics`, `log_hyperparams` (merging), `log_artifact`, `finish(status, error=None)`; `NullLogger` | hyperparameters from every call are kept (issue 13); `finish` records the status | `training/logger.py` |
| `procedures/iterative/checkpoints.py` | saving and resuming | write to a temporary folder, then rename; best and latest; the data iterator's state beside each; a serialiser that runs no code on load (no pickle) | a crash between write and rename leaves the last checkpoint readable | `trainer.py` |
| (`external/`) | algorithms outside JAX | Deferred (2026-12-15): XGBoost and the like bundle model, cost and procedure and read data their own way; how they fit the recipe is not designed. Beside `models/`, `costs/` and `procedures/` because it holds all three | | |
| `evaluation/metrics.py` | whole-set metrics | `METRICS` with precursors' contract: `(y, score, sample_weight, threshold)`, `question`, `needs`, `better`, `range`, `baseline`, aliases | each metric reaches its best value on perfect predictions and its baseline on no-skill ones | precursors' metrics |
| `evaluation/evaluate.py` | predictions over a split | collect `y`, `y_hat` and `meta`; return a `Loaded` whose `y_hat` specs derive from the labels' (`derived_from: [y]`) | `y_hat` carries `y`'s unit; a figure finds the pairing from `derived_from` | v3 plan's `eval_pass` |
| (`evaluation/` intervals) | uncertainty on metrics | Open (question 13): nothing is written until a direction is chosen | Open, and not a test on synthetic data: such a test only confirms the assumptions built into the generator | precursors' `bootstrap` (by perturbation, according to design v2; not read here) |

### 4.8 `run/` (layer 3)

- **Owns:** putting a run together and recording it.
- **Knows:** everything.
- **Never:** algorithms of its own. If `runner.py` grows logic, it belongs in a lower layer.

| Leaf | Responsibility | Write | Test | From |
|---|---|---|---|---|
| `config.py` | configs | `load_config(path)`; checks 1 and 2 of section 6, including that model, cost, procedure and metrics fit together (section 8.2); proposed immutable `Config` with `set(path, value)` and `table()` (question 6) | a typo in a notebook `set` fails in that cell; checks 1 and 2 open no store and build no model | precursors' `settings_table` idea |
| `runner.py` | one run | `run(cfg)`: section 6, steps 3 to 8; builds the `DataModule` and the `TrainerModule` and passes the DataModule's loaders to `train_model` | every failure in steps 1 to 4 happens before the logger starts; a failure after it closes the record as failed | the experiments' run scripts (not read here) |
| `tuner.py` | searches | Optuna studies over search spaces of dotted config paths; each trial is a run, one independent trial per GPU or node, long output in log files | each trial's record names its settings and its Optuna trial | jrt tune yamls |
| `records.py` | the run record | section 11 | a crashed run's record ends with status `failed` and the error; no environment variable is recorded | `trainer.py` manifest |
| `loggers/` | logger backends | `wandb`, `tensorboard`, `null`, each implementing `ml/procedures/logger.Logger` | the null and wandb loggers write the same files to the run folder | `training/logger.py` |
| `figures.py` | figures during training | a trainer callback (`on_validation_epoch_end`) built from `monitor.figures` in the config: for each, a preset, the items, how often (no defaults); draws with the current model and logs through the logger, with the tier footer | a tier-1 run logs each named figure at its interval, with "not for conclusions" | new |

### 4.9 `experiments/<group>/<experiment>/` (layer 4)

**Recommended** — Group related experiments and give each study its own
folder. The template suggests the following contents.

- `configs/`: the dataset specification (dataset, reading, splits, normalisation), the algorithm
  (model, cost, procedure), the evaluation (metrics), figures to watch during training
  (`monitor`), the `tier`.
- `notebooks/`: exploration, and the figures that evaluate a trained model, drawn from its
  predictions with `plotting/`.
- `README.md`, one section per experiment (commandment 9): **goal**, **hypothesis**, **method**
  (the configs, and the one variable that differs from the run it is compared with),
  **results** (a table, figures for distributions and comparisons, the tier), **analysis**,
  **next steps**. Failed experiments are written up the same way.

**Required** — Components selected by configuration follow the registry
contract and applicable module allowlist (section 10). Shared library code
must remain independent of individual studies.

**Optional** — Researchers decide when an implementation is general enough
to share. See the [custom loss example](../CONTRIBUTING.md#extend-the-template).

### 4.10 `tests/`

Use `python -m pytest --layer 0 -rs` for the foundations. Each
layer run collects only the selected level's tests. Place a test spanning
several layers with the highest layer it exercises. Keep optional imports
local to that layer so the base suite stays runnable on its own. The
[contributor guide](../CONTRIBUTING.md#test-one-layer-at-a-time) explains
how to add tests to the layer map.

- `test_layers.py` checks package directions, cycles and the independence of
  declared leaves. Run `python tests/architecture.py` to see a topological
  order and depths. Add JAX checks as the relevant modules land.
- Planned application registry checks supply explicit fixtures for required arguments,
  use defaults for optional settings and verify metadata against each registry's schema.
- One folder per package, holding the tests named in section 4. Tier-1 tests use synthetic data
  and run on Windows and Linux. They show that the code runs and computes what it states; they
  never validate a design or evaluation choice (commandment 7: never conclude from tiers 1 and 2).

---

## 5. Contracts between packages

These are the only objects that cross package lines. Changing one is a design change; changing
anything else is local.

| Contract | Made by | Used by | What it is |
|---|---|---|---|
| `Model` | `datamodel/` | catalogue, config checks and callers handling datasets | frozen description with optional physical mapping, usable before data access |
| `Loaded` | `datamodel/` | callers handling values | the model paired with open data, accessed by logical name |
| `Store` | `data/stores/` | `data/items/`, `data/fitted/` | model, layout, `read(key)`, fingerprint |
| sample | `data/items/` | `data/views/`, `data/transforms/` | Named values selected for one [learning example](#73-source-items-and-learning-samples), possibly from several source items |
| batch | `data/module.py` (through `pipeline.py`) | `ml/procedures/`, through `run/` | `{X, y, meta}`, by role; padded with a mask when ragged |
| build arguments | `DataModule.shapes()`, passed on by `run/` | `ml/models/` | input shape and output shape (channels, grid size, number of classes or output channels), grid edges, a `Box` |
| `Box` | `DataModule.box()` (from `virtual_points.py`) | `ml/costs/residuals.py`, through `run/` | names, bounds, periods, units, measure |
| loaders | `DataModule.train_dataloader()` and its siblings | `TrainerModule.train_model`, through `run/` | Grain iterators of batches; the trainer receives loaders, never the DataModule |
| algorithm | `run/runner.py`, from the config | `ml/procedures/` | a `TrainerModule` built from the configured model, cost and optimiser (or a closed-form procedure), trained with `train_model(train, val, test)` |
| fitted result | `data/fitted/` | `data/transforms/`, `run/records.py` | numbers, the train split's fingerprint, availability |
| predictions | `ml/evaluation/evaluate.py` | `plotting/`, in notebooks | a `Loaded` with `y`, `y_hat` (derived from `y`) and `meta` |
| figure input | any caller | `plotting/` | a `Loaded` (units, labels and colours from its specs) or plain arrays (those supplied by the caller) |
| `Logger` | defined in `ml/procedures/logger.py` | implemented in `run/loggers/` | metrics, hyperparameters, artifacts, final status |
| registry entry | each registry | `run/config.py`, `tests/` | a thing, its options (from its signature), its metadata |
| `Config` | `run/config.py` | `run/` | names and settings. Representation remains open (question 6). |

---

## 6. One run, end to end

**Decided** (2026-12-11). Check every constraint available from the
configuration and catalogue before building components. Checking
declarations builds nothing. **Decided** (2026-12-11): configs can be read and changed from Jupyter.

```
config.yaml
   │
   ├─ 1. check the config: shape, every key, registry options        builds nothing
   ├─ 2. check it against the data models and itself: variables       builds nothing;
   │     exist, units compatible, inputs available at t, the item      model YAMLs and
   │     kind fits the source, the view's output model checks; model,  registry metadata
   │     cost, procedure and metrics fit together (8.2)                only
   ├─ 3. build data: DataModule.setup("fit"): open stores, check       reads data
   │     fingerprints, build splits, fit statistics on train, build
   │     the pipelines and the Box
   ├─ 4. build the TrainerModule: the model from dm.shapes(), the       initialises
   │     optimiser and the cost from the config
   ├─ 5. start the logger; write the run record (section 11)
   ├─ 6. train_model: fit on train, monitor on validation, reserve test for evaluation
   ├─ 7. evaluate: predictions over each split, as a Loaded
   ├─ 8. log the metrics; keep the predictions for notebooks (section 9)
   └─    close the record: finished, failed (with the error) or stopped
```

Step 2 can inspect [declared attribute shapes](#attribute-axes) and
reject a reading that needs a missing axis. Step 3 checks actual shapes,
layout and any category counts that require observations. Complete
these checks before starting the logger.
Record failures before the logger starts in the study's failed-run log. A later
failure closes the run record as failed. The notebook sketch uses the immutable
configuration proposal (question 6).

```python
cfg = load_config("experiments/<group>/<experiment>/configs/fit.yaml")   # steps 1 and 2
cfg = cfg.set("algorithm.procedure.optimiser.weight_decay", 1e-4)   # a new config, checked now
cfg.table()                                                # each setting and its source
result = run(cfg)                                          # steps 3 to 8; config saved as YAML
```

In the notebook, the settings table shows what the researcher changed. The catalogue
table shows what that change means for the dataset. For example, moving the decision
time from `month` to `month+1M` makes monthly totals available once calendar support lands (guide §3.1). Recompute the preview
from the current settings and the same model. These steps leave the data unopened.

Inside `run(cfg)`, the data side and the ML side meet only here (sketch):

```python
dm = DataModule(cfg.data)                 # data/: names only, nothing read
dm.setup("fit")                           # stores, splits, fitted statistics, pipelines, Box
trainer = TrainerModule(cfg.algorithm, shapes=dm.shapes(), box=dm.box())   # ml/
trainer.train_model(dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader())
```

---

## 7. The data side: the dataset specification

**Decided** (the user, 2026-12-15): the `DataModule` is the interface and orchestrator for the
data, in the style of Lightning's. Nothing outside `data/` calls a store, a view or a split: `run/`
builds a DataModule from the data config, calls `setup`, and hands its loaders, shapes and `Box`
to the trainer. Inside, the DataModule composes the leaves of 4.6 in the order the sections below
describe. Three points are settled:

- **The trainer receives loaders, not the DataModule.** Lightning's usual `trainer.fit(model, dm)`
  would link `ml/` to `data/` side to side; `run/` passing loaders keeps the layers, and the UvA
  `train_model` already takes loaders.
- **The config check reads data models only.** A DataModule's `__init__` stores names; the data
  model's restrictions (variables, units, availability, topologies, views) are what steps 1 and 2
  of section 6 check, so no data is read before `setup`.
- **Statistics are fitted in `setup`, Lightning's default** (for now; the user will revisit once
  more familiar with the trade-offs). In a run over several processes, `setup` runs on each, so
  each fits the same statistics from the same train split.

### 7.1 Stores

**Decided** (2026-12-11): jrt prescribes no physical layout. File format, chunking, encoding
and compression are chosen by whoever builds a dataset. A store must:

| A store must | Why |
|---|---|
| give back its data model | one pair, always (guide rule 1) |
| report the format and layout, using the physical mapping in the model document when supplied | readers locate the same variables as a notebook using the open data directly |
| read the variables of one item from its key | what `data/items/` calls |
| identify itself by a fingerprint covering the source, version, file hashes, physical mapping, step and inputs | the data's identity for provenance, run records and reuse |

The model fingerprint covers the scientific description (guide §3.2). Repacking a field
from NetCDF into NPZ or rechunking it preserves that fingerprint when the description
is unchanged. A run records both fingerprints. A store runs a full `check()` when it
is built, and readers report when they check a sample on load.

In a notebook the researcher may open the source directly, for example with NumPy for
NPZ, xarray for NetCDF or Zarr, or Zarr itself. `Loaded` uses the same logical names in
each case. The data pipeline uses stores for opening sources and reading items.

Whole-array work (an SVD, statistics) reads the same store with dask; item reads do not use
dask (it would start a thread pool in every Grain worker).

### 7.2 Views

**Decided 2026-12-15.** A View arranges existing values. The experiment
chooses how a model sees them. Moving or merging axes and appending
available coordinates preserve measurements. Interpolation, a Fourier
transform or deriving time relative to cyclone genesis changes values
and needs its own operation, specification and provenance. A relative
time depends on both timestamps, including their availability.

A reader resolves stored positions before the View chooses channel order.
Swapping two stored indices and updating the mapping must leave configured
channels unchanged. A lossless View records how to recover the source
layout. For example, the inverse of flattening needs axis names and order
as well as lengths. Retain units, support and any prior normalisation.
An image of cell means still contains cell means when presented as points.

**Proposed implementation.** Use `datamodel/ops/reshape.py` to share
transpose, stack and flatten. Check the declared form, required axes and
structures before reading data. A View can then expose a derived model
and apply its arrangement to each selected sample. Cache expensive
results only when the dataset author chooses to. The entries below are
examples for review.

| Reading | What is already selected | Arrangement and consequence |
|---|---|---|
| Image | One image or frame with a spatial grid | Keep height, width and channels for a CNN. The grid declaration determines periodicity. |
| Flatten | One fixed-shape image | Put all values in one row for an MLP or SVD. The vector alone hides neighbourhoods. |
| Points | Pixels and two chosen coordinates per pixel | Put positions beside values for an implicit model. Querying between observations needs an explicit modelling or reconstruction choice. |
| Patches | One image and patch extents that divide it | Split the spatial axes into patch indices and within-patch positions for attention. |
| Frames | A window of frames | Preserve time, height, width and channel axes for a video model. |
| Tokenise | The same window | Flatten each frame separately for attention across time. |
| Channels | Compatible stored or derived attributes | Gather them in experiment order. Scaling each quantity remains a separate choice. |

The [guide example](datamodel-guide.md#61-views) gives concrete shapes.
Building graph edges from a neighbourhood rule creates a relationship.
Where to generate those edges remains question 16.

### 7.3 Source items and learning samples

A source item belongs to an item set. The experiment selects or combines
items into a learning sample. The [vocabulary](datamodel-guide.md#vocabulary)
uses these names to keep the two levels visible even where the planned
`ITEMS` registry calls a sample kind an item.

```text
source items             one selected sample          possible View
images and labels   ->   one image and its label  ->   flat vector + label
video frames        ->   eight chosen frames      ->   eight tokens
station readings    ->   observations for a fix   ->   positions and values
```

Choosing which eight frames belong together determines which observations
the model receives. A View applied to one frame cannot supply the other
seven. Similarly, selecting one patch and rearranging every pixel into
patches are different requests. These examples distinguish the decisions
without fixing an implementation for windows and patches.

| Reading | What identifies a sample | What can vary |
|---|---|---|
| Table row | Row key | Attribute values |
| Ordered group or window | Group and, for a window, start | Group length |
| Grid frame or patch | Time and any patch origin | Selected region |
| Object-following frames | Track and time | Window and position |
| Point cloud | Observation group | Number of points |
| Graph or subgraph | Graph identifier and any chosen node | Node and edge counts |

A supervised sample with one target needs an explicit correspondence.
For example, several weekly observations can form one sample with a
monthly target. The researcher supplies the week-to-month grouping
and how to handle a week across a boundary. Keeping the sequence and
computing its mean give different inputs. Equal array lengths alone
cannot establish a pairing.

The sample reader declares which structures it uses and whether sample
lengths vary. Check compatibility before opening the store where the
catalogue permits it. Grain receives the resulting examples. A configured
padding length and mask concern a batch. They cannot establish the
original shape of a variable-length observation (question 24).

### 7.4 The pipeline (Grain)

**Decided** (2026-12-11): loaders are built on Grain. Grain 0.2.19 names, checked against its
documentation on 2026-12-11:

```
item source ───► MapDataset ──to_iter_dataset()──► IterDataset ──iter()──► DatasetIterator
(__len__,        random access: ds[i], len(ds),     a stream: batch,        a position:
 __getitem__)    shuffle, map, random_map, seed,    prefetch, mp_prefetch   get_state, set_state
                 repeat, slice                      (worker processes)      (saved with checkpoints)
```

```python
# sketch (jrt/data/pipeline.py)
kind = ITEMS.get(cfg.item)                                   # checked against the topologies
ds = grain.MapDataset.source(ItemSource(store, kind.index(loaded, split), kind.read))
ds = ds.map(view)                                            # deterministic
ds = ds.map(normalise)                                       # statistics fitted on train
ds = ds.random_map(augment_or_subsample)                     # seeded np.random.Generator
ds = ds.map(to_batch_item)                                   # {X, y, meta} by role; pad to pad_to
if train:
    ds = ds.seed(seed).shuffle().repeat(n_epochs)
ds = ds.to_iter_dataset().batch(batch_size, drop_remainder=train)
ds = ds.mp_prefetch(grain.MultiprocessingOptions(num_workers=n))
```

- **Views and transforms are `.map` steps**; anything random is a `.random_map`.
- **Fixed structure stays out of the batch.** A fixed grid's edges are built once from the
  topology and passed to the model as a build argument. Only structure that changes per item
  rides in the batch, padded with a mask.
- **Select by index, not by `.filter`** (it leaves holes; lengths and checkpoint positions break).
- **Ragged items are padded to `pad_to`** from the config, with a mask, so jit compiles once.
- **Channels last.** Items are (H, W, C).
- **Mixing datasets** must state its weights in the config.
- **One seed:** `ds.seed(seed)` once; the same seed initialises the model. The iterator's state is
  saved beside each checkpoint, so a resumed run continues the same order.
- `arrays(split)` runs the same `MapDataset` unshuffled and collects it, so closed-form fits and
  whole-array work see exactly the transforms the trainer sees.

### 7.5 Splits and fitted statistics

- **Groups:** a group holdout keeps groups whole. For a time holdout specify how groups spanning the boundary are handled.
- **Time:** **Proposed:** the minimum gap is derived from the footprints of the chosen inputs and
  labels; a smaller gap is refused.
- **Event-anchored labels near a time boundary (Open 3):** the split builder finds the items whose
  label's event falls in another split and reports how many.
- **Fitted results** depend on the last required training observation and
  completion of the fit. The planned check compares this cutoff to the
  decision point. A gap or a group assignment alone cannot establish timing.
- **SVD outputs** (**Decided** 2026-12-15): modes are a dataset keyed by `mode`; reprojected to
  fields they carry each channel's unit, signed as anomalies. Scores are a dataset keyed by
  `(item, mode)` and leave `data/` as plain features.
- **The statistics pass:** one pass over the train `MapDataset` with normalisation off. A declared
  `data_range` needs no pass. Subsampling it is Open 4.

### 7.6 Virtual points

**Decided** (2026-12-15): `data/` describes the domain, the cost draws the points, and the
bounds and the sampling measure come from the config, with no default.

```
Field.domain + config (bounds, measure) ──data/virtual_points.box()──► Box ──run/──► cost
                                                                                     │
                     maths/sampling/domain.draw(step_key, box, n) ◄──────────────────┘ each step
                     or a host-drawn LHS set, once per epoch
```

- Uniform draws run on the device inside the jitted step, keyed by the step, so resume is exact.
- LHS calls scipy on the host and cannot run under jit: it is drawn once per epoch outside the step.
- Your MCMC and Langevin samplers are further ways of drawing points; how they enter is open
  question 12.
- What the `Box` fixes in `spatial.py`: one output convention (an `(n, d)` array in the Box's
  order and units, replacing `(lons, lats)` in degrees against `(lat, lon)` in radians); boxes
  across the antimeridian (not handled today); area-uniform LHS (the latitude column mapped
  through arcsin after the draw keeps the strata); any number of axes.

### 7.7 Where it runs

**Decided** (2026-12-11): experiments run on a Linux server; the Windows PC is for testing.

- Linux: check that Grain's worker processes read the store in parallel at the expected speed.
- Windows (to check, section 15): whether `mp_prefetch` works under spawn; if not, tests there run without
  worker processes.
- Both (to check, section 15): whether string ids in `meta` survive `batch()`.

---

## 8. The ML side: the algorithm in four parts

**Decided** (2026-12-15). Goodfellow, Bengio and Courville (*Deep Learning*, MIT Press, 2016,
section 5.10, "Building a Machine Learning Algorithm") describe nearly every learning algorithm
as four parts: a dataset specification, a cost function, an optimisation procedure and a model.
jrt gives each part its own home and registry, and a config picks one of each. Metrics are not a
part: they judge the result (principle 9).

| Part | Home | Registry | Regularisation that lives there |
|---|---|---|---|
| dataset specification | the data model (describes) + `data/` (reading, split, transforms; chosen by the config) | `DATASETS`, `ITEMS`, `VIEWS` | augmentation |
| cost | `ml/costs/` | `LOSSES`, `PENALTIES` | weight decay and other penalties |
| optimisation procedure | `ml/procedures/` | `PROCEDURES`, `OPTIMISERS`, `SCHEDULES` | early stopping |
| model | `ml/models/` | `MODELS` | dropout, architecture constraints |
| (evaluation, outside the algorithm) | `ml/evaluation/` | `METRICS` | |

### 8.1 An algorithm config follows the recipe

```yaml
# experiments/<group>/<experiment>/configs/fit.yaml (names and options are placeholders)
tier: 1                                   # 1 runs, 2 small real subset, 3 reported
data:                                     # dataset specification
  dataset: <DATASETS entry>
  reading: {item: <ITEMS entry>, view: <VIEWS entry>, inputs: [...], labels: [...]}
  split: {...}
  transforms: {normalise: {...}}
algorithm:
  model:     {_target_: <MODELS entry>, ...}
  cost:      {loss: {_target_: <LOSSES entry>}, penalties: [...]}
  procedure: {_target_: trainer, optimiser: {...}, schedule: {...}, early_stopping: {...}}
evaluation:                               # judges the algorithm; not part of it
  metrics: [<METRICS entries>]
monitor:                                  # figures during training; none drawn after the run
  figures: [{preset: <presets entry>, items: [...], every: <epochs>}]
```

Ridge regression in this shape: model `linear`, cost `squared` with an `l2` penalty, procedure
`least_squares` (closed form) or `trainer` (iterative). An SVD: model a linear subspace, cost the reconstruction error,
procedure the fit in `data/fitted/svd.py` (it is a fitted statistic of the dataset as well as an
algorithm). A network: model an `architectures` entry, the cost its loss and penalties, procedure
`trainer`.

**Decided** (the user, 2026-12-16): numerical precision depends on the experiment, so each
config chooses it; there is no global policy. JAX's defaults are 32-bit (`float32`, and
`complex64`, whose two parts are float32); 64-bit types (`float64`, `complex128`) need
`jax_enable_x64` and are used when an experiment needs them. The run record keeps the choice.

### 8.2 The parts declare what they need

Each registry entry carries metadata, checked at registration, so `run/config.py` can check at
step 2 that the four fit together, without building anything:

| Part | Declares | A check it allows |
|---|---|---|
| model | its input and output shapes (regression, or classes from the label's resolved categories), linear or not, the build arguments it takes, the unit each encoding expects | a classification loss with a regression output is refused; an encoder expecting radians gets a position the units can convert |
| cost | what it needs: the label's `value_type`, a mask, a `Box`; whether it is differentiable | a residual cost without a `Box` is refused |
| procedure | what it requires of the model and cost | `least_squares` with a non-linear model or a non-squared cost is refused; `trainer` with a non-differentiable cost is refused |
| metric | what it needs (precursors' `needs`) | AUC on a quantitative label is refused |

### 8.3 Fitting and using

A procedure fits; using a fitted model (predicting with it, or drawing from it) belongs to the
model. Fitting and using stay apart, so a procedure never doubles as an inference routine.

Procedures come in two kinds (**Decided** 2026-12-15). A **closed-form** procedure computes the
solution directly from a formula, here in one pass over the data: least squares and ridge solve
(XᵀX + λI)w = Xᵀy from sums. An **iterative** procedure starts from initial parameters and
updates them repeatedly until a stopping rule (a number of epochs, early stopping): the trainer,
with its optimisers and checkpoints. The two agree on ridge, which is the trainer's known-answer
test.

### 8.4 Models

`models/core/` never reads specs; `models/nets/` uses only `core/`; `models/architectures/` builds
full models and is the only place a factory takes build arguments. Fix the latent bugs of
section 14 (issues 1, 2, 3, 12, 14) before anything is built on them.

**Encodings are modelling choices** (**Decided** 2026-12-15). How a position is presented to a
model (raw, scaled, as multi-frequency Fourier features, as a spherical encoding) changes the
function family the model can learn, so it is chosen in the config like any other part of the
model, and nothing applies one by default. Each encoding declares the unit it expects, so the
configuration check can convert a position or refuse it.

**Cyclic variables get their own treatment** (**Decided** 2026-12-15). A variable that wraps (day
of year, hour of day, longitude, a season) does not go through the processing of ordinary
variables. How it is encoded, reduced or normalised has its own considerations and is specified
in the config, per variable. The data model only says that it wraps (`period`); an operation or
transform refuses a periodic variable whose treatment the config does not name. How that
treatment is structured is open question 9; the user has the set of candidate encodings in mind.

### 8.5 Procedures

**Decided** (2026-12-11, restated by the user 2026-12-15): the gradient procedure keeps the
Lightning-style trainer of the UvA notebooks, revamped: a `TrainerModule` as in Guide 4 ("Research
Projects with JAX"), which builds a simpler version of a PyTorch Lightning trainer. The four-part
recipe fills it rather than replacing it: the configured model goes to `init_model`, the
configured optimiser and schedule to `init_optimizer`, and the configured cost to the default
`create_functions`, which returns the train and eval steps. An experiment that needs a different
step subclasses `TrainerModule` and overrides `create_functions` (or `run_model_init`, or a
callback), registered as an entry in an allowlisted module. Its partner on the data side is the
`DataModule` (section 7); `run/` passes the DataModule's loaders to `train_model`. UvA's
`eval_model` averages batch values weighted by batch size, which is issue 6; how that changes
waits on open question 8.

Keep: buffer donation; cost stacks with model terms; step callbacks; the profiler hook; best and
latest checkpoints; the run manifest.

Fix while rewriting: resume no longer returns the latest state as best (issue 7); no host sync
every step (issue 10); checkpoints written before the old one is removed (issue 11);
`hparams.json` merges every call (issue 13); the data iterator's state saved with each
checkpoint; checkpoints serialised without pickle.

**Decided** (2026-12-15): algorithms that JAX handles well are written in JAX and use the same
pipeline and procedures. One `Linear` model covers least squares, ridge, logistic regression and
a linear SVM through the cost alone. Algorithms outside JAX (XGBoost and the like) are Deferred:
they bundle model, cost and procedure in one object and read data their own way, so how they fit
the recipe is left for later. (XGBoost can read batches from a user iterator, `xgboost.DataIter`,
should that loader be written.)

### 8.6 Evaluation

| Kind | Examples | Whole-set value |
|---|---|---|
| a mean over samples | MSE, accuracy, unweighted cross-entropy | average batch values by batch size: exact |
| a ratio of totals | precision, recall, F1, weighted losses | keep the totals, divide at the end: exact |
| needs every score at once | ROC AUC, average precision, ECE | collect all predictions, compute once |

Averaging batch values fails for the second kind: precision 1/1 in one batch and 1/3 in another
average to 0.67; the true value is 2/4 = 0.5.

**Open** (the user, 2026-12-15: it depends; more thought needed): how each metric's whole-split
value is computed. Which of the three rows fits depends at least on the metric's kind, on how
large and dense the predictions are, and on whether the value is needed during fitting (early
stopping, patience) or only at the end.

**Open** (the user, 2026-12-15): how metrics are organised. Naming each metric and linking it to
specific tasks grows with every metric that serves several tasks, so that part needs rethinking.
Open question 8 lays out the directions.

**Decided** (2026-12-11): precursors' metrics move to jrt, with their aliases inside the registry.
Every metric figure shows two bounds (commandment 8): the metric's no-skill `baseline` and its
best value (from `range` and `better`).

**Decided** (2026-12-15): `evaluate` returns the predictions as a `Loaded` whose `y_hat` specs
derive from the labels' (`derived_from: [y]`), so notebooks use the same operations
and frame as any other dataset.

### 8.7 Reproduction before new experiments

**Decided** (2026-12-15, commandments 6 and 7): before any new experiment, one existing
cyclone_jax config is run on jrt v3. The differences from the old run are listed in that
experiment's README and limited to the fixes of section 14; a result that differs is traced to
one of them before anything else is concluded. Tier 2 first, then tier 3.

---

## 9. Plotting

```
Loaded ──prepare (ops)──► Loaded ──frame──► cells ──marks──► artists
                                              │
                                           camera: how each cell's axes see it
```

- **prepare:** a list of named operations from `datamodel/ops`. The frame selects each cell's
  subset first; panel-level operations then run on that subset.

  ```yaml
  prepare: [{op: reduce, how: mean, over: time}]           # figure level
  panels:
    - {draw: field_map, x: lon, y: lat, encode: {fill: q},
       prepare: [{op: convert, var: q, unit: g kg-1}]}      # panel level
  ```

- **frame:** layout, subsets, derived rows, shared scales, letters, headers, legend, hindsight
  daggers, footer notes, provenance (`facet_grid`, as built). **Decided** (2026-12-15): a figure
  accepts either a dataset or plain arrays. With a dataset, units, labels and colours come from
  its specs; with plain arrays they come from the caller, and nothing is filled in automatically.
- **marks:** `draw(ax, cell)`; any matplotlib.
- **camera:** a map projection for map cells (cartopy), or pitch, yaw and roll for 3D cells. The
  camera never changes the data.

**Decided** (the user, 2026-12-15): no figures are drawn automatically after a run. Plotting is
for evaluating the results of a trained model, so those figures are made afterwards, in
notebooks, from the predictions `evaluate` returns, with the presets. `run/reporters/` is dropped.
Whether a run saves its predictions or a notebook recomputes them from the best checkpoint is
open question 14.

An image set, a slice through a volume or a video segment can all help
inspect a test result. The experiment chooses the examples. An automatic
post-training gallery would require revisiting the notebook decision.

Figures during training are the exception: some are worth watching while a model trains,
typically one fixed set of reconstructions logged at intervals, for image generation. The config
names them (`monitor.figures`: a preset, the items, how often), with no defaults; the names
`monitor` and `every` are placeholders. `run/figures.py` turns them into a trainer callback
(`on_validation_epoch_end`) that draws them with the current model and logs each through the
logger. `ml/` never imports `plotting/`: the callback is built in `run/`, the one layer that sees
both, and handed to the trainer.

Every figure from a tier 1 or tier 2 run carries "tier N: not for conclusions" in its footer
(commandment 7): training figures take the tier from the run; notebook figures from the
predictions' provenance, where `evaluate` writes the run's tier (Proposed). A metric figure,
wherever it is drawn, shows the metric's no-skill baseline and best value from its registry entry
(commandment 8). The class contrast and the truth-against-prediction figure are the same preset:
two subsets and their difference, whose spec (delta unit, diverging around 0) is derived by
`ops/arith.difference`.

---

## 10. Registry and configs

The registry stores the declarations for models, data and functions. It checks each entry
at registration and uses the same signature for configuration validation and discovery.

| Feature | Why |
|---|---|
| Strict options: unknown -> error with the valid list and the closest match; missing required -> error naming them; every problem at once | a typo must never become a silent default |
| Registered functions and classes must expose an inspectable signature without `**kwargs`. Pass backend settings in a named mapping. | JRT can catch misspelled options while the backend handles its own settings. |
| A metadata schema per registry, checked at registration (with `utils/schema.py`) | a metric's `needs`, a cost's needs, a procedure's requirements, an item kind's `topologies`, a view's input and output |
| A contract per registry: the parameters every entry must take | stops entries drifting from their callers |
| Aliases inside the registry, collisions checked | no second home beside it |
| The factory's signature is the config schema | deletes hand-synced key sets |
| `register()` requires a new name. Only `replace()` can update an existing entry. | Rerunning a notebook cell cannot silently change the implementation of an experiment. |
| The registry imports the modules that fill it on first lookup, from an allowlist only (jrt's packages and `experiments/`) | a config file must not decide what code runs (engineering principle 9) |
| Planned documentation and tests generated from application registries | detect stale names and option lists |
| An entry's module, name, options and the jrt commit go into the run record | "which `mlp` was this?" has one answer |

### Registry and schema invariants

**Decided 2026-12-18.** Apply the same name check at registration and
selection so a stored name can always serve as a selector. Reject empty,
whitespace-only and non-string names and aliases. Preserve the spelling
of accepted names.

Function registries reserve the leading positional parameters for runtime
inputs in contract order. A name-only check permitted swapped arguments
and options that occupied an input position. Factory contracts continue to
check names because their configurable options are passed by keyword.

A nested write can claim a name after the outer registration has checked it.
Block same-registry writes while collecting caller-supplied iterables, inspecting
signatures and validating metadata. Other registries remain independent.
Perform pending discovery for replacement before preparing the candidate.
See the [registry tests](../tests/utils/test_registry.py).

Direct edits to `Schema.rules` could bypass the conversion of bare types
to fields. Each schema exposes a read-only snapshot of its rule bindings.
Fields store the sequence of permitted choices as a tuple. To vary a rule,
[construct another schema](guides/schema.md#extend-a-schema). See the
[schema tests](../tests/utils/test_schema.py).

### Registry selection

**Decided 2026-12-17.** A configuration selects a registered entry using
`_target_`. Its value is a registry name or alias. Only registry code chooses
which modules to import. An option such as `name: ERA5` reaches the selected
constructor. The previous use of `name` for both purposes could overwrite a
nested selection when a constructor supplied a default name.

`resolve()` returns the root options without the selector. It keeps the canonical
`_target_` in each declared component so `build()` can find the child. Ordinary
mappings pass through untouched. See the [dataset example](guides/registry.md#give-a-dataset-its-own-name).

### Notebook experiments and explicit replacement

**Decided 2026-12-17.** Give each variant a distinct name while comparing losses.
Registering an occupied name or alias raises an error suggesting a new name or an
explicit replacement, even when the module and qualified name match.

```python
losses.register("physics_v1", original_loss, aliases=("baseline",))
losses.register("physics_v2", experimental_loss)
losses.replace("physics_v1", corrected_loss, description="Corrected weighting")
```

Replacement accepts a canonical name or alias and preserves the canonical name.
It inherits omitted fields. Supplying `description`, `metadata`, `components` or
`aliases` replaces that entire field. An empty string, mapping or tuple clears
the corresponding field if validation permits it. The registry checks the caller,
signature, component links, metadata and name collisions before swapping the entry.
One callable still belongs to one entry per registry. Previously built objects
and bound functions keep their original bindings. Build again to use the update.

### Backend options

**Decided 2026-12-17.** Each registered wrapper names the options JRT owns. If users
need to supply additional backend settings, the wrapper declares a mapping parameter
for them. For example, a dataset wrapper can declare `path` and `backend_options`.

```yaml
_target_: netcdf
path: era5.nc
backend_options:
  chunks:
    time: 24
  decode_times: false
```

The registry checks the outer option names and keeps the mapping in the resolved config.
A misplaced outer `chunks` or misspelled `backend_optinos` is an error. The wrapper calls
`backend(path, **backend_options)`, and the backend interprets the nested keys.
The same convention works for a plot wrapper with `plot_options`. These parameter names
are examples. The registry gives them no special meaning.

### Registries and configuration

- **dataset specification:** `DATASETS` (filled from a folder of model YAMLs: a catalogue),
  `STORES`, `ITEMS`, `VIEWS`, `TRANSFORMS`, `FITTED`, `SPLITS`;
- **algorithm:** `MODELS` (and the layer registries of `models/core/`), `LOSSES`, `PENALTIES`,
  `PROCEDURES`, `OPTIMISERS`, `SCHEDULES`;
- **evaluation and figures:** `METRICS`, `OPS`, drawers, presets.

The current `utils/registry.py` supports two kinds of registry. In a `factory` registry,
`build` calls the entry with its options; in a `function` registry (metrics, losses), `build`
binds the options and leaves the contract parameters (`y`, `score`) for the caller. The
allowlist is checked against the module that calls `register`, so a library function
(`optax.adam`) can be registered from an allowlisted jrt module.

Only `_target_` selects an entry in a configuration passed directly to
`Registry`. The proposed `op`, `preset` and `draw` examples are domain
sketches. Their translation to registry calls is still open.

**Proposed:** configs are immutable objects edited by `set` (Open 6), and the run folder always
gets the resolved config as YAML, so a notebook edit is recorded with the run it produced.

---

## 11. Run records

**Decided** (2026-12-11): the model's and the data's information are saved with every run, so a
run can be understood and repeated from wandb alone. Recorded at step 5 of section 6, through the
logger's interface, so the null and TensorBoard loggers write the same files to the run folder.

| Record | Contents | As |
|---|---|---|
| the resolved config | every setting after notebook edits and overrides, including `tier` | run config and a YAML artifact |
| each dataset | name, data model (full YAML), the model's fingerprint, the store's fingerprint | short fields; the model YAML as an artifact |
| the reading | item kind, view and its settings, inputs and labels with their effective `available` | config fields |
| the split | items and groups per split, a fingerprint of each index | config fields; the index as an artifact |
| fitted results | method per variable, declared ranges used, fitted numbers with the split they came from | config fields and an artifact |
| the algorithm | model, cost and procedure: registry entries (module and name), options, parameter count | config fields |
| training figures | each figure logged during training, with its step and provenance | artifacts |
| the environment | the jrt commit; versions of the pinned dependencies; the backend. Never environment variables (they can hold keys) | config fields |
| the outcome | status (`finished`, `failed`, `stopped`) and, for a failure, the error | config fields, written when the run ends |

---

## 12. Repository plan

The rebuild starts on `v3-layer0` at `28b805d` in this repository (2026-12-17).
The earlier plan named `jrt_version_2_drafting`. The porting notes below also refer to
`jrt-cyclone-v1`, which contains the `cyclone_jax` experiment needed for reproduction.

### Where today's code goes

| Today | v3 |
|---|---|
| precursors `datamodel.py` | `datamodel/` (the leaves of 4.4) |
| `facet_grid.py` | `plotting/frame.py`; `select` to `datamodel/ops/select.py`; unit helpers to `datamodel/units.py` |
| `class_term_grid_spec.py` | `plotting/presets/contrast_grid.py`, `plotting/scales.py`, `plotting/marks/field_map.py`; `difference_spec`, `spec_in_unit` to `datamodel/ops/arith.py` |
| precursors `models/decompose.py` | `data/fitted/svd.py`; its small math to `maths/linalg.py`; `reconstructions` to `datamodel/ops/reconstruct.py` |
| precursors metrics, `utils/schema.py`, `utils/parallel.py` | `ml/evaluation/metrics.py`, `utils/schema.py`, `utils/parallel.py` (deferred) |
| jrt `core/` | `ml/models/core/`, `ml/models/nets/` |
| jrt `training/` (trainer, losses, model terms) | `ml/procedures/iterative/trainer.py` (`TrainerModule`), `ml/costs/losses.py`, `ml/costs/penalties.py` |
| jrt `training/logger.py` | `ml/procedures/logger.py` (protocol), `run/loggers/` (backends) |
| jrt `training/prefetch.py` | removed: Grain replaces it |
| jrt `utils/registry.py` | `utils/registry.py`, rewritten |
| jrt `utils/geoscience/` | `geoscience/` |
| jrt `utils/jax_core/` | `ml/jax_core/` |
| jrt `utils/sampling/spatial.py` | `maths/sampling/box.py`, `maths/sampling/domain.py` |
| your MCMC and Langevin code | `maths/sampling/mcmc.py`, `maths/sampling/langevin.py` |
| jrt `utils/normalise.py` (`StatsAccumulator`) | math to `maths/stats.py`; the fit to `data/fitted/stats.py`; methods to `data/transforms/` |
| jrt `utils/plotting/` (`fields.py`, `geo.py`, `_style.py`) | `plotting/marks/`, `plotting/camera.py`, `plotting/scales.py` |
| jrt `datasets/` (`splitting.py`, `class_weights.py`) | `data/splits.py`, `data/fitted/class_weights.py`; the DataModule reworked into `data/module.py`; NpzDataset and ArrayLoader removed (Grain replaces them) |
| `experiments/cyclone_jax`, `tc_perceiver_io` | kept in the tag; their store, `variables.py`, `inputs.py`, `normalise.py` are superseded by `data/`; one config reproduced first (8.7) |

### Migrating names from the original design

Use this table when adapting older examples. The first row records a
planned change to the current rebuild. Keep working examples on the
available API until that change lands.
The [variable guide](datamodel-guide.md#4-describing-one-variable-ten-questions)
uses the names accepted by [`Spec`](../src/jrt/datamodel/spec.py).

| Original spelling | Replacement | What to change |
|---|---|---|
| `Grid(items, dims=...)`, `grid.dims` | `Grid(items, axes=...)`, `grid.axes` (planned) | Today use `dims`. When the rename lands, update constructor calls and attribute reads together. The new name keeps the grid's logical axis order. Draft YAML already uses `axes`. |
| `Table(..., key="position")` | `Table(..., key="index")` | Omit `key` or use `"index"` for the implicit row index. Update comparisons with `table.key`. Explicit column keys such as `("position",)` and spatial positions are unchanged. |
| `topology` in draft YAML | `structures` | Keep each declaration under its own name, matching `Model.structures`. Whole-model YAML I/O is planned. |
| `kind` on a variable | `value_type` | Keep `categorical`, `ordinal` or `quantitative`. Topologies still use `kind`. |
| `jrt.datamodel.structure.ItemSet` | `jrt.datamodel.itemset.ItemSet` | Update the import. Keys, additional variables and membership work as before. |
| `reference_time="time"` and `t+1H` | `time+1H` | Remove the argument and use the actual anchor in declarations and queries. Keep `t` if the anchor is named `t`. |
| `part: keys`, `part: positions`, `part: attributes` | Omit `part` | Declare each variable's value type. Identify items with their key and describe spatial relationships through the relevant topology. |
| `structural_role` or the `StructuralRole` enum | Removed | Drop this field from variable mappings. Replace `Spec("quantitative", "position", unit="m")` with `Spec("quantitative", unit="m")`. All arguments after `value_type` are keyword-only. |
| `key: [station_id, time]` | `key: [station_id, time]` | Keep the [item-set declaration](datamodel-guide.md#51-item-sets) unchanged. The pair uniquely identifies one observation. |

### Carrying models over from precursors' data model

jrt's data model starts its own version count (`datamodel: 1`, guide section 13), so files
written for precursors' data model are refused rather than misread. Remap each by hand, or with
a one-off script kept outside the package:

| precursors (`schema_version: 1` or `2`) | jrt (`datamodel: 1`) |
|---|---|
| `schema_version: 1` or `2` | `datamodel: 1` |
| `grid: false` (v1) | `form: table` (or leave `form` out) |
| `grid: true` (v1) | `form: array` plus a grid topology. Verify which axes actually join across the boundary. A coordinate's period alone does not imply a periodic grid. |
| `key: [...]` | unchanged for one item set; an `items:` block with a key each for several |
| `known_at: always` (v1) | `available: always_known` |
| `known_at: row` (v1) | `available: time` for a timestamp named `time` |
| `known_at: [row, 6h]` (v1) | `available: time+6H` (`30min` becomes `time+30min`, `1d` becomes `time+1D`) |
| `known_at: <event>` (v1) | `available: <event>`, with the event variable modelled |
| units in pint's spelling (`m s**-1`) | the CF spelling (`m s-1`) |
| `bounds` meant as a colour floor or a normalisation range | Reserve `bounds` for physical limits. Use `display_range` for colours and `data_range` for a separate reference interval. |
| `features(at='row')` (v1) | Query timing with `available_at('time')` for that anchor and select inputs in the experiment. |
| `symmetries()` | `domain_symmetries()` (name Open) |
| `anchor` | `display_anchor` (its use was the centre of diverging colours); add `data_anchor` where normalisation needs one |
| `inferred` | not part of `datamodel: 1`: say how a spec was drafted in `derivation` or `meta` |
| file `units` attributes checked by `check()` (v1) | a vocabulary profile's job (guide P1) |

Review each variable using the [name mapping](#migrating-names-from-the-original-design).
Storage type alone cannot determine `value_type` or item keys.
Move input and target roles into the experiment. Give every referenced
coordinate or event `is_anchor: true` and explicit timing.
Use the declared anchor name in each expression. A time-invariant value
may still be reported late, so check the meaning of old static flags.

For example, after confirming an observation clock and a six-hour reporting
delay, the planned file uses the following declarations. A legacy row offset
only has this meaning if it represents elapsed hours.

```yaml
datamodel: 1
name: observations
title: Hourly measurements
items:
  observations: {key: [time], variables: [temperature]}
specs:
  time: {value_type: quantitative, tz: UTC, is_anchor: true, available: self}
  temperature: {value_type: quantitative, unit: K, available: time+6H}
```

### Dependencies

The catalogue workflow in §4.4 must install and run without NumPy, pandas, xarray,
Dask or Zarr. Keep libraries for specific data representations optional and check
transitive dependencies too. YAML support is needed to read model files. [Package configuration](../pyproject.toml)
pins the build backend, PyYAML at runtime and pytest in the test extra.
The transitive lock file and additional optional groups remain pending.

**Decided** (2026-12-15, engineering principle 10): every dependency is pinned to a known-good
version in a lock file kept in the repository, preferring releases out for at least a week;
installing or upgrading anything needs the user's approval. Two ways to hold the pins: exact
versions in the `jrt` environment's file, exported from the environment in which the tier-1 tests
pass; or a lock file generated by a resolver. Known so far: Grain 0.2.19 (released 2026-11-13)
and Optuna (for the tuner; version to choose). The unit parser (Open 1) is added only once chosen.

### Historical porting notes

The earlier transformer docstring, whiteboard and untracked `v3_plan.md`
belong to the earlier work. Use the tracked decisions here, the data model
guide and the build map to continue development.

---

## 13. Build order

The [build map](build-map.md#3-the-order-layer-by-layer) owns step numbers,
scope and completion checks. Use the [layer rules](#3-layers-and-the-tree)
to check imports and the [research workflow](#the-research-workflow) to
ask which consumer benefits from the next leaf.

The first end-to-end run (M1) tests the data, fitting and recording
contracts on a small table. The [reuse examples](build-map.md#checks-on-reuse)
exercise different claims, such as whether a model swap requires a new
reader. They remain proposals. The [cyclone reproduction](#87-reproduction-before-new-experiments)
is still required before new research experiments.

---

## 14. Known issues

### Historical review of the pre-v3 JRT code

The 2026-12-11 review predates this branch. It reported 1,545 passing
tests and six skips. The first two issues survived that suite. These rows
identify cases to check when porting code. See the [build map](build-map.md#current-handoff)
for current results.

| # | Where | Issue | Fixed in |
|---|---|---|---|
| 1 | `core/embeddings.py:188-191` `GENERAL_POSITIONAL` | encodes the sum of the coordinates when `input_dim > 1` | `ml/models/core/` |
| 2 | `core/norms.py:68` `BatchNorm(momentum=0.1)` | PyTorch's convention under flax's opposite rule | `ml/models/core/` |
| 3 | `core/nets/mlp.py:547, 592` real `WIRE`, `WIRE_FINER` | complex init cast to float; will raise on a JAX upgrade | `ml/models/nets/` |
| 4 | `utils/geoscience/coordinates.py:243` | `cartesian_to_spherical` wrong for non-unit vectors | `geoscience/` |
| 5 | `utils/plotting/_style.py:29, 48` | one NaN makes the colour limits NaN | `plotting/scales.py` |
| 6 | `training/trainer.py:573-579` | evaluation averages per-batch means | `ml/evaluation/` (how: Open 8) |
| 7 | `trainer.py:842` | after `resume=True`, best is the latest state | `ml/procedures/iterative/trainer.py` |
| 8 | `training/prefetch.py` | a crashed worker still signals "done" | removed (Grain) |
| 9 | `utils/registry.py` | unknown options warned about and dropped | `utils/registry.py` |
| 10 | `trainer.py:483` | host sync every step | `ml/procedures/iterative/trainer.py` |
| 11 | `trainer.py:604-608` | checkpoint deleted before the new one is written | `ml/procedures/iterative/checkpoints.py` |
| 12 | `core/embeddings.py:108` | the Gaussian Fourier matrix lives outside the parameters | `ml/models/core/` |
| 13 | `training/logger.py:213-219` | `hparams.json` keeps only the first call | `ml/procedures/logger.py` |
| 14 | `core/embeddings.py` Sphere2Vec | `r_max=1.0` default; expects radians while inputs may be scaled | `ml/models/core/` (an encoder declares the unit it expects) |
| 15 | `utils/sampling/spatial.py` | (lons, lats) in degrees against (lat, lon) in radians | `maths/sampling/domain.py` (the Box) |
| 16 | `cyclone_jax/configs/data/generalise.yaml:53` | `val:md` does not parse | kept in the tag |
| 17 | READMEs | name entries that do not exist | generated from the registry |
| 18 | `utils/sampling/spatial.py` | a box across the antimeridian is not handled (the output with `minval > maxval` is unchecked: jax is not installed where this was written) | `maths/sampling/domain.py` |
| 19 | `utils/sampling/spatial.py` | LHS in a lon/lat box is uniform in degrees, not area (checked 2026-12-15: 50.0 % of points in 15-30 N against an area share of 48.2 %) | `maths/sampling/domain.py` |

Several homes for one thing, collapsed by v3: degrees to radians (4 places) into
`datamodel/units.py`; min-max scaling (4) into `data/transforms/normalise`; unit factors in
`met_conversions` beside pint in `facet_grid` into `datamodel/units.py`; identical `SirenInit`
and `FinerInit` into one entry.

### In precursors' data model code

Each claim made about `datamodel.py` and the figure files was tried with a script on 2026-12-15
(`check_claims.py`), or graded by reading where the packages it needs are not installed in the
workspace. Grades follow commandment 10.

| Claim | Grade | How | In the rebuild (2026-12-16) |
|---|---|---|---|
| Complex values pass `check()` unchecked (no dtype or bounds error) | verified | script: complex data under a float64 spec with bounds [0, 1], no problem reported | fixed: a complex family, ranges on the modulus (A14, `test_complex_family`) |
| Two fields giving one variable time support shift its `available` twice | verified | script: `t` became `t+2H` | refused when the model is built (A13, `test_single_support`) |
| `t+6H` with a start-labelled `[sum, 1M]` support raises | verified | script: "cannot combine calendar and fixed offsets" | still refused, and the error names the variable (A11, `test_compound_offsets`) |
| `check()` is silent on a centre label over a calendar window, while `feature_table()` raises | verified | script | `check()` reports the unresolved timing (A12). The experiment excludes the variable from inputs until timing is known. |
| A new access date in provenance changes the fingerprint | verified | script | fixed: the fingerprint covers the description only (A19) |
| `Mesh(fill_value=0)` reads back as -1 | verified | script | fixed: only defaults are omitted (A3, `test_falsy_values_survive_roundtrip`) |
| `period: 360` and `360.0` fingerprint differently | verified | script | fixed: numbers stored as floats (A2) |
| A variable in no item set is accepted silently | verified | script | refused when the model is built (A7) |
| `key` is ignored when `items` is given | verified | script | refused (A8) |
| A regional spherical grid gets no `translation(lon)` | verified | script | fixed: translation along any uniform longitude (A10) |
| A frozen `Grid`'s nested dicts can be changed | verified | script | fixed: frozen all the way down (A1) |
| `_mask` with `[0, 360]` or `[-180, 180]` keeps only the start value | partly verified | script on a copy of the expression; `facet_grid` not imported (pint not installed) | fixed: a whole period selects everything (A16) |
| `difference_spec` keeps only the last unsafe selector's `available` | verified by reading | the loop overwrites `available` | fixed: every input's availability combined (A17) |
| `check()` on a zarr store loads all of it | verified by reading | `np.asarray(ds[var].values)`; not run (xarray not installed) | a sample is checked and the notes say so (A5; tested on a stand-in, xarray not installed) |
| The rule "averaging a periodic variable the ordinary way is refused" is not enforced | verified by reading | no reduction exists in `datamodel.py` | still open: `ops/reduce.py` is not built (A15) |
| `delta_unit`, `convert` raise on CF spellings | unverified here | checked 2026-12-11; pint not installed now | plain pint kept for now (the user); A18 marked as expected to fail |
| Files written without an encoding fail on `Δ` under cp1252 | unverified here | Windows only; this workspace is Linux | files read and written as utf-8 (A4); not run on Windows |

---

## 15. Open questions

The [decision table](#what-changed-since-design-v2-2026-12-11) records
settled choices. Keep question numbers stable so a deferred check can
point back to its reason. The current attribute review relates to
questions 18 and 21–24. None blocks the first ordered-shape example.

1. **The unit parser** behind `datamodel/units.py`.
   - cf-xarray's registry provides pint with CF handling and would bring in xarray for that path. This option remains unverified.
   - pint with the two UDUNITS preprocessors written into `units.py`: nothing new to install
     beyond pint; the preprocessors become ours to maintain.
   - MetPy's registry: works (checked 2026-12-11), but brings MetPy into the core.
   - `cf-units`: the UDUNITS C library itself, exactly what CF expects; needs that library
     installed (not checked).

   Whichever is tried, guarantee A18 (every supported physical unit in the examples parses) decides it.

   **Deferred** (the user, 2026-12-16): units beyond geoscience need a lab discussion before
   anything is fixed. Astronomy writes units in its own conventions (FITS headers, astropy), and
   the CS lab's datasets bring others; the UDUNITS spelling of rule 13 was chosen for geoscience.
2. **A `calendar` field and calendar arithmetic** (deferred 2026-12-18).
   Revisit calendar choice and month or year offsets after fixed physical
   durations and discrete simulation steps (guide P9).
3. **Event-anchored labels near a time-split boundary** (7.5). Drop the items from train; move
   them to the split their event falls in; or require a gap long enough. Whether the config must
   always name the choice, or a default exists, is part of the question.
4. **The statistics pass** (7.5). Always a full pass; a fraction given in the config, recorded
   with its seed; or declared `data_range` wherever possible, so no pass is needed.
5. **Reporting domain symmetries** (guide 5.4). The experiment chooses geometric
   priors. Where should JRT report structural properties that suggest them?
   - Keep them in the data model as reported facts, used only when a config names them.
   - Move them to a separate module that maps symmetries to architecture options.
   - Leave them out of version 1 and return when an architecture needs them.
   - Attach them to views: each view declares what its output keeps, gains and loses (7.2), and
     the data model reports only facts of the stored data, such as a grid's metric and periods.
6. **Configs.** Immutable objects edited by `set`, so a typo fails in its notebook cell; or plain
   dictionaries, checked once when a run starts.
7. **Plotting names.** Port under today's names and rename afterwards in one commit; or rename
   during the port. The names are the user's.
8. **Metrics** (8.6). Naming each metric and linking it to tasks grows with multi-use metrics.
   - Metrics declare what they need (label `value_type`, score kind, weights, mask), and which tasks they
     fit is derived from those declarations; no metric names a task.
   - Named, versioned suites per kind of task, fixed before results are seen; configs name a
     suite and any extras.
   - Metrics composed from an elementwise term, a weighting or mask, and a reduction, so variants
     (masked, weighted, per region) are compositions rather than new entries. The reduction's
     kind (mean over samples, ratio of totals, all scores at once) would also settle how the
     whole-split value is computed, which stays open with this question.
9. **Cyclic variables** (8.4; the user is still thinking, with the candidate encodings in mind).
   - A `cyclic:` section of the config naming, per variable, its encoding, its reduction and its
     scaling.
   - A registry of cyclic treatments (encodings and circular reductions), chosen per variable.
   - How to describe wrapping categories such as seasons. Quantitative variables
     such as longitude already express cyclicity through `period`.
10. **Comparing availability anchors** (guide Q7). The data model identifies the
    coordinate behind each anchor. Converting steps to elapsed time requires a known
    relationship. How to supply that relationship across different coordinates
    (solver iteration and physical time, or forecast issue time and valid time) is open.
    - Compare per item, from the data, in `check()`.
    - Declare a fixed lag between the two variables, checked against the data.
    - Refuse a feature anchored on another time variable until one of these is chosen.
11. **Algorithms outside JAX** (8.5): Deferred, noted here so it is not lost.
12. **MCMC and Langevin for points in space-time** (7.6). The user is reading on their uses.
    - Draw virtual points from a density over the `Box` that is known only up to a constant, for
      example one that grows with the PDE residual, so points gather where the fit is worst
      (Wu et al. 2023 compare such residual-based schemes with uniform, LHS and
      quasi-random sampling).
    - Keep them as standalone samplers in `maths/`, tied to nothing in training.
    - Leave them out of v3 until a use is chosen.
13. **Uncertainty on metrics** (8.6; not decided). Design v2 proposed bootstrap intervals by group;
    precursors' `bootstrap` works by perturbation (according to design v2; not read here).
    - No intervals in v3: each metric is reported with its no-skill baseline and best value
      (commandment 8), and uncertainty is revisited later.
    - Port precursors' `bootstrap` as it is, after reading what it perturbs.
    - Resample with a unit named in the config (items; groups such as storms or years; blocks
      of time). The intervals then depend on that unit, so it is an evaluation choice recorded
      with the run.
    - Report the spread over repeated runs (seeds, splits) instead of resampling one run's
      predictions.
    How a chosen method is checked belongs to the question: a coverage test on synthetic data
    only confirms the assumptions built into the generator, so it cannot settle it.
14. **Predictions for notebooks** (9). The evaluation figures are drawn in notebooks from a
    run's predictions.
    - The run saves the predictions with its record: nothing is recomputed, but large fields
      cost storage.
    - A notebook recomputes them from the best checkpoint: nothing extra is stored, but the
      notebook needs the data and the model.
15. **Spectral transforms and decompositions** (7.2; the user: a rough edge, more thinking
    needed). The FFT and its tools (`maths/spectral.py`, my addition) wait on this, and the SVD's
    place (`data/fitted/svd.py`, `maths/linalg.py`) may move with it. In the user's first framing,
    a decomposition can serve inside layers or as a preprocessing step before a model.
    - Code the FFT and similar tools as needed, where an experiment needs them.
    - Rethink decomposition as a whole, so the SVD, the FFT and the like share one place and one
      contract.
16. **Generating a graph from a grid** (7.2). The neighbourhood rule and
    resulting structure belong to the derived model. Where should the
    construction run? This choice is independent of declaring stored links.
    - Keep it as a view that also builds its edges.
    - Treat it as `points` plus an operation that adds the edges.
17. **The Flax API** (8.5). jrt's `core/` and the UvA trainer are written in Linen (stateless
    modules; variables from `init` kept apart, in a `TrainState`); the user expects to move to
    NNX (modules that hold their own state). The choice shapes `TrainerModule` and what lab
    members learn.
    - Write new code in NNX and port `core/`; `nnx.bridge` lets Linen and NNX modules run
      together during the move.
    - Keep Linen.
18. **Physical layout in a model document** (guide §3.2). The mapping must work for
    named variables, packed arrays and separate coordinate sources. Its syntax and the
    way a notebook supplies the corresponding objects are open.
    - A shared axis order and an index per variable keep a single packed array concise.
      Multiple arrays with different axes would need a way to override that order.
    - Per-variable references to a source array, axes and any fixed indices can
      describe different shapes but repeat information when many variables share axes.
    - A notebook could supply a mapping from source names to open arrays, or pass a
      native dataset whose own names resolve those references. The first accommodates
      separate arrays in memory. The second avoids rebuilding an existing collection.
19. **Graph declarations and trees.** Resolved 2026-12-19 for
    [stored graphs](#stored-graphs) and [undirected trees](#trees).
    Verification against stored values awaits `Loaded`. Generating
    connectivity remains a separate decision in question 16.
20. **Anchors across item sets.** A station's installation timestamp may
    occur once per station or be repeated in each observation. Requiring a
    local anchor simplifies lookup but may force repetition. Allowing a
    reference through a declared relation needs a way to match rows and
    handle missing or ambiguous matches. A shared key name alone does not
    resolve this. Keep observation quality and experiment eligibility
    separate from the earliest time a value can be known.

21. **Scalar and incomplete declarations.** A scalar has shape `()`.
    Should omitting axes assert a scalar or leave the shape unspecified?
    The first gives every legacy spec a definite shape. The second
    preserves partial catalogues but needs a way to declare a scalar
    explicitly. Every declared axis needs a length in either case.
    Check compatibility with existing exports before settling the spelling,
    validation of lengths and handling of repeated names.
22. **Item identity and cardinality.** A researcher can assert that image
    and label at position 42 belong together. How should that correspondence
    be declared? A shared positional index works for aligned arrays until
    one is reordered independently. Named keys support joins but may require
    identifiers absent from the source. The current `ItemSet` requires a key.
    An actual dataset should contain items. Requiring every set to be
    populated would also rule out a single node with an empty link set.
    Allowing empty related sets preserves that tree case. A catalogue
    alone cannot verify counts.
23. **Grid and attribute axes.** A grid over pixels already names an
    item set. Referring directly to an image attribute's spatial axes
    could share that declaration but needs a way to identify the attribute.
    A separate pixel set makes pixels addressable in their own right but
    needs an explicit correspondence with the image. For coordinates,
    listing names may express just dependencies or also a component
    order. Only the latter makes reversing names a change of meaning.
    Keep [the agreed mapping direction](#grid-axes-and-coordinates).
24. **Variable-length observations.** Videos can share a schema and have
    different numbers of frames. Fixed-length attribute axes cover a
    fixed clip. Grouping separate frames can represent different lengths
    but needs frame membership and order. A future variable-length
    declaration would need rules for what readers can check before
    opening data. Leave this open until a sample needs it. Padding a
    batch cannot resolve the source description.

Unverified claims in this document (commandment 9; grade them before relying on them):

- `jax.numpy` implements the array API (numpy 2.5.3 does: checked 2026-12-15).
- What `jax.random.uniform` returns when `minval > maxval` (section 14, row 18).
- Grain: `mp_prefetch` under Windows spawn; string ids through `batch()` (7.7); both to be
  written as tier-1 tests in build step 6.
- XGBoost reading batches through `xgboost.DataIter` from a Grain stream (its documentation
  read, nothing run).
- pandas 3.1 deprecating `H` and refusing `M` as offsets (checked 2026-12-11, not rechecked).

---

## 16. Sources

- Tamara Munzner (2014). [*Visualization Analysis and Design*](https://www.cs.ubc.ca/~tmm/vadbook/).
  A K Peters Visualization Series, CRC Press. Chapters 2 and 3 distinguish data
  abstraction from task abstraction. JRT applies that distinction by separating
  the catalogue from the experiment.
- Michael M. Bronstein, Joan Bruna, Taco Cohen and Petar Veličković (2021).
  [*Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges*](https://arxiv.org/abs/2104.13478).
  arXiv:2104.13478. The authors' treatment of [signals on geometric domains](https://geometricdeeplearning.com/book/geometricpriors.html)
  informs how JRT Views represent structure and arrange values in channels.
- `datamodel-guide.md`, `datamodel.py`, `facet_grid.py`, `class_term_grid_spec.py`,
  `decompose.py`, `spatial.py`, `research-commandments.md`, `engineering.md`: the user's files,
  2026-11-14 to 2026-12-15.
- `check_claims.py` (2026-12-15): the script behind the grades of section 14.
- The whiteboard plan of 2026-12-15 and the conversation that revised it.
- `jrt-design.md` v2 (2026-12-11), which this replaces; its review of jrt branch `jrt-cyclone-v1`.
- C. Wu, M. Zhu, Q. Tan, Y. Kartha, L. Lu, "A comprehensive study of non-adaptive and
  residual-based adaptive sampling for physics-informed neural networks", *Computer Methods in
  Applied Mechanics and Engineering* 403 (2023) 115671, doi:10.1016/j.cma.2022.115671;
  arXiv:2207.10289 (abstract read 2026-12-15).
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press, 2016, section 5.10,
  "Building a Machine Learning Algorithm" (section title and the four parts checked 2026-12-15).
- UvA Deep Learning tutorials: https://uvadlc-notebooks.readthedocs.io/en/latest/index.html;
  Guide 4, "Research Projects with JAX" (its `TrainerModule`, read 2026-12-15):
  https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/guide4/Research_Projects_with_JAX.html
- Lightning's DataModule (hooks `prepare_data`, `setup`, the dataloaders, `state_dict`,
  `transfer_batch_to_device`; read 2026-12-15): https://lightning.ai/docs/pytorch/2.1.0/data/datamodule.html
- Grain: https://pypi.org/project/grain/ and https://google-grain.readthedocs.io/en/latest/
  (version 0.2.19, read 2026-12-11).
- XGBoost external memory and `DataIter`:
  https://xgboost.readthedocs.io/en/latest/tutorials/external_memory.html (read 2026-12-15).
