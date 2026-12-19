# jrt v3: the build and test map

This map tracks the fresh build started on 2026-12-17 on `v3-layer0`. The December 16
prototype is a reference. Its test results and implementation choices are historical (section 7).
Use [the design](jrt-v3-design.md) for contracts and [the guide](datamodel-guide.md) for guarantees.

## Current handoff

**Resume on `v3-layer0` at review step 7, Layer 0, build step 2.** Next is
`Graph`, the first concrete [`Structure`](../src/jrt/datamodel/structure.py)
subclass. The [verification record](#5-testing-by-kind) covers 411 passing
tests in the working tree. Follow [Verify a handoff](../CONTRIBUTING.md#verify-a-handoff)
to check another checkout. The new `itemset.py`, `structure.py` and their
tests were untracked at verification time. Check `git status --short`
before resuming. Work through one observable behaviour at a time.

**First question.** In the [wave genealogy](datamodel-guide.md#84-a-network),
`waves` has key `[wave_id]` and `splits` has key `[parent, child]`. Imagine
that `splits` instead has key `[split_id]` and variables `[parent, child, split_time]`.
How should the researcher identify the two endpoints when the link key
alone cannot do it? Compare an ordered `endpoints` pair with separate
`source` and `target` names ([design §15, question 19](jrt-v3-design.md#15-open-questions)).
The guide's YAML is illustrative. Weight representation is also open.

**Suggested first test.** Once the endpoint interface is settled, sketch a failing
test in [`tests/datamodel/test_structure.py`](../tests/datamodel/test_structure.py).
Given named node and link item sets and two endpoint names, omitting
direction should yield an undirected graph
(`directed is False`). The wave genealogy itself is directed and will need
`directed=True`. Keep tree constraints in the later `Tree(Graph)` subclass.
The [validation contract](jrt-v3-design.md#structural-declarations)
separates construction, checks against the catalogue, and checks on data.
After local checks, test a link endpoint missing from the link item set,
then wire named structures into `Model`. Generated image edges are a
separate question (16).

**Verified through the abstract parent.**

- [Step 6](jrt-v3-design.md#catalogue-ownership) gave `Model` support for frozen specs and
  complete field mappings. [`Spec`](../src/jrt/datamodel/spec.py) requires
  `value_type`. Remove `structural_role` and use keyword arguments for other
  fields. Ordinal values require `order` and anchors require `available`.
- [Step 7](datamodel-guide.md#51-item-sets) moved `ItemSet` to
  [`itemset.py`](../src/jrt/datamodel/itemset.py). Passing `items=None` leaves
  structure undeclared. A supplied mapping, including `{}`, must cover
  all and only the declared names. Item sets may share variables.
- [Availability queries](datamodel-guide.md#31-reading-the-model-as-a-catalogue-entry)
  use the whole catalogue. `self` resolves to its owner. `t` is an ordinary
  name. `reference_time` is gone. Cross-item-set anchor rules remain open
  (question 20). See the [catalogue tests](../tests/datamodel/test_model.py).
- `Structure` is public and abstract. Researchers can implement
  `validate(specs, items)` and call it with the read-only mappings.
  Concrete classes and automatic validation by `Model` are pending.

CPU BLAS thread control is [deferred](jrt-v3-design.md#42-utils-layer-0)
until a workload needs it.

**Registry selector resolved.** Use `_target_` to select a registered entry at
the root or in a component. A constructor can now receive its own `name`.
See the [migration example](guides/registry.md#give-a-dataset-its-own-name)
and [decision](jrt-v3-design.md#registry-selection).

Use **next** for the immediate task, **later** for queued work,
**deferred** for work awaiting a demonstrated need, **Open** for a pending decision
and **built** when the checks in section 2 pass. Record any untested paths explicitly.

---

## 1. How to use this map

1. Build dependencies before their consumers. Review the order with
   `python tests/architecture.py`. The layer test rejects imports that violate design §3.
2. In each layer, take the **first slice** before the rest (section 3). The slices together
   make the first end-to-end run, which tests the design better than any review.
3. For each leaf, write the test, write the code and run its layer's tests.
   Use `python -m pytest --layer 0 -rs` for the foundations. Record the
   scope and outcome in this map before committing.
4. When a leaf needs a decision that is not made, stop at a stub that raises
   `NotImplementedError("open question N")`, add the question to the design, and move on.
5. A test on synthetic data shows that code runs and computes what it states (tier 1). It never
   validates a design or evaluation choice (commandment 7).

## 2. Definition of done, for every leaf

- Public API docstrings follow the [NumPy-style convention](../CONTRIBUTING.md#write-the-public-api-documentation).
  Define symbols, shapes and units for numerical code.
- Review [how users inspect public objects](../CONTRIBUTING.md#make-objects-easy-to-inspect).
  Check that displaying them leaves state unchanged and deferred work pending.
- Document [representation invariants](../CONTRIBUTING.md#connect-invariants-to-tests)
  for stored state, including ownership of shared values. Describe each operation's
  preconditions, guarantees on success and behaviour on failure. Exercise each
  significant guarantee in a named test, including rejected changes where relevant.
- Review each new test and parameter case for a distinct failure mode
  ([E13](engineering.md#maintaining-the-test-suite)). Consolidate duplicates.
- A working example covers the user-facing behaviour. Run the documentation tests
  and update the relevant guide or README when the workflow changes.
- For a [public rename](../CONTRIBUTING.md#renaming-a-public-term), check
  current examples and add the original and current names to the migration table.
- The leaf's tests from section 4 of the design, passing; the guarantee tests it owns (appendix A
  of the guide), passing or marked `xfail` with the open question that blocks them.
- Check package import directions, cycles and protected leaves with
  `tests/test_layers.py`. Review JAX restrictions separately as those modules land.
- No dependency added without your approval; an optional one makes its tests skip cleanly.
- This map's status updated; a decision made on the way recorded in the design's "What changed"
  table.

---

## 3. The order, layer by layer

The design's build order (section 13) is the backbone. **Proposed:** within it, build the thin
slice of each layer marked "first slice" below, reach one end-to-end run (milestone M1), then
widen each layer. A full layer before anything runs is where builds get stuck.

Build steps describe implementation order. A package determines its modules'
architectural layer. Each module's imports determine its dependency depth.

| Step | Area | First slice | Then | Done when |
|---|---|---|---|---|
| 0 | repository | Packaging configured. Layer 0 import checks pass. | Transitive lock file and CI on Linux and Windows | build a wheel and run the tests on a fresh clone |
| 1 | `utils/` | Registry, schema and hashing implemented. | BLAS helper deferred | a typo fails with the closest match and a module off the allowlist is refused |
| 2 | `datamodel/` core | availability, spec, catalogue ownership, structure, model references, io, then loaded | units once question 1 is settled | [Core checks](#layer-0-data-model) pass for the supported examples |
| 3 | `maths/` | linalg, sampling/box, sampling/domain | `stats.py`; MCMC and Langevin ports | known answers; the six `spatial.py` samplers reproduced by `draw` |
| 4 | `datamodel/ops/` | select, the spec half of arith | convert, scale, anomaly, difference on pairs; reduce; complex; reshape; reconstruct | each operation's derived specs match hand-written ones; a periodic variable without a treatment is refused |
| 5 | `plotting/` | frame, scales, field_map, contrast_grid | prepare, camera, the other marks and presets | today's class-term figure redrawn from a config |
| 6 | `data/` | memory store, `row` items, a split, `DataModule` with a table | zarr store, frames, fitted statistics, normalise, Grain pipeline, views | a synthetic table streams through the DataModule; a resumed iterator continues the same order |
| 7 | `ml/` | `models/linear.py`, `costs/losses.py` (squared), `closed_form/least_squares.py`, `iterative/trainer.py` | penalties, optimisers, architectures, evaluation | ridge by closed form and by the trainer agree on the same stream |
| 8 | `run/` | config, runner, a folder logger, the run record | wandb logger, training figures, tuner | M1: one experiment runs end to end from a notebook and repeats from its record |
| 9 | widen | the rest of each layer, in the order of the table | ports and additions (design 13, step 9) | each leaf done by section 2 |
| 10 | reproduction | an existing cyclone_jax config, tier 2 then tier 3 | | every difference traced to a listed fix |

**Milestone M1, the first end-to-end run:** a small in-memory table → `DataModule` → `linear`
model → `least_squares` and `trainer` → folder logger → run record. This tier 1 run exercises the contracts along that path.

---

## 4. Layer by layer: what exists, what comes next

### Layer 0 utilities

Layer 0 includes `utils`, `maths` and `datamodel`. The three built utilities
and availability are protected independent leaves. The [package rules](jrt-v3-design.md#3-layers-and-the-tree)
allow other foundation modules to build on those leaves.

| Leaf | Status | From | Tests | Next |
|---|---|---|---|---|
| `utils/registry.py` | built | v3 rewrite | [registry tests](../tests/utils/test_registry.py) | Add integration checks when application registries exist. |
| `utils/hashing.py` | built | new | [hashing tests](../tests/utils/test_hashing.py), [Spec numeric normalisation (A2)](../tests/datamodel/test_spec.py) | Check model round trips when I/O is built. |
| `utils/parallel.py` | deferred | reference implementation | `tests/utils/test_parallel.py` (if needed) | Revisit if a CPU workload shows BLAS thread contention. |
| `utils/schema.py` | built | v3 implementation | [schema tests](../tests/utils/test_schema.py) | Used for registry metadata validation. Experiment configuration follows in step 8. |

### Planned maths and geoscience modules

Maths belongs to Layer 0. Geoscience belongs to Layer 1 and may use maths.

| Leaf | Status | From | Tests | Next |
|---|---|---|---|---|
| `maths/linalg.py` | later | `decompose.py` | `tests/maths/test_linalg.py` | |
| `maths/sampling/box.py` | later | `spatial.py` bounds | `tests/maths/test_box.py` | |
| `maths/sampling/domain.py` | later | `spatial.py`, six samplers in one | `tests/maths/test_domain.py` (needs jax) | run the tests once jax is approved |
| `maths/stats.py` | later | `StatsAccumulator` maths | circular mean of 350 and 10 is 0; merged moments equal one pass | needed by fitted statistics (step 6) |
| `maths/sampling/mcmc.py`, `langevin.py` | later | your code (not read) | a chain recovers a normal's mean and variance | their use is question 12 |
| `maths/spectral.py` | Open | | | question 15 |
| `geoscience/` | later | jrt `geoscience/` | 45 degrees from (1, 0, 1); round trip | fix issues 4 and 15 |

### Layer 0 data model

Start with the [single-item-set example](datamodel-guide.md#31-reading-the-model-as-a-catalogue-entry).
The [guide's Appendix A](datamodel-guide.md#appendix-a-acceptance-criteria-by-module)
defines the full guarantees. Build step 2 checks them as their owners land.

1. **Catalogue.** Validate a frozen variable and normalise its numbers (A2).
   Query declared availability at two fixed times without opening data.
   Protect nested metadata (A1). With structure, require membership (A7),
   valid references (A9) and at most one source of time support (A13).
2. **I/O.** Read and write the supported examples without NumPy. Preserve
   falsy values and fingerprints (A3), use safe UTF-8 YAML (A4), reject
   simultaneous `key` and `items` (A8) and distinguish description from
   provenance and physical layout (A19).
3. **Open data.** Test sampled checks, unchecked references and complex
   moduli (A5, A6, A14). For [guide §3.2](datamodel-guide.md#32-finding-a-variable-in-the-data),
   compare packed and named arrays. Reject out-of-range indices and wrong
   coordinate lengths once design question 18 settles the layout.

Keep these cases pending until their prerequisites exist. Symmetry reporting
(A10) awaits question 5. Calendar offsets and support (A11, A12 and the monthly
part of A3) await question 2. Then check that moving the preview from `month`
to `month+1M` in §8.2 adds only `volume` and `pnl` without changing the model or
opening a store. Operations own A15–A17 in step 4. Unit parsing owns A18
after question 1. The December 16 prototype's expected failure is historical.

| Leaf | Status | Guarantees | Next |
|---|---|---|---|
| `availability.py` | in progress | [Steps, fixed durations, parsing, shifts, comparisons and footprint bounds](../tests/datamodel/test_availability.py) | Cross-coordinate comparisons are open (question 10). Calendar arithmetic and A11 are deferred. |
| `spec.py` | built | [Frozen declarations, scales, timing, provenance, configuration round trips, A2 and the dtype family portion of A14](../tests/datamodel/test_spec.py) | Modulus checks await `loaded.py`. Calendar support is deferred (question 2). |
| `itemset.py` | built | [Frozen ordered key and additional names, disjointness and derived membership](../tests/datamodel/test_itemset.py) (part of A1) | Key uniqueness in actual rows awaits `Loaded`. |
| `structure.py` | in progress | [Abstract validation contract](../tests/datamodel/test_structure.py) and [extension example](../src/jrt/datamodel/structure.py) | [Graph first](#current-handoff), then Tree. Other structures and remaining A1, A3, A9, A10 checks follow. |
| `field.py` (proposed) | later | Sampling, support and reconstruction | A12 awaits calendar support. Check A13 with `Model`. |
| `model.py` | in progress | [Frozen catalogue and item sets, coverage (A7), member and anchor checks, availability queries](../tests/datamodel/test_model.py) | Integrate named structures, complete references (A9) and check single support (A13). Anchor locality is open (question 20). |
| `io.py` | later | A3, A4, A8, A19 | preserve mappings on round trip, vary layout alone and then vary the unit to check fingerprint scope |
| `loaded.py` | later | A5, A6, A14 | accept NumPy directly and test named arrays and lazy access with approved backends |
| `units.py` | later | A18 | Select a parser for supported physical units (question 1). |
| `ops/select.py` | later | A16 | `isel`, `where` |
| `ops/arith.py` | later | A17 | `convert`, `scale`, `anomaly`, `difference` as operations on pairs, with provenance steps |
| `ops/reduce.py` | later | A15 | needs question 9 (cyclic treatment) for periodic variables; ordinary variables first |
| `ops/complex.py` | later | | the phase of i is pi/2, period 2 pi |
| `ops/reshape.py` | later | | `unflatten(flatten(x))` returns x and its model; views will be built on it |
| `ops/reconstruct.py` | later | | all modes rebuild a row in their span (needs reshape) |

### Layer 1 plotting

| Leaf | Status | From | Next |
|---|---|---|---|
| `frame.py` | later | `facet_grid.py` | axes made by the camera |
| `scales.py` | later | `class_term_grid_spec.py` | |
| `marks/field_map.py` | later | `class_term_grid_spec.py` | a test on gridded data (xarray) |
| `presets/contrast_grid.py` | later | `class_term_grid_spec.py` (`class_term_grid`) | redraw today's figure from its config (step 5's done-when) |
| `prepare.py`, `camera.py` | later | new | a panel-level mean averages only its cell; 3D view angles equal the config's |
| other marks and presets | later | jrt `fields.py` | |

### Layer 2: `data/` and `ml/` (side by side, never importing each other)

| Leaf | Status | Next |
|---|---|---|
| `data/fitted/svd.py` | later | describe its outputs as datasets (guide 8.5) once `ops/reshape` exists |
| `data/module.py` and the rest of `data/` | later | design 4.6 and 7 |
| `data/views/` channels | later | swap two stored indices and update their mapping. The configured input channels must stay in the same order. |
| `ml/` | later | the Flax API is question 17 (Linen today, NNX expected); checkpoints through Orbax |

### Layer 3: `run/`; layer 4: `experiments/`

Nothing built. First slice: config, runner, folder logger, record (M1). Then wandb, training
figures (design 9), the Optuna tuner with journal storage on a shared filesystem, and the first
experiment folder.

---

## 5. Testing, by kind

**Select the layer you are working on.** `python -m pytest --layer 0 -rs` runs
the foundation tests, import checks and documentation examples.
Layer 0 is the only implemented level so far. [Pytest](../tests/conftest.py)
uses the [package map](../tests/architecture.py). See the
[testing guide](../CONTRIBUTING.md#test-one-layer-at-a-time).

Run dependent layers when their shared contracts change. Use
`python -m pytest -rs` for an integration check across all layers.
Layers group packages by responsibility. Research tiers describe the strength of
the evidence and are independent of the test selection.

**2026-12-19 review step 7, through abstract `Structure`.** Verified in the
working tree on Linux with Python 3.12.16, based on `96ca2e4`. Earlier
counts below describe earlier stages of the rebuild.

- Three checks first failed on missing `ItemSet.membership`. Three more
  exposed the special handling of `t`. Four exposed the old role argument.
  [Item-set tests](../tests/datamodel/test_itemset.py) now cover immutable
  snapshots, name checks, disjointness and replacement. [Spec tests](../tests/datamodel/test_spec.py)
  cover the single required value type and reject an old positional role.
- [`test_orphan_variable`](../tests/datamodel/test_model.py) first failed
  because `Model` rejected `items`. A separate exhaustive check on four
  names compared each possible catalogue and two possible memberships
  with set equality. All 4,096 cases agreed (256 accepted, 3,840 rejected).
- All 408 cases passed before and after moving `ItemSet`. The new abstract
  tests first failed to import `structure.py`. With only `ABC`, both
  instantiation checks failed. Adding `@abstractmethod` fixed them.
  [The executable example](../src/jrt/datamodel/structure.py) exercises a
  concrete subclass. A separate frozen subclass accepted a valid catalogue,
  rejected an incompatible one and remained usable after rejection.
- `python tests/architecture.py` places `itemset` at depth 0, `spec` at 1
  and `model` and `structure` at 2, all in Layer 0. Layer 0 and the full
  suite each passed 411 tests with no failures, skips or expected failures.
  With site packages disabled, the README (19 examples), guide (70),
  `itemset` (4) and `structure` (6) passed.
- A fresh wheel built offline from a temporary copy of the working files
  passed all 411 tests. Verified imports of `itemset`, `structure` and
  `model` from the wheel. The copy included the untracked modules and
  their tests. A clean checkout and fresh environment remain unverified.
  These are tier 1 checks. No concrete graph, whole-model YAML or loaded
  data validation was exercised.

**2026-12-19 catalogue ownership (earlier).** The first replacement test failed because
`Model` rejected a `Spec`. Requiring complete declarations then exposed
15 model cases and one guide test with incomplete inputs. After updating
those examples, 373 tests passed. A temporary copy that silently supplied
the two required fields still passed all 373. The new
`test_model_rejects_incomplete_variable_declarations` caught that fault.
The snapshot test and guide also caught discarded bounds in a separate copy.

On Linux with Python 3.12.16, Layer 0 and the full suite each passed 374
cases with no skips or expected failures. A wheel built from a temporary
copy of the tracked working files passed the same suite. A clean checkout
of this change remains unverified. The import graph places `model` at
depth 2 and `spec` at depth 1 in Layer 0.

With site packages disabled, all 19 README examples and 49 data model
guide examples passed. A separate check covered all 384 combinations of
declaration order and input form for four variables. These checks cover
the variable catalogue. A1 still needs checks for structure and model-level
provenance when those exist.

**2026-12-18 foundation review.** The working tree started at 348 passing
cases. New checks first exposed 16 failures in registry, identity and timing
behaviour and two more in architecture and collection. After the fixes, on
Linux with Python 3.12.16, the Layer 0 run and full suite each passed 372
cases with no skips or expected failures. The wheel passed the same suite.
The import graph places `model` and `spec` at depth 1 in Layer 0.

The [documentation tests](../tests/test_documentation.py) cover 58 docstring
and 147 page examples. Of 39 YAML variable declarations, 37 round-trip and
the two calendar offsets in §8.2 raise the expected error. In temporary
copies, the tests caught all 27 selected faults and each of 25 checks
that discarded a `Spec` field. The groups overlap. A separate check of 77
durations and 5,929 pairs on one clock agreed with exact arithmetic.

These checks cover the current Python package and synthetic examples.
Deep catalogue ownership, whole-model I/O, real datasets, array backends,
a transitive dependency lock and Windows remain unverified. Earlier entries
below describe the checkout at the time of each change.

**2026-12-18 variable declarations.** Before implementation, 12 focused
cases failed for scales and dtype families. The timing and metadata run
first had 14 failures, then 15 after tightening a check that accepted an
unrelated `TypeError`. An additional YAML export test exposed enum members
inside label lists. `to_dict()` now converts these to scalar values.
Layer 0 and the full suite each passed 348 cases with no skips or expected
failures. Architecture checks place `spec.py` at depth 1 in layer 0.

All seven Python examples in guide §4 ran with site packages disabled.
Of 38 YAML variable declarations, 36 survived export, YAML reload and
reconstruction with equal specs and unchanged configuration fingerprints.
The parser rejected the two deferred calendar offsets for `volume` and
`pnl` in §8.2. This checks single variables. Full model I/O and checks on
complex arrays remain unverified.

**2026-12-18 earlier module invariant review.** All nine classes across
`registry.py`, `schema.py`, `availability.py` and `model.py` now describe
their representation invariants in Notes. [Timing tests](../tests/datamodel/test_availability.py)
check frozen records. [Catalogue tests](../tests/datamodel/test_model.py)
check read-only mappings and independent query results. Nested metadata
remains shared. [Hashing tests](../tests/utils/test_hashing.py) check
caller-owned dictionary order and file content across renames and edits.
Layer 0 and the full suite each passed 320 cases with no skips.

**2026-12-18 quantitative periods.** Ten focused cases failed before the
field existed. Layer 0 and the full suite then each passed 316 cases with
no skips. `test_fingerprint_number_types` verifies A2 for integer and float
periods using the spec fields. The guide example and the supported fields
of all 38 declarations were also checked separately.

**2026-12-18 categories and order.** Thirteen cases failed before the
fields existed. A further test caught integer labels replacing booleans
when matching an explicit order to declared categories. After the fix,
Layer 0 and the full suite each passed 306 cases with no skips. A separate
check exercised the guide examples and the supported fields in all 38
variable declarations. Observed categories and filtering await data access.

**2026-12-18 physical bounds.** The first run failed ten cases. Two invalid
inputs passed for the wrong reason until the assertions checked the error
messages more closely. All twelve then failed before implementation.
A counterexample at 2⁵³ prompted a regression test for rounding across
a limit. Layer 0 and the full suite each passed 292 cases with no skips.
Separate checks covered the Q4 example, the supported fields in 38 guide
declarations, equivalent integer and float range fingerprints and 360
combinations of open and closed endpoints.

**2026-12-18 optional unit and dtype.** Four focused cases failed before
the fields existed. Layer 0 and the full suite then each passed 279 cases
with no skips. The Q3 example ran successfully. A separate check constructed
specs from the four supported fields in all 38 guide declarations and
confirmed that omitted units and dtypes remained unspecified.

**2026-12-18 frozen Spec.** The first focused run failed at collection
before `Spec` existed. Layer 0 and the full suite each passed 275 cases
with no skips. All four combinations of strings and enum members produced
the expected enum members. A separate check constructed specs from the two
required fields of all 38 variable declarations in the guide.

**2026-12-18 variable vocabulary.** The focused tests first failed at
collection because `spec.py` was missing. Layer 0 and the full suite then
each passed 268 cases with no skips. A separate check parsed all 38 variable
declarations in the guide and verified both fields against their enums.

**2026-12-18 temporal footprints.** The initial focused run failed at
collection before `Footprint` existed. The draft passed 275 cases. Deferring
multi-input timing removed 11 draft cases. One new test covers equal bounds
for a single past sample. Layer 0 and the full suite each passed 265 cases
with no skips. The guide's start, centre and end examples were checked
separately with `shift_available`. Each gives the same arrival time of 16:00.

**2026-12-18 catalogue queries.** The first focused run failed at collection
before `is_available_by` and `Model` existed. Layer 0 and the full suite
each passed 261 cases with no skips. The guide's wave example showed
`developed` as available at 48 hours after genesis and later than a
47-hour decision point. Neither query needed arrays or ML libraries.

**2026-12-18 availability shifts.** The first focused run failed at collection
because `shift_available` was missing. Layer 0 and the full suite then each
passed 247 cases with no skips. The checks distinguish shifting an
`always_known` declaration from giving the keyword an offset.

**2026-12-18 offset arithmetic.** Five new cases failed before the operators
existed. Layer 0 and the full suite then each passed 242 cases with no skips.
The checks cover signed steps, exact durations, zero and incompatible units.

**2026-12-18 availability expressions and references.** The two focused
test runs first failed at collection because the parser and resolver
were absent. Layer 0 and the full suite then each passed 235 cases with
no skips. The guide's fixed-duration examples resolved from metadata.
The monthly example still requires calendar support.

**2026-12-18 architectural layers and dependency depth.** Eight new cases
failed before the graph helpers existed. Layer 0 and the full suite each
passed 211 cases with no skips after implementation. The first run with
pytest's `importlib` mode failed to locate the helper. Package-relative
imports fixed it and all 211 cases passed in that mode too.

In a temporary copy, a Layer 0 chain reached depth 2. Adding a reverse
import reported the cycle. A separate five-layer project confirmed that
ordinary layer selection skips unrelated fixtures. Explicitly naming an
out-of-layer file can load its local `conftest.py` before the usage error,
so keep optional imports inside fixtures.

**2026-12-18 registry and schema displays.** The two guide checks and
three new tests failed before implementation. Layer 0 and the full suite
then each passed 185 cases with no skips. The checks cover terminal output,
pending imports, HTML escaping and field rules in the generated tables.

**2026-12-18 file hashing.** Layer 0 and the full suite each passed 182 cases
with no skips. File digests matched `sha256sum` for empty and binary files,
including a 16 MiB file with a short final chunk. Renaming preserved the
digest and appending one byte changed it.

**2026-12-18 configuration fingerprints.** Layer 0 and the full suite each
passed 180 cases with no skips. Three fresh Python processes with different
hash seeds produced the same digest for the nested model settings. The
known digest for the temperature example was checked with `sha256sum`.

**2026-12-18 test audit.** Layer 0 and the full suite each passed 172 cases
with no skips. Five non-callable inputs became one check for the correct
diagnostic. Existing schema tests already checked both success returns.
In a temporary copy, the suite caught all seven changes tried individually.
These disabled the callable, validator and name checks, made the rule mapping
or choices mutable, or changed the success return of either schema interface.

**2026-12-18 invariant review.** Layer 0 and the full suite each passed 162
tests with no skips. The [registry tests](../tests/utils/test_registry.py)
now distinguish equal callables from identical ones and check for stale
aliases after an import retry. The [schema tests](../tests/utils/test_schema.py)
check rule ownership, frozen fields, error snapshots and preservation of
nested inputs on success and failure.

**2026-12-18 invariant fixes.** Layer 0 and the full suite each passed 178
tests with no skips. The [registry tests](../tests/utils/test_registry.py)
cover all four combinations of nested registration and replacement during
metadata validation, successful retries and blank names. The
[schema tests](../tests/utils/test_schema.py) check that nested rules are
read-only and that changing a supplied choice list leaves the field intact.
See the [design decision](jrt-v3-design.md#registry-and-schema-invariants).

**2026-12-17 layer selection.** Layer 0 and the full suite each passed 158
tests with no skips. A temporary two-layer project verified that selecting
either layer skipped the other layer's test modules and local fixtures.
The first check let a conflicting explicit test path through. The revised
selector reports a usage error for that case.

**2026-12-17 selector change.** All 158 tests passed in the working tree,
including 88 interactive examples. The dataset example also built from the
YAML in the registry guide with `name="ERA5"` intact.

**2026-12-17 documentation review.** On Linux with Python 3.12.16, 150 tests
passed from the working tree and again with the package imported from a wheel
built in a temporary copy. Both runs had zero skips. Five of the tests cover
80 interactive examples in the README, guides and docstrings. Verification
from a fresh Git clone and on Windows remains pending.

| Kind | What it shows | Where | When it runs |
|---|---|---|---|
| unit (tier 1) | a leaf runs and computes what it states, on synthetic data | `tests/<package>/` | owning layer |
| guarantee | the data model keeps a promise of [Appendix A](datamodel-guide.md#appendix-a-acceptance-criteria-by-module) | [owning module's tests](../tests/datamodel/) | data model layer |
| layer | Explicit JRT imports form a DAG, follow package directions and keep protected leaves independent. | [layer tests](../tests/test_layers.py) | foundations |
| documentation | Public docstring, quick start and guide examples produce the expected results. | [documentation tests](../tests/test_documentation.py) | layer used by the examples |
| registry | each entry builds with fixtures for required arguments and its metadata matches the schema | `tests/test_registries.py` (later) | application registry integration |
| end to end | the contracts between packages hold (M1) | `tests/test_run.py` (later) | integration checks on a tiny table |
| tier 2 | results on a small real subset, labelled "not for conclusions" | an experiment folder | before a tier 3 run |
| tier 3 | reported results | an experiment folder | when a hypothesis is tested |

A test that needs an optional dependency starts with `pytest.importorskip`, so the suite runs
everywhere and says what it skipped (`python -m pytest -rs`).

---

## 6. Traps, and the way out of each

| Trap | Way out |
|---|---|
| Designing the next three layers on paper | build the first slice and let it correct the design |
| Coding an answer to an open question | a stub raising `NotImplementedError("open question N")` |
| A guarantee that will not pass | `xfail` with its reason and question; never weaken the guarantee |
| Changing two layers in one commit | one leaf per commit, with its tests |
| A general mechanism for one use | wait for the third real use (views and reshape will share code then) |
| Polishing figures before anything runs | plotting stops at its first slice until M1 |
| Reading a passing synthetic test as evidence | tier 1 shows the code runs; conclusions need tier 3 |
| A dependency slipping in | optional extras, pinned only once approved; tests skip without them |
| The map going stale | update the status column in the same commit as the leaf |

---

## 7. Reference only — what changed in the prototype (2026-12-16)

The table compares the earlier files with the prototype. Use it to identify cases to test in the new build.

| Was | Now |
|---|---|
| registry: an unknown option warned and was dropped | an error with the closest match; every problem at once; `resolve` checks without building and returns the options used |
| registry: `**kwargs` factories turned checking off | refused unless registered `open=True`; extras recorded |
| registry: re-registering the same function raised | allowed (same module and qualified name); a different function refused |
| `schema_version: 2`; one `anchor`; `missing` optional | `datamodel: 1`; `data_anchor` and `display_anchor`; `missing: none` explicit; `data_range`, `display_range` |
| `360` and `360.0` fingerprinted differently; provenance changed the fingerprint | numbers stored as floats; the fingerprint covers the description only |
| nested dicts in a model could be changed; `fill_value: 0` came back as -1 | frozen all the way down; only defaults are omitted |
| a variable outside every item set, `key` beside `items`: accepted | refused at construction, with every other reference problem at once |
| two fields could shift one variable twice; compound offsets failed without a name | one support per variable; the error names the variable; `check()` reports it |
| `select` with `[0, 360]` kept only 0 | a whole period selects everything |
| a difference took the last selector's availability; periodic differences wrapped silently | every input's availability combined (one event kept, two refused); wrapping only with `periodic: {var: wrap}` in the config |
| sequential colours started at `bounds` | config, then `display_range`, then a robust percentile; `bounds` only clips |
| y shared across columns of a row group | per (row group, column); positions and keys never differenced in a derived row; letters continue past z |
| six samplers | one `draw(key, box, n, method)` over a `Box` with an explicit measure |
| the SVD needed dask for everything | numpy paths for the exact fit and scores; dask only for the randomized fit |

The following prototype choices are historical. Check the current design before reusing them.

1. `Box.latitude` names the latitude dimension for the area measure (the design's Box had no
   such field), and a crossing box writes its points in the convention its ends use.
2. `latest()`: one event among inputs known by `t` gives the event; anything that one anchor
   cannot express is refused. Waiting on several anchors is the open question on availability.
3. `wrap` is the name given to the periodic treatment the earlier figure code always applied.
4. In a derived row, positions and keys are never differenced.
5. The registry's allowlist checks the module that calls `register` (so a library function can
   be registered from a jrt module), and has two kinds: `factory` and `function`.
6. `check()` returns its problems as a list with `.notes` for what it did not check; values
   outside `data_range` are counted there, not reported as problems.
7. `class_term_grid` and `GridConfig` are now `contrast_grid` and `ContrastGridConfig`;
   `spec_in_unit` is `converted_spec`; `symmetries()` is `domain_symmetries()`.
8. The spec field `inferred` is not part of datamodel 1; a file using it is refused with a
   pointer.
