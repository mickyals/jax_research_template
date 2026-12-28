# JRT v3 build and test map

## Current handoff

**Branch `v3-layer0` · Review step 7 · Layer 0 · Build step 2**

The executable data model is ready for review. A researcher can describe a
dataset, inspect it before opening any data, then bind observations and
read them by key. The [verification record](#5-testing-by-kind) covers
the working tree on 2026-12-20. It includes files absent from the last
commit. Check `git status --short --branch` before resuming.

### Next behaviour

**Next tutorial.** Build and execute `notebooks/tutorials/01_mnist.ipynb`
in the JRT kernel. The agreed layout is pending setup. Keep the supplied
ZIP at `data/mnist/archive.zip` for Git. Ignore only the optional extracted
copies at `/data/mnist/mnist_train.csv` and `/data/mnist/mnist_test.csv`.
Reserve `src/jrt/data/` for future Python code.

The supplied Kaggle listing identifies Dariel Dato-on's
[MNIST in CSV](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv),
version 2, as [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
It credits Joseph Redmon for the CSV conversion. The local ZIP matches
the listed filenames, 60,000 train and 10,000 test rows, 785 columns per
split and all ten test label counts. Its SHA-256 is
`f61368472600334d2f10d049df95f53d001bb0625eaa98de46b2bc5bbee2d636`.

Let the researcher inspect the declaration before opening the archive,
then select a split and row, compare two transposed pixels and reshape
one digit. Read the CSV members directly from the ZIP. Keep the path
editable and the full scan optional.

Start with [MNIST inspection](guides/datamodel.md#inspect-mnist-before-opening-a-file).
The two splits share a five-attribute preview. They have separate declared
item counts. Review the [representation invariants](datamodel-guide.md#representation-invariants)
and trace the test from the display to the declarations.

```bash
python -m pytest tests/datamodel/test_inspection.py -rs
```

Continue through the [six review examples](#layer-0-data-model) one
invariant at a time. For each, read the example, run the test, then trace
the code that enforces it. These examples already pass.

**Proposed next behaviour.** Use one digit to explore Views in step 6.
Declare how the 784 intensity columns correspond to grid positions.
Recover the same named value from a vector, an image and coordinate–value
pairs. Choose two transposed positions with different values to expose
an axis swap. Keep the label and source identity attached. How a researcher
declares the mapping remains open. Leave the interface to the first
consumer test under `tests/data/`.

### Which record to use

- The [walkthrough](guides/datamodel.md) pairs examples with code and tests.
  The [reference](datamodel-guide.md) defines the current guarantees and limits.
- The [design](jrt-v3-design.md) gives the research workflow and planned
  layers. Its data model sections still describe the earlier package.
  See [records to reconcile](#records-to-reconcile) before using them to
  plan a change.
- The [build order](#3-the-order-layer-by-layer) distinguishes implemented
  behaviour from proposals. [Section 7](#7-historical-records) preserves
  earlier measurements and prototype decisions.

## 1. How to use this map

Start with [the research workflow](jrt-v3-design.md#the-research-workflow).
Name the consumer, give one input and state what the researcher should
observe. Keep the three questions separate.

| Question | Who answers it? |
|---|---|
| What do I have? | The data model describes items, attributes, identity, relationships and positions. |
| How can I represent it? | A consumer chooses a representation. A learning View might arrange named values into channels. |
| What do I want to do with it? | The experiment chooses samples, roles, splits, transformations and evaluation. |

Apply parsimony when planning a leaf. Identify the fact or invariant the
current objects cannot express. For example, journeys already have rows
and keys. A network names their endpoints and reuses the same rows.

1. Read the callers, dependencies, tests and [decisions](jrt-v3-design.md#what-changed-since-design-v2-2026-12-11).
   Use `python tests/architecture.py` to see import order.
2. For new work, write one failing example and implement the behaviour.
   Run its layer's tests. For a review, reproduce the existing behaviour
   and try a counterexample.
3. If an [open decision](jrt-v3-design.md#15-open-questions) blocks a path,
   record the alternatives and consequences there. Use
   `NotImplementedError("open question N")` only on that path.
   Continue independent work.
4. [Record the decision once](../CONTRIBUTING.md#record-decisions-once).
   Update this map with the evidence, failures, verification limits and
   next behaviour.

## 2. Definition of done, for every leaf

- Document the [public API](../CONTRIBUTING.md#write-the-public-api-documentation)
  in NumPy style. Define symbols, shapes and units for numerical work.
  [Inspecting an object](../CONTRIBUTING.md#make-objects-easy-to-inspect)
  should leave its state unchanged and deferred work pending.
- Connect each [invariant](../CONTRIBUTING.md#connect-invariants-to-tests)
  to a named test. State who owns the inputs, which order matters, what
  the caller must supply and what a failed operation leaves unchanged.
  Check each parameter case for a [distinct failure mode](engineering.md#maintaining-the-test-suite).
- Check the leaf's contract and its callers. For the data model, start
  with [guarantees and tests](datamodel-guide.md#guarantees-and-tests).
  Give any expected failure a reason and the open question blocking it.
- Run the working example and [documentation tests](../tests/test_documentation.py).
  Update the guide or README and record [public renames](../CONTRIBUTING.md#renaming-a-public-term).
- Run [the layer checks and full suite](#5-testing-by-kind). Check cycles,
  import direction and independent leaves. Review third-party restrictions
  separately. Get approval before adding dependencies.
- Record what passed, failed, skipped or remains unverified. Update the
  handoff and the design decision table as needed. Follow the
  [clean checkout procedure](../CONTRIBUTING.md#verify-a-handoff) before
  calling a milestone reproducible.

## 3. The order, layer by layer

Build steps identify work. Layers constrain imports. A consumer can use
a verified part of a layer while other work in that layer remains open.

```text
                 Munzner's data abstraction
                             |
                  executable data model
                             |
         +-----------+-------+-------+------------+
         |           |               |            |
        ML        plotting       statistics    scientific
                                               computing
```

**M1 is the first planned end-to-end ML check.** Fit ridge regression on
a small in-memory table. Compare the closed-form and iterative fits using
the same inputs and objective. Repeat the run from its record. This checks
the training workflow. Each other consumer needs its own evidence.

```text
implemented    declare table -> bind rows or columns -> read by key
                                                           |
proposed       inspect sample and batch <------------------+
                         |
               fit and evaluate -> record outcome -> replay
```

| Step | Area | Progress and completion check |
|---|---|---|
| 0 | Repository | **Partly verified.** Source and wheel tests pass. Clean checkout, dependency lock and Linux and Windows CI remain open. |
| 1 | [Utilities](#layer-0-utilities) | **Verified** for registry, schema and hashing. Application registry integration follows its first caller. |
| 2 | [Data model](#layer-0-data-model) | **Verified** for declarations, binding, validation and access within the current API. Review the invariants next. |
| 3 | Maths | **Planned.** Check numerical primitives against known answers as consumers need them. Reproduce six sampling methods with `draw`. |
| 4 | Operations | **Planned.** Select observations and inspect their identities and attributes. Revisit the owner of each operation with its first caller. |
| 5 | Plotting | **Planned.** Reproduce the class-term figure from configuration using a field map and contrast preset. |
| 6 | Data | **Proposed next implementation.** Preserve observations across Views, then follow a keyed item into a sample and batch. Check shapes, order and resumption. |
| 7 | ML | **Planned.** Compare ridge procedures with a linear model, squared loss and L2 penalty. Reject incompatible choices. |
| 8 | Run | **Planned.** Run M1 from a notebook, log success or failure to a folder and replay from the record. |
| 9 | Reuse | **Planned.** Change one representation or compatible model while keeping the source fixed. |
| 10 | Reproduction | **Planned.** [Reproduce an existing cyclone_jax configuration](jrt-v3-design.md#87-reproduction-before-new-experiments) before new research experiments. Trace each difference to a documented fix. |

### Checks on reuse

| Vary one choice | What the check establishes | Evidence |
|---|---|---|
| Supply rows or aligned columns in different orders | The same explicit key returns the same reading across all six permutations of three items. | [Verified](../tests/datamodel/test_access.py) |
| Follow a journey as a link | Network traversal and table lookup use the same bound journeys. | [Verified](../tests/datamodel/test_dataset.py) |
| Describe two arrays as separate scalars or as a vector | The declaration supplies component order. The arrays can stay unchanged. | [Verified](../tests/datamodel/test_spatial.py) |
| Change the forecast cutoff | A reading published at 09:15 is excluded at 09:05 and eligible at 09:15 under the example study rule. | [Verified example](../tests/datamodel/test_dataset.py) |
| Repack a stored array | Updating its mapping preserves logical values and configured channel order. | Proposed |
| Read an image as a grid or a vector | Recover the pixels, item identity and label. | Proposed MNIST example |
| Change a compatible model or register a study component | Reuse the data, split, preprocessing and evaluation. | Proposed |
| Reorder predictions | Match predictions to source items by key. Detect missing, repeated or extra predictions before scoring. | [Manual pairing example](guides/datamodel.md#reuse-a-reading-across-consumers). Evaluation code is pending. |

## 4. Implemented and planned work by layer

### Layer 0 utilities

The [architecture checks](../tests/architecture.py) protect four independent
leaves from JRT imports. Three are utilities. The fourth is `datamodel.attribute`.

| Module | Verified behaviour | Later work |
|---|---|---|
| [Registry](../src/jrt/utils/registry.py) | [Registration and replacement](../tests/utils/test_registry.py), [discovery and lookup](../tests/utils/test_registry_discovery.py), [resolution and builds](../tests/utils/test_registry_build.py) | Exercise application registries with their real factories. |
| [Schema](../src/jrt/utils/schema.py) | [Nested validation, rule ownership and diagnostics](../tests/utils/test_schema.py) | Check experiment configuration in step 8. |
| [Hashing](../src/jrt/utils/hashing.py) | [Configuration fingerprints and file digests](../tests/utils/test_hashing.py) | Define what a dataset fingerprint covers when persistence is designed. |

Defer `utils/parallel.py` until a CPU workload shows BLAS thread contention.

### Layer 0 data model

The [public package](../src/jrt/datamodel/__init__.py) implements the
following examples from the [walkthrough](guides/datamodel.md). Read
them in teaching order. The dependency order is in [§5](#5-testing-by-kind).

| Review | Invariant to trace | Tests to run |
|---|---|---|
| 1. [Attribute](../src/jrt/datamodel/attribute.py) | An ordinal attribute keeps its declared ranking even if the caller clears the list of levels. | [`test_ordinal_levels_are_owned_and_checked_without_sorting`](../tests/datamodel/test_attribute.py) |
| 2. [Table](../src/jrt/datamodel/table.py) | Every item has an identity. By default two equal rows have distinct indices. An explicit key names distinct columns in lookup order. | [`test_table_owns_names_and_derives_roles_in_order`](../tests/datamodel/test_table.py) and [`test_index_distinguishes_equal_rows_and_result_does_not_alias_source`](../tests/datamodel/test_access.py) |
| 3. [Dataset](../src/jrt/datamodel/dataset.py) | A static archive may contain a time-varying table. Inspect the item, columns and key without scanning observations. | [`test_archive_description_needs_no_observations`](../tests/datamodel/test_dataset.py) |
| 4. [Access](../src/jrt/datamodel/access.py) | A missing key raises `KeyError`. A repeated matching key raises `ValueError` even when the first match looks valid. | [`test_sparse_keys_do_not_require_cartesian_coverage` and `test_duplicate_key_never_selects_a_winner`](../tests/datamodel/test_access.py) |
| 5. [Network and Tree](../src/jrt/datamodel/network.py) | Links have their own identity. A triangle and an isolated node have the right edge count for a tree but fail connectivity. | [`test_parallel_journeys_directed_loops_and_isolates` and `test_tree_needs_more_than_an_edge_count`](../tests/datamodel/test_network.py) |
| 6. [Grid, Field and Geometry](../src/jrt/datamodel/spatial.py) | Field arrays cover the ordered grid. A coastline needs only ordered positions. | [`test_full_check_descends_every_branch` and `test_field_and_open_polyline_without_dummy_measurements`](../tests/datamodel/test_spatial.py) |

**Where checks happen**

- Construction snapshots declarations and checks references. The
  [inspection tests](../tests/datamodel/test_inspection.py) exercise
  notebook and terminal summaries without a scan. Only observations
  can establish whether explicit keys are unique or a declared count holds.
- `bind()` borrows already accessible sources. The caller keeps them open,
  repeatable and stable during each operation. The implicit row index
  identifies an item within that snapshot. Independently reordering
  one column can break alignment even when lengths match.
- `items()` scans in source order. `at()` can stop at a requested row index.
  An explicit lookup scans for a second match. The bound dataset's
  `check()` validates individual parts before relationships and stops
  at the first violation. See
  [binding, validation and retrieval](datamodel-guide.md#binding-validation-and-retrieval).

**Current limits and deferred checks**

| Need | What remains open |
|---|---|
| Read a dataset from a location | A caller currently supplies open sources. File adapters, packed array mappings, YAML round trips and provenance need separate checks. |
| Read one image and its label | Table cells are scalar. `Grid.shape` gives the number of sample points along each axis. Image–label alignment and variable clip lengths remain open. |
| Extend spatial coverage | The package handles uniform point samples and open polylines. General meshes, tensor bases and interpolation need a concrete consumer. |
| Interpret units or time | Unit strings and temporal attributes describe the source. Automatic conversion, calendar arithmetic and study-specific eligibility require separate decisions. |
| Transform observations | Selection, arithmetic, reduction, complex values, reversible reshape and reconstruction remain planned. Test identity, units and ordering with each operation. |

#### Records to reconcile

The [migration table](guides/datamodel.md#moving-from-the-previous-jrt-declarations)
covers the former `Spec`, `ItemSet`, `Model`, `Graph` and timing declarations.
The proposed image-axis test and numbered Appendix A checks belonged to that API.
The local archive under `old-dir/v3-layer0-reference/` is ignored by Git.
No active test or handoff step depends on it.

- Update the [design decision table](jrt-v3-design.md#what-changed-since-design-v2-2026-12-11),
  package tree, §4.4, [contracts](jrt-v3-design.md#5-contracts-between-packages)
  and migration notes to reflect the public declarations and bound access.
  In particular, the planned `Loaded` interface predates `Dataset.bind()`.
- Revisit [questions 18–24](jrt-v3-design.md#15-open-questions). Table
  identity and stored endpoint checks have working examples. File layout,
  cross-source alignment and array-valued items remain separate issues.
  Preserve the question numbers when reconciling them.
- Parsimony informs this review. The [engineering principles](engineering.md)
  currently end at E14. Their text and the design's §2.1 mapping still
  need to record the agreed principle.

### Planned maths and geoscience modules

Maths belongs to Layer 0. Geoscience belongs to Layer 1 and may use maths.
These are proposals from the [design](jrt-v3-design.md#41-maths-layer-0).

| Area | First check or dependency |
|---|---|
| `maths/linalg.py` | Check decompositions against known answers. |
| `maths/sampling/box.py` and `domain.py` | Verify bounds and compare the six samplers once JAX is approved. |
| `maths/stats.py` | The circular mean of 350° and 10° is 0°. Merged moments should match a single pass. |
| MCMC and Langevin sampling | Question 12 concerns their use. Check a chain against a known normal distribution. |
| Spectral methods | Scope remains open in question 15. |
| `geoscience/` | Check the 45° example for `(1, 0, 1)` and its round trip. Revisit historical issues 4 and 15. |

### Layer 1 plotting

Reproduce the contrast figure with a frame, scales, field map and preset.
Check that a panel mean uses only its own cell and that the camera honours
the configured 3D angles. A later example pairs a 3D cell with a map.
Other marks and presets follow the first working figure.

### Layer 2 data and ML

The two packages develop independently. Neither imports the other.

| Planned area | Check |
|---|---|
| `data/items/` | Preserve station and hour `(7, 1)` with the `282.0` K reading from the [lookup test](../tests/datamodel/test_access.py). Later, compare a video window with its source frames. |
| `data/views/` and `data/module.py` | Inspect a sample and batch against declared shapes. Preserve channel order across storage changes. |
| Fitted transformations | Fit on training data only. For SVD, check reconstruction after reversible reshape. |
| Pipeline and stores | Check resumption order, grid frames, Zarr access and the [Grain portability cases](jrt-v3-design.md#77-where-it-runs). |
| `ml/` | Compare ridge fits first. Follow with optimisers, networks, evaluation and checkpoint recovery. The Flax interface remains open in question 17. |

### Layers 3 and 4

For `run/`, start with configuration, runner, folder logger and replayable
record for M1. Training figures, wandb and Optuna journal storage follow.
Use the [experiment template](../experiments/README.md) for study records.
Later comparisons include SVD, other architectures, virtual points and
residual costs. Keep the reproduction check in step 10 before new studies.

## 5. Testing, by kind

### Verification on 2026-12-20

**Verified in the working tree** on Linux with Python 3.12.16 and pytest
9.2.0, based on `aa239f9`. These are tier 1 results. The commands overlap.

| Check from the repository root | Result |
|---|---|
| `python tests/architecture.py` | All implemented packages are in Layer 0. The data model depths appear below. |
| `python -m pytest tests/datamodel -q` | 118 passed |
| `python -m pytest tests/test_documentation.py -k datamodel -q` | Both data model pages passed. The filter deselected 12 other cases. |
| `python -m pytest --layer 0 -rs` | 326 passed |
| `python -m pytest -rs` | 326 passed |
| [Offline wheel check](../CONTRIBUTING.md#check-the-wheel) | 326 passed with the library imported from a wheel built from a temporary copy of the working sources. |

No failures, skips or expected failures occurred in these runs.
The full suite comprises 118 data model cases, 172 utility cases,
22 [layer checks](../tests/test_layers.py) and
14 [documentation checks](../tests/test_documentation.py). The earlier
448-case suite exercised the previous package. Its results remain in
[the historical record](#7-historical-records).

**Inspection review.** The earlier suite passed 313 cases. Five initial
inspection cases failed on missing metadata and displays. Six invalid-input
cases also accepted an unsupported keyword error, so they now start from a
valid declaration and test replacement. A later run failed one documentation
case because the dataset example relied on an implicit import of `Attribute`.
An explicit import fixed it. The supplied MNIST CSVs passed a full check
of 60,000 and 10,000 rows. Firefox rendered the HTML output. A live
JRT kernel (ipykernel 7.4.0) returned plain text and HTML for the dataset,
bound dataset, table and label. Reading the first training row directly
from the ZIP yielded label 5 and intensities 3 and 0 at `6x13` and
`13x6`. The Jupyter frontend remains unverified. The tests require no downloads.

**Packaging check.** The wheel contained all 13 Python files under
`src/jrt/`. With site packages disabled, all 222 interactive examples
from the wheel's docstrings, README and guides passed. In the wheel run
with YAML imports blocked and third-party pytest plugin discovery
disabled, all 326 cases passed. [Package metadata](../pyproject.toml)
still requires PyYAML. The current suite exercises no YAML reader.

| Dependency depth within Layer 0 | Data model modules |
|---|---|
| 0 | `attribute`, `_display` |
| 1 | `table`, `spatial` |
| 2 | `network` |
| 3 | `access` |
| 4 | `dataset` |
| 5 | `jrt.datamodel` public exports |

**Unverified environments** include a clean checkout, a fresh Python
environment and Windows.
The rebuild includes untracked modules, tests and the walkthrough. A clone
of `aa239f9` alone cannot reproduce this record. M1 remains unverified.

### Choosing the checks

Use [layer selection](../CONTRIBUTING.md#test-one-layer-at-a-time) for
focused feedback. Run dependent layers when shared contracts change and
the full suite before closing a leaf. Optional dependency tests use
`pytest.importorskip` so missing dependencies appear in `-rs` output.

| Evidence | What it can establish |
|---|---|
| Tier 1 | Unit, documentation, architecture and synthetic integration tests check specified behaviour. Future integration checks include application registries and M1. |
| Tier 2 | A small real subset can reveal problems with a study. Label the results “not for conclusions”. |
| Tier 3 | The full evaluation supports reported research conclusions. Record failures and keep evaluation choices fixed. |

## 6. Traps and how to avoid them

| Trap | Check |
|---|---|
| Treating a declaration as proof about observations | Supply a duplicate key or unknown endpoint and run `check()`. |
| Mistaking a row index for a persistent identifier | Reorder two rows and compare lookup by index with lookup by explicit key. |
| Confusing a temporal key with a live source | Inspect the time-varying table in a static archive. |
| Encoding study decisions in a shared dataset | Use the same source in two studies with different roles or cutoffs. |
| Building a general mechanism before seeing a need | Identify one concrete consumer and the invariant it needs. |
| Treating an old result as current | Rerun the check on the working tree and record its scope in the same change. |

## 7. Historical records

The following records preserve earlier results, including failed checks.
Module names, counts and open questions refer to the versions tested.
Use [§5](#5-testing-by-kind) for the active suite.

<details>
<summary>17–19 December 2026 · Foundation and previous data model verification</summary>

**2026-12-19 test organisation.** All 276 test functions remain. The 114
registry cases now run in three modules. Run them together with
`python -m pytest tests/utils -k test_registry -rs`. The item-set key
test retains an integer and a nested list as invalid names. Removing
the float and complex examples reduced the suite from 450 to 448 cases.
Layer 0 and the full suite each passed all 448 on Linux with Python
3.12.16, with no failures, skips or expected failures.

**2026-12-19 review step 7, grid dimensions.** Tier 1 in the Linux working
tree with Python 3.12.16, based on `aa239f9`.

- The structure tests first failed
  at collection on the missing `Grid` import. All 33 now pass. The
  model test uses a recording subclass
  of the built-in grid to check shared pixels and read-only validation.
- An independent check covered all 341 sequences of zero through four
  names drawn from four axes. Failed replacements for repeated dimensions
  and missing or invalid item-set names preserved the original model.
- Without site packages, 85 guide and 12 structure examples passed.
  Layer 0 and the full suite each passed 450 tests with no failures,
  skips or expected failures. Coordinate mappings, physical array checks,
  views and a clean checkout remain unverified.

**2026-12-19 review step 7, named structures and trees.** Tier 1 in the
Linux working tree with Python 3.12.16, based on `aa239f9`.

- The genealogy test first failed on the missing `structures` argument.
  After integration 439 tests passed. The first tree test failed at
  import until `Tree` existed. A replacement test exposed an error
  missing the structure name. The model now includes the name and chains
  the validator's error.
- Model tests exercise spatial and
  temporal declarations over the same pixels. A separate station tree
  test moves an endpoint while preserving catalogue coverage and checks
  that the original survives the failed replacement. Tree tests
  check frozen endpoints and rejection of direction.
- Without site packages, 82 guide, 10 structure and 8 model examples
  passed. Five YAML blocks with `structures` parsed with `safe_load`.
  Manual construction from the genealogy example passed.
- Architecture puts `structure` at depth 2 and `model` at 3 in Layer 0.
  Layer 0 and the full suite each passed 442 tests with no failures,
  skips or expected failures. Built-in grids, views, whole-model YAML
  round trips, actual data checks and a clean checkout remain unverified.

**2026-12-19 review step 7, through standalone `Graph`.** Tier 1 checks in
the Linux working tree with Python 3.12.16, based on `aa239f9`.

- The first test failed at collection because `Graph` was missing. The
  structure suite now passes 23
  cases, including the two abstract parent checks. The ownership test
  caught a constructor that cleared the caller's list after copying it,
  which the earlier order check missed.
- The first fault-injection scripts missed two ways tests can fail.
  A non-boolean default raised `TypeError` before the direction assertion.
  Changing how names were checked also changed which name appeared in
  the error. After accounting for these failures, the reruns caught all
  seven catalogue faults, including checking endpoints against the whole
  catalogue. Both valid link layouts passed.
- Guide §8.4 runs without data. With site
  packages disabled, all 78 guide and 8 structure docstring examples passed.
  Separately, the illustrative YAML parsed with `safe_load` and its fields
  passed manual construction and graph validation.
- Architecture checks place `structure` and `model` at depth 2 in Layer 0.
  Layer 0 and the full suite each passed 432 tests with no failures, skips
  or expected failures. Automatic structure validation, whole-model YAML
  round trips, checks on stored values and a clean checkout remain unverified.

**2026-12-19 review step 7, through abstract `Structure`.** Verified in the
working tree on Linux with Python 3.12.16, based on `96ca2e4`. Earlier
counts below describe earlier stages of the rebuild.

- Three checks first failed on missing `ItemSet.membership`. Three more
  exposed the special handling of `t`. Four exposed the old role argument.
  Item-set tests now cover immutable
  snapshots, name checks, disjointness and replacement. Spec tests
  cover the single required value type and reject an old positional role.
- `test_orphan_variable` first failed
  because `Model` rejected `items`. A separate exhaustive check on four
  names compared each possible catalogue and two possible memberships
  with set equality. All 4,096 cases agreed (256 accepted, 3,840 rejected).
- All 408 cases passed before and after moving `ItemSet`. The new abstract
  tests first failed to import `structure.py`. With only `ABC`, both
  instantiation checks failed. Adding `@abstractmethod` fixed them.
  The executable example exercises a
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
their representation invariants in Notes. Timing tests
check frozen records. Catalogue tests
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
tests with no skips. The [registration tests](../tests/utils/test_registry.py)
distinguish equal callables from identical ones. The [discovery tests](../tests/utils/test_registry_discovery.py)
check for stale aliases after an import retry. The [schema tests](../tests/utils/test_schema.py)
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

</details>

### Prototype decisions from 16 December 2026

The table compares the earlier files with the prototype. Use it to identify cases to test in the new build.

| Before the prototype | In the prototype |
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
