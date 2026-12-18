# jrt v3: the build and test map

This map tracks the fresh build started on 2026-12-17 on `v3-layer0`. The December 16
prototype is a reference. Its test results and implementation choices are historical (section 7).
Use [the design](jrt-v3-design.md) for contracts and [the guide](datamodel-guide.md) for guarantees.

**Current work on v3-layer0.** The package configuration, registry, schema and initial
import checks are in place. Follow the [contributor guide](../CONTRIBUTING.md) to run
the tests and update the documentation. The [registry](guides/registry.md) and
[schema](guides/schema.md) examples run without NumPy or JAX.

**Next leaf after this review** is `utils/hashing.py`. Start with two dictionaries
containing the same items in different insertion orders. They should produce the
same fingerprint (design §4.2). Add the file to the Layer 0 import checks as it lands.

**Registry selector resolved.** Use `_target_` to select a registered entry at
the root or in a component. A constructor can now receive its own `name`.
See the [migration example](guides/registry.md#give-a-dataset-its-own-name)
and [decision](jrt-v3-design.md#registry-selection).

Use **next** for the immediate task, **later** for queued work, **Open** for a pending decision
and **built** when the checks in section 2 pass. Record any untested paths explicitly.

---

## 1. How to use this map

1. Work down the layers. A layer only starts once the one below it has the leaves it needs and
   their tests pass. The layer test should reject imports that violate design §3.
2. In each layer, take the **first slice** before the rest (section 3). The slices together
   make the first end-to-end run, which tests the design better than any review.
3. For each leaf, write the test, write the code and run its layer's tests.
   Use `python -m pytest --layer 0 -rs` for the current utilities. Record the
   scope and outcome in this map before committing.
4. When a leaf needs a decision that is not made, stop at a stub that raises
   `NotImplementedError("open question N")`, add the question to the design, and move on.
5. A test on synthetic data shows that code runs and computes what it states (tier 1). It never
   validates a design or evaluation choice (commandment 7).

## 2. Definition of done, for every leaf

- Public API docstrings follow the [NumPy-style convention](../CONTRIBUTING.md#write-the-public-api-documentation).
  Define symbols, shapes and units for numerical code.
- A working example covers the user-facing behaviour. Run the documentation tests
  and update the relevant guide or README when the workflow changes.
- The leaf's tests from section 4 of the design, passing; the guarantee tests it owns (appendix A
  of the guide), passing or marked `xfail` with the open question that blocks them.
- `tests/test_layers.py` passing: no upward or sideways import, no jax outside its places.
- No dependency added without your approval; an optional one makes its tests skip cleanly.
- This map's status updated; a decision made on the way recorded in the design's "What changed"
  table.

---

## 3. The order, layer by layer

The design's build order (section 13) is the backbone. **Proposed:** within it, build the thin
slice of each layer marked "first slice" below, reach one end-to-end run (milestone M1), then
widen each layer. A full layer before anything runs is where builds get stuck.

| Step | Layer | First slice | Then | Done when |
|---|---|---|---|---|
| 0 | repository | Packaging configured. Initial Layer 0 import checks pass. | Fresh-clone check, lock file and CI on Linux and Windows | build a wheel and run the tests on a fresh clone |
| 1 | `utils/` | Registry and schema implemented. Hashing is next. | Parallel utilities | a typo fails with the closest match and a module off the allowlist is refused |
| 2 | `datamodel/` core | available, spec, structure, model, io, then loaded | units once question 1 is settled | appendix A passes (A15, A18 aside), examples round-trip without NumPy, loaded data passes its checks |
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

### Layer 1a: `utils/`, `maths/`, `geoscience/`

The current tests call the independent utility files **Layer 0**. They check
`registry.py` and `schema.py` for static imports of any JRT module, including
relative imports. The broader design groups these files under layer 1a.
The full set of planned import boundaries is still pending.

| Leaf | Status | From | Tests | Next |
|---|---|---|---|---|
| `utils/registry.py` | built | v3 rewrite | [registry tests](../tests/utils/test_registry.py) | Add integration checks when application registries exist. |
| `utils/hashing.py` | next | new | `tests/utils/test_hashing_parallel.py` (planned) | Check key order and repeatability across processes. |
| `utils/parallel.py` | later | new (on threadpoolctl) | same file | |
| `utils/schema.py` | built | v3 implementation | [schema tests](../tests/utils/test_schema.py) | Used for registry metadata validation. Experiment configuration follows in step 8. |
| `maths/linalg.py` | later | `decompose.py` | `tests/maths/test_linalg.py` | |
| `maths/sampling/box.py` | later | `spatial.py` bounds | `tests/maths/test_box.py` | |
| `maths/sampling/domain.py` | later | `spatial.py`, six samplers in one | `tests/maths/test_domain.py` (needs jax) | run the tests once jax is approved |
| `maths/stats.py` | later | `StatsAccumulator` maths | circular mean of 350 and 10 is 0; merged moments equal one pass | needed by fitted statistics (step 6) |
| `maths/sampling/mcmc.py`, `langevin.py` | later | your code (not read) | a chain recovers a normal's mean and variance | their use is question 12 |
| `maths/spectral.py` | Open | | | question 15 |
| `geoscience/` | later | jrt `geoscience/` | 45 degrees from (1, 0, 1); round trip | fix issues 4 and 15 |

### Layer 1b: `datamodel/`

Start with the catalogue entry in [guide §3.1](datamodel-guide.md#31-reading-the-model-as-a-catalogue-entry).
The following checks are planned for this rebuild.

1. In an environment without NumPy or table libraries, read the §8.2 model YAML
   with no dataset present. Reject a reference to an undeclared item set. For the valid
   model, show the variables, roles, units and effective availability in a table.
2. Change the decision time in the notebook preview from `t` to `t+1M`. Only `volume`
   and `pnl` become newly eligible. Verify that the original model stays unchanged
   and the preview never opens a store.
3. For [guide §3.2](datamodel-guide.md#32-finding-a-variable-in-the-data), resolve the
   same temperature and pressure values from packed and named arrays. Reject an
   out-of-range index and a coordinate vector of the wrong length. The layout syntax
   awaits design question 18. The catalogue work can proceed independently.

| Leaf | Status | Guarantees | Next |
|---|---|---|---|
| `available.py` | later | A11; footprints | the comparison of two time variables (Open) |
| `spec.py` | later | A2, A14 | `calendar`, if decided (question 2) |
| `structure.py` | later | A1, A3, A10, A12 | `origin` is Proposed in the guide: confirm |
| `model.py` | later | A7, A9, A13 | inspect the catalogue and compare eligibility at two times |
| `io.py` | later | A3, A4, A8, A19 | preserve mappings on round trip, vary layout alone and then vary the unit to check fingerprint scope |
| `loaded.py` | later | A5, A6, A14 | accept NumPy directly and test named arrays and lazy access with approved backends |
| `units.py` | later | A18 (expected failure with plain pint) | question 1: the parser; A18 should then pass |
| `ops/select.py` | later | A16 | `isel`, `where` |
| `ops/arith.py` | later | A17 | `convert`, `scale`, `anomaly`, `difference` as operations on pairs, with provenance steps |
| `ops/reduce.py` | later | A15 | needs question 9 (cyclic treatment) for periodic variables; ordinary variables first |
| `ops/complex.py` | later | | the phase of i is pi/2, period 2 pi |
| `ops/reshape.py` | later | | `unflatten(flatten(x))` returns x and its model; views will be built on it |
| `ops/reconstruct.py` | later | | all modes rebuild a row in their span (needs reshape) |

### Layer 1c: `plotting/`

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
the utility tests, their import checks and their documentation examples.
Layer 0 is the only implemented level so far. Each new level gets a separate
entry in [the pytest layer map](../tests/conftest.py). See the
[testing guide](../CONTRIBUTING.md#test-one-layer-at-a-time).

Run dependent layers when their shared contracts change. Use
`python -m pytest -rs` for an integration check across all layers.
Layers group code by dependency. Research tiers describe the strength of
the evidence and are independent of the test selection.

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
| guarantee | the data model keeps a promise of the guide's appendix A | `tests/datamodel/test_guarantees.py` | data model layer |
| layer | Layer 0 has no static imports from JRT. Extend coverage as packages land. | [layer tests](../tests/test_layers.py) | owning layer |
| documentation | Public docstring, quick start and guide examples produce the expected results. | [documentation tests](../tests/test_documentation.py) | layer used by the examples |
| registry | every entry builds from its defaults and its metadata matches the schema | `tests/test_registries.py` (later) | application registry integration |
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

Choices made in the rebuild that the design did not settle, to confirm or change:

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
