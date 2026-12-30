# Contributing to JRT

Start with the [quick start](README.md#try-a-custom-loss) and the
[build map](docs/build-map.md). The map tracks implementation. The
[design](docs/jrt-v3-design.md) records package boundaries and decisions,
including proposals that have no implementation yet.

## Extend the template

You decide where an implementation belongs in your copy of JRT. These labels
distinguish the constraints of a JRT interface from choices you can adapt
to your research.

**Required** — When a configuration selects a component through `_target_`,
register it under a unique name and follow the
[registry's contract](docs/guides/registry.md#separate-the-experiment-settings-from-the-data).
In a function registry, put runtime inputs first in contract order so
positional calls preserve their meaning. Declare configurable parameters explicitly. If the registry has a module
allowlist, the module calling `register()` or `replace()` must be on it.
Follow the [package import directions](docs/jrt-v3-design.md#3-layers-and-the-tree).
Shared library code must remain independent of individual experiments.
Follow the [dataset independence rule](docs/jrt-v3-design.md#keep-dataset-choices-in-declarations).
For a reader or other shared operation, exercise a second catalogue with
different names and verify the results by key.

**Recommended** — Start a new idea alongside the experiment that motivates
it. For a loss that gives more weight to errors in intense tropical cyclones,
you might use this layout.

```text
experiments/tropical_cyclones/intensity/
    README.md
    configs/
    losses.py
    notebooks/
```

Test the loss against a hand-calculated example and record the comparison
with your baseline in the [study README](experiments/README.md#copy-this-outline-into-the-study-readme).

**Optional** — Move code into the shared library when you find it useful
outside the study. For example, the weighting formula might work for many
datasets while the wind speed thresholds depend on this study. You could
move the formula and its tests together, keeping the thresholds in the
experiment configuration. The planned v3 home for shared losses is
`src/jrt/ml/costs/losses.py`. A loss that works well for just this study
can stay in the experiment.

## Work on one behaviour

1. Pick one observable behaviour. For example, misspelling `weight` should
   suggest the correct name before a factory runs.
2. Put the smallest failing example in the matching test module. Include a
   valid input so a check that rejects everything cannot pass.
3. Implement the behaviour where it belongs. For a library change under
   `src/jrt/`, respect the import boundaries. Keep the registry and schema
   independent. For example, pass a schema as a validator from the calling
   code. The registry only needs to know how to call it.
4. Update the public docstrings and the example that teaches the behaviour.
5. Run the checks, record the result and review the changes together.

## Test one layer at a time

From the repository root in an active Python 3.12+ environment, install the
test and training extras with `python -m pip install -e ".[test,training]"`. Choose the smallest
scope that covers the behaviour you changed.

| Scope | Command |
|---|---|
| One file | `python -m pytest tests/utils/test_schema.py -q` |
| Inspect package layers and module depths | `python tests/architecture.py` |
| List Layer 0 tests without running them | `python -m pytest --layer 0 --collect-only -q` |
| Alias and replacement checks | `python -m pytest --layer 0 -k "alias or replace" -v` |
| Documentation examples | `python -m pytest tests/test_documentation.py -q` |
| Layer 0, including its import checks and examples | `python -m pytest --layer 0 -rs` |
| Layer 1 evidence declarations | `python -m pytest --layer 1 -rs` |
| Layer 2 readers, numerical training and evaluation | `python -m pytest --layer 2 -rs` |
| Layer 3 host jobs, tied state, checkpoints and runtime imports | `python -m pytest --layer 3 -rs` |
| Layer 4 declarations, end-to-end studies and fresh-process recovery | `python -m pytest --layer 4 -rs` |
| All layers | `python -m pytest -rs` |
| Supplementary checks on tracked datasets | `python -m pytest tests/real_data -v` |

A layer run selects exactly one level. Higher layers can call lower-level
code without rerunning the lower layers' tests. When a shared interface
changes, also check the layers that use it. The full suite remains available
for integration checks.

Layer 0 contains `utils`, `maths` and `datamodel`. Within it, `maths` can
import `utils` and `datamodel` can import both. A module's depth follows
its imports. The [design example](docs/jrt-v3-design.md#3-layers-and-the-tree)
shows how two Layer 0 modules can have different depths.

The [graph check](tests/architecture.py) discovers Python files under
`src/jrt`. For an agreed library package, add its layer to `LAYER_PACKAGES`
and its permitted direct dependencies to `ALLOWED_IMPORTS`, including those
in lower layers. The check counts distinct package edges separately from
permissions. For example, `jrt.run` can import `jrt.utils`. An import of
`jrt.ml` fails even when the modules have a valid dependency order.
See the [two independent ARC-01 checks](tests/acceptance/test_arc_01.py).

When converting a module such as `run.py` into a package, remove the old
module as part of the move. The guard reports both paths if `run/` contains
Python source alongside `run.py`. A directory containing only data is fine.
Add a module to `INDEPENDENT_LEAVES` only when it must remain free of JRT
imports. The [repository test](tests/test_layers.py) also checks package
initialisers, protected leaves and explicit imports of experiment code.
Dynamic imports and third-party dependencies need separate review.

Place tests under `tests/<package>/`. [Pytest](tests/conftest.py) uses the
same package map and enables a layer once it has tests. Assign standalone
files individually in `STANDALONE` using paths relative to `tests/`, such
as `acceptance/test_arc_01.py`. An unassigned file can run in the full suite
and disappear from every layer run. Pytest uses `importlib` mode so files
in two different packages can share a basename. It skips other layers
before importing their test modules.
An unknown layer or an explicit test path outside the selected layer raises
a usage error. Pytest may load the `conftest.py` of an explicitly named
path before this check, so import optional libraries inside fixtures.
A test spanning several layers belongs with the highest layer it needs.

The [real-data checks](docs/build-map.md#supplementary-dataset-checks)
are opt-in so scanning the archive stays separate from the default suite.
Use an explicit path, for example `python -m pytest tests/real_data --layer 0 -v`.
Assign each new file in that directory to its highest layer in `STANDALONE`.
Run from the checkout with the tracked files present. A missing or changed
snapshot should fail visibly. Keep Phase 3 fixtures and counts independent.

## Write the public API documentation

Use NumPy-style docstrings for public classes, methods and functions.
Start with one sentence about what the caller can do. Include only the
sections that help a caller use the object correctly.

| Section | What to include |
|---|---|
| `Parameters` | Accepted types, defaults, and the meaning of omission or `None` |
| `Returns` | Type, meaning and whether the caller gets a copy or shared state |
| `Raises` | Likely exceptions and what causes them |
| `Notes` | Constraints, side effects, formulas, and when work actually runs |
| `Examples` | A short executable example with a checkable result |

For numerical code define each symbol, shape, axis order and unit. Explain
which assumptions affect the result. Put constructor parameters on the class.
For an example, read [Field](src/jrt/utils/schema.py) or use
`help(Field)` after importing it.

The [documentation tests](tests/test_documentation.py) use Python's
`doctest`. Use a `pycon` fence for a guide, with `>>>` for input,
`...` for continuation lines and the exact expected output below.
Leave a blank line before the closing fence. Each page starts fresh.
Examples on the same page share a session. Test higher-layer examples in
the package that owns them. The [experiment guide check](tests/experiment/test_structure.py)
keeps Layer 4 imports out of Layer 0.

### Verify the research handbook

Follow one [mathematical definition through a working example](docs/jrt-v3-design.md#tracing-a-guarantee).
Describe the guarantee in the public docstring. Keep the counterexample
in the owning test and the usage example in its guide. A generated page
can reproduce a signature. A researcher still specifies the meaning of
each quantity, its units and what may change in a comparison.

```text
Mathematical definition
    |-- invariant ------> Python contract ----> generated API reference
    |-- counterexample -> regression test ---> automated checks
    `-- worked example -> executable guide --> handbook and doctest
```

In VS Code, [autoDocstring](https://marketplace.visualstudio.com/items?itemName=njpwerner.autodocstring)
can scaffold a NumPy-style docstring. Choose the `numpy` format and
replace the placeholders. Review the resulting assumptions by hand.

Build the searchable handbook from the repository root. These commands
use a separate Python 3.12 environment on Linux. The
[documentation pins](docs/requirements.txt) leave the training and runtime
environments alone.

```bash
python -m venv build/docs-env
build/docs-env/bin/python -m pip install -r docs/requirements.txt
build/docs-env/bin/python -m pip check
build/docs-env/bin/python -m sphinx -W --keep-going -b html -c docs . build/handbook
```

Open `build/handbook/docs/index.html`. Sphinx imports the public objects
listed in [the reference](docs/api.rst). Keep imports free of numerical
runtime requirements and side effects. Numpydoc checks unknown parameter
names and parameter order. MyST-NB renders the Markdown and notebook
sources. The build clears outputs in memory and never runs notebook code.

Run `python docs/check_notebooks.py` from the training environment with
`nbclient` and `ipykernel` available. To reproduce the test environment
in a fresh Python 3.12 environment, install with
`python -m pip install -c docs/requirements.txt ".[test,training]" nbclient ipykernel`.
Each tutorial starts in a temporary `notebooks/` directory with a fresh
kernel and links to the checkout's data and documentation in the parent
directory. Find the repository by walking up from the kernel's working
directory to the directory containing `docs/jrt-v3`. Catch an
expected teaching error in the cell that demonstrates it. Every uncaught
error fails verification. The [MNIST checks](tests/real_data/test_mnist.py)
verify the rejection of the string label and scan the full archive.

The [verification workflow](.github/workflows/checks.yml) runs the
architecture check, CPU tests, tutorials and supplementary data checks.
A separate job builds the handbook without the training extra. Publication
and device-specific verification remain separate.

### Make objects easy to inspect

Choose the displays that help someone work with the object. Keep the
generated dataclass representation when it already shows the useful state.

| Method | What the reader needs |
|---|---|
| `__repr__()` | Enough state to identify the object while debugging |
| `__str__()` | A readable summary for `print()` or a terminal message |
| `_repr_html_()` | A notebook view when rows and columns make comparisons easier |

Read only the state already in memory. Displaying an object must leave it
unchanged and avoid I/O, lazy imports and calls to registered targets or
validators. Escape dynamic text with `html.escape` before inserting it into
HTML. See the [registry](docs/guides/registry.md#inspect-a-registry) and
[schema](docs/guides/schema.md#inspect-a-schema) examples.

### Connect invariants to tests

Apply [engineering principle E13](docs/engineering.md#maintaining-the-test-suite)
to each proposed case. What defect would it catch that the current suite
would miss? For example, registering a string as a function can raise
`TypeError` during registration or later during signature inspection.
In `test_register_rejects_non_callable`, matching `must be callable` checks
that the caller receives the right diagnosis. More invalid inputs that
only check the exception type would miss that distinction.

For a class that stores state, describe its **representation invariants** in
`Notes`. These are the conditions that hold after construction and whenever
a public operation returns or raises. Explain which data the class owns and
which objects callers can still change.

For example, each alias in [Registry](src/jrt/utils/registry.py) must point
back to the entry that lists it. Test both a successful change and a rejected
one. In [the registry tests](tests/utils/test_registry.py),
`test_replace_updates_fields_and_releases_old_aliases` checks a successful
swap. `test_failed_replacements_keep_the_original_entry_and_index` checks
that the old names still work after a failure.

For each operation, describe what the caller must supply, what success
guarantees and what a failure leaves unchanged. For a stateless function,
test the relationship between inputs and outputs directly. For example,
reordering dictionary keys should preserve a configuration fingerprint.

## Record decisions once

| What changed? | Where it belongs |
|---|---|
| Getting started or available features | [README](README.md) |
| How to use a feature across several calls | [User guides](docs/guides/registry.md) |
| A public parameter, constraint or error | The object's docstring and its tests |
| Why a design was chosen | The [design decision table](docs/jrt-v3-design.md#what-changed-since-design-v2-2026-12-11) and its linked section |
| What works, what was checked and what comes next | [Build map](docs/build-map.md) |
| A hypothesis, data selection or finding | The [experiment record](experiments/README.md) |

For an important decision, record the date, the problem, the alternative
considered, the choice and its consequences. Link to the tests that enforce
it. For example, [explicit replacement](docs/jrt-v3-design.md#notebook-experiments-and-explicit-replacement)
keeps notebook reruns from silently changing a registered loss.

Before committing, check `git status --short`, review the files in
`git diff --cached` after staging, and include new source, examples and tests
together. Keep local reference material in the ignored `old-dir/`.

### Renaming a public term

When a public name changes, add the old spelling, the new spelling and
what readers should change to the [migration table](docs/jrt-v3-design.md#migrating-names-from-the-original-design).
Update affected docstrings, diagrams, templates, examples and tests in the
same change. Search for the old term and check each use in context. For
example, a variable's `kind` became `value_type`. A topology still uses
`kind`. Run the [documentation tests](tests/test_documentation.py)
and check the examples against the current interface.

## Verify a handoff

Apply [E14](docs/engineering.md#handing-work-to-another-developer) from a
clean checkout. Follow the [installation instructions](README.md#install-from-this-checkout),
include the [test and training extras](#test-one-layer-at-a-time) and run these commands
from the repository root.

```bash
git status --short --branch
python tests/architecture.py
python -m pytest --layer 0 -rs
python -m pytest -rs
```

Check the [current handoff](docs/build-map.md#current-handoff). A new
contributor should be able to identify the first unfinished behaviour,
its test location, the decisions that constrain it and the checks still
pending. Record failures, skips and expected failures with their scope in
the build map. Keep the instructions usable without local files or chat history.

### Check the wheel

Source tests add `src` to Python's search path. A missing `__init__.py` can
therefore go unnoticed until a subpackage disappears from the wheel.
For this pure Python package, run the suite directly against a fresh wheel.
The following Bash commands use the build backend pinned in
[`pyproject.toml`](pyproject.toml), already installed in the test environment.

```bash
wheel_dir=$(mktemp -d)
python -m pip wheel --no-cache-dir --no-deps --no-build-isolation --no-index -w "$wheel_dir" .
python -I - "$wheel_dir"/*.whl <<'PY'
import sys
from pathlib import Path
import pytest

wheel = Path(sys.argv[1])
sys.path.insert(0, str(wheel))
import jrt

assert wheel in Path(jrt.__file__).parents, jrt.__file__
print(jrt.__file__)
raise SystemExit(pytest.main(["-o", "pythonpath=", "-rs"]))
PY
```

Check that the printed path goes through the new wheel. This exercises the
packaged library while the tests and architecture check still come from the
checkout. Dependency installation in an empty environment is a separate check.

The [Phase 2 schema](docs/jrt-v3/Specifications/JRT-v3-phase-2.schema.json)
is authoritative. If an approved change revises it, refresh the packaged
copy at `src/jrt/experiment/experiment.schema.json` from that file.
The Layer 4 tests compare the bytes and validate the schema itself.
