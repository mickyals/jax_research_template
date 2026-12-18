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
Declare configurable parameters explicitly. If the registry has a module
allowlist, the module calling `register()` or `replace()` must be on it.
Keep dependencies flowing down the [package layers](docs/jrt-v3-design.md#3-layers-and-the-tree).
Shared library code must remain independent of individual experiments.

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
test extra once with `python -m pip install -e ".[test]"`. Choose the smallest
scope that covers the behaviour you changed.

| Scope | Command |
|---|---|
| One file | `python -m pytest tests/utils/test_schema.py -q` |
| Documentation examples | `python -m pytest tests/test_documentation.py -q` |
| Layer 0, including its import checks and examples | `python -m pytest --layer 0 -rs` |
| All layers | `python -m pytest -rs` |

A layer run selects exactly one level. Higher layers can call lower-level
code without rerunning the lower layers' tests. When a shared interface
changes, also check the layers that use it. The full suite remains available
for integration checks.

Only Layer 0 exists today. [The layer map](tests/conftest.py) assigns each
top-level test directory or standalone test file to its layer. Pytest skips
unrelated paths before importing their test modules. An unknown layer or
a test file explicitly requested from another layer raises a usage error.

When adding a layer, give it its own test paths and add them to `LAYER_PATHS`.
Keep its fixtures, optional imports, documentation examples and boundary
checks with that layer. A test that exercises several layers belongs with
the highest layer it needs. Keep shared test setup independent of JRT.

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
Examples on the same page share a session. Add new guides and modules
to the test lists when you want their examples checked.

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
