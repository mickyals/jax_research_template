# JRT — JAX Research Template

JRT pairs an installable Python library with a project template for machine
learning research. Its goal is to make datasets straightforward to describe,
give researchers a shared home for reusable code, and make the rules for
extending that code clear.

For example, two studies might use the same weather dataset. Both need to know
what temperature means, its units and where to find it. Each study can choose
different model inputs. JRT's design keeps those common facts in one dataset
description and the choices for each study in its experiment configuration.

**v3 is under development.** You can already validate nested configurations,
choose functions or classes by name, fingerprint settings and files,
[check item-set membership](docs/datamodel-guide.md#51-item-sets) and
[query declared availability](docs/datamodel-guide.md#31-reading-the-model-as-a-catalogue-entry)
across a catalogue. Whole-model YAML I/O, array checks, the JAX training pipeline
and experiment runner are planned. To pick up development, start with the
[current handoff](docs/build-map.md#current-handoff).

| What you want to do | Where to work |
|---|---|
| Use JRT in an existing project | Install the library and import the utilities you need from `jrt`. |
| Start a study with the template | Adapt the [suggested experiment layout](experiments/README.md) to your research. |
| Add an implementation | Start with the study that needs it. You decide when to [share it across experiments](CONTRIBUTING.md#extend-the-template). |

## Install from this checkout

Use Python 3.12 or newer. If you need a fresh Conda environment, create and
activate one first.

```bash
conda create -n jrt python=3.12 pip
conda activate jrt
```

From the repository root, install an editable copy in your active environment.
Changes under `src/` will be available during development.

```bash
python -m pip install -e .
```

## Describe a variable without opening a dataset

A frozen `Spec` describes one variable. Give each spec a name in `Model`
to resolve timing references within the catalogue.

```pycon
>>> from jrt.datamodel.spec import Spec
>>> from jrt.datamodel.model import Model
>>> clock = Spec("quantitative", is_anchor=True, available="self")
>>> rain = Spec("quantitative", unit="mm", bounds=[0, None], available="time+60min")
>>> model = Model({"time": clock, "rain": rain})
>>> model.specs["rain"].unit
'mm'
>>> model.specs["rain"].bounds[0]
0.0
>>> model.available_at("time")
['time']
>>> model.available_at("time+1H")
['time', 'rain']

```

In this example the measurement becomes known an hour after its timestamp.
The experiment decides which known variables to use. See the
[variable guide](docs/datamodel-guide.md#4-describing-one-variable-ten-questions)
for ranges, labels and timing. You can also pass a dictionary of fields
for each variable. Include `value_type` in each one. Ordinal values also
require `order`, and timing anchors require `available`.

## Try a custom loss

In a Python session, register a scalar squared error. The experiment chooses
the weight. The caller supplies the observation and prediction later.
The example uses only the standard library and JRT.

```pycon
>>> from jrt.utils.registry import Registry
>>> losses = Registry("losses", kind="function", contract=("y_true", "y_pred"))
>>> def squared_error(y_true, y_pred, *, weight=1.0):
...     return weight * (y_true - y_pred) ** 2
...
>>> losses.register("squared_error", squared_error, aliases=("se",))
>>> config = {"_target_": "se", "weight": 0.5}
>>> losses.resolve(**config)
{'weight': 0.5}
>>> loss = losses.build(**config)
>>> loss(5, 3)
2.0

```

The `_target_` key selects a registered name or alias. Here `se` selects
`squared_error`. The difference is 2. Squaring it and multiplying by 0.5 gives 2.0.
Try omitting `weight` from `config` and rebuilding. The function's default
weight of 1.0 gives 4.0.

## Compare inputs across runs

Use `fingerprint(config)` to compare JSON-compatible settings. Reordering
dictionary keys preserves the digest. Reordering model layers can change it.
Use `sha256_file(path)` to record the exact bytes of a source file. Even
changing whitespace in a JSON file can change its file digest.

```pycon
>>> from jrt.utils.hashing import fingerprint
>>> fingerprint({"layers": [128, 64]}) == fingerprint({"layers": [64, 128]})
False

```

## Use the template

| I want to… | Start here |
|---|---|
| Compare loss variants, inspect defaults or build nested components | [Registry guide](docs/guides/registry.md) |
| Check configuration values and understand errors | [Schema guide](docs/guides/schema.md) |
| Organise a study and record what changed between runs | [Experiment guide](experiments/README.md) |
| Check which variables are known at a given time | [Data model guide](docs/datamodel-guide.md#31-reading-the-model-as-a-catalogue-entry) |
| Extend JRT and test a change | [Contributing](CONTRIBUTING.md) |

## Run the tests

Install the test extra once. Run Layer 0 for the foundations in `utils`, `maths` and `datamodel`.

```bash
python -m pip install -e ".[test]"
python -m pytest --layer 0 -rs
```

Run `python tests/architecture.py` to see modules in dependency order with
their architectural layer and depth. Use `python -m pytest -rs` for all layers.
See [testing by layer](CONTRIBUTING.md#test-one-layer-at-a-time) for details.

The [design](docs/jrt-v3-design.md) records decisions and open questions.
The [build map](docs/build-map.md) tracks which parts are ready to try.
