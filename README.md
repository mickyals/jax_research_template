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
[read observations by key](docs/guides/datamodel.md) and
[check an experiment declaration](docs/guides/experiment.md) before opening data.
The [host runner](docs/guides/run.md) executes prepared Python callables.
The [housing walkthrough](docs/guides/experiment.md#fit-a-housing-study)
fits a linear price model, evaluates held-out houses by ID and reloads the
selected fit for prediction. [Compare the same model with iterative
training](docs/guides/experiment.md#train-the-linear-model) using JAX,
Flax NNX and Optax. [Train a housing MLP](docs/guides/experiment.md#train-the-housing-mlp)
with a training-only city vocabulary and reload it to predict prices in CAD.
[Recover a training run](docs/guides/experiment.md#recover-a-run)
from a local checkpoint or [refit both ridge procedures](notebooks/tutorials/02_ridge_recovery.ipynb)
from their saved declarations.
You can also [score labelled class probabilities](docs/guides/experiment.md#score-labelled-class-probabilities)
from supplied logits and [set a comparison tolerance](docs/guides/experiment.md#set-a-comparison-tolerance)
for accuracy. [Build an image from named columns](docs/guides/experiment.md#recover-named-pixels-from-a-grid)
using a reversible grid view and [prepare keyed digit batches](docs/guides/experiment.md#prepare-keyed-digit-batches)
with integer targets and a padding mask. Training a CNN remains open.
[Apply your own function to keyed observations](docs/guides/experiment.md#apply-a-function-to-keyed-observations)
when the same quantity plays several roles or only some observations are eligible.

| What you want to do | Where to work |
|---|---|
| Use JRT in an existing project | Install the library and import the utilities you need from `jrt`. |
| Start a study with the template | Adapt the [suggested experiment layout](experiments/README.md) to your research. |
| Add an implementation | Start with the study that needs it. You decide when to [share it across experiments](CONTRIBUTING.md#extend-the-template). |

[Moving to another device or a new Codex session?](docs/build-map.md#continue-on-another-device)

[Build the searchable handbook](CONTRIBUTING.md#verify-the-research-handbook)
for the mathematical definitions, tutorials and Python API reference.
If you already have a catalogue, [fit a scalar response from a bound
table](docs/guides/experiment.md#fit-a-scalar-response-from-a-bound-table)
using the key and units declared for your study.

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

For direct QR fits, install the optional numerical extra with
`python -m pip install -e ".[numerical]"`. It supplies NumPy. Dataset
inspection and static study validation work with the base installation.

For linear or MLP training, choose the extra for your machine. The training extra
includes NumPy. The CUDA 13 option targets a separate NVIDIA system with
a [compatible driver](https://docs.jax.dev/en/latest/installation.html).

| Machine | Installation from this checkout |
|---|---|
| CPU | `python -m pip install -e ".[training]"` |
| NVIDIA CUDA 13 | `python -m pip install -e ".[training,cuda13]"` |

On an NVIDIA machine, check `JAX_PLATFORMS=cuda python -c "import jax; print(jax.devices())"`.
For the housing MLP, see the [CPU and GPU verification](docs/build-map.md#cpu-and-gpu-verification-on-2026-12-29)
before training or reloading a fit. Default CUDA precision failed the
numerical checks on the tested RTX 4080 Laptop GPU. The verification
records the process settings used for prediction and exact replay.

## Describe a table and read an item

A table describes what each item represents and which attributes it has.
You can inspect the declaration before supplying observations.

```pycon
>>> from jrt.datamodel import Attribute, Dataset, Table, rows
>>> people = Table("One person", {
...     "id": Attribute("categorical", meaning="Person identifier"),
...     "age": Attribute("quantitative", meaning="Age", unit="years"),
... }, key=("id",))
>>> archive = Dataset(availability="static", parts={"people": people})
>>> people.values
('age',)
>>> data = archive.bind(people=rows([{"id": 7, "age": 8}]))
>>> data.check()
>>> data["people"].at((7,))
{'id': 7, 'age': 8}

```

In Jupyter, end a cell with `archive` to inspect the declaration. Use
`print(archive)` in the terminal or `archive.describe()` for full Markdown.
The [MNIST example](docs/guides/datamodel.md#inspect-mnist-before-opening-a-file)
shows how to inspect 785 columns before opening a file.
If the source supplies an array per item, you can
[read a whole image and its label under one key](docs/guides/datamodel.md#one-image-per-item).
The [data model walkthrough](docs/guides/datamodel.md) shows the same
lookup across layouts, directed links, a wind field and a coastline.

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
| Select a YAML document, inspect settings and check compatibility | [Study declarations](docs/guides/experiment.md) |
| Execute a direct or iterative job and inspect progress | [Host runner](docs/guides/run.md) |
| Organise a study and record what changed between runs | [Experiment guide](experiments/README.md) |
| Describe, bind and check data | [Data model guide](docs/guides/datamodel.md) |
| Extend JRT and test a change | [Contributing](CONTRIBUTING.md) |

## Run the tests

Install the test and training extras once. Run Layer 0 for the foundations in `utils`, `maths` and `datamodel`.

```bash
python -m pip install -e ".[test,training]"
python -m pytest --layer 0 -rs
```

Run `python tests/architecture.py` to see modules in dependency order with
their architectural layer and depth. Use `python -m pytest -rs` for all layers.
See [testing by layer](CONTRIBUTING.md#test-one-layer-at-a-time) for details.

From the checkout, run `python -m pytest tests/real_data -v` for the
[supplementary dataset checks](docs/build-map.md#supplementary-dataset-checks).
They read the tracked Boston and bankruptcy tables, both MNIST archive
members and the three JPEGs. The files stay in the checkout. The default
test run and the installed wheel omit these datasets.

The [design](docs/jrt-v3-design.md) records decisions and open questions.
The [build map](docs/build-map.md) tracks which parts are ready to try.
