# Check a study before opening data

Run these examples from the repository root. The
[example file](../jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml)
contains eight independent YAML documents. Select one by its unique name.

```pycon
>>> from jrt.experiment import ConfigError, Experiment
>>> examples = "docs/jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml"
>>> study = Experiment.from_config(examples, name="housing_linear")
>>> study.name
'housing_linear'
>>> study.config["algorithm"]["procedure"]["solver"]
'qr'
>>> try:
...     Experiment.from_config(examples)
... except ConfigError as exc:
...     print(exc.issue.code, exc.issue.path)
CONFIG_SOURCE /name

```

The parser reads the configuration file. Observation sources stay closed.
An unnamed selection works for a single document. All mapping keys must
be strings and the values must be finite JSON data. Quote dates meant as
strings. YAML timestamp tags are unsupported. A malformed document,
a repeated key or document name, or an unknown selection raises
`ConfigError` before a study exists. The exception carries an `issue`
with its source location.

## Inspect what is available

```pycon
>>> report = study.describe()
>>> report.requests["prediction"].key
('house_id',)
>>> report.requests["prediction"].unit
'CAD'
>>> report.representation.target_for("prediction")["_target_"]
'identity'
>>> report.ok
True
>>> report.effective["algorithm"]["cost"]["_target_"]
'empirical_risk'
>>> [(e.stage, e.path) for e in report.deferred]
[('prepare', '/data'), ('prepare', '/precision')]

```

The library registers both housing studies and also supplies
`observed_samples`, the [digit reader](#prepare-keyed-digit-batches),
the [grid view](#recover-named-pixels-from-a-grid)
and the [class components](#score-labelled-class-probabilities).
The other six workflows still need additional registrations. Controlled
registrations in validation tests supply missing signatures.
Unknown selectors give a visible error in ordinary use.

`describe()` and `validate()` each return a fresh read-only report without
building components, drawing random numbers or starting logging. Read
`errors`, `warnings` and `deferred` separately. Each issue has a stage, code,
JSON pointer, message, expected and actual values and a hint. Missing fields
are named individually. The loss shorthand above points to the supplied
cost because the experiment inferred its selector. A deferred check names
its next stage. A successful
static report cannot establish source membership or numerical precision.

| Code | Where to look |
|---|---|
| `CONFIG_SOURCE` | File syntax, mapping keys and document selection |
| `CONFIG_SHAPE` | The [versioned schema](../jrt-v3/Specifications/JRT-v3-phase-2.schema.json), including mutually exclusive options |
| `REGISTRY_OPTION` | Registered names, option signatures, child selectors, values and defaults |
| `INCOMPATIBLE` | Answer and model roles, sampling counts, monitors and component requirements |

## Edit a copy

```pycon
>>> settings = study.to_config()
>>> settings["data"]["batch_size"] = 0
>>> variant = study.replace(data=settings["data"])
>>> [(e.code, e.path) for e in variant.validate().errors]
[('CONFIG_SHAPE', '/data/batch_size')]
>>> study.config["data"]["batch_size"]
64
>>> Experiment.from_config(study.to_config()).config == study.config
True

```

`replace()` replaces whole top-level fields. The original and any earlier
reports keep their own settings. Pass a parsed, versioned mapping to
`from_config()` or pass the fields directly to `Experiment(name=..., ...)`
for the current schema version. Keep secrets out of settings. Reports mask
common credential fields even within backend settings. `config` and
`to_config()` retain the supplied values.

The experiment snapshots the mappings in `report.requests` and
`report.representation`. When constructing a `Request` or `Representation`
directly, the caller owns the supplied mappings. Editing one later can
change what the object describes.

## Connect trusted registrations

Supply a mapping of slot names to [registries](registry.md) through
`registries=` when creating a study. For example, a research group can
supply its own evidence declaration.

```pycon
>>> from jrt.problem import evidence_registry
>>> evidence = evidence_registry()
>>> def paired(inputs, reference):
...     return tuple(inputs), reference
>>> evidence.register("paired", paired, aliases="labelled")
>>> settings = study.to_config()
>>> settings["problem"]["evidence"]["_target_"] = "labelled"
>>> custom = Experiment.from_config(settings, registries={"evidence": evidence})
>>> report = custom.validate()
>>> report.declaration["problem"]["evidence"]["_target_"]
'labelled'
>>> report.effective["problem"]["evidence"]["_target_"]
'paired'

```

The caller owns the trusted registries. Creation completes their configured
module discovery after source selection, including child registries introduced
by other catalogues. Configuration strings only select
entries. They cannot supply import paths. Use explicit registrations and
finish discovery before validating after a registry edit.

- The source slots are `dataset`, `split` and `sampler`. Evidence, measures
  and constraints use `evidence`, `measure` and `constraint`. Representations
  use `inputs` and `target`.
- Use `model`, `cost` and `procedure` for the algorithm. A singular model or
  cost has role `default` in `report.models` or `report.costs`. Matching roles
  must agree on output conventions in both forms. The loss
  shorthand resolves through `empirical_risk`. The direct linear model is a factory. Models with runtime inputs
  use a function registry contract, in order `input_spec`, `output_spec`, `rngs`.
- Use registry `components` for child selectors. Built-in trainer slots
  can also use `module`, `estimator`, `optimiser`, `schedule` and `early_stopping`.
  Updates can select a `filter`. Costs can select a `loss` and a list of
  `penalty` entries. Evaluation and monitoring use `metric`, `sampler`,
  `callback`, `logger` and `figure`.
- An entry can supply `metadata["options"]` mapping option names to
  [Field rules](schema.md). Validators must be pure. Static compatibility
  uses declared `linear` status, module `roles`, estimator `costs`, loss
  `output` and metric `estimands` and `units` where known. See the
  [controlled registrations](../../tests/experiment/conftest.py).

Active defaults must satisfy the built-in procedure rules. For example,
supplying both trainer budgets gives `CONFIG_SHAPE`. If the study supplies
only `max_epochs` and a registered default adds `max_steps`, the report
identifies a `REGISTRY_OPTION` problem. A default of `None` leaves an
omitted optional slot disabled.

Compare `report.effective` for canonical selectors and defaults. For two
successful reports in the same Python process, `first.same_components(second)`
also checks live registration identity. Revalidate after replacing a
component. Preparation validates again and uses those exact entries.
Default slots are filled only when absent. A custom registry replaces a
whole slot. The housing adapter accepts a partition factory returning a
callable of keys and seed. A changed predictor needs a matching export
adapter. An incompatible replacement fails before opening observations.

## Recover named pixels from a grid

A scanner reports six readings per image. Its specification tells you
where each named reading belongs. Use that correspondence to put the
columns on a grid. You can inspect the resulting view before reading
a single measurement.

```pycon
>>> from jrt.datamodel import Attribute, Dataset, Grid, Table, rows
>>> from jrt.representation import GridView
>>> intensity = Attribute("quantitative", meaning="Intensity")
>>> images = Table("One image", {
...     "id": Attribute("categorical", meaning="Image ID"),
...     "label": Attribute("categorical", meaning="Digit"),
...     **dict.fromkeys("abcdef", intensity),
... }, key=("id",), cardinality=1)
>>> grid = Grid.uniform(axes=(("row", 2), ("column", 3)), origin=(1, 1),
...                     step=(1, 1), frame="image", unit="pixel")
>>> positions = {(0, 0): "d", (0, 1): "b", (0, 2): "e",
...              (1, 0): "f", (1, 1): "c", (1, 2): "a"}
>>> view = GridView(images, grid, {"intensity": positions})
>>> view.destination.attribute_shape("intensity"), view.channels
((2, 3), ('intensity',))
>>> view.positions["intensity"][1, 2], view.grid.position((1, 2))
('a', (2, 3))

```

The map runs from each zero-based destination index to a source name.
Index `(1, 2)` reads column `a`. The grid's origin gives that sample
coordinates `(2, 3)`. Each channel groups scalar columns with one
common declaration, including meaning and unit. For a source that
already supplies an array, see [one image per item](datamodel.md#one-image-per-item).

```pycon
>>> record = {"id": "A", "label": 7, "c": 5, "f": 4, "a": 6, "b": 2, "d": 1, "e": 3}
>>> native = Dataset("static", {"test": images}).bind(test=rows([record]))
>>> mapped = view.bind(native["test"])
>>> mapped.name, mapped.at(("A",), names=view.channels)
('test', {'intensity': ((1, 2, 3), (4, 5, 6))})
>>> view.recover(mapped.at(("A",))) == record
True

```

Binding keeps the split name, item key, cardinality and source order.
Requesting only `view.channels` reads the key and mapped columns, leaving
the label out of the inputs. For exact recovery supply the full row.
Keep the snapshot, part name and any implicit row index with that row.
The original table remains available through `native["test"]`.

When reading a list of assignments, pass the `(index, name)` pairs
directly. A dictionary can silently overwrite repeated indices.
The view checks coverage and uniqueness at declaration. A complete
map can still be wrong. Check known positions independently, as in the
[transpose test](../../tests/representation/test_grid.py).

The `grid` selector in `digit_probabilities` names the two axes and
the ordered input channels. Resolving it against a source requires
the source table, grid and position maps. A count of 784 features
cannot establish their arrangement.

## Apply a function to keyed observations

Suppose you need the change in temperature between two reports. Both
arguments read the same column. Each needs its own report key. In this
example the study permits the initial reports and withholds a later
revision. The function only needs the two temperatures.

```pycon
>>> from jrt.datamodel import Attribute, Dataset, Table, rows
>>> from jrt.representation import Application
>>> def difference(*, later, earlier):
...     return {"change": later - earlier}
>>> hour = Attribute("quantitative", meaning="Hour", unit="h", temporal=True)
>>> reports = Table("Report", {
...     "hour": hour,
...     "revision": Attribute("quantitative", meaning="Revision"),
...     "temperature": Attribute("quantitative", meaning="Temperature", unit="K"),
... }, key=("hour", "revision"))
>>> changes = Table("Request", {
...     "issue": hour,
...     "change": Attribute("quantitative", meaning="Temperature difference", unit="K"),
... }, key=("issue",))
>>> change = Application(difference, source=reports, destination=changes, arguments={
...     "later": ("temperature", {(10,): (9, 0)}),
...     "earlier": ("temperature", {(10,): (8, 0)}),
... })
>>> change.arguments["earlier"][1][(10,)]
(8, 0)

```

The key maps run from request to source. At issue hour 10, use revision
0 of hours 9 and 8. You can change those maps and reuse the same
function. JRT checks the declared keys, argument names where the
signature is available, and common destination coverage before any read.

```pycon
>>> data = Dataset("static", {"reports": reports}).bind(reports=rows([
...     {"hour": 9, "revision": 1, "temperature": 290},
...     {"hour": 9, "revision": 0, "temperature": 283},
...     {"hour": 8, "revision": 0, "temperature": 280},
... ]))
>>> def allowed(request, role, part, name, source_key):
...     observed, revision = source_key
...     return (part == "reports" and name == "temperature"
...             and observed < request[0] and revision == 0)
>>> change.apply(data["reports"], [(10,)], eligible=allowed)
(((10,), {'change': 3}),)

```

Supply the problem's rule for this stage and snapshot. Each dependency
needs an explicit `True`, even if another argument uses the same address.
A denied mapping stops the whole block before reading. The application
never substitutes another revision. It projects the required columns in
one scan, checks that every requested source key matches exactly once,
then calls the function once per occurrence in request order. Repeated
requests remain separate. The table scanner still validates projected
columns on unrequested rows. If the reader itself must avoid those rows,
bind a source restricted to the permitted observations and preserve keys.

Return a mapping of all declared result attributes. You can return
several, for example an indexed measurement and a validity flag. JRT
checks their names, shapes and values. You choose their meaning and
units and verify the calculation. Keep borrowed arrays read-only.

An operation can wrap a trusted package or retrieve a stored product.
You decide which steps to expose. For a lookup, include the product
key in the dependencies and resolve permissions for the product too.
JRT can check only the dependencies you declare. Record the source
version, part, policy, maps, operation version and effective parameters
with the study. This Python interface works on one bound table, including
a [grid view](#recover-named-pixels-from-a-grid). Experiment settings
still use `data.bindings` for names. They cannot embed executable functions.

## Score labelled class probabilities

Start with the complete catalogue. Here a training partition contains no
examples of rain. Its logit still has a position. The catalogue order
governs ties even when the model emits columns in the opposite order.

```pycon
>>> from jrt.datamodel import Attribute
>>> from jrt.representation import ClassIndex
>>> from jrt.evaluation import accuracy, negative_log_likelihood
>>> weather = Attribute("categorical", meaning="Weather", levels=("rain", "sun"))
>>> classes = ClassIndex(weather, labels=("sun", "rain"))
>>> dict(classes.coverage(["sun", "sun"]))
{'rain': 0, 'sun': 2}
>>> classes.encode("rain"), classes.decode(1)
(1, 'rain')
>>> answer = classes.distribution([4., 4.])
>>> dict(answer.probabilities)
{'rain': 0.5, 'sun': 0.5}
>>> answer.winners(), answer.winners(policy="first_declared")
(('rain', 'sun'), ('rain',))
>>> accuracy()("sun", answer), accuracy(policy="first_declared")("sun", answer)
(0.5, 0.0)
>>> round(negative_log_likelihood()("sun", answer), 6)
0.693147

```

Supply one ordered vector of finite logits on the host. Each metric
returns one contribution with the truth first. Both `answer.winners()`
and `accuracy()` accept their own `tol` in probability units. A class
within that distance of the maximum wins, including equality. The default
is zero. Negative log likelihood uses the saved log probability even if
the probability rounds to zero.

With the training extra, call `jrt.ml.cross_entropy_logits()` to get the
JAX loss. Supply a vector of integer target positions and the original
matrix of logits in the same order, one row per item. The result contains
one loss in nats per row.

The corresponding selectors are `class_index`, `accuracy`,
`negative_log_likelihood` and `cross_entropy_logits`. A dataset registration
can publish `attributes` metadata keyed by logical quantity. With a known
single model `output_width`, validation checks the class count before
construction. These component calls require no training run.

## Prepare keyed digit batches

Use the two-by-three grid and position map from
[the grid example](#recover-named-pixels-from-a-grid). Each image has an
explicit ID, a label and a partition. The test image is the only example
of class 9. It still has its own logit position.

```pycon
>>> from jrt.data import CatalogueSplit
>>> from jrt.data.classification import ClassBatches
>>> digit = Attribute("categorical", meaning="Digit", levels=list(range(10)))
>>> table = Table("One image", {
...     "digit_id": Attribute("categorical", meaning="Image ID"),
...     "standard": Attribute("categorical", meaning="Partition"),
...     "digit": digit, **dict.fromkeys("abcdef", intensity),
... }, key=("digit_id",))
>>> records = [
...     dict(digit_id="C", digit=9, standard="test",  a=0, b=0, c=0, d=0, e=0, f=0),
...     dict(digit_id="B", digit=7, standard="train", a=6, b=2, c=5, d=1, e=3, f=4),
...     dict(digit_id="A", digit=2, standard="train", a=0, b=1, c=2, d=3, e=4, f=5),
... ]
>>> source = Dataset("static", {"images": table}).bind(images=rows(records))
>>> view = GridView(table, grid, {"intensity": positions})
>>> classes = ClassIndex(digit, labels=(7, 9, 1, 4, 2, 8, 6, 3, 0, 5))
>>> indexed = view.bind(source["images"])
>>> reader = ClassBatches(indexed, view.channels, classes, CatalogueSplit("standard"),
...                       reference="digit", key=("digit_id",), evaluation="test")
>>> reader.partitions["train"], tuple(reader.coverage.values())
(('A', 'B'), (0, 0, 1, 0, 0, 0, 0, 1, 0, 0))
>>> classes.encode(9)
1

```

Keep the source stable while the reader scans it once. It retains the
selected records in memory. The split uses sorted IDs. An explicit
sequence can repeat IDs within the chosen partition. Use the numerical
extra for `arrays`. The stream can resume at the next unread occurrence
when reconstructed with the same snapshot, order and size.

```pycon
>>> stream = reader.stream("train", 2, keys=["B", "A", "B"])
>>> blocks = stream.batches(0)
>>> first = next(blocks)
>>> x, y, valid = reader.arrays(first)
>>> first.keys, x.shape, y.tolist(), valid.tolist()
(('B', 'A'), (2, 2, 3), [0, 4], [True, True])
>>> x[0].tolist(), stream.capture()
([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], {'epoch': 0, 'offset': 2})
>>> last = next(blocks)
>>> x, y, valid = reader.arrays(last)
>>> last.keys, y.tolist(), valid.tolist(), classes.decode(y[0])
(('B',), [0, 0], [True, False], 7)

```

Each call returns independent NumPy arrays. Only the intensity values
enter `x`, in item, row, column order, cast to float32 without rescaling.
The int32 targets index the declared logit order. Use the Boolean mask
to distinguish class position zero from padding. Keys stay on the host.
Keep labels aligned with pixels at the source. Swapping two labels can
preserve training counts while changing both answers.

For a [native indexed attribute](datamodel.md#one-image-per-item) pass
its bound table directly and select the attribute by name. The same
`ClassBatches` call works for both layouts. It accepts one quantitative
attribute and obtains its axes from the table. Keep the view and source
for recovery of the original named measurements. Supply `key` to
check a study's requested key against the table. The `digits` selector
uses this reader for the example study. The complete
`digit_probabilities` study still needs `cnn` and a classification
adapter before it can run through `Experiment`.

## Set a comparison tolerance

Set `tol` alongside `seed` and `precision` in YAML or use `replace()`.
The default is `0.0` at both precisions. Use a finite nonnegative number.
For accuracy, the distance is the gap between the largest probability
and the probability of a candidate class.

Here two metrics score the same prediction. The first inherits the
experiment setting. The second explicitly requires an exact tie.
You can inspect both settings while the digit study still has unresolved
components. Check `report.ok` before preparing any study.

```pycon
>>> digits = Experiment.from_config(examples, name="digit_probabilities")
>>> evaluation = digits.to_config()["evaluation"]
>>> evaluation["metrics"]["exact"] = {
...     "answer": "prediction", "metric": {"_target_": "accuracy", "tol": 0}}
>>> report = digits.replace(tol=0.1, evaluation=evaluation).validate()
>>> metrics = report.effective["evaluation"]["metrics"]
>>> report.effective["tol"], metrics["accuracy"]["metric"]["tol"], metrics["exact"]["metric"]["tol"]
(0.1, 0.1, 0)
>>> "tol" in report.declaration["evaluation"]["metrics"]["accuracy"]["metric"]
False
>>> "tol" in metrics["negative_log_likelihood"]["metric"]
False

```

Only `accuracy` currently inherits this setting. A custom component can
opt in by declaring an optional `tol` argument and registering with
`metadata={"comparison_tol": True}`. An unrelated solver may also have a
`tol` option and keep its own default. Direct calls such as
`answer.winners(tol=0.1)` take their settings from the caller.

The run manifest keeps the submitted settings under `declaration` and
resolved values under `identity.effective`. Scientific thresholds and
verification limits remain independent.

## Fit a housing study

Install the optional numerical extra with `python -m pip install -e ".[numerical]"`.
Use the [synthetic records](../jrt-v3/Worked-example/README.md) to try both
routes. The example file lives in `Specifications/`, so its sibling
`Worked-example/` is one level up. Bind the physical price column explicitly.

```pycon
>>> data = study.to_config()["data"]
>>> data["dataset"]["path"] = "../Worked-example/houses-a.csv"
>>> data["bindings"] = {"price": "sale_price_cad"}
>>> configured = study.replace(data=data)
>>> prepared = configured.prepare()
>>> prepared.state_summary()
{'state': 'ready', 'sizes': {'train': 512, 'validation': 64, 'test': 64}}
>>> info = prepared.describe()
>>> info.precision, info.features
('float64', ('area', 'bedrooms', 'age'))
>>> info.recovery
'Reopen the CSV and verify the original inputs by key.'
>>> run = prepared.run(retain_predictions=True)
>>> run.status, run.metrics["test/rmse"].count
('completed', 64)
>>> answer = run.predictions["prediction"]
>>> answer.unit, len(answer.keys["house_id"]), all(answer.valid)
('CAD', 64, True)
>>> prepared.state_summary()["state"]
'closed'

```

A path in YAML resolves relative to the file, including after `replace()`.
For a Python mapping with a relative dataset path, pass
`Experiment.from_config(mapping, base_dir=directory)`. An absolute path
needs no base. Supplying both a configured path and `source=` fails.
Binding reads a finite snapshot and closes an input stream even on a row
error. It verifies unique text keys and finite numeric fields. The caller
supplies area in square metres, bedrooms as a count, age in years and prices
in CAD. The reader does no unit conversion.

Alternatively, pass Python rows using logical names. With the unmodified
declaration, `study.run(source=houses)` prepares a fresh job on every call.

```pycon
>>> import csv
>>> with info.location.open(newline="") as stream:
...     houses = [dict(house_id=r["house_id"], area=float(r["area"]),
...                    bedrooms=int(r["bedrooms"]), age=float(r["age"]),
...                    price=float(r["sale_price_cad"])) for r in csv.DictReader(stream)]
>>> study.describe(source=iter(houses)).recovery
'One-use stream. Regeneration requires a separate copy of the inputs.'
>>> streamed = study.run(source=iter(houses), retain_predictions=False)
>>> streamed.predictions is None, streamed.metrics == run.metrics
(True, True)
>>> streamed.absence_reason
'Streamed away by request. One-use stream. Regeneration requires a separate copy of the inputs.'

```

The seeded split shuffles sorted IDs and rounds cumulative boundaries.
Only the training partition determines the means and population standard
deviations. NumPy solves the full-rank design by reduced QR on row blocks.
The reader and key index still require enough memory for the selected
snapshot. Direct Dask collections are unsupported. A preparation can run
once, even on failure. Close an unused preparation with `prepared.close()`.

## Fit a scalar response from a bound table

When you already have a JRT catalogue, select `table` and pass its
bound part to `run`. This check uses the same observations as above,
reverses their storage order and changes the names of the key and
reference. The source owns field meanings and units. The problem selects
the quantity, key and expected unit independently.

```pycon
>>> from jrt.datamodel import Attribute, Dataset, Table, rows
>>> fields = {
...     "item": Attribute("categorical", meaning="House identifier"),
...     "area": Attribute("quantitative", meaning="Floor area", unit="m²"),
...     "bedrooms": Attribute("quantitative", meaning="Bedrooms", unit="count"),
...     "age": Attribute("quantitative", meaning="Age", unit="year"),
...     "sale": Attribute("quantitative", meaning="Sale price", unit="CAD"),
... }
>>> sales = Table("One sale", fields, key=("item",), cardinality=len(houses))
>>> records = [dict(r, item=r["house_id"], sale=r["price"]) for r in reversed(houses)]
>>> bound = Dataset("static", {"sales": sales}).bind(sales=rows(records))
>>> spec = study.to_config()
>>> spec["data"]["dataset"] = {"_target_": "table"}
>>> spec["problem"]["evidence"]["reference"] = "sale"
>>> spec["problem"]["requests"]["prediction"].update(key=["item"], quantity="sale")
>>> refit = Experiment(spec).run(source=bound["sales"])
>>> refit.keys == run.keys, refit.metrics == run.metrics
(True, True)
>>> prediction = refit.predictions["prediction"]
>>> prediction.layout, prediction.unit, prediction.values == answer.values
(('item',), 'CAD', True)

```

The current fit supports one scalar mean request called `prediction`,
one explicit sortable key of strings or integers and uniform item weights.
The input vector selects numeric fields and, for an MLP, declared
categorical fields. The model receives only numerical coordinates.
The fitted export retains the logical input order, input units, key,
quantity and output unit. Supply logical names to `predict`, `regenerate`
and `rescore`. A bound table lets JRT verify the units before a read.
With raw rows the caller is responsible for supplying those units.

## Use the selected fit

The default retains answers. When streaming, keep a recoverable copy of
the original inputs if you need to recreate them. Neither mode stores the
raw source in the fit. Use logical names for inference, including after a
CSV fit. A new house needs no price reference.

```pycon
>>> from tempfile import TemporaryDirectory
>>> from pathlib import Path
>>> from jrt.experiment import Fitted
>>> with TemporaryDirectory() as folder:
...     artifact = run.fitted.save(Path(folder) / "prices.json")
...     loaded = Fitted.load(artifact)
>>> new_house = {"house_id": "new", "area": 80, "bedrooms": 2, "age": 10}
>>> loaded.predict([new_house])["prediction"].keys["house_id"]
('new',)
>>> held_out = [r for r in houses if r["house_id"] in streamed.keys]
>>> inputs = [{k: v for k, v in r.items() if k != "price"} for r in held_out]
>>> streamed.regenerate(inputs, fitted=loaded) == run.predictions
True
>>> streamed.rescore(held_out, evidence=inputs) == run.metrics
True

```

`regenerate()` verifies the selected fit and the exact original evaluation
inputs by key. `rescore()` checks the reference snapshot separately. With
retained answers the references alone suffice. Previously recorded metrics
survive the loss of either source. The saved inference artifact contains
coordinates and coefficients. For training progress, keep a [run folder](#recover-a-run).


## Train the linear model

Install the [training extra](../../README.md#install-from-this-checkout).
Keep the housing data, training statistics and test population fixed.
Change the procedure to train the same linear mean by full-batch SGD.
Use a single batch of 512 training houses for each step. The QR solve
also accepts that batch size.

```pycon
>>> plan = study.to_config()
>>> plan["data"]["batch_size"] = 512
>>> same_data = study.replace(data=plan["data"])
>>> algorithm = plan["algorithm"]
>>> algorithm["procedure"] = {
...     "_target_": "trainer", "module": {"_target_": "supervised"},
...     "optimiser": {"_target_": "sgd", "learning_rate": 0.1},
...     "max_steps": 100,
... }
>>> iterative = same_data.replace(algorithm=algorithm)
>>> job = iterative.prepare(source=houses)
>>> job.state_summary()["training"]["coefficients"]
(0.0, 0.0, 0.0, 0.0)
>>> trained = job.run()
>>> trained.description.partitions == info.partitions
True
>>> progress = trained.history[-1].progress
>>> progress.steps, progress.updates["default"], progress.consumed
(100, 100, 51200)
>>> trained.keys == run.keys and trained.train_mse == trained.train_objective
True

```

The example checks execution and coverage. For a numerical equivalence
test see the [three-point fixture](../../tests/integration/test_housing.py).
There the procedure takes 1,000 SGD steps from zero, with no momentum and
a learning rate of 0.1. To reproduce its ridge comparison, add
`penalties: [{_target_: ridge, strength: 0.6666666666666666}]` beside
`loss` under `algorithm.cost` on the **unscaled** design. This penalises
the squared slopes only. Compare `train_objective` with the penalised
target and `train_mse` with the unpenalised data error.

- Use `max_epochs` or `max_steps`. Only exhausted epochs and completed
  updates count. A step budget stops immediately, even on the last item.
- The `supervised` module defaults to an empirical mean estimator. The
  `gradient` module needs an explicit `estimator: {_target_: empirical_mean}`
  beside `module`. Choose `sgd` or `adam` with a positive learning rate.
- By default each epoch follows partition order. Set `data.sampler` to
  `{_target_: shuffle}` for a seeded permutation within each epoch. The
  final short batch retains its keys and masks out padded positions.
- The default fails an empty training group. To allow a skip declare
  `module: {_target_: supervised, on_empty: skip}`. A skip records the
  reason and real items consumed. It leaves the optimiser untouched.
  An entirely skipped finite epoch fails. The housing reader supplies
  padding masks. Tests inject an entirely invalid group at the batch
  boundary to exercise that policy.

The exported predictor uses the same logical inputs and JSON inference
format as the QR fit.

## Train the housing MLP

Use the same synthetic houses and split, adding the categorical location.
Select the second declaration by name. For this wiring check reduce its
budget from 100 to two complete epochs. The other settings stay fixed,
including the two 128-unit GELU layers, Adam at 0.001 and batch size 64.
The linear and neural studies differ in evidence, precision and target
space. Their scores alone cannot isolate the effect of model architecture.

```pycon
>>> neural = Experiment.from_config(examples, name="housing_mlp")
>>> options = neural.to_config()["algorithm"]
>>> options["procedure"]["max_epochs"] = 2
>>> mlp = neural.replace(data=configured.config["data"], algorithm=options)
>>> job = mlp.prepare()
>>> bound = job.describe()
>>> bound.precision, bound.partitions == info.partitions
('float32', True)
>>> bound.inputs.columns
(('area',), ('bedrooms',), ('location', 'East'), ('location', 'North'), ('location', 'West'), ('age',))
>>> bound.target.mean
506592.96875

```

The reader fits area, age, price and the location vocabulary on the 512
training houses. Each scale is a population standard deviation. Bedrooms
remain a count. Each location expands in place using sorted training labels.
Supply nonempty text for locations. An unseen label raises an error when
encoded. A zero training scale prevents preparation.

```text
raw rows by house_id -> six float32 columns -> MLP -> standardised prediction
                                                        |
                                             training mean + scale × prediction
                                                        |
                                           keyed CAD prices -> RMSE and MAE
```

The training loss and `train_mse` use standardised prices. Validation
and test scores use CAD. At each epoch end the host compares validation
RMSE and keeps the earlier state on a tie. The latest checkpoint retains
the state for continuation even when a different epoch supplies the export.

```pycon
>>> with TemporaryDirectory() as directory:
...     result = job.run(run_dir=Path(directory) / "mlp")
...     predictor = Fitted.load(result.artifacts["fitted"])
>>> [e.split for e in result.history if e.name in ("validated", "evaluated")]
['validation', 'validation', 'test']
>>> result.metrics["test/rmse"].unit, result.metrics["test/mae"].count
('CAD', 64)
>>> raw = [dict(new_house, location="North")]
>>> encoded = predictor.encode(raw)
>>> encoded.values.shape, encoded.layout_id == predictor.layout_id
((1, 6), True)
>>> predictor.predict(encoded) == predictor.predict(raw)
True

```

Use `predict(raw)` directly or reuse the result of `encode(raw)`. Keep the
ordered IDs, matrix and layout ID together. The matrix belongs to the
caller. The ID describes the fitted coordinates and target mapping. Equal
column counts alone cannot establish compatibility. Prediction checks
the ID, dtype, shape, keys and finite values before using an encoded batch.
Reload uses the saved mappings and selected parameters without a source
or optimiser. For example, training prices of CAD 350,000 and 450,000
give a centre of 400,000 and a scale of 50,000. A model output of 0.5
decodes once to CAD 425,000.

For a source with explicit membership, `data.split` can select
`{_target_: catalogue, partition: standard}`. Supply a separate `standard`
column containing `train`, `validation` or `test`. The reader orders these
groups by house ID. The [controlled price check](../../tests/integration/test_housing_mlp.py)
uses this split. The public workflow keeps the seeded random split.

## Recover a run

Choose a new directory for each run. Here each epoch fits one batch.
The first run keeps a checkpoint every two updates and every time
validation MAE improves. The second run resumes the last completed
budget. It evaluates and exports the selected fit without another update.

```pycon
>>> algorithm = iterative.to_config()["algorithm"]
>>> procedure = algorithm["procedure"]
>>> del procedure["max_steps"]
>>> procedure.update(max_epochs=4, checkpoint={
...     "every_steps": 2, "monitor": "val/mae", "mode": "min",
... })
>>> monitored = iterative.replace(algorithm=algorithm)
>>> prepared = monitored.prepare(source=houses)
>>> sorted(prepared.state_summary()["providers"])
['iterator', 'model', 'optimiser']
>>> with TemporaryDirectory() as directory:
...     root = Path(directory)
...     saved = prepared.run(run_dir=root / "first")
...     child = monitored.resume(saved.artifacts["latest"], source=houses,
...                              run_dir=root / "continued")
...     selected = Fitted.load(child.artifacts["fitted"])
>>> child.history[0].progress.epochs, child.fitted == selected == saved.fitted
(4, True)

```

| Goal | Call | What you need |
|---|---|---|
| Predict | `Fitted.load(path)` | The selected `fitted.json` and new inputs in the original coordinates. |
| Fit again | `Experiment.rerun(folder, source=rows)` | The original run manifest, code, environment and evidence. Supply trusted custom registrations again and pass `base_dir` for a relative CSV. See the [ridge notebook](../../notebooks/tutorials/02_ridge_recovery.ipynb). |
| Continue training | `study.resume(path, source=rows)` | The same study and replayable data, plus a complete checkpoint and its selected state. Supply the recorded latest path or the parent's `checkpoints/` directory after an interruption. |
| Start with weights | `study.restart(path, source=rows)` | A selected fitted export and compatible training coordinates. The new run records the parent and starts fresh progress and optimiser buffers. |

With a configured CSV, omit `source`. For exact continuation use a CSV or
a sequence of rows. A one-use stream can train and export. Its checkpoint
reports that exact resume is unavailable. Check `prepared.describe().replayable`
before running. A fresh preparation rechecks the original data fingerprint,
ordered membership, effective settings, fitted coordinates, code, environment,
provider versions and aliases. A mismatch raises `ExecutionError` with
`RESUME_MISMATCH` before reading a training batch.

The reader's `replayable` flag describes access to its data. Exact training
continuation also depends on numerical execution. The current checks
compare device kind and matrix precision but omit CPU affinity and live
GPU autotuning. Use the [verified settings](../build-map.md#cpu-and-gpu-verification-on-2026-12-29)
for the parent and child on the tested host. The [replay decision](../jrt-v3-design.md#exact-and-best-effort-continuation)
distinguishes exact and best-effort continuation. There is currently no
best-effort option on `resume`.

A monitor uses a declared validation metric with `min` or `max`. Ties keep
the earlier fit. By default the trainer evaluates it at finite epoch end.
Set `validate_every_steps` on the procedure to schedule validation by
completed updates instead. A step budget can end before iterator exhaustion.
Choose a schedule that observes the metric within budget. The policy for
a monitor with no observation remains [open](../jrt-v3-design.md#decisions-needed-by-particular-consumers).
Without a monitor the export uses the final successful state.

Passing `run_dir` enables a local record. A checkpoint request, rerun,
restart or resume without an explicit path creates a new folder under
`runs/`. Other calls keep the in-memory behaviour. A durable iterative
run saves the final boundary. Without an explicit save interval it saves
at epoch end for an epoch budget or monitored fit. Use `every_steps` for
intermediate saves during a step budget. Retain the checkpoint directory
as a unit because the latest snapshot can reference a separate best one.

```text
run directory
    manifest.json       declaration, provenance, outcome, scores and retained answers
    history.json        events with progress, statistics and diagnostics
    fitted.json         selected inference state after successful export
    checkpoints/        immutable training snapshots and latest.json
```

Keep these records private when settings, keys, paths or predictions are
sensitive. Only rerun trusted declarations. A folder holds no copy of the
original rows. Binding errors close the reader before a folder opens. On
a failed step inspect the failed record and the last published boundary.
A process interruption can leave a running manifest. Use the checkpoint
index to identify what was published.
