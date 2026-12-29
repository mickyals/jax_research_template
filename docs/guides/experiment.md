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
False
>>> [(e.code, e.path) for e in report.errors if e.path.startswith("/data/dataset")]
[('REGISTRY_OPTION', '/data/dataset/_target_')]
>>> [(e.path, e.actual) for e in report.errors if e.path == "/algorithm/cost"]
[('/algorithm/cost', 'empirical_risk')]
>>> [(e.stage, e.path) for e in report.deferred]
[('prepare', '/data'), ('prepare', '/precision')]

```

The housing example is structurally valid. Its dataset and fitting
components have later [implementation milestones](../build-map.md#milestones-and-primary-cases).
The library currently registers the `observed_samples` evidence declaration
used by the generation examples. The acceptance tests supply controlled
registrations for the remaining selectors. An unavailable component produces
a visible error in ordinary use.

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
  shorthand resolves through `empirical_risk`. Model runtime inputs belong
  to a function registry contract, in order `input_spec`, `output_spec`, `rngs`.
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
component. The current API stops at static validation. Binding, execution
and recovery have their own milestones.
