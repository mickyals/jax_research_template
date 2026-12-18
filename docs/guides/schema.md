# Validate a configuration before building a loss

A schema answers questions that a function signature alone cannot answer.
Is the weight positive? Can a seed be omitted? Which section contains a
misspelled key? Run these examples in order in a fresh Python session after
[installing JRT](../../README.md#install-from-this-checkout).

## Start with a dictionary

A `Schema` describes a mapping. Use a bare Python type for a required field,
a `Field` for additional rules and another `Schema` for a nested section.
The `_target_` rule below checks that the registry selector is a string.
The registry checks whether that string identifies a registered loss.

```pycon
>>> from jrt.utils.schema import Field, Schema, ValidationError
>>> loss_rules = Schema({
...     "_target_": str,
...     "weight": Field(float, required=False, greater_than=0),
... })
>>> experiment = Schema({
...     "loss": loss_rules,
...     "seed": Field(int, required=False, nullable=True),
... })
>>> config = {"loss": {"_target_": "se"}, "seed": None}
>>> experiment.validate(config) is None
True
>>> config
{'loss': {'_target_': 'se'}, 'seed': None}

```

The `None` returned by `validate()` signals success. The `None` stored in
`config["seed"]` is a value the user supplied. Validation leaves both the
supplied seed and the missing weight exactly as they were.

## Inspect a schema

The terminal shows field names in declaration order. Printing the schema
counts required and optional keys at this level.

```pycon
>>> experiment
Schema(fields=['loss', 'seed'])
>>> print(experiment)
2 fields (1 required, 1 optional)

```

In a notebook, evaluate `experiment` to see the type, required status and
nullability of each field. The nested `loss` section counts as one required
key. Evaluate `experiment.rules["loss"]` to inspect its own fields.

## Extend a schema

The `rules` mapping is read-only at every level. To add a field for one
experiment, build a new schema from the existing rules.

```pycon
>>> extended = Schema({**experiment.rules, "epochs": int})
>>> extended({**config, "epochs": 10})
>>> "epochs" in experiment.rules
False

```

Both schemas share the original fields and child schemas. A field stores
its choices as a tuple, so editing the original list cannot add choices.
The individual choice values and custom validators are still shared.
For example, editing a list used as one choice changes what will pass.
Prefer immutable values and validators that leave their inputs unchanged.

Schema authors supply the rules in Python. Use a type such as `int`,
boolean flags such as `nullable=False` and a sequence like
`choices=("red",)`. A bare string such as `"red"` supplies three individual
characters. Construction does not check every rule for consistency. Test
the rule with both an accepted and a rejected value.

## Required, optional and nullable fields

Ask two separate questions. **Must the key be present?** If it is present,
**may its value be `None`?**

- **Required** (`required=True`) means the key must appear in the mapping.
  This is the default. Writing `int` is shorthand for `Field(int)`.
- **Optional** (`required=False`) means the key may be omitted. In `{}`,
  the key `seed` is absent.
- **`None`** is Python's value for expressing absence. In `{"seed": None}`,
  the key is present. In YAML, write `seed: null`. In JSON, write `{"seed": null}`.
- **Nullable** (`nullable=True`) means an explicit `None` is accepted and
  skips the remaining value checks. Fields reject `None` by default.

For example, `Field(int, nullable=True)` requires the researcher to make
a choice. They can supply an integer seed or explicitly supply `None`.

| Rule | Key omitted | Value is `None` | Value is `0` |
|---|---|---|---|
| `int` | Error | Error | Accepted |
| `Field(int, required=False)` | Accepted | Error | Accepted |
| `Field(int, nullable=True)` | Error | Accepted | Accepted |
| `Field(int, required=False, nullable=True)` | Accepted | Accepted | Accepted |

An integer field rejects `True` and `False`. A float field expects a float,
so supply `1.0` for a weight. Validation does not convert an integer or a
numeric string into a float.

## When does a default apply?

A **default** is the value a callable declares for an omitted argument.
`Schema` checks the supplied configuration without filling in missing keys.
The [registry](registry.md) applies the callable's defaults during resolution.

```pycon
>>> from jrt.utils.registry import Registry
>>> runs = Registry("runs")
>>> def trial(seed=42):
...     return seed
...
>>> runs.register("trial", trial)
>>> runs.resolve("trial")
{'seed': 42}
>>> runs.resolve("trial", seed=None)
{'seed': None}
>>> runs.resolve("trial", seed=0)
{'seed': 0}

```

Only omission selects `42`. The callable decides what an explicit `None`
means. If the schema allows omission but the callable requires the argument,
`resolve()` will still report a missing option.

## Read several errors in one pass

Call the schema directly as shorthand for `validate()`. Catch
`ValidationError` to display all reachable field errors. The dots in
`loss.weight` tell you where to edit the input.

```pycon
>>> bad = {"loss": {"_target_": "se", "weight": -0.5, "units": "K"}, "seed": True}
>>> try:
...     experiment(bad)
... except ValidationError as exc:
...     print(exc)
Unknown field 'loss.units'.
Field 'loss.weight' must be greater than 0.
Field 'seed' expects int, got bool.

```

At each level, unknown keys appear first. Declared fields follow in schema
order. A malformed section stops traversal of that branch, and validation
continues with its siblings. Nested schemas are required sections.

## Use a field on its own

Use `minimum` and `maximum` to include the endpoints, or `greater_than` and
`less_than` to exclude them. A custom predicate runs after the built-in checks.
Here a particular experiment requires even batch sizes.

```pycon
>>> dropout = Field(float, minimum=0, less_than=1)
>>> dropout.accepts(0.0), dropout.errors_for(1.0)
(True, ['must be less than 1.'])
>>> def is_even(value):
...     return value % 2 == 0
...
>>> batch_size = Field(int, minimum=1, validator=is_even)
>>> batch_size.accepts(8), batch_size.accepts(3)
(True, False)

```

A field predicate returns a Python `bool`. An exception raised inside the
predicate propagates to the caller, so a bug in a custom check remains visible.

## Validate the catalogue and the experiment separately

Give the registry a schema to check **entry metadata** at registration.
Use the experiment schema above to check **user choices** before building.
This example uses the same loss as the README.

```pycon
>>> from jrt.utils.registry import Registry
>>> metadata_rules = Schema({"better": Field(str, choices=("lower", "higher"))})
>>> losses = Registry(
...     "losses", kind="function", contract=("y_true", "y_pred"),
...     validator=metadata_rules,
... )
>>> def squared_error(y_true, y_pred, *, weight=1.0):
...     return weight * (y_true - y_pred) ** 2
...
>>> losses.register("squared_error", squared_error, aliases=("se",),
...                 metadata={"better": "lower"})
>>> experiment(config)
>>> losses.resolve(**config["loss"])
{'weight': 1.0}
>>> loss = losses.build(**config["loss"])
>>> loss(5, 3)
4.0

```

The registry expects a metadata validator to return `None` on success and
raise on failure. A `Schema` follows this convention. Use `Field` inside
that schema for individual value predicates.

## Leave backend options to the backend

A `dict` rule checks the outer type. Its nested keys can vary from one
backend to another. Only the wrapper unpacks those settings.

```pycon
>>> store_rules = Schema({"path": str, "backend_options": dict})
>>> store = {"path": "sample.nc", "backend_options": {"chunks": {"time": 24}}}
>>> store_rules(store)
>>> def example_backend(path, *, chunks):
...     return path, chunks["time"]
...
>>> def open_store(path, *, backend_options):
...     return example_backend(path, **backend_options)
...
>>> open_store(**store)
('sample.nc', 24)

```

This example uses a local function and opens no files. To validate the
contents of `backend_options` yourself, replace the `dict` rule with a nested
`Schema` that declares the accepted keys.
