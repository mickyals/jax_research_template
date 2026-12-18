# Choose and build components with a registry

Use a registry when a configuration should select a function or class by a
short name. This guide compares two scalar losses, then builds an object
from a nested configuration. Run the examples in order in a fresh Python
session after [installing JRT](../../README.md#install-from-this-checkout).

## Separate the experiment settings from the data

The loss takes two values at evaluation time. The experiment sets the
weight once. A function registry's `contract` names the inputs to leave
unbound until the loss is called. Declare them first, in contract order.
They may be positional-only or accept both positional and keyword calls.
A keyword-only argument or a variadic parameter cannot fill a runtime slot.
Put configurable options after these inputs. A factory's contract checks
parameter names because `build()` supplies its configuration by keyword.

```pycon
>>> from jrt.utils.registry import Registry
>>> losses = Registry("losses", kind="function", contract=("y_true", "y_pred"))
>>> def squared_error(y_true, y_pred, *, weight=1.0):
...     return weight * (y_true - y_pred) ** 2
...
>>> losses.register(
...     "squared_error", squared_error, aliases=("se",),
...     description="Weighted squared error", metadata={"better": "lower"},
... )
>>> losses.entry("se") is losses.entry("squared_error")
True
>>> losses.get("se") is squared_error
True
>>> losses.describe()["squared_error"]["options"]
{'weight': 1.0}

```

The canonical name is `squared_error`. Its alias `se` points to the same
entry. Every entry needs a canonical name, even when it has aliases.
Names and aliases must be strings containing at least one non-whitespace
character. Each registry has its own names, so a meteorology diagnostic
and a machine learning loss can both use `mse` in separate registries.

Squared error hides an argument swap. Signed error exposes it immediately.
With the convention below, a prediction two units too low must give −2.

```pycon
>>> errors = Registry("errors", kind="function", contract=("y_true", "y_pred"))
>>> def signed_error(y_true, y_pred, /):
...     return y_pred - y_true
...
>>> errors.register("signed", signed_error)
>>> errors.build("signed")(5, 3)
-2

```

Reversing the parameters in the definition would raise `TypeError` at
registration. The registry can check the signature. The example checks
the sign of the calculation.

## Inspect a registry

In a Python terminal, evaluating the registry shows its debugging summary.
Use `print` for a short count of entries and aliases.

```pycon
>>> losses
Registry(name='losses', kind='function', entries=1, aliases=1)
>>> print(losses)
losses (function) — 1 entry, 1 alias

```

In a notebook, put `losses` on the last line of a cell to see a table of
names, aliases and descriptions. All three displays use only the entries
already registered. If imports are pending, the counts can still change.
Call `losses.describe()` to load the catalogue and inspect its options.

## Check a configuration before running it

Use `_target_` to select an entry by its registered name or alias. JRT looks
up the value in this registry. It never imports a Python path from this key.

```pycon
>>> config = {"_target_": "se", "weight": 0.5}
>>> losses.resolve(**config)
{'weight': 0.5}
>>> score = losses.build(**config)
>>> score(5, 3)
2.0
>>> score(5, 4)
0.5

```

| Method | What you get |
|---|---|
| `entry(name)` | The record, including aliases, metadata and component links |
| `get(name)` | The original callable |
| `describe()` | A catalogue keyed by canonical names. Check `required` to distinguish missing defaults from explicit `None` defaults. |
| `select(**filters)` | Sorted canonical names matching all metadata filters |
| `resolve(_target_, **options)` | Options with defaults applied, without calling the targets |
| `build(_target_, **options)` | A configured function or a factory's return value |

Resolution checks parameter names and required options. For value constraints
such as a positive weight, use a [schema](schema.md). When recording the
root choice alongside its resolved options, use `entry(...).name` to expand
an alias.

```pycon
>>> canonical = losses.entry(config["_target_"]).name
>>> record = {"_target_": canonical, **losses.resolve(**config)}
>>> record
{'_target_': 'squared_error', 'weight': 0.5}

```

A function registry returns a `functools.partial`. Calling
`score(5, 3, weight=2)` overrides the bound weight for that call.
Record any overrides with the experiment. Resolution creates a new outer
dictionary, but ordinary mappings and mutable defaults can still be shared.
Treat them as read-only and save a snapshot of the serialisable settings
when you record the run.

## Give a dataset its own name

The selector and the dataset name have separate jobs. In this example
`netcdf` chooses a constructor and `ERA5` is the name stored on the object.

```yaml
_target_: netcdf
name: ERA5
path: data/era5.nc
```

The same configuration works as a Python dictionary. This example only
stores a path, so you can run it without the file.

```pycon
>>> class Dataset:
...     def __init__(self, name, path):
...         self.name = name
...         self.path = path
...
>>> datasets = Registry("datasets")
>>> datasets.register("netcdf", Dataset)
>>> dataset = {"_target_": "netcdf", "name": "ERA5", "path": "data/era5.nc"}
>>> datasets.resolve(**dataset)
{'name': 'ERA5', 'path': 'data/era5.nc'}
>>> datasets.build(**dataset).name
'ERA5'
>>> datasets.build("netcdf", name="ERA5", path="data/era5.nc").name
'ERA5'

```

**Migrating a configuration.** Change `name` to `_target_` wherever it
selected a registry entry, including nested components and their schema
rules. Keep ordinary `name` fields as they are. Positional calls such as
`losses.build("se")` still work. For keyword calls, use
`losses.build(_target_="se")`.

## Compare variants in a notebook

Give a new hypothesis a new name so you can evaluate both versions against
the same inputs. Registering the same name twice raises `ValueError`, even
if you only reran a cell.

```pycon
>>> def absolute_error(y_true, y_pred, *, weight=1.0):
...     return weight * abs(y_true - y_pred)
...
>>> losses.register("absolute_error", absolute_error, metadata={"better": "lower"})
>>> candidates = losses.select(better="lower")
>>> candidates
['absolute_error', 'squared_error']
>>> {name: losses.build(name)(5, 3) for name in candidates}
{'absolute_error': 2.0, 'squared_error': 4.0}

```

These values illustrate how the formulas differ. They do not establish which
loss to use for a study.

Use `replace()` for a deliberate correction. Here the new implementation
changes the default weight. The old function keeps its original binding.

```pycon
>>> earlier = losses.build("se")
>>> def revised_error(y_true, y_pred, *, weight=0.5):
...     return weight * (y_true - y_pred) ** 2
...
>>> losses.replace("squared_error", revised_error, description="Half weight by default")
>>> earlier(5, 3), losses.build("se")(5, 3)
(4.0, 2.0)
>>> losses.entry("se").metadata["better"]
'lower'

```

Omitted fields and `None` inherit the previous values. Supplying a field
replaces it in full. Use `aliases=()` to remove aliases, `description=""` to
clear the summary, or `metadata={}` and `components={}` to clear mappings
when validation permits. A rejected update leaves the old entry intact.
The registry does not keep version history. Record the code revision and
resolved options with your [experiment](../../experiments/README.md).

## Build nested components

A factory runs during `build()`. Here a standard-library example builds a
report containing a configured loss. Only the `loss` parameter is a
component. Other dictionaries, such as `labels`, pass through unchanged.

```pycon
>>> reports = Registry("reports")
>>> def make_report(loss, labels):
...     return {"score": loss, "labels": labels}
...
>>> reports.register("report", make_report, components={"loss": losses})
>>> settings = {"loss": {"_target_": "se"}, "labels": {"name": "validation"}}
>>> reports.resolve("report", **settings)["loss"]
{'_target_': 'squared_error', 'weight': 0.5}
>>> report = reports.build("report", **settings)
>>> report["score"](5, 3), report["labels"]["name"]
(2.0, 'validation')

```

The registry checks the whole tree before running factories. Passing
`None` disables a component, so its parent must know how to handle that
value. Child registries stay live even though the entry itself is frozen.

## Avoid common configuration mistakes

- **Unknown option.** A key such as `wieght` raises `TypeError` with a
  spelling suggestion. Runtime inputs belong in the final function call.
- **Missing selector.** An error at `report.loss._target_` means the
  registry needs a valid loss name or alias at that path. The registry
  reserves `_target_` and rejects a configurable parameter with that name.
- **Backend settings.** Registered targets must declare their options.
  Give the wrapper a parameter such as `backend_options` and unpack it
  inside the wrapper. See [how to validate the outer mapping](schema.md#leave-backend-options-to-the-backend).
- **Nested writes.** Calling `register()` or `replace()` on the same registry
  while it prepares an entry raises `RuntimeError`. This includes collecting
  aliases from a generator and validating metadata. Finish the first change
  before starting the next so two entries cannot claim the same alias.
  You can still inspect loaded entries.
- **Unexpected import.** The first lookup or catalogue request loads all
  modules listed in `modules`. For example, `modules=("experiments.models.catalogue",)`
  imports one registration module, while `"experiments.models.*"` also
  discovers descendants. The module calling `register()` or `replace()`
  must be allowed. Keep module paths in trusted Python code. The empty
  default permits local registration and imports nothing automatically.

For all parameter details, try `help(Registry)` in Python. The
[design notes](../jrt-v3-design.md#10-registry-and-configs) explain the choices.
