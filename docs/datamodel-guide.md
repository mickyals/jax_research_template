# Describing a dataset: the data-model method

A guide for describing any dataset (a table, a gridded array, a mesh, a network, a set of
objects, from any field) so that code can use it without hard-coding column names, units,
colours, structure or leakage rules. Fill in the template in section 7 for your dataset;
sections 1 to 6 say how to answer each blank. The method is independent of any one dataset
or library. Section 10 names what a tool needs to support it.

This is version 1 of jrt's data model, specified for the package `jrt/datamodel/`. It is agnostic
to data: nothing in it belongs to one project. `jrt-v3-design.md` says how a codebase is
organised around it, and its section 12 says how models written for precursors' data model
are carried over.

**What you can run today.** Start with [one variable](#4-describing-one-variable-ten-questions)
and the [single-item-set timing query](#31-reading-the-model-as-a-catalogue-entry).
`Model` accepts `Spec` objects and complete field mappings. It checks names
and timing references, then exposes a read-only catalogue of frozen specs.
For timing-only mappings, use `resolve_anchor_references()` directly.

You can also [declare an item set's key and variables](#51-item-sets) and
pass named item sets to `Model` to check membership. Whole-model YAML,
data access and operations are planned.
The YAML examples can already supply individual specs, subject to calendar
support. The [build map](build-map.md#current-handoff) tracks what is ready.
Each proposal has one of these statuses.

- **Proposed**: a recommendation, waiting for review.
- **Open**: needs a decision.
- **Deferred**: wanted later; only room is kept for it.

## 1. The model and the data

The **model** serves as a catalogue entry even when the **data** is unavailable.
Once the researcher opens the data, `Loaded` pairs it with the model.
The scientific description has three parts.
The **form** says how the data is shaped: a table or an array. The **variables** say, for
each variable:
- what kind of value it is;
- its unit and its ranges (impossible, plausible, displayed);
- how to colour it;
- when it becomes available;
- what a missing value means;
- where it came from.

The **structure** (optional) records relations that hold among the items: cells of a
grid, nodes and links of a network, faces of a mesh, rows grouped by user and ordered by
month. Code reads those answers from the model instead of assuming them. So one plotting
function, one leakage check, one unit converter and one data loader work on every dataset.
The model describes the data; it never chooses what an experiment uses. That choice belongs
to the experiment's config.

Every operation on the data goes through the model too. A mean along a position, a unit
conversion or a reshape returns a new pair whose specs are derived from the old ones: a
converted value carries its new unit, and a seasonal mean knows it is available only at the
season's end (section 6.2). A variable that wraps is never processed like an ordinary one: its
treatment is named in the experiment's config.

```
   dataset = (model, data)
                |
     +----------+---------------------------------------------------+
     | name, title, provenance                                      |
     | form: table | array                       (fixed by data)    |
     | variables: variable -> Spec                                  |
     |   value_type  unit  dtype                                    |
     |   bounds  data_range  display_range                          |
     |   data_anchor  display_anchor  scale                         |
     |   categories  order  period                                  |
     |   is_anchor  available  missing  derived_from  derivation    |
     |   long_name  standard_name  symbol  references  tz  fmt  meta |
     | structure (optional, additive):                              |
     |   items:    item set -> key, variables                       |
     |   topology: grid | mesh | graph | geometry | membership      |
     |   fields:   sampling, domain, support, reconstruction        |
     | physical layout (when needed): names, axes and indices       |
     +--------------------------------------------------------------+
        |
        +-- operations: (model, data) -> (new model, new data)
```

## 2. Rules the whole method rests on

1. **Pair data with its model.** A researcher can inspect a model alone or open data
   with their preferred library. Operations on a dataset use the pair.
2. **Models are frozen.** Changing a description makes a new model. Statistics or tags can
   then never leak from one dataset (train) into another (test) through a shared object.
3. **Describing never touches the data, and changing data makes a new model too.**
4. **The model wins over file attributes.** On save, units and names are written from the
   spec, whatever the file said before; a vocabulary profile does the writing (P1).
5. **Colour is separate from meaning.** `scale` and `display_anchor` only choose colours.
   Whether a value wraps around (an angle, an hour of the day, a day of the year, a season) is
   `period`. A wrapping variable is not processed like an ordinary one: how it is encoded,
   reduced or normalised is its own treatment, specified in the experiment's config (its
   structure is Open), and the period never applies one by itself.
6. **Declare where the data is made.** Datasets you build are described in code next to the
   code that makes each variable. Sources you only read are described in a YAML file.
7. **The form is fixed; relations are optional facts.** A table stays a table when its
   rows are grouped, linked or ordered. Declaring a relation adds a reading; it never replaces
   the form.
8. **The task chooses the reading.** Which relations an analysis uses (none, for a
   column-level review; the grouping, for comparing users) is the config's choice, like the
   choice of inputs.
9. **Structure is declared, never read from storage.** A file's dimensions are not a
   topology and its chunks are not cells until the model says so.
10. **A variable means the same in every reading.** Moving to a reading that needs a
    choice (a threshold, an interpolation) makes a new dataset with provenance (rule 3).
11. **The core knows no vocabulary.** CF attribute names, catalogue fields and coding
    systems are translated by profiles outside the model (P1).
12. **Operations make new pairs.** Averaging, converting, reshaping or differencing data
    returns new data with a new model whose specs are derived, never copied (section 6.2). An
    operation that the specs say is wrong (the ordinary mean of an angle, the sum of a
    temperature, the maximum of an hour of the day) is refused.
13. **Units are spelled as UDUNITS reads them** (chosen for geoscience; units for other fields wait for a lab discussion), which is what CF requires: `m s-1`,
    `kg kg-1`, `degrees_north`. This is a unit syntax, not a vocabulary: the core still knows
    no CF attribute names (rule 11).

## 3. Describing the dataset as a whole

| Blank | Question to ask | Example |
|---|---|---|
| `name` | A short identifier other models will refer to. | `visits` |
| `title` | What a person should call it. | `clinic visits, one row per patient and visit` |
| `form` | Is the data a table (rows and columns) or an array over dimensions? | `table`; a reanalysis cube `array` |
| `items` | What item sets are there? Which combination of variables uniquely identifies an item in each set? | `users: {key: [user_id]}`, `user_months: {key: [user_id, month]}` |
| `key` | Which variables together identify one item? For a single [item set](#51-item-sets), you can declare its key at the top level. | `[patient_id, visit_time]` for visits or `[time, depth, latitude, longitude]` for grid cells |
| `topology` (optional) | Which relations hold among the items? (section 5.2) Leave it out when there are none. | `{kind: membership, member: user_id, ordered_by: month}` |
| `fields` (optional) | Which variables are samples of a continuous quantity, and what does one value stand for? (section 5.3) | `tp: {space: cell_mean, time: [sum, 1H]}` |
| `provenance` | Where did it come from, so a result can be traced and rebuilt? Raw files: source, citation, version, sha256, access date for sources revised after the fact. Built files: the step, its settings, the fingerprints of its input models. | see section 8 |

### 3.1 Reading the model as a catalogue entry

Use `Model` to query availability across the supplied catalogue. This
example needs no dataset, array library or ML configuration.

```pycon
>>> from jrt.datamodel.model import Model
>>> from jrt.datamodel.spec import Spec
>>> model = Model({
...     "observation_time": Spec("quantitative", is_anchor=True, available="self"),
...     "elevation": Spec("quantitative", available="always_known"),
...     "rain": Spec("quantitative", available="observation_time+1H"),
...     "wind_speed": Spec("quantitative", available="observation_time+3H"),
...     "genesis_time": Spec("quantitative", is_anchor=True, available="self"),
... })
>>> when = model.available("rain")
>>> print(when)
observation_time+1H
>>> print(model.available_at(when))
['observation_time', 'elevation', 'rain']
>>> rows = model.availability_table(at="observation_time+1H")

```

The table returns a list of dictionaries in catalogue order.

| variable | available | status |
|---|---|---|
| observation_time | observation_time | available |
| elevation | always_known | available |
| rain | observation_time+1H | available |
| wind_speed | observation_time+3H | later |
| genesis_time | genesis_time | undetermined |

The boundary is inclusive. At exactly one hour, rain is known even if
an experiment uses it as a target. The catalogue cannot tell whether genesis has
occurred by then. Switching to `model.available_at("genesis_time")` asks
the same question relative to genesis. Neither query changes the model.

`is_available_by(available, at)` returns `True` for available, `False` for
later and `None` for undetermined. Missing declarations, unrelated anchors
and nonzero steps compared with elapsed time all give `None`. An unknown
variable name raises `KeyError` in `model.available(name)`. A decision
point must name a permitted anchor.

**Planned catalogue and feature selection.** The current queries use
declared availability. Computing effective availability from time support
and selecting eligible ML inputs are separate steps for later work.

In a notebook, read the model YAML and display the variables as a table. Check the specs,
references between declared variables, item sets, topologies and availability rules using
the description alone. This must work without NumPy, pandas, xarray or access to the data.

For example, the monthly activity model in [§8.2](#82-a-table-with-a-grouping-a-panel)
stamps each month's totals at the start of the month. Here are four rows from the
catalogue, comparing availability at `month` and `month+1M`. This example illustrates
the planned calendar support (P9).

| Variable | Unit | Effective availability | Known at `month` | Known at `month+1M` |
|---|---|---|---|---|
| `country` | — | always_known | yes | yes |
| `volume` | USD | month+1M | no | yes |
| `pnl` | USD | month+1M | no | yes |
| `churned_at` | — | churned_at | undetermined | undetermined |

One month later, the totals become available. The catalogue cannot order
`churned_at` relative to the monthly coordinate from these declarations.
An experiment can choose churn as its target in either case. Changing the
decision point or target leaves the source model intact.

### 3.2 Finding a variable in the data

Give every variable a **logical name** in `specs`, including identifiers and positions. If the
source uses different names or packs several variables into an array, describe the **physical
layout** alongside the specs in the model document. The layout tells a reader which stored
name, axis or index corresponds to each logical name. The exact syntax is open
([design §15](jrt-v3-design.md#15-open-questions), question 18).

Suppose a NumPy array has shape `(100, 10, 32, 64, 4)`. Its axes, in order, are time,
pressure, latitude, longitude and a packed variable axis. A second copy of the dataset
stores each quantity separately in NetCDF. Both descriptions can use the same logical names.

| Logical name | NumPy data opened by the user | NetCDF data opened with xarray |
|---|---|---|
| `temperature` | `data[..., 0]` | `ds["t"]` |
| `humidity` | `data[..., 1]` | `ds["q"]` |
| `pressure` | `levels` along axis 1 | `ds["plev"]` |

The layout identifies the pressure axis and its coordinate source. The ten pressure
values live in the data, just as the timestamps and longitudes do. Axis length alone
cannot tell us whether index 3 represents 850 hPa. Once the arrays are available, check
that the coordinate length matches the axis and that each declared index exists.

The **model fingerprint** covers the scientific description. Moving `temperature` from
index 0 to a named array, converting the file format or rechunking the array preserves it
when the description is unchanged. Changing the declared unit or availability changes it.
The **store fingerprint** accounts for the physical data and its mapping. A model YAML
round trip must preserve the mapping even though it is excluded from the model fingerprint.

## 4. Describing one variable: ten questions

Use these questions to describe each variable. Q6 separates an experiment’s decisions from the spec.

**Q1. What does the value mean?** The `value_type` field uses Munzner's
attribute types. For example, a hurricane category stored as an integer
has an ordinal `value_type` and an integer `dtype`.

- `categorical` values identify groups without an inherent rank, such as countries.
- `ordinal` values have a meaningful rank, such as severity grades. Supply
  the ranking or a sorting direction in `order` (Q4).
- `quantitative`: numbers you can subtract (a price, a temperature, a time).

A complex value (an FFT coefficient, a complex amplitude) is `quantitative` with a complex
`dtype` (Q3). It is drawn, compared or fed to most models through a real part taken by an
operation: `abs`, `phase`, `real` or `imag` (section 6.2).

The [`Spec` constructor](../src/jrt/datamodel/spec.py) accepts a string or
a `ValueType` member and stores the enum member. Supply all other fields
by keyword. When migrating an older declaration, remove `structural_role`
from the mapping or drop the second positional argument from the call.

```pycon
>>> from jrt.datamodel.spec import Spec, ValueType
>>> height = Spec("quantitative", unit="m")
>>> assert height.value_type is ValueType.QUANTITATIVE
>>> assert height == Spec(value_type=ValueType.QUANTITATIVE, unit="m")

```

**Q2. How does the variable fit into the dataset?** The [item set](#51-item-sets)
declares which variables together identify one item. In a single vertical profile
with one sample per height, height is the key. In a station list, the station ID
is the key and height describes the station. The same height spec works in both.

```pycon
>>> from jrt.datamodel.itemset import ItemSet
>>> profile = ItemSet(key=["height"], variables=["temperature"])
>>> stations = ItemSet(key=["station_id"], variables=["height"])
>>> assert "height" in profile.key and "height" in stations.variables

```

When spatial relationships matter, describe the coordinates in the dataset's
[geometry or grid](#52-topology-optional-relations-among-items). These declarations
are planned. The experiment chooses how to use the values (Q6).

**Q3. Unit and storage type?**

Declare `unit` and `dtype` independently when you know them or want to
specify a requirement for downstream computation. Each accepts a nonblank
string. Omit either field or pass `None` to leave it unspecified. The
catalogue preserves the spelling you supply.

```pycon
>>> from jrt.datamodel.spec import Spec
>>> wind = Spec("quantitative", unit="m s-1")
>>> assert wind.dtype is None
>>> ratio = Spec("quantitative", unit="1", dtype="float32")

```

An unspecified unit leaves the physical meaning open. Use `unit="1"` to
declare a dimensionless ratio explicitly. In YAML, quote `"1"` to keep it
a string. A `dtype` declaration records the intended type. Code working with
the arrays must enforce any precision requirement. Constructing a `Spec`
never casts data or changes a backend's numerical settings.

- `unit`: in the CF spelling, the syntax UDUNITS reads: a space for a product, an
  appended integer for a power, `/` allowed (`m s-1`, `kg m-3`, `J kg-1`, `W m-2`,
  `degrees_north`, `1` for a dimensionless ratio). It is written to files exactly as you spell
  it, so pick one spelling and keep it. One module parses it (`datamodel/units.py`); which
  parser sits behind it is Open (pint with UDUNITS preprocessing, MetPy's registry, cf-xarray's,
  or `cf-units`). Two things are not units: CF time units (`days since 1900-01-01`) belong to
  decoding time positions, and non-physical units (`USD`, a count of users) are defined by
  whoever needs them.
- `dtype` examples include `float64`, `Int64` for integers that can be missing,
  `string`, `category`, `bool` and `complex128`. In YAML flow style, quote
  `"datetime64[ns]"`. `dtype_family(dtype)` recognises common spellings
  without importing an array library. An unknown or omitted dtype returns
  `None`. Checking compatibility with the actual data is planned.
- Use `tz` for the time zone and `fmt` for the parse format of text timestamps. Give
  every time position a `tz` or a datetime `dtype`: that is how code recognises time (for
  causal splits and the `causal` symmetry).
- (Deferred) `calendar` would identify the time coordinate's calendar. For example,
  `360_day` has twelve 30-day months. A calendar month in other calendars can vary
  with the reference date. See P9.
- A variable named `t` can describe temperature. A timing expression such
  as `t+1H` can refer to it only if it has anchor permission (Q7).

**Q4. What values are possible, plausible and worth showing?** A `Spec` accepts
three optional ranges in the variable's unit.

| Field | What it says | How stable | Read by | A value outside it |
|---|---|---|---|---|
| `bounds` | inclusive physical limits, such as latitude from −90° to 90° | fixed for that quantity and unit | validation and, optionally, min-max normalisation | an error |
| `data_range` | the declared plausible range (sea-level pressure 870 to 1084 hPa) | stable across datasets and scenarios | normalisation | allowed and counted; outliers stay visible |
| `display_range` | where colours go by default | per figure family | figures | the colorbar extends |

Supply a list or tuple in ascending order. Equal endpoints can describe
a single value. Use `None` (`null` in YAML) for an unspecified side. `Spec`
copies each pair into a tuple and stores numeric endpoints as finite floats.
It rejects integers that would lose precision in that conversion.

```pycon
>>> from jrt.datamodel.spec import Spec
>>> latitude = Spec(
...     "quantitative", unit="degrees_north",
...     bounds=[-90, 90], data_range=[-60, 60], display_range=[-90, 90],
... )
>>> assert latitude.bounds == (-90.0, 90.0)

```

Each specified endpoint must fall within the physical limits, even if the
other side is open. Here a display range of `[-100, 100]` would raise
`ValueError`. The plot can show a wider interval than the normaliser uses.

The catalogue checks declarations without reading observations. A future
min-max transform can use two distinct finite physical limits when
`data_range` is absent. The bounds `[0, null]` for kelvin alone cannot
supply a maximum. Standardisation requires a mean and standard deviation.
The experiment supplies those statistics or fits them on training data.

**Categories and order.** Use `categories` to declare which labels are allowed.
Use `order` to describe how they should be arranged.

| Value type | `categories` | `order` |
|---|---|---|
| Categorical | Optional | Optional presentation order |
| Ordinal | Optional | Required rank order |
| Quantitative | Omit | Omit |

```pycon
>>> from jrt.datamodel.spec import Spec
>>> severity = Spec("ordinal", order=["low", "moderate", "high"])
>>> assert severity.categories == ("low", "moderate", "high")
>>> gauge = Spec("categorical", categories=["tipping", "weighing"])
>>> assert gauge.order is None
>>> mode = Spec("ordinal", categories=[2, 10, 1], order="ascending")
>>> assert mode.categories == (1, 2, 10)

```

An explicit sequence in `order` supplies the categories. If you give both
sequences, they must contain the same labels with the same types. The
explicit order wins. Supply a nonempty list or tuple of unique strings,
finite numbers or booleans. The spec stores a tuple. Labels retain their
scalar types. A vocabulary containing `True` and `1` is ambiguous under
Python lookup and is rejected, as is one containing `1` and `1.0`.
Separate specs with those different labels remain distinct. Numeric bounds,
anchors and periods are floats. A signed zero is stored as positive zero.

`ascending` and `descending` sort declared labels by their natural order.
Without a declaration, `categories` stays `None` and the spec retains the
direction for later use. Discovering observed labels requires the data.
An experiment can filter for a subset while the source catalogue keeps
its full vocabulary. Creating a spec never filters rows.

**Period.** For a quantitative variable, `period` is the length of a complete
cycle in the variable's unit. Use a positive, finite number. Omit the field
or pass `None` when no cycle is declared. A period of zero is invalid.

```pycon
>>> from math import tau
>>> from jrt.datamodel.spec import Spec
>>> longitude = Spec("quantitative", unit="degrees_east", period=360)
>>> bearing = Spec("quantitative", unit="rad", period=tau)
>>> assert longitude.period == 360.0
>>> assert bearing.period == tau

```

Longitudes expressed from −180° to 180° and from 0° to 360° both have a
360° period. A regional sample can cover just 20° and still use the same
period. The catalogue stores the period as a float and leaves the choice
of origin, encoding, reduction and scaling to the operations that use it.
No values are wrapped during construction. How to represent cyclic
categories such as seasons remains open (design question 9).

`spec.is_complex` identifies a declared complex dtype. Ranges describe the
modulus. Checking those ranges against arrays belongs to the planned `Loaded` checks.

**Q5. How should it be coloured?**

`spec.scale` stores the declared `Scale` member or `None`. Read
`spec.effective_scale` for the default when no scale was supplied.
Ordinal and real quantitative values default to sequential. Categorical
and complex variables have no numerical colour scale. Neither numerical
anchor below grants permission to reference a variable in time (Q7).

- `scale`:
  - `sequential`: low to high (the default for numbers).
  - `diverging`: a meaningful middle. Give `display_anchor` (a change or an anomaly: 0; a
    temperature around freezing: 273.15 K).
  - `cyclic`: it wraps (needs `period`).
  - None for categorical values, which get a qualitative palette.
- Longitude is `diverging` around 0 with `period` 360: diverging colours; how its wrapping is
  treated is the config's business (Q4).
- Two anchors, one for each use: `display_anchor` is the centre of a diverging colour map, and
  `data_anchor` is the pinned shift of normalisation. Each is a meaningful middle of the
  quantity (0 for a wind component or an anomaly, 273.15 K for freezing), never the data's
  midpoint, which is a statistic of one split. They are often equal and may differ: a
  temperature can be coloured about freezing and scaled about a declared typical value.
- Where a figure's colour limits come from, in order: the figure's config; the spec's
  `display_range`; a robust percentile of the data. `bounds` only clips; it is never the colour
  floor (a colour scale starting at a lower bound of 0 flattens every variation of a quantity
  that never comes near 0).
- A complex variable has no colour of its own: a figure takes a real part first (Q1).

**Q6. Who decides how the variable is used?** The experiment chooses
inputs, targets and any metadata it needs. A variable has no default
experimental role. Leave `role` out of the spec.

A grid can use latitude as a dimension. A point View can expose
latitude as a coordinate alongside temperature. A neural field can use
that coordinate as input. A track forecast can predict a future latitude.
Changing these choices preserves the source model fingerprint (§6).

A prediction can itself be described in an output dataset. Its spec can
record the target's unit and the trained model's fingerprint in its
provenance. A later experiment may use the forecast once it is available.

**Q7. When is the value first available?** The `available` field describes the
earliest point at which you could compute a value. A forecast issued at iteration
100 for iteration 105 can be available at 100. Its target is five iterations ahead.

Use `available: always_known` when the value is known at every decision point
in the experiment. A prescribed boundary condition can vary with time and
still qualify if the full schedule is known in advance. Conversely, a storm's
final peak intensity is a single value that becomes known only in hindsight.
The reserved keyword `always_known` stands alone. It takes no offset.

[`Availability`](../src/jrt/datamodel/availability.py) stores an anchor and
a signed offset. Calling `Availability()` explicitly declares `always_known`.
An omitted `available` field makes no such declaration.
`Spec` accepts an expression or an `Availability` object and stores the
canonical expression. For example, `t+60min` becomes `t+1H`.
`spec.anchor_name` gives the unresolved name, here `t`.

**Declaring an anchor.** Set `is_anchor: true` to let other variables refer
to a coordinate or event. The default is false. Every anchor must explicitly
declare `available`. Even a timestamp in a key needs explicit permission
to serve as an anchor. A variable can anchor another variable even when
an experiment chooses it as its target.

```yaml
specs:
  observation_time: {value_type: quantitative, tz: UTC,
                     is_anchor: true, available: self}
  genesis_time: {value_type: quantitative, tz: UTC,
                 is_anchor: true, available: self+6H}
  developed: {value_type: categorical, dtype: bool,
              available: genesis_time+2D}
```

`self` names the variable being described. It refers to the event itself,
without recursively looking up its availability. For genesis at noon,
`self+6H` means its timestamp becomes known at 18:00. The two days in
`genesis_time+2D` still start at noon. The keywords `self` and `always_known`
are reserved and cannot name anchors.

Use [`resolve_anchor_references`](../src/jrt/datamodel/model.py) with the
specs for the variables you want to check and their anchors. It checks
names and permissions without opening the data. Each variable name must be
a string containing at least one Unicode alphanumeric character. Names like
`$pressure`, `temperature (K)` and `ΔT` are valid. The catalogue preserves
spaces and punctuation. Quote YAML names such as `"on"` that might otherwise
be read as booleans. An ordinary variable with no declaration gets `None`.
Checking physical compatibility and input eligibility requires additional information.

**Migrating from `reference_time`.** If your model used `reference_time="time"`,
write `time+1H` wherever a declaration or query used `t+1H`, then remove the
argument. Keep `t+1H` if the anchor itself is named `t`.

**Simulation example.** Suppose a solver advances by 1 ms per iteration and
saves every 100th state, starting at iteration zero.

| Stored index | Solver iteration | Elapsed time |
|---|---|---|
| 0 | 0 | 0 ms |
| 1 | 100 | 100 ms |
| 5 | 500 | 500 ms |

With those relationships, `index+5`, `iteration+500` and `time+500ms` describe
the same advance from the first row. Here `index`, `iteration` and `time` are
example coordinate names. Keep them distinct when parsing. A step count
can be converted to elapsed time only when the relationship is known.
With adaptive timesteps, the recorded times may be needed.

**Offsets.** Use `Offset` from `jrt.datamodel.availability` to describe a
displacement before choosing an anchor. For example, `delay = Offset(30, "min")`
can be reused in `Availability("t", delay)` and `Availability("self", delay)`.
An offset without a unit counts steps. Supply the unit only once.

Add or subtract two offsets before attaching an anchor. For example,
`Offset(6, "H") + Offset(30, "min")` equals `Offset(390, "min")`.
Both operators return a new offset. A zero offset works with steps or
durations. Combining nonzero steps with a duration raises `ValueError`
because the duration of a step depends on the dataset.

Use `shift_available(available, shift)` to apply a signed `Offset` to an
existing declaration. Shifting `time+6H` by `Offset(-6, "H")` returns
`time` and leaves the original unchanged. Shifting a prescribed schedule
keeps it `always_known`. Writing `always_known+6H` is still invalid because
the keyword stands alone.

**Fixed durations.** Supply an integer or a Python `Fraction` with a unit.
JRT stores nonzero durations as exact fractions of a second. For example,
`Availability("t", 60, "min")` and `Availability("t", 1, "h")` compare equal.
For a decimal quantity use `Fraction("0.1")` to express exactly one tenth.
The constructor rejects floating-point offsets.

The display uses the largest unit that gives a whole count. For example,
5400 seconds displays as `t+90min`. If no unit gives a whole count, the
display preserves the fraction in seconds, as in `t+1/3s`.

[`parse_available`](../src/jrt/datamodel/availability.py) checks spelling before
reference resolution. Anchor names start with an ASCII letter or underscore, followed
by ASCII letters, digits or underscores. Only durations accept decimal and
fractional magnitudes. Calendar arithmetic is deferred.

```
available := always_known | <anchor> | <anchor>(+|-)<offset>
anchor    := self | <declared anchor name>
offset    := <whole step count> | <magnitude><duration unit>
```

After validating the expression, reduce a zero offset to the anchor alone.
`iteration+0` and `iteration-0` both become `iteration`. Likewise, `time+0s`
becomes `time`. The coordinate's unit belongs in its specification.
`always_known+0` is invalid because the reserved keyword takes no offset.

| Value | Meaning | Example |
|---|---|---|
| `always_known` | known at every decision point | a station's elevation or a prescribed forcing schedule |
| `iteration+5` | five solver iterations later | a difference that uses a future solver state |
| `t` | at the timestamp named `t` | a measurement taken then |
| `t+6H` | 6 hours after its timestamp | a centred difference over plus and minus 6 h |
| `t-6H` | 6 hours before its timestamp | a forecast issued 6 h before its valid time |
| `t+1M` | one calendar month later | a monthly total stamped at the month's start |
| `genesis_time` | once that event has happened | whether a wave developed |
| `genesis_time+2D` | 2 days after the event | a label final only once best tracks are revised |

Notes:
- Minutes are `min`, never `m`: `m` and `M` would differ only by case. Code refuses `m`.
- Fixed durations accept `W`, `D`, `H`, `min`, `s`, `ms`, `us`, `ns`, `ps`, `fs`
  and `as`. Subsecond labels run from milliseconds through attoseconds.
- `M` and `Y` denote whole calendar months and years in the planned examples.
  They have no universal conversion to seconds.
- Lowercase `h`, `d` and `w` are accepted for hours, days and weeks. Calendar
  labels, including lowercase `y`, await calendar support.
- Every reference must resolve to a variable marked `is_anchor: true`.

A forecast can have both `valid_time` and `issue_time` as anchors. Write
`issue_time` for a value known at issuance or `valid_time-6H` for a value
known six hours before the forecast's valid time.
Comparing anchors on two different time variables (a forecast's issue time against its valid
time) needs either the data or a declared lag between them; which is Open.

`available` never hides data. Hindsight variables stay in the tables for labels,
splits and plots. `available_at` uses timing alone. The planned feature-selection
step will check the experiment's requested inputs against the decision point.
`at` can also carry an offset (`at='t+1D'` for an analysis allowed a one-day lag).
A feature passes the availability check if it is `always_known` or available
by the decision point on a comparable coordinate. The experiment decides
whether using a known event timestamp is legitimate for the task.
Undetermined timing cannot establish input eligibility. A missing
observation has its own policy (Q8).

**Declared timing today.** Supply the earliest time at which the stored
value can be computed. For a one-hour sum labelled at the start, the
last observation arrives at `t+1H` if observation delay is zero. Declare
`t+1H`. The catalogue uses that declaration directly.

**Planned effective timing.** A future operation may derive a lower bound
from its input delays and window (§5.3). Count the window once. The example
above must remain `t+1H` after checking its support. A separately reported
publication delay can further restrict operational use (P7). Automatic
timing across inputs is deferred. Provenance alone supplies no timing (Q9).

A **footprint** records the earliest and latest offsets an operation reads
relative to its output timestamp. Both bounds are `Offset` objects. For one
input with a fixed delay, the last sample arrives at the upper bound plus
that delay.

Suppose hourly observations arrive one hour after measurement. The same
six-hour mean over 09:00–15:00 becomes known at 16:00 with any of these labels.

| Label | Output timestamp | Footprint | Known relative to the timestamp |
|---|---|---|---|
| Start | 09:00 | `[0, +6H]` | `t+7H` |
| Centre | 12:00 | `[-3H, +3H]` | `t+4H` |
| End | 15:00 | `[-6H, 0]` | `t+1H` |

```pycon
>>> from jrt.datamodel.availability import Footprint, Offset, parse_available, shift_available
>>> window = Footprint(Offset(-3, "H"), Offset(3, "H"))
>>> observations = parse_available("t+1H")
>>> print(shift_available(observations, window.hi))
t+4H

```

Here the researcher chooses the window and shifts one known observation
delay by the last sample's offset. This calculation reads no samples and
leaves the catalogue unchanged.

**Fitted parameters** such as an SVD basis cannot be available before the
last required training observation. The planned loader will check this
against the split (design §7.5). Leave the timing undeclared when the
relationship to the training cutoff is unknown.

`parse_available` reads these expressions using the Python standard library.

**Q8. What does a missing value mean?** `Spec` stores a `Missing` member.
Omitting `missing` or passing Python `None` selects `Missing.NONE`.

- `not_applicable`: the value cannot exist (the discharge date of a patient still in
  hospital, a cell that belongs to no object, the churn date of an active user).
- `unknown`: it exists but was not recorded (a sensor gap, an unanswered question).
- `none` means no missing values are expected. `to_dict()` always writes
  this policy, even when you accepted the default.

**Q9. Is it derived from other variables?**

`Spec` records provenance separately from availability. Supply source names
in calculation order in `derived_from`. The spec copies them into a tuple.
`derivation` is descriptive text such as `7-day rolling mean of daily_cases`.
The catalogue never executes it or infers a publication time from the inputs.

Declare the result's unit, ranges and timing independently. For example,
dividing a distance by a duration changes the unit. Programmatically adding
a derived variable to a new catalogue is deferred.

**Q10. Names for people and for files?**
- `long_name`: what a person reads.
- `symbol`: the same for titles, as mathtext (`'$-\langle\vec V\cdot\nabla m\rangle$'`).
- `standard_name`: the name in a standard vocabulary your field uses, when one exists (the CF
  conventions in the geosciences, a coding system such as ICD or SNOMED in medicine).
  The core stores it; a profile interprets it.
- `meta`: free text. Never extents (dates, boxes): those come from the data.
- `references` declares a foreign key such as `stations.station_id`. `Spec`
  checks the form `item_set_or_model.variable`. Checking the referenced
  values requires access to the data.

**Putting a variable in the catalogue.** You can pass a frozen `Spec` directly
or supply its fields as a mapping. Include `value_type` and any fields
required for that declaration. `Model` constructs a `Spec` from the fields,
so editing a list in the original mapping leaves the catalogue unchanged.

```pycon
>>> from jrt.datamodel.model import Model
>>> from jrt.datamodel.spec import Spec
>>> stamp = Spec("quantitative", tz="UTC", is_anchor=True, available="self")
>>> rain = Spec(
...     "quantitative", unit="mm", bounds=[0, None],
...     available="time+60min", missing="unknown",
... )
>>> assert rain.available == "time+1H"
>>> fields = rain.to_dict()
>>> assert Spec(**fields) == rain
>>> model = Model({"time": stamp, "rain": fields})
>>> fields["bounds"][0] = -1
>>> model.specs["rain"].bounds
(0.0, None)
>>> assert model.available_at("time") == ["time"]
>>> assert model.available_at("time+1H") == ["time", "rain"]

```

## 5. Describing the structure

### 5.1 Item sets

An item set is a collection of items of one kind, such as stations,
observations or grid cells. It lists the variables that describe those
items (their *location* in UGRID terminology) and declares a `key`.
The values of the variables in the key must be unique **in combination**
within that item set.

| Item set | What one item represents | `key` |
|---|---|---|
| [Station list](#7-the-template-fill-in-the-blanks) | One station | `[station_id]` |
| [Hourly observations](#81-a-table) | One station at one time | `[station_id, time]` |

In the hourly table, a station reports at many times and several stations
can report at the same time. Only the pair must be unique. This is a
**composite key**. It combines a categorical station ID with a quantitative
timestamp. Both tables can share the station ID spec.

Give `ItemSet` a nonempty list or tuple of distinct key names, even for
a single key column. The key variables already belong to the item set.
Use `variables` for any additional names. Both fields preserve spelling
and declaration order. Use `membership` to check whether a name appears
in either field. This frozen set has no defined order.

```pycon
>>> from jrt.datamodel.itemset import ItemSet
>>> stations = ItemSet(key=["station_id"])
>>> stations.variables
()
>>> observations = ItemSet(key=["station_id", "time"], variables=["rainfall"])
>>> observations.key
('station_id', 'time')
>>> "time" in observations.membership
True
>>> from dataclasses import replace
>>> updated = replace(observations, variables=(*observations.variables, "evaporation"))
>>> updated.variables
('rainfall', 'evaporation')
>>> "evaporation" in updated.membership
True
>>> "evaporation" in observations.membership
False
>>> observations.variables
('rainfall',)

```

Both item sets can use `station_id`. Within one item set, repeating a name
in either field or listing a key name in `variables` raises `ValueError`.
Checking whether two rows have the same station and time requires the data.

Omit `items` or pass `None` to build a catalogue before deciding on the
structure. Once you supply a mapping, every variable must belong to at
least one item set and every member must have a spec. An empty mapping
therefore works only with an empty catalogue.

```pycon
>>> from jrt.datamodel.model import Model
>>> from jrt.datamodel.spec import Spec
>>> catalogue = Model({
...     "station_id": Spec("categorical"),
...     "time": Spec("quantitative"),
...     "rainfall": Spec("quantitative", unit="mm"),
...     "elevation": Spec("quantitative", unit="m"),
... })
>>> stations = ItemSet(key=["station_id"], variables=["elevation"])
>>> model = replace(catalogue, items={"stations": stations, "observations": observations})
>>> list(model.items)
['stations', 'observations']
>>> catalogue.items is None
True

```

Leaving out `stations` would strand `elevation` in the catalogue and raise
`ValueError`. The model keeps a read-only copy of the mapping. Availability
queries still use the whole catalogue. Whether an anchor must belong to
the same item set or can be reached through a declared relation is open
([design §15](jrt-v3-design.md#15-open-questions), question 20).

The [grid in §8.3](#83-a-field) uses `[time, lat, lon]` as its key. All
three variables are positions. A storm track might use `[storm_id, time]`
instead. Latitude locates a sample in both datasets and belongs to the
key only in the grid example.

Declare more than one item set when items of different kinds coexist:
- a panel: users, and user-months;
- a network: nodes and links;
- a mesh: nodes, edges, faces, volumes;
- a staggered model grid: cell centres and cell faces;
- composites with class differences: cells per class, and contrast cells with no class.

In the planned YAML format, a single item set can use a top-level `key`
and omit `items`. In Python, use the `items` mapping even for one item set
when you want membership checked.

### 5.2 Topology: optional relations among items

To define a custom relationship, subclass [`Structure`](../src/jrt/datamodel/structure.py)
and implement `validate(self, specs, items)`. Check the declaration's own
fields when constructing it. Use `validate` for checks that need other
declarations. For now, call `relation.validate(model.specs, model.items)`
on a model with declared item sets. Automatic validation by `Model` and
the concrete topologies below are planned.

A topology records a relation that holds among items. It describes; it never stores data,
and it never changes the form. A table with no topology is a plain table whose rows can be
shuffled. ("Relation" in E. F. Codd's relational model means the table itself; a topology
is a relation among its rows.)

| `kind` | Reading it adds | Declares | Example |
|---|---|---|---|
| `grid` | none by itself; a field declared on it adds "field" | `dims`, `periodic`, `spacing` (uniform, irregular, curvilinear), `metric` (cartesian, spherical), `stagger` (offsets in cells per variable) | reanalysis on lat-lon, an image |
| `mesh` | network | `nodes`, `elements` (faces, edges, volumes), `connectivity` variables, `start_index`, `fill_value` | ocean or ice model on triangles |
| `graph` | network | Node and link item sets, the two endpoint variables and direction (undirected by default). Endpoint and weight syntax are open. | wave splits, river networks |
| `geometry` | geometry | `shape` (coordinate variables or a geometry column), `shape_type`, `crs` | stations, particles, polygons |
| `membership` | sets; lists with `ordered_by`; tree with `parent` | `member`, `mode` (partition: one value per item; cover: a membership table), `sets`, `ordered_by`, `parent` | monthly rows per user, wave classes, detected objects |

The same item set can participate in several structures. A station can
have coordinates in a geometry and be a node in a network. The planned
`Tree` subclass of `Graph` adds constraints that general networks lack.
See [§8.4](#84-a-network) for an example with directed links.

**Membership** means that items belong to groups. Each item names its group in the
`member` variable (each user-month row names its `user_id`), and `sets` can point to an
item set describing the groups themselves (the `users` table). With `mode: partition` an
item is in one group or none (a wave in one class, a cell in one detected object); with
`mode: cover` an item can be in several, listed in a table of (item, group) pairs.
`ordered_by` makes each group a sequence (months within a user, points along a track), and
`parent` nests groups inside groups. Together these cover Munzner's clusters, sets, lists
and hierarchies. Membership identifies the groups. A group holdout keeps each group
whole. A temporal holdout asks a different question and must specify how
it treats groups spanning the boundary.

`stagger` matters for model output on Arakawa grids (u, v, w on cell faces, scalars at
centres): stacking u and T as co-located channels misplaces one by half a cell. Regridded
reanalysis output usually has no stagger.

**(Proposed) A grid with an origin.** A field sampled in a frame that follows an object (a
wave, a cyclone, an eddy) has dimensions that are offsets from a position belonging to another
item set. `origin` names, for each offset dimension, the position it is measured from:

```yaml
topology:
  frame_grid: {kind: grid, items: cells, dims: [rely, relx],
               origin: {relx: centre_lon, rely: centre_lat}, metric: spherical}
```

Computing absolute coordinates from an origin and offsets changes values.
That calculation is an operation. A View can then arrange the result. Translation then means "the same offset from the object", which is what an
object-relative convolution relies on. The offsets' unit is whatever the `relx` and `rely`
specs say (degrees, kilometres, cells).

### 5.3 Fields: support and reconstruction

A field is a continuous quantity sampled on a `grid`, `mesh` or `geometry` topology. It is
defined by four answers, none of which is "stored on a grid":
- `domain`: the position variables spanning the continuous space-time;
- `sampling`: the topology the samples sit on;
- `support`, per variable: what one stored value stands for:
  - `space`: `point`, `cell_mean` or `cell_sum`;
  - `time`: `instant`, or `[method, duration]` with method `mean`, `sum`, `max` or `min`
    and the duration in the units of Q7 (`1H`, `30min`, `1M`);
  - `label`: where the time stamp sits in the window: `start`, `centre` or `end`;
  - `extensive`: the value sums when aggregated over space (regrid it conservatively);
  - `bounds`: a variable holding cell edges;
- `reconstruction`: how values exist between samples: `none`, `nearest`, `linear`,
  `conservative`, `kernel` (SPH) or `basis` (finite elements), with `params`.

The following planned checks use the input delay for a window to
derive the earliest possible result (Q7). A stored result already declaring
that time receives no additional shift.

| Support | Input availability | Earliest result |
|---|---|---|
| `[sum, 1H]`, label `end` | `t` | `t` |
| `[mean, 30min]`, label `start` | `t` | `t+30min` |
| `[mean, 6H]`, label `centre` | `t+1H` | `t+4H` |
| `[sum, 1M]`, label `start` | `t` | `t+1M` |
| `[mean, 1M]`, label `centre` | observation time | unresolved without explicit timing and calendar information |
| any | `always_known` | unchanged when the full schedule is known |

This table is the footprint rule of Q7 applied to a stored value: a window stamped at its
start has the footprint `[0, +window]`, one stamped at its centre `[-window/2, +window/2]`.
One variable takes its support from one field only; `check()` reports a variable given support
by two.

The same flow can be sampled several ways: on a fixed grid (Eulerian), as particles keyed
by `(particle_id, time)` whose positions are measured (Lagrangian), or on a mesh. The
quantity and its variables stay the same; the sampling and reconstruction differ.

### 5.4 Readings and symmetries

The planned `model.readings()` returns the form's reading (`table`, or `multidimensional table` for an
array) plus what each topology and field adds (field, network, tree, geometry, sets, lists).
The proposed `model.domain_symmetries()` would report properties of the
domain. A sphere admits rotations, yet atmospheric dynamics depend on
latitude and terrain. An experiment chooses whether to impose a symmetry,
allow approximate behaviour or leave the model unconstrained. The reporting
interface remains open ([design §15](jrt-v3-design.md#15-open-questions), question 5).

| Property or operation | From | Possible use |
|---|---|---|
| `permutation(item set)` | the form, for item sets no topology mentions; graph and mesh nodes; geometry items | set pooling, attention without positions |
| `permutation(groups of user_id)`, `order(month) within user_id` | membership with `ordered_by` | per-group sequence models; groups are exchangeable |
| `translation(dim)` | a uniform grid dim with an equal metric step (any uniform longitude, global or regional) | convolution along that dim |
| `periodic(dim)` | a periodic grid dim (in addition to translation, never instead of it) | circular padding |
| `causal(time)` | a time dim | causal masking, time-ordered splits |
| `message_passing` | graph, mesh | graph neural networks |
| `hierarchy` | a tree, or nested sets | tree models, hierarchical pooling |

Each view (§6.1) may preserve or lose access to a property. For example,
flattening pixels into an unordered set hides the grid neighbourhoods.

On a spherical lat-lon grid, translation holds along longitude and only approximately along
latitude. Moving a pattern one cell east is a rotation of the sphere about its axis, so at a fixed
latitude every cell has the same shape. Moving it one cell north keeps north-south steps equal
(about 111 km per degree), but the east-west width of a cell shrinks with the cosine of
latitude: from 5 to 25 N it falls from 0.996 to 0.906, about 9 %.

A regional box is not periodic, but a convolution along its longitude is as valid as on an
image, which has edges too. So translation does not depend on periodicity; periodicity adds
circular padding.

## 6. One dataset, many readings; views and operations

Following [Munzner (2014)](jrt-v3-design.md#16-sources), the model describes
*what* the data is and the task explains *why* we use it. Views draw on
[Bronstein et al. (2021)](jrt-v3-design.md#16-sources) to represent data
as signals on geometric domains.

Monthly activity per user on a trading platform is a table. A column-level
review (distributions, outliers, correlations between columns) treats the rows as
independent and ignores the grouping. Comparing users, or modelling each user's history,
uses the grouping by `user_id` ordered by `month`. Both are valid on the same table; the
model declares the grouping once, and the config says which reading a task uses. Declaring
it pays off even when a task ignores it: a loader can warn that a random row split puts the
same user in train and test.

African easterly wave tracks can be read as a table of (wave, time) rows
or as a set of lines. Recorded splits can also describe a directed graph.

- Changing the reading preserves the source specs.
- A grid identifies the pixel arrangement. Choosing four or eight neighbours
  adds connectivity. Record that rule and graph on a derived model and
  preserve the source grid (design question 16).
- Extracting objects from a reanalysis field using a threshold creates
  a new dataset with its own model and provenance (rule 10).

A class can be either a grouping or a key, depending on the dataset being described. In
event-level data, `wave_class` is a membership: a partition of the events. After
compositing, it is a key: one composite per class. The compositing step turns the grouping
into a key, and the class's `available` event follows it through both.

### 6.1 Views

A View can use an attribute as a reference without changing the source spec.
For example, the operation `observation_time - genesis_time` derives a relative
time coordinate. The View can then arrange observations along that coordinate.
The derived coordinate requires both timestamps. Even an earlier observation
cannot be placed relative to genesis until the genesis time is known. If either
availability is unknown, the coordinate cannot be treated as a known input.
This prevents a retrospective alignment from revealing a future event.

A **variable** names a quantity in the dataset. A **channel** is a slot along an axis of
a tensor chosen for a particular use. The experiment determines channel order. For example,
temperature stored at index 0 in §3.2 could supply input channel 3 at 850 hPa and input
channel 4 at 500 hPa. Wind speed derived from two wind components could supply one channel.
The operation computes wind speed and derives its spec. The view places it in the tensor.

A view turns one reading of a dataset into another by ordering its axes, a reshape of a sort: it
merges, splits or moves axes, or appends coordinates as values, and never changes a value (patches
split H and W into H/h and W/w). Channels gather attributes along one axis; an attribute may be
derived from others in the data model, by an operation, with its derived spec. Data can be viewed in
multiple ways, and different views hold different properties, symmetries and limitations: a grid read as an image
keeps its neighbourhoods and opens convolution; read as individual positions in space, each
carrying its pixel values, it gains explicit coordinates for implicit models and loses its
implicit neighbourhood; a video cube read as a sequence, each frame's pixels laid out as
channels, keeps order in time and loses space. Not every view is possible for every source, so
each view declares the source types it accepts (form, topology, required axes). (Proposed: each
view also declares what its output keeps, gains and loses.)

| A view changes | A view keeps |
|---|---|
| the order of axes: merged, split or moved | every value, and every source spec including `unit`, `value_type`, ranges and period |
| the form (array to table and back) | field support (a cell mean stays a cell mean) |
| item sets and their keys; the topology (a grid read as points) | `available` (derived, never set by the view) |
| coordinates may become values (point coordinates), each with a derived spec | provenance, plus the view's settings |

- A view's output model can be computed, and checked, before any data is read: `view.model(src)`.
- A view given a source type it does not accept (patches on a mesh, tokenise without a time
  axis) is refused when its output model is computed, before any data is read.
- A view that needs a choice (a patch size, a window length) records the choice; one that is
  lossless records how to invert it (`flatten` records the shape it flattened).
- A step that changes values (a Fourier transform, an interpolation onto a grid) is not a view.
  Where such steps belong is open in jrt's design (question 15).
- A view never sets `available`; the output's is derived from its inputs (Q7). Differencing two class composites keeps every event its inputs wait for.
- Support must survive a view: an implicit network fitted on cell means as if they were point
  samples learns a smoothed field. The loader can consult the field's support declaration.
- The views jrt builds (identity, points, tokenise, patches, frames, channels, flatten) are
  listed, with what each accepts, keeps, gains and loses, in jrt's design, section 7.2. Whether
  graph is a view (its edges come from a neighbourhood rule) is open there (question 16).

### 6.2 Operations

An operation works on the arrays of one reading: a mean or maximum along a direction, a scale,
a conversion, a difference, a reshape. Every operation takes a pair and returns a new pair
(rule 12): `op(loaded, ...) -> Loaded`. The new specs are derived from the old ones, and the
model's provenance gains one step `{op, settings}`. Figures, views and feature pipelines use the
same operations, so a time mean is computed one way everywhere.

What each operation reads from the spec, and what it does with it:

| Operation | Reads | Does |
|---|---|---|
| `select`, `isel`, `where` | `value_type`, `period`, `order` | fewer items, same scientific meaning and a new provenance step. A quantitative `[lo, hi]` wraps with `period`, and a range covering a whole period selects everything |
| `reduce(how, over)`: mean, std, max, min, sum | `period`, support `extensive`, the position `over` | a periodic variable only with the treatment its config names, refused otherwise; sum only for extensive values or counts; the reduced position leaves the key and the grid; time support records the window where the method is supported (representation of `std` remains open). `available` is derived from the window (a seasonal mean is hindsight for any `t` inside it) |
| `convert(var, unit)` | `unit` | values, both anchors and all three ranges converted; the factor comes from the unit parser, never by hand |
| `scale(var, by, unit)` | `unit` | the new unit is required: a bare multiply would leave the spec's unit wrong |
| `anomaly(var, over=... or mean=...)` | `unit`, `period` | delta unit, `scale: diverging`, both anchors 0; a periodic variable only with its configured treatment |
| `difference(a, b)` | both specs, the selectors' specs | as `anomaly`; ranges symmetric about 0; `available` the latest of both, every event kept (one `available` cannot wait on two different events, so such a difference is refused until it is declared); a periodic variable only with its configured treatment (`wrap` today: the wrap to [-period/2, period/2) earlier figure code applied) |
| `abs`, `phase`, `real`, `imag`, `power` | complex `dtype` | real specs: `abs`, `real`, `imag` keep the unit; `phase` is `rad` with `period` 2π and `scale: cyclic`; `power` squares the unit |
| `transpose`, `stack`, `unstack` | the key, the topology | same values, new arrangement; the key and the topology follow |
| `flatten`, `unflatten` | the key, the positions | `flatten` records its inverse in provenance, so `unflatten` needs no shape argument |
| `stack_vars(vars, dim)` | the specs of `vars` (compatible units) | several variables along a new categorical position (truth and prediction along `source`) |
| `reconstruct(modes, scores, k=... or members=...)` | the modes' and scores' item sets | fields from the first K modes, or from a membership of modes (slow and fast) |

Operations are registered by name, so a figure's config can list them (jrt design, section 9).
An operation that the specs make impossible is refused with the reason, never carried out
quietly.

## 7. The template: fill in the blanks

The planned file format requires `datamodel: 1`. Use exactly one of
`key` or `items`. A minimal single table can use a direct key.

```yaml
datamodel: 1
name: stations
title: Station list
key: [station_id]
specs:
  station_id: {value_type: categorical, dtype: string}
```

Use the longer form for multiple item sets.
Remove unused fields and keep only the topology keys that apply. Each
variable requires `value_type`. Supply `order` for ordinal variables and
`available` for anchors. Choose experiment inputs and targets separately (Q6).

```yaml
datamodel: 1
name: ___
title: ___
form: ___                     # table | array
items:
  ___: {key: [___], variables: [___, ___]}
topology:                     # optional: relations that hold among items
  ___:
    kind: ___                 # grid | mesh | graph | geometry | membership
    items: ___                # grid, geometry, membership
    dims: [___, ___]          # grid
    periodic: {___: ___}      # grid: {lon: 360}
    spacing: {___: uniform}   # grid: uniform | irregular | curvilinear
    metric: ___               # grid, mesh: cartesian | spherical
    origin: {___: ___}        # grid following an object: {relx: centre_lon}
    nodes: ___                # graph, mesh
    links: ___                # graph
    source: ___               # illustrative endpoint syntax, question 19
    target: ___               # illustrative endpoint syntax, question 19
    directed: ___             # graph, defaults to false
    member: ___               # membership
    mode: ___                 # membership: partition | cover
    sets: ___                 # membership: the item set describing the groups
    ordered_by: ___           # membership: makes each group a list
fields:                       # optional: continuous quantities only
  ___:
    sampling: ___             # a grid, mesh or geometry topology
    domain: [___, ___]
    reconstruction: {method: ___}
    support:
      ___: {space: ___, time: [___, ___], label: ___}
specs:
  ___:                        # one block per variable, in the order of the file
    value_type: ___           # categorical | ordinal | quantitative            (Q1)
    unit: ___                 # optional, e.g. m s-1, kg kg-1, "1"             (Q3)
    dtype: ___                # optional, e.g. float64, Int64, string          (Q3)
    bounds: [___, ___]        # impossible outside; null for an open side       (Q4)
    data_range: [___, ___]    # declared plausible range, for normalisation (Q4)
    display_range: [___, ___] # default colour limits                      (Q4)
    categories: [___, ___]    # optional allowed labels                         (Q4)
    order: [___, ___]         # explicit sequence, ascending or descending       (Q4)
    period: ___               # 360 for longitude, 24 for hour of day          (Q4)
    scale: ___                # sequential | diverging | cyclic                 (Q5)
    data_anchor: ___          # the meaningful middle for normalisation         (Q5)
    display_anchor: ___       # the meaningful middle for diverging colours     (Q5)
    is_anchor: false          # allow references to this variable when true   (Q7)
    available: ___            # always_known | self | iteration+5 | time | time+6H | <event>[+2D] (Q7)
    missing: ___              # none | not_applicable | unknown                  (Q8)
    derived_from: [___]       # source variables                               (Q9)
    derivation: ___           # how it was made                                (Q9)
    long_name: ___            # for people                                     (Q10)
    symbol: ___               # mathtext for titles                       (Q10)
    standard_name: ___        # name in a standard vocabulary, if any          (Q10)
    references: ___           # item_set_or_model.variable (a foreign key)     (Q10)
    tz: ___                   # time zone of a datetime, e.g. UTC
    # calendar support is deferred (P9)
    fmt: ___                  # parse format of a datetime stored as text
    meta: ___                 # free text; never extents
```

## 8. Worked examples

### 8.1 A table

A table of rain gauges, one row per station and hour, with a flood outcome available only
once the flood happens:

```yaml
datamodel: 1
name: stations
title: rain gauges, hourly
form: table
key: [station_id, time]
specs:
  station_id: {value_type: categorical, dtype: string}
  time:       {value_type: quantitative, is_anchor: true, available: self, tz: UTC}
  lat:        {value_type: quantitative, unit: degrees_north, dtype: float64,
               bounds: [-90, 90], scale: diverging, display_anchor: 0, available: always_known}
  rain_rate:  {value_type: quantitative, unit: mm h-1, dtype: float64,
               bounds: [0, null], available: time, missing: unknown, long_name: rain rate}
  gauge_kind: {value_type: categorical, dtype: category,
               categories: [tipping, weighing], available: always_known}
  flood_time: {value_type: quantitative, is_anchor: true, available: self,
               missing: not_applicable, long_name: when the station first flooded}
  flooded:    {value_type: categorical, dtype: bool,
               available: flood_time, missing: not_applicable}
```

What the answers buy:
- **Example experiment.** Predict `flooded` from `rain_rate` and `gauge_kind`
  at the observation time. Another experiment can include station coordinates
  without changing the catalogue.
- **Colours:** rain rate uses a sequential scale. Its lower physical bound does
  not set the colour floor. Latitude diverges around the equator.
- **Checks:** a negative rain rate, an unknown gauge kind, a duplicate (station, time) or a
  missing `station_id` fails `check()`.
- **Structure:** no topology: rows are exchangeable; reading: table.
- **Provenance**, for a raw file: `{source: ..., citation: ..., version: ...,
  files: [{file: gauges.csv, bytes: ..., sha256: ...}], accessed: 2026-11-16}`. For a built
  file: `{step: ..., settings: {...}, inputs: {model name: fingerprint}}`.

### 8.2 A table with a grouping (a panel)

The `volume` and `pnl` declarations illustrate planned calendar offsets.
The current parser rejects `month+1M` because the length of a month depends
on the calendar and start date.

```yaml
datamodel: 1
name: user_months
title: monthly account activity per user on a trading platform
form: table
items:
  users:       {key: [user_id], variables: [signup_month, country]}
  user_months: {key: [user_id, month], variables: [volume, pnl, churned_at]}
topology:
  history: {kind: membership, items: user_months, member: user_id, mode: partition,
            sets: users, ordered_by: month}
specs:
  user_id:      {value_type: categorical, dtype: string}
  signup_month: {value_type: quantitative, dtype: "datetime64[ns]", available: always_known}
  country:      {value_type: categorical, dtype: string, available: always_known}
  month:        {value_type: quantitative, dtype: "datetime64[ns]", tz: UTC,
                 is_anchor: true, available: self}
  volume:       {value_type: quantitative, unit: USD, bounds: [0, null], available: month+1M,
                 long_name: traded volume in the month (stamped at the month's start)}
  pnl:          {value_type: quantitative, unit: USD, scale: diverging, display_anchor: 0,
                 available: month+1M}
  churned_at:   {value_type: quantitative, dtype: "datetime64[ns]",
                 is_anchor: true, available: self, missing: not_applicable}
```

What the answers buy: the data stays two tables; readings are table, sets and lists.
An experiment predicting churn can use `signup_month` and `country` at `month`.
At `month+1M` it can also use that month's `volume` and `pnl`. The experiment can hold out users or future months.
Random rows can place observations from the same user in both splits.

### 8.3 A field

```yaml
datamodel: 1
name: era5_sample
title: reanalysis single levels, hourly, regular 2.5 degree grid
form: array
items:
  cells: {key: [time, lat, lon], variables: [t2m, tp, vo]}
topology:
  grid: {kind: grid, items: cells, dims: [time, lat, lon], periodic: {lon: 360},
         spacing: {time: uniform, lat: uniform, lon: uniform}, metric: spherical}
fields:
  atmosphere:
    sampling: grid
    domain: [time, lat, lon]
    reconstruction: {method: linear}
    support:
      t2m: {space: point, time: instant}
      tp:  {space: cell_mean, time: [sum, 1H], label: end}
      vo:  {space: cell_mean, time: instant}
specs:
  time: {value_type: quantitative, dtype: "datetime64[ns]", tz: UTC,
         is_anchor: true, available: self}
  lat:  {value_type: quantitative, unit: degrees_north, bounds: [-90, 90],
         scale: diverging, display_anchor: 0, available: always_known}
  lon:  {value_type: quantitative, unit: degrees_east, period: 360,
         scale: diverging, display_anchor: 0, available: always_known}
  t2m:  {value_type: quantitative, unit: K, bounds: [0, null],
         data_range: [180, 340], display_range: [228.15, 318.15], scale: diverging,
         display_anchor: 273.15, available: time, long_name: 2 m temperature, symbol: '$T_{2m}$'}
  tp:   {value_type: quantitative, unit: mm, bounds: [0, null], available: time,
         long_name: total precipitation}
  vo:   {value_type: quantitative, unit: s-1, scale: diverging, display_anchor: 0,
         available: time, long_name: relative vorticity at 700 hPa}
```

What the answers buy:
- **Checks:** the data has dimensions (form array); longitudes strictly increasing,
  spanning less than 360, equally spaced as declared; the period on the grid agrees with
  the spec.
- **Symmetries:** `periodic(lon)`, `translation(lon)`, `causal(time)`; no `translation(lat)`
  because the metric is spherical (it holds only approximately; section 5.4).
- **Leakage:** `tp` is stamped at the end of its hour, so its effective `available` is `time`.
  The same variable stamped at the start would be `time+1H` and drop out of the inputs.
- **Ranges:** a `t2m` of -5 K fails `check()` (bounds); one of 350 K passes and is counted
  as outside `data_range`; normalisation maps `[180, 340]` the same way in every scenario;
  maps colour `[228.15, 318.15]`, 45 K either side of freezing, unless the figure's config says otherwise.
- **Operations:** `reduce(how=mean, over=time)` on `tp` gives a field whose support is
  `[mean, span]` and whose `available` is the span's end. A maximum of `t2m` over `lon` is
  allowed; any reduction of `lon` itself (periodic) needs the treatment its config names.

### 8.4 A network

One wave can split into two others. Each link points from the parent to
the child. The example uses separate endpoint names to illustrate the
relationship. The final Python and YAML syntax is open
([design §15](jrt-v3-design.md#15-open-questions), question 19).

```yaml
datamodel: 1
name: aew_genealogy
title: African easterly waves and the splits between them
form: table
items:
  waves:  {key: [wave_id], variables: [genesis_lon, first_time, genesis_time, developed]}
  splits: {key: [parent, child], variables: [split_time]}
topology:
  genealogy: {kind: graph, nodes: waves, links: splits, source: parent, target: child,
              directed: true}
specs:
  wave_id:      {value_type: categorical, dtype: string}
  genesis_lon:  {value_type: quantitative, unit: degrees_east, period: 360,
                 scale: diverging, display_anchor: 0, available: first_time}
  first_time:   {value_type: quantitative, tz: UTC, is_anchor: true, available: self}
  genesis_time: {value_type: quantitative, tz: UTC,
                 is_anchor: true, available: self, missing: not_applicable}
  developed:    {value_type: categorical, dtype: bool,
                 available: genesis_time+2D}
  parent:       {value_type: categorical, dtype: string, references: waves.wave_id}
  child:        {value_type: categorical, dtype: string, references: waves.wave_id}
  split_time:   {value_type: quantitative, tz: UTC, is_anchor: true, available: self}
```

The catalogue can check that `parent` and `child` belong to `splits`.
Checking that each endpoint value names a known wave needs the two tables.
If the researcher additionally declares a rooted tree directed away from
its root, a cycle or a child with two parents would violate that constraint.
The general graph permits both. The label `developed` waits until two days
after `genesis_time`, so a forecast at genesis cannot use it as input.

### 8.5 A decomposition

An SVD fitted on the train rows of a flattened field gives two new datasets, built by the fit
and described like any other. The modes:

```yaml
datamodel: 1
name: field_svd_modes
title: SVD modes of q and vo on an object-following grid, fitted on train
form: array
items:
  modes: {key: [mode], variables: [speed, explained_variance_ratio]}
  cells: {key: [mode, channel, rely, relx], variables: [component]}
topology:
  speeds: {kind: membership, items: modes, member: speed, mode: partition}
specs:
  mode:      {value_type: ordinal, dtype: int64, order: [1, 2, 3, 4, 5]}
  speed:     {value_type: categorical, dtype: string, order: [slow, fast]}
  explained_variance_ratio: {value_type: quantitative, unit: '1',
                             bounds: [0, 1]}
  channel:   {value_type: categorical, dtype: string, order: [q, vo]}
  rely:      {value_type: quantitative, unit: degrees_north, available: always_known}
  relx:      {value_type: quantitative, unit: degrees_east, available: always_known}
  component: {value_type: quantitative, unit: '1',
              long_name: mode component (unit vector)}
provenance:
  step: svd
  settings: {n_modes: 5, slow_modes: 2, solver: exact, seed: 0}
  inputs: {frames: <description fingerprint>, train_split: <index fingerprint>}
```

Five modes keep the example short; the fit writes `order` for however many it keeps. The scores
are a second dataset keyed by `(item, mode)`, one quantitative `score` per row. An experiment can use these scores as features.

What the answers buy:
- **Units where they mean something.** Components are unit vectors (unit
  `1`). Reprojected with `reconstruct` or scaled to a typical excursion, a mode becomes a field
  in each channel's own unit, signed as an anomaly (diverging around 0). Scores leave as plain
  features: a model downstream needs numbers, not units.
- **Slow and fast modes** are a partition of the modes (`speed`), so "the fast part" of a
  reconstruction is a selection, not a second code path.
- **Availability.** The basis, fitted variance ratios and mode grouping
  depend on the training data. This example omits their timing because
  it has no training cutoff anchor. A split fingerprint records which
  data went into the fit. Input eligibility still requires evidence that
  the fit was available by the decision point (design §7.5).
- **Order of modes:** it depends on how the channels were scaled before flattening (Pa against
  hPa reorders them). The flatten view records each channel's unit and normalisation in the
  input's provenance.

## 9. Planned workflow for a complete dataset

1. **Start with a model.** Read an existing model YAML or draft one from the template.
   A future vocabulary profile (P1) could help draft specs from file attributes and
   flag conflicting units. Confirm the draft before using it.
2. **Describe the dataset.** Answer the ten questions for each variable. Declare the
   form, item sets, relations and fields. Include the physical mapping where needed (§3.2).
3. **Review the catalogue entry.** Check for contradictory specs, unknown references
   within the model (including availability anchors), variables without an item set,
   conflicting time supports and use of both `key` and `items`. Check the field rules
   in §5.3, including sampling topology, position variables and reconstruction.
   Review plausible ranges against physical bounds and declared availability against
   derivations. Inspect `model.availability_table(at='observation_time')`
   using the appropriate anchor for the item set. Preview any changes
   in the notebook (§3.1).
4. **Open the data.** Use the library that suits the source or a jrt store. Pair the
   resulting objects with the model through `Loaded` (§10).
5. **Check the values and layout.** `Loaded.check()` reports problems together, including
   - missing source arrays, invalid indices and mismatched coordinate lengths;
   - data whose shape does not match the form;
   - missing or unmodelled variables;
   - incompatible dtype families where a dtype is declared;
   - a non-unique key in any item set;
   - values out of bounds or outside the declared `categories`;
   - unexpected missing values;
   - broken references;
   - topology problems: non-monotonic or wrongly periodic grid dims, mesh connectivity
     outside the nodes, links to unknown nodes, a declared tree with two parents or a cycle,
     members of unknown groups;
   - missing field bounds and support whose availability cannot be derived;
   - values outside `data_range` (counted as a note);
   - references to another model that could not be checked, listed rather than skipped.

   On lazy data (dask, zarr) the value checks read a sample, and say so, rather than
   loading everything.
6. **Save** the model as YAML beside the data, or inside it where the format allows. The
   model round-trips through `to_yaml` and `from_yaml` with the same fingerprint and layout.
   A run records both fingerprints (§3.2 and design §7.1).

## 10. What a tool needs

| Need | Where (`jrt/datamodel/`) | What it offers |
|---|---|---|
| Describe one variable | `spec.py` | `Spec(**fields)` validates a declaration and `spec.to_dict()` exports a fresh mapping |
| Describe an item set | `itemset.py` | `ItemSet(key, variables)` declares membership. Pass named item sets to `Model` to check coverage. |
| Read and write a complete description (planned) | `io.py` | `from_yaml`, `from_dict`, `to_yaml` (utf-8), `to_dict` |
| Model fingerprint (planned) | `io.py` | `fingerprint()` of the scientific description, excluding physical layout and provenance (§3.2) |
| A new model from changes (deferred) | `model.py` | Extend the catalogue with a researcher-supplied spec and provenance (Q9) |
| Check (planned) | `loaded.py` | `Loaded.check(names=None)`, every problem at once; on lazy data a sample, said so |
| Catalogue | `model.py` | `available(var)`, `available_at(at)` and `availability_table(at)` query declared timing independently of roles |
| Input eligibility (planned) | Experiment configuration and data pipeline | Check requested inputs against timing and task constraints |
| Availability | `availability.py` | `parse_available`, `shift_available`, `is_available_by`, `Footprint` |
| Anchor declarations | `model.py` | `resolve_anchor_references(specs)` checks references within the supplied mapping |
| Structure (planned) | `model.py`, `structure.py` | `readings()`, `domain_symmetries()` (name Open), `itemset_of(var)`, `available(var)` |
| Units (planned) | `units.py` | `parse`, `compatible`, `convert`, `delta_unit`, `label` (mathtext) |
| Operations (planned) | `ops/` | section 6.2 |

Not in the data model: views, stores and loaders (jrt `data/`), and drafting specs from file
attributes (a vocabulary profile, P1).

The planned `Loaded` interface accepts already opened data. A notebook can supply NumPy arrays and their
coordinates directly, a Zarr group, an `xarray.Dataset` (including Dask-backed arrays),
a `pandas.DataFrame` or a mapping of item set names to tables. Read shared keys such as
`user_id` from each item set's own table. Resolve names through the model's mapping.
Preserve lazy access when pairing data and looking up variables. The researcher can use
these paths without constructing a jrt store or converting everything to xarray.

## 11. Checklist before sharing a dataset

These are publication recommendations. Several require planned tools.

- [ ] The form is stated: table or array.
- [ ] Logical names resolve to the intended values, including coordinates and packed variables.
- [ ] Each item set declares the variables that together identify an item.
      Their combined values are unique within the item set.
- [ ] Declared units and dtypes reflect known properties or explicit requirements.
      Unknown units and types are left unspecified.
- [ ] Bounds are the physical domain, not the observed range.
- [ ] Min-max normalisation has a usable reference interval. Figures that must
      compare across experiments can rely on a shared `display_range`.
- [ ] Everything that wraps has `period` and a treatment in the configs that use it;
      everything with a meaningful middle has its anchors.
- [ ] Every anchor declares `available`. For other variables declare timing
      when known and identify any gaps. Leave uncertain timing undeclared.
      Every referenced event is an anchor in the item set.
- [ ] Every variable says what a missing value means: `none`, `not_applicable` or `unknown`.
- [ ] Experiment inputs and targets are specified separately from the catalogue.
- [ ] Relations that hold among items (groups, order, links, neighbours) are declared,
      even if the first analysis ignores them; nothing is assumed from the file's dimensions.
- [ ] Periodic dims and the grid metric are stated.
- [ ] Every field variable with a time window has its support and label.
- [ ] Every time position has `tz` or a datetime `dtype`.
- [ ] Check the timing of computed variables against their inputs and windows.
      The current catalogue cannot perform this check automatically.
- [ ] Complex variables declare a complex dtype and omit `scale`, `data_anchor`
      and `display_anchor`. Time permission is separate.
- [ ] The provenance names the source, version and file hashes, or the step and its inputs.
- [ ] Inspect `model.availability_table(at="time")` if the item set
      declares `time` as an anchor. Run `Loaded.check()` when that tool is available.

## 12. Proposals (not built)

**P1. Vocabulary profiles.** Translators between the model and one outside vocabulary, kept
out of the core and written by someone else: `export`, `apply` (write attributes, the model
wins), `check` (file metadata against specs), `infer` (draft specs), `read`. A CF profile
would map `unit`, `long_name`, `standard_name` to attributes, support to `cell_methods`,
positions to `axis`, store the whole model as one global attribute, and keep fields CF lacks
under a prefix. CF cannot say `available`, what a missing value means, the anchors, the
ranges beyond `valid_range`, or moving grids; packing (`scale_factor`, `add_offset`,
`_FillValue`) belongs to a store, never to a spec. A catalogue profile (STAC) would compute
extents from a `Loaded`, since the model never holds extents.

**P2. Catalogue front end.** Beyond the notebook table in §3.1, a possible front end
would give each variable a page with units, colour previews
from `scale`, `display_anchor` and `display_range`, subsetting controls from positions (longitude
ranges wrapping with `period`, dropdowns from `categories` arranged by `order`), the feature table, and a lineage view
from provenance. A registry of datasets filled from model YAMLs is its start.

**P3. Support over other dimensions.** Composites average over events, ensembles over
members. Support covers only space and time; a field such as `over: {event: mean, member:
mean}` would describe the rest.

**P4. Separate spatial and temporal extensiveness.** Precipitation depth sums over time but
not over area; one `extensive` flag cannot say both.

**P5. Symmetry to architecture.** `inductive_bias(model.domain_symmetries())` returning the
operations a learning model may use (convolution, circular padding, message passing, set
pooling, causal masking). Using them stays the experiment's choice (5.4).

**P6. Stagger handling.** `stagger` is declared and checked for existence; a `destagger` view
(6.1) and a check that staggered dims have one more or one fewer point than the centre dims are
not built.

**P7. Operational latency.** `available` says what future information a value uses. When a
dataset is actually published (reanalysis can arrive days after its valid time) is a separate
fact, for example `latency: 5D` in its provenance. A realistic backtest needs both: a value is
usable at `t` only if it is available by `t` and published by `t`.

**P8. Vectors (Deferred).** A rotation of 2D data (an augmentation) must rotate `u` and `v`
together, and is valid only where rotation is a domain symmetry (not on a lat-lon grid). Room
kept: a model-level block such as `vectors: {wind: [u, v]}` can be added without changing any
spec, and a transform can declare that it needs it.

**P9. Calendars (Deferred).** Revisit the `calendar` field of Q3 and arithmetic
with `M` and `Y` after discrete steps and fixed physical durations. The monthly
examples describe the intended behaviour when calendar support is added.

## 13. The format version

A model file starts with `datamodel: 1`, the version of this format. The reader refuses a
file without it.

A new key, rather than `schema_version`, because version numbers restart with this package:
precursors' data model wrote `schema_version: 1` (with `grid` and `known_at`) and
`schema_version: 2`. Reusing `schema_version: 1` would make the oldest of those files look
current. A file carrying `schema_version` is refused with a message naming the table that maps
it (`jrt-v3-design.md`, section 12).

## Appendix A. Acceptance criteria by module

The table names the tests to write in `tests/datamodel/` for each guarantee. The
[build map](build-map.md) tracks progress. The December 16 prototype reported two exceptions.
A15 had no reduction implementation and A18 was marked as an expected failure with plain pint.
See [design §14](jrt-v3-design.md#14-known-issues) for the earlier checks.

| # | Guarantee | Test | Leaf |
|---|---|---|---|
| 1 | A model is frozen all the way down: the dicts inside topologies, fields and provenance cannot be changed after construction | `test_model_deep_frozen` | `structure.py`, `model.py` |
| 2 | Physical ranges, numerical anchors and periods are stored as floats, so `period: 360` and `360.0` give the same fingerprint | `test_fingerprint_number_types` | `spec.py` |
| 3 | Every model round-trips through YAML with the same fingerprint, falsy values included (`fill_value: 0`) | `test_roundtrip_fingerprint`, over every example in section 8 | `io.py`, `structure.py` |
| 4 | YAML is read with `yaml.safe_load` only, and read and written as utf-8 | `test_yaml_safe_utf8` | `io.py` |
| 5 | `check()` on lazy data reads a sample and says so; a full check is one argument away | `test_check_lazy_sampled` | `loaded.py` |
| 6 | References that cannot be checked are listed, never skipped silently | `test_unchecked_references` | `loaded.py` |
| 7 | When item sets are declared, every variable belongs to at least one | `test_orphan_variable` | `model.py` |
| 8 | `key` and `items` given together are refused | `test_key_items_conflict` | `io.py` |
| 9 | Every reference to an item set, topology or variable is checked at construction, in one place | `test_construction_references` | `model.py` |
| 10 | Translation is reported for any uniform longitude, global or regional; periodicity adds `periodic(dim)` | `test_domain_symmetries_regional` | `structure.py` |
| 11 | An offset that combines a calendar and a fixed duration either works or fails naming the variable | `test_compound_offsets` | `availability.py` |
| 12 | `check()` reports a support whose availability cannot be derived (a centre label on a calendar window with no declared `available`) | `test_support_available_checked` | `field.py` (proposed) |
| 13 | A variable takes its time support from one field only | `test_single_support` | `model.py` |
| 14 | Complex arrays are checked: a `complex` dtype family, ranges on the modulus | `test_complex_family` | `spec.py`, `loaded.py` |
| 15 | A periodic variable is never reduced the ordinary way: without a treatment named in the config, the reduction is refused | `test_reduce_periodic` | `ops/reduce.py` |
| 16 | A quantitative range covering a whole period selects every item | `test_select_full_circle` | `ops/select.py` |
| 17 | A difference keeps every event its inputs wait for | `test_difference_events` | `ops/arith.py` |
| 18 | Every supported physical unit in §8 parses, converts and gives a delta unit. Nonphysical units such as USD await the scope decision in design question 1. | `test_units_cf_spelling` | `units.py` |
| 19 | Changes to provenance or physical layout alone preserve the model fingerprint | `test_fingerprint_ignores_provenance`, `test_fingerprint_ignores_layout` | `io.py` |
