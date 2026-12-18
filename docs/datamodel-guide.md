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

Most of this guide is agreed. Where it is not, the text says so:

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
     |   kind  part  unit  dtype  bounds  data_range  display_range |
     |   data_anchor  display_anchor  order  period  scale  role    |
     |   available  missing  derived_from  derivation  long_name    |
     |   standard_name  symbol  references  tz  calendar (open)     |
     | structure (optional, additive):                              |
     |   items:    item set -> key, variables, reference time       |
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
| `items` | What kinds of item are there, and which variables identify one of each? (each key checked unique) | `users: {key: [user_id]}`, `user_months: {key: [user_id, month]}` |
| `key` | Shorthand when there is one item set. | `[patient_id, visit_time]`; for a grid `[time, depth, latitude, longitude]` |
| `topology` (optional) | Which relations hold among the items? (section 5.2) Leave it out when there are none. | `{kind: membership, member: user_id, ordered_by: month}` |
| `fields` (optional) | Which variables are samples of a continuous quantity, and what does one value stand for? (section 5.3) | `tp: {space: cell_mean, time: [sum, 1H]}` |
| `provenance` | Where did it come from, so a result can be traced and rebuilt? Raw files: source, citation, version, sha256, access date for sources revised after the fact. Built files: the step, its settings, the fingerprints of its input models. | see section 8 |

### 3.1 Reading the model as a catalogue entry

In a notebook, read the model YAML and display the variables as a table. Check the specs,
references between declared variables, item sets, topologies and availability rules using
the description alone. This must work without NumPy, pandas, xarray or access to the data.

For example, the monthly activity model in [§8.2](#82-a-table-with-a-grouping-a-panel)
stamps each month's totals at the start of the month. Here are four rows from the
catalogue, comparing eligibility before and after a change from `t` to `t+1M`.

| Variable | Role | Unit | Effective availability | Eligible at `t` | Eligible at `t+1M` |
|---|---|---|---|---|---|
| `country` | feature | — | static | yes | yes |
| `volume` | feature | USD | t+1M | no | yes |
| `pnl` | feature | USD | t+1M | no | yes |
| `churned_at` | label | — | churned_at | no | no |

At `t`, the month's totals are still unknown. One month later they can be inputs.
`churned_at` remains a label. The experiment still chooses its inputs from the eligible
variables. A config edit updates the preview and leaves the stored model intact. Editing a
spec produces a new model that can be checked and displayed alongside the original.
Observations such as missing values or duplicate keys require the data (§9).

### 3.2 Finding a variable in the data

Give every variable a **logical name** in `specs`, including keys and positions. If the
source uses different names or packs several variables into an array, describe the **physical
layout** alongside the specs in the model document. The layout tells a reader which stored
name, axis or index corresponds to each logical name. The exact syntax is open
([design §15](jrt-v3-design.md#15-open-questions), question 18).

Suppose a NumPy array has shape `(100, 10, 32, 64, 4)`. Its axes, in order, are time,
pressure, latitude, longitude and a packed variable axis. A second copy of the dataset
stores each quantity separately in NetCDF. Both descriptions can use the same logical names.

| Logical name | Part | NumPy data opened by the user | NetCDF data opened with xarray |
|---|---|---|---|
| `temperature` | attributes | `data[..., 0]` | `ds["t"]` |
| `humidity` | attributes | `data[..., 1]` | `ds["q"]` |
| `pressure` | positions | `levels` along axis 1 | `ds["plev"]` |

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

Answer them in order. Each answer fills one or two fields of the variable's spec.

**Q1. What kind of value is it?** This is `kind` (Munzner's attribute types):
- `categorical`: names with no order (a country, a product type, an id).
- `ordinal`: ordered categories. Give `order`, the values from low to high (a severity
  grade, a survey answer from "never" to "always").
- `quantitative`: numbers you can subtract (a price, a temperature, a time).

A complex value (an FFT coefficient, a complex amplitude) is `quantitative` with a complex
`dtype` (Q3). It is drawn, compared or fed to most models through a real part taken by an
operation: `abs`, `phase`, `real` or `imag` (section 6.2).

**Q2. What part does it play in the dataset?** This is `part`:
- `keys`: identifies an item (an id).
- `positions`: places it in space or time (time, latitude, longitude, depth).
- `attributes`: everything measured or derived at that place.

A position does not have to be part of a key. On a grid it is; for a particle or a
moving storm the position is measured, and the key is the identity plus time.

**Q3. Unit and storage type?**
- `unit`: in the CF spelling, the syntax UDUNITS reads: a space for a product, an
  appended integer for a power, `/` allowed (`m s-1`, `kg m-3`, `J kg-1`, `W m-2`,
  `degrees_north`, `1` for a dimensionless ratio). It is written to files exactly as you spell
  it, so pick one spelling and keep it. One module parses it (`datamodel/units.py`); which
  parser sits behind it is Open (pint with UDUNITS preprocessing, MetPy's registry, cf-xarray's,
  or `cf-units`). Two things are not units: CF time units (`days since 1900-01-01`) belong to
  decoding time positions, and non-physical units (`USD`, a count of users) are defined by
  whoever needs them.
- `dtype`: the pandas or numpy type the column is cast to (`float64`, `Int64` for integers
  that can be missing, `string`, `category`, `bool`, `complex128`). `check()` compares
  the family (float, int, bool, text, datetime, timedelta, complex). In YAML flow style,
  quote `"datetime64[ns]"`.
- Times: `tz` (time zone) and, when stored as text, `fmt` (the parse format). Give
  every time position a `tz` or a datetime `dtype`: that is how code recognises time (for
  causal splits and the `causal` symmetry).
- (Open) `calendar`: the time position's calendar, `standard` by default, so data in the
  ordinary calendar never writes it. Climate model output often uses `noleap` (365 days every
  year) or `360_day` (twelve months of 30 days), where `t+1M` is 30 days and numpy and pandas
  datetimes cannot hold the dates (`cftime` objects can). With a known calendar, comparing a
  month offset with a day offset becomes decidable (today it returns "not safe").
- A variable named `t` (temperature in many reanalyses) looks like the anchor `t` of Q7. It is
  harmless, since nobody anchors on temperature, but say so in the variable's `long_name`.

**Q4. What values are possible, plausible and worth showing?** Three ranges, because
they fail differently:

| Field | What it says | How stable | Read by | A value outside it |
|---|---|---|---|---|
| `bounds` | values that cannot exist (a humidity below 0, a latitude past 90) | never changes | `check()` | an error |
| `data_range` | the declared plausible range (sea-level pressure 870 to 1084 hPa) | stable across datasets and scenarios | normalisation | allowed and counted; outliers stay visible |
| `display_range` | where colours go by default | per figure family | figures | the colorbar extends |

- Each is `[low, high]`, `null` for an open side. Latitude has `bounds: [-90, 90]`; a count or
  a price `[0, null]`; a share `[0, 1]`.
- None of them is the observed extent: that comes from the data. `data_range` is declared once
  so every dataset and scenario normalises the same way; it is not fitted.
- On a complex variable, ranges apply to its modulus.
- `order`: the allowed values of a categorical or ordinal. Anything else fails the check.
- `period`: the value wraps with this period (longitude or a compass bearing 360, hour of
  day 24, day of year 365.25). A period says only that the value wraps. A wrapping variable gets
  its own treatment (its encoding, its reduction, its scaling), specified in the experiment's
  config, never the processing of ordinary variables. How that treatment is structured is Open,
  and wrapping categories such as a season are part of the same question.

**Q5. How should it be coloured?**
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

**Q6. What is it for?** This is `role`:
- `feature`: may be a model input. This is the default, and only features can ever be inputs.
- `label`: an outcome to predict or to stratify by.
- `id`: an identifier.
- `provenance`: bookkeeping, such as row numbers, a batch number or which method made the
  value.

A model's output for a label (`y_hat`) needs no role of its own. Its spec is derived from the
label's (same kind, unit and ranges), with `derived_from: [y]` and the trained model's
fingerprint in `derivation`; that is how code pairs a prediction with its truth. Whether it
may then be an input is the usual question of Q7: a forecast issued before its valid time is a
prediction that is a perfectly good input.

**Q7. When is the value first available?** This is `available`. The question: *what is the earliest clock time at which you could compute this value?* Write
the answer relative to a time variable of the item:

```
available := static | <anchor> | <anchor>(+|-)<n><unit>
anchor    := t | <time variable> | <event variable>
unit      := s | min | H | D | W     (fixed lengths)
           | M | Y                  (calendar month, calendar year)
```

| Value | Meaning | Example |
|---|---|---|
| `static` | known before any data | a station's elevation, a date of birth |
| `t` | at its own timestamp | a measurement taken then |
| `t+6H` | 6 hours after its timestamp | a centred difference over plus and minus 6 h |
| `t-6H` | 6 hours before its timestamp | a forecast issued 6 h before its valid time |
| `t+1M` | one calendar month later | a monthly total stamped at the month's start |
| `genesis_time` | once that event has happened | whether a wave developed |
| `genesis_time+2D` | 2 days after the event | a label final only once best tracks are revised |

Notes:
- Minutes are `min`, never `m`: `m` and `M` would differ only by case. Code refuses `m`.
- `M` and `Y` are calendar units of varying length; code adds them as calendar offsets.
  Whole numbers only.
- Lowercase `h`, `d`, `w`, `y` are accepted and written back as `H`, `D`, `W`, `Y`.
- An event anchor names a modelled variable; `check()` reports one that is not.

Availability is anchored on named time variables, not on one fixed timestamp. `t` is shorthand
for the item set's reference time, which the model names on the item set (`time: valid_time`);
any other time variable of the same item can be an anchor too (`issue_time`, `issue_time+6H`).
Comparing anchors on two different time variables (a forecast's issue time against its valid
time) needs either the data or a declared lag between them; which is Open.

`available` never hides data. Hindsight variables stay in the tables for labels, splits and
plots; the model's `features(at='t')` simply leaves them out of the inputs. `at` can also
carry an offset (`at='t+1D'` for an analysis allowed a one-day lag). A value is usable at
`at` when it is `static`, or `t`-anchored with an offset no later than `at`. Event anchors
are never usable as inputs. An undeclared `available` is treated as not safe.

Code uses the **effective** `available`: the spec's answer shifted by the variable's
time support (section 5.3). Answer Q7 for the time stamp; the support does the rest.

**Declared or derived.** Whether you write `available` or let code work it out depends on
the variable:

- **Declared** when it is a fact about how the value came to exist: a measurement, a revision,
  a publication delay.
- **Derived** when the value is computed from others: the latest of `available(input)` plus the
  footprint, over its inputs. Every operation (section 6.2) derives it this way.
- **Both** may be given. A declared value may be later than the derived one (a product released
  late), never earlier. (This rule was decided on 2026-12-11; the check that enforced it was
  struck from the guarantees on 2026-12-15, so whether `check()` reports a violation is to be
  confirmed.)

A **footprint** is the time window a value reads, relative to its stamp. A centred difference
over plus and minus 6 h reads `[-6H, +6H]` and is derived as `t+6H`; a 7-day trailing mean
stamped at the end reads `[-7D, 0]` and is derived as `t`; a seasonal mean stamped at the
season's start reads `[0, +3M]` and is derived as `t+3M`. A footprint and a time support are
one concept: a sum stamped at the start of its hour has the footprint `[0, +1H]`.

**Fitted parameters** (standardisation statistics, an SVD basis, a trained encoder) are
available at the end of the data they were fitted on. Whether that is safe depends on the
split, so the loader checks it (jrt design 7.5).

Code converts offsets through `parse_duration` and never hands the written string to pandas
(pandas 3.1 deprecates `H` and refuses `M` as an offset; checked 2026-12-11).

**Q8. What does a missing value mean?** This is `missing`:
- `not_applicable`: the value cannot exist (the discharge date of a patient still in
  hospital, a cell that belongs to no object, the churn date of an active user).
- `unknown`: it exists but was not recorded (a sensor gap, an unanswered question).
- `none`: no missing values are expected; the check reports any it finds. Write it explicitly:
  an omitted `missing` is read as `none` and written back as `none`, so every saved model says
  it.

**Q9. Is it derived from other variables?**
- `derived_from`: the source variables.
- `derivation`: how it was made, in words or as the function used (`7-day rolling mean of
  daily_cases`).
- A derived variable starts with clean attributes. Copying a source variable's attributes is
  how wrong units creep in.
- An operation (section 6.2) fills both fields itself, and derives the new spec's unit,
  ranges, scale, anchors and `available` from its inputs.

**Q10. Names for people and for files?**
- `long_name`: what a person reads.
- `symbol`: the same for titles, as mathtext (`'$-\langle\vec V\cdot\nabla m\rangle$'`).
- `standard_name`: the name in a standard vocabulary your field uses, when one exists (the CF
  conventions in the geosciences, a coding system such as ICD or SNOMED in medicine).
  The core stores it; a profile interprets it.
- `meta`: free text. Never extents (dates, boxes): those come from the data.
- `references`: a foreign key, `item_set_or_model.variable`. The check verifies every value
  exists there. This is also how links refer to nodes and monthly rows to users.

The rules the code enforces, so you do not have to remember them:
- an ordinal needs `order`;
- a diverging scale needs `display_anchor`;
- a cyclic scale needs `period`;
- a categorical has no `scale` or anchors;
- only a quantitative has a `period` (wrapping categories such as a season: Open, with the
  treatment of cyclic variables);
- `available` follows the grammar above; `static` takes no offset;
- a variable that wraps (angles, hours) is never processed the ordinary way: without a
  treatment named in the config, an operation on it is refused (section 6.2);
- a complex variable has no `scale` or anchors (its real parts do);

## 5. Describing the structure

### 5.1 Item sets

An item set is a collection of items with a key: rows, grid cells, mesh nodes, mesh faces,
network nodes, network links, particles, detected objects, users. Each lists the variables
that live on it (UGRID calls this the variable's location).

Declare more than one item set when items of different kinds coexist:
- a panel: users, and user-months;
- a network: nodes and links;
- a mesh: nodes, edges, faces, volumes;
- a staggered model grid: cell centres and cell faces;
- composites with class differences: cells per class, and contrast cells with no class.

With one item set, `key` is enough and `items` can be left out.

### 5.2 Topology: optional relations among items

A topology records a relation that holds among items. It describes; it never stores data,
and it never changes the form. A table with no topology is a plain table whose rows can be
shuffled. ("Relation" in E. F. Codd's relational model means the table itself; a topology
is a relation among its rows.)

| `kind` | Reading it adds | Declares | Example |
|---|---|---|---|
| `grid` | none by itself; a field declared on it adds "field" | `dims`, `periodic`, `spacing` (uniform, irregular, curvilinear), `metric` (cartesian, spherical), `stagger` (offsets in cells per variable) | reanalysis on lat-lon, an image |
| `mesh` | network | `nodes`, `elements` (faces, edges, volumes), `connectivity` variables, `start_index`, `fill_value` | ocean or ice model on triangles |
| `graph` | network, or tree | `nodes`, `links`, `source`, `target`, `directed`, `weight`, `tree` (acyclic, one parent) | wave splits, river networks |
| `geometry` | geometry | `shape` (coordinate variables or a geometry column), `shape_type`, `crs` | stations, particles, polygons |
| `membership` | sets; lists with `ordered_by`; tree with `parent` | `member`, `mode` (partition: one value per item; cover: a membership table), `sets`, `ordered_by`, `parent` | monthly rows per user, wave classes, detected objects |

**Membership** means that items belong to groups. Each item names its group in the
`member` variable (each user-month row names its `user_id`), and `sets` can point to an
item set describing the groups themselves (the `users` table). With `mode: partition` an
item is in one group or none (a wave in one class, a cell in one detected object); with
`mode: cover` an item can be in several, listed in a table of (item, group) pairs.
`ordered_by` makes each group a sequence (months within a user, points along a track), and
`parent` nests groups inside groups. Together these cover Munzner's clusters, sets, lists
and hierarchies. Declaring a membership tells code which items belong together: splits
keep a group whole, and models may treat groups as exchangeable while respecting order
within each one.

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

A cell's absolute position is origin plus offset, so "to absolute coordinates" is a view that
needs no choice. Translation then means "the same offset from the object", which is what an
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

Time support shifts `available` (Q7):

| Support | Spec `available` | Effective |
|---|---|---|
| `[sum, 1H]`, label `end` | `t` | `t` |
| `[mean, 30min]`, label `start` | `t` | `t+30min` |
| `[mean, 6H]`, label `centre` | `t+1H` | `t+4H` |
| `[sum, 1M]`, label `start` | `t` | `t+1M` |
| `[mean, 1M]`, label `centre` | any | refused: a calendar month has no fixed half; declare `available` |
| any | `static` or an event | unchanged |

This table is the footprint rule of Q7 applied to a stored value: a window stamped at its
start has the footprint `[0, +window]`, one stamped at its centre `[-window/2, +window/2]`.
One variable takes its support from one field only; `check()` reports a variable given support
by two.

The same flow can be sampled several ways: on a fixed grid (Eulerian), as particles keyed
by `(particle_id, time)` whose positions are measured (Lagrangian), or on a mesh. The
quantity and its variables stay the same; the sampling and reconstruction differ.

### 5.4 Readings and symmetries

`model.readings()` returns the form's reading (`table`, or `multidimensional table` for an
array) plus what each topology and field adds (field, network, tree, geometry, sets, lists).
`model.domain_symmetries()` (the name is Open) lists the shifts under which the data's
structure does not change, each licensing an architecture. They are symmetries of the domain (the grid's geometry), not of the physics. The atmosphere is not the
same everywhere along a latitude (land and ocean, mountains, sea surface temperature), and the
sphere allows any rotation where the weather does not (Coriolis changes with latitude). Using a
symmetry as an architecture's assumption is the experiment's modelling choice.

| Symmetry | From | Architecture it permits |
|---|---|---|
| `permutation(item set)` | the form, for item sets no topology mentions; graph and mesh nodes; geometry items | set pooling, attention without positions |
| `permutation(groups of user_id)`, `order(month) within user_id` | membership with `ordered_by` | per-group sequence models; groups are exchangeable |
| `translation(dim)` | a uniform grid dim with an equal metric step (any uniform longitude, global or regional) | convolution along that dim |
| `periodic(dim)` | a periodic grid dim (in addition to translation, never instead of it) | circular padding |
| `causal(time)` | a time dim | causal masking, time-ordered splits |
| `message_passing` | graph, mesh | graph neural networks |
| `hierarchy` | a tree, or nested sets | tree models, hierarchical pooling |

These are symmetries of the stored data. Each view of it (6.1) keeps, gains or loses some of
them, so where symmetries are finally declared is part of the same open question.

On a spherical lat-lon grid, translation holds along longitude and only approximately along
latitude. Moving a pattern one cell east is a rotation of the sphere about its axis, so at a fixed
latitude every cell has the same shape. Moving it one cell north keeps north-south steps equal
(about 111 km per degree), but the east-west width of a cell shrinks with the cosine of
latitude: from 5 to 25 N it falls from 0.996 to 0.906, about 9 %.

A regional box is not periodic, but a convolution along its longitude is as valid as on an
image, which has edges too. So translation does not depend on periodicity; periodicity adds
circular padding.

## 6. One dataset, many readings; views and operations

The model records *what* the data is; the task decides *why* it is looked at (Munzner's
What and Why). Monthly activity per user on a trading platform is a table. A column-level
review (distributions, outliers, correlations between columns) treats the rows as
independent and ignores the grouping. Comparing users, or modelling each user's history,
uses the grouping by `user_id` ordered by `month`. Both are valid on the same table; the
model declares the grouping once, and the config says which reading a task uses. Declaring
it pays off even when a task ignores it: a loader can warn that a random row split puts the
same user in train and test.

The same holds elsewhere. African easterly wave tracks are a table of (wave, time) rows, a
set of lines, a tree of splits and a set of classes. A reanalysis cube is a field, a graph
of neighbouring cells and a set of detected objects.

Rules:
- the variable specs do not change between readings;
- a reading the structure already implies needs nothing new (a regular grid implies its
  neighbour graph);
- a reading that needs a choice (a threshold, a contour level, an interpolation, an
  integrator) is a new dataset with its own model and provenance (rule 10).

A class can be either a grouping or a key, depending on the dataset being described. In
event-level data, `wave_class` is a membership: a partition of the events. After
compositing, it is a key: one composite per class. The compositing step turns the grouping
into a key, and the class's `available` event follows it through both.

### 6.1 Views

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
| the order of axes: merged, split or moved | every value, and every spec: unit, kind, role, ranges, period |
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
  samples learns a smoothed field. With the support still on the spec, the loader can see it.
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
| `select`, `isel`, `where` | `kind`, `period`, `order` | fewer items, same model; a quantitative `[lo, hi]` wraps with `period`, and a range covering a whole period selects everything |
| `reduce(how, over)`: mean, std, max, min, sum | `period`, support `extensive`, the position `over` | a periodic variable only with the treatment its config names, refused otherwise; sum only for extensive values or counts; the reduced position leaves the key and the grid; time support becomes `[how, span]`; `available` derived from the window (a seasonal mean is hindsight for any `t` inside it) |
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

Copy this, delete what does not apply, and save it as `<dataset>.yaml`. Only `kind` and
`part` are required for each variable. Fields left out mean "none" (`role` means feature,
`form` means table, no `topology` means plain rows). For a single table, `name`, `title`,
`key` and `specs` are enough.

```yaml
datamodel: 1                  # the format version (section 13)
name: ___                     # short id other models refer to
title: ___                    # what a person calls it
form: ___                     # table | array
key: [___, ___]               # shorthand when there is one item set
items:                        # one block per kind of item
  ___: {key: [___], variables: [___, ___], time: ___}   # time: the reference time (Q7)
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
    source: ___               # graph
    target: ___               # graph
    tree: ___                 # graph: true for acyclic, one parent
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
    kind: ___                 # categorical | ordinal | quantitative            (Q1)
    part: ___                 # keys | positions | attributes                   (Q2)
    unit: ___                 # CF spelling (m s-1, kg kg-1), spelled once      (Q3)
    dtype: ___                # float64, Int64, string, category, bool, complex128 (Q3)
    bounds: [___, ___]        # impossible outside; null for an open side       (Q4)
    data_range: [___, ___]    # declared plausible range, for normalisation (Q4)
    display_range: [___, ___] # default colour limits                      (Q4)
    order: [___, ___]         # allowed values, low to high (ordinal/categorical) (Q4)
    period: ___               # 360 for longitude, 24 for hour of day          (Q4)
    scale: ___                # sequential | diverging | cyclic                 (Q5)
    data_anchor: ___          # the meaningful middle for normalisation         (Q5)
    display_anchor: ___       # the meaningful middle for diverging colours     (Q5)
    role: ___                 # feature | label | id | provenance               (Q6)
    available: ___            # static | t | t+6H | t-30min | t+1M | <event>[+2D] (Q7)
    missing: ___              # none | not_applicable | unknown                  (Q8)
    derived_from: [___]       # source variables                               (Q9)
    derivation: ___           # how it was made                                (Q9)
    long_name: ___            # for people                                     (Q10)
    symbol: ___               # mathtext for titles                       (Q10)
    standard_name: ___        # name in a standard vocabulary, if any          (Q10)
    references: ___           # item_set_or_model.variable (a foreign key)     (Q10)
    tz: ___                   # time zone of a datetime, e.g. UTC
    calendar: ___             # (open) standard | noleap | 360_day | ...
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
  station_id: {kind: categorical, part: keys, dtype: string, role: id}
  time:       {kind: quantitative, part: positions, available: t, tz: UTC}
  lat:        {kind: quantitative, part: positions, unit: degrees_north, dtype: float64,
               bounds: [-90, 90], scale: diverging, display_anchor: 0, available: static}
  rain_rate:  {kind: quantitative, part: attributes, unit: mm h-1, dtype: float64,
               bounds: [0, null], available: t, missing: unknown, long_name: rain rate}
  gauge_kind: {kind: categorical, part: attributes, dtype: category,
               order: [tipping, weighing], available: static}
  flood_time: {kind: quantitative, part: attributes, role: label, available: flood_time,
               missing: not_applicable, long_name: when the station first flooded}
  flooded:    {kind: categorical, part: attributes, dtype: bool, role: label,
               available: flood_time, missing: not_applicable}
```

What the answers buy:
- **Inputs:** `features(at='t')` gives `rain_rate` and `gauge_kind`. The location and
  the time are positions, not inputs unless you ask for them; `flooded` and `flood_time`
  are labels, never inputs.
- **Colours:** rain rate is coloured sequentially from 0, and latitude diverges around the
  equator.
- **Checks:** a negative rain rate, an unknown gauge kind, a duplicate (station, time) or a
  missing `station_id` fails `check()`.
- **Structure:** no topology: rows are exchangeable; reading: table.
- **Provenance**, for a raw file: `{source: ..., citation: ..., version: ...,
  files: [{file: gauges.csv, bytes: ..., sha256: ...}], accessed: 2026-11-16}`. For a built
  file: `{step: ..., settings: {...}, inputs: {model name: fingerprint}}`.

### 8.2 A table with a grouping (a panel)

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
  user_id:      {kind: categorical, part: keys, dtype: string, role: id}
  signup_month: {kind: quantitative, part: attributes, dtype: "datetime64[ns]", available: static}
  country:      {kind: categorical, part: attributes, dtype: string, available: static}
  month:        {kind: quantitative, part: positions, dtype: "datetime64[ns]", tz: UTC, available: t}
  volume:       {kind: quantitative, part: attributes, unit: USD, bounds: [0, null], available: t+1M,
                 long_name: traded volume in the month (stamped at the month's start)}
  pnl:          {kind: quantitative, part: attributes, unit: USD, scale: diverging, display_anchor: 0,
                 available: t+1M}
  churned_at:   {kind: quantitative, part: attributes, dtype: "datetime64[ns]", role: label,
                 available: churned_at, missing: not_applicable}
```

What the answers buy: the data stays two tables; readings are table, sets and lists.
`features(at='t')` gives `signup_month` and `country` only, because each month's totals
exist a month after their stamp; `features(at='t+1M')` adds `volume` and `pnl`. The
symmetries say users are exchangeable and months are ordered within a user, so a loader
splits by user or by time, never by random rows.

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
  time: {kind: quantitative, part: positions, dtype: "datetime64[ns]", tz: UTC, available: t}
  lat:  {kind: quantitative, part: positions, unit: degrees_north, bounds: [-90, 90],
         scale: diverging, display_anchor: 0, available: static}
  lon:  {kind: quantitative, part: positions, unit: degrees_east, period: 360,
         scale: diverging, display_anchor: 0, available: static}
  t2m:  {kind: quantitative, part: attributes, unit: K, bounds: [0, null],
         data_range: [180, 340], display_range: [228.15, 318.15], scale: diverging,
         display_anchor: 273.15, available: t, long_name: 2 m temperature, symbol: '$T_{2m}$'}
  tp:   {kind: quantitative, part: attributes, unit: mm, bounds: [0, null], available: t,
         long_name: total precipitation}
  vo:   {kind: quantitative, part: attributes, unit: s-1, scale: diverging, display_anchor: 0,
         available: t, long_name: relative vorticity at 700 hPa}
```

What the answers buy:
- **Checks:** the data has dimensions (form array); longitudes strictly increasing,
  spanning less than 360, equally spaced as declared; the period on the grid agrees with
  the spec.
- **Symmetries:** `periodic(lon)`, `translation(lon)`, `causal(time)`; no `translation(lat)`
  because the metric is spherical (it holds only approximately; section 5.4).
- **Leakage:** `tp` is stamped at the end of its hour, so its effective `available` is `t`.
  The same variable stamped at the start would be `t+1H` and drop out of the inputs.
- **Ranges:** a `t2m` of -5 K fails `check()` (bounds); one of 350 K passes and is counted
  as outside `data_range`; normalisation maps `[180, 340]` the same way in every scenario;
  maps colour `[228.15, 318.15]`, 45 K either side of freezing, unless the figure's config says otherwise.
- **Operations:** `reduce(how=mean, over=time)` on `tp` gives a field whose support is
  `[mean, span]` and whose `available` is the span's end. A maximum of `t2m` over `lon` is
  allowed; any reduction of `lon` itself (periodic) needs the treatment its config names.

### 8.4 A network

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
              directed: true, tree: true}
specs:
  wave_id:      {kind: categorical, part: keys, dtype: string, role: id}
  genesis_lon:  {kind: quantitative, part: positions, unit: degrees_east, period: 360,
                 scale: diverging, display_anchor: 0, available: t}
  first_time:   {kind: quantitative, part: positions, tz: UTC, available: t}
  genesis_time: {kind: quantitative, part: attributes, tz: UTC, role: label,
                 available: genesis_time, missing: not_applicable}
  developed:    {kind: categorical, part: attributes, dtype: bool, role: label,
                 available: genesis_time+2D}
  parent:       {kind: categorical, part: keys, dtype: string, role: id, references: waves.wave_id}
  child:        {kind: categorical, part: keys, dtype: string, role: id, references: waves.wave_id}
  split_time:   {kind: quantitative, part: attributes, tz: UTC, available: t}
```

What the answers buy: every `parent` and `child` must be a known wave; a wave with two
parents or a cycle fails the tree check; `developed` waits for the modelled event
`genesis_time` plus two days, so it can stratify but never be an input. The data is two
tables, one per item set.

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
  mode:      {kind: ordinal, part: keys, dtype: int64, order: [1, 2, 3, 4, 5], role: id}
  speed:     {kind: categorical, part: attributes, dtype: string, order: [slow, fast],
              available: static}
  explained_variance_ratio: {kind: quantitative, part: attributes, unit: '1',
                             bounds: [0, 1], available: static}
  channel:   {kind: categorical, part: keys, dtype: string, order: [q, vo], role: id}
  rely:      {kind: quantitative, part: positions, unit: degrees_north, available: static}
  relx:      {kind: quantitative, part: positions, unit: degrees_east, available: static}
  component: {kind: quantitative, part: attributes, unit: '1', available: static,
              long_name: mode component (unit vector)}
provenance:
  step: svd
  settings: {n_modes: 5, slow_modes: 2, solver: exact, seed: 0}
  inputs: {frames: <description fingerprint>, train_split: <index fingerprint>}
```

Five modes keep the example short; the fit writes `order` for however many it keeps. The scores
are a second dataset keyed by `(item, mode)`, one quantitative `score` per row with role
`feature`.

What the answers buy:
- **Units where they mean something.** Components are unit vectors (unit
  `1`). Reprojected with `reconstruct` or scaled to a typical excursion, a mode becomes a field
  in each channel's own unit, signed as an anomaly (diverging around 0). Scores leave as plain
  features: a model downstream needs numbers, not units.
- **Slow and fast modes** are a partition of the modes (`speed`), so "the fast part" of a
  reconstruction is a selection, not a second code path.
- **Availability:** a basis fitted on train is available at the end of the train data; the
  loader checks that against the split (jrt design 7.5).
- **Order of modes:** it depends on how the channels were scaled before flattening (Pa against
  hPa reorders them). The flatten view records each channel's unit and normalisation in the
  input's provenance.

## 9. Doing it in practice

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
   derivations. Inspect `model.feature_table(at='t')` for each variable's item set,
   effective availability and reason for inclusion or exclusion. Preview any changes
   in the notebook (§3.1).
4. **Open the data.** Use the library that suits the source or a jrt store. Pair the
   resulting objects with the model through `Loaded` (§10).
5. **Check the values and layout.** `Loaded.check()` reports problems together, including
   - missing source arrays, invalid indices and mismatched coordinate lengths;
   - data whose shape does not match the form;
   - missing or unmodelled variables;
   - wrong dtype families;
   - a non-unique key in any item set;
   - values out of bounds or outside `order`;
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
| Read and write a description | `io.py` | `from_yaml`, `from_dict`, `to_yaml` (utf-8), `to_dict` |
| Fingerprint | `io.py` | `fingerprint()` of the scientific description, excluding physical layout and provenance (§3.2) |
| A new model from changes | `model.py` | `with_specs(...)`, `evolve(...)` |
| Check | `loaded.py` | `Loaded.check(names=None)`, every problem at once; on lazy data a sample, said so |
| Catalogue and inputs | `model.py` | Inspect the specs as a table and check eligibility with `features(at='t')` and `feature_table(at=...)` using the description alone |
| Availability | `available.py` | `parse_available`, `format_available`, `shift_available`, `is_available_by`, `is_safe`, `Footprint`, `derive` |
| Structure | `model.py`, `structure.py` | `readings()`, `domain_symmetries()` (name Open), `itemset_of(var)`, `available(var)` |
| Units | `units.py` | `parse`, `compatible`, `convert`, `delta_unit`, `label` (mathtext) |
| Operations | `ops/` | section 6.2 |

Not in the data model: views, stores and loaders (jrt `data/`), and drafting specs from file
attributes (a vocabulary profile, P1).

`Loaded` accepts already opened data. A notebook can supply NumPy arrays and their
coordinates directly, a Zarr group, an `xarray.Dataset` (including Dask-backed arrays),
a `pandas.DataFrame` or a mapping of item set names to tables. Read shared keys such as
`user_id` from each item set's own table. Resolve names through the model's mapping.
Preserve lazy access when pairing data and looking up variables. The researcher can use
these paths without constructing a jrt store or converting everything to xarray.

## 11. Checklist before sharing a dataset

- [ ] The form is stated: table or array.
- [ ] Logical names resolve to the intended values, including coordinates and packed variables.
- [ ] Every item set's key is unique, and its variables are the `keys` (and, on grids, the
      `positions`) that identify an item.
- [ ] Every number has a unit, spelled the way the files spell it (in the CF spelling).
- [ ] Bounds are the physical domain, not the observed range.
- [ ] Quantities that will be normalised have a `data_range`; figures that must compare
      across experiments can rely on a `display_range`.
- [ ] Everything that wraps has `period` and a treatment in the configs that use it;
      everything with a meaningful middle has its anchors.
- [ ] Every variable has `available`; every variable computed over a window, over the whole
      record, or after an event is anchored or offset accordingly (`t+1M`, `t+6H`,
      `<event>`), and every event it names is a modelled variable.
- [ ] Every variable says what a missing value means: `none`, `not_applicable` or `unknown`.
- [ ] Labels and ids carry their `role`, so they can never become inputs.
- [ ] Relations that hold among items (groups, order, links, neighbours) are declared,
      even if the first analysis ignores them; nothing is assumed from the file's dimensions.
- [ ] Periodic dims and the grid metric are stated.
- [ ] Every field variable with a time window has its support and label.
- [ ] Every time position has `tz` or a datetime `dtype`.
- [ ] Every computed variable either declares `available` or lets it be derived, and no
      declared value is earlier than the derived one.
- [ ] Complex variables have a complex `dtype` and no `scale` or anchors.
- [ ] The provenance names the source, version and file hashes, or the step and its inputs.
- [ ] `check()` passes, and `feature_table()` says what you expect.

## 12. Proposals (not built)

**P1. Vocabulary profiles.** Translators between the model and one outside vocabulary, kept
out of the core and written by someone else: `export`, `apply` (write attributes, the model
wins), `check` (file metadata against specs), `infer` (draft specs), `read`. A CF profile
would map `unit`, `long_name`, `standard_name` to attributes, support to `cell_methods`,
positions to `axis`, store the whole model as one global attribute, and keep fields CF lacks
under a prefix. CF cannot say `available`, `role`, what a missing value means, the anchors, the
ranges beyond `valid_range`, or moving grids; packing (`scale_factor`, `add_offset`,
`_FillValue`) belongs to a store, never to a spec. A catalogue profile (STAC) would compute
extents from a `Loaded`, since the model never holds extents.

**P2. Catalogue front end.** Beyond the notebook table in §3.1, a possible front end
would give each variable a page with units, colour previews
from `scale`, `display_anchor` and `display_range`, subsetting controls from positions (longitude
ranges wrapping with `period`, dropdowns from `order`), the feature table, and a lineage view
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

**P9. Calendars (Open).** The `calendar` field of Q3, and calendar-aware offsets for `M` and
`Y` in `available`. Directions: add the field now, accept the standard calendars only and
refuse others with a clear message; support other calendars now (cftime dates, calendar-aware
offsets); or add no field until data in another calendar is used.

## 13. The format version

A model file starts with `datamodel: 1`, the version of this format. The reader refuses a
file without it.

A new key, rather than `schema_version`, because version numbers restart with this package:
precursors' data model wrote `schema_version: 1` (with `grid` and `known_at`) and
`schema_version: 2`. Reusing `schema_version: 1` would make the oldest of those files look
current. A file carrying `schema_version` is refused with a message naming the table that maps
it (`jrt-v3-design.md`, section 12).

## Appendix A. What the code guarantees

The table names the tests to write in `tests/datamodel/` for each guarantee. The
[build map](build-map.md) tracks progress. The December 16 prototype reported two exceptions.
A15 had no reduction implementation and A18 was marked as an expected failure with plain pint.
See [design §14](jrt-v3-design.md#14-known-issues) for the earlier checks.

| # | Guarantee | Test | Leaf |
|---|---|---|---|
| 1 | A model is frozen all the way down: the dicts inside topologies, fields and provenance cannot be changed after construction | `test_model_deep_frozen` | `structure.py`, `model.py` |
| 2 | Numbers are stored as floats, so `period: 360` and `360.0` give the same fingerprint | `test_fingerprint_number_types` | `spec.py` |
| 3 | Every model round-trips through YAML with the same fingerprint, falsy values included (`fill_value: 0`) | `test_roundtrip_fingerprint`, over every example in section 8 | `io.py`, `structure.py` |
| 4 | YAML is read with `yaml.safe_load` only, and read and written as utf-8 | `test_yaml_safe_utf8` | `io.py` |
| 5 | `check()` on lazy data reads a sample and says so; a full check is one argument away | `test_check_lazy_sampled` | `loaded.py` |
| 6 | References that cannot be checked are listed, never skipped silently | `test_unchecked_references` | `loaded.py` |
| 7 | Every variable belongs to an item set | `test_orphan_variable` | `model.py` |
| 8 | `key` and `items` given together are refused | `test_key_items_conflict` | `io.py` |
| 9 | Every reference to an item set, topology or variable is checked at construction, in one place | `test_construction_references` | `model.py` |
| 10 | Translation is reported for any uniform longitude, global or regional; periodicity adds `periodic(dim)` | `test_domain_symmetries_regional` | `structure.py` |
| 11 | An offset that combines a calendar and a fixed duration either works or fails naming the variable | `test_compound_offsets` | `available.py` |
| 12 | `check()` reports a support whose availability cannot be derived (a centre label on a calendar window with no declared `available`) | `test_support_available_checked` | `structure.py` |
| 13 | A variable takes its time support from one field only | `test_single_support` | `model.py` |
| 14 | Complex arrays are checked: a `complex` dtype family, ranges on the modulus | `test_complex_family` | `spec.py`, `loaded.py` |
| 15 | A periodic variable is never reduced the ordinary way: without a treatment named in the config, the reduction is refused | `test_reduce_periodic` | `ops/reduce.py` |
| 16 | A quantitative range covering a whole period selects every item | `test_select_full_circle` | `ops/select.py` |
| 17 | A difference keeps every event its inputs wait for | `test_difference_events` | `ops/arith.py` |
| 18 | Every unit spelled in section 8 parses, converts and gives a delta unit | `test_units_cf_spelling` | `units.py` |
| 19 | Changes to provenance or physical layout alone preserve the model fingerprint | `test_fingerprint_ignores_provenance`, `test_fingerprint_ignores_layout` | `io.py` |
