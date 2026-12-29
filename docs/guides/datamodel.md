# A walkthrough of the data model

A researcher can describe a source, inspect the description offline and
then supply observations. The vocabulary comes from Tamara Munzner,
*Visualization Analysis and Design*, Chapter 2, especially Figures 2.1,
2.3 and 2.4. The package uses the Python standard library.

```text
                         Dataset
                     named declarations
                             |
        already open data -> bind
                             |
                      check and read
                             |
          +------------+-----+------+------------+
          |            |            |            |
       plotting    statistics    scientific     ML
                                 computing
```

Read one section at a time. Each links the declaration or operation to its
tests. Run the examples together with
`python -m pytest tests/test_documentation.py -k datamodel -q`.

## 1. Attribute semantics and types

[Attribute](../../src/jrt/datamodel/attribute.py) ·
[Tests](../../tests/datamodel/test_attribute.py) · Chapter §§2.2, 2.5

An attribute describes a property of an item. Its **semantics** tell us
what the property represents. Its **type** tells us which comparisons
and mathematical operations are meaningful.

For example, a weather station might have the identifier 7 and house
seven instruments.

| Attribute | Value | Semantics | Type |
|---|---:|---|---|
| Station | 7 | Station identifier | Categorical |
| Instrument count | 7 | Number of instruments at the station | Quantitative |

Subtracting two instrument counts tells us how many more instruments
one station has than the other. Subtracting their identifiers tells us
nothing about the stations.

The number alone cannot tell us what it represents or how to interpret
it. In `test_type_and_meaning_are_independent`, both attributes accept
the value 7. Each declaration supplies its own type and meaning.

```pycon
>>> from jrt.datamodel import Attribute
>>> station = Attribute("categorical", meaning="Station identifier")
>>> count = Attribute("quantitative", meaning="Number of instruments")
>>> station.check(7)
True
>>> count.check(7)
True
>>> station.value_type, count.value_type
('categorical', 'quantitative')

```

**Invariant.** Changing the original list of levels leaves the declared
order intact. See `test_ordinal_levels_are_owned_and_checked_without_sorting`,
then look at `Attribute.__post_init__`, which copies the levels into a
tuple. The `check` method validates an observed value against the frozen
declaration.

```pycon
>>> sizes = ["S", "M", "L"]
>>> size = Attribute("ordinal", meaning="Shirt size", levels=sizes)
>>> sizes.reverse()
>>> size.levels
('S', 'M', 'L')
>>> bearing = Attribute("quantitative", meaning="Bearing", unit="degree",
...                     ordering="cyclic", period=360)
>>> bearing.period
360
>>> change = Attribute("quantitative", meaning="Temperature change",
...                    unit="K", ordering="diverging", centre=0)

```

The order of the declared levels determines the rank of ordinal values.
Quantitative cycles require a positive, finite period. A diverging order
requires a meaningful reference point. The plotting library chooses the
colours, and the experiment specifies the encoding. To represent a
hierarchy, use a table of categories and the parent–child links
described in section 5.

## 2. What constitutes an item?

[Table](../../src/jrt/datamodel/table.py) ·
[Tests](../../tests/datamodel/test_table.py) · Chapter §§2.3, 2.4.1, 2.6.1

A table has items and attributes. With no explicit key, its implicit key
is the zero-based row index in the current snapshot. Even two identical
rows remain distinguishable. Reordering can change which item an index
identifies. Use explicit IDs when joining across independently sorted files.

```pycon
>>> from jrt.datamodel import Table
>>> people = Table("One person", {"size": size})
>>> people.key, people.key_names, people.values
('index', (), ('size',))
>>> hour = Attribute("quantitative", meaning="Elapsed time from a shared origin",
...                  unit="h", temporal=True, ordering="sequential")
>>> temperature = Attribute("quantitative", meaning="Air temperature",
...                         unit="K", ordering="sequential")
>>> readings = Table("One observation at one station and hour",
...                  {"station": station, "hour": hour, "temperature": temperature},
...                  key=("station", "hour"))
>>> readings.key, readings.time_keys, readings.values
(('station', 'hour'), ('hour',), ('temperature',))

```

**Invariant.** An explicit key names distinct scalar attributes of its table in
lookup order. Use `key="index"` for the implicit row index. Use
`key=("index",)` to look up values in a column named `index`.
Follow `test_table_owns_names_and_derives_roles_in_order` to the `values`
and `time_keys` properties. Both are derived from the table, so the same
attribute can play another role elsewhere.

The same parts describe other collections (Chapter §2.4.5). A set can
use a table of member IDs. A list can record each member's sequence
number. A cluster assignment can use a categorical group ID. Overlapping
clusters need one membership per (member, group) pair. The researcher
supplies the basis for similarity. A physical scan order alone carries
no claim about rank or similarity.

## 3. Can the source change during the session?

[Dataset](../../src/jrt/datamodel/dataset.py) ·
[Tests](../../tests/datamodel/test_dataset.py) · Chapter §§2.4.6, 2.6.2

```pycon
>>> from jrt.datamodel import Dataset
>>> from dataclasses import replace
>>> archive = Dataset(availability="static", parts={"observations": readings})
>>> "time-varying" in archive.describe()
True
>>> feed = replace(archive, availability="dynamic")
>>> feed.parts["observations"] is readings
True

```

**Invariant.** Availability belongs to the dataset. Both sources have a
temporal key. Reading a fixed archive in batches leaves it static.
A dynamic source may gain, lose or revise observations. Supply a stable,
finite snapshot for each operation. The package does not subscribe to feeds.

Inspect `archive.describe()` for a Markdown summary before binding.
`Dataset.__post_init__` snapshots names and checks references. A new
declaration made with `replace` repeats the checks.

See `test_publication_cutoff_is_a_consumer_choice_on_the_same_observation`.
A reading observed at 09:00 and published at 09:15 has two recorded
timestamps. In that study the experiment applies
`published_at <= forecast_time`. It excludes the reading at 09:05 and
includes it at 09:15. The general API has no forecast policy.

### Inspect MNIST before opening a file

The MNIST CSV example has one item per handwritten digit. Each row has
a categorical label and 784 quantitative columns. Both tables use the
same columns and identify rows by index within their own split.

```pycon
>>> label = Attribute("categorical", meaning="Digit label", levels=tuple(range(10)))
>>> intensity = Attribute("quantitative", meaning="Greyscale intensity")
>>> pixels = {f"{r}x{c}": intensity for r in range(1, 29) for c in range(1, 29)}
>>> train = Table("One handwritten digit", {"label": label, **pixels}, cardinality=60_000)
>>> mnist = Dataset("static", {"train": train, "test": replace(train, cardinality=10_000)},
...                 name="MNIST", description="Handwritten digits", location="archive.zip")
>>> mnist
Dataset(name='MNIST', availability='static', parts=2)
>>> print(mnist)
MNIST
Handwritten digits
static · 2 parts
Location · archive.zip
Table train · One handwritten digit · implicit row index · Declared items 60,000
Table test · One handwritten digit · implicit row index · Declared items 10,000
785 attributes · 1 categorical, 0 ordinal, 784 quantitative · Showing 5 of 785
label, 1x1, 1x2, 1x3, 1x4

```

In Jupyter, end a cell with `mnist` to see the HTML tables. Inspect
`mnist.parts["train"]` for one split or `train.attributes["label"]` for
the ten levels. Use `print(mnist.describe())` to list every column in
Markdown. You can run this example without downloading MNIST.

**Invariant.** All three displays use only declarations. The labels
`train` and `test` name existing partitions. Declaring a column called
`label` leaves its experimental role open. The name `6x13` alone supplies
no grid coordinates. See the [inspection tests](../../tests/datamodel/test_inspection.py).

## 4. Can I ask the same question of two layouts?

[Access](../../src/jrt/datamodel/access.py) ·
[Tests](../../tests/datamodel/test_access.py)

```pycon
>>> from jrt.datamodel import rows, columns
>>> records = [
...     {"station": 7, "hour": 0, "temperature": 281.0},
...     {"station": 7, "hour": 1, "temperature": 282.0},
...     {"station": 9, "hour": 0, "temperature": 279.0},
... ]
>>> a = archive.bind(observations=rows(records))
>>> b = archive.bind(observations=columns({
...     "station": [9, 7, 7], "hour": [0, 0, 1], "temperature": [279.0, 281.0, 282.0],
... }))
>>> a.check()
>>> b.check()
>>> a["observations"].at((7, 1)) == b["observations"].at((7, 1))
True
>>> a["observations"].at((7, 1), names=("temperature",))
{'temperature': 282.0}
>>> duplicate = archive.bind(observations=rows(records + [records[1]]))
>>> duplicate.check()
Traceback (most recent call last):
  ...
ValueError: observations: duplicate key (7, 1) at rows 1 and 3.

```

**Invariant.** The full key identifies at most one row. Repeated stations
and repeated hours are fine. The absent key `(9, 1)` raises `KeyError`
on lookup. Requiring a complete station schedule would be an additional
source guarantee. If two readings at the same station and hour are
separate observations, include their replicate IDs in the key.

Follow `test_lookup_is_independent_of_layout_and_order` to `BoundTable.at`.
Each explicit lookup scans to the end for a second match. Only `check()`
checks every key for duplicates. A full table check uses memory proportional
to the number of explicit keys. For a single pass use `items()`.

An adapter is a callable that accepts the logical column names and returns
a fresh iterable of mappings in consistent order. This one reads records in
reverse order.

```pycon
>>> def scan(names):
...     for row in reversed(records):
...         yield {name: row[name] for name in names}
>>> archive.bind(observations=scan)["observations"].at((7, 1))["temperature"]
282.0

```

Binding borrows sources. The caller controls their lifetime and guarantees
stability during a scan or check. Keep columns aligned. Equal lengths alone
cannot detect an independent permutation. No check result is cached.

### One image per item

Suppose a source already supplies each image as a rectangular array.
One item is a frame. The image has two axes and each row of pixels
has one recorded offset. The label applies to the whole frame.

```pycon
>>> frames = Table("One frame", {
...     "id": Attribute("categorical", meaning="Frame identifier"),
...     "label": label,
...     "image": replace(intensity, axes=("row", "column")),
...     "offset": Attribute("quantitative", meaning="Row offset", axes=("row",)),
... }, key=("id",), dimensions={"row": 2, "column": 3}, cardinality=1)
>>> [frames.attribute_shape(name) for name in frames.values]
[(), (2, 3), (2,)]
>>> frame = {"id": "a", "label": 5, "image": [[1, 2, 3], [4, 5, 6]], "offset": [0, 1]}
>>> scans = Dataset("static", {"frames": frames}).bind(frames=rows([frame]))
>>> scans.check()
>>> item = scans["frames"].at(("a",), names=("image", "label"))
>>> item["image"][1][2], item["label"]
(6, 5)

```

The six pixels belong to one item. Both indexed attributes use the
same `row` dimension. Change its length and both shapes change together.
The [access tests](../../tests/datamodel/test_access.py) also check a
transposed NumPy array with its axes declared in the new order.

This example starts with an array. [Building one from named columns](experiment.md#recover-named-pixels-from-a-grid)
requires a correspondence between pixel names and positions.
For a square image a transpose preserves the shape while moving values.

### Reuse a reading across consumers

One study estimates temperature at a station and hour. Another uses the
temperature and hour to identify the station. Keep the key as evaluation
metadata. Giving the full key to the second model would reveal the answer.

```pycon
>>> obs = a["observations"]
>>> row = obs.at((7, 1))
>>> row["temperature"]                        # target in the first study
282.0
>>> (row["temperature"], row["hour"])         # inputs in the second study
(282.0, 1)
>>> predictions = [((9, 0), 279.5), ((7, 1), 281.5), ((7, 0), 281.2)]
>>> [(key, obs.at(key)["temperature"], estimate) for key, estimate in predictions]
[((9, 0), 279.0, 279.5), ((7, 1), 282.0, 281.5), ((7, 0), 281.0, 281.2)]
>>> time_name, = readings.time_keys
>>> readings.attributes[time_name].unit, readings.attributes["temperature"].unit
('h', 'K')

```

Evaluation checks its expected keys for missing, repeated or extra
predictions before scoring. A plot can use the two units for labels.
Those choices leave the original description unchanged.

## 5. Can journeys also be links?

[Network and Tree](../../src/jrt/datamodel/network.py) ·
[Tests](../../tests/datamodel/test_network.py) · Chapter §2.4.2

```pycon
>>> from jrt.datamodel import Network, Tree
>>> stations = Table("One station", {"id": station}, key=("id",))
>>> journeys = Table("One journey", {
...     "journey": Attribute("categorical", meaning="Journey identifier"),
...     "origin": station, "destination": station,
...     "duration": Attribute("quantitative", meaning="Travel time", unit="min", temporal=True),
... }, key=("journey",))
>>> routes = Network("stations", "journeys", ("origin", "destination"), directed=True)
>>> transport = Dataset("static", {"stations": stations, "journeys": journeys, "routes": routes})
>>> trips = transport.bind(stations=columns({"id": [7, 9]}), journeys=columns({
...     "journey": ["a", "b"], "origin": [7, 7], "destination": [9, 9], "duration": [12, 18],
... }))
>>> trips.check()
>>> trips["journeys"].at(("b",))["duration"]
18
>>> [row["journey"] for row in trips["routes"].outgoing(7)]
['a', 'b']

```

**Invariant.** Endpoints identify nodes. Each link keeps its own identity.
No copy of the journeys is required. A node needs a single identifier or
an implicit row index. Even when projecting just the two endpoint columns,
`links.items()` keeps the key of each journey. A count of two alone would
lose the identities of journeys `a` and `b`.

```pycon
>>> list(trips["routes"].links.items(names=routes.endpoints))
[(('a',), {'origin': 7, 'destination': 9}), (('b',), {'origin': 7, 'destination': 9})]

```

The catalogue requires distinct endpoint columns. Repeating `origin`
would force every journey to end where it started. An individual return
to the same station is legal when `origin` and `destination` hold the same
ID. Only the bound check can tell whether that ID names a station.

```pycon
>>> repeated = Network("stations", "journeys", ("origin", "origin"))
>>> Dataset("static", {**transport.parts, "routes": repeated})
Traceback (most recent call last):
  ...
ValueError: routes: Expected distinct endpoint fields, got ('origin', 'origin') on 'journeys'.

```

A `Tree` adds connectivity and acyclicity. For directed trees each edge
points from parent to child. Study `test_tree_needs_more_than_an_edge_count`.
A triangle and an isolated vertex have three edges on four nodes but fail
the traversal in `Tree._check_tree`.

## 6. Which samples belong together?

[Grid, Field and Geometry](../../src/jrt/datamodel/spatial.py) ·
[Tests](../../tests/datamodel/test_spatial.py) · Chapter §§2.4.3–2.4.4, 2.6.1

```pycon
>>> from jrt.datamodel import Field, Grid, Geometry
>>> grid = Grid.uniform(axes=(("east", 2), ("north", 3)), origin=(0, 0),
...                     step=(10, 20), frame="harbour", unit="m")
>>> grid.position((1, 2))
(10, 40)
>>> separate = Field(grid, {
...     "u": Attribute("quantitative", meaning="First reading", unit="m s-1"),
...     "v": Attribute("quantitative", meaning="Second reading", unit="m s-1"),
... })
>>> wind = replace(separate, vectors={"wind": (("east", "u"), ("north", "v"))})
>>> coast = Geometry("polyline", ("east", "north"), frame="harbour", unit="m")
>>> harbour = Dataset("static", {"air": wind, "coast": coast})
>>> arrays = {"u": [[3, 1, 2], [2, 1, 0]], "v": [[4, 2, 0], [1, 1, 3]]}
>>> scene = harbour.bind(air=arrays, coast=[(0, 0), (5, 20), (10, 30)])
>>> scene.check()
>>> scene["air"].vector("wind", (0, 0))
(3, 4)
>>> list(scene["coast"].segments())
[((0, 0), (5, 20)), ((5, 20), (10, 30))]

```

**Invariant.** Every measured array covers the grid in axis order.
`Grid.position` gives the physical position for an index. The vector
declaration supplies the component order. Reversing the two components
would preserve the speed and change the direction. The coastline is an
ordered sequence of positions and has no measured attributes.

The package currently checks point samples on uniform grids and open
polylines. Interpolation, coordinate conversion and numerical operators
belong to consumers. General meshes, tensor basis conventions and
missing-value policies are outside this API.

## Moving from the previous JRT declarations

| Earlier name | Current use |
|---|---|
| `Spec` | `Attribute` describes the meaning and comparisons of a value. |
| `ItemSet` | `Table` owns the named attributes and supplies the implicit or explicit key. |
| `Model` | `Dataset` composes named parts. `bind` pairs the description with open sources. |
| `Graph`, `Tree` | `Network`, `Tree` refer to existing tables. |
| `Grid(items, dims)` | `Grid.uniform` includes explicit sample coordinates through origin and step. |
| `Availability`, `Model.available_at` | Use recorded time attributes for source facts and explicit consumer rules for eligibility. Dataset availability means static or dynamic. |

Earlier YAML declarations need review before reuse. There is no automatic
translation of plotting settings, timing expressions or physical layouts.
