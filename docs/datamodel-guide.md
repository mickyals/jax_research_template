# Data model reference

Use [the walkthrough](guides/datamodel.md) to work through examples with
the code and tests. This page describes the public interface exported by
[`jrt.datamodel`](../src/jrt/datamodel/__init__.py).

## Vocabulary

The vocabulary follows Tamara Munzner's *Visualization Analysis and Design*,
Chapter 2. An **item** is a discrete entity. An **attribute** describes a
property, and a **value** is what was recorded for that property. A **link**
relates two items. A **position** locates a point in space. A **grid** describes
where samples lie and how they connect.

| What you have | What to declare | What to supply at binding |
|---|---|---|
| Items with attributes | `Table` | A repeatable scan of rows or columns |
| Nodes and links with attributes | `Network` or `Tree` | The node and link tables already supply the data |
| Measurements at positions on a uniform grid | `Field` with a `Grid` | A mapping from attribute names to arrays |
| An open line described by positions alone | `Geometry` | An ordered, repeatable sequence of vertices |
| Several parts of the same dataset | `Dataset` | One source for each table, field and geometry |

A dataset can combine these parts. For example, the same journey can be
an item in a table and a link in a network. A coastline can accompany a
wind field without acquiring a measured attribute.

<a id="31-reading-the-model-as-a-catalogue-entry"></a>

## Dataset declarations and availability

`Dataset(availability, parts, *, name=None, description=None, location=None)`
owns a read-only mapping of names to
declarations. Names within a table or field are local to that part.
Construction validates references across parts regardless of declaration
order. Use `dataclasses.replace` to construct a revised declaration and
repeat the checks. The original stays unchanged.

```pycon
>>> from jrt.datamodel import Attribute, Dataset, Table, columns
>>> station = Attribute("categorical", meaning="Station identifier")
>>> hour = Attribute("quantitative", meaning="Elapsed time", unit="h", temporal=True)
>>> temperature = Attribute("quantitative", meaning="Air temperature", unit="K")
>>> readings = Table("One station observation",
...                  {"station": station, "hour": hour, "temperature": temperature},
...                  key=("station", "hour"))
>>> archive = Dataset("static", {"readings": readings})
>>> archive.parts["readings"].time_keys
('hour',)
>>> "time-varying" in archive.describe()
True

```

`describe()` returns Markdown using only the declarations. Three questions
about time have different answers.

| Question | Where the answer lives |
|---|---|
| Can the source change during the session? | `availability="static"` describes a fixed archive. Use `"dynamic"` for a source that can gain, lose or revise records. |
| Is this table time-varying? | `Table.time_keys` lists its temporal key attributes. A recorded duration can be a temporal value without identifying an item. |
| Could a study use a reading at a particular time? | Record observation and publication timestamps as attributes. The study supplies the cutoff and eligibility rule. |

A dynamic declaration describes the source. Reading or checking it
requires the caller to provide a stable, finite snapshot for that operation.

### Inspecting a declaration

Supply a display name, short description and source location when known.
Each is optional. A location can be a nonblank string or a path, stored as
text. It appears in displays, so use a credential-free location. Binding
still requires explicit sources.

| In a notebook or terminal | What you see |
|---|---|
| `repr(archive)` | A short identifier with availability and part count |
| `print(archive)` | A terminal summary with item identity, declared counts and attribute names |
| `archive` as the final expression in Jupyter | HTML tables with the first five attributes in declaration order, their meanings, types, ordering, units and roles |
| `archive.parts["readings"]` | The individual table and its preview |
| `readings.attributes["temperature"]` | Details of a single property, independent of its table role |
| `archive.describe()` | Complete Markdown, including every declared attribute and level |

Counts include key attributes. Tables with the same key, dimensions and
identical attributes in the same order share one preview. The preview shows the
number of levels for vocabularies longer than ten. Bound datasets use
the same summary, even after a check. See the
[MNIST walkthrough](guides/datamodel.md#inspect-mnist-before-opening-a-file).

<a id="4-describing-one-variable-ten-questions"></a>

## Attribute semantics and types

`Attribute(value_type, *, meaning, unit=None, temporal=False, levels=(), ordering=None, centre=None, period=None, axes=())`

Supply a nonblank meaning. A unit records the source's spelling.
`temporal=True` identifies a time-related attribute. The enclosing table
determines whether that attribute participates in its key.

| `value_type` | Meaningful comparison | Rules for `levels` |
|---|---|---|
| `"categorical"` | Equality | Optional permitted labels, without an intrinsic rank |
| `"ordinal"` | Rank | Required in rank order |
| `"quantitative"` | Numerical differences | Omit levels |

Labels may be strings, booleans or finite real numbers. A declared
vocabulary retains label types and rejects duplicates, including labels
that collide in a Python lookup. For a scalar, `Attribute.check(value)` returns `True`
for a valid value and raises `ValueError` otherwise. It never casts the
value. Quantitative values must be finite real numbers.
Temporal quantities also accept Python dates, datetimes and durations.

For ordinal and quantitative attributes, the ordering direction is optional.

- `"sequential"` describes progression along a range.
- `"diverging"` requires a `centre` expressed as a named level or finite number.
- `"cyclic"` wraps from the last level to the first for ordinal data.
  For a quantity, give a positive finite `period` in the attribute's unit.

A period describes a cycle. It does not select a display range, wrap
observations or choose how to encode them.

For a scalar classification target, declare all admissible categorical levels,
including labels absent from training. The [class mapping](guides/experiment.md#score-labelled-class-probabilities)
retains that sequence separately from the order of model outputs.
Using declaration order to report a tie assigns no rank to the categories.

<a id="51-item-sets"></a>

## Table items and keys

`Table(item, attributes, key="index", *, cardinality=None, dimensions=...)`
describes what one row represents
and maps each column name to an attribute. A table needs at least one
attribute. If known, declare the expected number of items as a nonnegative
integer. Zero describes an empty table. An omitted count displays as
unknown. A full `check()` verifies any declared count against the snapshot
and raises `ValueError` on a mismatch. A lookup checks only its own request.

| Declaration | Meaning | Lookup example |
|---|---|---|
| Omit `key` or use `key="index"` | Zero-based row index in this snapshot | `people.at((0,))` |
| `key=("index",)` | An explicit column named `index` | `finishers.at((3,))` |
| `key=("station", "hour")` | An ordered composite key | `observations.at((7, 1))` |

Identical rows have distinct indices. Reordering can change which item an
index identifies. An explicit key names distinct scalar attributes in the
table. The full tuple must be unique in the observations. The key
alone makes no promise that every combination occurs.

`key_names` lists explicit key names in lookup order. `values` lists
the remaining attribute names in declaration order. Both return tuples.
A set can be described by its member IDs, a list by adding a sequence
number, and overlapping clusters by (member, group) pairs.

### Indexed attributes

Declare component counts once per table in `dimensions`, a mapping from
nonblank names to positive integers. It defaults to an empty mapping.
Each attribute's `axes` names the dimensions it uses, in order. The table
owns a read-only copy of the mapping. Each attribute owns a tuple of
distinct names. Unknown dimensions fail at table construction.

With `dimensions={"row": 2, "column": 3, "band": 1}`, the following
shapes describe a single item.

| Attribute axes | `table.attribute_shape(name)` | Example value |
|---|---|---|
| Omitted or `()` | `()` | `5` |
| `("band",)` | `(1,)` | `[5]` |
| `("row", "column")` | `(2, 3)` | `[[1, 2, 3], [4, 5, 6]]` |
| `("column", "row")` | `(3, 2)` | `[[1, 4], [2, 5], [3, 6]]` |

For a grid, `dimensions=dict(grid.axes)` reuses the names and lengths.
The grid retains the coordinate frame, origin and spacing. Equal lengths
alone imply no shared identity. A table's cardinality counts items
regardless of their component counts.

Pass nested sequences or concrete arrays with zero-based indexing.
Use `attribute.check(value, dimensions=table.dimensions)` to check a
single indexed value. The bound table supplies dimensions automatically.
Each read checks the shape of every branch of each requested cell and
applies the attribute's scalar rules to every component. A returned row
is a fresh dictionary whose arrays still belong to the source. Copy an
array before editing it. See [one image per item](guides/datamodel.md#one-image-per-item).

<a id="32-finding-a-variable-in-the-data"></a>

## Binding, validation and retrieval

`bind(**sources)` pairs declarations with already accessible data.
The binding retains its `description` and borrows the sources. The caller
keeps them open and stable. Index the binding by part name.

```pycon
>>> data = archive.bind(readings=columns({
...     "station": [7, 7, 9], "hour": [0, 1, 0], "temperature": [281.0, 282.0, 279.0],
... }))
>>> data.check()
>>> observations = data["readings"]
>>> observations.at((7, 1), names=("temperature",))
{'temperature': 282.0}
>>> [key for key, row in observations.items()]
[(7, 0), (7, 1), (9, 0)]

```

| Operation | Guarantee and cost |
|---|---|
| `rows(records)` | Scan a repeatable iterable of mappings in source order. |
| `columns(mapping)` | Check equal column lengths before yielding rows. The caller guarantees alignment. |
| Custom `scan(names)` | Accept requested logical names and return a fresh iterable of row mappings on each call. |
| `data.check()` | Scan the full snapshot and report the first violation. Validate the individual parts before the relationships. Results are never cached. |
| `observations.items(names=...)` | Yield (key, row) pairs in source order. Omit `names` to return every attribute. Iteration does not establish uniqueness. |
| `observations.at(key, names=...)` | Return a fresh row mapping. A lookup by row index can stop at the requested row. An explicit lookup scans for a second match. |

Unknown names and absent lookup keys raise `KeyError`. A repeated matching
key raises `ValueError` with the key and row numbers. For example, if both
rows have key `(1, 0)`, a lookup of `(True, 0)` raises `KeyError`. Lookup
distinguishes Boolean labels from numbers even when checking for duplicates.

Full validation remembers explicit keys, so memory use grows with the
number of distinct keys. It rejects keys that collide as Python tuples,
including `(True, 0)` and `(1, 0)` in the same table.
The three readings above pass validation even though station 9 has no
reading at hour 1.

### Validity and repeated observations

An existing key can have an unavailable measurement. For example, a source
can supply a second table with a Boolean validity flag keyed by the same
`(station, hour)`. Look up the flag by key, even if the tables have equal
lengths. A stored zero with a true flag is a measurement. A false flag
means the measurement is unavailable. An absent observation has no key
in the readings table. The [access tests](../tests/datamodel/test_access.py)
show these three cases in row and column layouts.

The caller declares and interprets this convention. Each table checks its
own keys. Binding does not infer a join or check coverage across arbitrary
tables. To distinguish repeated observations, include a replicate ID in
the key of each table that refers to a particular replicate.

<a id="52-structures-optional-relations-among-items"></a>
<a id="84-a-network"></a>

## Networks and trees

`Network(nodes, links, endpoints, directed=False)` refers to two named
tables. A node uses a single identifier or an implicit row index.
Constructing a `Dataset` calls `Network.validate(parts)` and requires two
distinct scalar link attributes for the endpoint roles. A standalone `Network`
can still be constructed with repeated names. Equal values in distinct
fields form a legal network loop. Each link has its own table key,
allowing several journeys between the same stations.

`incident(node)` yields each touching link once. On a directed network,
`outgoing(node)` uses the first endpoint as the source. Pass the node ID
itself to these methods. Checking the dataset detects unknown endpoint
IDs and permits isolated nodes in a general network. Use
`network.links.items()` on a bound network to retain each key, including
an implicit row index that the row alone would omit. Preserve that index
explicitly before reordering if it identifies the original link.

`Tree` takes the same arguments and requires connectivity and no cycles.
A directed tree has one root and one parent per other node. A single
node with no links is a valid tree. See the
[journey example](guides/datamodel.md#5-can-journeys-also-be-links).

<a id="54-readings-and-symmetries"></a>

## Grids, fields and geometry

| Declaration | Interpretation and access |
|---|---|
| `Grid.uniform(axes=..., origin=..., step=..., frame=..., unit=...)` | Ordered (name, length) pairs define `shape`. Origin and signed nonzero step give the sample coordinates in each direction. `position(index)` returns coordinates. `neighbours(index)` yields axial neighbours without wraparound. |
| `Field(grid, attributes, vectors=...)` | Each named array must supply a scalar at every grid position. `sample(index)` returns the measured values. A named vector declares ordered (axis, attribute) pairs with matching units. `vector(name, index)` reads them in that order. |
| `Geometry("polyline", coordinates, frame, unit)` | At least two finite positions form an open line. `positions()` returns the vertices in order and `segments()` yields consecutive pairs. |

Indices are zero-based integer tuples in grid order. Matching array
shapes alone cannot establish a vector interpretation. Sampling between
grid positions requires an interpolation choice by a consumer. See the
[wind and coastline example](guides/datamodel.md#6-which-samples-belong-together).

<a id="one-image-and-its-label"></a>
<a id="61-views"></a>

## Boundaries of the current API

The package supports scalar and fixed-shape indexed table entries, uniform
point-sampling grids and open polylines. A table may have sparse item keys.
Each indexed cell must cover all its declared positions. Variable-length
cells, general meshes, tensor bases, missing-value policies, storage formats
and automatic unit conversions are outside this API.

An experiment selects samples, inputs, targets and transformations.
Plotting code chooses marks and colours. Consumers decide whether to use
a particular representation or assume a symmetry. For earlier names,
see the [migration table](guides/datamodel.md#moving-from-the-previous-jrt-declarations).

<a id="appendix-a-acceptance-criteria-by-module"></a>

## Guarantees and tests

### Representation invariants

Each class documents its stored state under **Notes**. Construction and
`dataclasses.replace` enforce declaration invariants. A rejected replacement
leaves the original declaration usable. Binding borrows observations.
The source owner keeps them stable during each operation.

| Component | Guaranteed by construction | What needs observations | Example test |
|---|---|---|---|
| Attribute | Levels retain their declared types and order in an owned tuple. | A value belongs to the vocabulary. | [`test_ordinal_levels_are_owned_and_checked_without_sorting`](../tests/datamodel/test_attribute.py) |
| Table | An owned, ordered mapping and an implicit row index or a key of distinct declared names | Explicit keys are unique and the row count matches any declared cardinality. | [`test_cardinality_distinguishes_empty_from_unknown_and_checks_each_snapshot`](../tests/datamodel/test_inspection.py) |
| Indexed value | Every axis resolves by name in attribute order. | Every branch has the required length and every component is valid. | [`test_indexed_projection_checks_each_branch_and_component_in_declared_order`](../tests/datamodel/test_access.py) |
| Dataset | Named parts are read-only. Network references resolve within the declaration. | Each part and all relationships hold for the snapshot. | [`test_parts_are_local_names_and_network_requires_no_third_source`](../tests/datamodel/test_dataset.py) |
| Network | The endpoint pair retains its order. Dataset validation requires distinct field names. | Both ends of each link identify nodes. | [`test_catalogue_rejects_one_field_in_both_endpoint_roles` and `test_missing_destination_reports_network_journey_and_endpoint_without_repair`](../tests/datamodel/test_network.py) |
| Tree | The declaration adds a tree constraint to the network. | Connectivity, edge count and any directed parent constraints hold. | [`test_tree_needs_more_than_an_edge_count`](../tests/datamodel/test_network.py) |
| Grid | Positive axis lengths, finite origins and nonzero steps determine positions offline. | No observations are needed for grid arithmetic. | [`test_grid_preserves_axis_order_and_owns_nested_inputs`](../tests/datamodel/test_spatial.py) |
| Field | Ordered vector components name quantitative attributes with matching units. | Each measured array covers the grid in axis order. | [`test_full_check_descends_every_branch`](../tests/datamodel/test_spatial.py) |
| Geometry | The frame, unit and ordered coordinate names describe an open polyline. | At least two finite vertices have the declared number of coordinates. | [`test_polyline_needs_at_least_two_finite_positions_of_declared_arity`](../tests/datamodel/test_spatial.py) |

### Test coverage by module

The current tests are grouped by the behaviour they check. The numbered
criteria in older design records refer to the previous implementation.

| Module | What its tests check |
|---|---|
| [Attribute](../tests/datamodel/test_attribute.py) | Type, meaning, order, immutable levels, cycles and scalar versus vector values |
| [Table](../tests/datamodel/test_table.py) | Shared dimensions, attribute ownership, implicit row indices and explicit key declarations |
| [Dataset](../tests/datamodel/test_dataset.py) | Offline inspection, availability, named parts and reference checks |
| [Inspection](../tests/datamodel/test_inspection.py) | Bounded previews, metadata, declared counts, HTML escaping and source independence |
| [Access](../tests/datamodel/test_access.py) | Layout independence, projected reads, malformed observations and duplicate keys |
| [Network](../tests/datamodel/test_network.py) | Endpoint identity, direction, parallel links, cycles and connectivity |
| [Spatial](../tests/datamodel/test_spatial.py) | Grid indexing, component order, array shapes and polyline vertices |
