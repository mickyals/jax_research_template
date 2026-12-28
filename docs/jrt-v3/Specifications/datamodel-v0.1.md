# General data model · v0.1

**Frozen foundation · Sections 1–2 · Review edition**

## 1. The frozen foundation

**What does one item represent, and how would you find that same item if the data were stored differently?**

Start with a sentence. For a plate scanned once, one item is *one temperature reading at one position*. Its identity is the pair of east and north coordinates. Reordering the file should leave the temperature at that position unchanged.

### What exists?

```text
D = (C, R, K, M)
```

| Component | Definition | Plate example |
|---|---|---|
| C · Collections | Sets of distinguishable elements, including domains of admissible values | Readings, east coordinates, north coordinates, temperatures |
| R · Relations | Associations among elements of one or more collections. These include observed properties | Each reading has an east coordinate, a north coordinate and a temperature |
| K · Constraints | Conditions a valid instance must satisfy | At most one reading per coordinate pair in this scan |
| M · Semantics | Meanings, units, conventions and reference frames | Coordinates in metres from a common origin, temperature in kelvin |

A **declaration** specifies the kinds of items, relations, constraints and meanings. An **instance** supplies their actual members and observations. A declaration can be inspected before the source is available. Only an instance can establish whether the recorded values satisfy it.

### What is observed?

```text
x : Ω → V,    Ω ⊆ D₁ × … × Dₖ
```

- A **dimension** is a collection serving as an indexing axis. Its admissible indices can depend on other indices.
- An **index** addresses an element. A **coordinate** situates it in a reference domain. The same number can serve both roles.
- The **observation domain** Ω contains the actual addresses. The full Cartesian product describes possible addresses when the axes are independent.
- The **value space** V describes admissible outcomes. An outcome can be a scalar, category, vector, tensor, record or collection.
- The **observation function** *x* associates each complete address with one outcome. A repeat needs an identifying index or an outcome that preserves multiplicity.

### How does this become an m × n table?

Choose the **granularity** by completing *one row represents …*. Then name the attributes shared by those items. Let I be the item set and A the attribute set. For item *i* and the *j*th attribute, the cell holds one value from that attribute’s value space.

```text
m = |I|,    n = |A|,    X[i,j] = x(i,aⱼ) ∈ V(aⱼ)
```

Here *x* is the observation function and *X* is its tabular representation. A whole row belongs to a product of value spaces, so columns can have different types.

```text
x_row : I → ∏ (a ∈ A) V(a)
```

Count each declared key column once. An implicit row index adds no measurement column.

| Role | Meaning | Consequence |
|---|---|---|
| Item | Element described at the chosen granularity | A pixel or a whole image can be one item |
| Attribute | A property of an item | Its values can later serve as indices |
| Key | One or more attributes that jointly identify an item, or a declared indexing convention | Equal measurements do not imply equal identity |
| Relationship | Association within or across collections | A journey can be a link and an item with its own ID |
| Structure S | Organisation expressed by relations and constraints | Order, membership, connectivity and neighbourhoods can apply to rows or columns |
| Shape | Cardinality of each array axis | Shape alone cannot establish proximity, ordering or meaning |

The earlier notation (I, A, *x*, S) describes one collection through an item–attribute view. The general model accommodates several collections and the links between them.

**Granularity is a choice.** For an RGB image of height *H*, width *W* and *C* = 3 channels, we can count one item with *H × W × C* components, *H × W* pixels with three channels each, or *H × W × C* scalar measurements. Preserve the position and channel mapping in all three. Channel storage order alone supplies no metric on colours.

## 2. Assumptions and invariants

**Working assumption.** A finite recorded dataset admits a representation in one or more tables if we retain its keys, values, links, ordering information and interpretation. The tables can be conceptual. A finite sample table by itself cannot determine an arbitrary continuous field between samples.

**Identity has two uses.** The native representation describes how the source presents the dataset. An item key distinguishes observations within a collection. A grid may be the native representation while a coordinate pair is the key. A row number identifies an item only within a stable ordering unless the source guarantees more.

| Scope | What must hold |
|---|---|
| Valid collection | Items are distinguishable. Keys are unique within scope and references resolve to declared members. |
| Valid observation | The complete address is admissible. Each value conforms to its declared space and missingness convention. |
| Valid declaration | Names resolve, constraints are explicit and the meanings of units, axes and components are consistent. |
| Storage change | Reading the same logical key from equivalent sources recovers the same observation and relationships. |
| Particular view | Each view adds its own requirements to the collection constraints. A complete grid needs every coordinate combination exactly once. A simple undirected tree needs connectivity and acyclicity. |
| Lossless transformation | Keep enough information to recover the original observations, keys, relationships and meanings. |

A transformation *T* is lossless for the full dataset if a reconstruction *R* satisfies

```text
R(T(D)) = D
```

### Absence, missingness and multiplicity

| Situation | Logical interpretation | Example encoding |
|---|---|---|
| No sample taken | No observation at this address | Absent key |
| Sample taken, result unavailable | Key exists, value unavailable | Declared nullable value or validity mask |
| Recorded zero | Key exists with a valid value | Numeric zero |
| Several readings at one position | Position alone is insufficient for individual readings | Add a scan or replicate ID |

The number of readings at a location may be zero. The maximum observed in one snapshot is a property of that snapshot. An upper bound becomes a constraint only when declared. An infinity sentinel is safe only if the source reserves it and the binding decodes it unambiguously.

### Cardinality and the roles of a relation

For a relation *R* between collections *A* and *B*, let *R(a)* be the set of targets associated with *a*.

```text
R ⊆ A × B,    R(a) = { b ∈ B | (a,b) ∈ R }
```

A cardinality constraint limits the number of targets for each *a*. Exactly one target gives a function. At most one gives a partial function. A key is injective over its collection. Several targets can be represented as a collection, with ordering or distinct occurrence IDs when needed.

For a simple undirected graph with binary adjacency matrix *A*, a node’s degree is the sum of its row.

```text
d[i] = Σⱼ A[i,j]
```

Degree alone cannot recover the neighbours. A node table can append adjacency columns if each column identifies its target. If several journeys connect the same endpoints, give each journey its own row and key. Binary adjacency would collapse the individual journeys.

### Representation and storage

A direct **view** specifies an address space, a value space, a mapping to observations and structural rules, in that order.

```text
P = (Ω_P, V_P, φ, S_P)
```

For a pure reindexing, the mapping φ takes a view address *u* to its original address.

```text
x_P(u) = x(φ(u))
```

If φ is bijective, its inverse restores the original addresses. Aggregating a neighbourhood requires an additional operation and generally loses information.

Structure can concern items, attributes or both. A neighbourhood among pixels becomes a neighbourhood among features when an entire image occupies one row. A view must retain the mapping that moves that relationship across roles.

A **binding** tells the model how to retrieve observations from storage. A view can be described without rearranging bytes. A consumer may still allocate memory when requesting a concrete array.

Keep the origin of structure visible. Coordinates may come from the source, neighbours from a deterministic rule, feature order from a learning procedure, and a proposed layout from the researcher. A reversible feature permutation preserves values even when the new neighbourhoods have no scientific justification.
