# JRT v3 · Mathematical framework and definitions

**JAX Research Template  /  22 December 2026  /  Prepared for Mickell Als**

From one observation to a learning procedure. Companion to the JRT v3 design and implementation review.

A plate reading of 293 K at (10, 20) has neighbours at 291, 292 and 295 K. Page 12 derives its root mean square difference of $\sqrt{3}$ K.

## 02 Contents

**How to use this reference.** Page 3 puts the framework on one board. Each numbered section occupies one PDF page and carries a source label. Read the definitions in order or follow one worked example back to the concepts it uses.

| Chapter | Scope | Pages |
|---|---|---|
| [The framework on one board](#03-the-framework-on-one-board) | The questions that connect a dataset to an experiment. | 03 |
| [Data and representation](#04-what-exists-in-a-dataset) | Items, keys, views, dimensionality and lossless changes. | 04 - 09 |
| [Computation and structure](#10-quantities-and-operations) | Operators, tensors, dependency, symmetry and state. | 10 - 15 |
| [Probability and sampling](#16-measure-probability-and-random-variables) | Occurrences, measures, estimators and Langevin dynamics. | 16 - 19 |
| [Learning and evaluation](#20-describe-the-question-before-the-model) | Evidence, estimands, fitting and keyed answers. | 20 - 23 |
| [Eight worked cases](#24-linear-regression-by-two-routes) | All eight studies with their numerical checks. | 24 - 31 |
| [The JRT interface](#32-from-a-declaration-to-a-fitted-answer) | Configuration, training, ownership and continuation. | 32 - 34 |
| [Reference](#35-symbol-and-definition-index) | Symbol index, status of definitions and sources. | 35 - 36 |

### Quick links

- [07 · When a dimension becomes an attribute](#07-when-a-dimension-becomes-an-attribute)
- [09 · What must a representation preserve?](#09-what-must-a-representation-preserve)
- [14 · When do operators compose?](#14-when-do-operators-compose)
- [17 · A batch contains occurrences](#17-a-batch-contains-occurrences)
- [19 · From random draws to Langevin steps](#19-from-random-draws-to-langevin-steps)
- [21 · From an estimand to an objective](#21-from-an-estimand-to-an-objective)
- [28 · Known physics and an unknown field](#28-known-physics-and-an-unknown-field)
- [31 · Energy, likelihood and negative samples](#31-energy-likelihood-and-negative-samples)

**Status.** The frozen data model is the starting point. Earlier discussion models and explanatory derivations are identified separately from the proposed JRT specification. Example IDs refer to the design review. The notation makes repeated uses of the same letter explicit.

## 03 The framework on one board

**Overview  /  Synthesis**

**Start with the finest observation that still has a meaning.** Name its address, what value it records and the structure needed to interpret it. A learner may operate at a different granularity. Preserve the correspondence.

$$
x:\Omega\longrightarrow\mathcal V,\qquad
X_{ij}=x(i,a_j)\in\mathcal V_{a_j}.
$$

A cell answers a question about an item. A computation produces another quantity, often with a different set of items. When a forecast consumes 24 readings and emits one value, the output key changes.

### Seven questions for any study

| Question | Mathematical object | JRT expression |
|---|---|---|
| What exists? | $\mathcal D=(\mathcal C,\mathcal R,\mathcal K,\mathcal M)$ | Catalogue and data binding |
| What can be computed? | Quantities, operators, dependencies and state | Component contracts |
| What answer matters? | Request, evidence, estimand, constraints and population | `problem` |
| How will it be presented? | Mapping $r$ and its guarantees | `representation` |
| How is an answer learned? | $A=(M,C,\Pi)$ | `algorithm` |
| How is it judged? | Aligned answers, measure and metric | `evaluation` |
| What happens during a run? | $(y_t,s_{t+1})=F(x_t,s_t)$ | Preparation, execution and recovery |

### The simplest test of a change

If only storage changed, the same key should still return the same observation. If only model width changed, the same keys and units should still define the answers. If the population weights changed, even identical predictions can earn a different score.

**Reading convention.** Symbols are local to each definition. For example, $C$ denotes a cost in the algorithm tuple and a channel count in an image. The symbol index on page 35 disambiguates recurring letters.

*Related material · Review F01-F04 and P1.01-P1.06*

## 04 What exists in a dataset?

**Data and representation  /  Frozen foundation**

A **declaration** describes what is admissible. An **instance** supplies actual items, links and observations. A schema can require unique keys before a file is opened. Checking that the file satisfies the requirement needs evidence from the instance.

$$
\mathcal D=(\mathcal C,\mathcal R,\mathcal K,\mathcal M).
$$

| Component | Definition | One plate scan |
|---|---|---|
| $\mathcal C$ · Collections | Distinguishable elements, including admissible value domains. | Positions, readings and temperatures. |
| $\mathcal R$ · Relations | Associations within or across collections. A property can be a relation. | A reading has coordinates and a temperature. |
| $\mathcal K$ · Constraints | Conditions for a valid instance. | Each coordinate pair occurs at most once in this scan. |
| $\mathcal M$ · Semantics | Meaning, units, conventions and frames of reference. | East and north in metres from one origin, temperature in kelvin. |

### A complete address selects one outcome

$$
\Omega\subseteq D_1\times\cdots\times D_k,\qquad x:\Omega\to\mathcal V.
$$

A **dimension** is a collection playing the role of an indexing axis. An **index** addresses an element. A **coordinate** locates it in a reference domain. The same number may serve both roles. The admissible values of one index may depend on another.

The **observation domain** $\Omega$ contains the addresses represented in the instance. The **value space** $\mathcal V$ specifies admissible outcomes. An outcome may itself be a scalar, category, vector, record, tensor or collection.

**Example.** For one scan, $x(10,20)=293$ K. If the plate is scanned twice, add the scan identity to the address or preserve both results within a collection-valued outcome.

*Related material · General data model v0.1, section 1 and review F01*

## 05 Items, attributes and keys

**Data and representation  /  Frozen foundation**

**What does one row represent?** Let $\mathcal I$ be the chosen item set, $\mathcal A$ the set of attributes, and $\mathcal V_a$ the value space of attribute $a$. In a complete item-attribute view,

$$
\begin{aligned}
x &: \mathcal I\times\mathcal A\to\bigcup_{a\in\mathcal A}\mathcal V_a,
& x(i,a)&=a(i)\in\mathcal V_a,\\
x_{\mathrm{row}} &: \mathcal I\to\prod_{a\in\mathcal A}\mathcal V_a,
& i&\mapsto (a(i))_{a\in\mathcal A}.
\end{aligned}
$$

With $m=\lvert\mathcal I\rvert$ rows and $n=\lvert\mathcal A\rvert$ real-valued columns, $X\in\mathbb R^{m\times n}$. A heterogeneous table uses the product above. An implicit row label adds no measurement column. Count each explicit key column once.

### Value and identity answer different questions

A **key** $\kappa:\mathcal I\to K$ is injective within its declared scope. Thus $\kappa(i)=\kappa(j)$ implies $i=j$. Two different items can exhibit exactly the same measured values. A row position is stable only when the ordering convention is stable.

| Situation | Meaning | Representation |
|---|---|---|
| No sample | Address absent. | No record for that key. |
| Missing result | An existing record has no usable value. | A declared null or validity mask. |
| Recorded zero | The observation is valid. | Value zero with valid status. |
| Repeated tests | Patient and time do not identify a test. | Add a test or occurrence ID. |

The available values can be modelled by restricting the observation function to valid cells, or by extending each value space with a missing marker. Infinity is safe only when reserved and decoded unambiguously.

**Multiplicity.** At a given time there may be zero, one or several tests. An observed maximum becomes a general bound only if the declaration imposes it.

*Related material · General data model v0.1, sections 1-2 and review F02-F03*

## 06 Five views of a collection

**Data and representation  /  Synthesis**

The early shorthand $(\mathcal I,\mathcal A,x,\mathcal S)$ describes one collection. The structure $\mathcal S$ records organisation on the items, the attributes or both. The full data model can hold several linked collections.

| Native or chosen view | One row | Columns and required structure |
|---|---|---|
| Table | Entity $i$ | Typed features $a_j(i)$ and any declared keys or order. |
| Set | Element $s_i$ | Properties of $s_i$. Row order is arbitrary. Preserve IDs for equal-looking elements. |
| Grid | Coordinate $(h,w)$ | Channels $x(h,w,c)$, axis order, coordinate maps and grid conventions. |
| Graph | Vertex $v_i$ | Node features plus connectivity in target-labelled columns or a separate link table. |
| Sampled field | Position $p_i$ | Components $f_k(p_i)$, position, reference frame and units. |

### A field can be sampled on a grid

$$
f:U\subseteq\mathbb R^d\to\mathbb R^F,\qquad
X_{ik}=f_k(p_i),\qquad p_i\in U.
$$

A grid specifies an indexing arrangement. A field supplies a value at each position in its domain. A regular grid and an irregular set of stations can both sample the same field. A finite list of samples usually leaves many possible functions between them.

### The scope of the table hypothesis

A finite recorded dataset can be expressed using one or more tables when keys, relationships, order, semantics and multiplicity travel with the values. A nested list can become a second table keyed by parent and occurrence. This says nothing about which physical storage is most efficient.

**A useful limit.** A single row of six features can be reshaped into a two-by-three array. The shape alone supplies no evidence that adjacent features should interact.

*Related material · Review F02-F04 and the original item-attribute question*

## 07 When a dimension becomes an attribute

**Data and representation  /  Derived example**

An RGB image has a single address space with three axes. What counts as a feature depends on which axes you assign to a row. Here $[n]=\{1,\ldots,n\}$ and $C=3$.

$$
x:[H]\times[W]\times[C]\to\mathbb R.
$$

| One item | Row identity | Rows | Measured columns |
|---|---|---|---|
| Whole image | Image ID | $1$ | $HWC$ position and channel combinations |
| One position | $(h,w)$ | $HW$ | $C$ channels |
| Channel plane | $c$ | $C$ | $HW$ positions |
| Scalar observation | $(h,w,c)$ | $HWC$ | One intensity |

In the pixel view, **the feature count is $F=C$**. Each position uses the same channel definitions. A feature identity in the whole-image view includes its position, so there are $HW$ disjoint blocks of $C$ measured columns.

### A lossless reindexing

$$
\mathbb R^{H\times W\times C}
\longleftrightarrow \mathbb R^{HW\times C}
\longleftrightarrow \mathbb R^{HWC}.
$$

For a row-major convention with channel varying fastest, let $r$ be the pixel row in the table and $j$ the scalar address in the vector.

$$
\begin{aligned}
r&=(h-1)W+w, & j&=(r-1)C+c,\\
X_{r,c}&=x(h,w,c), & v_j&=X_{r,c}.
\end{aligned}
$$

Integer quotient and remainder recover the original indices. For example, $h=1+\lfloor(r-1)/W\rfloor$ and $w=1+((r-1)\bmod W)$. Retain the sizes, indexing convention and channel labels.

**Slice or reshape?** Selecting only the first height index leaves $1\times W\times C$ and discards the other rows from that result. A reshape of all entries preserves their count. A reversible permutation can change storage order while preserving the original labels.

A sequence such as red, green, blue records a convention. It does not imply a distance metric along the channel axis.

*Related material · Review F02, F04 and CLS-03*

## 08 Links, adjacency and aggregation

**Data and representation  /  Synthesis**

A relation can connect different collections. For $R\subseteq U\times V$, the targets of $u$ are $R(u)=\{v:(u,v)\in R\}$. Cardinality constrains $\lvert R(u)\rvert$. Exactly one target gives a function. At most one gives a partial function.

### Preserve an event before counting it

| Event ID | Source | Destination |
|---|---|---|
| s1 | A | B |
| s2 | A | B |
| s3 | A | C |

The two A-to-B events are different items. Define $C_{ij}$ as the number of events from $i$ to $j$, and $A_{ij}=\mathbf 1\{C_{ij}>0\}$. For this directed illustration the first rows, in order A, B, C, are

$$
C_{\mathrm A,:}=(0,2,1),\qquad A_{\mathrm A,:}=(0,1,1).
$$

The counts give three outgoing events and the binary row gives two distinct destinations. Neither aggregate recovers the event IDs. Preserve the event table whenever individual links matter.

### A node table can carry its own connectivity

For a simple undirected loop-free graph on $N$ vertices with $F$ numerical features, keep a fixed vertex-to-column map. Then

$$
T=[X\mid A]\in\mathbb R^{N\times(F+N)},\qquad
d_i=\sum_{j=1}^{N} A_{ij}.
$$

The degree is a derived column. Equal degrees can describe different neighbours. A tree is a connected acyclic undirected graph. An arbitrary table needs an edge relation or an explicit construction rule before it has graph semantics.

**JRT convention.** The first graph contract defaults to undirected. Declare direction for a directed example. Store endpoint roles even when the graph treats a link symmetrically.

*Related material · Review F04, KEY-01 and KEY-02*

## 09 What must a representation preserve?

**Data and representation  /  Discussion model**

A **binding** says how to retrieve observations from storage. A **view** assigns addresses and structural rules. A **representation** may also transform values, fit state, aggregate items or decompose them.

$$
\mathcal P_{\mathrm{view}}=(\Omega_P,\mathcal V_P,\phi,\mathcal S_P),
\qquad x_P(u)=x(\phi(u)).
$$

The address map points from a requested position back to the source. A bijection restores the original addresses. A general correspondence $\mathcal R_I\subseteq\mathcal I_s\times\mathcal I_d$ also allows many-to-one and one-to-many mappings.

### Three different guarantees

| Promise | Test | Example |
|---|---|---|
| Exact recovery | $d(r(x))=x$ on the declared domain. | Reversible reshape with labels. |
| Approximate recovery | $\delta(d(r(x)),x)\leq\varepsilon$ in a declared metric. | Quantised measurements. |
| Sufficient for a question | $q=g\circ r$ for some $g$. | A degree vector answers a degree query but loses adjacency. |

The discussion contract can be written $\mathcal R_{\mathrm{rep}}=(\mathcal X,\mathcal Z,r,d,\mathcal R_I,\mathcal G)$. It names source and destination spaces, encoder, decoder where available, identity correspondence and guarantees. For the full dataset a transformation $T$ is lossless if some reconstruction $R$ satisfies $R(T(\mathcal D))=\mathcal D$, including keys, relations and meanings.

### Learned structure

A feature permutation $P$ can be learned on a training split. With $z=Px$ and $P$ a permutation matrix, $P^\top z=x$. Reversibility proves information preservation. The usefulness of the induced neighbourhood remains an empirical question.

A stateful mapping may use $(z,s')=r(x,s,\xi)$. Record fitted state and the scope of its fit. Carry layout identity so an already encoded input is transformed only once.

*Related material · Review F04, P1.05 and REG-03*

## 10 Quantities and operations

**Computation and structure  /  Discussion model**

An operator maps valid input instances to output instances. Write $\mathcal O_\theta:\mathcal D_X\to\mathcal D_Y$ and $Y=\mathcal O_\theta(X,\mathcal S)$ when we want to expose the structure it uses.

A **computational quantity** has an identity domain and a value space. A field can be indexed by position, a gradient by parameter identity and a metric by evaluation population. A scalar may have a one-element domain.

$$
q:\mathcal I_q\to\mathcal V_q,\qquad
\mathcal C_{\mathrm{comp}}=(\mathcal Q,\mathcal O,\mathcal R,\mathcal T).
$$

Here $\mathcal Q$ contains quantities, $\mathcal O$ contains operations, $\mathcal R$ records dependencies and argument roles, and $\mathcal T$ describes state transitions. The same input may participate twice in different roles.

### A vocabulary for decomposing a computation

| Operation | What changes? | Example |
|---|---|---|
| Selection | Restrict eligible addresses. | Choose observations published by the issue time. |
| Alignment | Establish which items correspond. | Match a forecast with its reference by key. |
| Transformation | Compute a new value from a value. | Convert a temperature or apply an activation. |
| Interaction | Compute a quantity on related items. | Form a squared difference on each edge. |
| Aggregation | Reduce a group to a summary. | Average incident differences at each node. |
| Composition | Feed one result into another operation. | Take the square root of the mean. |
| State evolution | Carry information into a later operation. | Advance a hidden state or a sampler. |

This is a way to analyse an operation. It makes no claim that the list is minimal or that every implementation needs seven classes.

**Distinguish the graphs.** A graph in the data relates items such as stations. A computation graph links operations to the quantities they read and produce. An NNX object graph can record which live variables are shared. Their nodes answer different questions.

*Related material · General computation model and review R02*

## 11 Tensor operations as index maps

**Computation and structure  /  Discussion model**

A tensor is an indexed family of values. A dimension name says what an axis indexes. A size says how many positions it contains. Before combining two axes, check **cardinality**, **identity** and **semantics** separately.

### Equal shapes can conceal a wrong answer

Suppose predicted temperatures for A and B are $(280,290)$ K. References in order B, A are $(291,281)$ K. Comparing by position gives absolute errors 11 and 9. Align by station and both errors are 1.

| Operation | Index interpretation |
|---|---|
| Permute | Reorder axes or labels and keep the inverse map. |
| Factor or merge | Replace one axis by a product of axes using a bijection, or invert it. |
| Select or gather | Read only the addresses named by a map. A source may appear repeatedly. |
| Expand or broadcast | Add a singleton axis or reuse a value across an axis on which it does not depend. |
| Align | Associate indices by declared correspondence before combining values. |
| Reduce | Eliminate an axis with an operation such as sum, mean or maximum. |
| Contract | Combine operands along matching labels and sum over the contracted axes. |

### Matrix multiplication in two conceptual steps

For $X:A\times B\to\mathbb R$ and $W:B\times C\to\mathbb R$, align on $B$. The conceptual intermediate has axes $A,B,C$.

$$
Z(a,b,c)=X(a,b)W(b,c),\qquad
Y(a,c)=\sum_{b\in B}Z(a,b,c).
$$

An implementation can fuse these operations. The intermediate need never be stored. An equally long axis in a different unit, vocabulary or item order requires explicit conversion or alignment first.

*Related material · Dimension alignment and review P2.04*

## 12 From structure to a local operator

**Computation and structure  /  Discussion model**

A dependency relation specifies which input addresses an output may consult. This relation may come from recorded links, a deterministic construction, a chosen stencil or a learned selection.

$$
R_{\mathcal O}\subseteq\Omega_Y\times\Omega_X,\qquad
\mathcal N(i)=\{j:(i,j)\in R_{\mathcal O}\}.
$$

A widely useful form combines an interaction $\psi$, an aggregation $\rho$ and an output transformation $\phi$. A query feature $q_i$ is optional. The pair may have its own features $r_{ij}$.

$$
m_{ij}=\psi_\theta(q_i,x_j,r_{ij}),\qquad
y_i=\phi_\theta\!(q_i,\rho_{j\in\mathcal N(i)}m_{ij}).
$$

**Working hypothesis.** Structure suggests which interactions, parameter sharing and symmetries are appropriate. The choice still belongs to the scientific question.

| Structure | What can determine participation? |
|---|---|
| Set | All members, with symmetric reduction when order is irrelevant. |
| Sequence | Earlier positions, an ordered window or a recurrent state. |
| Grid | Relative offsets, boundary convention and stride. |
| Graph | Incident edges, types, weights or direction. |
| Point cloud or field | Coordinates, neighbourhood radius, geometric distance or a differential operator on a declared domain. |

### The plate calculation

At $(10,20)$ the centre is 293 K. The three axial neighbours are 291, 292 and 295 K. With equal neighbour weights the local variation is

$$
\sqrt{\frac{(293-291)^2+(293-292)^2+(293-295)^2}{3}}=\sqrt{3}\ \mathrm K.
$$

The horizontal spacing is 10 m and the vertical spacing is 20 m. Equal weights define a difference magnitude in kelvin. A spatial derivative would need distance as well.

*Related material · Geometric hypothesis, plate example and review R02*

## 13 Invariance and equivariance

**Computation and structure  /  Discussion model**

A symmetry is a transformation compatible with the structures relevant to a task. Let a group element $g$ act through $\rho_X(g)$ on inputs and $\rho_Y(g)$ on outputs. **Equivariance** means that transforming the input and computing gives the correspondingly transformed result.

$$
f(\rho_X(g)x)=\rho_Y(g)f(x).
$$

**Invariance** is the special case where the output action is the identity, $f(\rho_X(g)x)=f(x)$. A score for a whole set can be invariant to reordering. A prediction per member should follow the reordered keys.

### Why node order can be arbitrary

Let $P$ be a permutation matrix, $A$ an adjacency matrix and $X$ a matrix of node features. A simple sum over neighbours is $Y=AX$. Reindex both ends of each edge.

$$
\begin{aligned}
X'&=PX, & A'&=PAP^\top,\\
Y'&=A'X'=PAP^\top PX=PAX=PY.
\end{aligned}
$$

The equality uses $P^\top P=I$. A symmetric readout such as the sum of all node outputs is invariant. Holding $A$ fixed while changing $X$ can instead attach a station's features to a different station.

### Relabelling and physical symmetry

Storage reordering changes addresses in memory. A rotation of a physical scene can change the meaning of a vector or its orientation relative to a boundary. State which transformation acts and how outputs should respond. Finite padding, uneven spacing and fixed boundary conditions can break proposed symmetries.

**A practical test.** Permute data, keys, edges and masks together. Undo the permutation on outputs and compare by key. Deliberately mismatch one key as a negative control. A successful permutation check alone cannot verify the direction of an edge.

*Related material · Geometric hypothesis, FC-03 and reading [1]*

## 14 When do operators compose?

**Computation and structure  /  Discussion model**

An operator computes results on instances. Its declaration transformation describes expected outputs from known input metadata. The latter can often run before observations are available.

$$
\mathcal O=(\mathcal P,\mathcal F,\mathcal Q,\mathcal T),
\qquad \widehat{\mathcal O}=\mathcal T:\Sigma_X\to\Sigma_Y.
$$

| Symbol | Role |
|---|---|
| $\mathcal P$ | Preconditions for admissible inputs, such as a complete two-axis grid or a nonzero denominator. |
| $\mathcal F$ | Computational function, yielding $Y=\mathcal F_\theta(X)$ on the valid domain. |
| $\mathcal Q$ | Guaranteed properties of the output, possibly relative to the input. |
| $\mathcal T$ | Rule for deriving output axes, keys, value domains, units and other guarantees from input declarations. |

### Three outcomes for a proposed composition

After matching argument roles, an output of $A$ may feed an input of $B$ whenever the guarantee suffices for the next requirement. For an output-only condition,

$$
\mathcal Q_A(y)\Longrightarrow\mathcal P_B(y).
$$

**Guaranteed.** Mean squared variation is nonnegative, which suffices for the real square root. Its unit changes from squared kelvin to kelvin.

**Conditional.** Nonnegativity permits zero. The reciprocal needs a check at each position. A constant plate provides a counterexample to unconditional safety.

**Incompatible.** Averaging over the north axis first leaves a one-dimensional profile. The prescribed two-axis neighbourhood operation cannot use it.

If the available facts cannot prove a requirement, keep it as a deferred obligation unless they establish a contradiction. Metadata cannot verify that an implementation faithfully computes the stated formula. Use an independent numerical example too.

*Related material · Operator contracts and review P2.04, P2.09*

## 15 Traversal, state and memory

**Computation and structure  /  Discussion model**

A state carries past information needed for future behaviour. With the same future inputs, controls and randomness, histories represented by the same sufficient state should lead to the same future outputs.

$$
\mathcal O_{\mathrm{state}}=(\mathcal X,\mathcal H,\mathcal Y,f,g,h_0),
\quad h_t=f(h_{t-1},x_t),\quad y_t=g(h_t,x_t).
$$

Here $\mathcal X,\mathcal H,\mathcal Y$ are the input, state and output spaces. A traversal $\tau:\mathcal E\to\Omega$ selects inputs $x_t=x(\tau(t))$. The evolution index might count physical times, scan positions, solver iterations or training updates. Those four clocks need not coincide.

### The same linear computation in three forms

Take a linear time-invariant recurrence with fixed matrices and zero initial state.

$$
h_t=Ah_{t-1}+Bx_t,\qquad y_t=Ch_t+Dx_t.
$$

Unroll the recursion. Each earlier input contributes through a power of $A$.

$$
h_t=\sum_{j=1}^{t} A^{t-j}B x_j,\qquad
y_t=Dx_t+\sum_{j=1}^{t}CA^{t-j}Bx_j.
$$

This gives a recurrence, a lower triangular block matrix on a stacked sequence, or a causal convolution with a lag-dependent kernel. The zero-lag coefficient is $CB+D$. For scalar inputs and outputs the stacked map has lower triangular Toeplitz form, meaning all entries on the same diagonal agree. A nonzero initial state adds $CA^th_0$ to the output.

### What selectivity changes

If transition or readout coefficients depend on the current input, contributions generally depend on the actual intervening sequence. A single fixed convolution kernel no longer describes them. This is the link to selective state space models such as Mamba.

**Keep the scopes distinct.** A sequence state may reset between examples. Optimiser moments may persist for the entire fit. Checkpointing follows the declared lifetime of each state.

*Related material · General state model, review P1.06 and reading [2]*

## 16 Measure, probability and random variables

**Probability and sampling  /  Discussion model**

Use $\Omega$ for positions where a quantity is defined and $\Xi$ for the outcomes of a random experiment. Keeping these distinct makes it possible to say precisely what has been sampled.

### From size to probability

On a measurable space $(\Omega,\mathcal F)$, a **measure** $\mu$ assigns a nonnegative, possibly infinite size to measurable sets. It gives zero to the empty set and is countably additive over disjoint sets. Counts, length, area and volume are examples.

$$
0<\mu(\Omega)<\infty
\quad\Longrightarrow\quad
P(A)=\frac{\mu(A)}{\mu(\Omega)}.
$$

A probability measure has total mass one. Normalising counts makes each item equally likely. Normalising area makes equally large regions equally likely. These choices can differ on a nonuniform grid.

### From a random variable to a distribution

Let $(\Xi,\mathcal F_\Xi,\mathbb P)$ be a probability space. A **random variable** $X:\Xi\to\mathcal V$ is a measurable map. Its **law** is the probability it induces on its value space. A **realisation** is one value $x=X(\xi)$.

$$
P_X=X_\#\mathbb P,\qquad
P_X(B)=\mathbb P\{\xi:X(\xi)\in B\}.
$$

For discrete outcomes the mass at $v$ is $P_X(\{v\})$. When a density $p$ exists relative to a reference measure $\nu$, it satisfies $P_X(B)=\int_B p(v)\,d\nu(v)$. A density value alone is not the probability of a point.

**Expectation.** For an integrable function $h$, the average under the target law is

$$
\mathbb E[h(X)]=\int_{\mathcal V} h(v)\,dP_X(v).
$$

An empirical mean calculated on a particular batch is one estimate of this quantity under suitable sampling assumptions.

*Related material · Sampling discussion and review P2.02*

## 17 A batch contains occurrences

**Probability and sampling  /  Discussion model**

Take a recorded quantity $x:\mathcal I\to\mathcal V$. For a batch of size $B$, let $\mathcal B=[B]$ index sample occurrences. A realised selection is a map back to the source.

$$
s:\mathcal B\to\mathcal I,\qquad x'=x\circ s,\qquad x'_b=x(s(b)).
$$

| Occurrence $b$ | Source $s(b)$ | Value $x'_b$ |
|---|---|---|
| 1 | House A | 3 |
| 2 | House C | 7 |
| 3 | House A | 3 |

House A occurs twice. Its source identity is unchanged. The first and third occurrences must remain distinct if both contribute to the estimate. The batch mean is $13/3$. Deduplicating gives $5$ and changes the computation.

**With replacement**, repeats are permitted. **Without replacement**, the map is injective. A full permutation visits every source item exactly once. A random selection takes the form

$$
S:\Xi\times\mathcal B\to\mathcal I,\qquad
Y(\xi,b)=x(S(\xi,b)).
$$

### What an agnostic loader can reuse

The **dataset** exposes identities, fields and access. The **sampler** selects addresses or occurrences. The **batcher** groups them. The **loader** retrieves the required records. **Collation** arranges them into a layout with masks and alignment metadata. An **estimator** converts the observations into an estimate of something named.

These roles can share an implementation. Keeping the roles explicit makes it possible to replace the storage backend while preserving the sampling law and the intended result.

**Padding.** A padded position has zero weight and no valid source identity. A valid zero-valued observation can carry full weight.

*Related material · Sampling map, KEY-03, KEY-04 and review P2.04*

## 18 What are we sampling, and why?

**Probability and sampling  /  Discussion model**

A useful sampling description is $\mathcal S_{\mathrm{samp}}=(\Omega,\mu,P,Q,\mathcal A)$. It identifies the domain, reference measure, target probability law, proposal or sampling law and procedure. A Markov chain may instead need an initial law and a transition kernel to describe its joint draws.

| Role | What is drawn? | Why? |
|---|---|---|
| Data sampling | Existing keys or occurrences. | Approximate a sum over eligible evidence. |
| Domain sampling | Coordinates, perhaps absent from the file. | Approximate an integral such as a physics residual. |
| Model sampling | Generated values or latent states. | Estimate a model expectation or return generated answers. |

An evaluation can use a separate stream and sampler for any applicable role. Drawing 256 collocation points never creates 256 new measured temperatures.

### A target law and a draw law can differ

If $Z_b$ are independent draws from $P$, an integrable $h$ has the usual sample-mean estimator. If they are drawn from $Q$ instead and $P$ is absolutely continuous with respect to $Q$, the importance-weighted version is

$$
\widehat I_B=\frac{1}{B}\sum_{b=1}^{B}h(Z_b)w(Z_b),
\qquad w=\frac{dP}{dQ}.
$$

For densities relative to the same reference, $w=p/q$ on the proposal support. This formula assumes the target is normalised and the weight is known. Missing target support cannot be repaired by weighting.

**Two items.** Values are 0 and 10. Equal target weights give 5. Drawing them with probabilities 0.9 and 0.1 gives an unweighted expectation of 1. Weighting the second value by $0.5/0.1=5$ restores an expectation of 5.

A finite estimate can still have substantial variance. State the law, dependence and reduction before interpreting a batch average.

*Related material · Review P2.02, P2.06 and examples E05-E08*

## 19 From random draws to Langevin steps

**Probability and sampling  /  Derived example**

A **Markov kernel** $K(z,B)$ is the probability of entering a measurable set $B$ given the current state $z$. For each state it defines a probability law. For each set it is measurable in the state.

$$
Z_{k+1}\mid Z_k=z\sim K(z,\cdot),\qquad
(PK)(B)=\int K(z,B)\,dP(z).
$$

A law with $PK=P$ is stationary. This equation alone does not say a short chain starting elsewhere has reached that law. Successive draws may be strongly dependent.

### One explicit convention

For a smooth energy $E_\theta$ and a target density proportional to $\exp(-E_\theta)$ on Euclidean space, a common unadjusted Langevin proposal is

$$
\widetilde z_{k+1}
=z_k-\eta\nabla_z E_\theta(z_k)+\sqrt{2\eta}\,\epsilon_k,
\qquad \epsilon_k\sim\mathcal N(0,I).
$$

Hold the energy parameters fixed during the proposal. The drift moves downhill in energy. Independent Gaussian noise makes exploration possible. This update moves a candidate **point**. Later, a parameter update changes the energy function itself.

**Convention to confirm.** The equation defines the meaning of $\eta$ on this page. Other conventions absorb factors into the step size. The JRT example specifies step sizes and reflection. Matching the underlying transition equation remains an implementation choice to document.

### Bounded support and approximation

On $[-2,2]^2$, a proposal $(2.25,-2.5)$ reflects to $(1.75,-1.5)$. A general implementation must handle repeated overshoots. Reflection enforces support. Finite step size, initialisation and a finite transition budget can all affect the sampled law.

Training retains its chain positions between updates. Evaluation uses fresh starts. A comparison of generated moments checks selected properties and cannot certify exact sampling.

*Related material · Review E08, EBM-03, EBM-04 and reading [3]*

## 20 Describe the question before the model

**Learning and evaluation  /  Discussion model**

The problem specifies which answers matter and what information may be used. This is the proposed mathematical form behind the corresponding configuration fields.

$$
\mathcal P_{\mathrm{problem}}=(\mathcal Q,\mathcal E,\mathcal F,\mathcal K,\mu).
$$

| Term | Definition | Six-hour forecast |
|---|---|---|
| $\mathcal Q$ · Requests | Quantities with an answer key and a value space. | Temperature by station, issue time and valid time. |
| $\mathcal E$ · Evidence | Information eligible for a given request and stage. | History published by issue time. |
| $\mathcal F$ · Estimand | The value or functional the answer should represent. | Conditional mean in kelvin. |
| $\mathcal K$ · Constraints | Requirements on admissible solutions or inputs. | Valid time is six hours after issue. |
| $\mu$ · Population | Which cases count and how much weight they receive. | Equal weight per eligible station. |

### Three types of key may coexist

For a requested quantity $q$, the scientific key may differ from the keys of its evidence or its generated samples. One way to write eligibility is

$$
q:\mathcal I_q\to\mathcal V_q,\qquad
e_{\mathrm{stage}}:\mathcal I_q\to 2^\Omega.
$$

The power set $2^\Omega$ permits a whole group of observations per request. Stage distinguishes fitting, inference and scoring. A reference may be permitted for training or evaluation while excluded from predictor inputs.

**Admissibility.** In a class $\mathcal H$ of candidate functions, hard constraints give $\mathcal H_{\mathrm{adm}}=\{f\in\mathcal H:\mathcal K(f)\}$. A soft penalty changes the ranking of solutions. A finite penalty need not enforce the hard condition exactly.

*Related material · Review P2.02, P2.04 and P2.08*

## 21 From an estimand to an objective

**Learning and evaluation  /  Discussion model**

An **estimand** is the quantity we want to know. A **model** is a family of candidate answers. A **loss** gives a mismatch for a case. A **cost** specifies how losses, other terms and penalties contribute to the objective. An **objective** is the resulting criterion as adjustable state varies.

$$
A=(M,C,\Pi),\qquad M=\{f_\theta:\theta\in\Theta\}.
$$

Here $M$ is the model, $C$ the cost specification and $\Pi$ the fitting procedure. A procedure may require several models, several costs or no iterative optimisation.

### Why squared error can target the mean

Let $m(x)=\mathbb E[Y\mid X=x]$ and assume a finite conditional second moment. For a candidate prediction $a$, expand the square about $m(x)$.

$$
\mathbb E[(Y-a)^2\mid X=x]
=\operatorname{Var}(Y\mid X=x)+(m(x)-a)^2.
$$

The cross term vanishes. The minimum over all real $a$ is attained at $m(x)$. A restricted model family, different weights or a finite fit can change what the fitted model achieves.

### Population risk and empirical risk

With loss $\ell$ and optional penalty $R$, one common form is

$$
\begin{aligned}
J(\theta)&=\mathbb E_{Z\sim P}[\ell(\theta,Z)]+\lambda R(\theta),\\
\widehat J_n(\theta)&=\frac1n\sum_{i=1}^n\ell(\theta,z_i)+\lambda R(\theta).
\end{aligned}
$$

The population distribution specifies the question. Training observations define an empirical approximation. A training minimum alone says little about future performance. Compare a fitted result on a separately declared population.

**Target transforms.** Affine standardisation preserves a mean after the inverse map. In general $\exp(\mathbb E[\log Y])$ differs from $\mathbb E[Y]$ for positive $Y$. A reversible transform of individual values can change the estimand.

*Related material · Review P1.05, P2.03 and P3.04*

## 22 Objective, estimator and procedure

**Learning and evaluation  /  Discussion model**

An objective can be evaluated, differentiated or queried in other ways. A procedure specifies which numerical quantity it needs next. For differentiable optimisation, it may require a gradient and never require the numerical value of the objective.

$$
Q=\mathcal F(J,\theta),\qquad
\widehat Q=\mathcal E(Q,\mathcal D,\xi,s).
$$

Here $\mathcal F$ is a numerical request, $\mathcal E$ the estimator, $\xi$ a supplied random input and $s$ persistent state. In a stateful implementation the estimator also returns updated state and diagnostics. These letters are local to this calculation.

| Role | Question it answers |
|---|---|
| Objective | Which criterion defines better parameter values? |
| Estimator | How can we obtain the requested quantity, with what assumptions, approximation and uncertainty? |
| Sampler | Which occurrences, coordinates or model draws will supply information? |
| Optimiser | How should the selected parameters and optimiser state change given an update input? |
| Procedure | In what order do we solve, estimate, update, select and stop? |

### Three ways to fit

**Direct.** Linear least squares can solve a finite design using QR. No sequence of optimiser steps is required.

**Differentiate a scalar.** A supervised loss or a physics residual may produce a differentiable scalar estimate. The numerical module differentiates it once with respect to selected parameters.

**Consume a gradient.** A persistent negative-phase estimator can return an estimated parameter gradient directly. Use it once. Differentiating a returned gradient again would request a different object.

In a simple gradient step, $\theta_{t+1}=\theta_t-\eta_t\widehat g_t$. Here $\eta_t$ is the learning rate and $\widehat g_t$ estimates $\nabla_\theta J(\theta_t)$.

An estimator contract records its target, required inputs, draw law, mutable state, output type, diagnostics and guarantees. A scalar surrogate with the right gradient can still have the wrong value for reporting a likelihood.

*Related material · Review P2.03, P2.06 and P3.07*

## 23 An answer is more than an array

**Learning and evaluation  /  Specification**

A named **answer** contains keys, values, validity, units and any layout or class labels. A **reference** supplies the quantity used for comparison. First align by request and key, then validate units and eligibility, then reduce.

### Masked, weighted reduction

Let $e_i=\widehat y_i-y_i$ on matched valid positions. With validity $m_i\in\{0,1\}$, nonnegative weights $w_i$ and positive eligible mass, accumulate the pair

$$
S=\sum_{i:m_i=1} w_i e_i^2,\qquad
W=\sum_{i:m_i=1} w_i,\qquad
\mathrm{RMSE}=\sqrt{S/W}.
$$

For MAE, use absolute errors in the numerator and omit the root. Merge disjoint batches by adding their numerators and denominators before finalising. Exclude invalid positions safely before arithmetic, since multiplying an invalid value by zero can still yield an invalid result.

**Example.** Errors $0,2,1000$ with validity true, true, false give two contributions. MAE is 1 and RMSE is $\sqrt{2}$. Replacing the padded value must leave both the result and any training gradient unchanged.

### The denominator defines the population

| Requested result | What counts once? |
|---|---|
| Price error | Each eligible house ID. |
| Forecast error | Either a valid forecast or a station after within-station reduction, as declared. |
| Inverse diffusivity | Each system, irrespective of the number of field positions evaluated. |
| Generated distribution | The two populations have separate counts. Generated IDs do not match observed IDs. |

With zero eligible mass, apply the declared error or exclusion policy. Report coverage and reasons. Keep model selection on validation data separate from final testing.

*Related material · Review P2.08, KEY-04, FC-04 and HEAT-06*

## 24 Linear regression by two routes

**Eight worked cases  /  Worked case**

The full housing declaration uses area, bedrooms and age. The numerical check isolates one feature, a free intercept and a fixed split. Fit $(0,3),(1,5),(2,7)$ and predict at $x=4$.

$$
f(x)=b+wx,\qquad
J_\lambda(b,w)=\frac13\sum_{i=1}^{3}(b+wx_i-y_i)^2+\lambda w^2.
$$

### A direct solution

The free intercept gives $b=\bar y-w\bar x=5-w$. Centring yields a cross-product sum of 4 and a squared-feature sum of 2. The mean-loss convention matters.

$$
w=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}
        {\sum_i(x_i-\bar x)^2+3\lambda}
=\frac{4}{2+3\lambda}.
$$

| Fit | Intercept | Slope | Prediction at 4 | Objective |
|---|---|---|---|---|
| Ordinary, $\lambda=0$ | 3 | 2 | 11 | 0 |
| Ridge, $\lambda=2/3$ | 4 | 1 | 8 | $4/3$ |

For a full-rank design $X=QR$ with orthonormal columns in $Q$, ordinary least squares solves $R\widehat\theta=Q^\top y$. For ridge, append a row with slope entry $\sqrt{3\lambda}$, intercept entry zero and target zero before factorisation.

### An iterative solution

Start from $(b,w)=(0,0)$. Take 1,000 full-batch gradient steps of size 0.1 with no momentum on the same criterion. The direct and iterative tolerances are $10^{-10}$ and $10^{-4}$ respectively for this controlled comparison.

**Leakage test.** Change the held-out reference from 11 to 1,100. Predictions and training statistics should stay fixed. The evaluation error should change.

*Related material · E01 · housing\_linear · LIN-01 to LIN-04 · RUN-01*

## 25 A fitted price in the right units

**Eight worked cases  /  Worked case**

One house is one item. Its prediction key is `house_id`. The question asks for a mean price in CAD. The neural network receives a feature vector and produces one value in standardised target space.

### Four raw inputs can become six features

The input pipeline standardises area and age, retains bedrooms and represents location by three training-vocabulary indicators in the small test. Preserve the feature order and category labels. The configured unseen-category policy is an error.

$$
z= r_{\mathrm{in}}(x),\qquad
h_{\ell+1}=\sigma(W_\ell h_\ell+b_\ell),\qquad h_0=z.
$$

In the supplied example two hidden layers of width 128 use GELU. A final scalar head supplies $\widehat t$. The activation and the linear maps belong to the model. Vocabulary and scaling statistics belong to its fitted input and target mappings.

### Decode exactly once

Fit the target transform on training prices CAD 350,000 and 450,000. Population standard deviation divides by the training count. Hence $m=400{,}000$ and $s=50{,}000$.

$$
t=\frac{y-m}{s},\qquad
\widehat y=m+s\widehat t
=400{,}000+50{,}000(0.5)=425{,}000.
$$

The absolute error against CAD 450,000 is CAD 25,000. Select by validation RMSE in CAD. Report the held-out scores only after selecting the fitted state.

**A controlled swap.** Change both hidden widths to 64, leave the evidence, partitions, transforms, budget and metric definitions fixed, and compare again. The weights and predictions may differ. The answer key and unit should not.

A serving artifact must accept raw rows after the reader has closed. An already encoded batch needs a matching layout identity so preprocessing is not applied twice.

*Related material · E02 · housing\_mlp · REG-01 to REG-03 · RUN-02*

## 26 From logits to class probabilities

**Eight worked cases  /  Worked case**

There are two useful item granularities. A digit is the item that receives a class distribution. A pixel is the item that carries an intensity at a position. A declared index map connects the 784 measurements of each digit to its $28\times28$ grid.

### The output axis carries identities

A classifier emits logits $z_k$ in a stated class order. The decoder supplies probabilities. For observed class $y$, the cross-entropy loss for a one-hot target is

$$
p_k=\frac{\exp z_k}{\sum_j\exp z_j},\qquad
\ell(z,y)=-\log p_y=\log\sum_j\exp z_j-z_y.
$$

Feed original logits to the loss that expects logits. For stable evaluation subtract the maximum logit before exponentiating. Subtracting the same constant from every logit cancels in the ratio.

### A check with an exact answer

Set $z_7=\log 9$ and each of the nine other logits to zero. Given class 7, the denominator is $9+9=18$.

| Reported quantity | Expected value |
|---|---|
| Probability for digit 7 | $9/18=1/2$ |
| Each other class | $1/18$ |
| Predicted label and accuracy | 7 and 1 |
| Negative log likelihood | $\log 2$ |

Reorder the logits and their vocabulary together. The named probabilities must stay fixed. A nine-output model cannot satisfy a ten-class request. A vector of 784 intensities without position identities cannot by itself justify a particular grid.

**A different task.** Generating an image requires a distribution over images. The classifier above estimates a distribution over labels given an observed image. The same dataset can support both questions.

*Related material · E03 · digit\_probabilities · CLS-01 to CLS-03 · RUN-03*

## 27 Forecasting on a station graph

**Eight worked cases  /  Worked case**

The answer key is (station, issue time, valid time). For a 09:05 issue and six-hour horizon the target time is 15:05. A historical measurement can have several revisions. Eligibility uses both its valid time and its publication time.

$$
j^*=\underset{j:\,p_j\leq t_{\mathrm{issue}}}{\arg\max}\ p_j
$$

Here $p_j$ is the publication time of revision $j$. This selection is per station and measurement time within the permitted history. Resolve ties or ambiguity by a declared rule. If the 08:00 measurement was published as 284 K at 09:00 and 290 K at 09:15, the 09:05 prediction may see only 284 K.

### The graph is a representation choice

Construct four nearest other stations by great-circle distance, breaking ties by station ID. With A to F on the equator at longitudes $0,1,2,4,6,8$ degrees, the selected neighbours of D are A, B, C and E. A wins the final tie with F.

The direction of message flow must be clear to the implementation. **Review proposal.** Send information from those four neighbours into D. A directed flag alone leaves that convention open. A table-to-graph comparison must retain the same eligible evidence if it aims to isolate representation.

### Two valid answers to different questions

Let $n_s$ be the number of eligible errors at station $s$ and $S$ the station count. Assume all counts are positive.

$$
\begin{aligned}
\mathrm{RMSE}_{\mathrm{station}}&=\sqrt{\frac{1}{S}\sum_s\frac{1}{n_s}\sum_i e_{si}^2},\\
\mathrm{RMSE}_{\mathrm{observation}}&=\sqrt{\frac{\sum_{s,i}e_{si}^2}{\sum_s n_s}}.
\end{aligned}
$$

For 100 zero errors at A and one error of 10 at B, the results are $\sqrt{50}$ and $\sqrt{100/101}$. The study trains per observation and evaluates per station.

*Related material · E04 · station\_forecast · FC-01 to FC-05 · RUN-04*

## 28 Known physics and an unknown field

**Eight worked cases  /  Worked case**

The field $u_\theta(x,t)$ is unknown. The diffusivity $\alpha=0.1$ is supplied. On a dimensionless unit square the heat equation and its initial and boundary conditions are

$$
\begin{aligned}
r_\theta(x,t)&=\partial_t u_\theta-\alpha\,\partial_{xx}u_\theta=0,\\
u(x,0)&=\sin(\pi x),\qquad u(0,t)=u(1,t)=0.
\end{aligned}
$$

### A reference solution independent of training

The analytic field $u(x,t)=\sin(\pi x)\exp(-0.1\pi^2t)$ has $\partial_t u=-0.1\pi^2u$ and $\partial_{xx}u=-\pi^2u$. These expressions cancel in the residual.

| At $x=t=0.5$ | Approximate value |
|---|---|
| Field | $0.61049803$ |
| Time derivative | $-0.60253740$ |
| Second spatial derivative | $-6.02537400$ |
| Residual for the true coefficient | $0$ analytically |

### Two kinds of differentiation

Draw 32 initial and 32 boundary records from available evidence. Generate 256 interior coordinates separately each step. Average the squared initial mismatch, boundary mismatch and interior residual within their respective groups. With unit term weights their three means sum to the cost.

First differentiate the field with respect to its coordinates to evaluate the residual. Then differentiate the resulting scalar cost with respect to the adjustable network parameters. The sampled coordinates receive no optimiser state.

The biased $2\to64\to64\to1$ field network has $(2+1)64+(64+1)64+(64+1)1=4{,}417$ parameters. Testing the analytic derivatives checks the calculation. Accuracy of a trained field needs its own evaluation.

*Related material · E05 · forward\_heat · HEAT-01, HEAT-02, HEAT-05 · RUN-05*

## 29 One field, one unknown coefficient

**Eight worked cases  /  Worked case**

In the inverse problem the diffusivity becomes adjustable. Set $\alpha=\exp(a)$ so every finite real $a$ represents a positive coefficient in exact arithmetic. The controlled single-system model now has 4,418 adjustable values.

### Two requests, two denominators

| Quantity | Key | For three points in one system |
|---|---|---|
| Temperature | (system, position, time) | Three answers |
| Diffusivity | (system) | One answer |

A coefficient estimate of 0.2 against a reference of 0.1 gives absolute error 0.1 once. Repeating it beside each point for display must not increase its evaluation weight.

### Which gradient should move the coefficient?

Hold the analytic field from page 28 fixed. Vary only $a$ in the trial residual. This isolates one derivative path.

$$
r(a)=u_t-\exp(a)u_{xx},\qquad
\frac{\partial r^2}{\partial a}=2r(a)(-\exp(a)u_{xx}).
$$

At the controlled point with trial $\alpha=0.2$, the residual is about 0.60253740 and the derivative about 1.45220527. A small gradient descent step reduces $a$ and therefore $\alpha$.

### Why additional observations matter

For any positive $\alpha$, the family $\sin(\pi x)\exp(-\alpha\pi^2t)$ shares the same initial profile and zero boundaries. Those data alone leave the coefficient ambiguous. Positive-time interior measurements can distinguish members of this family.

The example uses 16 initial, 16 boundary and 32 interior **observations**, plus 256 **generated coordinates**. Four groups with constant residuals 1, 2, 3 and 4 produce four separate mean squares summing to 30. Doubling the generated count at the same residual leaves 30 unchanged.

*Related material · E06 · inverse\_heat · HEAT-03 to HEAT-06 · RUN-06*

## 30 Alternating adversarial updates

**Eight worked cases  /  Worked case**

The requested item is a generated digit, keyed by draw ID. The generator $G_\theta$ maps latent noise $z$ to a synthetic image. The discriminator returns a logit $d_\phi(x)$. These are distinct model roles with separate adjustable state and costs.

### A consistent sign convention

With $s(v)=\log(1+\exp v)$, a logistic discriminator and a non-saturating generator can minimise

$$
\begin{aligned}
J_D &=\mathbb E_x[s(-d_\phi(x))]+\mathbb E_z[s(d_\phi(G_\theta(z)))],\\
J_G &=\mathbb E_z[s(-d_\phi(G_\theta(z)))].
\end{aligned}
$$

For a discriminator update, change only $\phi$. For a generator update, hold $\phi$ fixed while allowing the derivative to pass through the discriminator input to the generator.

**Scalar check.** If the generator output is $g$ and the logit is $2g$, the loss $\log(1+\exp(-2g))$ has derivative $-2/(1+\exp(2g))$. At $g=0$ this gives $-1$. Detaching the generated input on the generator step would erase that path.

### Count logical steps separately

| Work | One logical step | 100 steps |
|---|---|---|
| Real batches consumed | 1 | 100 |
| Discriminator updates | 5 | 500 |
| Generator updates | 1 | 100 |
| Fresh noise draw events | 6 | 600 |

The configured module reuses one real batch and draws fresh noise for each substep. A resumable checkpoint belongs after the complete ordered sequence. The fitted generator needs its noise law and decoder for sampling. A continuation also needs the discriminator and both optimiser states.

Evaluation draws 1,000 images. A mean pixel discrepancy compares populations. Draw IDs do not pair a generated image with an arbitrary observed digit.

*Related material · E07 · digit\_generation · GAN-01 to GAN-04 · RUN-07*

## 31 Energy, likelihood and negative samples

**Eight worked cases  /  Worked case**

On the square $[-2,2]^2$ take the uniform probability measure $\nu$ as the base, and inverse temperature one. The density below is relative to that measure. It exists when the normaliser is finite and positive.

$$
p_\theta(z)=\frac{\exp(-E_\theta(z))}{Z_\theta},\qquad
Z_\theta=\int \exp(-E_\theta(z))\,d\nu(z).
$$

### Where the minus sign comes from

The negative log likelihood averaged under the data law is $J(\theta)=\mathbb E_{\mathrm{data}}[E_\theta(X)]+\log Z_\theta$. For a fixed data law and permissible differentiation under the integral, let $g_\theta(z)=\nabla_\theta E_\theta(z)$.

$$
\begin{aligned}
\nabla_\theta \log Z_\theta
&=-\frac1{Z_\theta}\int g_\theta(z)e^{-E_\theta(z)}\,d\nu(z),\\
\nabla_\theta J
&=\mathbb E_{\mathrm{data}}[g_\theta(X)]-\mathbb E_{p_\theta}[g_\theta(Z)].
\end{aligned}
$$

For observed points $x_i$ and model samples $z_j$, use separate denominators.

$$
\widehat g=\frac1n\sum_{i=1}^{n}g_\theta(x_i)-\frac1m\sum_{j=1}^{m}g_\theta(z_j).
$$

Hold sampled points fixed in this parameter derivative. The coordinate gradient on page 19 moves the points. The parameter gradient here changes the energy. A difference of sample energies can supply a gradient surrogate without yielding a measured log likelihood.

### An exact arithmetic check

For $E_\theta(z)=\theta\lVert z\rVert^2/2$, take observed points $(1,0),(0,1)$ and fixed negatives $(0,0),(1,1),(1,0),(0,0)$. The respective gradient means are $0.5$ and $0.375$. Plain SGD from 1 at rate 0.1 gives $1-0.1(0.125)=0.9875$.

This isolated check uses SGD. The configured workflow uses Adam, 64 persistent training chains and 20 transitions per update. Evaluation draws 1,000 points from fresh starts with 500 transitions per chain and compares mean and covariance. Preserve training state throughout.

*Related material · E08 · point\_generation · EBM-01 to EBM-04 · RUN-08*

## 32 From a declaration to a fitted answer

**The JRT interface  /  Specification**

A reusable declaration says what to compute. A preparation binds that declaration to data, resolves shapes and builds fresh live components. A run consumes a preparation. The fitted result keeps the state required to answer new requests.

### A boundary for each responsibility

| Component | Mathematical or operational responsibility |
|---|---|
| `datamodel` | Declare collections, relations, constraints, meanings and bindings to observed values. |
| `problem` | Specify requested answers, evidence, constraints, estimands and target population. |
| `representation` | Describe index correspondence, feature order, transforms and guarantees. |
| `data` | Read eligible records, fit permitted preprocessing and emit values with keys, masks and metadata. |
| `ml` | Implement numerical models, losses, estimators, fitting procedures and numerical steps. |
| `evaluation` | Align by key, check units and reduce contributions over the requested population. |
| `experiment` | Resolve the configuration and registry, bind the parts, prepare the job and expose fitted answers. |
| `run` | Drive jobs, progress, reporting, stopping and checkpoint publication. |

### When can the configuration do all the work?

The `_target_` selector chooses a registered component. The schema checks document shape. Registry signatures check options. Static compatibility checks compare what selected components require and supply. Record-dependent checks follow binding.

For a compatible predictor, one possible deployed map is

$$
\hat y=d_{\mathrm{out}}\!(f_{\hat\theta}(r_{\mathrm{in}}(x))).
$$

A new storage format needs an appropriate binding. A new NNX architecture needs a compatible factory and state description. Once these contracts exist, changing the selection can leave the trainer untouched. File path syntax remains component-specific.

*Related material · Review P1.03-P1.06 and P2.01-P2.05*

## 33 Who controls a learning step?

**The JRT interface  /  Specification**

The **Trainer** manages iteration, validation, budgets, stopping and reports. The **TrainerModule** performs an ordered numerical computation. A **procedure** chooses the fitting route, including the option of a direct solve. This separation allows the same training host to support very different numerical methods.

### What is being reduced?

For terms $k$ with sample sets $B_k$, target laws $\mu_k$ and weights $\lambda_k$, a typical objective and one estimator using draws from the target laws are

$$
\begin{aligned}
J(\theta)&=\sum_k\lambda_k\,\mathbb E_{z\sim\mu_k}[\ell_k(\theta,z)],\\
\widehat J(\theta)&=\sum_k\lambda_k\frac{1}{\lvert B_k\rvert}
\sum_{z\in B_k}\ell_k(\theta,z).
\end{aligned}
$$

Each group here has positive count, and occurrences retain multiplicity. Equal term weights give the same influence to each group mean. Pooling all observations and dividing by their combined count would instead weight groups by size.

### Separate the clocks

| Clock | What advances it? |
|---|---|
| Epoch | Exhaustion of a finite training iterator. |
| Logical step | Completion of the module's declared sequence of updates. |
| Optimiser counter | An update on its selected variables. |
| Sampler counter | A draw or transition in the named stream and specified units. |

The step result reports completion or skip, changes by update group, draw counts, mergeable statistics and diagnostics. A skipped group cannot silently advance its optimiser. An empty required group fails by default. A declared skip records the reason and consumption.

An unbounded iterator needs a step budget or another declared termination scheme. Validation should leave training streams unchanged unless an explicit control policy uses its result.

*Related material · Review P2.05-P2.07 and LIFE-01 to LIFE-04*

## 34 State ownership and exact continuation

**The JRT interface  /  Synthesis**

A variable's identity determines who owns it. Its value alone cannot establish sharing. The discussion described a state binding by an owner, readers, permitted writers and lifetime. Checkpoints also need stable identifiers, aliases and version information.

$$
S_t=(S_t^M,S_t^O,S_t^E,S_t^D,S_t^R,S_t^T).
$$

| Part | Examples of retained information |
|---|---|
| Model $M$ | Adjustable weights, non-trainable buffers and sharing relationships. |
| Optimiser $O$ | Moments, update counters and schedule state. |
| Estimator $E$ | Persistent particles and sampler state. |
| Data $D$ | Partition, fitted transforms and next unread occurrence. |
| Randomness $R$ | Stream identities, positions and reproducible derivation. |
| Trainer $T$ | Progress, best score, stopping decisions and checkpoint references. |

This is an inspection view. Each component keeps its own live state. If a decoder uses $W^\top$ from the encoder, both uses contribute to one gradient. For $\sum_{ij}W_{ij}+\sum_{ij}(W^\top)_{ij}$ each entry has derivative 2. SGD at 0.1 subtracts 0.2 once.

### What must survive a restart?

Let $\widetilde S_t$ be restored state and $\mathcal T$ the next complete transition, including its outputs. Under pinned deterministic execution and the same source and external inputs, require

$$
\mathcal T(S_t)=\mathcal T(\widetilde S_t).
$$

After 4,000 energy steps every chain has advanced 80,000 times. Step 4,001 gives 80,020 transitions per chain and 4,001 Adam updates. Compare keys, draws, particles, gradients, weights and counters exactly.

**Best and latest differ.** For validation scores 4, 2, 2, 3 with minimum selection and earliest tie, export epoch 2 and resume from epoch 4. A weights-only restart cannot make an exact continuation claim.

*Related material · Review P1.06, P2.07, STATE-01 to STATE-02 and SAVE-01 to SAVE-06*

## 35 Symbol and definition index

**Reference  /  Reader guide**

The same letter played several roles during the discussion. Subscripts and local context distinguish them in this edition. The page numbers below refer to this companion.

| Symbol or term | Meaning | Pages |
|---|---|---|
| $\mathcal D,\mathcal C,\mathcal R,\mathcal K,\mathcal M$ | Dataset, collections, relations, constraints and semantics. | 4, 8 |
| $\mathcal I,\mathcal A,\mathcal V_a$ | Items, attributes and an attribute's value space. | 5 |
| $\Omega,x,X,\kappa$ | Addresses, observation function, value array and key map. | 4-7 |
| $\mathcal S,\phi,\mathcal R_I$ | Structure, address map and identity correspondence. | 6-9 |
| $r,d,\mathcal G$ | Representation, decoder and preservation guarantees. | 9 |
| $q,\mathcal C_{\mathrm{comp}}$ | Indexed quantity and computation model. | 10 |
| $\mathcal N(i),m_{ij},\rho$ | Participants, messages and aggregation. | 12 |
| $\rho_X(g),\rho_Y(g)$ | Actions on inputs and outputs. | 13 |
| $\Sigma,\mathcal P,\mathcal F,\mathcal Q,\mathcal T$ | Declaration space and the four operator contract roles. | 14 |
| $h_t,\tau,S_t$ | Hidden state, traversal and full execution state. | 15, 34 |
| $\mu,\nu,\mathbb P,P_X$ | Measure, reference measure, underlying probability and induced law. | 16 |
| $s,\mathcal B,P,Q,K$ | Occurrence map, batch, target, proposal and kernel. | 17-19 |
| $\mathcal P_{\mathrm{problem}},e$ | Scientific problem and eligible evidence by key. | 20 |
| $M,C,\Pi$ | Model, cost and fitting procedure. | 21-22 |
| $\ell,J,\widehat J,\widehat Q$ | Loss, objective, estimated objective and estimated requested quantity. | 21-22, 33 |
| $m_i,w_i,S,W$ | Validity, weight, squared-error total and mass. | 23 |
| $\theta,\nabla_z,\nabla_\theta$ | Adjustable parameters, coordinate and parameter derivatives. | 19, 28-31 |

**Which object is the model?** A data model describes observations. A learning model represents candidate answers. An execution state records what the running procedure needs next.

*Related material · Definitions are local to their mathematical setting*

## 36 Status, sources and open choices

**Reference  /  Reader guide**

### What this document preserves

**Frozen foundation** identifies definitions carried from General data model v0.1, sections 1 and 2. Review F01-F04 contains the shorter version. The item-attribute view remains useful inside the broader collections-and-relations model.

**Discussion model** identifies mathematical formulations recovered from earlier work on computation, problems, representation, state and sampling. Notation has been standardised locally. **Synthesis** and **Derived example** mark explanatory reconstructions and consequences. They carry no new API requirements.

**Specification** and **Worked case** link the concepts to the JRT v3 review, interface specification, eight example declarations and Phase 3 case catalogue. Numerical examples include independent derivations. Use the catalogue for full precision and acceptance thresholds. This edition reconstructs the reasoning from the available notes and discussion. Some intermediate arguments may be absent.

### What remains a choice

The example source locator, reproducibility of splits under a storage reorder and direction of station messages are proposals in the review. The Langevin step convention on page 19 is illustrative. A learned feature layout needs a scientific validation of its own. These questions can be settled explicitly without changing the frozen data model.

### Technical reading

[1] Bronstein, Bruna, Cohen and Veličković. [Geometric Deep Learning](https://arxiv.org/abs/2104.13478). Symmetry, structure and shared computation. See pages 12-13.

[2] Gu and Dao. [Mamba](https://arxiv.org/abs/2312.00752). Input-dependent state space parameters and selective recurrence. See page 15.

[3] Durmus and Moulines. [High-dimensional Bayesian inference via the Unadjusted Langevin Algorithm](https://arxiv.org/abs/1605.01559). See equation (2) for the unconstrained step convention. Reflection in the bounded square is a separate JRT example.

**Use with the review.** For definitions, start here. For package boundaries, signatures, acceptance cases or work order, use the four-phase specification. No JRT implementation or experimental result is claimed.

*Related material · JRT v3 · Mathematical companion · 22 December 2026*

