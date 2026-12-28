# JRT v3 · From observations to experiments

**Architecture update · 28 December 2026 · Proposal for review**

## 1. What must survive a change?

**Start with one named observation. Change the way you store it, the way you present it to a model, then the question you ask. Each change has a different test.** This is the shortest route from the mathematics to a JRT interface.

The frozen data model `D = (C, R, K, M)` describes collections, relations, constraints and meanings. The observation function `x : Ω → V` maps a complete address to its value. An item by attribute table is one view of that function. A reader can leave the source in its native layout.

### Which promise are you making?

| Change | What the user can claim | What to check |
|---|---|---|
| Reorder a file | The same keyed observations are available. | Look for a key that now selects another value, unit or occurrence. |
| Replace pixels with a grid | Every labelled pixel can be recovered under the declared map. | Try a transpose that preserves shape and moves a named pixel. |
| Compute a node degree | A specific question about connectivity can still be answered. | Two graphs can have the same degrees and different neighbours. Check which question you need. |
| Estimate an hourly track | A method supplies a new answer at a requested time. | Keep estimates distinguishable from recorded positions. |

An exact view needs a decoder that recovers the declared information, including identities, multiplicity and conventions. An aggregate can be sufficient for a named question. An estimate needs evidence and a method. A successful reshape alone establishes none of these guarantees.

### How much of this needs a new class?

Keep `Dataset`, the bound objects and the existing registry. Let a concrete consumer expose what is missing. The first useful addition is a way to say where a named observation went and how to find it again. A small mapping and a test can establish that contract.

**Review basis.** [Pinned branch snapshot](https://github.com/mickyals/jax_research_template/tree/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8) · [Data binding](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/src/jrt/datamodel/dataset.py#L178) · [Existing registry](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/src/jrt/utils/registry.py). The code observations here come from reading the source and saved outputs. The proposed tests remain unrun.

## 2. One digit, three views

**The first consumer should ask for a pixel by name after the layout changes.** The [MNIST notebook](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/notebooks/tutorials/01_datamodel.ipynb) already shows why. Its saved example uses training row 0 with label 5. Scope that row number to the exact archive and split. A stable key for a repacked source needs an explicit ID or a retained correspondence.

### Write the address map first

The named columns use one-based row and column numbers. For a name such as `6x13`, take row r and column c from 1 to 28. Use zero-based array coordinates `i = r − 1` and `j = c − 1`. The row-major position is `k = 28i + j`. Its inverse is `(floor(k / 28), k mod 28)`.

| Column | Vector index | Image location | Coordinate and value |
|---|---|---|---|
| `6x13` | 152 | (5, 12) | ((5, 12), 3) |
| `13x6` | 341 | (12, 5) | ((12, 5), 0) |

The saved transpose still has shape 28 × 28. It disagrees at 260 positions on this digit. The two named pixels explain the defect. The complete comparison protects all 784 values.

### Smallest useful test in `tests/data/`

1. Start with the selected digit and an independent dictionary of named intensities. Carry the source key, split and label alongside the features.
2. Materialise a vector, an image and coordinate–value pairs. Reverse the pairs. Recover every original name and value from each view. Exclude the label from the pixel inputs.
3. Swap the two axes while keeping the declared mapping fixed. The test must identify a wrong named pixel. An explicitly declared transpose with its correct inverse should pass.
4. If the implementation assumes a square, repeat on a two-row, three-column fixture. Use the width as the stride. Reject duplicate or missing coordinates for a complete grid.

**Scope.** This checks the view. M08 separately checks classification. Start with an in-memory consumer and the notebook example. Leave the public configuration syntax open until the consumer needs it.

## 3. Two places identity can fool us

### A link has an identity of its own

The existing [network tests](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/tests/datamodel/test_network.py#L38) contain two journeys from 7 to 9, a journey from 9 to 9 and an isolated node 10. Reuse the node and link tables. A journey ID distinguishes the two parallel links. Node 10 survives through the node table.

| Input | Where to check it | Expected result |
|---|---|---|
| Fields `origin` and `destination` both contain 9 | Bound network | A legal self-loop in this network. Tree constraints still apply to trees. |
| Fields `origin` and `origin` | Proposed M01 declaration | Reject a repeated field name before reading records. This is an explicit design choice. |
| A field names a missing column | Declaration | Identify the missing field before I/O. |
| A journey refers to an unknown node | Bound validation | Identify the offending journey and node. Preserve the source. |

The [constructor](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/src/jrt/datamodel/network.py#L46) checks the pair of names. Distinct names are a stricter proposed rule. Keep that decision separate from the mathematical possibility of a self-loop. A binary adjacency view loses parallel journeys. Counts still lose their IDs. Preserve the source links or a map back to them for exact recovery.

### A recorded value can be ineligible

In the [publication-time example](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/tests/datamodel/test_dataset.py#L66), a station observation at 09:00 is published at 09:15. Under the rule `published_at ≤ issue_time`, it is excluded at 09:05 and included at 09:15. The observation stays fixed. The two requests differ.

The dataset supplies timestamps. The problem supplies the rule. The reader applies the resolved selection. Keep an observed zero, an existing item with an unavailable measurement and an absent key distinguishable. Use an explicit validity convention where needed.

**Consequence.** A dataset can support forecasting and retrospective analysis. Each study must declare which revisions it may use. A comparison of views must hold that policy fixed.

## 4. Who owns the computation?

**Let the researcher declare the question once.** In `P = (Q, E, F, K, μ)`, Q names the answers, E selects eligible evidence by stage, F says what quantity is estimated, K constrains valid solutions and μ says which cases count and with what weight. These roles need clear owners. They can share implementation.

| Role | Proposed home | Test of the boundary |
|---|---|---|
| Describe and bind observations | `datamodel` | The same key retrieves the same observation from two layouts. |
| Define the question | `problem` | Changing the issue time changes eligibility without editing source facts. |
| Describe and apply a mapping | `representation`, `data`, `ml` | A declaration describes recovery. A reader or model performs the mapping. |
| Select and connect components | `experiment` | Validate the configuration without opening a source or constructing a model. |
| Solve or update | `ml` | A direct solver runs once. An NNX TrainerModule owns a numerical step. |
| Execute the job | `run` | The host Trainer drives prepared callables and manages cleanup, records and snapshots. |
| Compare answers | `evaluation` | Align keys and units before reducing with the declared population weights. |

### How configuration stays useful

Keep `_target_` and the existing component registries. The schema checks document shape. Each registry checks its own options. The experiment checks compatibility, binds the sources and passes prepared work to the host. A compatible new model should require registration and a configuration change. A different unit, cutoff or population deserves scientific review.

### The first experiment that tests this design

Use M04 to fit a direct QR solution and reload answers by key. At M05 compare direct and iterative solutions with identical inputs, objective, penalty convention and partitions. For the tiny line fixture the unregularised prediction at 4 is 11. The specified ridge variant gives 8. Treat each as a separate comparison. Recovery requires its own evidence at M06.

**Layer 3 remains a design decision.** The [current guard](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/tests/architecture.py#L97) allows the runner to import ML. Phase 1 proposes a host that imports only `utils` inside JRT. Record the existing baseline before testing the proposed restriction.

## 5. What the Precursors study would test

**An hourly timestamp is a request for a position.** A six-hourly wave track and a three-hourly cyclone track supply evidence at particular times. A complete hourly axis tells us where we want answers. It cannot establish what happened between reports.

### Keep four identities visible

| Record | Example key | What must travel with it |
|---|---|---|
| Reported position | Source, native track ID, report time, revision if needed | Coordinates, conventions, provenance and any reported quality flags |
| ERA5 value | Snapshot, valid time, spatial location, variable and level where relevant | Units, grid convention and the selected source version |
| Proposed association | Wave segment, storm segment, applicable time interval | Method, supporting evidence, ambiguity and any alternatives retained |
| Hourly answer | Study system ID and valid time, plus issue time for a forecast | Location, method, supporting records and status such as reported, estimated or unresolved |

The association between a wave from William Down’s tracker and an IBTrACS storm is a scientific claim. Keep native IDs independent. A missing association, competing matches or one track ending should remain expressible. Retain the original tracks even if a later method assigns a different system ID.

### A small comparison before a larger model

One possible retrospective check is to withhold selected reported positions and compare a proposed reconstruction with a simple time interpolation. Remove withheld evidence from every input that would reveal it. Keep the same tracks, time windows, coordinate conventions and scoring population. Check positions across the longitude boundary.

That comparison estimates performance at withheld report times. It cannot directly validate every unobserved hour. A forecasting study would also need issue-time eligibility for each source. Retrospective use of a later anchor changes the question.

**Research decisions remain yours.** Association rules, allowable gaps, treatment of uncertain matches, the baseline and the evaluation metric are open. This example tests the design on paper. It adds no training task, configuration default or implementation milestone.

## 6. How to hand off the work

**Keep the portable handbook small.** A short optional paragraph points to JRT’s project records. The researcher owns the scientific question, evaluation and architecture. Codex can implement and verify an agreed behaviour end to end. Coaching, discussion and independent review remain available by request.

### A practical sequence

| Scope | Deliverable | Stop condition |
|---|---|---|
| Reproduce the starting point | Record the actual commit, local changes, environment, existing tests and notebook availability. | A source review alone cannot close M00. |
| Check the digit mapping | Recover all named pixels, key, split and label. Make the undeclared transpose fail. | No classifier, trainer or general view hierarchy is needed. |
| Adopt the agreed import rule | Exercise the forbidden dependency and a separate cycle. Preserve unrelated rules. | ARC-01 requires both independent diagnostics. |
| Exercise existing bindings | Reuse Network and Tree. Test keyed layouts, multiplicity, endpoint failure and validity. | M01 closes only on KEY-01 through KEY-03. |
| Complete the first fit | Finish M02 and M03, then M04. Compare direct and iterative solutions at M05. | The branch’s M1 ridge and replay goal spans several checks. M01 covers identity. |

The digit check can be delegated on its own. The numbered milestones keep their original prerequisites. If the digit check is the only requested work, change only what that behaviour needs.

### First request for reformulation

> Start at docs/jrt-v3/README.md. Use the mathematics to review the existing design, build map, implementation and tests. Show one counterexample for each proposed change. Distinguish verified behaviour, open decisions and future work. Leave the checkout unchanged for this review.

An implementation request can later name only the digit test or a range of approved milestones. The owner maintains the root instructions independently.

**One record per fact.** The [build map](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/docs/build-map.md) carries verified progress. The [design](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/docs/jrt-v3-design.md) carries choices and open questions. The [contribution guide](https://github.com/mickyals/jax_research_template/blob/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8/CONTRIBUTING.md#record-decisions-once) explains how to keep those records aligned.
