# JRT v3 · Decision index

**Handoff snapshot · 28 December 2026**

Use this index to carry the reasoning into `docs/jrt-v3-design.md`. Keep the existing decision table, relevant sections and numbered questions. Record a decision once and link its acceptance evidence. The D identifiers below belong to this handoff. They do not renumber the checkout’s questions.

## Starting design

These summaries refer to the 22 December 2026 specification. The frozen foundation and proposed implementation choices have different status. The alternatives below illustrate trade-offs. They make no claim that an alternative was built or benchmarked.

### D001 · Preserve observation identity across storage layouts

**Status** — Frozen foundation. **Source** — Data model sections 1–2. **Checks** — M01, KEY-01 to KEY-03.

Use complete observation keys and declared multiplicity. Retain event identities when producing aggregate graph views. Physical row numbers are convenient for indexing but change when a file is reordered. A binary edge can collapse two distinct events. Retaining keys and inverse maps costs storage and allows the original observations to be recovered.

### D002 · Separate scientific binding, numerical updates and host execution

**Status** — Specification proposal. **Source** — Phase 1 sections 1, 3 and 5. Phase 2 sections 5–6. **Checks** — M00, M03 and M05, including ARC-01 and ARC-02.

The experiment binds the declaration. The host Trainer manages execution, while an NNX-based TrainerModule performs numerical updates. Direct solvers can bypass iteration. A single trainer owning all three roles would need fewer adapters but would couple the host to scientific components. The reviewed branch has import rules for Layer 3. Reassess those rules against the prepared job before implementation.

### D003 · Resolve registered components before construction

**Status** — Specification proposal. **Source** — Phase 2 sections 3 and 9. **Checks** — M02, CFG-04 to CFG-06.

Keep the Layer 0 `_target_` convention. The schema validates document structure and each owning registry validates component options. The experiment checks compatibility. Putting every component option into one schema would centralise validation but require schema edits for new registrations. Explicit metadata allows inspection before factories run.

### D004 · Distinguish the best fit from the latest recoverable state

**Status** — Specification proposal. **Source** — Phase 1 section 6. Phase 2 sections 7–8. **Checks** — M06 and M14, including SAVE-01, SAVE-05 and SAVE-06.

Use the selected fit for prediction and a consistent snapshot for continuation. Saving weights alone is smaller but omits the next data position, random draws and optimiser state. Record enough provider state to verify the next step. Label a weights-only restart as a new run.

### D005 · Keep the pushed data model

**Status** — Proposed migration. **Checks** — M01 and the independent digit example.

Keep `Dataset`, `BoundDataset`, tables, spatial objects, `Network`, `Tree` and key access where they meet the contract. Recreating earlier Spec, ItemSet, Model, Graph and Loaded interfaces would give two homes to data identity. A new abstraction needs an actual consumer and a failure the current objects cannot express.

### D006 · Check endpoint roles independently of endpoint values

**Status** — Proposed M01 restriction. **Checks** — KEY-01, KEY-02 and the self-loop regression.

Two distinct columns can contain the same node identifier. Keep that loop legal for a general network. The M01 proposal rejects a repeated column name for the two endpoint roles before reading records. A repeated name would force every such link to loop. If a deliberate one-column loop representation is needed, decide its contract separately. Do not change the general constructor silently.

### D007 · Put the restriction on the host under test

**Status** — Proposed replacement for part of the import policy. **Checks** — ARC-01 and ARC-02.

The current guard allows `run` to import `ml`. An adapter in `experiment` would let an execution host work with a direct solver and an iterative module through the same job interface. That costs a small adapter and permits a host test with ordinary callables. Capture the pre-change guard first. Use the adopted matrix for a forbidden edge and a separate cycle. Retain unrelated dependency and runtime checks.

## Preserve the open questions

| Design question | Disposition in this proposal |
|---|---|
| 16 · Generated edges | Distinguish recorded relations from a chosen neighbourhood rule. The latter can change a study. |
| 17 · Flax | Use NNX first for new numerical modules. Test compatibility before deciding how to migrate older work. |
| 18 · Physical layout | Test the digit mapping first. Leave packed-array syntax open. |
| 19 · Stored networks and trees | Reuse the bound checks and verify their coverage. Keep the repeated-field decision explicit. |
| 20–24 · Cross-item anchors, scalar and incomplete declarations, cardinality, grid axes and variable lengths | Preserve these questions individually. Neither a padded batch nor a single MNIST example decides the general contract. |

When adopting a change, retain its authority, alternatives, consequence, relevant case and evidence in the design. Record any deviation and the reason for it. Keep scientific findings in the experiment record.
