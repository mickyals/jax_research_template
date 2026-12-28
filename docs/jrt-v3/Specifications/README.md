# JRT v3 · Codex handoff

**28 December 2026 · Proposed architecture · Schema 3.0-draft.2**

Begin with [the entry page](../README.md) and [reformulation brief](../REFORMULATION.md). The [architecture update](../JRT-v3-architecture-update.md) explains the proposed changes and includes an optional digit example. The [comparison revision](https://github.com/mickyals/jax_research_template/tree/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8) is a reference. Use the owner’s actual checkout and requested scope.

The [handbook](../Handbook/README.md) is available for adoption at the repository root. [Progress](PROGRESS.md) is the starting snapshot. [Decisions](DECISIONS.md) indexes the proposals. Keep ongoing work in the existing checkout records. These files provide a reference for the review.

## Choose the scope

- **Review.** Compare the checkout with the proposal, report discrepancies and leave files unchanged.
- **Coach.** Use the requested example or problem. Leave that part for the owner to solve.
- **Implement the digit view.** Use the test on page 2 of the update. This can be delegated independently. It does not complete a numbered milestone.
- **Implement the agreed plan.** Start at the earliest unfinished milestone in scope with passing prerequisites. For M00, separate the existing baseline from the proposed import policy. For M01 reuse Network and Tree. M04 ends with a reloaded QR fit. M15 runs the complete acceptance set.

## Which document governs which decision?

| Question | Reference |
|---|---|
| What is an observation? | [Frozen data model](datamodel-v0.1.md), sections 1–2 |
| How do the mathematics and checked-in examples connect? | [Architecture update](../JRT-v3-architecture-update.md), sections 1–5. The Precursors discussion is illustrative. |
| Where does behaviour live? | [Phase 1](JRT-v3-phase-1-architecture.md), especially the proposed import matrix in section 3 |
| What can the caller supply and observe? | [Phase 2](JRT-v3-phase-2-interfaces.md) · [schema](JRT-v3-phase-2.schema.json) · [eight named configurations](JRT-v3-phase-2-examples.yaml) |
| What counts as a pass? | [Phase 3](JRT-v3-phase-3-acceptance.md) · [case catalogue and fixture values](JRT-v3-phase-3-cases.yaml) |
| What work depends on what? | [Phase 4](JRT-v3-phase-4-implementation-plan.md) · [milestones](JRT-v3-phase-4-milestones.yaml) |
| What evidence should be recorded? | Take a copy of the [case ledger](acceptance-ledger.csv) and [mutation ledger](configuration-variants.csv) for each run. |

## Verification

Keep all 64 required IDs including RUN-01 through RUN-08. Report the 15 CFG-02 variants separately. An unexecuted check stays unrun, or blocked if a known prerequisite prevents it. Support each assertion with an observed result and record failures. Use controlled component metadata only where Phase 4 allows it. Exercise real registrations by M15. The short workflow overrides leave GAN-01 and the SAVE-05 replay at step 4,001 intact.

Keep the actual revision, environment, input identity, effective settings, run ID and evidence links together. Verify restoration in a fresh process. Distinguish synthetic correctness, real-data checks and research conclusions.
