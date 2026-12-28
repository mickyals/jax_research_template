# JRT v3 · Starting point

**Handoff snapshot · 28 December 2026 · No runtime results recorded**

The live progress record is `docs/build-map.md` in the checkout. Record completed work, the next behaviour and blockers there. This page explains where to resume from this package. It is a snapshot of a source review.

| Evidence at [ce7c1cf](https://github.com/mickyals/jax_research_template/tree/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8) | Implication for the next session |
|---|---|
| `src/jrt/datamodel/` and `src/jrt/utils/` exist. | Inspect the existing public surface and tests before adding anything. |
| `notebooks/tutorials/01_datamodel.ipynb` contains the digit example. | Use this notebook. The older build map names a planned `01_mnist.ipynb`. Avoid creating a competing tutorial. |
| `tests/architecture.py` allows the runner to depend on ML. | Capture current behaviour before applying the proposed stricter guard. |
| `Network`, `Tree`, dataset binding and key access exist. | Exercise M01 against those objects. Preserve the distinct failure stages. |
| Earlier verification entries describe another working tree. | Record new results for the actual checkout. Never carry over earlier test totals. |

## Where to start

**Next numbered milestone** is M00. No milestone is marked complete from inspection. Record the branch, commit, local changes, environment and pre-change tests. For an approved M00 implementation, follow [Phase 4 section 2](JRT-v3-phase-4-implementation-plan.md) for ARC-01. An owner request limited to inspection leaves the guard unchanged.

**Independent first task** is the keyed digit example in [section 2](../JRT-v3-architecture-update.md). It can exercise the view before any decision about the runner. Keep evidence of the positive round trip and the failing axis swap.

**Open decisions** include the proposed runner restriction, how to enforce distinct endpoint names and the first public view declaration. See [the decision index](DECISIONS.md). A decision blocks only work that requires it.

The [milestones](JRT-v3-phase-4-milestones.yaml) carry the dependency order. M04 is the first end-to-end fit. The existing build map’s M1 asks for ridge equivalence and replay, which span M04–M06 and the specific replay check. The label M01 in this handoff refers to network identity and binding.

## Evidence at handoff

All 64 [cases](acceptance-ledger.csv) and 15 [schema variants](configuration-variants.csv) start unrun. No environment blocker has been diagnosed. Before closing a session, record what changed, the exact checks and results, open questions, any blocked case, evidence locations and the next observable behaviour in the project’s existing records.
