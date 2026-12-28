# JRT v3 · Start here

**Reformulation base for the JAX Research Template · 28 December 2026**

The goal is to make a new study easy to describe and safe to change. Start from what an observation means and what a researcher wants to know. Use the checked-in implementation and tests to decide which parts already work. The design and build plan in this folder are proposals for that comparison.

## For Codex

1. Follow the repository’s active instructions. Read [the reformulation brief](REFORMULATION.md) and the current handoff in `docs/build-map.md`. Check the actual revision and local changes. The reference here is [ce7c1cf](https://github.com/mickyals/jax_research_template/tree/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8).
2. Choose the relevant mathematical section from the brief. Compare it with the specific code, callers and tests. Use the [architecture update](JRT-v3-architecture-update.md) for concrete counterexamples.
3. Identify what to keep, revise or defer. For a documentation request, update the agreed project records. For a review, return findings. For delegated implementation, use the relevant [specifications and evidence templates](Specifications/README.md).
4. Follow the owner’s scope. A stored plan confers no approval to change architecture, scientific choices or dependencies. Keep later progress in the project’s existing records.

### First request for a design pass

> Read docs/jrt-v3/README.md and follow the reformulation brief. Compare the current JRT design, build map, source and tests with the mathematical framework. Propose the smallest changes needed to preserve the stated invariants. Show what survives, what conflicts, which test would distinguish each choice and which decisions belong to me. Use the digit example and one direct fit as checks. Return the review before changing files.

### When ready to revise the project documents

> Use the agreed findings and docs/jrt-v3/REFORMULATION.md to reconcile the existing design and build map in place. Keep the evidence history and unresolved choices. Show which test would distinguish each architectural change. Leave my root instructions, code, tests, notebooks, dependencies and Git history untouched.

## For Mickell

| Start with | What it covers |
|---|---|
| [Mathematical framework · PDF](JRT-v3-mathematical-framework.pdf) · [Markdown](JRT-v3-mathematical-framework.md) | All 36 original pages. Page 3 gives the overview. Pages 20–23 cover problems and answers. Pages 35–36 give the index and status of each formulation. |
| [From observations to experiments · PDF](JRT-v3-architecture-update.pdf) · [Markdown](JRT-v3-architecture-update.md) | Six pages applying the ideas to the notebook, networks, timestamps, configuration, the trainer and Precursors. |
| [Engineering review · PDF](JRT-v3-review.pdf) · [Markdown](JRT-v3-review.md) | The 57-page reading edition, including four proposed phases and eight examples. [Reading guide](Review-guide.md) · [Review notes](Review-notes.md). |
| [Assessment](Assessment/JRT-v3-assessment.pdf) · [Worked example](Worked-example/README.md) | Comparisons with earlier work and a synthetic housing exercise. |
| [Student worksheet](Physics-lab/Student-worksheet.pdf) · [Instructor key](Physics-lab/Instructor-key.pdf) | A calculator exercise for the lab. |

## Adding this collection to a checkout

The ZIP unpacks under `docs/jrt-v3/` when extracted at the repository root. Review any existing folder at that path before merging. The collection contains no active `AGENTS.md` and changes no source, dependencies, tests or project records by itself.

For the standing instructions, use [the handbook adoption note](Handbook/README.md). The portable files stay independent of the technical proposal. The [previous collection](Archive/JRT-v3-complete-2026-12-23.zip) is retained for provenance. Leave it compressed. Historical instructions, earlier prototypes and the older separate Codex ZIP do not guide this revision.

**Evidence status.** This package is a design and verification reference. No checkout was executed for this update. The 64 implementation cases and 15 configuration variants start unrun.
