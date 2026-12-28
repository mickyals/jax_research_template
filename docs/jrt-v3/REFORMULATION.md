# Reformulating JRT from the mathematics

**Use this brief with the live repository.** It connects the mathematical reference to decisions in the JRT design. Start with one observable behaviour. Expand the scope only as far as the owner requested.

## 1. Establish what governs the change

| Material | How to use it |
|---|---|
| Owner’s request, active project instructions and accepted decisions | Set the scope, scientific assumptions and responsibility for choices. Preserve the existing decision history. |
| [Frozen data model](Specifications/datamodel-v0.1.md), sections 1–2 | Preserve collections, relations, constraints, meanings, observation identity and the stated conditions for recovery. Flag conflicts with a concrete counterexample. |
| [Mathematical framework](JRT-v3-mathematical-framework.md) | Use the relevant definitions first when deriving a proposed design. Page 36 distinguishes frozen definitions, discussion models, derivations and examples. The broader mathematical formulations are a design basis. They leave room for competing implementations. |
| Current checkout | Establish what exists from code, tests and observed behaviour. Record the tested revision separately from the [reviewed revision](https://github.com/mickyals/jax_research_template/tree/ce7c1cfc091657629ad410a1fa2b07cb3c8041c8). |
| Original design and build map | Keep accepted decisions, evidence and unresolved questions. Reconsider planned names, layers and order where the mathematics or current code gives a better account. |
| [Four phases and case catalogue](Specifications/README.md) | Use the proposed boundaries, API and checks to challenge a design. Once adopted, keep the thresholds fixed. Report conflicts by case ID before proposing a revision. |

If the same claim appears in several places, identify which document owns it. The combined review and PDFs are reading copies. Keep scientific evidence separate from package verification.

## 2. Derive one behaviour

Name the observation and its complete address. State what may change, what must stay fixed and how a downstream user could tell the difference. Use only the relevant rows of this table.

| Mathematics | Design question | Discriminating check |
|---|---|---|
| [Data, pp. 4–8](JRT-v3-mathematical-framework.md#04-what-exists-in-a-dataset) | What distinguishes an item, attribute, axis, link or repeated occurrence? | Two journeys share endpoints. Reverse their storage order and recover both IDs. KEY-01. |
| [Recovery, p. 9](JRT-v3-mathematical-framework.md#09-what-must-a-representation-preserve) | Which information must survive? Which inverse or retained metadata makes that possible? | Transpose a digit without declaring it. Recover all 784 named pixels under the correct map. |
| [Computation, pp. 10–15](JRT-v3-mathematical-framework.md#10-quantities-and-operations) | Which indices interact? Which units, symmetries, neighbourhood or order must an operator respect? | Relabel stations and remap edges. The keyed forecasts should agree. Deliberately misalign one key. FC-03. |
| [Sampling, pp. 16–19](JRT-v3-mathematical-framework.md#16-measure-probability-and-random-variables) | Is a draw selecting an observation, approximating an integral or advancing a model sampler? Who owns its state? | Preserve occurrence IDs for replacement draws. Keep collocation points out of the observation table. Verify that evaluation leaves training chains unchanged. |
| [Problem, pp. 20–23](JRT-v3-mathematical-framework.md#20-describe-the-question-before-the-model) | What is requested? Which evidence may each stage use? What is the estimand, constraint and population weight? | Hold a reading fixed. Move the issue time across publication. Compare scoring by observation and by station. FC-01 and FC-04. |
| [Worked studies, pp. 24–31](JRT-v3-mathematical-framework.md#24-linear-regression-by-two-routes) | Can two methods answer exactly the same question? | Hold keys, splits, objective, penalty convention and units fixed. Compare QR with iteration before changing the model. M04–M05. |
| [Execution, pp. 32–34](JRT-v3-mathematical-framework.md#32-from-a-declaration-to-a-fitted-answer) | Which component owns state? What is needed to predict or to continue? | Run a direct job without touching training hooks. Compare the next resumed step with the uninterrupted reference. ARC-02 and SAVE-05. |

### The parsimony test

First state the failure that the current design cannot prevent. Try an existing object, a declared mapping or a local function. Introduce a new type, registry slot, configuration field or package when a named consumer needs a guarantee the simpler choice cannot supply. Several mathematical roles can live in one implementation.

## 3. Compare the live project with the proposed design

| Checkout area | Preserve or inspect | Proposal to evaluate |
|---|---|---|
| `src/jrt/datamodel/` and `tests/datamodel/` | Dataset declaration, binding, access by key, spatial structures, Network and Tree. Check identity across layouts and the order of diagnostics. | Reuse current types. Replace references to planned Spec, ItemSet, Model, Graph and Loaded only where their actual responsibilities have a verified home. |
| `notebooks/tutorials/01_datamodel.ipynb` | The saved digit, source snapshot and one-based pixel names. | Promote the recovery example to a consumer test under `tests/data/` when delegated. Keep the public view spelling open. |
| `src/jrt/utils/registry.py` and schema helpers | Existing `_target_` convention and construction rules. | Separate configuration shape, selector options and scientific compatibility. Repeated validation should have no side effects. |
| `tests/architecture.py` and `tests/test_layers.py` | Current dependency allowances, cycle detection, runtime constraints and unrelated regression coverage. | Reassess Layer 3. Compare the existing allowance for run to depend on ML with a host that receives prepared callables. Exercise both a direct solve and an NNX step. |
| `docs/jrt-v3-design.md` §§3–8, 10–11 and 15 | Accepted decisions and unresolved alternatives. | Put evidence eligibility in the problem, key maps in representation, physical reads in data, numerical updates in ML and keyed comparisons in evaluation. Let experiment assemble the job. Test each proposed boundary before expanding it. |
| `docs/build-map.md` | Verified history, one-behaviour development and the original M1 regression and replay goal. | Reflect the actual tutorial path, current source and next unverified behaviour. Match goals by outcome. M01 here is network identity. M04–M06 cover parts of the old M1. Preserve the separate reproduction check before new science. |

The [architecture update](JRT-v3-architecture-update.md) illustrates these choices. The [decision index](Specifications/DECISIONS.md) records their status. The proposed import rule and repeated endpoint name restriction require an explicit decision if the requested scope leaves them open. A directed self-loop can use two distinct field names with the same node value.

## 4. Return a review a researcher can act on

For each material difference, report **the existing behaviour, the invariant, one counterexample, the smallest adequate change, the relevant test and who owns the decision**. Explain the best alternative when the cost would change the choice. Separate verified results from source inspection and untested predictions.

Example for the notebook. A square digit has shape 28 × 28 before and after a transpose. Under the declared row-major map, column `6x13` should be 3. At the transposed address it is 0. Preserve the named map, invert it and compare every original observation. This justifies a correspondence test. It leaves a generic hierarchy of view classes unproven.

### When the owner requests edits

- **Documentation.** Reconcile `docs/jrt-v3-design.md` and `docs/build-map.md` in place. Keep prior verification dated. Update `docs/datamodel-guide.md` only for guarantees supported by the implementation. Capture each choice once and cross-link its consequences.
- **Implementation.** Use the smallest approved scope, the active instructions and the relevant phase cases. For a completed leaf, follow the build map’s checks including `python -m pytest -rs`. Preserve local changes, record failures and link actual evidence. Do not turn a paper example into a passing test result.
- **Research.** Record the question, controlled comparison, result and limitations with the experiment. The Precursors example leaves its association rules, temporal assumptions and scoring protocol to the researcher.

Review and coaching remain available without starting an implementation. A delegated build can proceed directly within its approved scope.
