# JRT v3 build and test map

## Current handoff

**29 December 2026 · `v3-layer0` · M00–M07 and M08a–f implemented**

**Next session — design discussion before M08g.** Start with the
[distinction between properties, statistics and transformations](jrt-v3-design.md#consolidation-before-m08g).
The researcher accepted the [review findings](#review-before-consolidation)
and the [consolidation order](#next-behaviour). Implementation awaits
delegation. Use the [fresh chat prompt](#start-a-fresh-chat).

The implementation through alignment is in `6cd50f6`. The
[tutorial fixes](#supplementary-dataset-checks) are in `021cfdb`.
This handoff follows both. Check the actual HEAD and local changes.
The owner's saved ridge notebook outputs are local and may include
an earlier missing-NumPy traceback. Preserve them.

A researcher can describe a dataset offline, bind available observations,
check them and retrieve items by key. The [walkthrough](guides/datamodel.md)
and [data model reference](datamodel-guide.md) describe that working surface.
The [experiment guide](guides/experiment.md) shows how to select a named
study, inspect its requests and mappings, and check registered components
before opening observations. The [host runner](guides/run.md) executes
prepared Python callables and coordinates [checkpoint recovery](guides/run.md#publish-a-training-boundary). The [housing example](guides/experiment.md#fit-a-housing-study)
runs float64 QR, [iterative linear fitting](guides/experiment.md#train-the-linear-model)
and a [float32 MLP](guides/experiment.md#train-the-housing-mlp)
from Python rows or a declared CSV. All three paths score by house ID and
export a reloadable predictor. The in-memory reader preserves masked tails.
The [optional training stack](jrt-v3-design.md#dependencies) ran on CPU
and an RTX 4080 Laptop GPU. The earlier default GPU run failed RUN-02.
Both backends passed [643 tests after alignment](#alignment-and-handbook-verification)
with the [recorded process settings](#cpu-and-gpu-verification-on-2026-12-29).
Exact MLP continuation depends on the execution environment. The
[replay policy](jrt-v3-design.md#exact-and-best-effort-continuation) distinguishes
exact continuation from a best-effort option that remains unimplemented.

| Start here | Current state |
|---|---|
| [Alignment and handbook](#alignment-and-handbook-verification) | [Trace a guarantee](jrt-v3-design.md#tracing-a-guarantee), [fit a bound table](guides/experiment.md#fit-a-scalar-response-from-a-bound-table) or [build the handbook](../CONTRIBUTING.md#verify-the-research-handbook). |
| [M08f](#m08f-verification-on-2026-12-29) | [Prepare labelled images](guides/experiment.md#prepare-keyed-digit-batches) from bound tables. [Review of dataset assumptions](#review-of-dataset-assumptions). [Consolidation](#next-behaviour) precedes the classifier. |
| [M08e](#m08e-verification-on-2026-12-29) | [Apply a supplied function](guides/experiment.md#apply-a-function-to-keyed-observations) to observations selected by key and argument role. |
| [M08d](#m08d-verification-on-2026-12-29) | [Recover named pixels from a grid](guides/experiment.md#recover-named-pixels-from-a-grid). CLS-03 passed. |
| [M08c](#m08c-verification-on-2026-12-29) | [Read one image and label per item](guides/datamodel.md#one-image-per-item). Attributes share named dimensions and keep their own axis order. |
| [M08b](#m08b-verification-on-2026-12-29) | [Set a comparison tolerance](guides/experiment.md#set-a-comparison-tolerance) for accuracy. An explicit zero restores exact comparison. |
| [M08a](#m08a-verification-on-2026-12-29) | [Map and score classes](guides/experiment.md#score-labelled-class-probabilities) from supplied logits. |
| [New device and Codex](#continue-on-another-device) | Check the revision, install the declared extras and run the CPU and CUDA checks separately. |
| [Supplementary dataset checks](#supplementary-dataset-checks) | 17 checks on the tracked files, including [label validation in the tutorial](../tests/real_data/test_mnist.py) and [labelled batches from both MNIST parts](../tests/real_data/test_image_batches.py). Run `python -m pytest tests/real_data -v` separately. |
| [CPU and GPU verification](#cpu-and-gpu-verification-on-2026-12-29) | At `a5ba5d2`, default CUDA failed the float32 NumPy comparison. Higher matrix precision restored numerical agreement. Repeated recovery exposed separate execution variability on both backends. |
| [M07](#m07-verification-on-2026-12-29) | REG-01–03 and RUN-02 passed. Fitted training transforms, decoded prices once and selected by validation RMSE. A fresh process reproduced raw-input predictions. |
| [M06](#m06-verification-on-2026-12-29) | STATE-01–02, SAVE-01, SAVE-03–04, SAVE-06 and LIFE-03 passed. Recovered a prefetched Adam run and verified earlier-tie selection, failure isolation and ridge refits from records. |
| [M05](#m05-verification-on-2026-12-29) | LIN-02–04, KEY-04, LIFE-01 and LIFE-04 passed. SGD matched ordinary and ridge QR. Padding, held-out reference changes, preparation isolation, counters and skips verified. |
| [M04](#m04-verification-on-2026-12-29) | LIN-01, LIFE-02 and RUN-01 passed. Prediction 11 within tolerance. Reload reproduced all 64 keyed test prices exactly. |
| [M03](#m03-verification-on-2026-12-29) | ARC-02 passed. Direct solve, finite iteration, event order, cleanup and isolated imports verified with ordinary callables. |
| [M02](#m02-coverage-on-2026-12-29) | Seven review defects corrected. Tests check all 122 selector paths, evaluation sampler rejection and metric unit requirements. The library supplies `observed_samples`. Test registrations cover components due later. |
| [M01](#m01-verification-on-2026-12-28) | KEY-01–03 passed. Preserved event keys across layouts, separated field validation from node membership and read validity by key. |
| [M00](#m00-baseline-and-import-rules) | ARC-01 passed. The guard rejects an acyclic `run → ml` import and a separate cycle inside `run`. |
| [Independent first consumer](#independent-digit-check) | Recover all 784 named pixels, split, source key and label from the existing tutorial. Detect an undeclared transpose. |
| [Programme](#3-the-order-layer-by-layer) | M08–M15 open. 34 of 64 implementation cases passed. The other 30, including six RUN cases, remain unrun. All 15 CFG-02 mutations passed separately. |
| [First complete workflows](#first-fit-and-original-m1) | The [ridge notebook](../notebooks/tutorials/02_ridge_recovery.ipynb) reconstructs both procedures from local run records. |
| [External use](jrt-v3-design.md#87-external-reproduction) | The researcher will reproduce existing results in the Precursors repository. JRT acceptance is independent of that work. |

### Start a fresh chat

Open the JRT checkout on `v3-layer0` and paste this prompt.

```text
Read AGENTS.md. Check the actual Git revision, branch and working tree
first. Start at docs/jrt-v3/README.md, read the reformulation brief and
follow the current handoff in docs/build-map.md. Apply the research
commandments, engineering principles and CONTRIBUTING.md.

M00–M07 and M08a–f are implemented. Read “Review before consolidation”
and “Next behaviour” in the build map and “Consolidation before M08g”
in docs/jrt-v3-design.md. I accept the review and the order of work.
Begin with a read-only design discussion. Leave the CNN for later.

Use one example to distinguish intrinsic properties, calculated statistics
and researcher-selected transformations. Can a derived statistic itself be
ordinary JRT data? Trace supplied, training-fitted and externally bound
parameters through the existing code. Show who owns eligibility, axes,
units, provenance and reuse. Try to break the design using the withheld
pixel example. Explain what already works, the smallest remaining gap,
a discriminating test and the decisions that belong to me.

Apply parsimony (E15). Keep the mathematical framework. Use the JRT data
model and its abstractions for all observations. Only I can authorise
dataset-specific functionality. I decide which operations JRT understands
individually. Keep scaling open. The legacy Linen code is historical.

Use Conda jrt. Preserve pins, NumPy/JAX boundaries, historical evidence,
original revision IDs and my local ridge notebook outputs. Keep real-data
checks separate from acceptance. Leave the Boston study, JPEG interpretation
and replay runtime changes outside this discussion. Wait for explicit
delegation before editing, implementing, changing dependencies, committing
or pushing.
```

### Continue on another device

Use a fresh clone for the rewritten history. If an existing checkout has
local work, keep it separately so the old and rewritten histories stay
apart. In a checkout already on the new history, `git pull --ff-only`
is sufficient.

```bash
git clone --branch v3-layer0 https://github.com/mickyals/jax_research_template.git
cd jax_research_template
git status --short --branch
git rev-parse HEAD
```

Open the repository root in Codex. Begin with [AGENTS.md](../AGENTS.md),
[the v3 entry page](jrt-v3/README.md), the reformulation brief and this
handoff. The [revision map](evidence/2026-12-29-m07/revision-map.csv)
translates the 134 changed commit IDs across the five branches. The
M07 starting revision `77c8955` now has ID `4deed13` and the same tree.
The rewrite removed 53 co-author trailers. Four merge signatures could
not carry over because the parent IDs changed. File trees, parent order,
authors and dates were checked for every prior commit. Keep historical evidence
and its original IDs intact.

Use the [installation guide](../README.md#install-from-this-checkout)
and the existing `jrt` environment if available. For a new environment
on an NVIDIA machine with a compatible CUDA 13 driver, the corresponding
setup is below. Omit `,cuda13` for CPU only.

```bash
conda create --name jrt python=3.12.16 pip
conda activate jrt
python -m pip install -e ".[test,training,cuda13]"
python -m pip check
```

Run the CPU baseline from the repository root. The
[ridge tutorial](../notebooks/tutorials/02_ridge_recovery.ipynb) creates
a new local folder when run from the beginning. Use the `jrt` Python
interpreter for notebook execution. The two-process ridge test exercises
its code without a notebook server or a previous device's run directory.
The [supplementary suite](#supplementary-dataset-checks) checks all four
datasets from the checkout. It extends the [M06 cursor check](evidence/2026-12-29-m06/cursor-control.json)
and keeps file checks separate from the acceptance fixtures.

```bash
python tests/architecture.py
JAX_PLATFORMS=cpu python -m pytest -rs
python -m pytest tests/real_data -v
```

**Reproduce the CPU and CUDA checks.** On the tested Linux host the
[verification script](evidence/2026-12-29-gpu/verify.sh) uses separate
processes and fresh output directories. It pins CPU execution to logical
CPU 0, sets JAX matrix precision to `highest` on both backends and turns
off live GPU autotuning. These settings last only for the script. It
checks compiled placement, the M06 trace, all layers, the full suite,
[RUN-02](evidence/2026-12-29-m07/workflow.py) and keyed agreement.
Use the same settings for a fit and its child processes.

```bash
nvidia-smi
bash docs/evidence/2026-12-29-gpu/verify.sh
```

Record the revision, versions, device, executed checks, failures and first
differences separately. Keep the Phase 3 tolerances and exact key and
coverage checks. Checkpoint identity includes the backend. Use a new fit
on the other device. A CPU checkpoint cannot establish exact GPU replay.


### Next behaviour

**Discuss first.** Follow a single quantity from its [declaration](datamodel-guide.md)
through [eligible evidence](jrt-v3/JRT-v3-mathematical-framework.md#20-describe-the-question-before-the-model)
to a statistic and its use in a transformation. Compare a supplied value,
a training estimate and a bound reference. Use [§§9–11](jrt-v3/JRT-v3-mathematical-framework.md#09-what-must-a-representation-preserve)
for mapping and axes, [§17](jrt-v3/JRT-v3-mathematical-framework.md#17-a-batch-contains-occurrences)
for repetitions and [§§32–34](jrt-v3/JRT-v3-mathematical-framework.md#32-from-a-declaration-to-a-fitted-answer)
for fitted state. Start with the [agreed direction and open questions](jrt-v3-design.md#consolidation-before-m08g).
Return the design and counterexample for discussion before changing files.

**Agreed order once delegated.** Preserve [dataset independence](jrt-v3-design.md#keep-dataset-choices-in-declarations)
and the existing acceptance cases. The first implementation work concerns
two unresolved compatibility checks.

| Order | Behaviour to establish | First check |
|---|---|---|
| 1. Scientific identity and compatibility | Agree which semantic changes invalidate reuse and how to recognise equivalent descriptions. Check the actual reference against the requested quantity or an explicit mapping. | [Regression](../tests/integration/test_housing.py) should survive row reversal and detect a changed quantity. [Class validation](../tests/experiment/test_classification.py) should reject a known incompatible reference before reading. |
| 2. Statistics and transformations | Preserve the agreed population, axes, units, source and fitted parameters. | Change a withheld value and padding independently. Check [fitting](../tests/data/test_transforms.py) and [restoration without refitting](../tests/recovery/test_continuation.py). |
| 3. Model construction | Prepare a researcher-supplied NNX model from declared inputs, outputs and state. | Change a compatible model without editing the host. Check distinct preparations and [state ownership](../tests/recovery/test_state.py). |
| 4. Numerical transitions | Let the selected computation determine ranks, types, targets, reduction and diagnostics. | Compare [valid outputs, gradients and updates](../tests/ml/test_training.py) when only padding changes. Preserve direct QR and the regression path. |
| 5. Independent checks | Exercise regression, classification and masked reconstruction through the same boundaries. | Verify keys, permitted inputs, target isolation and continuation. Keep supplementary data checks separate from acceptance. |
| 6. M08g | Discuss [CNN and intensity choices](jrt-v3-design.md#decisions-needed-by-particular-consumers) with the researcher. | Use the [Phase 2 declaration](jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml), [class batches](../tests/data/test_images.py) and [logit loss](../tests/ml/test_classification.py). Verify one logit vector per image in declared class order. |

The milestone steps below subdivide [M08](jrt-v3/Specifications/JRT-v3-phase-4-implementation-plan.md#m08--image-classification)
without changing the original fixtures, acceptance cases or prerequisites.

| Step | Observable result and check |
|---|---|
| M08a · Class identity | [CLS-01–02](#m08a-verification-on-2026-12-29). Permute logits with labels. Preserve reported probabilities, winners and scores. |
| M08b · Comparison tolerance | [Verified](#m08b-verification-on-2026-12-29) defaults, inheritance, effective values and explicit zero independently of precision. |
| M08c · Indexed attributes | [Verified](#m08c-verification-on-2026-12-29) shared dimensions, omitted axes, scalar and length-one values, cardinality and undeclared names. |
| M08d · Views | [CLS-03 passed](#m08d-verification-on-2026-12-29). Restored shuffled pixels and rejected a missing map before inference. |
| M08e · Operations | [Verified](#m08e-verification-on-2026-12-29) keyed retrieval, repeated argument sources and exclusion of ineligible evidence for a supplied function. |
| M08f · Preparation | [Verified](#m08f-verification-on-2026-12-29) keyed images, class coverage, integer targets, repeated occurrences, masks, NumPy blocks, direct QR and housing replay. |
| M08g · Classifier | Resolve [scientific choices](jrt-v3-design.md#decisions-needed-by-particular-consumers) first. Check image-level logits and the effect of padding on valid outputs and state. |
| M08h · Public workflow | Run the real declaration (RUN-03). Export and reload both class orders, predict by image key, decode once and independently recompute scores. |

Additional dependencies require approval.
The [stratified allocation check](#deferred-declaration-checks) remains due
in M10. The digit consumer is independent of the numbered work.

Keep [architectural decisions](jrt-v3-design.md#what-changed-since-design-v2-2026-12-11)
and [open choices](jrt-v3-design.md#15-open-questions) in the design. Use the
[contribution guide](../CONTRIBUTING.md#record-decisions-once) for record
ownership, the [experiment template](../experiments/README.md) for research
evidence and the [historical records](#7-historical-records) for previous
working trees. A stored task description does not authorise implementation
or dependency changes.

## 1. How to use this map

Name an observable result and the one change under test. Identify the key,
meaning and state that must survive it. Try to violate that guarantee with
the smallest possible input. First consider the existing object, a mapping
or a local function ([E15](engineering.md#choosing-an-abstraction)).

| Question | Reference |
|---|---|
| What may be imported, and where should the behaviour live? | [Design §§3–5](jrt-v3-design.md#3-layers-and-the-tree) and [Phase 1](jrt-v3/Specifications/JRT-v3-phase-1-architecture.md) |
| What can the researcher request and observe? | [Phase 2](jrt-v3/Specifications/JRT-v3-phase-2-interfaces.md), [schema](jrt-v3/Specifications/JRT-v3-phase-2.schema.json), [eight declarations](jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml) and the design amendments |
| Which comparisons and thresholds apply? | [Phase 3](jrt-v3/Specifications/JRT-v3-phase-3-acceptance.md) and [full-precision catalogue](jrt-v3/Specifications/JRT-v3-phase-3-cases.yaml) |
| Which files, selectors and tests are due? | [Phase 4 work orders](jrt-v3/Specifications/JRT-v3-phase-4-implementation-plan.md) and [milestone assignments](jrt-v3/Specifications/JRT-v3-phase-4-milestones.yaml) |
| What actually passed? | [Evidence below](#5-testing-by-kind) and the completed run's ledgers when available |

Use a run-specific copy of the [case ledger](jrt-v3/Specifications/acceptance-ledger.csv)
and [mutation ledger](jrt-v3/Specifications/configuration-variants.csv) for
implementation evidence. Preserve the supplied templates. Record additional
controls with their related case or work item. They leave the original
case IDs, prerequisites and thresholds intact. If a reference conflicts with
an agreed decision, identify the case and record the discrepancy before changing
the expectation. Continue independent authorised work.

## 2. Definition of done, for every leaf

1. Read the caller, implementation, public contract and existing tests.
   Record the actual revision, working changes, environment and starting
   behaviour. Check a valid example and demonstrate a failure for the
   intended reason before correcting it.
2. Implement only the agreed behaviour. Identify state owners, ordering,
   resource lifetime and failure effects. Give each additional test a
   distinct defect to catch. Keep fixtures and temporary registrations
   out of production. Trace data access through the bound data model.
   Apply the [dataset independence check](jrt-v3-design.md#keep-dataset-choices-in-declarations)
   with a second catalogue and available real observations. Keep fixed
   acceptance cases and supplementary results separate.
3. Check the consumer and its dependencies. Update the [public API and examples](../CONTRIBUTING.md#write-the-public-api-documentation)
   and [migration notes](jrt-v3-design.md#migrating-names-from-the-original-design)
   where appropriate. Follow the [layer and full-suite checks](#choosing-the-checks).
4. Record the command, scope, expected and observed values, first difference,
   failures, skips, relevant limitations and next action. Preserve earlier
   failures when recording a later pass. A negative case needs the expected
   stage, issue, path and side effects.
5. Close a milestone only when its predecessors, assigned cases, variants
   and complementary checks pass through the intended boundary with no new
   regression. Follow the [clean checkout procedure](../CONTRIBUTING.md#verify-a-handoff)
   before claiming reproducibility.

## 3. The order, layer by layer

Layer numbers constrain imports. Milestones group observable outcomes
across layers. Use numerical order for one implementer. The prerequisites
below show where work can proceed independently.

```text
M00 --> M01, M02, M03 --> M04 --> M05 --> M06 --> M07
                                                   |
                             +---------------------+-----------------+
                             |             |             |           |
                            M08           M09           M10         M13
                             |             |             |           |
                            M12            |            M11         M14
                             |             |             |           |
                             +-------------+-------------+-----------+
                                                   |
                                                  M15
```

### M00 baseline and import rules

**Passed.** See the [before and after evidence](#m00-verification-on-2026-12-28)
and the [ARC-01 tests](../tests/acceptance/test_arc_01.py).

Read the [agreed import policy](jrt-v3-design.md#3-layers-and-the-tree)
and [M00 work order](jrt-v3/Specifications/JRT-v3-phase-4-implementation-plan.md#m00--baseline-and-import-rules).
Check the actual working tree and approved Python 3.12+ environment before
editing. Preserve local work. Record pre-existing changes and failures
separately. Check the test extra against
the [setup instructions](../CONTRIBUTING.md#test-one-layer-at-a-time).
M00 needs no numerical backend or datasets. A clean checkout is still
required to verify the handoff.

```bash
git status --short --branch
git rev-parse HEAD
python --version
python tests/architecture.py
python -m pytest --layer 0 -rs
python -m pytest -rs
```

Inspect [the guard](../tests/architecture.py), [its tests](../tests/test_layers.py)
and [collection rules](../tests/conftest.py) together. First document the
current permission. Under the [agreed matrix](jrt-v3-design.md#3-layers-and-the-tree),
isolate an acyclic `run → ml` import. Require the source location and both
packages in the failure. Separately introduce a cycle within one package.
Check relative, local, conditional, type-checking and initialiser imports,
missing targets, protected leaves and the ban on library imports from studies.
Preserve permitted edges. Count allowed edges separately from those used.

Assign tests to their highest required layer. Check discovery for new
`tests/acceptance/`, `tests/integration/` and `tests/recovery/` cases as they
arrive. A full-suite pass can conceal a test absent from every layer run.
Keep higher-layer imports out of Layer 0 collection.

### Milestones and primary cases

Each row identifies a necessary observation. Use the referenced catalogue
for **all** assertions and the milestone YAML for real selector deadlines.
See the [current handoff](#current-handoff) for results.

| Milestone | Requires | Primary cases | Evidence needed to close |
|---|---|---|---|
| M00 · Baseline | Delegated implementation | ARC-01 | Before and after transcripts, independent forbidden edge and cycle, preserved regressions. |
| M01 · Identity | M00 | KEY-01, KEY-02, KEY-03 | Reverse identified events, recover parallel IDs and counts, distinguish malformed declarations from dangling endpoints and preserve zero, unavailable and absent values. |
| M02 · Declarations | M00 | CFG-01, CFG-02, CFG-03, CFG-04, CFG-05, CFG-06 | Resolve eight named documents, exercise NEG-01 through NEG-15 independently and show repeated validation has no construction, source, RNG or logging effects. |
| M03 · Host | M00 | ARC-02 | Execute ordinary direct and iterative jobs with cleanup. Check declaration imports in a fresh process. |
| M04 · Direct fit | M01, M02, M03 | LIN-01, LIFE-02, RUN-01 | Real QR, keyed scores, one-use preparation and reloaded inference after cleanup. |
| M05 · Iterative equivalence | M04 | LIN-02, LIN-03, LIN-04, KEY-04, LIFE-01, LIFE-04 | Match ordinary and ridge fits, perturb held-out truth and padding, test fresh state, inspection and empty groups. |
| M06 · State | M05 | STATE-01, STATE-02, SAVE-01, SAVE-03, SAVE-04, SAVE-06, LIFE-03 | Tied update, writer conflict, selected versus latest, prefetch recovery, fault injection and the original M1 rerun. |
| M07 · Fitted transforms | M06 | REG-01, REG-02, REG-03, RUN-02 | Training-only fit, city vocabulary, correct CAD decoding, validation selection and raw inputs after reload. |
| M08 · Classification | M07 | CLS-01, CLS-02, CLS-03, RUN-03 | Restore shuffled pixels, preserve class labels and check logits, probabilities, accuracy and log loss. |
| M09 · Forecast | M07 | FC-01, FC-02, FC-03, FC-04, FC-05, RUN-04 | Revision trace, incoming neighbours, permutation and key controls, independent population accounting and station-weighted score. |
| M10 · Forward heat | M07 | HEAT-01, HEAT-02, RUN-05 | Analytic derivatives and residual, 32 initial plus 32 boundary observations, 256 separate domain draws per step. |
| M11 · Inverse heat | M10 | HEAT-03, HEAT-04, HEAT-05, HEAT-06, RUN-06 | Separate term reductions, derivative in log diffusivity, parameter count, field results and one coefficient per system. |
| M12 · Adversarial updates | M08 | GAN-01, GAN-02, GAN-03, GAN-04, SAVE-02, RUN-07 | Ordered updates, inactive groups, independent noise, interrupted substep and publication, seeded generator export. |
| M13 · Energy | M07 | EBM-01, EBM-02, EBM-03, EBM-04, RUN-08 | Direct gradient input, support and continuity of chains, independent evaluation, moment errors and unsupported prediction. |
| M14 · Long replay | M13 | SAVE-05 | Exact next transition at step 4,001 in a fresh process. |
| M15 · Acceptance | M09, M11, M12, M14 | REPORT-01, REPORT-02, REPORT-03 | Run the complete suite again in a fresh process with real registrations. Reconcile all cases, mutations, diagnostics and regressions. |

In M02 exercise the real registry, including the `observed_samples` evidence
declaration shared by the generation examples. Keep controlled metadata
for later selectors in tests. A missing registration cannot stand in for
a compatibility failure. By M15 every example must use real components.

The [ARC-02 import check](../tests/run/test_imports.py) uses the actual
`problem` and `representation` declarations delivered with M02. M01 remains a delivery
prerequisite for M04 although QR itself needs no network.

### Independent digit check

Use [the existing tutorial](../notebooks/tutorials/01_datamodel.ipynb) and
the [declared pixel map](jrt-v3-design.md#72-views). The current
[inspection test](../tests/datamodel/test_inspection.py) covers the preview.
The [supplementary consumer](../tests/real_data/test_mnist.py) checks both
archive members using the tutorial's declarations and scanner.
The [grid view check](../tests/real_data/test_mnist_view.py) compares the
first image of each split with its independently decoded archive row.

The supplied [MNIST in CSV](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)
listing identifies Dariel Dato-on's version 2, CC0, and credits Joseph Redmon
for the conversion. The [20 December record](#verification-on-2026-12-20)
covers the two CSV members, 60,000 training and 10,000 test rows with 785
columns per split. Read directly from the tracked `data/mnist/archive.zip`.
Its recorded SHA-256 is
`f61368472600334d2f10d049df95f53d001bb0625eaa98de46b2bc5bbee2d636`.

1. Inspect the declaration before opening the archive. Establish an independent
   set of unique source column names and values for training row 0. Preserve
   snapshot, member, split, key and label 5. The label stays outside the
   features.
2. Recover all 784 original names and values from a vector, a grid and
   coordinate–value pairs. Reorder the source columns with their values and
   reverse the pairs. Detect missing and duplicate positions before a
   dictionary can overwrite a duplicate.
3. Keep the row-major map fixed and transpose the image. Require a mismatch
   at `6x13` (3 versus 0 at `13x6`). Declare the transpose with the correct
   inverse and require success. Repeat on a two-by-three grid to check stride.
4. Record the first differing address and both values. Keep this supplementary
   round trip separate from [CLS-03](#m08d-verification-on-2026-12-29).
   [M08f](#m08f-verification-on-2026-12-29) binds the study's `digit_id`,
   `intensity` and `digit` roles. A classifier remains open.

### First fit and original M1

The original [M1 goal](archive/2026-12-28-pre-reformulation/build-map.md#3-the-order-layer-by-layer)
was a small in-memory ridge comparison and rerun from the record. M01 in
the current programme concerns networks. Keep these outcomes distinct.

| Check | Evidence |
|---|---|
| M04 · LIN-01 | Shuffle the three training points in [the unscaled fixture](jrt-v3-design.md#83-fitting-and-using). Check the coefficients, train MSE and prediction 11 at 4. Count zero optimiser constructions, training steps and trainer callbacks. |
| M04 · RUN-01 | Independently build the three-feature full-rank housing design with training-only statistics. Compare with a separate least-squares reference on that design. Verify one keyed price per held-out house after reload. |
| M05 · LIN-02–04 | Full-batch SGD from zero at rate 0.1, no momentum, 1,000 updates. Compare with QR under the same split and objective. Ridge uses mean loss, slope-only λ = 2/3 and prediction 8. Changing D's reference to 1,100 may affect only evaluation. |
| M06 · Original M1 | From a notebook, retain the effective declaration and folder record. Reconstruct a fresh run from that record, refit both ridge paths and compare partition, design, penalty convention, keys, predictions and scores. Verify failure recording separately. Reload and checkpoint continuation have their own checks. |

Use float64 and the fixture's absolute limits of `1e−10` for the direct
comparison and `1e−4` for the iterative one. Verify actual precision first.
Exercise the SGD and slope penalty required by the fixture even though
the example selector deadlines alone would miss them.

### Checks on reuse

These agreed controls strengthen the related work without introducing new
catalogue IDs. The examples are targets until evidence is recorded.

| When | Deliberate change | Expected observation |
|---|---|---|
| M01 | Reverse complete records for s1 and s2 A→B and s3 A→C. | Preserve event IDs and associations behind two binary links and counts 2 and 1. Reject a repeated role name at the M01 boundary, allow a loop using distinct roles, and identify an unknown endpoint only after binding. |
| M02 | Use an alias for trainer with NEG-07. Mutate a nested option and replace a registration after validation in separate checks. | Canonical and alias selectors enforce the same rules. A caller's edit cannot alter the owned snapshot. A replaced implementation cannot run under the old resolution. |
| M02 | Replace the immutable housing declaration with a narrower model. Try an invalid replacement separately. | The valid variant changes only the requested widths, the original remains usable and neither edit writes to the registry. |
| M03–05 | Inspect before starting a stream. Use three items with batch size two across two epochs. | Expected first occurrence and tail behaviour survive. Compare to an independent schedule as well as a second preparation. Direct job training hooks deliberately raise if called. |
| M04–07 | Reorder the [housing layouts](jrt-v3/Worked-example/README.md) and separately change only hidden widths. | Compare keyed membership, fitted statistics and answers for the layout change. Compare inputs, transforms, settings and evaluation keys for the width change. Predictions may change with width. |
| M04 | Compare retaining keyed prices with recomputing them from the selected fit. Repeat with an input stream that cannot be reopened. | Check [prediction availability](#prediction-availability) before cleanup and after reload. |
| M05 | Change invalid padded values and mask an entire group. | For errors 0, 2 and masked 1,000, count 2, MAE 1, RMSE √2, unchanged gradients. A skip consumes records without counting a completed step. Fail an entirely skipped finite epoch. |
| M06–07 | Insert observational validation. Resume latest after scores 4, 2, 2, 3. | Subsequent training and scheduled selection agree. Latest is epoch 4 and best is epoch 2. Independently rescore the selected export. Retain a best state between periodic saves. |
| M07 | Supply identical feature order encoded under another training mean. | Reject the incompatible transform. Decode a compatible 0.5 exactly once to CAD 425,000. |
| M08 | Reorder the vocabulary with its logits. | Preserve named probabilities and the winning class. Check p(7) = 1/2 and NLL = ln(2) in the controlled fixture. |
| M09 | Remove a requested station from both streams, then try replacing it while preserving counts. Reverse directed messages separately. | Check [independent coverage](jrt-v3-design.md#the-population-to-account-for), the empty-station rule and the four incoming IDs for D. Vary batch order and match both population scores. |
| M10–11 | Double identical generated interior points. Query three field points in one system. | The inverse example uses 16 initial, 16 boundary and 32 interior observations plus 256 generated points. The controlled sum stays 30. Score the coefficient once. |
| M12 | Interrupt an inner update and interrupt checkpoint publication separately. | Neither a partial logical step nor an incomplete snapshot replaces the valid state. Run a generic interrupted write in M06, then use the real GAN for SAVE-02. |
| M13–14 | Inject known noise and overshoots after agreeing the transition convention. Insert independent evaluation and interrupt after step 4,000. | Check drift, reflection across repeated overshoots, chain continuity and the exact next transition. Preserve first-difference evidence. |

### Deferred declaration checks

The [M02 controls](#m02-coverage-on-2026-12-29) use signatures for later
components. Check these cases with the real registrations before closing
the [owning milestones](jrt-v3/Specifications/JRT-v3-phase-4-implementation-plan.md).

| When | Control and expected result |
|---|---|
| M04 · `random` | Accept the housing split. Reject a negative validation fraction at `/data/split/validation` before construction. Include a case where the fractions still sum to one. |
| M04 · First preparation | Edit caller-owned nested mappings after validation. The prepared study must retain the validated requests and transforms. If preparation accepts standalone `Request` or `Representation` objects, revisit [who owns their mappings](guides/experiment.md#edit-a-copy) before relying on them. |
| M10 · `stratified` | Accept the forward heat allocation of 32 initial and 32 boundary observations. Reject a null `/data/sampler/per_batch` before construction. Hold the 256 generated coordinates separate in both cases. |

### Prediction availability

Use the [retention decision](jrt-v3-design.md#prediction-retention-and-recomputation)
as a complementary control for the housing path. Keep the Phase 2 examples
and acceptance evidence intact. The [execution option](guides/experiment.md#fit-a-housing-study) leaves
the YAML schema unchanged.

1. **Before the choice.** Compare a replayable source with a one-use stream
   lacking a durable copy. Inspection must identify the limitation before
   outputs are discarded, without advancing either stream. Distinguish
   checks deferred until binding from known limitations.
2. **After cleanup.** With the same selected fit, compare retained predictions
   and regenerated answers by house ID, value, validity and unit. In both
   runs check coverage, scores and the recorded choice. If predictions
   were streamed away, require an explanation of their absence.
3. **Remove inputs and references separately.** Without the original inputs,
   retained predictions remain inspectable but a fresh inference on those
   cases may be impossible. Without references, the same inputs can still
   yield predictions. Verify that a new error calculation needing those
   references is reported as unavailable. Previously recorded scores remain
   available in either case.
4. **Extend with each consumer.** [M07](#m07-verification-on-2026-12-29)
   checks the selected state and fitted transforms against the original evaluation. At M12–M13 check stochastic
   regeneration with the recorded sampler and randomness. Keep RUN-04's
   independent scoring from exported predictions.

## 4. Implemented and planned work by layer

The following is a source and test index. The [verification dates](#5-testing-by-kind)
distinguish existing test coverage from checks executed on the reviewed checkout.

### Layer 0 utilities

The [architecture checks](../tests/architecture.py) protect four independent
leaves from JRT imports. Three are utilities. The fourth is `datamodel.attribute`.

| Module | Existing checks | Later work |
|---|---|---|
| [Registry](../src/jrt/utils/registry.py) | [Registration and replacement](../tests/utils/test_registry.py), [discovery and lookup](../tests/utils/test_registry_discovery.py), [resolution and builds](../tests/utils/test_registry_build.py) | Exercise application registries with their real factories. |
| [Schema](../src/jrt/utils/schema.py) | [Nested validation, rule ownership and diagnostics](../tests/utils/test_schema.py) and [component options](../tests/experiment/test_validation.py) | Verify value constraints with each new registration. |
| [Hashing](../src/jrt/utils/hashing.py) | [Configuration fingerprints and file digests](../tests/utils/test_hashing.py) | Check ordered semantics and separate snapshot, partition and mapping identities in M04–M06. |

Defer `utils/parallel.py` until a CPU workload shows BLAS thread contention.

### Layer 0 data model

The [public package](../src/jrt/datamodel/__init__.py) implements the
following examples from the [walkthrough](guides/datamodel.md). Read
them in teaching order. See [the design](jrt-v3-design.md#3-layers-and-the-tree)
for the difference between layer and dependency depth.

| Review | Invariant to trace | Tests to run |
|---|---|---|
| 1. [Attribute](../src/jrt/datamodel/attribute.py) | An ordinal attribute keeps its declared ranking even if the caller clears the list of levels. | [`test_ordinal_levels_are_owned_and_checked_without_sorting`](../tests/datamodel/test_attribute.py) |
| 2. [Table](../src/jrt/datamodel/table.py) | Every item has an identity. By default two equal rows have distinct indices. An explicit key names distinct columns in lookup order. | [`test_table_owns_names_and_derives_roles_in_order`](../tests/datamodel/test_table.py) and [`test_index_distinguishes_equal_rows_and_result_does_not_alias_source`](../tests/datamodel/test_access.py) |
| 3. [Dataset](../src/jrt/datamodel/dataset.py) | A static archive may contain a time-varying table. Inspect the item, columns and key without scanning observations. | [`test_archive_description_needs_no_observations`](../tests/datamodel/test_dataset.py) |
| 4. [Access](../src/jrt/datamodel/access.py) | A missing key raises `KeyError`. A repeated matching key raises `ValueError` even when the first match looks valid. | [`test_sparse_keys_do_not_require_cartesian_coverage` and `test_duplicate_key_never_selects_a_winner`](../tests/datamodel/test_access.py) |
| 5. [Network and Tree](../src/jrt/datamodel/network.py) | Links have their own identity. A triangle and an isolated node have the right edge count for a tree but fail connectivity. | [`test_parallel_journeys_directed_loops_and_isolates` and `test_tree_needs_more_than_an_edge_count`](../tests/datamodel/test_network.py) |
| 6. [Grid, Field and Geometry](../src/jrt/datamodel/spatial.py) | Field arrays cover the ordered grid. A coastline needs only ordered positions. | [`test_full_check_descends_every_branch` and `test_field_and_open_polyline_without_dummy_measurements`](../tests/datamodel/test_spatial.py) |

**Where checks happen**

- Construction snapshots declarations and checks references. The
  [inspection tests](../tests/datamodel/test_inspection.py) exercise
  notebook and terminal summaries without a scan. Only observations
  can establish whether explicit keys are unique or a declared count holds.
- `bind()` borrows already accessible sources. The caller keeps them open,
  repeatable and stable during each operation. The implicit row index
  identifies an item within that snapshot. Independently reordering
  one column can break alignment even when lengths match.
- `items()` scans in source order. `at()` can stop at a requested row index.
  An explicit lookup scans for a second match. The bound dataset's
  `check()` validates individual parts before relationships and stops
  at the first violation. See
  [binding, validation and retrieval](datamodel-guide.md#binding-validation-and-retrieval).

**Current limits and deferred checks**

| Need | What remains open |
|---|---|
| Read a dataset from a location | A caller currently supplies open sources. File adapters, packed array mappings, YAML round trips and provenance need separate checks. |
| Read one image and its label | A [table](guides/datamodel.md#one-image-per-item) can hold both. A [grid view](guides/experiment.md#recover-named-pixels-from-a-grid) can group named scalar columns. Independent source alignment and variable clip lengths remain open. |
| Extend spatial coverage | The package handles uniform point samples and open polylines. General meshes, tensor bases and interpolation need a concrete consumer. |
| Interpret units or time | Unit strings and temporal attributes describe the source. Automatic conversion, calendar arithmetic and study-specific eligibility require separate decisions. |
| Transform observations | A [supplied function](guides/experiment.md#apply-a-function-to-keyed-observations) can consume eligible values by key. Multi-step planning, population reductions and complex values remain open. |

### Direct fit across layers

| Consumer | Implemented check |
|---|---|
| [Numerical QR](../src/jrt/maths/linalg.py) | [Merge reduced systems](../tests/maths/test_linalg.py) across unequal chunks and a separate reduction tree. Reject lazy conversion, unsupported precision and insufficient rank. |
| [Finite housing reader](../src/jrt/data/__init__.py) | [Check CSV structure, concrete values and partitions](../tests/data/test_housing.py) before fitting training coordinates. |
| [Linear fit](../src/jrt/ml/__init__.py) and [price evaluation](../src/jrt/evaluation/__init__.py) | [Check coverage independently](../tests/evaluation/test_prices.py) of both reference and prediction streams. Accumulate sums and counts across batches. |
| [Preparation](../src/jrt/experiment/preparation.py) and [inference](../src/jrt/experiment/fitted.py) | [Check both sources, one-use jobs and reloaded answers](../tests/integration/test_housing.py). |

### Iterative linear fit across layers

| Consumer | Implemented check |
|---|---|
| [Reader](../src/jrt/data/__init__.py) | [Verify partition order and seeded permutations](../tests/data/test_housing.py) with one masked tail per epoch. |
| [Transition](../src/jrt/ml/training.py) and [NNX backend](../src/jrt/ml/_nnx.py) | [Compare gradients and state](../tests/ml/test_training.py) with padding, invalid input, nonfinite candidates and full masks. |
| [Adapter](../src/jrt/experiment/preparation.py) | [Run the same comparison](../tests/integration/test_housing.py) through both procedures. Record data error separately from the penalised objective. |

### Housing MLP across layers

| Consumer | Implemented check |
|---|---|
| [Fitted mappings](../src/jrt/representation/__init__.py) | [Exclude held-out cities](../tests/data/test_transforms.py) and inspect the expanded columns before training. |
| [Dense model](../src/jrt/ml/network.py) | [Check independent gradients, Adam state and numerical precision](../tests/ml/test_training.py). |
| [Selected export](../src/jrt/experiment/fitted.py) | [Verify validation selection, incompatible transforms, recovery and raw inference](../tests/integration/test_housing_mlp.py). |

### Layer 3 host runner

| Boundary | Working check | Later work |
|---|---|---|
| [Execution](../src/jrt/run/execution.py) | [Solve once, evaluate, export, close and report failures](../tests/run/test_execution.py) | Repeat interruption with GAN substeps in M12. |
| [Trainer](../src/jrt/run/trainer.py) | [Count exhausted epochs, completed steps, updates, draws and skipped consumption separately](../tests/run/test_trainer.py) | Retain [validation and recovery checks](../tests/recovery/test_continuation.py) as further models use the host. |
| [Records](../src/jrt/run/records.py) | [Observe read-only progress in memory](guides/run.md#inspect-a-finite-loop) | Compare the [local run record](../src/jrt/experiment/record.py) with later logging backends. |

### Work beyond the first consumers

Preserve these earlier goals as later checks. Each needs a named use and
its own evidence. None is an extra prerequisite for M00.

| Area | What would establish reuse |
|---|---|
| Layer 0 mathematical primitives | QR and SVD serve different needs. Check known subspaces and reconstruction, merged moments and circular reduction. Compare the six historical domain sampling methods when their implementations are available. |
| Layers 0 and 2, large SVD inputs | For a first [out-of-core use](jrt-v3-design.md#75-splits-and-fitted-statistics), compare a chunked fit with a small reference using the same centring, rank and weighting. Check coordinate recovery, subspace and reconstruction error. Measure peak memory on a larger case before claiming scalability. |
| Layer 1 physical operations | Check angle conventions, a non-unit vector round trip, the antimeridian and area versus angular sampling. |
| Layer 1 plotting | Reproduce the class contrast with keyed values, panel-local means, scales and configured camera angles. Verify values before adding marks or presets. |
| Layer 2 readers | Preserve the `(7, 1)` reading of 282 K from the [access test](../tests/datamodel/test_access.py). Compare a window to its original frames. Check indexed and whole-array reads, optional formats and [worker portability](jrt-v3-design.md#77-where-it-runs) when needed. |
| Layers 2–4 | Register a compatible study component without changing the host. Retain the same selection and record across logging backends. A later search trial must identify the effective settings for its run. |
| Layer 5 research | The researcher owns project-specific evidence. The [external reproduction](jrt-v3-design.md#87-external-reproduction) has its own scope outside the 64 cases. |

## 5. Testing, by kind

### M08f verification on 2026-12-29

**Tier 1 · `c5f8ea5` plus uncommitted M08f work.** The first reader test
failed with `KeyError: 'house_id'`. [Batching](../src/jrt/data/__init__.py)
now carries the requested keys. The original M08f reader,
`LabelledImages`, used a bound table, a declared grid view, a catalogue
split and a class mapping. [ClassBatches](../src/jrt/data/classification.py)
now also accepts native indexed attributes. The [reader tests](../tests/data/test_images.py) check digit
and drawing catalogues. Reversing storage preserved the images for
B, A, B and their logit positions 0, 4, 0. Class 9 had no training
members and retained position 1. The last real zero and padded zero had
mask `(True, False)`. Restoring after prefetch yielded B exactly once.

The [transcript](evidence/2026-12-29-m08f/transcript.txt) records failures,
13,128 occurrence checks, 7,782 restored cursors and 14 injected faults.
The controlled CPU layers passed 366, 24, 48, 36 and 161. CPU and CUDA
passed 635 each. A fresh checkout with the implementation overlaid and
its offline CPU wheel passed 635 each. The final test-only adjustments
were checked separately against the checkout and wheel.

The [selector check](../tests/experiment/test_classification.py) passes
the integer targets to the original-logit loss. Production validation
still reports `REGISTRY_OPTION` for `cnn`. The
[ledger](evidence/2026-12-29-m08f/acceptance-ledger.csv) retains 34 passed,
30 unrun including RUN-03, zero failed and zero blocked. All 15
[CFG-02 variants](evidence/2026-12-29-m08f/configuration-variants.csv)
passed. M08f adds no acceptance case.

### Review of dataset assumptions

**29 December 2026 · Source review and isolated probes.** The
[dataset independence rule](jrt-v3-design.md#keep-dataset-choices-in-declarations)
applies from the first consumer. The table records findings **before**
the [alignment changes](#alignment-and-handbook-verification). At that point
the existing housing tests still passed.

| Boundary | Evidence and consequence | Required counterexample or check |
|---|---|---|
| [Evaluation](../src/jrt/evaluation/__init__.py) | `masked_scores` silently reports CAD when the caller omits units. `evaluate` rejects the same scalar comparison with a different key name or unit. [Metric registrations](../src/jrt/experiment/components.py) also restrict RMSE and MAE to CAD. | Supply units and keys from the answer declaration. Preserve missing, duplicate and mismatched-unit failures while changing the declared unit consistently. |
| [Reading](../src/jrt/data/__init__.py) | `project` requires `house_id` before binding. `Housing.read` assigns field meanings and units in code. Raw inference and rescoring call the same projection. | Bind the source catalogue first. Repeat the same numerical study with unrelated logical key and field names, including an incompatible binding. |
| [Assembly](../src/jrt/experiment/preparation.py) | With only a controlled model registration the image declaration validates, then preparation rejects the dataset for lacking a housing adapter. [Compatibility](../src/jrt/experiment/compatibility.py) and the factory checks encode the price workflow. | Assemble from the declared roles. Keep the check that rejects a replaced factory with an incompatible adapter before any source read. |
| [Export](../src/jrt/experiment/fitted.py) and [records](../src/jrt/experiment/record.py) | The versioned price artifacts, layout IDs and fitted transform records encode the housing contract. Changing their meaning in place would invalidate recovery evidence. | Check old artifacts independently of any new format. Preserve exact reload and next-update checks. |

The [supervised step](../src/jrt/ml/training.py) assumes a matrix and
floating scalar responses. This limits the supported method separately
from dataset naming. The classifier transition remains open.

### Review before consolidation

**29 December 2026 · `6cd50f6` with the tutorial fixes later committed
as `021cfdb`.** The CPU suite passed 643 tests. The following independent
probes identified two unresolved defects and several design constraints.
They provide software evidence only. No CNN was trained and RUN-03 remains
unrun. See the [alignment transcript](evidence/2026-12-29-alignment/transcript.txt)
for the preceding checks and the [M08f ledger](evidence/2026-12-29-m08f/acceptance-ledger.csv)
for acceptance status.

**Two defects to reproduce first when implementation is delegated**

1. [Run identity](../src/jrt/experiment/record.py) omitted relevant source
   semantics. Use the [bound table fit](guides/experiment.md#fit-a-scalar-response-from-a-bound-table)
   on the 640 worked sales. Reversing storage preserved all 64 held-out
   predictions. Changing the area unit from m² to km² blocked prediction
   and rerun. Changing only the declared meaning from floor area to
   parcel area left the identity equal and the rerun succeeded. A change
   of part name alone was also invisible. Decide when two bound quantities
   count as equivalent before choosing a comparison rule.
2. [Class validation](../src/jrt/experiment/compatibility.py) checked the
   requested vocabulary but missed a contradictory reference. Use the
   [controlled ten-output registration](../tests/experiment/test_classification.py)
   and supply catalogue metadata for both `digit` and quantitative pixel
   `6x13`. Retain the `digit` request and change only the paired reference
   to `6x13`. Validation passed without any factory call. The pixel
   cannot supply a [class index](../src/jrt/representation/classification.py).

**Controls for the design discussion.** Use the [MNIST tutorial binding](../tests/real_data/test_mnist.py)
and the [two-layout check](../tests/real_data/test_image_batches.py).
The review used the first seven records of each archive member, keyed
by member and original row. Only the seven training records contributed
to the statistics below. Each perturbation was isolated in memory.

| Question | Observation |
|---|---|
| Which population and axes? | The mean over the seven training images was 30.1857. Counting one zero-padded slot gave 26.4125. Counting the first image twice gave 30.8010. Across images, 420 of 784 individual pixel positions had zero variance. These values illustrate different reductions, with no scaling policy selected. |
| Does shape establish correspondence? | A declared reversal of the two axes preserved the 28 × 28 shape and keys. Comparing by array position without remapping changed 260 entries in training image 0. Its `6x13` value is 3 and `13x6` is 0. |
| Can a statistic disclose a withheld value? | Withhold `6x13` in training image 0 and change only that value from 3 to 0. Subtracting the full image mean changed all 783 visible inputs. Subtracting the visible mean changed none. The objective still needs the withheld value. |
| What already works without class labels? | A supplied [Application](../src/jrt/representation/application.py) separated visible readings from the held-out value. A [stream](../src/jrt/data/stream.py) delivered rows 0, 3, 0 in order without digit labels. The callable handled component selection. Eligibility at attribute level alone cannot enforce that selection. |
| Is masking the loss sufficient? | With ten uniform logits and a shared bias, one padded row of NaNs left the masked mean loss at ln(10) but made all ten bias gradients nonfinite. Masking inputs to the loss as well restored the original gradient exactly. This was an isolated [logit loss](../src/jrt/ml/__init__.py) probe. |

**Current limits.** The default `digit_probabilities` declaration still
lacks a CNN registration. Supplying just a controlled model registration
passed validation but [preparation](../src/jrt/experiment/preparation.py)
required a scalar regression adapter. The [trainer](../src/jrt/ml/training.py)
requires a matrix and floating scalar targets. [ClassBatches](../src/jrt/data/classification.py)
produces unscaled float32 inputs, int32 class positions and a Boolean
mask. Preserve these distinctions during [consolidation](#next-behaviour).

### Alignment and handbook verification

**29 December 2026 · Tier 1 · `c5f8ea5` plus the local M08f and alignment changes.**
The [verification transcript](evidence/2026-12-29-alignment/transcript.txt)
records the failures, scope and tested environments. The current reader
accepts [native indexed values or grid views](../tests/data/test_images.py).
Both paths recovered all 10,976 values and the labels from the 14 actual
MNIST previews in the [supplementary check](../tests/real_data/test_image_batches.py).
A repeated occurrence retains its position. Neither a paired reference
nor a catalogue partition may enter the predictors.

The [scalar fit](guides/experiment.md#fit-a-scalar-response-from-a-bound-table)
predicted 11 K by integer key on an independent catalogue. Reload and
rescore retained the unit. Changing the input unit from metres to
kilometres failed before prediction. The [MLP check](../tests/integration/test_housing_mlp.py)
also rejected incompatible restart and continuation. A [linear resume](../tests/recovery/test_continuation.py)
reproduced the saved state with refitting disabled. See the
[migration table](jrt-v3-design.md#migrating-names-from-the-original-design)
for changed calls.

The CPU, CUDA, isolated CPU checkout and offline CPU wheel each passed
643 tests. All 16 separate data checks passed. The
[handbook](../CONTRIBUTING.md#verify-the-research-handbook) built with
warnings treated as errors. All 426 executable examples and the 49
tutorial code cells ran, including the deliberate invalid label.
The [workflow](../.github/workflows/checks.yml) has been checked locally.
Remote CI and publication remain unverified. The
[M08f ledger](evidence/2026-12-29-m08f/acceptance-ledger.csv) remains
at 34 passed and 30 unrun. No Phase 3 case was added. The subsequent
[review](#review-before-consolidation) changed the order of work before M08g.

### M08e verification on 2026-12-29

**Tier 1 · `7df7645` plus uncommitted M08e work.** The first
[operation test](../tests/representation/test_application.py) failed
to import `Application`. The [implementation](../src/jrt/representation/application.py)
now applies a supplied function to one finite table. For requests B, A, B,
the same temperature column in two roles gave −4, +3 and −4 K. Reversing
the rows and changing a withheld revision preserved all inputs and results.
Identical declarations can describe different parts. The expanded tests
first failed because the rule lacked the part name. Denying a single
dependency now prevents all scans and calls for the block.

The [transcript](evidence/2026-12-29-m08e/transcript.txt) covers 23,328
independent occurrence comparisons, 324 permission refusals, nine
injected faults and a registered NumPy function. CPU layers passed 366,
24, 38, 36 and 160 tests. CPU, CUDA, the fresh checkout with the changes
applied and the offline CPU wheel each passed 624. The separate
supplementary tests passed 15.

M08e adds no Phase 3 case. The [ledger](evidence/2026-12-29-m08e/acceptance-ledger.csv)
keeps 34 passed, 30 unrun and zero failed or blocked. All 15
[configuration variants](evidence/2026-12-29-m08e/configuration-variants.csv)
passed. The digit reader and CNN remain open. RUN-03 is unrun.

### M08d verification on 2026-12-29

**Tier 1 · `5aca473` plus uncommitted M08d work.** The first
[CLS-03 test](../tests/representation/test_grid.py) failed to import
`GridView`. The [implementation](../src/jrt/representation/grid.py)
retains the native declaration, grid, destination table and immutable
maps. All [784 named pixels](evidence/2026-12-29-m08d/pixel-map.csv)
matched the independent destination values and recovered by source
name. Omitting the map failed before any scan or inference call.
The [selector tests](../tests/experiment/test_classification.py) first
reported an unknown `grid`. The real selector now resolves and rejects
unavailable channels. A direct factory check caught duplicated channels
collapsing into one. It now rejects them before mapping.

The [transcript](evidence/2026-12-29-m08d/transcript.txt) records
all 720 rectangular permutations, six fault checks and the environment.
CPU layers passed 366, 16, 38, 36 and 160 tests. CPU, CUDA, a fresh
clone with the changes applied and the offline CPU wheel each passed
616 tests. The separate supplementary suite passed 15. Restoring
the tutorial's transposed image with its original map displaced
260 values. The declared inverse restored every value.

The [ledger](evidence/2026-12-29-m08d/acceptance-ledger.csv) records
34 passes, 30 unrun and no failures or blocked cases. All 15
[CFG-02 variants](evidence/2026-12-29-m08d/configuration-variants.csv)
passed. The production declaration still needs `digits` and `cnn`.
RUN-03 remains unrun.

### Legacy Linen checks for M08g

**Historical reference · 29 December 2026.** The researcher identified
this as an early exploratory implementation. It sets no design requirements
for v3. The earlier Linen
networks include MLPs and transformer blocks. Adjacent modules supply
spatial pooling and normalisation. The inspected snapshot contains
no convolutional network. The [isolated checks](evidence/2026-12-29-m08d/linen.txt)
passed 229 legacy tests with 168 warnings. The first promoted warning
was a complex-to-real cast in the WIRE initialiser.

The legacy dense output preserved both spatial axes. M08g needs one
logit vector per image. The researcher still chooses the head and
pooling. In a training-mode BatchNorm probe, changing only a padding
value changed a valid output and the running mean. If using a layer
that mixes items, check these effects before reducing the loss. The
current NNX path and [training decisions](jrt-v3-design.md#decisions-needed-by-particular-consumers)
remain unchanged.

### M08c verification on 2026-12-29

**Tier 1 · `15dad7b` plus uncommitted M08a–c work.** The first
[attribute test](../tests/datamodel/test_attribute.py) failed on the
unknown `axes` keyword. Omission and `axes=()` now give scalar shape
`()`. The same reading on a one-component axis requires shape `(1,)`.
Both declarations kept two entries in a two-item table. A different
name of the same length failed before binding. A second failure exposed
one shared preview for tables with different lengths. [Inspection](../tests/datamodel/test_inspection.py)
now shows both declarations and each attribute's axis order.

The [access tests](../tests/datamodel/test_access.py) checked keyed
row and column reads, projection, ragged arrays, typed labels and
non-finite values in borrowed NumPy storage. In a square control, both
layouts passed the same structural check while component `(0, 1)`
changed from 2 to 3. CLS-03 was still open at this point.

The [transcript](evidence/2026-12-29-m08c/transcript.txt) records the
enumeration, fault checks and verification settings. CPU layers passed
366, 4, 38, 36 and 158 tests. CPU and CUDA each passed 602 tests,
as did the fresh clone with the changes applied and its offline CPU wheel.
The separate real-data suite passed 14. All 15
[CFG-02 variants](evidence/2026-12-29-m08c/configuration-variants.csv)
passed. This work adds no acceptance case. The [ledger](evidence/2026-12-29-m08c/acceptance-ledger.csv)
retains 33 passes and 31 unrun with the original revision IDs.

### M08b verification on 2026-12-29

**Tier 1 · `15dad7b` plus uncommitted M08a and M08b work.** The
[two-accuracy check](../tests/experiment/test_classification.py) first
failed with `CONFIG_SHAPE` at `/tol`. With only the schema change,
accuracy still resolved to zero. The [resolver](../src/jrt/experiment/resolution.py)
now uses the declared experiment value for components that opt in.
For probabilities 4/15 and 3/15, the second class earned 0.5 at
`tol=0.1` and zero with an explicit `tol=0`. The default winner and log
loss stayed fixed. [Nested checks](../tests/experiment/test_validation.py)
also caught a parent seeing the child's old default. A finite integer
outside float range exposed an overflow in the comparison. Both defects
were corrected and retested.

The [QR control](../tests/integration/test_housing.py) saved both
declarations and effective values and produced identical fits, keyed
prices and metrics. The [transcript](evidence/2026-12-29-m08b/transcript.txt)
records 2,560 score checks, five deliberate faults and regression runs.
CPU layers passed 348, 4, 38, 36 and 158 tests. CPU and CUDA each passed
584 tests, as did the fresh clone with the changes overlaid and its
offline CPU wheel. The separate real-data suite passed 14. All 15
[CFG-02 mutations](evidence/2026-12-29-m08b/configuration-variants.csv)
passed. This work adds no acceptance case. The [ledger](evidence/2026-12-29-m08b/acceptance-ledger.csv)
retains 33 passes and 31 unrun. CLS-03 and RUN-03 remain open.

### M08a verification on 2026-12-29

**Tier 1 · `15dad7b` plus uncommitted M08a work.** Started with the
[label permutation](../tests/evaluation/test_classification.py). The
first run failed importing `accuracy`. The [mapping](../src/jrt/representation/classification.py)
retains typed catalogue levels and a separate logit order, including
classes with no training examples. It rejects unordered inputs. The
[worked example](guides/experiment.md#score-labelled-class-probabilities)
shows how to inspect coverage and score a tie.

| Case | Observed result |
|---|---|
| CLS-01 | [Named probabilities](evidence/2026-12-29-m08a/probabilities.csv) summed to 1. Class 7 had probability 0.5000000000000001, accuracy 1 and negative log likelihood 0.6931471805599452. |
| CLS-02 | Class 7 moved to column 0. Every named probability, winner and host score stayed fixed. [Validation](../tests/experiment/test_classification.py) rejected nine outputs for ten classes before construction. [JAX cross-entropy and gradient](../tests/ml/test_classification.py) matched the original-logit reference on both backends. |

The [transcript](evidence/2026-12-29-m08a/transcript.txt) records controls,
faults and limits. All five CPU layers passed (348, 4, 38, 36, 153).
The controlled CPU and CUDA suites each passed 579 tests, as did a fresh
clone with the changes overlaid and its offline CPU wheel. The separate
real-data run passed 14. The [ledger](evidence/2026-12-29-m08a/acceptance-ledger.csv)
has 33 passes, 31 unrun, zero failed and zero blocked. All 15
[configuration variants](evidence/2026-12-29-m08a/configuration-variants.csv)
passed separately.

The four class components are registered. Only the validation controls
supply `digits`, `grid` and `cnn` metadata. No classifier ran. CLS-03 and
RUN-03 remain open, including real training, coverage reporting and
fitted export. [M08b](#m08b-verification-on-2026-12-29) covers experiment-level
tolerance. Recovery behaviour and the Phase 3 limits are unchanged.

### Supplementary dataset checks

**29 December 2026 · Notebook execution on `6cd50f6` with local fixes.**
Starting in `notebooks/` previously missed the available MNIST ZIP.
Both tutorials now locate `docs/jrt-v3` by searching the working directory
and its parents. The [data model tutorial](../notebooks/tutorials/01_datamodel.ipynb)
catches the expected rejection of `"5"` and accepts `5`. Its declaration
sections also ran without opening the archive. The saved ridge error
came from an interpreter missing NumPy. Both procedures and refits
passed in Conda `jrt`.

All 49 code cells ran from the repository root, `notebooks/` and
`notebooks/tutorials/` in fresh kernels. The [checker](check_notebooks.py)
failed on an injected unrelated exception even with a `raises-exception`
tag. The [label check](../tests/real_data/test_mnist.py) compares the
offline example with the original CSV string. The CPU suite passed 643
tests and the separate data suite passed 17. No acceptance case changed.

**M08f update.** The [image batch check](../tests/real_data/test_image_batches.py)
uses the tutorial's two bound tables. Within the verified archive each
address includes the member and original row index. The shared reader
matched the preview for 14 labels and 10,976 pixels after reversing storage.
Each final block contained three valid images and one padded position.
All 16 supplementary tests passed separately. This check uses small
excerpts, with no classifier training or research evaluation.

**M08d update.** The [15th check](../tests/real_data/test_mnist_view.py)
uses the new grid view on the tracked MNIST snapshot. See the
[M08d results](#m08d-verification-on-2026-12-29) and keep the earlier
counts below with their original revision.

**29 December 2026 · M00–M07, where applicable.** Run
`python -m pytest tests/real_data -v` from the checkout. The
[14 checks](evidence/2026-12-29-supplement/pytest.txt) use the tracked
files directly. The default suite keeps its 565 tests and the M07 ledger
stays at 31 of 64 cases. These are software checks. No real-data fit,
scientific evaluation or M08 classification is included.

| Source | Observations checked | First unread offset | Recovered | Valid final batch |
|---|---:|---:|---:|---:|
| Boston, 14 columns | 506 | 192 | 314 | 58/64 |
| Bankruptcy, 96 columns | 6,819 | 192 | 6,627 | 35/64 |
| MNIST training, 785 columns | 60,000 | 192 | 59,808 | 32/64 |
| MNIST test, 785 columns | 10,000 | 192 | 9,808 | 16/64 |
| Three JPEG files | 3 | 2 | 1 | 1/2 |

The [record checks](../tests/real_data/test_records.py) reverse physical
order, preserve the 95 bankruptcy headers with leading spaces, compare
numeric column order with NumPy and reject duplicate keys and ragged
columns. CSV positions identify occurrences within the exact source
snapshot. The [digit check](#independent-digit-check) compares all 70,000
rows by key and recovers the first training digit. The undeclared transpose
changed 260 values, first at `5x24` (0 to 55). JPEGs are identified by name,
size and content. The owner will decide on geometry, views and transforms
when an image study needs them.

The [reader checks](../tests/real_data/test_recovery.py) use one finite
in-memory stream per source. A fresh process matches the remaining bytes,
keys, masks, host progress and final reader state. A changed fingerprint
is rejected before requesting a batch. This exercises the reader and host
without attaching a model. The [Boston binding checks](../tests/real_data/test_binding.py)
verify that the current QR, SGD and MLP declarations reject a missing
`house_id`. The agreed Boston study still needs an observation identity,
predictors, response, units, partitions and evaluation from the researcher.
See the [verification record](evidence/2026-12-29-supplement/transcript.txt)
for the test environment, isolation and limits.

### CPU and GPU verification on 2026-12-29

**Tier 1 · `v3-layer0` at `a5ba5d2`.** Only the three JPEGs changed
after M07 (`822cce4`). The [transcript](evidence/2026-12-29-gpu/transcript.txt)
records the initial CUDA failure, installation, commands and comparisons.
The [device check](evidence/2026-12-29-gpu/device.txt) identifies an
i9-13980HX and RTX 4080 Laptop GPU with driver 620.85.02 and CUDA 13.5.
The [Conda jrt environment](evidence/2026-12-29-gpu/environment.txt)
retained all established pins. JAX placed both float32 and float64
[compiled products](evidence/2026-12-29-gpu/gpu/probe.txt) on CUDA device 0.
NumPy still handles QR and materialised host batches. Forcing CUDA selects
the JAX backend for numerical operations that use it.

| Fresh process | Layers 0–3 passed | Layer 4 passed | Full suite passed | Exact MLP restores from step 8 |
|---|---|---:|---:|---:|
| [CPU, defaults](evidence/2026-12-29-gpu/cpu-post/pytest.txt) | 348, 1, 31, 36 | 149 | 565 | Intermittent before reboot |
| [CUDA, defaults](evidence/2026-12-29-gpu/gpu/pytest.txt) | 348, 1, 31, 36 | 148 of 149 | 564 of 565 | Results differed |
| [CPU, highest matrix precision](evidence/2026-12-29-gpu/cpu-highest/pytest.txt) | 348, 1, 31, 36 | 149 | 565 | 1 of 6 |
| [CUDA, highest matrix precision](evidence/2026-12-29-gpu/gpu-highest/pytest.txt) | 348, 1, 31, 36 | 149 | 564 of 565 | 3 of 6 |
| [CPU, highest and CPU 0 only](evidence/2026-12-29-gpu/cpu-single/pytest.txt) | 348, 1, 31, 36 | 149 | 565 | 6 of 6 |
| [CUDA, highest and live autotuning off](evidence/2026-12-29-gpu/gpu-no-tuning/pytest.txt) | 348, 1, 31, 36 | 149 | 565 | 6 of 6 |

**Two distinct failures.** Under default CUDA precision, epoch 1 validation
RMSE was CAD 42,028.97 versus CAD 42,048.74 from NumPy. Holding the export
and encoded batch fixed, [53 of 64 prices](evidence/2026-12-29-gpu/gpu/precision.json)
missed the float32 limit. Recomputing with `highest` reduced that count to
zero. A separate full run with `highest` missed the exact reload assertion
for H0115 by CAD 0.00706. Small numerical errors still fail exact replay.

The [repeated restores](evidence/2026-12-29-gpu/replay.json) used six new
processes per parent. The state and inputs before step 9 matched. The first
observed differences after that update included CPU kernel entry [126, 58]
and GPU bias entry [38]. A [standalone CPU product](evidence/2026-12-29-gpu/dot.json)
gave two distinct answers for identical operands, differing only in rows
126 and 127. One logical CPU removed the observed variation. Disabling
live autotuning removed the observed GPU variation. These controls bound
the claim to the tested settings and machine.

**Controlled results.** The [CPU](evidence/2026-12-29-gpu/cpu-single/workflow.json)
and [GPU](evidence/2026-12-29-gpu/gpu-no-tuning/workflow.json) fits used
the same training-only transforms, six columns, keyed split and two-epoch
budget. Both chose epoch 1 by validation RMSE, reloaded all 64 raw answers
exactly and resumed from step 8 to 16. The [largest CPU–GPU price difference](evidence/2026-12-29-gpu/controlled-comparison.json)
was CAD 0.075273 at H0388. All Phase 3 limits held. The float64 Adam trace
matched NumPy and recovered five remaining updates exactly on both devices.
The suite checked tied state, masked gradients, earlier-tie selection,
failed publication and independent best and latest snapshots. The clean
checkout and offline wheel also passed 565 tests each on
[CPU](evidence/2026-12-29-gpu/cpu/clean-checkout.txt) and
[CUDA](evidence/2026-12-29-gpu/gpu-clean/pytest.txt). No skips,
expected failures or unexpected passes. The optional [CSV cursor control](evidence/2026-12-29-gpu/cursor-control.json)
matched M06 without contributing any acceptance rows.

**Scope and decision.** The M07 ledger stays at 31 passed, 33 unrun,
zero failed or blocked, with 15 CFG-02 variants passed. This verification
adds no cases. Default CUDA failed the combined RUN-02 and REG-03 test.
The controlled settings belong to this evidence. Checkpoint identity
includes device and matrix precision but omits CPU affinity and XLA
autotuning. A fitted export does not set inference precision. The
[follow-up](evidence/2026-12-29-supplement/replay.txt) found that switching
GPU autotuning back to the default preserved selected answers while 168
latest parameter values changed. Each fixed export met the numerical
limits on both devices. The current API rejected cross-backend resume
in both directions. The [replay decision](jrt-v3-design.md#exact-and-best-effort-continuation)
records the intended guarantees and current gaps. Successful cross-backend
continuation, other hardware, Dask, concurrent writers, and the
deferred GAN and energy cases remain unverified. No scientific conclusion
or M08 work follows from these checks.

### M07 verification on 2026-12-29

**Tier 1 · Run `2026-12-29-m07`.** Started on `v3-layer0` at
`77c8955` with 550 passing tests. The [transcript](evidence/2026-12-29-m07/transcript.txt)
identifies the uncommitted candidate, starting changes, failures and
[CPU environment](evidence/2026-12-29-m07/environment.txt). The notebook
outputs, local datasets and prior evidence were preserved. All housing
acceptance rows are synthetic.

| Case | Expected and observed |
|---|---|
| REG-01 | Training prices 350,000 and 450,000 CAD gave a mean of 400,000 and population scale of 50,000. Injecting 0.5 returned 425,000 CAD and an absolute error of 25,000 CAD. Both differences from the fixture were zero against a limit of CAD 0.01. |
| REG-02 | The [first test](../tests/data/test_transforms.py) found only East, North and West. Their indicators occupy columns 3–5 between bedrooms and age. Validation-only Valley and test-only South raised the configured error. A deliberate fit on every row in a disposable copy failed at the vocabulary assertion. |
| REG-03 | [Raw and already encoded inputs](../tests/integration/test_housing_mlp.py) each had one total encoding and one decode. Changing the training mean at fixed column order failed before the model. A fresh process reproduced [all 64 keyed prices](evidence/2026-12-29-m07/prices.csv) exactly from reversed raw rows without references. |
| RUN-02 | The [workflow record](evidence/2026-12-29-m07/workflow.json) retains 512 training, 64 validation and 64 test IDs, the transform inventory, declaration and results. Only the epoch budget changed from 100 to 2. Validation RMSE selected epoch 1 at CAD 42,036.37 ahead of epoch 2 at CAD 42,211.28. Validation MAE favoured epoch 2. Test RMSE and MAE were CAD 43,787.13 and CAD 35,138.28 respectively. |

**Independent controls.** [Reconstruct the price table](evidence/2026-12-29-m07/workflow.py)
using the membership file and a NumPy calculation of both hidden layers,
the output head and the CAD conversion. The largest absolute price difference
was CAD 0.05032. Every comparison passed the Phase 3 float32 limits.
The [tanh check](../tests/ml/test_training.py) independently calculated
all four gradient arrays and the first Adam update. Repacking the CSV
preserved keyed prices exactly. Halving the hidden widths left the
partitions, transforms, answer keys and units fixed.

**Recovery and repairs.** A fresh process resumed step 8 and reproduced
step 16, both checkpoints and the selected results exactly. A separate
four-epoch MLP recovered a masked tail and all seven remaining updates.
Validation scores 4, 2, 2, 3 retained epoch 2 for inference and epoch 4 for
continuation. The initial adapter consumed a one-use source before detecting
a missing backend, accepted a null activation until construction and refitted
statistics during continuation. The corrected path checks optional imports
before reading, validates the child selector and reuses saved mappings.
A changed mean raised `RESUME_MISMATCH` before parameter restore or a
batch read. The M06 interrupted publication and provider failure checks
remain in the suite.

| Verification | Working tree | Fresh local clone with M07 applied |
|---|---:|---:|
| Layers 0 through 4 | 348, 1, 31, 36, 149 | 348, 1, 31, 36, 149 |
| Full suite | 565 | 565 |
| Offline wheel | Built in clone | 565 |

The [case ledger](evidence/2026-12-29-m07/acceptance-ledger.csv) records
31 passes, 33 unrun and no failed or blocked cases. All 15
[configuration mutations](evidence/2026-12-29-m07/configuration-variants.csv)
passed separately. All 550 prior test IDs remained. No final failures or
skips. The wheel matched all 40 source modules. These checks cover the
uncommitted changes on the pinned CPU environment. The reader still
requires a finite in-memory snapshot. GPU execution, Dask, installation in
a new environment and a post-commit checkout of M07 remain unverified.
The controlled scores establish no claim about real housing prices.
M08 awaits delegation.

### M06 verification on 2026-12-29

**Tier 1 · Run `2026-12-29-m06`.** Started on clean `v3-layer0` at
`8e7df87` with 525 passing tests. The [transcript](evidence/2026-12-29-m06/transcript.txt)
identifies the uncommitted changes and the unchanged [CPU environment](evidence/2026-12-29-m06/environment.txt).
The [experiment guide](guides/experiment.md#recover-a-run) explains the
four operations and their input requirements.

| Case | Expected and observed |
|---|---|
| STATE-01 | A separate preparation stayed fixed. Both paths contributed to a gradient of 2 per entry. SGD at 0.1 subtracted 0.2 once. The [alias map](evidence/2026-12-29-m06/alias-map.json) retained one owner. The decoder saw an encoder edit after fresh-process restoration. |
| STATE-02 | [Two competing writer selections](../tests/recovery/test_state.py) raised `STATE_CONFLICT` on the shared owner before a step. Equal arrays in independent variables passed. |
| SAVE-01 | With [validation scores 4, 2, 2, 3](evidence/2026-12-29-m06/selection.json), resumed epoch 4 and exported epoch 2. Independent test MAE 2.473001991175775 CAD. The improvement at step 6 survived a periodic interval of 10. |
| SAVE-03 | A changed price, provider version and alias map each raised `RESUME_MISMATCH` before restore or batch access. Failure of the last provider discarded the partly restored preparation. The [fault log](evidence/2026-12-29-m06/faults.txt) includes altered metadata, damaged moments and publication failure. |
| SAVE-04 | One extra validation left all 24 ordered occurrences, gradients, Adam state, scheduled validations, selection and final answers unchanged. Compared the sequence with four independently constructed seeded permutations. |
| SAVE-06 | Loaded the [step 1 checkpoint](evidence/2026-12-29-m06/9495ce2a2edf8971194b74d188283c1c746089f077ce4cd6def9076081e46d64.json) in a fresh process. The [next five transitions](evidence/2026-12-29-m06/replay.json) matched exactly from H2 and H6. A [separate reader check](../tests/data/test_housing.py) retained duplicate occurrences and a masked tail. A one-use source supported a labelled weights restart. |
| LIFE-03 | An unavailable coordinate raised `BINDING` at `/data/bindings/x`, closed its source and opened no run folder. The second mask raised `STEP_FAILED` at `/step`. The failed record retained the first complete boundary for continuation. |

**Original M1.** The [notebook](../notebooks/tutorials/02_ridge_recovery.ipynb)
and [two-process test](../tests/recovery/test_ridge.py) fit the shared
unscaled C, A, B design with mean squared loss and a slope-only penalty
of 2/3. Both [fresh fits from their records](evidence/2026-12-29-m06/ridge.json)
reproduced the original keyed answers and scores exactly. At D both
predicted 8 within the original absolute limits of 10⁻¹⁰ for QR and
10⁻⁴ for SGD. Ran the code cells as Python with the test directory supplied
separately. Jupyter and its kernel were unavailable in `jrt`.

**Failures and repairs.** After the initial missing provider, a replay
guard blocked selection during a one-use fit. It now applies only to
continuation. An early control incorrectly assumed selected test MAE
would beat the supplied validation score. Independent scoring showed the
latest model would win on test. The selected export still had to match
epoch 2. A stronger failure check found that a child could advertise its
parent’s best state after the last provider failed. The host now copies
and publishes the boundaries only after every restore succeeds. A failed
index replacement preserved the prior latest and best pair. The GAN
interruption case remains due in M12.

**Additional input check.** The [optional cursor control](evidence/2026-12-29-m06/cursor_control.py)
compared ordered cells and masks from two local CSV snapshots. After 192
records the new process [recovered](evidence/2026-12-29-m06/cursor-control.json)
314 Boston and 6,627 bankruptcy records. The researcher supplied
[Manimala’s Boston House Prices listing](https://www.kaggle.com/datasets/vikrishnan/boston-house-prices)
for the earlier headerless file. The newer `boston.csv` has a header and
different bytes. The transcript distinguishes the files. These controls
use row positions within each snapshot only. No study, fitting, labels,
features or scoring choices were added for either dataset.

| Verification | Working tree | Fresh local clone with M06 applied |
|---|---:|---:|
| Layers 0 through 4 | 348, 1, 29, 36, 136 | 348, 1, 29, 36, 136 |
| Full suite | 550 | 550 |
| Offline wheel | Built in clone | 550 |

The [case ledger](evidence/2026-12-29-m06/acceptance-ledger.csv) records
27 passes, zero failures or blockers and 37 unrun. All 15 [configuration
mutations](evidence/2026-12-29-m06/configuration-variants.csv) passed
separately. All 525 prior test IDs remained. No final failures or skips.
The wheel contained all 39 modules. Exact continuation covers this pinned
CPU environment and the deterministic finite reader. GPU parity, distributed
or out-of-core readers, a cold dependency install and the M14 energy replay
remain unverified. M07 awaits delegation.

### M05 verification on 2026-12-29

**Tier 1 · Run `2026-12-29-m05`.** The local M04 commit `3c4923a`
passed 492 tests. The [transcript](evidence/2026-12-29-m05/transcript.txt)
records the M05 changes and [CPU environment](evidence/2026-12-29-m05/environment.txt).
The [effective declarations](evidence/2026-12-29-m05/settings.json) preserve
the shared unscaled design. Compare all eight runs in the
[convergence table](evidence/2026-12-29-m05/convergence.csv).

| Case | Expected and observed |
|---|---|
| LIN-02 | From zero, 1,000 full-batch SGD updates at 0.1 gave intercept 3, slope 2 and D prediction 11 within 10⁻⁴ absolute. |
| LIN-03 | At λ = 2/3 the QR and SGD paths both gave intercept 4, slope 1, D prediction 8 and objective 4/3 within the respective 10⁻¹⁰ and 10⁻⁴ absolute limits. |
| LIN-04 | D’s reference changed from 11 to 1,100. The two ordinary fits gave MAE 1,089 and the two ridge fits gave 1,092. Parameters, transforms, training history, stop counts and predictions stayed fixed. |
| KEY-04 | Errors 0 and 2 with a masked third position gave count 2, MAE 1, RMSE √2 and gradient (2, 4). Padding with 1,000, a negative extreme, NaN or infinity produced the same result. |
| LIFE-01 | Two fresh Adam preparations agreed. Inspection preserved the first seeded draw B, A. Only one state changed after an update. Two epochs of three items consumed six real records in four steps. |
| LIFE-04 | Empty data failed before updating. A skipped pair followed by one valid item gave three consumed records and one update. Two skips consumed three and failed at epoch end without an update. |

**Failures and repairs.** The first test could not import `TrainerModule`.
JAX 0.12.2 passed dependency resolution but failed the NNX import.
Pinning JAX and jaxlib 0.11.2 with Flax 0.12.12 and Optax 0.2.9 restored
the compiled transition. All 17 pre-existing distributions retained their
versions. CPU tests preserved the caller’s precision setting. CUDA 13
dependency resolution passed for a separate NVIDIA system. No GPU run
was attempted on this Intel graphics machine.

**Independent controls.** All 48 NumPy gradient, objective and coefficient
comparisons agreed with masked SGD. The largest gradient difference was
8.89 × 10⁻¹⁶. Each of six temporary faults failed its intended test. The
[Phase 2 trainer substitution](jrt-v3/Specifications/JRT-v3-phase-2-interfaces.md)
completed 100 Adam epochs and reloaded its answers. This checks the
workflow without asserting convergence for that schedule.

| Verification | Working tree | Fresh local clone with M05 applied |
|---|---:|---:|
| Layers 0 through 4 | 348, 1, 28, 33, 115 | 348, 1, 28, 33, 115 |
| Full suite | 525 | 525 |
| Offline wheel | Built in clone | 525 |

All 35 packaged modules matched the source and loaded from the wheel.
Layer collections were disjoint and complete. No final failures or skips.
The [case ledger](evidence/2026-12-29-m05/acceptance-ledger.csv) records
20 passes and 44 unrun cases. All 15 [configuration variants](evidence/2026-12-29-m05/configuration-variants.csv)
passed separately. The mask controls use a finite reader and inject missing
groups at its batch boundary. Dask, Grain, unbounded skips, monitored
selection and matching continuation remain unverified. M06 awaits delegation.

### M04 verification on 2026-12-29

**Tier 1 · Run `2026-12-29-m04`.** Started at local M03 commit
`ccd18c7` with a clean tree and 445 passing tests. Added the approved
NumPy 2.6.0 wheel in Conda `jrt`. The [transcript](evidence/2026-12-29-m04/transcript.txt)
records checks, faults, file digests and limits for the uncommitted M04 changes.

| Case | Expected and observed |
|---|---|
| LIN-01 | The shuffled, unscaled line gave intercept 3, slope 2, training MSE 8.55 × 10⁻³¹ and prediction 11 at D after cleanup, all within 10⁻¹⁰ absolute. Zero optimiser constructions, training steps or trainer callbacks. |
| LIFE-02 | Each preparation closed after success or a failed rank check. Reuse and execution after explicit close failed before further consumption. Repeated close was harmless. A fresh fit agreed. |
| RUN-01 | The unchanged `housing_linear` study used 12 real selectors and Python rows. Both CSV layouts reproduced the same 512, 64 and 64 training, validation and test keys. [Independent least squares](evidence/2026-12-29-m04/comparison.json) agreed. The largest price difference was 6.99 × 10⁻¹⁰ CAD at H0575. [Reload](evidence/2026-12-29-m04/fitted.json) reproduced all [64 keyed prices](evidence/2026-12-29-m04/predictions.csv) exactly. |

**Additional controls.** The real split rejected a negative validation
fraction even when the total was one. Nested edits and source changes
could not affect a prepared snapshot. A replacement split ran under a new
resolution. A replacement predictor without its own export support failed
before reading. Retention and regeneration agreed. Removing inputs,
withdrawing references and changing the selected fit produced distinct
failures. Previous scores survived. Six temporary faults each failed the
intended check.

**Failures and repairs.** The first test had no `prepare()` entry point.
An early default registration pass wrote to registries during edits.
It now fills missing slots only. Corrected a test expecting 13 selectors
to compare the 12 assigned names. Fixed a duplicate incorrect import of
`Callable` that prevented collection.

| Verification | Working tree | Fresh local clone with M04 applied |
|---|---:|---:|
| Layers 0 through 4 | 348, 1, 15, 33, 95 | 348, 1, 15, 33, 95 |
| Full suite | 492 | 492 |
| Offline wheel | Built in clone | 492 |

The collections were disjoint and complete. All 33 modules matched and
loaded from the wheel. No final failures or skips. The
[case ledger](evidence/2026-12-29-m04/acceptance-ledger.csv) has 14 passes
and 50 unrun cases. All 15 [mutations](evidence/2026-12-29-m04/configuration-variants.csv)
passed separately. The numerical test uses synthetic observations and
full-rank designs. The block solver does not establish an out-of-core
reader or verified Dask execution. Iterative equivalence and durable run
records remain open. M05 awaits delegation.

### M03 verification on 2026-12-29

**Tier 1 · Run `2026-12-29-m03`.** Committed the M02 review and coverage
changes locally as `2ffed1d`. That clean baseline passed 412 tests in
Conda `jrt`. The [transcript](evidence/2026-12-29-m03/transcript.txt)
records the uncommitted M03 files, import traces, event order, failure
controls and offline wheel check.

| ARC-02 control | Expected and observed |
|---|---|
| [Direct job](../tests/run/test_execution.py) | Solve once, evaluate test, export and close. The iterator, step and trainer constructor would each raise if reached. No training events. |
| [Finite iterator](../tests/run/test_trainer.py) | Two epochs of `(1, 2)`, `(3,)` gave six observations, four steps, eight and four updates by rule, and 12 draws. Each epoch closed before validation. Test evaluation preceded export and cleanup. |
| [Failure](../tests/run/test_execution.py) | An invalid second batch gave `STEP_FAILED` at `/step`. One completed step remained. Iterator release preceded job close. No evaluation or export followed. A simultaneous cleanup exception preserved the original failure. |
| [Isolated imports](../tests/run/test_imports.py) | Both routes loaded only `run` and `utils` inside JRT. A second interpreter constructed catalogue, request and representation declarations. Neither trace showed a device runtime import. Both probes caught deliberately hidden import attempts. |

**Failures and repairs.** The first solve test could not import `jrt.run`.
Early checks then found a terminal observer could reverse success and
malformed artifact references were attributed to cleanup. Terminal
notification errors now appear in warnings and references are checked
at export. An adapter may omit inactive settings. A non-Boolean stream
flag fails before opening the iterator. Retaining the test iterators
exposed an omitted close that garbage collection had masked.

All 600 independent schedule comparisons agreed, including 80 expected
failures for epochs with no completed step. All six deliberate faults
failed the intended tests in temporary copies. The host keeps the last
successful fit. Monitored selection, persistence, resume and the
[unbounded skip policy](jrt-v3-design.md#decisions-needed-by-particular-consumers)
remain open. The import checks use isolated Python processes without
site packages. No numerical backend or research dataset was exercised.

| Verification | Working tree | Fresh local clone with M03 applied |
|---|---:|---:|
| Layers 0, 1, 3 and 4 | 341, 1, 33, 70 | 341, 1, 33, 70 |
| Full suite | 445 | 445 |
| Offline wheel | Built in clone | 445 |

The four layer collections partitioned the full suite. All 25 modules
matched and loaded from the wheel. No final failures or skips. The
[case ledger](evidence/2026-12-29-m03/acceptance-ledger.csv) records
11 passes and 53 unrun cases. All 15
[CFG-02 variants](evidence/2026-12-29-m03/configuration-variants.csv)
passed again. M04 awaits delegation.

### M02 coverage on 2026-12-29

**Tier 1 · Run `2026-12-29-m02-coverage`.** Started at `3cf4337` with the
uncommitted [review corrections](#m02-review-corrections-on-2026-12-29).
The [tests](../tests/experiment/test_validation.py) now compare the
[eight example inputs](jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml) with the effective
selectors and the registry entries at each path. Repeated validation,
inspection and the Python declarations selected the same live entries.
All 122 individual unknown-selector edits failed at their own `_target_`.

| Deliberate fault in memory | Failure in the expanded suite |
|---|---|
| Skip the evaluation sampler | Two failures in `point_generation`. The report lost `/evaluation/sampler` and accepted an unknown name there. |
| Move the second optimiser from index 1 to 2 | The path comparison failed even though `digit_generation` retained 14 entries. |
| Drop the sampler entry only from `describe()` | Report equality passed. The live component comparison failed. |
| Ignore a test metric's CAD requirement | The unit test caught the missing `INCOMPATIBLE` at `/evaluation/metrics/rmse/answer` for K. The same metric accepted CAD. |

The [transcript](evidence/2026-12-29-m02-coverage/transcript.txt) records
the controls, including a first attempt to move the optimiser before it
existed. In fresh processes without the injected faults,
412 tests passed in the working tree, a fresh local clone with the changes
applied and its offline wheel. No skips or expected failures. The
[case ledger](evidence/2026-12-29-m02-coverage/acceptance-ledger.csv)
records 10 passes and 54 unrun cases. All 15
[CFG-02 variants](evidence/2026-12-29-m02-coverage/configuration-variants.csv)
passed separately. The [deferred checks](#deferred-declaration-checks)
remain open. This follow-up changed tests and records only.

### M02 review corrections on 2026-12-29

**Tier 1 · Run `2026-12-29-m02-review`.** The clean checkout at `3cf4337`
reproduced the [original results](#m02-verification-on-2026-12-28).
Independent controls exposed seven defects outside the passing examples.
The first regression run had 12 failures. The [transcript](evidence/2026-12-29-m02-review/transcript.txt)
records the intermediate failures, the corrected working tree and how to
repeat the checks in Conda `jrt`.

| Check | Observed after correction |
|---|---|
| [Credentials and roles](../tests/experiment/test_validation.py) | Nested logger settings and individual issues mask credential values. Legitimate request names survive. All four singular and named forms reject probabilities sent to a logits loss. |
| [Defaults and discovery](../src/jrt/experiment/resolution.py) | Invalid solver defaults, a second budget and malformed updates give `REGISTRY_OPTION` before use. Both registry orders load the child catalogue at creation. Repeated checks agree. |
| [Parsing](../tests/experiment/test_source.py) and [diagnostics](../tests/experiment/test_structure.py) | An invalid timestamp gives `CONFIG_SOURCE` at `/seed`. Missing fields have distinct messages. An inferred cost points to the submitted shorthand. A bad child signature no longer hides invalid widths or a sibling schedule. |

The [case ledger](evidence/2026-12-29-m02-review/acceptance-ledger.csv)
retains 10 passes and 54 unrun cases. All 122 selector paths matched the
[earlier inventory](evidence/2026-12-28-m02/resolution.json). All 15
[mutations](evidence/2026-12-29-m02-review/configuration-variants.csv)
failed at the intended stage, including with applicable aliases. NEG-09
now identifies the missing `_target_` within the module. The 410 tests
passed in the working checkout, a fresh local clone with the changes
applied and its offline wheel. No skips or expected failures.

**Remaining coverage.** Skipping evaluation sampler resolution in memory
escaped both the original and expanded suites. The review checked that
selector separately.
The controlled registrations still allow a null observed allocation and
a negative validation fraction. The unit mismatch check used additional
test metadata. Exercise these contracts when their owners supply the real
components. Preparation and execution remain unverified. M03 awaits delegation.

### M02 verification on 2026-12-28

**Tier 1 · Run `2026-12-28-m02`.** Started at `7c9ca16` with the uncommitted
M00 and M01 work. The baseline passed all 341 tests. Installed the
[approved validator](jrt-v3-design.md#configuration-stages) in Conda
`jrt`. The [transcript](evidence/2026-12-28-m02/transcript.txt) records
the environment, failures, checks, controls and file digests.

| Case | Expected and observed |
|---|---|
| CFG-01 | All eight [named studies](jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml) passed static validation using [controlled registrations](../tests/experiment/conftest.py). The [reports](evidence/2026-12-28-m02/resolution.json) retain each request key and all 122 selected entries by path. Role, answer, monitor and batch-count controls caught mismatches. |
| CFG-02 | All 15 [independent edits](evidence/2026-12-28-m02/configuration-variants.csv) failed the Draft 2020-12 schema and returned `CONFIG_SHAPE` at the field or containing rule. Canonicalisation also caught the two-budget trainer alias and the alias missing multiple-model updates. |
| CFG-03 | [Source selection](../tests/experiment/test_source.py) recovered the housing QR declaration. Duplicate keys and document names, ambiguous selection and an unknown name raised `CONFIG_SOURCE` before construction. |
| CFG-04 | The registered Adam signature rejected `learning_rae` with `REGISTRY_OPTION` and named `learning_rate`. An independent activation typo was also reported. |
| CFG-05 | [Compatibility checks](../tests/experiment/test_validation.py) rejected a nonlinear model with QR, an unknown RMSE answer and an energy estimator with ordinary MSE. Each reached `INCOMPATIBLE` after successful registration and shape checks. |
| CFG-06 | Repeated validation, inspection and the Python declaration agreed. Zero builds, observation opens, draws or logger starts. Nested and root aliases preserved effective options. Binding and actual precision await preparation. |

**Failures and repairs.** Plain safe YAML loading silently overwrote a
duplicate key. The parser now checks original keys and locations before
conversion. A later control exposed a missing parent path and a malformed
integer escaping as a raw exception. Both now give structured source errors.
The schema alone accepted registry typos and incompatible pairs.
The resolver now checks declared registry children and list entries.
A test monitor in an update schedule and an unregistered top-level
schedule each slipped through earlier versions. Both are now rejected.

The [width edit and registration checks](../tests/experiment/test_validation.py)
preserved the original after a valid and a rejected edit. Replacing a
child with identical defaults changed live entry identity. A future
preparation must revalidate before executing. The [evidence registry](../src/jrt/problem/__init__.py)
implements `observed_samples`. Without test registrations, all eight
studies report unavailable components. No data binding, fitting or
device execution was attempted. Source location rules remain open.

| Verification | Working checkout | Fresh local clone with M00–M02 applied |
|---|---:|---:|
| Layers 0, 1 and 4 | 341, 1, 53 | 341, 1, 53 |
| Full suite | 395 | 395 |
| [Offline wheel](../CONTRIBUTING.md#check-the-wheel) | Built in clone | 395 |

The three collections partitioned all 395 test IDs. No final failures,
skips or expected failures. All 20 Python files matched and loaded from
the wheel. The schema matched the reference byte for byte and worked
outside the checkout. A fresh dependency installation remains separate.

| Evidence | Pass | Fail | Blocked | Unrun |
|---|---:|---:|---:|---:|
| [Implementation cases](evidence/2026-12-28-m02/acceptance-ledger.csv) | 10 including ARC-01 and KEY-01–03 | 0 | 0 | 54 |
| [CFG-02 variants](evidence/2026-12-28-m02/configuration-variants.csv) | 15 | 0 | 0 | 0 |

### M01 verification on 2026-12-28

**Tier 1 · Run `2026-12-28-m01`.** Started at `7c9ca16` with the reviewed,
uncommitted [M00 work](#m00-verification-on-2026-12-28). The four M00
test file digests matched. Used the same Linux Conda `jrt` environment
without installing anything. See the [transcript](evidence/2026-12-28-m01/transcript.txt)
for the starting state, first failure, controls and reruns.

| Case | Expected and observed |
|---|---|
| [KEY-01](../tests/datamodel/test_network.py) | Reversing the event rows moved s3 from last to first. In both row and column storage, A→B retained s1 and s2, A→C retained s3. Two binary links, counts 2 and 1. The projected link records retained the three keys. |
| [KEY-02](../tests/datamodel/test_network.py) | The omitted direction was undirected. Distinct fields containing 9 formed one legal loop. A missing field and a repeated name failed before binding. Only the bound check reported journey `j8`, field `destination`, unknown node 42. The original value remained readable. |
| [KEY-03](../tests/datamodel/test_access.py) | With opposite row orders and identical stored zeros, the validity table marked (7, 0) available and (7, 1) unavailable. Lookup of (9, 1) raised `KeyError`. Conflicting flags at (7, 1) raised `ValueError` naming rows 0 and 1. Replicate IDs a and b distinguished 282 K and 283 K at one address. |

**Failure and repair.** The initial catalogue accepted `("origin", "origin")`.
The new test failed with `DID NOT RAISE` while the valid loop passed.
[`Network.validate`](../src/jrt/datamodel/network.py) now checks distinct
field names when a dataset resolves its references. Standalone construction
and the [open choices in Q19](jrt-v3-design.md#15-open-questions) are unchanged.

The additional controls matched all 144 combinations of node order, event
order and physical layouts, then 144 combinations for values and validity.
The examples use ordinary keyed tables. The consumer groups events and
interprets the flag. An independently permuted column without its own
keys still requires a source alignment guarantee.

**Review corrections.** With two readings at `(1, 0)`, a lookup of the
absent key `(True, 0)` reported a duplicate at rows 0 and 1.
[`BoundTable.at`](../src/jrt/datamodel/access.py) now distinguishes Boolean
labels from numbers before counting matches. The [regression](../tests/datamodel/test_access.py)
also checks the reverse case with `False` and `0`. Real duplicates still
report both rows. All 4,802 projected lookups across 686 small row and
column snapshots agreed with the independent comparison. Full-table
uniqueness checks are unchanged.

The original 340 tests passed with three separate defects introduced
in temporary copies of `Network.validate`. Restricting the rule to
undirected networks, exempting trees or checking only `origin` each
allowed a repeated field. The [endpoint test](../tests/datamodel/test_network.py)
now includes a directed tree with `destination` in both roles. Each
defect failed that test alone.

| Verification | M00 | Initial M01 | After review |
|---|---:|---:|---:|
| Network and access tests | 36 | 40 | 41 |
| Layer 0 and full suite, each | 336 | 340 | 341 |
| [Offline wheel](../CONTRIBUTING.md#check-the-wheel) | 336 | 340 | 341 |

Repeated the checks in a fresh local clone with M00 and M01 applied.
All 13 Python files matched the wheel and loaded through it. No final
failures, skips or expected failures. These are synthetic checks.

| Evidence | Pass | Fail | Blocked | Unrun |
|---|---:|---:|---:|---:|
| [Implementation cases](evidence/2026-12-28-m01/acceptance-ledger.csv) | 4 including ARC-01 | 0 | 0 | 60 |
| [CFG-02 variants](evidence/2026-12-28-m01/configuration-variants.csv) | 0 | 0 | 0 | 15 |

### M00 verification on 2026-12-28

**Tier 1 · Run `2026-12-28-m00`.** Started on clean `v3-layer0` at
`7c9ca1640ef3dd4d14b629de7110baa47eb9d736`, two commits ahead of the
local tracking ref. Compared with `ce7c1cf`, the source, tests, notebooks
and project metadata were unchanged. The [transcript](evidence/2026-12-28-m00/transcript.txt)
records the baseline separately from acceptance.

Linux Mint 22.3 x86-64. Both pytest commands in the default Conda base
(Python 3.13.9) stopped before collection with `No module named pytest`.
The existing `jrt` environment had Python 3.12.16, pytest 9.2.0 and
setuptools 84.2.1. Source tests passed there before installation. Installed
the editable checkout with its test extra in `jrt`, adding only JRT and
PyYAML 6.0.5. `python -m pip check` passed. The wheel metadata and installed
pins matched [pyproject.toml](../pyproject.toml).

| Check | Before | With M00 |
|---|---|---|
| `python tests/architecture.py` | 13 modules, depths 0–5 | Same modules and depths. 20 module edges, all within packages. 41 library permissions plus 12 for external projects. |
| `python -m pytest --layer 0 -rs` and `python -m pytest -rs` | 327 passed each | 336 passed each. Both collections contain all 327 original IDs and nine additional checks. |
| `python -m pytest tests/test_layers.py tests/acceptance/test_arc_01.py -rs` | 22 original layer tests passed alone | 29 layer tests and both ARC-01 checks passed. |
| [Offline wheel](../CONTRIBUTING.md#check-the-wheel) | Unrun | 336 passed. All 13 Python files matched the source and loaded through the wheel. |

**Failure and repair.** With an existing target and no cycle, the old guard
accepted `jrt.run.host → jrt.ml`. The first ARC-01 test failed with
`DID NOT RAISE`. Changing only the provider from `utils` to `ml` now reports
`jrt/run/host.py:2: jrt.run.host -> jrt.ml (forbidden import)`. The separate
`events → host → events` example has zero package violations and fails at
cycle detection. Both fixtures use temporary source files. The guard reads
syntax without executing those files.

The old guard also accepted `ml.evaluation → datamodel` and treated
`evaluation` as unassigned. The new guard reverses both results. Compared
the implementation with [design §3](jrt-v3-design.md#3-layers-and-the-tree)
and Phase 1, then exercised all 132 directed library pairs in five import
forms. Each form allowed 41 and rejected 91. The new acceptance file was
initially absent from Layer 0. Selecting that file individually restored
coverage while leaving its higher-layer neighbours unimported.

**Review correction.** All 334 initial tests still passed when an empty
`run.py` hid a forbidden import in `run/__init__.py` from the guard. Python
loaded the package. Without the initialiser, the same file could also
mask a missing package above a nested module. Discovery now reports both
conflicting paths before building the graph. The [regression tests](../tests/test_layers.py)
cover both layouts and allow a sibling directory containing only data.

**Handoff.** Repeated the baseline from a clean local clone. Checked the
editable installation from a fresh clone, restored the working checkout as
the editable source and repeated the guard and both suites with the M00
changes copied into the clone. No failures, skips or expected failures in
the final runs. These results cover the uncommitted change on `7c9ca16`.
A checkout of that commit alone reproduces the baseline. The checks used
the existing Conda environment. Dynamic imports, device initialisation and
execution of prepared jobs remain separate from this static check.

| Evidence | Pass | Fail | Blocked | Unrun |
|---|---:|---:|---:|---:|
| [Implementation cases](evidence/2026-12-28-m00/acceptance-ledger.csv) | 1 (ARC-01) | 0 | 0 | 63 |
| [CFG-02 variants](evidence/2026-12-28-m00/configuration-variants.csv) | 0 | 0 | 0 | 15 |

### Documentation checks on 2026-12-28

Compared both archived files byte for byte with the originals at `29ea834`.
Checked the active import table against all 53 permitted Phase 1 edges,
including projects. Matched the 16 milestones, their prerequisites and all
64 primary case assignments against the Phase 4 YAML and case ledger.
Confirmed the 15 separate mutation IDs and retained question numbers 1–24.
Fixed a broken link to the network declaration and rechecked local links,
section references, Markdown tables and code fences in the revised documents.
The archive retains its original paths. These checks establish documentation
consistency only.

After the researcher's review, separated the agreed direction from remaining
choices for Q1–24 and added the [prediction availability checks](#prediction-availability).
Rechecked the local links, import matrix and case assignments. The public
retention option remains open. No schema, fixture, dependency or milestone
status changed.

### Review on 2026-12-28

**Partial verification.** Linux, Python 3.12.16, clean `v3-layer0` at
`29ea834be1ad54d5d75402bd567e3713981248b4` before documentation edits.
The comparison revision was `ce7c1cf`. No differences were found in
`src/`, `tests/`, `notebooks/`, project metadata or the two project records
between those revisions. The review left the import guard and implementation
unchanged.

| Check | Result and limit |
|---|---|
| `python tests/architecture.py` | Completed. Implemented modules are all Layer 0 with depths 0 through 5. This is the old guard. ARC-01 remains open. |
| Standard-library doctest with `src` on the import path | 189 examples across the five pages and 33 across the nine modules listed in [the documentation tests](../tests/test_documentation.py) passed. Count individual examples separately from pytest cases. |
| `python -m pytest --layer 0 -rs` and `python -m pytest -rs` | Both stopped before collection with `No module named pytest`. The new local environment had no test installation. No dependency was installed. |
| MNIST archive | Digest and training row 0 checked directly. Label 5, `6x13 = 3`, `13x6 = 0`. Saved notebook output reports 260 transpose mismatches. The notebook was inspected without execution. Its teaching example raises an intentional validation error and its full scan is optional. |
| Synthetic housing | Matched all 640 rows by named fields and ID across the two CSVs. Reference membership has 512 train, 64 validation and 64 test IDs. H0001 moves from first to last and belongs to training. H0640 moves to first and belongs to validation. The example random split does not load the membership file automatically. |
| Catalogue and work orders | 64 distinct case IDs, including eight RUN cases, agree with the primary milestone assignments. The 15 CFG-02 variants are separate. The supplied ledgers contain no implementation passes. |

The review did not run a wheel check, clean installation, notebook,
schema validation, numerical fit, checkpoint replay or external study.
The example arithmetic in the design is analytic. Earlier document checks
reported by the specifications are separate from implementation acceptance.
The next verification is the [M00 baseline](#m00-baseline-and-import-rules)
in a prepared environment.

### Verification on 2026-12-20

The [original verification record](archive/2026-12-28-pre-reformulation/build-map.md#verification-on-2026-12-20)
covers a Linux working tree based on `aa239f9`, including files absent from
that commit. Python 3.12.16 and pytest 9.2.0 were used. These overlapping
tier 1 counts are historical.

| Scope | Result recorded on 20 December |
|---|---|
| Layer 0 and full suite | 326 passed in each run, comprising 118 data model, 172 utility, 22 architecture and 14 documentation cases. No failures, skips or expected failures in those runs. |
| Offline wheel | 326 passed using a wheel built from a temporary copy. The 13 packaged Python files and 222 individual documentation examples were checked separately. |
| Data and inspection | Full scans of the two MNIST members, 60,000 and 10,000 rows. Browser HTML and live kernel representations checked. Jupyter frontend unverified. |

The earlier failures and repairs, wheel limitations and preceding 448-case
suite remain in the archive. A clone of `aa239f9` alone cannot reproduce the
20 December working tree. Clean installation, dependency lock and Linux
and Windows CI remain open.

### Choosing the checks

Use [layer selection](../CONTRIBUTING.md#test-one-layer-at-a-time) for
focused feedback. From the root, run the relevant test file, then the
affected layers and the full suite. Inspect collection and skip reasons.
Run the [wheel check](../CONTRIBUTING.md#check-the-wheel) for packaging
evidence. Missing optional dependencies cannot satisfy a required case.

```bash
python tests/architecture.py
python -m pytest tests/datamodel/test_inspection.py -rs
python -m pytest tests/test_documentation.py -rs
python -m pytest --layer 0 --collect-only -q
python -m pytest --layer 0 -rs
python -m pytest -rs
```

### Acceptance evidence

- Record ID, revision, local differences, environment, fixture or document,
  effective settings and overrides, seed, actual precision, expected and
  observed values, comparison rule and evidence location. Include diagnostics
  and the first differing key or state path. Redact secrets.
- Use the [Phase 3 limits](jrt-v3/Specifications/JRT-v3-phase-3-acceptance.md#10-evidence-and-release-decision).
  Unless superseded by a case, compare each scalar with
  `abs(actual − reference) ≤ atol + rtol × abs(reference)`. Use
  `(atol, rtol) = (1e−10, 1e−9)` for float64 and `(1e−5, 1e−5)` for float32.
  Reject unexpected non-finite values. Discrete outcomes, keys, counts,
  validity and deterministic replay require exact agreement.
- Only RUN-01 through RUN-08 use the short workflow overrides. Cap iterative
  runs at two complete epochs or two logical steps in the original budget
  unit. Preserve batch sizes, inner transitions, methods and answer definitions.
  Exercise real registrations, export, reload and use. Controlled metadata
  for early validation belongs in tests.
- GAN-01 retains 100 steps, 500 discriminator and 100 generator updates and
  600 distinct noise events. SAVE-05 retains 64 chains. Interrupt after 4,000
  steps and 80,000 transitions per chain. Restore in a fresh process. At
  step 4,001 require 80,020 per chain and 4,001 Adam updates. Compare keys,
  random draws, particles, gradient, optimiser state, weights and counters
  with the pinned uninterrupted path.
- Report **pass**, **fail**, **blocked** and **unrun** separately for the 64
  cases and the 15 structural variants. Report the baseline separately.
  Use a fresh process for the final controlled suite. Synthetic checks
  establish tier 1 behaviour. A tier 2 real subset can reveal problems.
  Only tier 3 supports reported research conclusions.

## 6. Traps and how to avoid them

| Tempting shortcut | Check that exposes it |
|---|---|
| Use declaration metadata as proof of valid observations. | Supply a duplicate key or a dangling link and check the bound data. |
| Give the model every key and every reference. | Use a key that contains the label. Inspect the numerical inputs independently. |
| Assume a shared random seed preserves a split. | Reverse the file and compare actual membership by logical key. |
| Infer the scoring population from matched outputs. | Remove the same requested station from predictions and references. |
| Treat a finite score, successful export or surviving file as proof of recovery. | Compare selected answers, a new fit from the record and the next resumed transition independently. |
| Copy an earlier pass into a new checkout. | Identify the tested revision and rerun the relevant check. |

## 7. Historical records

The [pre-reformulation archive](archive/2026-12-28-pre-reformulation/README.md)
retains the full original records, including failures and earlier choices.

- [16 December prototype decisions](archive/2026-12-28-pre-reformulation/build-map.md#prototype-decisions-from-16-december-2026)
- [17–19 December foundation and earlier data model checks](archive/2026-12-28-pre-reformulation/build-map.md#7-historical-records)
- [20 December working-tree and packaging evidence](archive/2026-12-28-pre-reformulation/build-map.md#verification-on-2026-12-20)
- [Earlier architecture decisions](archive/2026-12-28-pre-reformulation/jrt-v3-design.md#what-changed-since-design-v2-2026-12-11)

In the previous sequence steps 0–2 covered the repository and foundations.
Steps 3–9 now fall under the consumer checks and milestones above. The
former step 10 requiring `cyclone_jax` reproduction was retired on
28 December. Use the [current handoff](#current-handoff) for active work.
