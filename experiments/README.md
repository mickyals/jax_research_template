# Organise a research experiment

**Recommended** — Give each study a folder under `experiments/<group>/<experiment>/`.
Adapt the layout to your project. A comparison of two precipitation losses
might look like this.

```text
experiments/weather/precipitation_loss/
    README.md
    configs/
    losses.py
    notebooks/
```

Keep the inputs to reproduce the comparison in `configs/`. Put exploration
and figures in `notebooks/`. Use relative links from the study README to the
exact configurations and notebooks. Keep machine-specific paths, credentials
and large outputs out of Git.

**Required** — To select a custom loss through `_target_`, follow the
[registry rules](../docs/guides/registry.md). Give each variant a distinct
name. Shared code under `src/jrt/` must remain independent of the experiment.

**Optional** — If another study could use your loss, you can move the
reusable part into your library. See [Extend the template](../CONTRIBUTING.md#extend-the-template)
for an example of separating the formula from study-specific settings.

## Copy this outline into the study README

**Recommended** — Adapt the prompts to your study. Write down the hypothesis,
controls and criteria for judging the result before you run the comparison.
The controls table uses the precipitation loss example above.

```markdown
# Study title

## Goal
What question are we trying to answer, and why does it matter?

## Hypothesis
What effect do we expect, and why?

## Baselines and expected performance
- Which metric will we use, in what units, and is higher or lower better?
- What would a no-skill prediction score? What is the best achievable score, if known?
- How much improvement over the baseline do we expect?
- Which results would support the hypothesis, contradict it or leave it unresolved?

## Method
- Baseline and comparison, with links to their configurations
- Data source, version, split and preprocessing
- Steps to repeat the comparison and links to the run records

## Experimental controls
Identify the single deliberate change and the settings held fixed.

| Setting | Baseline | Experiment |
|---|---|---|
| Training loss | Mean squared error | Mean absolute error |
| Model and optimiser | [settings] | Same |
| Data split and seeds | [split and seeds] | Same |
| Evaluation metric | [metric and units] | Same |

## Results
| Run | Tier | Change | Score and units | Link to figure or other evidence |
|---|---|---|---|---|

## Failed runs
| Run | Failure | Suspected cause | Action taken | Outcome or retry ID |
|---|---|---|---|---|

If a retry changed a control, record what changed and which runs remain comparable.

## Analysis
How does the result compare with the baselines and our expectations?
What can we conclude using the criteria we set in advance?

## Limitations and uncertainty
- How much did results vary across seeds or samples? What else could explain the effect?
- How did we check for data leakage? Which assumptions remain unverified?
- What limits our ability to generalise to other datasets or conditions?

## Next steps
What would we change or test next?
```

## What to record for each run

Keep the scientific reasoning and conclusions in the study README. Link each
run ID to a record of the resolved configuration, seeds, dataset and split
fingerprints, code revision, environment, metrics, artifacts and any errors.
Keep these records manually until the planned v3 runner can capture them.
See the [run record design](../docs/jrt-v3-design.md#11-run-records).

Record the exact revision used. If a run uses uncommitted code, preserve
the reviewed changes and any new source files with the run, including
notebook definitions that replaced registry entries. Keep credentials out
of the record. Link to a durable copy of the evidence accessible to the
research team. Local `runs/` directories are ignored by Git.

Record failed runs as well as successful ones. Tier 1 uses synthetic inputs
to check behaviour. Tier 2 uses a small real subset to check the workflow.
Reserve research conclusions for tier 3. See the
[research commandments](../docs/research-commandments.md).
