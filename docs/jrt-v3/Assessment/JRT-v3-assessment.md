# JRT v3 · Prior work and research assessment

**22 December 2026**

## 01 Where JRT v3 fits

**Assessment  /  Technical assessment**

**JRT v3 is a proposal for a scientific machine learning framework.** The architecture now covers data identity, scientific questions, representations, numerical methods, scoring and recovery. Calling it a template understates what a maintainer would have to build and support.

### What already has precedents

[Codd's relational model](https://research.ibm.com/publications/a-relational-model-of-data-for-large-shared-data-banks) separated logical relations from physical storage. [Wickham's Tidy Data](https://www.jstatsoft.org/article/view/v059i10) organised variables, observations and observational units into columns, rows and tables. [xarray](https://docs.xarray.dev/en/stable/user-guide/data-structures.html) uses named dimensions and coordinates for alignment. [Geometric deep learning](https://arxiv.org/abs/2104.13478) makes structure and symmetry central to model design.

Those precedents make a universal novelty claim difficult to defend. A reversible reshape proves a statement about information. It says little about whether a chosen neighbourhood helps a learner. That stronger claim needs an experiment.

### Where the engineering might earn its cost

Imagine changing a station forecast from a table model to a graph model. All stations, forecast times and tensor shapes can look correct even when the new model sees an observation published after the forecast was issued.

JRT could show the researcher a short comparison of what each run actually consumed, which answers it produced, and how the score weighted them. An added neighbour might be new evidence. A different ordering of the same neighbours might be harmless. The person making a scientific claim needs to see the difference.

**My verdict.** The best contribution to pursue is reliable comparison across changes in data layout and method. The review package contains eight declarations, 64 acceptance cases, 15 invalid edits and 16 milestones. They document intent. The evidence ledgers are unrun.

The right question for a prototype is whether it catches a real scientific error that a capable researcher would otherwise miss. There is no measured answer yet.

*Related material · JRT review R03-R04, P1.05, P3.05, P3.08 and P3.10*

## 02 The closest comparisons

**Prior work  /  Selected prior work**

These projects solve different parts of the JRT problem. The comparison uses their public documentation and the supplied JRT specifications. No cross-project performance or usability benchmark has been run.

| Project | What overlaps | What JRT would need to demonstrate |
|---|---|---|
| [Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template) | Configurable experiments, logging and checkpoints in a reusable project layout. | The extra declarations prevent mistakes worth the additional setup. |
| [UvA JAX guide](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/guide4/Research_Projects_with_JAX.html) and [Kauldron](https://github.com/google-research/kauldron) | Reusable training logic and configurable components for JAX and Flax. Kauldron is the closest comparison for modular training here. | A direct solver and a trained network can return comparable answers with the same scientific keys and evaluation protocol. |
| [mlr3](https://mlr3.mlr-org.com/reference/Task.html) and [OpenML](https://docs.openml.org/concepts/tasks/) | Backend-independent tasks, column roles, prescribed splits and comparable results across methods. | A changed loader preserves the actual population, publication cutoff and weighting of a study. |
| [SciML](https://docs.sciml.ai/DiffEqDocs/stable/basics/common_solver_opts/) and [MLJ](https://juliaai.github.io/MLJ.jl/stable/machines/) | Separating a problem from its solver, and binding a model to data and learned state. | The same separation helps across numerical solves, iterative fits and generated answers. |
| [DeepXDE](https://deepxde.readthedocs.io/en/latest/demos/pinn_inverse/diffusion.1d.inverse.html) and [JAX-PI](https://github.com/PredictiveIntelligenceLab/jaxpi) | Working physics-informed learning examples. DeepXDE estimates a diffusion coefficient in a related, differently forced equation. | Beginners can tell which values came from sensors, which points were sampled and how well a coefficient was recovered. |
| [Ludwig](https://github.com/ludwig-ai/ludwig) | A declarative workflow for training from a configuration file. | A novice can complete a task without first learning registry internals. |

**The maintenance risk is real.** NVIDIA's [inverse PINN example](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/examples/cfd/inverse_pinns/README.html) writes out data loading, losses and the update explicitly. That is a useful baseline for teaching and debugging. JRT should make those operations at least as easy to inspect.

*Related material · Project names link to the primary sources. These are selected comparisons.*

## 03 How to test the research claim

**Research design  /  Proposed pilot**

**Question.** When people change a model or data source, does JRT reduce the number of scientifically invalid comparisons that they accept, at a reasonable cost in time and effort?

### Compare against a competent baseline

Use an explicit JAX notebook or a well-maintained template with equivalent documentation, sensible checks and the same numerical methods. Give both implementations identical source records and evaluation rules. Counterbalance which one participants use first. Record prior experience and every request for help.

| Deliberate change | Correct response |
|---|---|
| Reorder station rows and remap their edges and keys. | Accept the change after verifying the aligned forecasts, eligible evidence and station scores. |
| Add a revision published after forecast issue time. | Exclude it from the prediction. Changing that revision must leave the prediction fixed. |
| Replace per-station weighting with per-observation weighting. | Mark the population change. The two scores answer different questions. |
| Score one estimated diffusion coefficient once per field point. | Flag the denominator. One system supplies one coefficient in this case. |
| Remove all positive-time interior evidence from the reference heat study. | Explain why the boundary and initial conditions alone cannot distinguish coefficients. |

### Measure what the abstraction buys

Record incorrect comparisons accepted, valid comparisons rejected, time to first correct result, time to switch sources and the number of code changes outside configuration. Count the hours spent creating the first adapter as well as the time saved on later runs.

**A result that should change the design.** If participants take longer, miss the same errors, or cannot explain the output, simplify the public interface. A reduction in boilerplate alone would support an engineering claim. A research claim needs independent comparisons, limitations and reproducible evidence.

The physics worksheet is a starting check. A student who can run a command but cannot reject a bad answer has not yet demonstrated independent use.

*Related material · Review P3.05, P3.06, P3.09 and P3.10. The pilot adds no JRT implementation requirements.*

