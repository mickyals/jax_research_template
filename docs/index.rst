JAX Research Template
=====================

Start with an observation whose identity you can check independently.
Follow it from the catalogue through a representation to the answer
and the evidence needed to reproduce it.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   Overview and installation </README>
   guides/datamodel
   guides/experiment
   guides/run
   guides/registry
   guides/schema

.. toctree::
   :maxdepth: 1
   :caption: Foundations and implementation

   jrt-v3/Specifications/datamodel-v0.1
   jrt-v3/JRT-v3-mathematical-framework
   datamodel-guide
   jrt-v3-design
   api

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   /notebooks/tutorials/01_datamodel
   /notebooks/tutorials/02_ridge_recovery

The examples below the tutorial headings are the notebook sources.
Use the jrt kernel from within the checkout and choose Run All. The first
tutorial shows why the label ``"5"`` fails validation and ``5`` succeeds.
The second fits two ridge models and checks their predictions after a
fresh fit.

.. toctree::
   :maxdepth: 1
   :caption: Research and development

   /experiments/README
   research-commandments
   engineering
   /CONTRIBUTING
   /AGENTS
   build-map
   jrt-v3/REFORMULATION
   jrt-v3/JRT-v3-architecture-update
   jrt-v3/Worked-example/README

.. toctree::
   :maxdepth: 1
   :caption: Design proposals and acceptance criteria

   jrt-v3/Specifications/README
   jrt-v3/Specifications/DECISIONS
   jrt-v3/Specifications/JRT-v3-phase-1-architecture
   jrt-v3/Specifications/JRT-v3-phase-2-interfaces
   jrt-v3/Specifications/JRT-v3-phase-3-acceptance
   jrt-v3/Specifications/JRT-v3-phase-4-implementation-plan
   jrt-v3/Specifications/PROGRESS

.. toctree::
   :maxdepth: 1
   :caption: Historical references

   jrt-v3/README
   jrt-v3/JRT-v3-review
   jrt-v3/Review-guide
   jrt-v3/Review-notes
   jrt-v3/Handbook/README
   jrt-v3/Handbook/AGENTS.example
   jrt-v3/Handbook/docs/engineering
   jrt-v3/Handbook/docs/research-commandments
   archive/2026-12-28-pre-reformulation/README
   archive/2026-12-28-pre-reformulation/build-map
   archive/2026-12-28-pre-reformulation/jrt-v3-design
