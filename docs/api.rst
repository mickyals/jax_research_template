Python API reference
====================

The signatures and contracts below come from the Python sources in this checkout.
See the :doc:`data model guide <datamodel-guide>` for worked examples.

Observations and structure
--------------------------

.. automodule:: jrt.datamodel
   :members:
   :imported-members:

.. automodule:: jrt.datamodel.access
   :members: BoundTable, BoundNetwork

Problems, maps and operations
-----------------------------

.. automodule:: jrt.problem
   :members: Request, Paired, ObservedSamples, uniform_items

.. automodule:: jrt.representation
   :members: Application, GridView, ClassIndex, ClassDistribution, Vector, FittedVector, Scale, Standardize
   :imported-members:

Sampling and batches
--------------------

.. automodule:: jrt.data
   :members: snapshot, TableSource, CatalogueSplit, RandomSplit, TrainingBatch, training_batches

.. autoclass:: jrt.data.stream.TrainingStream
   :members:

.. autoclass:: jrt.data.classification.ClassBatches
   :members:

Numerical operations
--------------------

.. automodule:: jrt.maths.linalg
   :members:

.. automodule:: jrt.ml
   :members: Linear, MLP, Ridge, EmpiricalRisk, mse, cross_entropy_logits, least_squares
   :imported-members:

.. autoclass:: jrt.ml.training.TrainerModule
   :members:

.. automodule:: jrt.evaluation
   :members:

Studies and execution
---------------------

.. automodule:: jrt.experiment
   :members:
   :imported-members:

.. automodule:: jrt.experiment.preparation
   :members: Prepared, Run, Description

.. automodule:: jrt.experiment.fitted
   :members: FittedMLP, Encoded

.. automodule:: jrt.run
   :members:
   :imported-members:

Configuration and reproducibility
---------------------------------

.. autoclass:: jrt.utils.registry.Registry
   :members:

.. autoclass:: jrt.utils.schema.Field
   :members:

.. automodule:: jrt.utils.hashing
   :members:
