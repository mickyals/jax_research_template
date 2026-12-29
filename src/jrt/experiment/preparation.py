"""Adapt a freshly resolved housing declaration to a single host execution."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import batched
from math import isfinite
from pathlib import Path
from types import MappingProxyType

from jrt.data import availability, batches, digest, partition, project, training_batches
from jrt.evaluation import evaluate, prices
from jrt.ml.training import TrainerSpec
from jrt.run import DirectJob, FitReport, IterativeJob, StepResult, execute
from jrt.utils.issues import Issue

from .fitted import Fitted, StudyError
from .validation import Report


def _binding(path, message):
    return StudyError(Issue("prepare", "BINDING", path, message, "usable housing study",
                            None, "Check the declaration, source and numerical extra."))


@dataclass(frozen=True)
class Description:
    """Inspect the bound snapshot, partition and training coordinates without reading."""

    report: Report = field(repr=False)
    location: Path | None
    recovery: str
    snapshot: str
    partitions: Mapping = field(repr=False)
    precision: str
    features: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    input_digest: str
    reference_digest: str


@dataclass(frozen=True)
class Run:
    """Keep selected inference state, coverage and scores independently of retention."""

    description: Description
    fitted: Fitted
    train_mse: float
    train_objective: float
    metrics: Mapping
    predictions: Mapping | None
    retain_predictions: bool
    absence_reason: str | None
    status: str
    history: tuple
    artifacts: Mapping
    _reducers: Mapping = field(repr=False)

    @property
    def keys(self):
        """Return original answer keys in evaluation order under either policy."""
        split = self.description.report.effective["evaluation"]["split"]
        return self.description.partitions[split]

    def regenerate(self, evidence, *, fitted=None):
        """Verify the original logical evaluation inputs and selected fit before reuse."""
        selected = self.fitted if fitted is None else fitted
        if selected != self.fitted:
            raise ValueError("Expected the selected fit and transforms.")
        if evidence is None:
            raise ValueError("Original inputs unavailable. " + self.description.recovery)
        index = project(evidence, selected.features, {})
        if (index.keys() != set(self.keys)
                or digest(index, self.keys, selected.features) != self.description.input_digest):
            raise ValueError("Inputs differ from the original evaluation snapshot.")
        return selected.predict(index[key] for key in self.keys)

    def rescore(self, references, *, evidence=None):
        """Recalculate scores with matching references and retained or regenerated prices."""
        if references is None:
            raise ValueError("Original references unavailable.")
        index = project(references, ("price",), {})
        if (index.keys() != set(self.keys)
                or digest(index, self.keys, ("price",)) != self.description.reference_digest):
            raise ValueError("References differ from the original evaluation snapshot.")
        answers = self.predictions or self.regenerate(evidence)
        split = self.description.report.effective["evaluation"]["split"]
        expected = {key: index[key]["price"] for key in self.keys}
        size = int(self.description.report.effective["data"]["batch_size"])
        answer = answers["prediction"]
        groups = (prices(keys, values) for keys, values in zip(
            batched(answer.keys["house_id"], size), batched(answer.values, size), strict=True))
        return evaluate(groups, expected, self.keys, self._reducers, split, False)[0]


def prepare(report, doc, source, base_dir):
    """Build only the exact entries in this successful, fresh resolution."""
    if report.errors:
        raise StudyError(report.errors[0])
    for path, entry in report._entries.items():
        if path != "/data/split" and entry.metadata.get("housing_factory") is not entry.target:
            raise _binding(path, "Component has no housing adapter.")
    if doc["precision"] != "float64":
        raise _binding("/precision", "Linear housing fits require float64.")
    try:
        import numpy as np
    except ImportError as exc:
        raise _binding("/precision", "Install the numerical extra for NumPy QR.") from exc
    precision = np.dtype(np.float64).name

    def build(path):
        # The checked options belong to the private resolved tree. The report
        # is safe for display and may contain redactions.
        spec = doc
        for key in path.strip("/").split("/"):
            spec = spec[int(key)] if isinstance(spec, list) else spec[key]
        entry = report._entries[path]
        options = {k: v for k, v in spec.items() if k != "_target_"}
        for name in entry.components:
            if options[name] is not None:
                options[name] = build(path + "/" + name)
        if path == "/algorithm/cost" and options.get("penalties"):
            options["penalties"] = tuple(build(f"{path}/penalties/{i}")
                                         for i in range(len(options["penalties"])))
        return entry.target(**options)

    data, evaluation = doc["data"], doc["evaluation"]
    reader = build("/data/dataset")
    evidence = build("/problem/evidence")
    split = build("/data/split")
    vector = build("/representation/inputs")
    model = build("/algorithm/model")
    cost = build("/algorithm/cost")
    procedure = build("/algorithm/procedure")
    order = build("/data/sampler") if "sampler" in data else None
    module = None
    if isinstance(procedure, TrainerSpec):
        try:
            module = procedure.bind(len(evidence.inputs) + model.intercept, model.intercept,
                                    cost.strength)
        except ImportError as exc:
            raise _binding("/algorithm/procedure", "Install the training extra for Flax NNX.") from exc
        except ValueError as exc:
            raise _binding("/precision", str(exc)) from exc
        precision = module.state_summary()["precision"]
    measure = build("/problem/requests/prediction/measure")
    target = (build("/representation/targets/prediction")
              if doc["representation"].get("targets") else float)
    reducers = MappingProxyType({
        name: build(f"/evaluation/metrics/{name}/metric") for name in evaluation["metrics"]
    })
    path = "/data/dataset"
    try:
        recovery = availability(source, reader.path)
        index, location = reader.read(source, base_dir, evidence.inputs, evidence.reference,
                                      data.get("bindings", {}))
        path = "/data/split"
        parts = partition(index, split, doc["seed"], evaluation["split"])
        path = "/representation/inputs"
        training = [index[key] for key in parts["train"]]
        means, scales = vector.fit(evidence.inputs, training)
        keys = parts[evaluation["split"]]
        description = Description(
            report, location, recovery, digest(index, index, (*evidence.inputs, evidence.reference)),
            parts, precision, evidence.inputs, means, scales,
            digest(index, keys, evidence.inputs), digest(index, keys, (evidence.reference,)),
        )
    except (OSError, UnicodeError) as exc:
        raise _binding(path, f"Cannot read the housing source ({type(exc).__name__}).") from exc
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise _binding(path, str(exc)) from exc
    except Exception as exc:
        raise _binding(path, f"Binding failed ({type(exc).__name__}).") from exc
    return Prepared(description, index, int(data["batch_size"]), model, cost, procedure,
                    measure, target, reducers, module, order)


class Prepared:
    """Own a single execution and release its snapshot on success, failure or close."""

    def __init__(self, description, index, batch_size, model, cost, procedure,
                 measure, target, reducers, module, order):
        self._description = description
        self._index = index
        self._size = batch_size
        self._model = model
        self._cost = cost
        self._procedure = procedure
        self._module = module
        self._order = order
        self._measure = measure
        self._target = target
        self._reducers = reducers
        self._state = "ready"

    def describe(self):
        """Return the already bound, read-only study description."""
        return self._description

    def state_summary(self):
        """Inspect lifecycle state and partition sizes without taking a batch."""
        summary = {"state": self._state,
                   "sizes": {k: len(v) for k, v in self._description.partitions.items()}}
        if self._module is not None:
            summary["training"] = self._module.state_summary()
        return summary

    def close(self):
        """Release the temporary input snapshot. Repeated calls are harmless."""
        self._index = None
        self._module = None
        self._state = "closed"

    def _rows(self, split):
        return batches(self._index, self._description.partitions[split], self._size)

    def _design(self, rows):
        import numpy as np

        d = self._description
        return (self._model.design(rows, d.features, d.means, d.scales),
                np.array([self._target(row["price"]) for row in rows], dtype=np.float64))

    def _batches(self, epoch):
        d = self._description
        return training_batches(self._index, d.partitions["train"], self._size,
                                seed=d.report.effective["seed"], epoch=epoch, order=self._order)

    def _step(self, batch):
        import numpy as np

        consumed = len(batch.keys)
        if (not 0 < consumed <= self._size or len(batch.valid) != self._size
                or batch.keys != tuple(r["house_id"] for r in batch.records)
                or any(batch.valid[consumed:])):
            raise ValueError("Misaligned training keys or padding mask.")
        x, y = self._design(batch.records)
        padding = self._size - consumed
        if padding:
            x = np.pad(x, ((0, padding), (0, 0)))
            y = np.pad(y, (0, padding))
        estimate = self._module.train_step(x, y, np.asarray(batch.valid))
        draws = {"training_items": consumed} if self._order is not None else {}
        if estimate is None:
            return StepResult(consumed, "skipped", reason="No eligible training observations.",
                              draws=draws)
        return StepResult(consumed, updates={"default": 1}, draws=draws,
                          statistics={"mse": estimate.mse, "objective": estimate.objective,
                                      "count": estimate.count})

    def _select(self, coefficients):
        d = self._description
        self._fitted = Fitted(d.features, d.means, d.scales, tuple(coefficients),
                              self._model.intercept)
        pairs = ((p, row["price"]) for rows in self._rows("train")
                 for p, row in zip(self._fitted.predict(rows)["prediction"].values, rows, strict=True))
        self._train_mse = self._cost(pairs, self._measure(len(d.partitions["train"])))
        self._objective = self._cost.objective(self._train_mse, coefficients, self._model.intercept)
        if not isfinite(self._objective):
            raise ValueError("Nonfinite training objective.")

    def _solve(self):
        d = self._description
        blocks = (self._design(rows) for rows in self._rows("train"))
        augmented = self._cost.augment(blocks, len(d.partitions["train"]),
                                       len(d.features) + self._model.intercept,
                                       self._model.intercept)
        self._select(self._procedure(augmented).tolist())
        return FitReport("solved")

    def _evaluate(self, split, retain):
        if self._module is not None:
            self._select(self._module.coefficients)
        keys = self._description.partitions[split]
        predictions = (self._fitted.predict(rows)["prediction"] for rows in self._rows(split))
        references = {key: self._index[key]["price"] for key in keys}
        self._metrics, self._answer = evaluate(predictions, references, keys, self._reducers,
                                                split, retain)
        return {name: score.value for name, score in self._metrics.items()}

    def run(self, *, retain_predictions=True):
        """Execute once and retain keyed prices unless explicitly streamed away."""
        if self._state != "ready":
            raise RuntimeError("This preparation has already run or closed.")
        if type(retain_predictions) is not bool:
            raise TypeError("retain_predictions must be a boolean.")
        self._state = "running"
        d = self._description
        common = dict(split=d.report.effective["evaluation"]["split"],
                      evaluate=lambda s: self._evaluate(s, retain_predictions),
                      export=lambda: self._fitted, close=self.close)
        if self._module is None:
            job = DirectJob(solve=self._solve, **common)
        else:
            job = IterativeJob(batches=self._batches, step=self._step,
                               max_steps=self._procedure.max_steps,
                               max_epochs=self._procedure.max_epochs, **common)
        record = execute(job)
        answers = MappingProxyType({"prediction": self._answer}) if retain_predictions else None
        reason = None if retain_predictions else "Streamed away by request. " + d.recovery
        return Run(d, record.fitted, self._train_mse, self._objective, self._metrics, answers,
                   retain_predictions, reason, record.status, record.events, record.artifacts, self._reducers)
