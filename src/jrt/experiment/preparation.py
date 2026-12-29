"""Adapt a freshly resolved scalar regression declaration to a single host execution."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import batched
from math import isfinite
from pathlib import Path
from types import MappingProxyType

from jrt.data import (CatalogueSplit, MissingColumn, availability, batches, digest,
                      fit_inputs, partition, project, training_batches)
from jrt.data.stream import TrainingStream
from jrt.datamodel.access import BoundTable
from jrt.evaluation import evaluate, scalars
from jrt.ml import MLP
from jrt.ml.training import TrainerSpec
from jrt.problem import Request
from jrt.representation import FittedVector, Scale, Standardize
from jrt.run import Checkpoints, DirectJob, ExecutionError, FitReport, IterativeJob, StepResult, execute
from jrt.run.checkpoint import inventory, load
from jrt.utils.issues import Issue

from .config import freeze, pointer
from .fitted import Fitted, FittedMLP, StudyError
from .record import RunFolder
from .validation import Report


def _binding(path, message):
    return StudyError(Issue("prepare", "BINDING", path, message, "usable scalar study",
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
    inputs: FittedVector
    target: Scale | None
    input_digest: str
    reference_digest: str
    replayable: bool
    request: Request
    feature_units: tuple[str | None, ...]

    @property
    def features(self):
        """Return raw input names in evidence order."""
        return self.inputs.features

    @property
    def means(self):
        """Return one training centre per raw coordinate."""
        return self.inputs.means

    @property
    def scales(self):
        """Return one population scale per raw coordinate."""
        return self.inputs.scales


@dataclass(frozen=True)
class Run:
    """Keep selected inference state, coverage and scores independently of retention."""

    description: Description
    fitted: Fitted | FittedMLP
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
        index = selected._project(evidence, self.description.inputs.vocabulary)
        if (index.keys() != set(self.keys)
                or digest(index, self.keys, selected.features) != self.description.input_digest):
            raise ValueError("Inputs differ from the original evaluation snapshot.")
        size = int(self.description.report.effective["data"]["batch_size"])
        values = [value for rows in batches(index, self.keys, size)
                  for value in selected.predict(rows)["prediction"].values]
        return selected._answer(self.keys, values)

    def rescore(self, references, *, evidence=None):
        """Recalculate scores with matching references and retained or regenerated predictions."""
        if references is None:
            raise ValueError("Original references unavailable.")
        request = self.description.request
        key, = request.key
        reference = request.quantity
        index = project(references, (reference,), {}, key=key, units={reference: request.unit})
        if (index.keys() != set(self.keys)
                or digest(index, self.keys, (reference,)) != self.description.reference_digest):
            raise ValueError("References differ from the original evaluation snapshot.")
        answers = self.predictions or self.regenerate(evidence)
        split = self.description.report.effective["evaluation"]["split"]
        expected = {item: index[item][reference] for item in self.keys}
        size = int(self.description.report.effective["data"]["batch_size"])
        answer = answers["prediction"]
        groups = (scalars(keys, values, key=key, unit=request.unit) for keys, values in zip(
            batched(answer.keys[key], size), batched(answer.values, size), strict=True))
        return evaluate(groups, expected, self.keys, self._reducers, split, False,
                        key=key, unit=request.unit)[0]


def _saved_mapping(path, network):
    # Use immutable reconstruction metadata to size the new model. Checkpoints.begin
    # independently checks the recomputed layout ID, source and complete identity
    # before live state is restored or any batch is requested.
    try:
        manifest, _ = load(path)
        mapping = manifest["identity"]["settings"]["transforms"]
        if network:
            return FittedVector(**mapping["inputs"]), Scale(**mapping["target"])
        return FittedVector(mapping["features"], mapping["means"], mapping["scales"], {}), None
    except (OSError, KeyError, TypeError, ValueError):
        # A missing or unreadable mapping cannot supply dimensions. Build the
        # local shape so the host can report the original checkpoint mismatch.
        return None


def prepare(report, doc, source, base_dir, *, resume=None):
    """Build only the exact entries in this successful, fresh resolution."""
    if report.errors:
        raise StudyError(report.errors[0])
    for path, entry in report._entries.items():
        if path != "/data/split" and entry.metadata.get("scalar_factory") is not entry.target:
            raise _binding(path, "Component has no scalar regression adapter.")
    network = doc["algorithm"]["model"]["_target_"] == "mlp"
    required = "float32" if network else "float64"
    if doc["precision"] != required:
        raise _binding("/precision", f"This regression model requires {required}.")
    try:
        import numpy as np
    except ImportError as exc:
        raise _binding("/precision", "Install the numerical extra for NumPy QR.") from exc
    precision = np.dtype(required).name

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
    measure = build("/problem/requests/prediction/measure")
    target = (build("/representation/targets/prediction")
              if doc["representation"].get("targets") else float)
    reducers = MappingProxyType({
        name: build(f"/evaluation/metrics/{name}/metric") for name in evaluation["metrics"]
    })
    path = "/data/dataset"
    request = replace(report.requests["prediction"], measure=None)
    metadata = report._entries[path].metadata
    if metadata.get("bound") and not isinstance(source, BoundTable):
        raise _binding(path, "Supply the declared bound table.")
    units = dict(metadata.get("units", ()))
    units[request.quantity] = request.unit
    try:
        if isinstance(procedure, TrainerSpec):
            procedure.check_backend()
        recovery = availability(source, reader.path)
        membership = (split.partition,) if isinstance(split, CatalogueSplit) else ()
        index, location = reader.read(source, base_dir, (*evidence.inputs, *membership),
                                      evidence.reference, data.get("bindings", {}),
                                      key=request.key[0], units=units,
                                      categorical=(*vector.one_hot, *membership))
        feature_units = ()
        if isinstance(source, BoundTable):
            bindings = data.get("bindings", {})
            feature_units = tuple(source.description.attributes[bindings.get(name, name)].unit
                                  for name in evidence.inputs)
        path = "/data/split"
        parts = partition(index, split, doc["seed"], evaluation["split"])
        if isinstance(procedure, TrainerSpec):
            monitor = (procedure.checkpoint or {}).get("monitor")
            interval = procedure.validate_every_steps
            if (monitor or interval) and not parts["validation"]:
                raise ValueError("Scheduled validation requires a nonempty validation partition.")
            if monitor:
                path = "/algorithm/procedure/checkpoint/monitor"
                size = int(data["batch_size"])
                per_epoch = (len(parts["train"]) + size - 1) // size
                limit = procedure.max_steps or procedure.max_epochs * per_epoch
                # A step limit stops without probing exhaustion.
                scheduled = interval <= limit if interval else (
                    procedure.max_epochs is not None or per_epoch < limit)
                if not scheduled:
                    raise ValueError("No scheduled validation. A final-validation policy is unresolved.")
        path = "/representation/inputs"
        saved = _saved_mapping(resume, network) if resume is not None else None
        if saved is not None:
            inputs, scale = saved
        else:
            inputs = fit_inputs(vector, evidence.inputs, index, parts)
            scale = None
            if isinstance(target, Standardize):
                path = "/representation/targets/prediction"
                scale = target.fit(evidence.reference, [index[key] for key in parts["train"]])
        if scale is not None:
            target = scale.encode
        if isinstance(procedure, TrainerSpec):
            path = "/precision"
            if network:
                module = procedure.bind(len(inputs.columns), False, 0.,
                                        network=model, seed=int(doc["seed"]))
            else:
                module = procedure.bind(len(inputs.columns) + model.intercept, model.intercept,
                                        cost.strength)
            precision = module.precision
        keys = parts[evaluation["split"]]
        description = Description(
            report, location, recovery, digest(index, index, (*evidence.inputs, evidence.reference)),
            parts, precision, inputs, scale,
            digest(index, keys, evidence.inputs), digest(index, keys, (evidence.reference,)),
            location is not None or (isinstance(source, (Sequence, BoundTable))
                                     and not isinstance(source, Iterator)),
            request, feature_units,
        )
    except ImportError as exc:
        raise _binding("/algorithm/procedure", "Install the training extra for Flax NNX.") from exc
    except MissingColumn as exc:
        if exc.name in data.get("bindings", {}):
            path = pointer("/data/bindings", exc.name)
        raise _binding(path, str(exc)) from exc
    except (OSError, UnicodeError) as exc:
        raise _binding(path, f"Cannot read the table source ({type(exc).__name__}).") from exc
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
        self._stream = None
        if module is not None:
            self._stream = TrainingStream(index, description.partitions["train"], batch_size,
                                          seed=description.report.effective["seed"], order=order)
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
            summary["providers"] = freeze(inventory(self._providers()))
        return summary

    def close(self):
        """Release the temporary input snapshot. Repeated calls are harmless."""
        self._index = None
        self._module = self._stream = None
        self._state = "closed"

    def _rows(self, split):
        return batches(self._index, self._description.partitions[split], self._size)

    def _design(self, rows):
        import numpy as np

        d = self._description
        x = (d.inputs.encode(rows) if isinstance(self._model, MLP)
             else self._model.design(rows, d.features, d.means, d.scales))
        y = np.array([self._target(row[d.request.quantity]) for row in rows], dtype=d.precision)
        return x, y

    def _batches(self, epoch):
        if self._stream is not None and self._state == "running":
            return self._stream.batches(epoch)
        d = self._description
        return training_batches(self._index, d.partitions["train"], self._size,
                                seed=d.report.effective["seed"], epoch=epoch, order=self._order)

    def _step(self, batch):
        import numpy as np

        consumed = len(batch.keys)
        if (not 0 < consumed <= self._size or len(batch.valid) != self._size
                or batch.keys != tuple(r[self._description.request.key[0]] for r in batch.records)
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
                              self._model.intercept, request=d.request, feature_units=d.feature_units)
        pairs = ((p, row[d.request.quantity]) for rows in self._rows("train")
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
        if isinstance(self._model, MLP):
            d = self._description
            self._fitted = FittedMLP(d.inputs, d.target, self._model,
                                     self._module.providers()["model"].capture(), request=d.request,
                                     feature_units=d.feature_units)
        elif self._module is not None:
            self._select(self._module.coefficients)
        keys = self._description.partitions[split]
        predictions = (self._fitted.predict(rows)["prediction"] for rows in self._rows(split))
        request = self._description.request
        references = {key: self._index[key][request.quantity] for key in keys}
        self._metrics, self._answer = evaluate(predictions, references, keys, self._reducers,
                                                split, retain, key=request.key[0], unit=request.unit)
        return {name: score.value for name, score in self._metrics.items()}

    def _check_progress(self, snapshots, progress, start):
        cursor = snapshots["iterator"]
        count = len(self._description.partitions["train"])
        batches = (count + self._size - 1) // self._size
        current = (cursor["offset"] + self._size - 1) // self._size
        expected = progress.epochs * count + cursor["offset"]
        draws = {"training_items": expected} if self._order is not None else {}
        if (cursor["epoch"] != progress.epochs or expected != progress.consumed
                or progress.steps + progress.skipped != progress.epochs * batches + current
                or not 0 <= progress.steps - start <= current
                or start > progress.epochs * batches
                or snapshots["optimiser"]["updates"] != progress.steps
                or progress.updates != {"default": progress.steps} or progress.draws != draws):
            raise ValueError("Host progress and training state disagree.")

    def _providers(self):
        return {**self._module.providers(), "iterator": self._stream}

    def _training_pairs(self):
        # Compare the selected model in the float32 target space used for updates.
        for rows in self._rows("train"):
            x, y = self._design(rows)
            yield from zip(self._fitted._forward(x), y.tolist(), strict=True)

    def _job(self, folder, retain):
        d = self._description
        artifacts = {}

        def export():
            if isinstance(self._fitted, FittedMLP):
                weight = self._measure(len(d.partitions["train"]))
                self._train_mse = self._cost(self._training_pairs(), weight)
                self._objective = self._train_mse
                if not isfinite(self._objective):
                    raise ValueError("Nonfinite training objective.")
            if folder:
                artifacts["fitted"] = str(self._fitted.save(folder.path / "fitted.json"))
            return self._fitted

        def evaluate_split(split):
            values = self._evaluate(split, retain)
            if split == "validation":
                return {"val/" + name.split("/", 1)[1]: value for name, value in values.items()}
            return values

        common = dict(split=d.report.effective["evaluation"]["split"], evaluate=evaluate_split,
                      export=export, close=self.close, artifacts=artifacts)
        if self._module is None:
            return DirectJob(solve=self._solve, **common)
        options = dict(self._procedure.checkpoint or {})
        every = self._procedure.validate_every_steps
        if options.get("monitor") and every is None:
            every = "epoch"
        checkpoints = None
        if folder:
            if "every_steps" in options:
                options["every_steps"] = int(options["every_steps"])
            elif not options and self._procedure.max_steps:
                options["every_steps"] = self._procedure.max_steps
            checkpoints = Checkpoints(folder.path / "checkpoints", manifest=folder.identity,
                                      replayable=d.replayable, **options)
        return IterativeJob(batches=self._batches, step=self._step,
                            max_steps=self._procedure.max_steps, max_epochs=self._procedure.max_epochs,
                            validate_every=every, checkpoints=checkpoints, providers=self._providers,
                            check_progress=self._check_progress, **common)

    def _restart(self, path):
        if self._module is None:
            raise _binding("/algorithm/procedure", "Restart requires a training procedure.")
        fitted = Fitted.load(path)
        d = self._description
        if fitted.request != d.request or fitted.feature_units != d.feature_units:
            raise _binding("/problem/requests/prediction", "Restart requires the same scalar request and input units.")
        if isinstance(self._model, MLP):
            if (not isinstance(fitted, FittedMLP) or fitted.inputs != d.inputs
                    or fitted.target != d.target or fitted.model != self._model):
                raise _binding("/representation/inputs", "Restart requires identical model and transforms.")
            self._module.providers()["model"].restore(fitted.parameters)
            return
        if not isinstance(fitted, Fitted) or (
                fitted.features, fitted.means, fitted.scales, fitted.intercept) != (
                d.features, d.means, d.scales, self._model.intercept):
            raise _binding("/representation/inputs", "Restart requires identical fitted coordinates.")
        self._module.providers()["model"].restore({"coefficients": list(fitted.coefficients)})

    def run(self, *, retain_predictions=True, run_dir=None):
        """Execute once, optionally recording the run in a new directory.

        Checkpoint settings without a directory create a folder under runs/.
        A declaration without either option runs entirely in memory.
        """
        return self._execute(retain_predictions, run_dir, "run", None)

    def _execute(self, retain_predictions, run_dir, kind, parent):
        if self._state != "ready":
            raise RuntimeError("This preparation has already run or closed.")
        if type(retain_predictions) is not bool:
            raise TypeError("retain_predictions must be a boolean.")
        self._state = "running"
        d = self._description
        folder = None
        try:
            if kind == "restart":
                self._restart(parent)
            if run_dir is not None or kind != "run" or getattr(self._procedure, "checkpoint", None):
                folder = RunFolder(run_dir, d, self._module is not None, retain_predictions, kind, parent)
            job = self._job(folder, retain_predictions)
            record = execute(job, resume=parent) if kind == "resume" else execute(job)
        except ExecutionError as error:
            if folder:
                checkpoints = getattr(job, "checkpoints", None)
                folder.finish(error.record, checkpoints=checkpoints)
            raise
        finally:
            if self._state != "closed":
                self.close()

        answers = MappingProxyType({"prediction": self._answer}) if retain_predictions else None
        reason = None if retain_predictions else "Streamed away by request. " + d.recovery
        artifacts = record.artifacts
        if folder:
            results = {"train_mse": self._train_mse, "train_objective": self._objective,
                       "metrics": self._metrics, "predictions": answers, "absence_reason": reason}
            artifacts = MappingProxyType(folder.finish(
                record, results=results, checkpoints=getattr(job, "checkpoints", None)))
        return Run(d, record.fitted, self._train_mse, self._objective, self._metrics, answers,
                   retain_predictions, reason, record.status, record.events, artifacts, self._reducers)
