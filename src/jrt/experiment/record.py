"""Local evidence for the scalar adapter, separate from inference and training state."""

import json
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from uuid import uuid4

from jrt.ml.training import execution_settings
from jrt.run.checkpoint import write_json
from jrt.utils.hashing import fingerprint

from .config import redact, thaw
from .fitted import transforms


def _plain(value):
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


def _revision():
    def git(*args):
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL,
                                       text=True, timeout=5).strip()

    try:
        return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return None


def _code(root):
    for item in root.iterdir():
        if item.is_dir() and item.name != "__pycache__":
            for name, contents in _code(item):
                yield item.name + "/" + name, contents
        elif item.name.endswith((".py", ".schema.json")):
            yield item.name, item.read_text(encoding="utf-8")


def _environment(training, precision):
    packages = ["numpy", "PyYAML", "jsonschema"]
    device = "cpu"
    if training:
        packages.extend(("jax", "jaxlib", "flax", "optax"))
        device = execution_settings(precision)
    return {"python": platform.python_version(), "machine": platform.machine(),
            "system": platform.system(), "device": device,
            "packages": {name: version(name) for name in packages},
            "jrt_source": fingerprint(dict(_code(files("jrt"))))}


def identity(description, training):
    """Describe the inputs and fitted coordinates that an execution depends on."""
    d = description
    effective = thaw(d.report.effective)
    mapping = {"features": list(d.features), "means": list(d.means), "scales": list(d.scales),
               "fitted_on": "train", "target": "identity"}
    if d.target is not None:
        mapping = {**transforms(d.inputs, d.target, d.request, d.feature_units), "fitted_on": "train",
                   "columns": thaw(d.inputs.columns), "ddof": 0, "unit": d.request.unit}
    if d.feature_units:
        mapping["feature_units"] = list(d.feature_units)
    components = {}
    for path, entry in d.report._entries.items():
        target = entry.target if hasattr(entry.target, "__qualname__") else type(entry.target)
        components[path] = [entry.name, target.__module__, target.__qualname__]
    return {
        "effective": effective, "components": components, "environment": _environment(training, d.precision),
        "data": d.snapshot, "partitions": thaw(d.partitions), "precision": d.precision,
        "catalogue": fingerprint([d.features, effective["problem"], effective["data"].get("bindings")]),
        "transforms": mapping,
        "streams": {"split": "catalogue" if effective["data"]["split"]["_target_"] == "catalogue" else "seed",
                    "training": "jrt/train/{seed}/{epoch}" if "sampler" in effective["data"] else "membership",
                    "evaluation": "ordered membership"},
    }


class RunFolder:
    """Own one new local run directory and its atomic outcome record."""

    def __init__(self, path, description, training, retain, kind, parent):
        run_id = uuid4().hex
        self.path = Path(path or Path("runs") / run_id).absolute()
        self.manifest = self.path / "manifest.json"
        self.identity = identity(description, training)
        self._record = {
            "format": "jrt.run.v1", "id": run_id, "kind": kind, "status": "running",
            "parent": redact(str(Path(parent).absolute())) if parent is not None else None,
            "revision": _revision(), "identity": self.identity,
            "declaration": thaw(description.report.declaration),
            "source": redact(str(description.location)) if description.location else None,
            "recovery": description.recovery, "replayable": description.replayable,
            "retain_predictions": retain,
        }
        self.path.mkdir(parents=True)
        write_json(self.manifest, self._record)

    def finish(self, record, *, results=None, checkpoints=None):
        """Keep a structured outcome without including private exception text."""
        history = self.path / "history.json"
        write_json(history, _plain(record.events))
        references = {"manifest": str(self.manifest), "history": str(history),
                      **record.artifacts}
        if checkpoints:
            references.update(checkpoints.artifacts)
            if checkpoints.parent:
                self._record["parent"] = redact(str(checkpoints.parent))
        outcome = {**self._record, "status": record.status, "issue": _plain(record.issue),
                   "fit": _plain(record.fit), "progress": _plain(record.progress),
                   "artifacts": references, "results": _plain(results)}
        write_json(self.manifest, outcome)
        return references


def read_record(path):
    """Read a versioned run manifest. Registrations and sources stay caller-supplied."""
    path = Path(path)
    if path.is_dir():
        path = path / "manifest.json"
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict) or record.get("format") != "jrt.run.v1":
        raise ValueError("Unsupported run record.")
    return record
