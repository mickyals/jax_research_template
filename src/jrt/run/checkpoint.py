"""Publish immutable training boundaries with one atomic latest/best index."""

import json
import os
import re
import tempfile
from dataclasses import fields
from pathlib import Path

from jrt.utils.hashing import fingerprint

from .records import Progress


def write_json(path, data):
    """Flush finite JSON locally, then replace the destination in one rename."""
    path = Path(path)
    stream = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with stream:
            json.dump(data, stream, allow_nan=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)
    if hasattr(os, "O_DIRECTORY"):
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate checkpoint key.")
    return data


def _read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _file(folder, digest):
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid checkpoint reference.")
    return folder / f"{digest}.json"


def _resolve(ref):
    path = Path(ref).absolute()
    if path.is_dir():
        path = path / "latest.json"
    if path.name == "latest.json":
        path = _file(path.parent, _read(path)["latest"])
    return path


def load(ref):
    """Return the verified manifest and payloads from a checkpoint or its index."""
    path = _resolve(ref)
    data = _read(path)
    if (path != _file(path.parent, fingerprint(data))
            or data.keys() != {"manifest", "snapshots"}
            or data["manifest"]["format"] != "jrt.checkpoint.v1"):
        raise ValueError("Invalid checkpoint format or content digest.")
    return data["manifest"], data["snapshots"]


def save(folder, manifest, snapshots):
    """Write a content-addressed boundary without advancing the published index."""
    folder = Path(folder).absolute()
    data = {"manifest": manifest, "snapshots": snapshots}
    path = _file(folder, fingerprint(data))
    write_json(path, data)
    return path


class Mismatch(ValueError):
    """Locate the first incompatible part without exposing data in a diagnostic."""

    def __init__(self, path, message="Incompatible checkpoint."):
        self.path = path
        super().__init__(message)


def _compare(expected, actual, path):
    if type(actual) is not type(expected):
        raise Mismatch(path)
    if isinstance(expected, dict):
        for key in sorted(expected.keys() | actual.keys()):
            child = path + "/" + key.replace("~", "~0").replace("/", "~1")
            if key not in expected or key not in actual:
                raise Mismatch(child)
            _compare(expected[key], actual[key], child)
    elif isinstance(expected, list):
        if len(actual) != len(expected) or fingerprint(expected) != fingerprint(actual):
            raise Mismatch(path)
    elif expected != actual:
        raise Mismatch(path)


def _progress(progress):
    data = {f.name: getattr(progress, f.name) for f in fields(progress)}
    return {**data, "updates": dict(progress.updates), "draws": dict(progress.draws)}


def inventory(providers):
    """Describe live owners without advancing a provider or copying its payload."""
    return {key: {"version": p.version, "export": p.export, "state": p.describe()}
            for key, p in providers.items()}


class Checkpoints:
    """Coordinate the state owners of one prepared iterative job.

    Parameters
    ----------
    directory : path-like
        New directory for this execution. The parent store stays unchanged.
    manifest : dict
        JSON data identifying the resolved computation, source and environment.
    replayable : bool
        Whether the adapter can reproduce the input and all streams exactly.
    every_steps : int, optional
        Publish after each multiple of this many completed steps. Omit for
        epoch boundaries. Always publish improvements and the final boundary.
    monitor, mode : str, optional
        Validation metric named val/<name> and either min or max. Ties keep
        the first observation. A monitor requires scheduled validation.

    Notes
    -----
    A provider owns its variables and supplies version, export, describe(),
    capture(), check(payload) and restore(payload). Checks raise on failure or return a report with an ok flag.
    Snapshots contain detached JSON data. Only export providers switch to
    the selected state after the final resumable boundary has been published.
    """

    def __init__(self, directory, *, manifest, replayable, every_steps=None, monitor=None, mode=None):
        if every_steps is not None and (type(every_steps) is not int or every_steps <= 0):
            raise ValueError("Expected a positive checkpoint interval.")
        if monitor is not None or mode is not None:
            if not isinstance(monitor, str) or not monitor.startswith("val/") or mode not in ("min", "max"):
                raise ValueError("Supply a validation monitor and min or max mode.")
        if type(replayable) is not bool:
            raise TypeError("Specify replay capability.")
        self.directory = Path(directory).absolute()
        self._manifest = manifest
        self._replayable = replayable
        self._interval = every_steps
        self._monitor = monitor
        self._mode = mode
        self._score = self._best = self._latest = None
        self.start = 0
        self.parent = None

    @property
    def artifacts(self):
        """Return immutable boundary paths available to this execution."""
        return {key: str(path) for key, path in (("latest", self._latest), ("best", self._best))
                if path is not None}

    def begin(self, job, budget, resume):
        """Bind providers and check the entire parent before restoring any value."""
        if self._monitor and job.validate_every is None:
            raise ValueError("A validation monitor requires a schedule.")
        self._providers = dict(job.providers())
        if not self._providers or len({id(p) for p in self._providers.values()}) != len(self._providers):
            raise ValueError("Supply distinct named state providers.")
        self._check_progress = job.check_progress
        self._identity = json.loads(json.dumps({
            "settings": self._manifest, "providers": inventory(self._providers), "replayable": self._replayable,
            "max_steps": budget.max_steps, "max_epochs": budget.max_epochs,
            "finite": job.finite, "validate_every": job.validate_every,
            "monitor": self._monitor, "mode": self._mode, "every_steps": self._interval,
        }, allow_nan=False))
        self.directory.mkdir(parents=True)
        if resume is None:
            return budget
        if not self._replayable:
            raise Mismatch("/manifest/replayable", "This source cannot replay exactly.")
        path = _resolve(resume)
        self.parent = path
        manifest, snapshots, progress = self._check(path, resume=True)
        best = manifest["best"]
        if best not in (None, "self"):
            chosen, payload, prior = self._check(_file(path.parent, best))
            if (chosen["best"] != "self" or chosen["score"] != manifest["score"]
                    or prior.steps > progress.steps or prior.epochs > progress.epochs):
                raise Mismatch("/manifest/best")
        for name, provider in self._providers.items():
            try:
                provider.restore(snapshots[name])
            except Exception as error:
                raise Mismatch(f"/snapshots/{name}", "Provider restoration failed.") from error
        # No child snapshot is available until every restore has succeeded.
        if best not in (None, "self"):
            save(self.directory, chosen, payload)
        self.start = manifest["epoch_start"]
        self._publish(manifest, snapshots)
        return progress

    def _validate(self, snapshots, progress, start):
        if snapshots.keys() != self._providers.keys():
            raise Mismatch("/snapshots")
        for name, provider in self._providers.items():
            try:
                report = provider.check(snapshots[name])
                if report is not None and not report.ok:
                    raise ValueError("State provider rejected its snapshot.")
            except Exception as error:
                raise Mismatch(f"/snapshots/{name}") from error
        if (type(start) is not int or not 0 <= start <= progress.steps
                or (progress.max_steps is not None and progress.steps > progress.max_steps)
                or (progress.max_epochs is not None and progress.epochs > progress.max_epochs)):
            raise Mismatch("/manifest/progress")
        try:
            self._check_progress(snapshots, progress, start)
        except Exception as error:
            raise Mismatch("/manifest/progress") from error

    def _check(self, path, *, resume=False):
        manifest, snapshots = load(path)
        if resume and not manifest["identity"]["replayable"]:
            raise Mismatch("/manifest/identity/replayable", "The original source cannot replay exactly.")
        _compare(self._identity, manifest["identity"], "/manifest/identity")
        counters = manifest["progress"]
        for key in ("max_steps", "max_epochs"):
            _compare(self._identity[key], counters[key], "/manifest/progress/" + key)
        progress = Progress(**counters)
        _compare(_progress(progress), counters, "/manifest/progress")
        self._validate(snapshots, progress, manifest["epoch_start"])
        every = self._identity["validate_every"]
        observed = progress.epochs > 0 if every == "epoch" else bool(every and progress.steps >= every)
        selected = self._monitor is not None and observed
        if ((manifest["best"] is not None) != selected
                or (manifest["score"] is not None) != selected
                or selected and type(manifest["score"]) not in (int, float)):
            raise Mismatch("/manifest/best")
        return manifest, snapshots, progress

    def _publish(self, manifest, snapshots):
        latest = save(self.directory, manifest, snapshots)
        ref = manifest["best"]
        best = None if ref is None else latest if ref == "self" else _file(self.directory, ref)
        write_json(self.directory / "latest.json", {
            "latest": latest.stem, "best": best.stem if best else None,
        })
        self._latest, self._best, self._score = latest, best, manifest["score"]

    def boundary(self, progress, start, metrics, *, epoch=False, final=False):
        """Capture after validation and before switching to any selected weights."""
        score = self._score
        improved = False
        if self._monitor and metrics is not None:
            value = metrics[self._monitor]
            improved = score is None or (value < score if self._mode == "min" else value > score)
            if improved:
                score = value
        due = epoch if self._interval is None else not epoch and progress.steps % self._interval == 0
        if not (due or improved or final):
            return
        best = "self" if improved else self._best.stem if self._best else None
        snapshots = {name: p.capture() for name, p in self._providers.items()}
        self._validate(snapshots, progress, start)
        self._publish({"format": "jrt.checkpoint.v1", "identity": self._identity,
                       "progress": _progress(progress), "epoch_start": start,
                       "score": score, "best": best}, snapshots)

    def select(self):
        """Apply the selected inference state only, leaving latest on disk."""
        if self._monitor and self._best is None:
            raise ValueError("No observed validation score for selection.")
        if self._best:
            _, snapshots, _ = self._check(self._best)
            for name, provider in self._providers.items():
                if provider.export:
                    provider.restore(snapshots[name])
            return str(self._best)
