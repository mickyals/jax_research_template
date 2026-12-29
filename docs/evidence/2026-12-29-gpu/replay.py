"""Localise a RUN-02 replay difference using detached copies around step 9."""

import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from jrt.experiment.preparation import Prepared
from jrt.run.checkpoint import load
from jrt.utils.hashing import fingerprint


def capture(directory, parent=None):
    checks = runpy.run_path(str(ROOT / "tests/integration/test_housing_mlp.py"))
    rows, _ = checks["fixture"]()
    study = checks["workflow"]()
    step = Prepared._step
    arrays = {}

    def snapshot(model, name):
        providers = model._providers()
        weights = providers["model"].capture()
        opt = providers["optimiser"].capture()
        values = {**weights, **{f"optimiser/{i}": v for i, v in enumerate(opt["leaves"])}}
        arrays.update({f"{name}/{k}": np.asarray(v) for k, v in values.items()})

    def observed(self, batch):
        current = self._module.providers()["optimiser"].updates
        if current == 8:
            inputs, targets = self._design(batch.records)
            arrays.update(keys=batch.keys, valid=batch.valid, x=inputs, y=targets)
            snapshot(self, "before")
        result = step(self, batch)
        if current == 8:
            snapshot(self, "after")
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Prepared, "_step", observed)
        args = dict(source=list(rows.values()), run_dir=directory)
        if parent is None:
            run = study.run(**args)
        else:
            record = json.loads((parent / "manifest.json").read_text())
            run = study.resume(record["artifacts"]["best"], **args)
    np.savez(directory / "step9.npz", **arrays)
    result = {k: fingerprint(load(run.artifacts[k])[1]) for k in ("best", "latest")}
    if parent is not None:
        assert load(record["artifacts"]["best"]) == load(run.artifacts["best"])
        result["same_results"] = record["results"] == json.loads((directory / "manifest.json").read_text())["results"]
        result["same_latest"] = load(record["artifacts"]["latest"]) == load(run.artifacts["latest"])
        with np.load(parent / "step9.npz") as reference:
            for k, value in arrays.items():
                expected, actual = reference[k], np.asarray(value)
                if not np.array_equal(expected, actual):
                    index = tuple(np.argwhere(expected != actual)[0])
                    result["first_difference"] = [k, list(map(int, index)), expected[index].item(),
                                                  actual[index].item()]
                    break
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    capture(*map(Path, sys.argv[1:]))
