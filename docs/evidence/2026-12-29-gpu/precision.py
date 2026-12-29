"""Diagnose a default CUDA RUN-02 fit without replacing the acceptance result."""

import csv
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from jrt.experiment import Fitted
from jrt.run.checkpoint import load


def differences(values, reference, keys):
    assert len(values) == len(reference) == len(keys)
    assert np.isfinite([values, reference]).all()
    delta = np.abs(np.subtract(values, reference))
    limit = 1e-5 + 1e-5 * np.abs(reference)
    bad = np.flatnonzero(delta > limit)
    result = {"outside_limit": len(bad), "max_abs_cad": float(delta.max())}
    if len(bad):
        i = bad[0]
        result["first_failure"] = [keys[i], float(values[i]), float(reference[i]), float(limit[i])]
    return result


def diagnose(parent, cpu, directory):
    checks = runpy.run_path(str(ROOT / "tests/integration/test_housing_mlp.py"))
    rows, parts = checks["fixture"]()
    record = json.loads((parent / "manifest.json").read_text())
    path = record["artifacts"]
    device = record["identity"]["environment"]["device"]
    assert device["platform"] == jax.default_backend() == "gpu"
    assert device["matmul_precision"] is None and jax.config.jax_default_matmul_precision is None
    cpu_record = json.loads((cpu / "workflow.json").read_text())
    assert cpu_record["identity"]["environment"]["device"]["platform"] == "cpu"
    for field in record["identity"]:
        if field != "environment":
            assert record["identity"][field] == cpu_record["identity"][field], field
    history = json.loads(Path(path["history"]).read_text())
    epochs = [event["metrics"] for event in history if event["name"] == "validated"]
    output = {"run_id": record["id"], "device": device, "validation": []}
    for i, name in enumerate(("best", "latest"), 1):
        manifest, state = load(path[name])
        assert manifest["progress"]["epochs"] == i
        _, rmse, mae = checks["reference"](rows, parts, state["model"], "validation")
        output["validation"].append({"epoch": i, **epochs[i - 1], "numpy_rmse": rmse, "numpy_mae": mae})
    fit = Fitted.load(path["fitted"])
    _, best = load(path["best"])
    expected, rmse, mae = checks["reference"](rows, parts, best["model"], "test")
    keys = list(parts["test"])
    inputs = [{k: v for k, v in rows[key].items() if k != "price"} for key in keys]
    result = record["results"]["predictions"]["prediction"]
    assert result["keys"]["house_id"] == keys and result["unit"] == "CAD" and all(result["valid"])
    ids, fresh, valid, unit, layout = checks["reload_prices"](path["fitted"], inputs[::-1], directory)
    assert ids == keys[::-1] and unit == "CAD" and all(valid) and layout == fit.layout_id
    for order, values in [("reversed", fresh[::-1]), ("original", checks["reload_prices"](
            path["fitted"], inputs, directory)[1])]:
        wrong = [i for i, (a, b) in enumerate(zip(values, result["values"], strict=True)) if a != b]
        diff = differences(values, result["values"], keys)
        diff["exact_keys"] = len(keys) - len(wrong)
        if wrong:
            i = wrong[0]
            diff["first_unequal"] = [keys[i], values[i], result["values"][i]]
        output["reload_" + order] = diff
    output["test"] = {"numpy_rmse": rmse, "numpy_mae": mae, **record["results"]["metrics"]}
    with (cpu / "prices.csv").open() as stream:
        base = list(csv.DictReader(stream))
    assert [r["house_id"] for r in base] == keys
    output["gpu_vs_cpu"] = differences(result["values"], [float(r["selected_cad"]) for r in base], keys)
    # The fitted export, encoded matrix, column mapping and CAD conversion are fixed.
    encoded = fit.encode(inputs)
    for mode in ("default", "tensorfloat32", "highest"):
        with jax.default_matmul_precision(mode):
            answer = fit.predict(encoded)["prediction"]
        assert list(answer.keys["house_id"]) == keys and all(answer.valid) and answer.unit == "CAD"
        output[mode] = differences(answer.values, expected, keys)
        output[mode]["matches_saved_answers"] = list(answer.values) == result["values"]
    child = checks["workflow"]().resume(path["best"], source=list(rows.values()), run_dir=directory / "child")
    output["resume"] = {k: load(child.artifacts[k]) == load(path[k]) for k in ("best", "latest")}
    output["resume"]["fit"] = child.fitted == fit
    output["resume"]["results"] = (
        json.loads(Path(child.artifacts["manifest"]).read_text())["results"] == record["results"])
    return output


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        result = diagnose(Path(sys.argv[1]), Path(sys.argv[2]), Path(tmp))
        print(json.dumps(result, allow_nan=False, indent=2))
        assert all(result["resume"].values()), result["resume"]
        assert result["reload_original"]["exact_keys"] == result["reload_reversed"]["exact_keys"] == 64
        assert result["default"]["outside_limit"] == result["gpu_vs_cpu"]["outside_limit"] == 0
