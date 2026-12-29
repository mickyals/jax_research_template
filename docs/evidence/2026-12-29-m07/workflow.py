"""Recreate RUN-02, its scored table and a separate-process continuation."""

import csv
import json
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from jrt.experiment import Fitted
from jrt.run.checkpoint import load
from jrt.utils.hashing import sha256_file

checks = runpy.run_path(str(ROOT / "tests/integration/test_housing_mlp.py"))


def verify(output, folder):
    rows, parts = checks["fixture"]()
    study = checks["workflow"]()
    prepared = study.prepare(source=list(rows.values()))
    assert prepared.describe().partitions == parts
    run = prepared.run(run_dir=folder / "parent")
    record = json.loads(Path(run.artifacts["manifest"]).read_text())
    identity = record["identity"]
    validation = []
    for path in (folder / "parent/checkpoints").glob("*.json"):
        if path.name == "latest.json":
            continue
        manifest, state = load(path)
        epoch = manifest["progress"]["epochs"]
        _, rmse, mae = checks["reference"](rows, parts, state["model"], "validation")
        metrics = [e.metrics for e in run.history if e.name == "validated"][epoch - 1]
        np.testing.assert_allclose([metrics["val/rmse"], metrics["val/mae"]],
                                   [rmse, mae], atol=1e-5, rtol=1e-5)
        validation.append({"epoch": epoch, **metrics, "numpy_rmse": rmse, "numpy_mae": mae})
    validation.sort(key=lambda row: row["epoch"])
    chosen = min(validation, key=lambda row: row["numpy_rmse"])["epoch"]
    best, snapshot = load(run.artifacts["best"])
    assert chosen == best["progress"]["epochs"] == 1
    expected, rmse, mae = checks["reference"](rows, parts, snapshot["model"], "test")
    answer = run.predictions["prediction"]
    assert answer.keys["house_id"] == parts["test"]
    assert answer.unit == "CAD" and all(answer.valid) and np.isfinite(answer.values).all()
    np.testing.assert_allclose(answer.values, expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose([run.metrics["test/rmse"].value, run.metrics["test/mae"].value],
                               [rmse, mae], atol=1e-5, rtol=1e-5)
    inputs = [{k: v for k, v in rows[key].items() if k != "price"} for key in reversed(run.keys)]
    keys, prices, valid, unit, layout = checks["reload_prices"](run.artifacts["fitted"], inputs, folder)
    assert keys == list(reversed(run.keys)) and unit == "CAD" and all(valid)
    assert layout == run.fitted.layout_id and prices == list(reversed(answer.values))
    subprocess.run([sys.executable, "-I", __file__, "--continue", str(folder)], check=True)
    child = json.loads((folder / "child/manifest.json").read_text())
    assert child["results"] == record["results"]
    assert Fitted.load(child["artifacts"]["fitted"]) == run.fitted
    for name in ("best", "latest"):
        assert load(child["artifacts"][name]) == load(run.artifacts[name])

    output.mkdir(parents=True, exist_ok=True)
    with (output / "prices.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["house_id", "reference_cad", "numpy_cad", "selected_cad", "reloaded_cad"])
        for key, ref, value, fresh in zip(run.keys, expected, answer.values, reversed(prices), strict=True):
            writer.writerow([key, rows[key]["price"], ref, value, fresh])

    summary = {
        "run_id": record["id"], "resume_id": child["id"], "revision": record["revision"],
        "identity": identity, "override": {"algorithm.procedure.max_epochs": [100, 2]},
        "validation": validation, "selected_epoch": chosen, "progress": record["progress"],
        "test": record["results"]["metrics"], "numpy_test_rmse": rmse, "numpy_test_mae": mae,
        "max_abs_numpy_difference_cad": float(max(abs(expected - answer.values))),
        "fresh_process_exact_raw_prices": len(keys),
        "fresh_process_resume": {"from_step": best["progress"]["steps"],
                                 "to_step": child["progress"]["steps"],
                                 "best_latest_and_results_exact": True},
        "sha256": {name: sha256_file(run.artifacts[name]) for name in ("fitted", "latest", "best")},
    }
    (output / "workflow.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--continue":
        folder = Path(sys.argv[2])
        parent = json.loads((folder / "parent/manifest.json").read_text())
        rows, _ = checks["fixture"]()
        checks["workflow"]().resume(parent["artifacts"]["best"], source=list(rows.values()),
                                    run_dir=folder / "child")
    else:
        with TemporaryDirectory() as directory:
            verify(Path(sys.argv[1]), Path(directory))
