"""Compare this CPU run with M06/M07. Optionally compare a new GPU fit with CPU."""

import csv
import json
import math
from pathlib import Path
import sys

EVIDENCE = Path(__file__).resolve().parents[1]


def compare(reference, candidate, *, historical):
    maxima = {}

    def close(name, key, value, expected, *, bits=32):
        atol, rtol = {32: (1e-5, 1e-5), 64: (1e-10, 1e-9)}[bits]
        assert math.isfinite(value) and math.isfinite(expected), (name, key, value, expected)
        error = abs(value - expected)
        limit = atol + rtol * abs(expected)
        assert error <= limit, (name, key, value, expected, error, limit)
        maxima[name] = max(maxima.get(name, 0.), error)

    def read(folder, platform):
        result = json.loads((folder / "workflow.json").read_text())
        env = result["identity"]["environment"]
        device = env.pop("device")
        assert device["platform"] == platform, (folder, "expected", platform, "got", device["platform"])
        assert not device["disable_jit"]
        assert not device["x64_during_update"]
        assert device["matmul_precision"] in (None, "highest")
        if historical and folder == reference:
            assert device["matmul_precision"] is None
        assert result["identity"]["precision"] == "float32"
        assert result["fresh_process_exact_raw_prices"] == 64
        assert result["fresh_process_resume"] == {
            "from_step": 8, "to_step": 16, "best_latest_and_results_exact": True}
        with (folder / "prices.csv").open(newline="") as stream:
            prices = list(csv.DictReader(stream))
        ids = [r["house_id"] for r in prices]
        expected = result["identity"]["partitions"]["test"]
        for i, (actual, key) in enumerate(zip(ids, expected, strict=True)):
            assert actual == key, ("house_id", i, actual, key)
        assert len(ids) == len(set(ids)) == 64
        if historical and folder == reference:
            trace = json.loads((EVIDENCE / "2026-12-29-m06/replay.json").read_text())["original"]
        else:
            control = json.loads((folder / "controls.json").read_text())
            assert control["platform"] == platform and control["device"] == device["kind"]
            assert control["adam"]["exact_resumed_steps"] == 5
            assert control["adam"]["best_latest_and_fit_exact"]
            trace = control["adam"]["trace"]
        return result, prices, trace, device["matmul_precision"]

    old, base, original, cpu_mode = read(reference, "cpu")
    new, rows, trace, mode = read(candidate, "cpu" if historical else "gpu")
    if not historical:
        assert mode == cpu_mode, ("matmul_precision", cpu_mode, mode)
    # Exact host metadata includes the keyed partitions, fitted mapping and declaration.
    for key in ("identity", "progress", "override", "selected_epoch"):
        assert new[key] == old[key], key
    assert new["selected_epoch"] == 1 and len(new["validation"]) == 2
    for a, b in zip(new["validation"], old["validation"], strict=True):
        assert a["epoch"] == b["epoch"]
        for metric in ("mae", "rmse"):
            name = "val/" + metric
            close(name, a["epoch"], a[name], b[name])
            close(name + "_vs_numpy", a["epoch"], a[name], a["numpy_" + metric])
    for metric in ("mae", "rmse"):
        name = "test/" + metric
        a, b = new["test"][name], old["test"][name]
        for key in ("count", "excluded", "unit", "metric", "population", "split"):
            assert a[key] == b[key], (name, key)
        close(name, metric, a["value"], b["value"])
        close(name + "_vs_numpy", metric, a["value"], new["numpy_test_" + metric])
    for a, b in zip(rows, base, strict=True):
        key = a["house_id"]
        assert key == b["house_id"] and a["reference_cad"] == b["reference_cad"], key
        assert a["selected_cad"] == a["reloaded_cad"], key
        close("price_cad", key, float(a["selected_cad"]), float(b["selected_cad"]))
        close("price_vs_numpy", key, float(a["selected_cad"]), float(a["numpy_cad"]))

    assert len(trace) == 6
    for t, (a, b) in enumerate(zip(trace, original, strict=True), 1):
        for key in ("keys", "draws", "updates"):
            assert a[key] == b[key], (t, key)
        x, y = a["state"], b["state"]
        assert x["iterator"] == y["iterator"], t
        u, v = x["optimiser"], y["optimiser"]
        assert u["updates"] == v["updates"] == u["leaves"][0] == v["leaves"][0] == t
        for name, left, right in [
            ("gradient", a["gradient"], b["gradient"]),
            ("coefficients", x["model"]["coefficients"], y["model"]["coefficients"]),
            ("m", u["leaves"][1], v["leaves"][1]), ("v", u["leaves"][2], v["leaves"][2]),
        ]:
            assert len(left) == 2
            for i, (actual, expected) in enumerate(zip(left, right, strict=True)):
                close(name, (t, i), actual, expected, bits=64)
    return maxima


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: compare.py CPU_DIR [GPU_DIR]")
    cpu = Path(sys.argv[1])
    results = {"cpu_vs_prior": compare(EVIDENCE / "2026-12-29-m07", cpu, historical=True)}
    if len(sys.argv) == 3:
        results["gpu_vs_cpu"] = compare(cpu, Path(sys.argv[2]), historical=False)
    print(json.dumps({"max_absolute_differences": results}, indent=2, allow_nan=False))
