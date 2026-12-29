"""Exercise the requested JAX backend and check the M06 trace against NumPy."""

import json
import os
from pathlib import Path
import random
import runpy
import sys
from tempfile import TemporaryDirectory

import jax
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))


def probe():
    backend = {"cpu": "cpu", "cuda": "gpu"}[os.environ["JAX_PLATFORMS"]]
    assert jax.default_backend() == backend and not jax.config.jax_disable_jit
    device = jax.devices()[0]
    products = {}
    for dtype in (np.float32, np.float64):
        with jax.enable_x64(dtype == np.float64):
            x = np.array([[1, 2], [3, 4]], dtype=dtype)
            y = jax.jit(lambda a: a @ a.T)(x).block_until_ready()
            assert y.devices() == {device} and device.platform == backend and y.dtype == dtype
            np.testing.assert_array_equal(y, x @ x.T)
            products[y.dtype.name] = y.tolist()
    return {"platform": backend, "device": device.device_kind, "products": products}


def replay(folder, platform):
    # Same two epochs and prefetch as SAVE-06. No state crosses backends.
    case = runpy.run_path(str(ROOT / "tests/recovery/test_continuation.py"))
    rows = case["rows"]()
    parent = folder / "parent"
    with pytest.MonkeyPatch.context() as patch:
        trace = case["trace"](patch)
        run = case["study"](interval=1, epochs=2).run(source=rows, run_dir=parent)
    first = next(p for p, m, _ in case["boundaries"](parent) if m["progress"]["steps"] == 1)
    record = json.loads(Path(run.artifacts["manifest"]).read_text())
    device = record["identity"]["environment"]["device"]
    assert device["platform"] == platform and device["x64_during_update"]
    child = case["fresh_resume"](parent, first, folder / "child")
    assert child["steps"] == 1 and child["trace"] == trace[1:]
    load = case["checkpoint"].load
    for key in ("best", "latest"):
        assert load(run.artifacts[key]) == load(child["artifacts"][key]), key
    assert case["Fitted"].load(child["artifacts"]["fitted"]) == run.fitted

    # X has two rows [1, x]. g = 2 X.T (X theta - y) / 2.
    # Accumulate both moments from zero using only the reference trajectory.
    data = {row["house_id"]: row for row in rows}
    keys = sorted(data)
    random.Random(42).shuffle(keys)
    theta, m, v = np.zeros((3, 2), dtype=np.float64)
    errors = {}
    assert len(trace) == 6
    for i, step in enumerate(trace):
        epoch, batch = divmod(i, 3)
        order = keys[:6]
        random.Random(f"jrt/train/42/{epoch}").shuffle(order)
        ids = order[2*batch:2*batch+2]
        state = step["state"]
        assert step["keys"] == ids and step["draws"] == {"training_items": 2}
        assert state["iterator"] == {"epoch": epoch, "offset": 2*batch+2}
        assert step["updates"] == {"default": 1}
        t, mean, square = state["optimiser"]["leaves"]
        assert t == state["optimiser"]["updates"] == i + 1
        x = np.array([[1., data[k]["x"]] for k in ids])
        y = np.array([data[k]["price"] for k in ids])
        grad = x.T @ (x @ theta - y)
        m = .9 * m + .1 * grad
        v = .999 * v + .001 * grad**2
        theta = theta - .1 * (m / (1 - .9**t)) / (np.sqrt(v / (1 - .999**t)) + 1e-8)
        for name, actual, ref in [
            ("gradient", step["gradient"], grad), ("m", mean, m), ("v", square, v),
            ("coefficients", state["model"]["coefficients"], theta),
        ]:
            assert np.isfinite([actual, ref]).all()
            np.testing.assert_allclose(actual, ref, atol=1e-10, rtol=1e-9,
                                       err_msg=f"step {t} {ids} {name}")
            errors[name] = max(errors.get(name, 0.), float(np.max(np.abs(actual - ref))))
    return {"max_abs_numpy_difference": errors, "exact_resumed_steps": len(child["trace"]),
            "best_latest_and_fit_exact": True, "trace": trace}


if __name__ == "__main__":
    result = probe()
    with TemporaryDirectory() as tmp:
        result["adam"] = replay(Path(tmp), result["platform"])
    print(json.dumps(result, indent=2, allow_nan=False))
