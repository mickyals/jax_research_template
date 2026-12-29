"""Isolate the float32 hidden-layer gradient product with no JRT runtime."""

import hashlib
import json
from pathlib import Path
import sys

import jax
import numpy as np


def gelu(z):
    t = np.tanh(np.sqrt(2 / np.pi) * (z + .044715 * z**3))
    derivative = .5 * (1 + t) + .5 * z * (1 - t**2) * np.sqrt(2 / np.pi) * (1 + 3 * .044715 * z*z)
    return .5 * z * (1 + t), derivative


def operands(data):
    def layer(i):
        return [data[f"before/layers/{i}/{p}"] for p in ("kernel", "bias")]

    x, y = data["x"].astype(float), data["y"].astype(float)
    assert x.shape == (64, 6) and y.shape == (64,) and data["valid"].all()
    (w0, b0), (w1, b1), (w2, b2) = map(layer, range(3))
    a, _ = gelu(x @ w0 + b0)
    h, derivative = gelu(a @ w1 + b1)
    # Mean squared error for 64 real items. Both operands have shape (64, 128).
    b = (2 * (h @ w2 + b2 - y[:, None]) / len(y)) @ w2.T * derivative
    return a.astype(np.float32), b.astype(np.float32)


if __name__ == "__main__":
    with np.load(Path(sys.argv[1]) / "step9.npz") as data:
        a, b = operands(data)
    product = jax.jit(lambda u, v: u.T @ v)(a, b).block_until_ready()
    assert product.dtype == np.float32 and product.devices() == {jax.devices()[0]}
    out = np.asarray(product)
    expected = a.astype(float).T @ b.astype(float)
    assert np.isfinite(out).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(out, expected, atol=1e-5, rtol=1e-5)
    np.save(sys.argv[2], out)
    print(json.dumps([hashlib.sha256(v.tobytes()).hexdigest() for v in (a, b, out)]))
