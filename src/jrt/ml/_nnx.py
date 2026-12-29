"""Optional JAX implementation of a float64 linear transition."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx


class LinearMean(nnx.Module):
    """Map the prepared design, including any intercept column, to scalar means."""

    def __init__(self, width):
        self.coefficients = nnx.Param(jnp.zeros(width, dtype=jnp.float64))

    def __call__(self, design):
        return design @ self.coefficients[...]


def _objective(graph, estimator, offset, strength, params, x, y, valid):
    model = nnx.merge(graph, params)
    predictions = model(x)
    mse = estimator.estimate(predictions, y, valid)
    penalty = strength * jnp.sum(jnp.square(model.coefficients[...][offset:]))
    return mse + penalty, (mse, predictions)


_gradient = jax.value_and_grad(_objective, argnums=4, has_aux=True)


@jax.jit(static_argnums=(0, 1, 2, 3))
def _transition(graph, estimator, offset, tx, strength, params, opt_state, x, y, valid):
    (objective, (mse, _)), grads = _gradient(graph, estimator, offset, strength, params, x, y, valid)
    updates, state = tx.update(grads, opt_state, params)
    candidate = optax.apply_updates(params, updates)
    leaves = jax.tree.leaves((objective, mse, grads, candidate, state))
    finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(v)) for v in leaves]))
    return candidate, state, jnp.stack([mse, objective, finite])


class LinearUpdate:
    """Keep live state separate from candidate parameters and optimiser buffers."""

    def __init__(self, width, name, rate, intercept, strength, estimator):
        self.offset = int(intercept)
        self.strength = float(strength)
        self.estimator = estimator
        self.tx = {"sgd": optax.sgd, "adam": optax.adam}[name](float(rate))
        with jax.enable_x64():
            self.graph, self.params = nnx.split(LinearMean(width))
            self.state = self.tx.init(self.params)
        if self.params["coefficients"][...].dtype != jnp.float64:
            raise ValueError("The selected device cannot supply float64.")
        self.updates = 0

    def coefficients(self):
        return tuple(self.params["coefficients"][...].tolist())

    def summary(self):
        return {"coefficients": self.coefficients(), "updates": self.updates,
                "optimiser": tuple(np.asarray(v).tolist() for v in jax.tree.leaves(self.state)),
                "precision": str(self.params["coefficients"][...].dtype)}

    def step(self, x, y, valid):
        with jax.enable_x64():
            params, state, report = _transition(
                self.graph, self.estimator, self.offset, self.tx, self.strength,
                self.params, self.state, x, y, valid)
            mse, objective, finite = report.tolist()
        if not finite:
            raise ValueError("Nonfinite training transition.")
        self.params, self.state = params, state
        self.updates += 1
        return mse, objective

    def predict(self, x):
        with jax.enable_x64():
            model = nnx.merge(self.graph, self.params)
            values = np.asarray(model(jnp.asarray(x)))
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite predictions.")
        return values

    def gradient(self, x, y, valid):
        with jax.enable_x64():
            _, grads = _gradient(
                self.graph, self.estimator, self.offset, self.strength, self.params,
                jnp.asarray(x), jnp.asarray(y), jnp.asarray(valid))
        return np.asarray(grads["coefficients"][...])
