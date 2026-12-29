"""Optional JAX implementation of a supervised transition."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from .state import ParameterState, _array


class LinearMean(nnx.Module):
    """Map the prepared design, including any intercept column, to scalar means."""

    def __init__(self, width):
        self.coefficients = nnx.Param(jnp.zeros(width, dtype=jnp.float64))

    def __call__(self, design):
        return design @ self.coefficients[...]


def _forward(activation, layers, x):
    activate = jax.nn.gelu if activation == "gelu" else jnp.tanh
    for i, (kernel, bias) in enumerate(layers):
        if i:
            x = activate(x)
        x = x @ kernel + bias
    return x


class DenseMean(nnx.Module):
    """Initialise a feed-forward scalar model using independent NNX dense layers."""

    def __init__(self, spec, width, seed):
        rngs = nnx.Rngs(seed)
        self.activation = spec.activation
        self.layers = nnx.List([nnx.Linear(n, m, rngs=rngs) for n, m in spec.dimensions(width)])

    def __call__(self, x):
        layers = ((layer.kernel[...], layer.bias[...]) for layer in self.layers)
        return _forward(self.activation, layers, x)[..., 0]


def predict_mlp(spec, x, weights):
    """Use the same forward map with detached weights and no optimiser or RNG."""
    with jax.enable_x64(False):
        layers = ((jnp.asarray(weights[f"layers/{i}/kernel"]),
                   jnp.asarray(weights[f"layers/{i}/bias"]))
                  for i in range(len(spec.hidden_dims) + 1))
        return np.asarray(_forward(spec.activation, layers, jnp.asarray(x))[..., 0])


def _variables(params):
    return {"/".join(map(str, path)): var for path, var in nnx.to_flat_state(params)}


def _objective(graph, estimator, offset, strength, params, x, y, valid):
    model = nnx.merge(graph, params)
    predictions = model(x)
    mse = estimator.estimate(predictions, y, valid)
    penalty = 0. if offset is None else strength * jnp.sum(jnp.square(model.coefficients[...][offset:]))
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


class Update:
    """Keep live state separate from candidate parameters and optimiser buffers."""

    def __init__(self, width, name, rate, intercept, strength, estimator, network, seed):
        self.linear = network is None
        self.offset = int(intercept) if self.linear else None
        self.strength = float(strength)
        self.estimator = estimator
        self.tx = {"sgd": optax.sgd, "adam": optax.adam}[name](float(rate))
        with jax.enable_x64(self.linear):
            model = LinearMean(width) if self.linear else DenseMean(network, width, seed)
            self.graph, self.params = nnx.split(model)
            self.state = self.tx.init(self.params)
        variables = _variables(self.params)
        self.dtype = np.dtype("float64" if self.linear else "float32")
        if any(v[...].dtype != self.dtype for v in variables.values()):
            raise ValueError(f"The selected device cannot supply {self.dtype}.")
        self.updates = 0
        self.parameters = ParameterState(variables, writers={"default": tuple(variables)})

    version = 1
    export = False

    def describe(self):
        """Describe the optimiser leaves in the pinned Optax tree order."""
        return {"train_writer": "default", "lifetime": "preparation", "export": False,
                "updates": {"dtype": "int", "shape": []},
                "leaves": [{"shape": list(v.shape), "dtype": str(v.dtype)}
                           for v in jax.tree.leaves(self.state)]}

    def capture(self):
        """Return detached optimiser buffers and the completed update count."""
        return {"updates": self.updates, "leaves": [v.tolist() for v in jax.tree.leaves(self.state)]}

    def _decode(self, snapshot):
        if (snapshot.keys() != {"updates", "leaves"} or type(snapshot["updates"]) is not int
                or snapshot["updates"] < 0 or not isinstance(snapshot["leaves"], list)):
            raise ValueError("Invalid optimiser snapshot.")
        templates, structure = jax.tree.flatten(self.state)
        leaves = [_array(value, template) for value, template in
                  zip(snapshot["leaves"], templates, strict=True)]
        if leaves and int(leaves[0]) != snapshot["updates"]:
            raise ValueError("Adam step differs from the update count.")
        return structure, leaves

    def check(self, snapshot):
        """Check array layout, finite moments and count without changing state."""
        self._decode(snapshot)

    def restore(self, snapshot):
        """Rebuild the existing transformation's state from checked leaves."""
        structure, leaves = self._decode(snapshot)
        with jax.enable_x64(self.linear):
            self.state = jax.tree.unflatten(structure, [jnp.asarray(v) for v in leaves])
        self.updates = snapshot["updates"]

    def coefficients(self):
        return tuple(self.params["coefficients"][...].tolist())

    def summary(self):
        model = ({"coefficients": self.coefficients()} if self.linear
                 else {"parameters": self.parameters.capture()})
        return {**model, "updates": self.updates,
                "optimiser": tuple(np.asarray(v).tolist() for v in jax.tree.leaves(self.state)),
                "precision": self.dtype.name}

    def step(self, x, y, valid):
        with jax.enable_x64(self.linear):
            params, state, report = _transition(
                self.graph, self.estimator, self.offset, self.tx, self.strength,
                self.params, self.state, x, y, valid)
            mse, objective, finite = report.tolist()
        if not finite:
            raise ValueError("Nonfinite training transition.")
        for key, variable in _variables(params).items():
            self.parameters.variables[key][...] = variable[...]
        self.state = state
        self.updates += 1
        return mse, objective

    def predict(self, x):
        with jax.enable_x64(self.linear):
            model = nnx.merge(self.graph, self.params)
            values = np.asarray(model(jnp.asarray(x)))
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite predictions.")
        return values

    def gradient(self, x, y, valid):
        with jax.enable_x64(self.linear):
            _, grads = _gradient(
                self.graph, self.estimator, self.offset, self.strength, self.params,
                jnp.asarray(x), jnp.asarray(y), jnp.asarray(valid))
        if self.linear:
            return np.asarray(grads["coefficients"][...])
        return {name: np.asarray(v[...]) for name, v in _variables(grads).items()}
