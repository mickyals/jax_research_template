"""Bind NNX variables once, independently of the host checkpoint format."""

from types import MappingProxyType

from jrt.utils.issues import Issue


class StateConflict(ValueError):
    """Identify missing parameters or competing writers during preparation."""

    def __init__(self, owner, message):
        self.issue = Issue("prepare", "STATE_CONFLICT", f"/parameters/{owner}", message,
                           "one live owner per selected parameter and one writer", owner,
                           "Check the parameter selectors and tied variables.")
        super().__init__(f"STATE_CONFLICT {owner}: {message}")


def _array(value, template):
    """Validate before casting. JSON numbers alone do not establish array shape."""
    import numpy as np

    array = np.asarray(value)
    if (array.shape != template.shape or array.dtype.kind != template.dtype.kind
            or not np.isfinite(array).all()):
        raise ValueError("Incompatible array shape, scalar type or nonfinite value.")
    if array.dtype.kind in "iu":
        limits = np.iinfo(template.dtype)
        if (array < limits.min).any() or (array > limits.max).any():
            raise ValueError("Integer state out of range.")
    if array.dtype.kind == "f" and (abs(array) > np.finfo(template.dtype).max).any():
        raise ValueError("Floating point state out of range.")
    return array.astype(template.dtype)


class ParameterState:
    """Bind named NNX parameters for an update and data-only recovery.

    Parameters
    ----------
    variables : mapping
        Stable path to live floating point variable. The first path to each
        variable is its canonical name. Other paths are aliases.
    writers : mapping
        Update name to selected paths in one unordered training phase.

    Notes
    -----
    The binding borrows the variables. Update their values in place to keep
    all readers attached. Inspection returns metadata or detached host values.
    """

    version = 1
    export = True

    def __init__(self, variables, *, writers):
        owners = {}
        self._variables = {}
        self._aliases = {}
        self._writers = {}
        for path, variable in variables.items():
            owner = owners.setdefault(id(variable), path)
            self._variables[owner] = variable
            if path != owner:
                self._aliases[path] = owner
        for writer, paths in writers.items():
            for path in paths:
                if path not in variables:
                    raise StateConflict(path, f"Missing selection {path} for {writer}.")
                owner = owners[id(variables[path])]
                previous, selector = self._writers.setdefault(owner, (writer, path))
                if writer != previous:
                    raise StateConflict(owner, f"{previous} selects {selector} and "
                                       f"{writer} selects {path} on shared owner {owner}.")

    @property
    def variables(self):
        """Return one live variable per owner for numerical updates."""
        return MappingProxyType(self._variables)

    def describe(self):
        """Return shape, precision, writers and aliases without copying the values."""
        return {"aliases": dict(self._aliases), "entries": {
            key: {"shape": list(var[...].shape), "dtype": str(var[...].dtype),
                  "train_writer": self._writers[key][0] if key in self._writers else None,
                  "lifetime": "preparation", "export": True}
            for key, var in self._variables.items()}}

    def capture(self):
        """Copy the current array of each logical parameter once."""
        return {name: var[...].tolist() for name, var in self._variables.items()}

    def check(self, snapshot):
        """Reject incompatible names, shapes or nonfinite values before writing."""
        if snapshot.keys() != self._variables.keys():
            raise ValueError("Parameter names differ.")
        for key, variable in self._variables.items():
            _array(snapshot[key], variable[...])

    def restore(self, snapshot):
        """Replace values while preserving every tied reference."""
        import jax
        import jax.numpy as jnp

        self.check(snapshot)
        with jax.enable_x64():
            for key, variable in self._variables.items():
                variable[...] = jnp.asarray(snapshot[key], dtype=variable[...].dtype)
