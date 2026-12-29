"""Reduce row blocks of a full-column-rank least-squares problem."""


def reduce_qr(x, y):
    """Return R and Q.T @ y for one finite, materialised float64 block.

    Parameters
    ----------
    x, y : numpy.ndarray
        Rows by columns and the corresponding vector of responses. A short
        block may have fewer rows than columns. Supply concrete chunks only.

    Notes
    -----
    Stacking the outputs of independent reductions gives another valid
    input. The omitted residual is independent of the fitted coefficients.
    Recompute errors on the original observations when reporting a loss.
    """
    import numpy as np

    if not all(isinstance(a, np.ndarray) and a.dtype == np.float64 for a in (x, y)):
        raise TypeError("Supply materialised NumPy float64 blocks.")
    if x.ndim != 2 or not x.size or y.shape != (len(x),):
        raise ValueError("Expected a nonempty matrix and a matching response vector.")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Expected finite coordinates and responses.")
    q, r = np.linalg.qr(x, mode="reduced")
    return r, q.T @ y


def solve_qr(blocks):
    """Solve full-rank least squares from an iterable of (design, response) blocks.

    Only the current block and the accumulated triangular system are needed.
    Rank-deficient designs have no supported solution policy.
    """
    import numpy as np

    if hasattr(blocks, "__dask_graph__"):
        raise TypeError("Schedule concrete blocks before calling the NumPy solver.")
    system = None
    for x, y in blocks:
        block = reduce_qr(x, y)
        if system is None:
            system = block
        else:
            system = reduce_qr(*(np.concatenate(pair) for pair in zip(system, block)))
    if system is None:
        raise ValueError("No training rows.")
    r, rhs = system
    if np.linalg.matrix_rank(r) != r.shape[1]:
        raise ValueError("QR requires a full-column-rank design.")
    coefficients = np.linalg.solve(r, rhs)
    if not np.isfinite(coefficients).all():
        raise ValueError("Nonfinite fitted coefficients.")
    return coefficients
