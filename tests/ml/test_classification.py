"""Check the logit loss and its derivative without a network or trainer."""

from math import log

import pytest


def test_cls_02_cross_entropy_uses_permuted_original_logits():
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jrt.datamodel import Attribute
    from jrt.ml import cross_entropy_logits
    from jrt.representation import ClassIndex

    digit = Attribute("categorical", meaning="Digit", levels=list(range(10)))
    labels = (8, 7, 6, 5, 4, 3, 2, 1, 0, 9)
    index = ClassIndex(digit, labels=labels)
    y = jnp.asarray([index.encode(7)])
    logits = jnp.asarray([[log(9) if k == 7 else 0. for k in labels]], dtype=jnp.float32)
    loss = cross_entropy_logits()
    value, gradient = jax.jit(jax.value_and_grad(lambda z: loss(y, z).sum()))(logits)
    assert value.dtype == gradient.dtype == jnp.float32
    # dL/dz = p - one_hot(y). A second softmax changes both value and gradient.
    expected = [[-.5 if k == 7 else 1 / 18 for k in labels]]
    np.testing.assert_allclose(value, log(2), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(gradient, expected, atol=1e-5, rtol=1e-5)


def test_cross_entropy_keeps_items_separate_and_never_wraps_invalid_indices():
    import jax.numpy as jnp
    import numpy as np

    from jrt.ml import cross_entropy_logits

    loss = cross_entropy_logits()
    logits = jnp.asarray([[1000., -1000.], [1000., 1000.]])
    actual = loss(jnp.asarray([1, 0]), logits)
    np.testing.assert_allclose(actual, [2000., log(2)], atol=1e-5, rtol=1e-5)
    assert np.isnan(loss(jnp.asarray([-1, 2]), logits)).all()
    with pytest.raises(ValueError, match="shape"):
        loss(jnp.asarray([0]), logits)
    with pytest.raises(TypeError, match="integer"):
        loss(jnp.asarray([0., 1.]), logits)


def test_index_outside_the_logit_axis_cannot_wrap_during_gather():
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jrt.ml import cross_entropy_logits

    with jax.enable_x64(False):
        labels = np.array([2**32, 2**32 + 1], dtype=np.int64)
        assert np.isnan(cross_entropy_logits()(labels, jnp.zeros((2, 2)))).all()
    with jax.enable_x64(True):
        y = jnp.array([1, 2**32 + 1, -(2**32)], dtype=jnp.int64)
        logits = jnp.zeros((3, 2), dtype=jnp.float32)
        values = jax.jit(cross_entropy_logits())(y, logits)
        assert values[0] == pytest.approx(log(2))
        assert np.isnan(values[1:]).all()
