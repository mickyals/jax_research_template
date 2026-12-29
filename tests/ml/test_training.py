"""Check a numerical update independently of experiment and host control."""

import pytest


def test_empty_group_preserves_parameters_and_optimiser_state():
    import numpy as np

    from jrt.ml import TrainerModule

    module = TrainerModule(width=2, optimiser="adam", learning_rate=0.1)
    x = np.array([[1., 0.], [1., 2.]])
    y = np.array([3., 7.])
    valid = np.array([True, True])
    module.train_step(x, y, valid)
    before = module.state_summary()
    assert before["updates"] == 1
    with pytest.raises(ValueError, match="eligible"):
        module.train_step(x, y, ~valid)
    assert module.state_summary() == before


@pytest.mark.parametrize("padded", [1000., -1e30, float("nan"), float("inf")])
def test_key_04_no_padding_in_loss_gradient_or_transition(padded):
    import numpy as np

    from jrt.ml import TrainerModule

    x = np.array([[1., 1.], [1., 2.], [padded, padded]])
    y = np.array([0., -2., -padded])
    valid = np.array([True, True, False])
    module = TrainerModule(width=2, optimiser="sgd", learning_rate=.1)
    before = module.state_summary()
    gradient = module.gradient(x, y, valid)
    assert gradient.dtype == np.float64 and gradient.tolist() == [2., 4.]
    pred, mask = module.eval_step(x, y, valid)
    assert mask.tolist() == valid.tolist() and pred[mask].tolist() == [0., 0.]
    assert module.state_summary() == before
    step = module.train_step(x, y, valid)
    assert step.count == 2 and step.mse == step.objective == 2
    assert module.coefficients == (-.2, -.4)
    before = module.state_summary()
    values, _ = module.eval_step(x, y, valid)
    assert values[valid] == pytest.approx([-.6, -1.])
    assert module.state_summary() == before


def test_invalid_transition_preserves_live_adam_moments_and_parameter_values():
    import numpy as np

    from jrt.ml import TrainerModule

    module = TrainerModule(width=2, optimiser="adam", learning_rate=.1)
    x, y, keep = np.ones((3, 2)), np.ones(3), np.ones(3, dtype=bool)
    module.train_step(x, y, keep)
    before = module.state_summary()
    with pytest.raises(ValueError, match="Nonfinite training"):
        module.train_step(x, y * 1e200, keep)
    assert module.state_summary() == before
    with pytest.raises(TypeError, match="Boolean"):
        module.train_step(x, y, keep.astype(int))
    with pytest.raises(ValueError, match="aligned"):
        module.train_step(x, y, keep[:-1])
    with pytest.raises(ValueError, match="Nonfinite eligible"):
        module.train_step(x, y * np.nan, keep)
    assert module.state_summary() == before


def test_nnx_state_and_x64_are_local_to_the_preparation():
    import jax
    import numpy as np

    from jrt.ml import TrainerModule

    with jax.enable_x64(False):
        a, b = (TrainerModule(width=2, optimiser="adam", learning_rate=.1) for _ in range(2))
        assert a.state_summary() == b.state_summary()
        before = b.state_summary()
        assert before["precision"] == "float64" and before["updates"] == 0
        a.train_step(np.ones((2, 2)), np.ones(2), np.array([True, True]))
        assert before == b.state_summary() and before != a.state_summary()
        assert not jax.config.x64_enabled


def test_ridge_gradient_is_once_on_slopes_only_and_applies_to_each_slope():
    import numpy as np

    from jrt.ml import TrainerModule

    module = TrainerModule(width=3, optimiser="sgd", learning_rate=.5, strength=2.)
    valid = np.ones(3, dtype=bool)
    x = np.eye(3)
    module.train_step(x, np.array([3., 6., 9.]), valid)
    assert module.coefficients == pytest.approx((1., 2., 3.))
    grad = module.gradient(x, np.array(module.coefficients), valid)
    assert grad.tolist() == pytest.approx([0., 8., 12.])


def test_float32_mlp_uses_one_live_owner_and_ignores_padding():
    import jax
    import numpy as np

    from jrt.ml import MLP, TrainerModule, tanh

    with jax.enable_x64():
        model = MLP([3], tanh())
        modules = [TrainerModule(width=2, optimiser="adam", learning_rate=.001,
                                 network=model, seed=42) for _ in range(2)]
        a, b = modules
        assert a.state_summary() == b.state_summary()
        owners = a.providers()["model"]
        assert set(owners.variables) == {f"layers/{i}/{p}" for i in range(2)
                                         for p in ("kernel", "bias")}
        live = dict(owners.variables)
        before = owners.capture()
        x = np.array([[1, 2], [3, 4], [np.nan, np.nan]], dtype=np.float32)
        y = np.array([0., 1., np.inf], dtype=np.float32)
        mask = np.array([True, True, False])

        def dense(i, values):
            return values @ np.array(before[f"layers/{i}/kernel"]) + before[f"layers/{i}/bias"]

        hidden = np.tanh(dense(0, x[:2]))
        expected = dense(1, hidden)[:, 0]
        # For two eligible items the derivative of mean squared error is p - y.
        residual = (expected - y[:2])[:, None]
        back = (residual @ np.array(before["layers/1/kernel"]).T) * (1 - hidden**2)
        gradients = {"layers/0/kernel": x[:2].T @ back, "layers/0/bias": back.sum(axis=0),
                     "layers/1/kernel": hidden.T @ residual, "layers/1/bias": residual.sum(axis=0)}
        actual = a.gradient(x, y, mask)
        a.train_step(x, y, mask)
        after = owners.capture()
        for name, grad in gradients.items():
            np.testing.assert_allclose(actual[name], grad, atol=1e-5, rtol=1e-5)
            update = .001 * grad / (np.abs(grad) + 1e-8)
            np.testing.assert_allclose(after[name], before[name] - update, atol=1e-5, rtol=1e-5)
        assert b.providers()["model"].capture() == before
        assert all(owners.variables[k] is v for k, v in live.items())
        assert all(after[k] != before[k] for k in before)
        pred, _ = b.eval_step(x, y, mask)
        np.testing.assert_allclose(pred[:2], expected, atol=1e-5, rtol=1e-5)
        x[2] = y[2] = 12345
        b.train_step(x, y, mask)
        assert a.state_summary() == b.state_summary()
        assert a.state_summary()["precision"] == "float32" and jax.config.x64_enabled
        with pytest.raises(TypeError, match="float32"):
            a.train_step(x.astype(float), y, mask)
        with pytest.raises(ValueError, match="Nonfinite"):
            a.train_step(x, y + np.float32(1e30), mask)
        assert a.state_summary() == b.state_summary()
