"""STATE-01 and STATE-02 exercise actual NNX variables, including aliases."""

from pathlib import Path
import subprocess
import sys

import pytest


def prepare_weights(*, tied=True, writers=None):
    import jax.numpy as jnp
    from flax import nnx
    from jrt.ml.state import ParameterState

    initial = jnp.arange(6, dtype=jnp.float64).reshape(2, 3)
    encoder = nnx.Param(initial)
    decoder = encoder if tied else nnx.Param(initial)
    state = ParameterState({"encoder/W": encoder, "decoder/W": decoder},
                           writers=writers or {"sgd": ["encoder/W", "decoder/W"]})
    return encoder, decoder, state


def test_tied_weight_is_local_to_one_preparation():
    import jax
    import numpy as np

    with jax.enable_x64():
        encoder, decoder, first = prepare_weights()
        other, other_decoder, second = prepare_weights()
        before = second.capture()
        assert first.capture() == before
        encoder[...] = encoder[...] + 7
        expected = np.arange(6).reshape(2, 3)
        np.testing.assert_array_equal(decoder[...].T, (expected + 7).T)
        np.testing.assert_array_equal(other[...], expected)
        np.testing.assert_array_equal(other_decoder[...].T, expected.T)
        assert first.capture() != before == second.capture()


def test_state_02_competing_writers_need_a_shared_identity():
    import jax
    from jrt.ml.state import StateConflict

    writers = {"left": ["encoder/W"], "right": ["decoder/W"]}
    with jax.enable_x64():
        with pytest.raises(StateConflict) as error:
            prepare_weights(writers=writers)
        issue = error.value.issue
        assert (issue.stage, issue.code, issue.path) == (
            "prepare", "STATE_CONFLICT", "/parameters/encoder/W")
        assert all(x in issue.message for x in ("left", "right", "encoder/W", "decoder/W"))
        a, b, state = prepare_weights(tied=False, writers=writers)
        assert a is not b and len(state.variables) == 2 and not state.describe()["aliases"]
        assert state.capture()["encoder/W"] == state.capture()["decoder/W"]
        with pytest.raises(StateConflict, match="Missing selection"):
            prepare_weights(writers={"left": ["absent"]})


def codec_job(folder, *, tied):
    import jax
    import numpy as np
    import optax
    from flax import nnx
    from jrt.run import Checkpoints, IterativeJob, StepResult

    class Codec(nnx.Module):
        def __init__(self, encoder, decoder):
            self.encoder = encoder
            self.decoder = decoder

        def __call__(self):
            return self.encoder[...].sum() + self.decoder[...].T.sum()

    encoder, decoder, model = prepare_weights(tied=tied)
    calls = []

    def step(batch):
        calls.append("step")
        graph, params = nnx.split(Codec(encoder, decoder))
        value, gradient = jax.jit(jax.value_and_grad(lambda p: nnx.merge(graph, p)()))(params)
        assert float(value) == 30
        (grad,) = jax.tree.leaves(gradient)
        np.testing.assert_array_equal(grad, np.full((2, 3), 2.))
        tx = optax.sgd(.1)
        updates, _ = tx.update(grad, tx.init(grad))
        for variable in model.variables.values():
            variable[...] = optax.apply_updates(variable[...], updates)
        return StepResult(0, updates={"sgd": 1})

    def export():
        before = decoder[...].T.tolist()
        encoder[...] = encoder[...] + 1
        return before, decoder[...].T.tolist()

    # Each epoch contains one deterministic operation. No iterator position
    # or optimiser buffers survive an epoch boundary for this job.
    store = Checkpoints(folder, manifest={"fixture": "codec", "rate": .1}, replayable=True)
    return IterativeJob(batches=lambda epoch: iter([None]), max_epochs=1, step=step,
                        split="test", evaluate=lambda split: {}, close=lambda: calls.append("close"),
                        providers=lambda: {"model": model}, checkpoints=store, export=export), calls


def test_state_01_published_alias_survives_a_fresh_process(tmp_path):
    import jax
    import jrt
    from jrt.run import ExecutionError, checkpoint, execute

    with jax.enable_x64():
        job, calls = codec_job(tmp_path / "parent", tied=True)
        result = execute(job)
        assert calls == ["step", "close"]
        ref = result.artifacts["latest"]
        manifest, payload = checkpoint.load(ref)
        state = manifest["identity"]["providers"]["model"]["state"]
        assert state["aliases"] == {"decoder/W": "encoder/W"}
        assert list(state["entries"]) == list(payload["model"]) == ["encoder/W"]
        independent, calls = codec_job(tmp_path / "independent", tied=False)
        with pytest.raises(ExecutionError) as error:
            execute(independent, resume=ref)
        assert error.value.issue.code == "RESUME_MISMATCH" and calls == ["close"]
        assert "/aliases/" in error.value.issue.path
        child = subprocess.run([sys.executable, "-I", __file__, str(Path(jrt.__file__).parents[1]),
                                ref, str(tmp_path / "child")],
                               capture_output=True, text=True, timeout=60)
        assert child.returncode == 0, child.stderr


if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
    import jax
    import numpy as np
    from jrt.run import execute

    with jax.enable_x64():
        job, calls = codec_job(sys.argv[3], tied=True)
        before, after = execute(job, resume=sys.argv[2]).fitted
        assert calls == ["close"]
        expected = np.arange(6).reshape(2, 3).T - .2
        np.testing.assert_array_equal(before, expected)
        np.testing.assert_array_equal(after, expected + 1)
