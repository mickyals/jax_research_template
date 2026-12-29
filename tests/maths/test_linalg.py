import pytest

from jrt.maths.linalg import reduce_qr, solve_qr


@pytest.mark.parametrize("size", [1, 2, 5, 32])
def test_merge_short_blocks_against_independent_dense_reference(size):
    import numpy as np

    rng = np.random.default_rng(417)
    x, y = rng.normal(size=(23, 4)), rng.normal(size=23)
    expected = np.linalg.lstsq(x, y, rcond=None)[0]
    result = solve_qr((x[i:i+size], y[i:i+size]) for i in range(0, len(x), size))
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0)


def test_reject_invalid_rank_precision_and_shapes():
    import numpy as np

    x, y = np.ones((5, 2)), np.ones(5)
    with pytest.raises(ValueError, match="rank"):
        solve_qr([(x, y)])
    with pytest.raises(ValueError, match="matching"):
        reduce_qr(x, y[:-1])
    with pytest.raises(TypeError, match="float64"):
        reduce_qr(x.astype("float32"), y)
    x[1, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        reduce_qr(x, y)


def test_lazy_collections_are_never_implicitly_computed():
    class Lazy:
        def __array__(self, *args, **kwargs):
            pytest.fail("Materialised the entire collection")

    with pytest.raises(TypeError, match="blocks"):
        reduce_qr(Lazy(), Lazy())


def test_reductions_compose_in_a_separate_chunk_tree():
    import numpy as np

    rng = np.random.default_rng(92)
    x, y = rng.normal(size=(31, 4)), rng.normal(size=31)
    leaves = [reduce_qr(x[i:i+3], y[i:i+3]) for i in range(0, 31, 3)]
    while len(leaves) > 1:
        leaves = [reduce_qr(*(np.concatenate(group) for group in zip(*leaves[i:i+2])))
                  for i in range(0, len(leaves), 2)]
    np.testing.assert_allclose(solve_qr(leaves), np.linalg.lstsq(x, y, rcond=None)[0],
                               atol=1e-12, rtol=0)
