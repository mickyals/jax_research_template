import pytest

from jrt.data import Housing, batches, partition, project


def test_split_coverage_and_tail_follow_keys():
    index = {key: {"house_id": key} for key in "abc"}
    source = {"train": ("b", "a"), "test": ("c",), "validation": ()}
    parts = partition(index, lambda keys, seed: source, 1, "test")
    assert list(batches(index, parts["train"] + parts["test"], 2)) == [
        (index["b"], index["a"]), (index["c"],),
    ]
    for keys in [(), ("c", "c"), ("b",), ("d",)]:
        source["test"] = keys
        with pytest.raises(ValueError, match="assignment"):
            partition(index, lambda keys, seed: source, 1, "test")


@pytest.mark.parametrize("bad", [float("nan"), True, "19", None])
def test_require_concrete_finite_logical_values(bad):
    with pytest.raises(ValueError):
        project([{"house_id": "c", "area": bad}], ("area",), {})


def test_csv_duplicate_columns_cannot_overwrite_a_feature(tmp_path):
    source = tmp_path / "duplicate.csv"
    source.write_text("house_id,x,x,price\nA,1,2,3\n")
    with pytest.raises(ValueError, match="column"):
        Housing(str(source)).read(None, None, ("x",), "price", {})


def test_lazy_input_rejected_before_iteration():
    class Lazy:
        def __dask_graph__(self):
            pytest.fail("Requested a task graph")

        def __iter__(self):
            pytest.fail("Iterated a lazy collection")

    with pytest.raises(TypeError, match="in-memory"):
        project(Lazy(), ("x",), {})


def test_ragged_csv_cannot_shift_or_drop_a_coordinate(tmp_path):
    source = tmp_path / "ragged.csv"
    source.write_text("house_id,x,price\nA,1,2,3\n")
    with pytest.raises(ValueError, match="header"):
        Housing(str(source)).read(None, None, ("x",), "price", {})
