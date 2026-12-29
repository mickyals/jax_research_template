import pytest

from jrt.data import TableSource, batches, partition, project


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
        project([{"house_id": "c", "area": bad}], ("area",), {}, key="house_id")


def test_csv_duplicate_columns_cannot_overwrite_a_feature(tmp_path):
    source = tmp_path / "duplicate.csv"
    source.write_text("house_id,x,x,price\nA,1,2,3\n")
    with pytest.raises(ValueError, match="column"):
        TableSource(str(source)).read(None, None, ("x",), "price", {}, key="house_id")


def test_lazy_input_rejected_before_iteration():
    class Lazy:
        def __dask_graph__(self):
            pytest.fail("Requested a task graph")

        def __iter__(self):
            pytest.fail("Iterated a lazy collection")

    with pytest.raises(TypeError, match="in-memory"):
        project(Lazy(), ("x",), {}, key="house_id")


def test_ragged_csv_cannot_shift_or_drop_a_coordinate(tmp_path):
    source = tmp_path / "ragged.csv"
    source.write_text("house_id,x,price\nA,1,2,3\n")
    with pytest.raises(ValueError, match="header"):
        TableSource(str(source)).read(None, None, ("x",), "price", {}, key="house_id")


def test_partition_order_and_independent_seeded_draws_keep_epoch_tails_separate():
    import random

    from jrt.data import shuffle, training_batches

    index = {key: {"house_id": key} for key in "ABC"}
    keys = tuple(index)
    schedule = []
    for epoch in range(2):
        batches = list(training_batches(index, keys, 2, seed=42, epoch=epoch))
        assert [batch.keys for batch in batches] == [("A", "B"), ("C",)]
        assert [batch.valid for batch in batches] == [(True, True), (True, False)]
        expected = list(keys)
        random.Random(f"jrt/train/42/{epoch}").shuffle(expected)
        drawn = list(training_batches(index, keys, 2, seed=42, epoch=epoch, order=shuffle()))
        assert [k for b in drawn for k in b.keys] == expected
        schedule.extend(k for b in drawn for k in b.keys)
    assert schedule != list(keys) * 2


def test_save_06_prefetch_repeated_occurrences_and_tail():
    from jrt.data.stream import TrainingStream

    fetched = []

    class Source(dict):
        def __getitem__(self, key):
            fetched.append(key)
            return super().__getitem__(key)

    index = Source({k: {"house_id": k} for k in "ABC"})
    original = TrainingStream(index, "BAAAC", 2, seed=42)
    iterator = original.batches(0)
    assert next(iterator).keys == ("B", "A")
    assert fetched == list("BAAA")
    state = original.capture()
    expected = list(iterator)
    assert state == {"epoch": 0, "offset": 2}
    fetched.clear()
    fresh = TrainingStream(index, "BAAAC", 2, seed=42)
    fresh.restore(state)
    assert not fetched
    actual = list(fresh.batches(0))
    assert fetched == list("AAC") and actual == expected
    assert [b.keys for b in actual] == [("A", "A"), ("C",)]
    assert actual[-1].valid == (True, False)
