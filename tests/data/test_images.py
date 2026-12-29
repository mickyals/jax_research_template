"""Check source identity, class positions and occurrence masks independently."""

from dataclasses import replace

import pytest

from jrt.data import CatalogueSplit
from jrt.data.classification import ClassBatches
from jrt.data.stream import TrainingStream
from jrt.datamodel import Attribute, Dataset, Grid, Table, rows
from jrt.representation import ClassIndex, GridView


LABEL = Attribute("categorical", meaning="Digit", levels=tuple(range(10)))
CLASSES = ClassIndex(LABEL, labels=(7, 9, 1, 4, 2, 8, 6, 3, 0, 5))
SPLIT = CatalogueSplit("standard")
TABLE = Table("One digit", {
    "digit_id": Attribute("categorical", meaning="Image ID"),
    "digit": LABEL,
    "standard": Attribute("categorical", meaning="Partition"),
    "unused": Attribute("quantitative", meaning="Unrequested measurement"),
    **dict.fromkeys("abcdef", Attribute("quantitative", meaning="Intensity")),
}, key=("digit_id",), cardinality=10)
GRID = Grid.uniform(axes=(("row", 2), ("column", 3)), origin=(1, 1),
                    step=(1, 1), frame="image", unit="pixel")
POSITIONS = {(1, 2): "a", (0, 1): "b", (1, 0): "f",
             (0, 0): "d", (1, 1): "c", (0, 2): "e"}
VIEW = GridView(TABLE, GRID, {"intensity": POSITIONS})


def records():
    return [dict(digit_id=k, digit=label, standard="test" if k == "J" else "train",
                 **{column: 10 * i + j for j, column in enumerate("abcdef")})
            for i, (k, label) in enumerate(zip("ABCDEFGHIJ", (2, 7, 8, 0, 4, 5, 3, 6, 1, 9)))]


def source(data):
    return Dataset("static", {"images": TABLE}).bind(images=rows(data))["images"]


def bind_digits(data):
    return ClassBatches(VIEW.bind(source(data)), VIEW.channels, CLASSES, SPLIT, reference="digit", evaluation="test")


def test_stream_keeps_keys_when_projecting_only_the_values():
    index = {k: row for (k,), row in source(records()).items(names=("digit",))}
    stream = TrainingStream(index, ("B", "A", "B"), 2, seed=42)
    first, last = stream.batches(0)
    assert first.keys == ("B", "A") and first.records == ({"digit": 7}, {"digit": 2})
    assert last.keys == ("B",) and last.valid == (True, False)


def test_permuted_positions_and_logit_order_survive_repeated_keys_and_resume():
    import numpy as np

    original = records()
    for data in (original, original[::-1]):
        reader = bind_digits(data)
        assert reader.part == "images"
        assert reader.partitions == {"train": tuple("ABCDEFGHI"), "validation": (), "test": ("J",)}
        assert list(reader.coverage.items()) == [(i, int(i != 9)) for i in range(10)]
        stream = reader.stream("train", 2, keys=("B", "A", "B"))
        batches = stream.batches(0)
        batch = next(batches)
        images, targets, valid = reader.arrays(batch)
        assert batch.keys == ("B", "A")
        assert all(type(a) is np.ndarray for a in (images, targets, valid))
        assert (images.dtype, targets.dtype, valid.dtype) == (np.float32, np.int32, np.bool_)
        assert images.tolist() == [[[13, 11, 14], [15, 12, 10]], [[3, 1, 4], [5, 2, 0]]]
        assert targets.tolist() == [0, 4] and valid.tolist() == [True, True]
        assert stream.capture() == {"epoch": 0, "offset": 2}
        resumed = reader.stream("train", 2, keys=("B", "A", "B"))
        resumed.restore(stream.capture())
        last, = resumed.batches(0)
        assert last == next(batches) and last.keys == ("B",)
        x, y, mask = reader.arrays(last)
        np.testing.assert_array_equal(x[0], images[0])
        assert not x[1].any() and y.tolist() == [0, 0] and mask.tolist() == [True, False]
        assert resumed.capture() == {"epoch": 1, "offset": 0}
        held_out, = reader.stream("test", 1).batches(0)
        assert reader.arrays(held_out)[1].tolist() == [1]
        assert reader.coverage[9] == 0


def test_one_projected_snapshot_is_independent_of_later_source_and_block_edits():
    data, scans = records(), []

    def scan(names):
        scans.append(names)
        return rows(data)(names)

    bound = Dataset("static", {"images": TABLE}).bind(images=scan)["images"]
    reader = ClassBatches(VIEW.bind(bound), VIEW.channels, CLASSES, SPLIT, reference="digit", evaluation="test")
    data[0].update(d=100, digit=7, standard="test")
    batch = next(reader.stream("train", 2).batches(0))
    images, targets, valid = reader.arrays(batch)
    images[:] = targets[:] = 42
    valid[:] = False
    x, y, mask = reader.arrays(batch)
    assert x[0, 0, 0] == 3 and y.tolist() == [4, 0] and mask.all()
    assert scans == [("digit_id", *"dbefca", "digit", "standard")]
    with pytest.raises(TypeError):
        batch.records[0]["digit"] = 7
    with pytest.raises(TypeError):
        reader.coverage[9] = 1


def test_training_counts_do_not_certify_label_alignment():
    data = records()
    original = bind_digits(data)
    data[0]["digit"], data[1]["digit"] = data[1]["digit"], data[0]["digit"]
    swapped = bind_digits(data)
    assert original.coverage == swapped.coverage
    a, b = [r.arrays(next(r.stream("train", 2).batches(0))) for r in (original, swapped)]
    assert (a[0] == b[0]).all() and (a[2] == b[2]).all()
    assert a[1].tolist() == [4, 0] and b[1].tolist() == [0, 4]
    data[-1]["digit"] = 2
    assert bind_digits(data).coverage == original.coverage


def test_incompatible_roles_fail_before_reading():
    def forbidden(names):
        pytest.fail("read incompatible source")

    def bind(view=VIEW, classes=CLASSES, split=SPLIT, key=None):
        bound = Dataset("static", {"images": view.source}).bind(images=forbidden)["images"]
        return ClassBatches(view.bind(bound), view.channels, classes, split, reference="digit",
                              evaluation="test", key=key)

    with pytest.raises(ValueError, match="explicit.*key"):
        bind(replace(VIEW, source=replace(TABLE, key="index")))
    with pytest.raises(ValueError, match="one channel"):
        more = {**TABLE.attributes, **dict.fromkeys("ABCDEF", TABLE.attributes["a"])}
        bind(GridView(replace(TABLE, attributes=more), GRID, {
            "one": POSITIONS, "two": {k: v.upper() for k, v in POSITIONS.items()},
        }))
    with pytest.raises(ValueError, match="item key"):
        bind(key=("house_id",))
    with pytest.raises(ValueError, match="reference"):
        bind(classes=ClassIndex(replace(LABEL, levels=LABEL.levels[::-1])))
    with pytest.raises(ValueError, match="partition"):
        bind(split=CatalogueSplit("digit"))


def test_missing_repeated_or_invalid_sources_cannot_become_training_occurrences():
    data = records()
    with pytest.raises(ValueError, match="duplicate digit_id 'A'"):
        bind_digits([data[0], *data[:-1]])
    with pytest.raises(ValueError, match="expected 10 items, found 9"):
        bind_digits(data[1:])
    with pytest.raises(ValueError, match="Invalid label"):
        bind_digits([dict(data[0], digit=True), *data[1:]])
    with pytest.raises(ValueError, match="split assignment"):
        bind_digits([dict(data[0], standard="unknown"), *data[1:]])


def test_occurrences_cannot_alias_or_escape_their_partition():
    data = [dict(r, digit_id=i) for i, r in enumerate(records())]
    reader = bind_digits(data)
    for key in (True, 9, 10):
        with pytest.raises(KeyError, match="digit_id"):
            reader.stream("train", 2, keys=[0, key])
    with pytest.raises(TypeError, match="ordered"):
        reader.stream("train", 2, keys={0, 1})
    with pytest.raises(ValueError, match="size"):
        reader.stream("train", 0)
    batch, = reader.stream("train", 3, keys=[1, 0]).batches(0)
    for bad in (replace(batch, keys=(0, 1)), replace(batch, keys=(True, 0)),
                replace(batch, valid=(True, True, True)), replace(batch, valid=(1, 1, 0)),
                replace(batch, records=batch.records[:-1])):
        with pytest.raises(ValueError, match="Misaligned"):
            reader.arrays(bad)


def test_finite_source_value_must_stay_finite_in_float32():
    data = records()
    data[0]["c"] = 1e100
    reader = bind_digits(data)
    with pytest.raises(ValueError, match="float32.*'A'"):
        reader.arrays(next(reader.stream("train", 2).batches(0)))


def test_binding_defers_numpy_and_materialisation_never_loads_training_stack():
    from pathlib import Path
    import subprocess
    import sys

    import jrt

    process = subprocess.run([sys.executable, "-I", "-B", "-c", """
import runpy, sys
sys.path.insert(0, sys.argv[1])
forbidden = {"numpy", "jax", "jaxlib", "flax", "optax", "dask"}
class Reject:
    def find_spec(self, name, *args):
        if name.split(".")[0] in forbidden:
            raise AssertionError(name)
sys.meta_path.insert(0, Reject())
t = runpy.run_path(sys.argv[2])
reader = t["bind_digits"](t["records"]())
batch = next(reader.stream("train", 2).batches(0))
assert "numpy" not in sys.modules
forbidden.remove("numpy")
assert reader.arrays(batch)[1].tolist() == [4, 0]
""", str(Path(jrt.__file__).parents[1]), __file__], capture_output=True, text=True, timeout=30)
    assert process.returncode == 0, process.stderr


def test_non_digit_images_use_the_declared_key_channel_and_reference():
    shape = Attribute("categorical", meaning="Shape", levels=("circle", "square"))
    table = Table("Drawing", {
        "drawing_id": Attribute("categorical", meaning="Drawing ID"),
        "shape": shape,
        "fold": Attribute("categorical", meaning="Partition"),
        **dict.fromkeys("abcdef", Attribute("quantitative", meaning="Reading")),
    }, key=("drawing_id",))
    view = GridView(table, GRID, {"reading": POSITIONS})
    data = [dict(drawing_id=i, fold=part, shape=label, **dict.fromkeys("abcdef", i))
            for i, part, label in [(1, "validation", "circle"), (2, "train", "square")]]
    bound = Dataset("static", {"drawings": table}).bind(drawings=rows(data))["drawings"]
    reader = ClassBatches(view.bind(bound), view.channels, ClassIndex(shape), CatalogueSplit("fold"),
                            reference="shape", evaluation="validation")
    assert reader.key == ("drawing_id",) and reader.partitions["test"] == ()
    batch, = reader.stream("train", 1).batches(0)
    x, y, valid = reader.arrays(batch)
    assert batch.keys == (2,) and reader.coverage == {"circle": 0, "square": 1}
    assert (x == 2).all() and y.tolist() == [1] and valid.tolist() == [True]
    held_out, = reader.stream("validation", 2).batches(0)
    x, y, valid = reader.arrays(held_out)
    assert held_out.keys == (1,) and (x[0] == 1).all() and not x[1].any()
    assert y.tolist() == [0, 0] and valid.tolist() == [True, False]


def test_native_array_and_named_columns_share_one_classification_path():
    import numpy as np

    data = records()
    viewed = VIEW.bind(source(data))
    native = [dict(row, intensity=np.array(row["intensity"]))
              for _, row in viewed.items(names=("digit_id", "digit", "standard", "intensity"))]
    table = replace(viewed.description, attributes={
        k: v for k, v in viewed.description.attributes.items() if k != "unused"})
    bound = Dataset("static", {"arrays": table}).bind(arrays=rows(native[::-1]))["arrays"]
    readers = [ClassBatches(t, ["intensity"], CLASSES, SPLIT, reference="digit", evaluation="test")
               for t in (viewed, bound)]
    native[0]["intensity"][:] = -1
    assert readers[0].coverage == readers[1].coverage
    streams = [r.stream("train", 2, keys=("B", "A", "A")) for r in readers]
    for pair in zip(*(s.batches(0) for s in streams), strict=True):
        assert pair[0].keys == pair[1].keys
        blocks = [r.arrays(b) for r, b in zip(readers, pair, strict=True)]
        for left, right in zip(*blocks, strict=True):
            np.testing.assert_array_equal(left, right)
