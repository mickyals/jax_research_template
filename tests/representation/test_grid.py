"""Exact, keyed correspondence between named measurements and a grid."""

from dataclasses import replace
from random import Random

import pytest

from jrt.datamodel import Attribute, Dataset, Grid, Table, columns, rows
from jrt.representation import GridView


def image_grid(height, width):
    return Grid.uniform(axes=(("row", height), ("column", width)), origin=(1, 1),
                        step=(1, 1), frame="image", unit="pixel")


def test_cls_03_reconstruct_shuffled_pixels_and_require_a_map_before_inference():
    # Distinct synthetic values expose every displaced pixel independently of recovery.
    expected = tuple(tuple(28 * i + j for j in range(28)) for i in range(28))
    pixels = {f"p{k}": k for k in range(784)}
    rng = Random(42)
    names = list(pixels)
    rng.shuffle(names)
    positions = [(divmod(k, 28), name) for name, k in pixels.items()]
    rng.shuffle(positions)
    intensity = Attribute("quantitative", meaning="Intensity")
    table = Table("One digit", {
        "digit_id": Attribute("categorical", meaning="Digit ID"),
        "digit": Attribute("categorical", meaning="Digit label", levels=tuple(range(10))),
        **dict.fromkeys(names, intensity),
    }, key=("digit_id",), cardinality=1)
    record = {"digit_id": "a", "digit": 7, **dict(reversed(pixels.items()))}
    native = Dataset("static", {"test": table}).bind(test=rows([record]))["test"]
    calls = []

    def predict(mapping):
        view = GridView(table, image_grid(28, 28), mapping)
        bound = view.bind(native)
        inputs = bound.at(("a",), names=view.channels)
        calls.append(inputs)
        return view, bound

    with pytest.raises(ValueError, match="position map"):
        predict(None)
    assert calls == []
    view, bound = predict({"intensity": positions})
    assert calls == [{"intensity": expected}]
    assert bound.name == "test" and bound.description.cardinality == 1
    assert view.positions["intensity"][5, 12] == "p152"
    [(key, row)] = bound.items()
    assert key == ("a",) and row["digit"] == 7
    assert view.recover(row) == record
    assert native.at(key) == record


def test_rectangular_view_projects_by_name_and_preserves_independent_channels():
    grid = image_grid(2, 3)
    temperature = Attribute("quantitative", meaning="Temperature", unit="K")
    flags = Attribute("categorical", meaning="Available", levels=(True, False))
    table = Table("Frame", {
        "writer": Attribute("categorical", meaning="Writer ID"),
        "label": Attribute("categorical", meaning="Label"),
        **dict.fromkeys("abcdef", temperature), **dict.fromkeys("ABCDEF", flags),
    }, key=("writer",), cardinality=2)
    pairs = [(divmod(k, 3), name) for k, name in enumerate("dbefca")]
    maps = {"temperature": pairs, "valid": {p: n.upper() for p, n in reversed(pairs)}}
    view = GridView(table, grid, maps)
    pairs.clear()
    maps["valid"].clear()
    assert view.channels == ("temperature", "valid")
    assert view.grid.position((1, 2)) == (2, 3)
    assert view.destination.attribute_shape("temperature") == (2, 3)
    assert view.destination.attributes["temperature"] == replace(
        temperature, axes=("row", "column"))
    assert view.destination.attributes["valid"].levels == (True, False)
    assert view.destination.key == table.key
    assert view.positions["valid"][1, 2] == "A"
    with pytest.raises(TypeError):
        view.positions["valid"][1, 2] = "C"
    with pytest.raises(TypeError):
        view.positions["extra"] = {}

    data = {"writer": ["w2", "w1"], "label": [7, 8],
            **{n: [280 + i, 290 + i] for i, n in enumerate("abcdef")},
            **{n: [True, i == 0] for i, n in enumerate("ABCDEF")}}
    requests = []

    def scan(names):
        requests.append(names)
        return columns(data)(names)

    native = Dataset("static", {"train": table}).bind(train=scan)["train"]
    bound = view.bind(native)
    assert not requests
    assert bound.at(("w1",), names=("temperature",)) == {
        "temperature": ((293, 291, 294), (295, 292, 290))}
    assert requests == [("writer", *"dbefca")]
    assert bound.at(("w2",), names=("label",)) == {"label": 7}
    assert requests[-1] == ("writer", "label")
    bound.check()
    assert [key for key, _ in bound.items()] == [("w2",), ("w1",)]
    row = bound.at(("w1",))
    assert row["valid"] == ((False, False, False), (False, False, True))
    assert list(view.recover(row).items()) == list(native.at(("w1",)).items())
    with pytest.raises(ValueError, match="complete"):
        view.recover({"temperature": row["temperature"]})
    with pytest.raises(ValueError, match="shape"):
        view.recover(dict(row, temperature=tuple(zip(*row["temperature"]))))


def test_explicit_transpose_changes_correspondence_even_when_shape_stays_fixed():
    table = Table("Frame", dict.fromkeys("abcd", Attribute("quantitative", meaning="Reading")))
    grid = image_grid(2, 2)
    view = GridView(table, grid, {"x": {divmod(i, 2): n for i, n in enumerate("abcd")}})
    transpose = replace(view, positions={"x": {(j, i): n for (i, j), n in view.positions["x"].items()}})
    record = dict(zip("abcd", range(4)))
    native = Dataset("static", {"train": table}).bind(train=rows([record]))["train"]
    original = view.bind(native).at((0,))
    swapped = transpose.bind(native).at((0,))
    assert view.destination == transpose.destination
    assert original["x"] == ((0, 1), (2, 3))
    assert swapped["x"] == ((0, 2), (1, 3))
    assert view.recover(swapped)["b"] == 2
    assert transpose.recover(swapped) == record


@pytest.mark.parametrize("pairs, message", [
    ([((0, 0), "a")], r"Missing position \(0, 1\)"),
    ([((0, 0), "a"), ((0, 0), "b")], r"Duplicate position \(0, 0\)"),
    ([((0, 0), "a"), ((0, 1), "a")], "Repeated source.*'a'"),
    ([((0, 0), "a"), ((0, -1), "b")], "Invalid position"),
    ([((False, 0), "a"), ((0, 1), "b")], "Invalid position"),
    ([((0, 0), "a"), ((0, 1), "missing")], "Unknown source.*missing"),
    ([((0, 0), "a"), ((0, 1), "id")], "non-key.*id"),
    ([((0, 0), "a"), ((0, 1), "other")], "Inconsistent.*'other'"),
])
def test_invalid_correspondence_fails_at_declaration(pairs, message):
    reading = Attribute("quantitative", meaning="Length", unit="m")
    table = Table("Scan", {"a": reading, "b": reading, "id": reading,
                           "other": replace(reading, unit="mm")}, key=("id",))
    with pytest.raises(ValueError, match=message):
        GridView(table, image_grid(1, 2), {"x": pairs})


def test_grid_view_rejects_aliases_and_conflicts_with_the_source():
    value = Attribute("quantitative", meaning="Length", unit="m")
    table = Table("Scan", {"a": value, "b": value})
    one = image_grid(1, 1)
    first = {(0, 0): "a"}
    with pytest.raises(ValueError, match="Repeated source"):
        GridView(table, one, {"x": first, "y": first})
    with pytest.raises(ValueError, match="shadows"):
        GridView(table, one, {"b": first})
    with pytest.raises(ValueError, match="length.*column"):
        GridView(replace(table, dimensions={"column": 2}), one, {"x": first})
    changed = replace(table, attributes={"a": replace(value, axes=("row",)), "b": value},
                      dimensions={"row": 1})
    with pytest.raises(ValueError, match="scalar"):
        GridView(changed, one, {"x": first})
    other = Dataset("static", {"scans": changed}).bind(scans=rows([]))
    with pytest.raises(ValueError, match="source"):
        GridView(table, one, {"x": first}).bind(other["scans"])
