"""Exercise the notebook and terminal displays without reading observations."""

from dataclasses import replace
from html import unescape
from pathlib import Path
import re

import pytest

from jrt.datamodel import Attribute, Dataset, Field, Geometry, Grid, Network, Table, Tree, rows


def visible(html):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).split())


def test_mnist_shares_one_preview_across_splits_without_reading_sources():
    def forbidden(names):
        raise AssertionError("Inspection must not open a source")

    label = Attribute("categorical", meaning="Digit label", levels=list(range(10)))
    pixel = Attribute("quantitative", meaning="Greyscale intensity")
    pixels = {f"{r}x{c}": pixel for r in range(1, 29) for c in range(1, 29)}
    train = Table("One digit", {"label": label, **pixels}, cardinality=60_000)
    mnist = Dataset("static", {"train": train, "test": replace(train, cardinality=10_000)},
                    name="MNIST", description="Handwritten digits", location=Path("missing.zip"))
    data = mnist.bind(train=forbidden, test=forbidden)
    assert repr(mnist) == "Dataset(name='MNIST', availability='static', parts=2)"
    assert "28x28" not in repr(data)
    assert str(data) == str(mnist)
    html = mnist._repr_html_()
    assert data._repr_html_() == html
    for summary in (str(mnist), visible(html)):
        for text in ("MNIST", "Handwritten digits", "missing.zip", "static", "One digit",
                     "train", "test", "60,000", "10,000", "implicit row index",
                     "1 categorical", "0 ordinal", "784 quantitative", "5 of 785"):
            assert text in summary
        assert summary.count("1x1") == 1
        assert summary.index("label") < summary.index("1x1") < summary.index("1x4")
        assert "1x5" not in summary and "28x28" not in summary
    assert "Digit label" in html and "Greyscale intensity" in html
    assert "28x28" not in repr(train)
    assert mnist.describe().count("| 28x28 |") == 2
    assert "60,000" in mnist.describe() and "missing.zip" in mnist.describe()


def test_preview_respects_order_and_distinct_keys_even_when_names_match():
    rank = Attribute("ordinal", meaning="Rank", levels=["low", "high"])
    code = Attribute("categorical", meaning="ID")
    a = Table("Entry", {"rank": rank, "code": code}, key=("code",))
    b = replace(a, attributes={"code": code, "rank": rank})
    c = replace(a, key=("rank", "code"))
    dataset = Dataset("dynamic", {"first": a, "second": b, "third": c})
    for summary in (str(dataset), visible(dataset._repr_html_())):
        assert summary.count("1 ordinal") == 3
        assert "key (rank, code)" in summary
        assert "unknown" in summary
    assert "None" not in str(dataset)
    assert "key (code)" in str(a)
    assert "Rank" in a._repr_html_()


def test_inspection_distinguishes_dimension_lengths_and_shows_each_axis_order():
    values = Attribute("quantitative", meaning="Reading", axes=("row", "<band>"))
    short = Table("Scan", {"values": values}, dimensions={"<band>": 1, "row": 2})
    long = replace(short, dimensions={"<band>": 3, "row": 2})
    archive = Dataset("static", {"a": short, "b": long})
    for summary in (str(archive), visible(archive._repr_html_())):
        assert summary.count("1 quantitative") == 2
        assert "<band>=1" in summary and "<band>=3" in summary
        assert "row, <band>" in summary
    assert "row, &lt;band&gt;" in archive.describe()
    assert "&lt;band&gt;=3" in archive.describe()
    for item in (values, long, archive):
        html = item._repr_html_()
        assert "<band>" not in html and "&lt;band&gt;" in html


def test_untrusted_metadata_is_text_in_every_notebook_display():
    text = '<img src=x onerror="alert(1)"> &'
    attribute = Attribute("ordinal", meaning=text, levels=["A", text], unit=text)
    table = Table(text, {text: attribute}, key=(text,))
    dataset = Dataset("static", {text: table}, name=text, description=text, location=text)
    for obj in (dataset, table, attribute):
        html = obj._repr_html_()
        assert "<img" not in html
        assert text in visible(html)
    assert "<img" not in dataset.describe()


def test_inspect_relationships_and_spatial_parts_without_binding():
    attr = Attribute("quantitative", meaning="Depth", unit="m")
    nodes = Table("Buoy", {"id": attr}, key=("id",))
    links = Table("Route", {"start": attr, "end": attr})
    grid = Grid.uniform(axes=(("east", 2), ("north", 3)), origin=(1, 2),
                        step=(10, -20), frame="harbour", unit="m")
    scene = Dataset("static", {
        "sites": nodes, "routes": links,
        "paths": Network("sites", "routes", ("start", "end")),
        "branches": Tree("sites", "routes", ("start", "end"), directed=True),
        "sea": Field(grid, {"depth": attr}),
        "coast": Geometry("polyline", ("east", "north"), "harbour", "m"),
    })
    for text in (str(scene), visible(scene._repr_html_())):
        for fact in ("sites", "routes", "undirected network", "directed tree", "start",
                     "end", "harbour", "polyline", "east", "north", "(2, 3)", "(10, -20)"):
            assert fact in text


@pytest.mark.parametrize("option, error", [
    ({"name": " "}, ValueError), ({"description": 3}, TypeError), ({"location": []}, TypeError)
])
def test_dataset_metadata_requires_nonblank_text_or_a_path_for_location(option, error):
    table = Table("Entry", {"x": Attribute("quantitative", meaning="Reading")})
    original = Dataset("static", {"a": table}, name="A", description="Example", location="a")
    with pytest.raises(error, match=next(iter(option))):
        replace(original, **option)
    assert (original.name, original.description, original.location) == ("A", "Example", "a")


def test_cardinality_distinguishes_empty_from_unknown_and_checks_each_snapshot():
    table = Table("Entry", {"id": Attribute("categorical", meaning="ID")}, cardinality=0)
    records = []
    data = Dataset("dynamic", {"entries": table}).bind(entries=rows(records))
    assert "Declared items 0" in str(table)
    data.check()
    records.append({"id": 1})
    with pytest.raises(ValueError, match="entries.*0.*1"):
        data.check()
    assert data["entries"].at((0,)) == {"id": 1}
    explicit = replace(table, key=("id",), cardinality=2)
    with pytest.raises(ValueError, match="entries.*2.*1"):
        Dataset("static", {"entries": explicit}).bind(entries=rows(records)).check()


@pytest.mark.parametrize("bad, error", [(True, TypeError), (-1, ValueError), (1.5, TypeError)])
def test_cardinality_is_a_nonnegative_integer(bad, error):
    table = Table("Entry", {"x": Attribute("quantitative", meaning="Reading")}, cardinality=1)
    with pytest.raises(error, match="cardinality"):
        replace(table, cardinality=bad)
    assert table.cardinality == 1


def test_large_vocabularies_and_hidden_keys_keep_the_preview_compact():
    label = Attribute("categorical", meaning="Class", levels=tuple(range(1000)))
    columns = {f"column{i}": label for i in range(5)}
    table = Table("Record", {**columns, "id": label}, key=("id",))
    dataset = Dataset("static", {"records": table})
    html = dataset._repr_html_()
    assert "key (id)" in html and "6 categorical" in html
    assert "999" not in html and "999" in dataset.describe()
    assert "999" in label._repr_html_()
