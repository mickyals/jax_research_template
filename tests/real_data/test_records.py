"""Preserve physical source records without assigning predictors, labels or units."""

import csv
import hashlib

import pytest

from jrt.datamodel import Attribute, Dataset, Table, columns, rows
from jrt.representation import FittedVector
from jrt.run import DirectJob, FitReport, execute
from jrt.utils.hashing import sha256_file

from . import CSV, DATA, IMAGES


def check_table(records, key):
    # Strings retain the raw CSV spelling, including trailing decimal zeroes.
    attributes = {
        name: Attribute("quantitative" if type(value) is int else "categorical", meaning=name)
        for name, value in records[0].items()
    }
    table = Table("File record", attributes, key=(key,), cardinality=len(records))
    model = Dataset("static", {"records": table})
    expected = {(r[key],): r for r in records}
    assert len(expected) == len(records)
    by_row = model.bind(records=rows(records))
    by_row.check()
    assert dict(by_row["records"].items()) == expected

    # Reverse both row and column order, keeping the original key with its values.
    packed = {name: [r[name] for r in reversed(records)] for name in reversed(attributes)}
    by_column = model.bind(records=columns(packed))
    by_column.check()
    state = {}

    def read():
        state.update(by_column["records"].items())
        return FitReport("read")

    result = execute(DirectJob(solve=read, split="test", evaluate=lambda _: {"count": len(state)},
                               export=state.copy, close=state.clear))
    assert result.fitted == expected and not state
    assert result.metrics["count"] == len(records)
    first = (records[0][key],)
    by_column["records"].at(first).clear()
    assert by_column["records"].at(first) == expected[first]

    duplicate = [*records[:-1], records[0]]
    with pytest.raises(ValueError, match="duplicate key"):
        model.bind(records=rows(duplicate)).check()
    packed[key].pop()
    with pytest.raises(ValueError, match="length"):
        model.bind(records=columns(packed)).check()


@pytest.mark.parametrize("source", CSV)
def test_csv_keys_and_numeric_column_order(source):
    import numpy as np

    name, count, width, digest = CSV[source]
    path = DATA / name
    assert sha256_file(path) == digest
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = tuple(next(reader))
        assert len(header) == len(set(header)) == width and "_record" not in header
        cells = list(reader)
    assert len(cells) == count
    if source == "bankrupt":
        assert sum(h.startswith(" ") for h in header) == 95
    # A row number only identifies an occurrence within this file snapshot.
    records = [{"_record": i, **dict(zip(header, row, strict=True))} for i, row in enumerate(cells)]
    check_table(records, "_record")

    # Exercise layout alone. No feature selection or statistics are fitted here.
    vector = FittedVector(header, (0.0,) * width, (1.0,) * width, {})
    assert vector.columns == tuple((name,) for name in header)
    actual = vector.encode({h: float(r[h]) for h in reversed(header)} for r in records)
    assert actual.dtype == np.float32 and np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, np.asarray(cells, dtype=np.float64).astype(np.float32))


def test_jpeg_files_by_name_and_content():
    records = []
    for name, (size, digest) in IMAGES.items():
        data = (DATA / "images" / name).read_bytes()
        assert data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"), name
        assert (len(data), hashlib.sha256(data).hexdigest()) == (size, digest), name
        records.append({"filename": name, "bytes": size, "sha256": digest})
    check_table(records, "filename")
