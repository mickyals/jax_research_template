"""Exercise the tutorial's data model without a notebook server or a classifier."""

import csv
from dataclasses import replace
from io import TextIOWrapper
import json
from zipfile import ZipFile

import pytest

from jrt.datamodel import Attribute, Dataset, Field, Grid, Table, rows
from jrt.utils.hashing import sha256_file

from . import ARCHIVE, ROOT


PIXELS = tuple(f"{i // 28 + 1}x{i % 28 + 1}" for i in range(784))


@pytest.fixture(scope="module")
def tutorial():
    path = ROOT / "notebooks/tutorials/01_datamodel.ipynb"
    cells = {c["id"]: "".join(c["source"]) for c in json.loads(path.read_text())["cells"]}
    # Supply the non-display imports from the setup cell. IPython is optional.
    ns = dict(Attribute=Attribute, Dataset=Dataset, Grid=Grid, Field=Field, Table=Table,
              rows=rows, replace=replace)

    def run(*names):
        for name in names:
            exec(compile(cells[name], f"{path.name}#{name}", "exec"), ns)

    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(ROOT)
        run("imports", "label", "intensity", "schema", "attributes")
        assert tuple(ns["model"].parts) == ("train", "test")
        assert tuple(ns["train"].attributes) == ("label", *PIXELS)
        assert ns["zip_path"].resolve() == ARCHIVE
        assert sha256_file(ARCHIVE) == "f61368472600334d2f10d049df95f53d001bb0625eaa98de46b2bc5bbee2d636"
        run("preview", "raw", "records", "scanner", "scan-one", "binding", "compare",
            "select", "sample", "grid-position", "field-model", "image", "pairs", "pixel", "recover")
        yield ns


def test_tutorial_reports_the_string_label_and_accepts_the_decoded_value(tutorial, capsys):
    cells = json.loads((ROOT / "notebooks/tutorials/01_datamodel.ipynb").read_text())["cells"]
    example = next(cell for cell in cells if cell["id"] == "check-value")
    # Sections 2–3 also work after a restart without opening the ZIP.
    scope = {"label": tutorial["label"]}
    exec("".join(example["source"]), scope)
    raw = tutorial["examples"]["train"][0][0]
    assert scope["candidate"] == raw
    assert f"Invalid label {raw!r}" in capsys.readouterr().out
    assert tutorial["label"].check(int(raw))


@pytest.mark.parametrize("split,count", [("train", 60_000), ("test", 10_000)])
def test_archive_matches_every_tutorial_item(tutorial, split, count):
    member = f"mnist_{split}.csv"
    assert tutorial["files"][split] == member
    assert tutorial["model"].parts[split].cardinality == count
    # Independently decode each record. Keep only one pair of rows in memory.
    with ZipFile(ARCHIVE) as archive, archive.open(member) as raw:
        with TextIOWrapper(raw, encoding="utf-8", newline="") as text:
            reader = csv.reader(text, strict=True)
            header = next(reader)
            assert header == ["label", *PIXELS]
            items = tutorial["data"][split].items()
            seen = 0
            for fields, (key, record) in zip(reader, items, strict=True):
                assert key == (seen,)
                expected = dict(zip(header, map(int, fields), strict=True))
                if record != expected:
                    for name in header:
                        assert record.get(name) == expected[name], (split, key, name)
                    pytest.fail(f"Unexpected columns at {split} {key}")
                seen += 1
            assert seen == count


def recover(pairs, shape):
    """Check addresses before reducing to a dictionary, including on rectangular grids."""
    height, width = shape
    output = {}
    for (r, c), value in pairs:
        if not (1 <= r <= height and 1 <= c <= width):
            raise ValueError("outside grid")
        name = f"{r}x{c}"
        if name in output:
            raise ValueError(f"duplicate position {name}")
        output[name] = value
    if len(output) != height * width:
        raise ValueError("missing position")
    return output


def test_named_pixels_survive_permutations_but_detect_an_undeclared_transpose(tutorial):
    sample = tutorial["sample"]
    assert sample["source"] == ("train", (0,))
    with ZipFile(ARCHIVE) as archive, archive.open("mnist_train.csv") as raw:
        reader = csv.DictReader(TextIOWrapper(raw, encoding="utf-8", newline=""))
        reference = {k: int(v) for k, v in next(reader).items()}
    assert sample["label"] == reference.pop("label") == 5
    assert len(reference) == len(sample["vector"]) == 784
    assert dict(zip(PIXELS, sample["vector"], strict=True)) == reference

    shuffled = dict(reversed(reference.items()))
    table = replace(tutorial["train"], cardinality=1)
    bound = Dataset("static", {"digit": table}).bind(digit=rows([{"label": 5, **shuffled}]))
    assert tuple(bound["digit"].at((0,), names=PIXELS).values()) == sample["vector"]

    pairs = list(reversed(sample["points"].items()))
    assert recover(pairs, (28, 28)) == reference
    with pytest.raises(ValueError, match="missing position"):
        recover(pairs[:-1], (28, 28))
    with pytest.raises(ValueError, match="duplicate position"):
        recover([*pairs[:-1], pairs[0]], (28, 28))

    field = tutorial["field"]["image"]
    transposed = tutorial["transposed"]
    errors = []
    for offset, name in enumerate(PIXELS):
        r, c = divmod(offset, 28)
        assert field.sample((r, c))["intensity"] == transposed[c][r] == reference[name], name
        if reference[name] != transposed[r][c]:
            errors.append((name, reference[name], transposed[r][c]))
    assert len(errors) == 260 and errors[0] == ("5x24", 0, 55)
    assert ("6x13", 3, 0) in errors

    # The square shape alone cannot distinguish height from row stride.
    block = tuple(line[11:14] for line in sample["image"][5:7])
    grid = Grid.uniform(axes=(("row", 2), ("column", 3)), origin=(1, 1), step=(1, 1),
                        frame="image", unit="pixel")
    part = Field(grid, {"intensity": tutorial["intensity"]})
    crop = Dataset("static", {"crop": part}).bind(crop={"intensity": block})
    crop.check()
    values = [crop["crop"].sample(divmod(k, 3))["intensity"] for k in range(6)]
    assert values == [reference[f"{6 + k // 3}x{12 + k % 3}"] for k in range(6)]
    assert values != [v for line in zip(*block) for v in line]
