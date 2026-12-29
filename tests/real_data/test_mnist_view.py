"""Compare the grid view with the tutorial and independent keyed archive rows."""

import csv
from dataclasses import replace
from io import TextIOWrapper
from zipfile import ZipFile

from jrt.representation import GridView

from . import ARCHIVE
from .test_mnist import PIXELS, tutorial


def test_grid_view_retains_split_and_recovers_the_tutorial_pixels(tutorial):
    grid = tutorial["grid"]
    positions = {(i, j): f"{i+1}x{j+1}" for i in range(28) for j in range(28)}
    key = (0,)
    with ZipFile(ARCHIVE) as archive:
        for split in ("test", "train"):
            with archive.open(f"mnist_{split}.csv") as raw:
                reader = csv.DictReader(TextIOWrapper(raw, encoding="utf-8", newline=""))
                assert reader.fieldnames == ["label", *PIXELS]
                reference = {k: int(v) for k, v in next(reader).items()}
            table = tutorial["data"][split]
            view = GridView(table.description, grid, {"intensity": positions})
            images = view.bind(table)
            assert images.name == split
            row = images.at(key)
            assert set(row) == {"intensity", "label"}
            assert view.recover(row) == reference
            for (i, j), name in positions.items():
                assert row["intensity"][i][j] == reference[name], (split, key, name)
            if split == "train":
                _check_training_sample(tutorial, view, row, reference, (images.name, key))


def _check_training_sample(tutorial, view, row, reference, source):
    sample = tutorial["sample"]
    assert source == sample["source"] == ("train", (0,))
    assert row["label"] == sample["label"] == 5
    assert row["intensity"] == sample["image"]
    assert tuple(value for line in row["intensity"] for value in line) == sample["vector"]
    positions = view.positions["intensity"]
    assert {view.grid.position(p): reference[n] for p, n in positions.items()} == sample["points"]

    transposed = dict(row, intensity=tutorial["transposed"])
    wrong = view.recover(transposed)
    mismatches = [(n, reference[n], wrong[n]) for n in PIXELS if reference[n] != wrong[n]]
    assert len(mismatches) == 260 and mismatches[0] == ("5x24", 0, 55)
    assert ("6x13", 3, 0) in mismatches
    inverted = {(j, i): name for (i, j), name in positions.items()}
    assert replace(view, positions={"intensity": inverted}).recover(transposed) == reference
