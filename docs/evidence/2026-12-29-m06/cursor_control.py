"""Optional real-file cursor check. Run from the checkout with src on PYTHONPATH."""

import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import jrt
from jrt.data.stream import TrainingStream


def snapshot(path):
    raw = path.read_bytes()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    fields = next(reader)
    cells = list(reader)
    assert len(set(fields)) == len(fields) and all(len(r) == len(fields) for r in cells)
    return hashlib.sha256(raw).hexdigest(), fields, cells


def bind(cells):
    # The in-memory iterator only needs opaque keys in the house_id slot.
    # Row numbers identify occurrences solely within this exact byte snapshot.
    index = {str(i): {"house_id": str(i), "cells": row} for i, row in enumerate(cells)}
    return TrainingStream(index, tuple(index), 64, seed=42)


def check(path):
    digest, fields, cells = snapshot(path)
    stream = bind(cells)
    batches = stream.batches(0)
    assert [key for _ in range(3) for key in next(batches).keys] == list(map(str, range(192)))
    cursor = stream.capture()
    assert cursor == {"epoch": 0, "offset": 192}
    child = subprocess.check_output([sys.executable, "-I", "-c",
        "import sys,runpy; sys.path.insert(0,sys.argv.pop(1)); "
        "runpy.run_path(sys.argv.pop(1), run_name='__main__')",
        str(Path(jrt.__file__).parents[1]), __file__, str(path), digest, json.dumps(cursor)])
    result = json.loads(child)
    assert result["unread"] == len(cells) - 192
    return {"path": str(path), "sha256": digest, "rows": len(cells), "columns": len(fields),
            "cursor": cursor, **result}


def resume(path, original, cursor):
    digest, _, cells = snapshot(path)
    assert digest == original
    stream = bind(cells)
    stream.restore(cursor)
    batches = list(stream.batches(0))
    keys = [key for b in batches for key in b.keys]
    assert keys == list(map(str, range(192, len(cells))))
    assert [r["cells"] for b in batches for r in b.records] == cells[192:]
    assert [v for b in batches for v in b.valid] == (
        [True] * len(keys) + [False] * (-len(keys) % 64))
    return {"unread": len(keys), "first": keys[0], "last": keys[-1],
            "batches": len(batches), "valid_tail": sum(batches[-1].valid),
            "first_difference": None}


if __name__ == "__main__":
    if len(sys.argv) == 1:
        paths = [Path("data/housing/boston.csv"), Path("data/bankrupt/data.csv")]
        print(json.dumps([check(path) for path in paths], indent=2))
    else:
        print(json.dumps(resume(Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3]))))
