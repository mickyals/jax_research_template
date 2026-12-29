"""Resume the finite reader on file occurrences, with no model or training data roles."""

from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

import jrt
from jrt.data.stream import TrainingStream
from jrt.run import Checkpoints, ExecutionError, IterativeJob, StepResult, execute
from jrt.run.checkpoint import load
from jrt.utils.hashing import fingerprint, sha256_file

from . import ARCHIVE, CSV, DATA, IMAGES, ROOT


def snapshot(source):
    """Reopen in each process. Each CSV record in these snapshots occupies one line."""
    if source == "images":
        paths = [DATA / "images" / name for name in IMAGES]
        identity = {p.name: sha256_file(p) for p in paths}
        return identity, [p.read_bytes() for p in paths]
    if source in CSV:
        path = DATA / CSV[source][0]
        with path.open("rb") as stream:
            next(stream)
            return sha256_file(path), list(stream)
    member = f"mnist_{source}.csv"
    with ZipFile(ARCHIVE) as archive, archive.open(member) as stream:
        next(stream)
        return {"archive": sha256_file(ARCHIVE), "member": member}, list(stream)


def run(source, directory, *, resume=None, mismatch=False):
    identity, records = snapshot(source)
    images = source == "images"
    size, interval = (2, 1) if images else (64, 3)
    keys = tuple(IMAGES) if images else tuple(map(str, range(len(records))))
    # TrainingStream reads an opaque string key from this slot. No housing study is bound.
    index = {k: {"house_id": k, "bytes": v} for k, v in zip(keys, records, strict=True)}
    stream = TrainingStream(index, keys, size, seed=42)
    digest = fingerprint(identity)
    if mismatch:
        # Change the source fingerprint alone, keeping the same type and shape.
        digest = ("0" if digest[0] != "0" else "1") + digest[1:]
    checkpoints = Checkpoints(directory, replayable=True, every_steps=interval,
                              manifest={"source": source, "snapshot": digest})
    start = interval * size if resume else 0
    offset = start

    def batches(epoch):
        if mismatch:
            pytest.fail("Opened a batch stream despite a different source fingerprint")
        return stream.batches(epoch)

    def consume(batch):
        nonlocal offset
        end = min(offset + size, len(records))
        assert batch.keys == keys[offset:end], (source, offset)
        assert [r["bytes"] for r in batch.records] == records[offset:end], (source, offset)
        assert batch.valid == tuple(offset + i < end for i in range(size)), (source, offset)
        offset = end
        return StepResult(consumed=len(batch.keys))

    job = IterativeJob(batches=batches, step=consume, max_epochs=1, split="test",
                       evaluate=lambda _: {"count": offset}, export=lambda: offset,
                       close=index.clear, checkpoints=checkpoints, providers=lambda: {"reader": stream})
    if mismatch:
        with pytest.raises(ExecutionError) as error:
            execute(job, resume=resume)
        issue = error.value.issue
        assert issue.code == "RESUME_MISMATCH" and issue.path.endswith("/snapshot")
        assert offset == start and not (directory / "latest.json").exists()
        return
    result = execute(job, resume=resume)
    assert result.fitted == len(records) and not index
    manifest, state = load(directory)
    assert manifest["progress"]["consumed"] == len(records)
    assert manifest["progress"]["steps"] == (len(records) + size - 1) // size
    assert state == {"reader": {"epoch": 1, "offset": 0}}
    return offset - start


@pytest.mark.parametrize("source,unread", [
    ("housing", 314), ("bankrupt", 6627), ("train", 59_808), ("test", 9808), ("images", 1),
])
def test_fresh_process_resumes_at_first_unread_record(source, unread, tmp_path):
    original = tmp_path / "original"
    count = run(source, original)
    offset = 2 if source == "images" else 192
    assert count == offset + unread
    boundary, = (p for p in original.glob("*.json") if p.name != "latest.json"
                 and load(p)[1]["reader"] == {"epoch": 0, "offset": offset})
    assert load(boundary)[0]["progress"]["consumed"] == offset
    run(source, tmp_path / "changed", resume=boundary, mismatch=True)

    # Import the same library, even when the caller is exercising an offline wheel.
    script = """
import sys
from pathlib import Path
sys.path[:0] = sys.argv[1:3]
from tests.real_data.test_recovery import run
assert run(sys.argv[3], Path(sys.argv[4]), resume=Path(sys.argv[5])) == int(sys.argv[6])
"""
    child = tmp_path / "child"
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(Path(jrt.__file__).parents[1]),
                    str(ROOT), source, str(child), str(boundary), str(unread)], check=True, timeout=120)
    assert load(child) == load(original)
