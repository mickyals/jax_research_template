"""Execute the tutorial sources in fresh kernels with temporary run folders."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "notebooks/tutorials"


def check(path):
    """Require the teaching error and reject any other cell failure."""
    book = nbformat.read(path, as_version=4)
    deliberate = path.name == "01_datamodel.ipynb"
    if deliberate:
        cell = next(c for c in book.cells if c.id == "check-value")
        cell.metadata["tags"] = ["raises-exception"]
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        for name in ("data", "docs", "pyproject.toml"):
            (work / name).symlink_to(ROOT / name)
        NotebookClient(book, kernel_name="python3", timeout=180).execute(
            cwd=str(work), env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    errors = [(c.id, o.ename, o.evalue) for c in book.cells for o in c.get("outputs", ())
              if o.output_type == "error"]
    if deliberate and len(errors) == 1:
        name, kind, message = errors[0]
        if name == "check-value" and kind == "ValueError" and "Invalid label '5'" in message:
            print(path.name, "passed including the expected rejected string label")
            return
    if errors or deliberate:
        raise AssertionError(f"{path.name}: unexpected cell errors {errors}")
    print(path.name, "passed")


if __name__ == "__main__":
    for tutorial in sorted(TUTORIALS.glob("*.ipynb")):
        check(tutorial)
