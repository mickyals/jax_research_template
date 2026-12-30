"""Execute the tutorial sources in fresh kernels with temporary run folders."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "notebooks/tutorials"


def check(path):
    """Run from the notebooks directory and fail on any uncaught error."""
    book = nbformat.read(path, as_version=4)
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        for name in ("data", "docs", "pyproject.toml"):
            (work / name).symlink_to(ROOT / name)
        cwd = work / "notebooks"
        cwd.mkdir()
        NotebookClient(book, kernel_name="python3", timeout=180, force_raise_errors=True).execute(
            cwd=str(cwd), env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    print(path.name, "passed")


if __name__ == "__main__":
    for tutorial in sorted(TUTORIALS.glob("*.ipynb")):
        check(tutorial)
