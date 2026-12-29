"""Build the handbook from the working tree without the optional ML runtime."""

import json
import re
import sys
from pathlib import Path
from urllib.parse import urljoin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

project = "JAX Research Template"
root_doc = "docs/index"
extensions = ["sphinx.ext.autodoc", "numpydoc", "myst_nb"]
include_patterns = [
    "docs/index.rst", "docs/api.rst", "README.md", "CONTRIBUTING.md",
    "docs/guides/*.md", "docs/datamodel-guide.md", "docs/jrt-v3-design.md",
    "docs/engineering.md", "docs/research-commandments.md", "experiments/README.md",
    "docs/jrt-v3/JRT-v3-mathematical-framework.md",
    "docs/build-map.md", "docs/jrt-v3/Specifications/*.md", "notebooks/tutorials/*.ipynb",
    "docs/jrt-v3/Worked-example/README.md", "docs/jrt-v3/REFORMULATION.md",
    "docs/jrt-v3/JRT-v3-architecture-update.md", "AGENTS.md",
    "docs/jrt-v3/README.md", "docs/jrt-v3/Handbook/**/*.md", "docs/jrt-v3/Handbook/*.md",
    "docs/archive/*/*.md", "docs/jrt-v3/JRT-v3-review.md", "docs/jrt-v3/Review-*.md",
]
exclude_patterns = ["**/.ipynb_checkpoints/**", "build/**", "**/.venv/**"]
myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 4
nb_execution_mode = "off"
html_copy_source = False
html_show_sourcelink = False
html_title = "JRT research handbook"
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
numpydoc_show_class_members = False
numpydoc_validation_checks = {"PR02", "PR03"}


def _historical_links(app, docname, source):
    """Resolve the two frozen snapshots against their original directory and tree."""
    if docname in {"docs/archive/2026-12-28-pre-reformulation/" + name
                   for name in ("build-map", "jrt-v3-design")}:
        # Original 29ea834, mapped in docs/evidence/2026-12-29-m07/revision-map.csv.
        base = ("https://github.com/mickyals/jax_research_template/blob/"
                "6174660dde5d786e2d1af569b7057922780b1b47/docs/")
        source[0] = re.sub(r"\]\((?!#)([^)\s]+)\)", lambda m: "](" + urljoin(base, m[1]) + ")",
                           source[0])


def _clear_outputs(app, docname, source):
    """Omit local execution results from rendered pages and notebook downloads."""
    if docname.startswith("notebooks/"):
        book = json.loads(source[0])
        for cell in book["cells"]:
            if cell["cell_type"] == "code":
                cell.update(outputs=[], execution_count=None)
        book["metadata"].pop("widgets", None)
        source[0] = json.dumps(book)


def setup(app):
    app.connect("source-read", _historical_links)
    app.connect("source-read", _clear_outputs)
