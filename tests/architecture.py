"""Inspect JRT's static import graph without importing the library."""

import ast
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"

# Each source maps its direct dependencies to import locations (path:line).
ImportGraph = dict[str, dict[str, str]]

# Package membership also determines which tests --layer collects.
LAYER_PACKAGES = {
    0: ("utils", "maths", "datamodel"),
    1: ("geoscience", "problem", "representation", "plotting"),
    2: ("data", "ml", "evaluation"),
    3: ("run",),
    4: ("experiment",),
}
LAYER = {
    package: level
    for level, packages in LAYER_PACKAGES.items()
    for package in packages
}

# Direct imports from design §3. A lower layer alone never grants permission.
# External experiments/ can use every library package and are outside src/jrt.
ALLOWED_IMPORTS = {
    "utils": set(),
    "maths": {"utils"},
    "datamodel": {"utils", "maths"},
    "geoscience": {"utils", "maths", "datamodel"},
    "problem": {"utils", "maths", "datamodel"},
    "representation": {"utils", "maths", "datamodel"},
    "plotting": {"utils", "maths", "datamodel", "geoscience"},
    "data": {"utils", "maths", "datamodel", "geoscience", "representation"},
    "ml": {"utils", "maths", "geoscience", "representation"},
    "evaluation": {"utils", "maths", "datamodel", "problem"},
    "run": {"utils"},
    "experiment": {
        "utils", "maths", "datamodel", "geoscience", "problem", "representation",
        "plotting", "data", "ml", "evaluation", "run",
    },
}

# These leaves must remain present and independent as the library grows.
INDEPENDENT_LEAVES = {
    "jrt.datamodel.attribute",
    "jrt.utils.hashing",
    "jrt.utils.registry",
    "jrt.utils.schema",
}


# ---------------------------------------------------------------------------
# Read explicit imports, including imports inside functions and conditionals
# ---------------------------------------------------------------------------

def package_from_path(path: Path, root: Path) -> str:
    """Return the dotted package containing a Python file under root."""
    return ".".join(path.parent.relative_to(root).parts)


def extract_imports(source: str, package: str | None = None, modules=()) -> dict[str, int]:
    """Map each resolved dependency to the line of its import statement."""
    imports = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.name] = node.lineno
        elif isinstance(node, ast.ImportFrom):
            name = "." * node.level + (node.module or "")
            base = resolve_name(name, package)
            for alias in node.names:
                # A submodule like hashing is a dependency in its own right.
                # A symbol like fingerprint belongs to the module that exports it.
                child = f"{base}.{alias.name}"
                is_package = base == "jrt" and alias.name in LAYER
                imports[child if child in modules or is_package else base] = node.lineno
    return imports


def read_graph(root: Path) -> ImportGraph:
    """Map each module to its direct dependencies and their source locations."""
    paths = {}
    files = sorted((root / "jrt").rglob("*.py"))
    # Keep one example per directory, including nested sources. A module
    # beside that directory can hide an initialiser or pass for a missing one.
    sources = {parent: file for file in files for parent in file.parents}
    for path in files:
        package = package_from_path(path, root)
        module = package if path.stem == "__init__" else f"{package}.{path.stem}"
        child = sources.get(path.with_suffix(""))
        if child is not None and path.stem != "__init__":
            raise ValueError(
                f"Conflicting paths for {module}: {path.relative_to(root).as_posix()} "
                f"and {child.relative_to(root).as_posix()}"
            )
        paths[module] = path

    # Resolve names only after every file is known, regardless of discovery order.
    graph = {}
    for module, path in paths.items():
        imports = extract_imports(
            path.read_text(encoding="utf-8"), package_from_path(path, root), paths
        )
        relative = path.relative_to(root).as_posix()
        graph[module] = {
            name: f"{relative}:{line}"
            for name, line in imports.items()
            if name.partition(".")[0] in {"jrt", "experiments"}
        }
    return graph


# ---------------------------------------------------------------------------
# Package rules and module order are separate checks
# ---------------------------------------------------------------------------

def _package(module: str) -> str:
    """Find the top-level package of a module under jrt."""
    return module.partition(".")[2].partition(".")[0]


def _allowed(source: str, target: str) -> bool:
    """Check the architectural direction of a single import."""
    if source in INDEPENDENT_LEAVES:
        return False
    consumer, provider = _package(source), _package(target)
    return not provider or consumer == provider or provider in ALLOWED_IMPORTS.get(consumer, ())


def boundary_violations(graph: ImportGraph) -> list[str]:
    """Report unassigned packages, missing targets and forbidden import edges."""
    errors = []
    for source, targets in graph.items():
        if source != "jrt" and _package(source) not in LAYER:
            errors.append(f"Unassigned package for {source}")
            continue
        for target, location in sorted(targets.items()):
            edge = f"{location}: {source} -> {target}"
            if target.partition(".")[0] == "experiments":
                errors.append(f"{edge} (experiment code)")
            elif target not in graph:
                errors.append(f"{edge} (missing module)")
            elif target != "jrt" and _package(target) not in LAYER:
                continue  # Report an unassigned package once, at the source.
            elif not _allowed(source, target):
                errors.append(f"{edge} (forbidden import)")
    return errors


def dependency_depths(graph: ImportGraph) -> dict[str, int]:
    """Visit prerequisites first, then put each consumer above its deepest input."""
    depths = {}
    try:
        for module in TopologicalSorter(graph).static_order():
            inputs = graph[module]
            depths[module] = 0 if not inputs else 1 + max(depths[item] for item in inputs)
    except CycleError as error:
        # graphlib follows prerequisites to consumers. Show imports in the other direction.
        cycle = " -> ".join(reversed(error.args[1]))
        raise ValueError(f"Import cycle: {cycle}") from None
    return depths


def check_repository(graph: ImportGraph) -> dict[str, int]:
    """Check the library graph and return one valid dependency-first order."""
    violations = boundary_violations(graph)
    # setuptools uses regular packages. A missing initializer can leave source
    # imports working while removing a whole package from the distributed wheel.
    for module in graph:
        parent, _, _ = module.rpartition(".")
        if parent and parent not in graph:
            violations.append(f"Missing package initializer for {parent}")
    for leaf in sorted(INDEPENDENT_LEAVES - graph.keys()):
        violations.append(f"Missing independent leaf: {leaf}")
    if violations:
        raise ValueError("JRT import violations:\n" + "\n".join(violations))
    return dependency_depths(graph)


if __name__ == "__main__":
    try:
        graph = read_graph(SRC_ROOT)
        depths = check_repository(graph)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print("Layer  Depth  Module")
    for module, depth in depths.items():
        layer = LAYER.get(_package(module), "-")
        print(f"{layer!s:>5}  {depth:>5}  {module}")
    used = {
        (_package(source), _package(target))
        for source, targets in graph.items()
        for target in targets
        if target != "jrt" and _package(source) != _package(target)
    }
    allowed = sum(map(len, ALLOWED_IMPORTS.values()))
    print(f"Direct package imports within JRT: {len(used)} used, {allowed} permitted")
    print(f"External projects may import all {len(LAYER)} library packages")
