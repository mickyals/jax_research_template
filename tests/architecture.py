"""Inspect JRT's static import graph without importing the library."""

import ast
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"

# Package membership also determines which tests --layer collects.
LAYER_PACKAGES = {
    0: ("utils", "maths", "datamodel"),
    1: ("geoscience", "plotting"),
    2: ("data", "ml"),
    3: ("run",),
    4: ("experiments",),
}
LAYER = {
    package: level
    for level, packages in LAYER_PACKAGES.items()
    for package in packages
}

# Rows are consumers. A package may also use its own modules without cycles.
SAME_LAYER_IMPORTS = {
    "maths": {"utils"},
    "datamodel": {"utils", "maths"},
    "plotting": {"geoscience"},
}

# These leaves must remain present and independent as the library grows.
INDEPENDENT_LEAVES = {
    "jrt.datamodel.availability",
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


def extract_imports(source: str, package: str | None = None, modules=()) -> set[str]:
    """Resolve relative imports and distinguish known submodules from symbols."""
    imports = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = "." * node.level + (node.module or "")
            base = resolve_name(name, package)
            for alias in node.names:
                # A submodule like hashing is a dependency in its own right.
                # A symbol like fingerprint belongs to the module that exports it.
                child = f"{base}.{alias.name}"
                is_package = base == "jrt" and alias.name in LAYER
                imports.add(child if child in modules or is_package else base)
    return imports


def read_graph(root: Path) -> dict[str, set[str]]:
    """Map each module to its direct JRT dependencies. Include package initialisers."""
    paths = {}
    for path in sorted((root / "jrt").rglob("*.py")):
        package = package_from_path(path, root)
        module = package if path.stem == "__init__" else f"{package}.{path.stem}"
        paths[module] = path

    # Resolve names only after every file is known, regardless of discovery order.
    graph = {}
    for module, path in paths.items():
        imports = extract_imports(
            path.read_text(encoding="utf-8"), package_from_path(path, root), paths
        )
        graph[module] = {
            name for name in imports if name.partition(".")[0] in {"jrt", "experiments"}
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
    if not provider or consumer == provider:
        return True
    if not consumer:
        return False
    if LAYER[consumer] == LAYER[provider]:
        return provider in SAME_LAYER_IMPORTS.get(consumer, ())
    if LAYER[consumer] < LAYER[provider]:
        return False
    if consumer in {"data", "ml"} and provider == "plotting":
        return False
    if consumer == "ml" and provider == "datamodel":
        return source == "jrt.ml.evaluation" or source.startswith("jrt.ml.evaluation.")
    return True


def boundary_violations(graph: dict[str, set[str]]) -> list[str]:
    """Report unassigned packages, missing targets and forbidden import edges."""
    errors = []
    for source, targets in graph.items():
        if source != "jrt" and _package(source) not in LAYER:
            errors.append(f"Unassigned package for {source}")
            continue
        for target in sorted(targets):
            if target.partition(".")[0] == "experiments":
                errors.append(f"{source} -> {target} (experiment code)")
            elif target not in graph:
                errors.append(f"{source} -> {target} (missing module)")
            elif target != "jrt" and _package(target) not in LAYER:
                continue  # Report an unassigned package once, at the source.
            elif not _allowed(source, target):
                errors.append(f"{source} -> {target}")
    return errors


def dependency_depths(graph: dict[str, set[str]]) -> dict[str, int]:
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


def check_repository() -> dict[str, int]:
    """Check the library and return one valid dependency-first order."""
    graph = read_graph(SRC_ROOT)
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
        depths = check_repository()
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print("Layer  Depth  Module")
    for module, depth in depths.items():
        layer = LAYER.get(_package(module), "-")
        print(f"{layer!s:>5}  {depth:>5}  {module}")
