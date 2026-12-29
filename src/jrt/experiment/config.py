"""Read and own a declaration independently of component resolution."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from types import MappingProxyType

import yaml


_SCALAR_TAGS = {f"tag:yaml.org,2002:{kind}" for kind in ("str", "int", "float", "bool", "null")}


@dataclass(frozen=True)
class Issue:
    """Locate a problem or pending check by stage, code and JSON pointer."""

    stage: str
    code: str
    path: str
    message: str
    expected: object
    actual: object
    hint: str


class ConfigError(ValueError):
    """Report a source failure before an experiment exists through ``issue``."""

    def __init__(self, message, path="", location="mapping"):
        self.issue = Issue("parse", "CONFIG_SOURCE", path, f"{location}: {message}",
                           "one named data-only mapping", location, "Check the source and name.")
        super().__init__(f"CONFIG_SOURCE {path} {self.issue.message}")


def pointer(path, key):
    return path + "/" + str(key).replace("~", "~0").replace("/", "~1")


def _scalar(value):
    return (value is None or type(value) in (str, int, bool)
            or type(value) is float and isfinite(value))


def freeze(value, path="", parents=()):
    """Snapshot JSON data, rejecting values that cannot be safely retained."""
    if _scalar(value):
        return value
    if id(value) in parents:
        raise ConfigError("Configuration cycle.", path)
    parents = (*parents, id(value))
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ConfigError("Expected a string key.", path)
            result[key] = freeze(item, pointer(path, key), parents)
        return MappingProxyType(result)
    if isinstance(value, (tuple, list)):
        return tuple(freeze(item, pointer(path, i), parents) for i, item in enumerate(value))
    raise ConfigError("Expected finite JSON data.", path)


def thaw(value):
    """Give a validator or caller a private, editable tree."""
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw(item) for item in value]
    return value


def _location(mark):
    return f"{mark.name}:{mark.line + 1}:{mark.column + 1}"


def _read_node(loader, node, path="", parents=()):
    """Retain each key's original location until duplicates have been checked."""
    location = _location(node.start_mark)
    if node in parents:
        raise ConfigError("Configuration cycle.", path, location)
    parents = (*parents, node)
    if isinstance(node, yaml.MappingNode) and node.tag == "tag:yaml.org,2002:map":
        result = {}
        for key, item in node.value:
            if key.tag != "tag:yaml.org,2002:str" or not isinstance(key, yaml.ScalarNode):
                raise ConfigError("Expected a string key.", path, _location(key.start_mark))
            child = pointer(path, key.value)
            if key.value in result:
                raise ConfigError("Duplicate key.", child, _location(key.start_mark))
            result[key.value] = _read_node(loader, item, child, parents)
        return MappingProxyType(result)
    if isinstance(node, yaml.SequenceNode) and node.tag == "tag:yaml.org,2002:seq":
        return tuple(_read_node(loader, item, pointer(path, i), parents)
                     for i, item in enumerate(node.value))
    if isinstance(node, yaml.ScalarNode) and node.tag in _SCALAR_TAGS:
        try:
            value = loader.construct_object(node)
        except (yaml.YAMLError, ValueError, TypeError, OverflowError, KeyError, IndexError):
            raise ConfigError("Invalid YAML scalar.", path, location) from None
        if _scalar(value):
            return value
    raise ConfigError("Expected YAML containing finite JSON data.", path, location)


def _documents(source):
    with Path(source).open(encoding="utf-8") as stream:
        loader = yaml.SafeLoader(stream)
        try:
            while loader.check_node():
                node = loader.get_node()
                yield _read_node(loader, node), _location(node.start_mark)
        finally:
            loader.dispose()


def select(source, name):
    """Read all document names, even after finding the requested one."""
    if isinstance(source, Mapping):
        documents = [(freeze(source), "mapping")]
    else:
        try:
            documents = list(_documents(source))
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            location = _location(mark) if mark else str(source)
            raise ConfigError("Invalid or unsupported YAML.", location=location) from None
        except (OSError, UnicodeError, TypeError, RecursionError, OverflowError) as exc:
            raise ConfigError(f"Cannot read YAML ({type(exc).__name__}).", location=str(source)) from None
    by_name = {}
    for document, location in documents:
        if not isinstance(document, Mapping):
            raise ConfigError("Expected a mapping.", location=location)
        key = document.get("name")
        if not isinstance(key, str) or not key.strip():
            raise ConfigError("Missing or invalid document name.", "/name", location)
        if key in by_name:
            raise ConfigError("Duplicate document name.", "/name", location)
        by_name[key] = document
    if name is None and len(by_name) == 1:
        return next(iter(by_name.values()))
    if not isinstance(name, str) or name not in by_name:
        location = documents[0][1] if documents else str(source)
        raise ConfigError("Select one existing document by name.", "/name", location)
    return by_name[name]


_SECRET = re.compile(r"password|passwd|secret|token|credential|api[_-]?key|authorization", re.I)
_NAMED_MAPS = {
    "/problem/requests", "/representation/targets", "/algorithm/models",
    "/algorithm/costs", "/evaluation/metrics",
}


def redact(value, path=""):
    """Treat only names at the declaration's role paths as identifiers."""
    # A diagnostic can start inside a credential subtree.
    parent = path
    while parent:
        parent, _, key = parent.rpartition("/")
        if parent not in _NAMED_MAPS and _SECRET.search(key):
            return "[redacted]"
    if isinstance(value, Mapping):
        return {key: redact(item, pointer(path, key)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item, pointer(path, i)) for i, item in enumerate(value)]
    if isinstance(value, str) and re.search(r"://[^/]*@|[?&](token|key|signature)=", value, re.I):
        return "[redacted]"
    return value


def error(code, path, message, expected, actual, hint):
    return Issue("validate", code, path, message, freeze(expected),
                 freeze(redact(actual, path)), hint)
