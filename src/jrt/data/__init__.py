"""Bind finite snapshots and iterate ordered occurrences by key."""

import csv
import math
import random
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import batched
from numbers import Real
from pathlib import Path
from types import MappingProxyType

from jrt.datamodel import Attribute, Dataset, Table
from jrt.datamodel.access import BoundTable
from jrt.utils.hashing import fingerprint


def availability(source, path):
    """Describe recovery prerequisites without opening a source or taking a row."""
    if path is not None:
        return "Reopen the CSV and verify the original inputs by key."
    if source is None:
        return "Supply rows at preparation. Recovery depends on the source."
    if isinstance(source, Iterator):
        return "One-use stream. Regeneration requires a separate copy of the inputs."
    if isinstance(source, BoundTable):
        return "Resupply the same bound table snapshot, including units and keys."
    if isinstance(source, Sequence):
        return "Resupply the original rows. JRT keeps no copy after cleanup."
    return "Replay unverified. Preserve a separate copy of the inputs."


def number(value, name):
    """Require a concrete finite numerical value in the declared units."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"Expected a number for {name!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected a finite value for {name!r}.")
    return result


class MissingColumn(ValueError):
    """Identify the logical coordinate whose physical column is unavailable."""

    def __init__(self, index, name, column):
        self.name = name
        super().__init__(f"Row {index} lacks {column!r}.")


def _category(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty category for {name!r}.")
    return value


def _components(value, depth):
    if depth == 0:
        return value
    return tuple(_components(value[i], depth - 1) for i in range(len(value)))


def snapshot(table, names):
    """Copy a projected finite table into a read-only index by one explicit key.

    The part remains available on the bound table. Indexed values
    are copied in declared axis order to detach borrowed arrays.
    """
    if len(table.description.key_names) != 1:
        raise ValueError("Expected one explicit key.")
    key, = table.description.key_names
    indexed = {name: len(table.description.attributes[name].axes) for name in names
               if table.description.attributes[name].axes}
    index = {}
    for (item,), row in table.items(names=names):
        if item in index:
            raise ValueError(f"{table.name}: duplicate {key} {item!r}.")
        for name, depth in indexed.items():
            row[name] = _components(row[name], depth)
        index[item] = MappingProxyType(row)
    count = table.description.cardinality
    if count is not None and count != len(index):
        raise ValueError(f"{table.name}: expected {count} items, found {len(index)}.")
    return MappingProxyType(index)


def project(records, fields, bindings, *, key, csv_text=False, categorical=(), units=None):
    """Read keyed scalar coordinates through their logical table declaration.

    A bound table supplies its own types, names and units. For Python rows
    or CSV, bind the physical columns to the requested logical attributes
    before reading. Consume a one-use source only within this projection.
    """
    if hasattr(records, "__dask_graph__"):
        raise TypeError("Supply concrete rows for an in-memory snapshot.")
    names = (key, *fields)
    columns = {name: bindings.get(name, name) for name in names}
    if len(set(columns.values())) != len(names):
        raise ValueError("Each logical field requires a distinct source column.")
    units = units or {}
    if isinstance(records, BoundTable):
        native = records.description
        if native.key_names != (columns[key],):
            raise ValueError(f"Expected key {columns[key]!r}.")
        for name, column in columns.items():
            attr = native.attributes.get(column)
            if attr is None:
                raise MissingColumn(0, name, column)
            expected = "categorical" if name in categorical else "quantitative"
            if attr.axes or (name != key and attr.value_type != expected):
                raise ValueError(f"Incompatible scalar declaration for {name!r}.")
            if name in units and attr.unit != units[name]:
                raise ValueError(f"Expected unit {units[name]!r} for {name!r}.")
        source = records
    else:
        attributes = {
            column: Attribute("categorical" if name == key or name in categorical
                              else "quantitative", meaning=name, unit=units.get(name))
            for name, column in columns.items()
        }
        table = Table("One item", attributes, key=(columns[key],))

        def scan(requested):
            for i, row in enumerate(records):
                if not isinstance(row, Mapping):
                    raise ValueError(f"Row {i} must be a mapping.")
                if csv_text and (None in row or None in row.values()):
                    raise ValueError(f"Row {i} does not match the CSV header.")
                for name, column in columns.items():
                    if column not in row:
                        raise MissingColumn(i, name, column)
                yield {col: (float(row[col]) if csv_text and
                             attributes[col].value_type == "quantitative" else row[col])
                       for col in requested}

        source = Dataset("static", {"items": table}).bind(items=scan)["items"]

    try:
        selected = snapshot(source, tuple(columns.values()))
    except ValueError as exc:
        if isinstance(exc.__cause__, MissingColumn):
            raise exc.__cause__
        raise
    result = {}
    for item, row in selected.items():
        if isinstance(item, str):
            _category(item, key)
        elif type(item) is not int:
            raise ValueError("Scalar fits require string or integer keys.")
        result[item] = {key: item, **{
            name: (_category(row[columns[name]], name) if name in categorical
                   else number(row[columns[name]], name)) for name in fields
        }}
    return result


def digest(index, keys, fields):
    """Fingerprint logical values by key independently of storage order."""
    return fingerprint([(key, {name: index[key][name] for name in fields})
                        for key in sorted(keys)])


@dataclass(frozen=True)
class TableSource:
    """Read a bound table, UTF-8 CSV or iterable into an owned snapshot."""

    path: str | None = None

    def read(self, source, base_dir, features, reference, bindings, *, key, units=None, categorical=()):
        """Bind one finite source and release open streams even on failure."""
        if (source is None) == (self.path is None):
            raise ValueError("Supply exactly one of source or data.dataset.path.")
        fields = (*features, reference)
        location = None
        with ExitStack() as stack:
            if self.path is not None:
                location = Path(self.path)
                if not location.is_absolute():
                    if base_dir is None:
                        raise ValueError("Relative paths from mappings require base_dir.")
                    location = base_dir / location
                stream = stack.enter_context(location.open(encoding="utf-8", newline=""))
                source = csv.DictReader(stream, strict=True)
                headers = source.fieldnames
                if not headers or len(set(headers)) != len(headers):
                    raise ValueError("Expected distinct CSV column names.")
            elif hasattr(source, "close"):
                stack.callback(source.close)
            index = project(source, fields, bindings, key=key, units=units,
                            csv_text=self.path is not None, categorical=categorical)
        return index, location


@dataclass(frozen=True)
class RandomSplit:
    """Shuffle sorted keys locally and round the cumulative split boundaries."""

    train: float
    validation: float
    test: float

    def __call__(self, keys, seed):
        ordered = sorted(keys)
        random.Random(seed).shuffle(ordered)
        i = round(len(ordered) * self.train)
        j = round(len(ordered) * (self.train + self.validation))
        return {"train": ordered[:i], "validation": ordered[i:j], "test": ordered[j:]}


@dataclass(frozen=True)
class CatalogueSplit:
    """Read membership from a named categorical field outside the model inputs."""

    partition: str

    def assignments(self, index):
        """Resolve every key once in stable key order, independent of storage."""
        parts = {"train": [], "validation": [], "test": []}
        for key in sorted(index):
            name = index[key][self.partition]
            if name not in parts:
                raise ValueError("Unknown catalogue split assignment.")
            parts[name].append(key)
        return parts


def partition(index, split, seed, evaluation):
    """Check exact, disjoint membership before any training statistic is fitted."""
    groups = (split.assignments(index) if isinstance(split, CatalogueSplit)
              else split(tuple(index), seed))
    parts = {k: tuple(v) for k, v in groups.items()}
    keys = [key for group in parts.values() for key in group]
    if (parts.keys() != {"train", "validation", "test"} or len(keys) != len(index)
            or set(keys) != index.keys()):
        raise ValueError("Expected exactly one split assignment per key.")
    if not parts["train"] or not parts[evaluation]:
        raise ValueError("Training and evaluation partitions must be nonempty.")
    return MappingProxyType(parts)


def fit_inputs(vector, features, index, parts):
    """Resolve a vector from the training partition before drawing any batches."""
    from jrt.representation import FittedVector

    training = [index[key] for key in parts["train"]]
    means, scales = vector.fit(features, training)
    categories = {name: tuple(sorted({row[name] for row in training}))
                  for name in features if name in vector.one_hot}
    return FittedVector(features, means, scales, categories)


def batches(index, keys, size):
    """Yield a fresh iterator in membership order, including a short final batch."""
    return batched((index[key] for key in keys), size)


@dataclass(frozen=True)
class TrainingBatch:
    """Keep real source keys separate from the padded numerical positions."""

    keys: tuple
    records: tuple[Mapping, ...]
    valid: tuple[bool, ...]


def shuffle():
    """Return a fresh seeded permutation for each explicitly requested epoch."""
    def order(keys, seed, epoch):
        result = list(keys)
        random.Random(f"jrt/train/{seed}/{epoch}").shuffle(result)
        return result

    return order


def training_batches(index, keys, size, *, seed, epoch, order=None):
    """Traverse training keys once and mask the final batch within this epoch."""
    sequence = keys if order is None else order(keys, seed, epoch)
    for group in batched(sequence, size):
        records = tuple(index[key] for key in group)
        valid = (True,) * len(group) + (False,) * (size - len(group))
        yield TrainingBatch(group, records, valid)
