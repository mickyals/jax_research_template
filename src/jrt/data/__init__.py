"""Bind finite keyed housing snapshots and iterate their partitions."""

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

from jrt.datamodel import Attribute, Dataset, Table, rows
from jrt.utils.hashing import fingerprint


def availability(source, path):
    """Describe recovery prerequisites without opening a source or taking a row."""
    if path is not None:
        return "Reopen the CSV and verify the original inputs by key."
    if source is None:
        return "Supply rows at preparation. Recovery depends on the source."
    if isinstance(source, Iterator):
        return "One-use stream. Regeneration requires a separate copy of the inputs."
    if isinstance(source, Sequence):
        return "Resupply the original rows. JRT keeps no copy after cleanup."
    return "Replay unverified. Preserve a separate copy of the inputs."


def number(value, name, *, csv_text=False):
    """Require a concrete finite numerical value in the declared units."""
    if not (csv_text and isinstance(value, str)) and (
            isinstance(value, bool) or not isinstance(value, Real)):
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


def project(records, fields, bindings, *, csv_text=False, categorical=()):
    """Copy selected columns into logical coordinates, rejecting repeated keys."""
    if hasattr(records, "__dask_graph__"):
        raise TypeError("Supply concrete rows. The housing reader is in-memory.")
    columns = {name: bindings.get(name, name) for name in ("house_id", *fields)}
    if len(set(columns.values())) != len(columns):
        raise ValueError("Each logical field requires a distinct source column.")
    result = {}
    for index, record in enumerate(records):
        if csv_text and (None in record or None in record.values()):
            raise ValueError(f"Row {index} does not match the CSV header.")
        if not isinstance(record, Mapping):
            raise ValueError(f"Row {index} must be a mapping.")
        for name, column in columns.items():
            if column not in record:
                raise MissingColumn(index, name, column)
        key = record[columns["house_id"]]
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError(f"Row {index} has a missing or duplicate house_id.")
        result[key] = {"house_id": key, **{
            name: (_category(record[columns[name]], name) if name in categorical
                   else number(record[columns[name]], name, csv_text=csv_text))
            for name in fields
        }}
    return result


def digest(index, keys, fields):
    """Fingerprint logical values by key independently of storage order."""
    return fingerprint([(key, {name: index[key][name] for name in fields})
                        for key in sorted(keys)])


@dataclass(frozen=True)
class Housing:
    """Read a UTF-8 CSV or a caller-supplied iterable into an owned snapshot."""

    path: str | None = None

    def read(self, source, base_dir, features, reference, bindings, *, categorical=()):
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
            index = project(source, fields, bindings, csv_text=self.path is not None,
                            categorical=categorical)

        attributes = {"house_id": Attribute("categorical", meaning="House identifier")}
        units = {"area": "m²", "age": "year", "bedrooms": "count", reference: "CAD"}
        for name in fields:
            if name in categorical:
                attributes[name] = Attribute("categorical", meaning=name)
            else:
                attributes[name] = Attribute("quantitative", meaning=name, unit=units.get(name))
        catalogue = Dataset(availability="static", parts={
            "houses": Table("One record per house", attributes, key=("house_id",)),
        })
        catalogue.bind(houses=rows(index.values())).check()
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
        raise ValueError("Expected exactly one split assignment per house.")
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

    keys: tuple[str, ...]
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
    for records in batches(index, sequence, size):
        valid = (True,) * len(records) + (False,) * (size - len(records))
        yield TrainingBatch(tuple(row["house_id"] for row in records), records, valid)
