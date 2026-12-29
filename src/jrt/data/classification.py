"""Prepare keyed observations and class targets on the host."""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field

from jrt.datamodel import Table
from jrt.datamodel.access import BoundTable, _identifier
from jrt.representation import ClassIndex

from . import CatalogueSplit, TrainingBatch, partition, snapshot
from .stream import TrainingStream


def class_batches():
    """Resolve class batches once the study supplies its bound inputs."""
    return ClassBatches


@dataclass(frozen=True, eq=False)
class ClassBatches:
    """Prepare classification batches from one bound quantitative attribute.

    Parameters
    ----------
    source : BoundTable
        Native or viewed items with one explicit sortable key.
    inputs : sequence of str
        One scalar or indexed attribute in its declared axis order.
    classes : ClassIndex
        The reference vocabulary in logit order.
    split : CatalogueSplit
        Membership field outside the inputs.
    reference : str
        Name of the scalar class label.
    evaluation : {"train", "validation", "test"}
        Require this partition and the training partition to be nonempty.
    key : sequence of str, optional
        Check the requested answer key against the source key.

    Notes
    -----
    One projected scan supplies immutable records. Each stream owns its
    cursor. Counts follow catalogue order and include absent classes.
    """

    source: InitVar[BoundTable]
    inputs: tuple[str, ...]
    description: Table = field(init=False, repr=False)
    classes: ClassIndex
    split: InitVar[CatalogueSplit]
    reference: str = field(kw_only=True)
    evaluation: str = field(kw_only=True)
    key: tuple | None = field(default=None, kw_only=True)
    part: str = field(init=False)
    partitions: Mapping = field(init=False, repr=False)
    coverage: Mapping = field(init=False)
    _index: Mapping = field(init=False, repr=False)

    def __post_init__(self, source, split):
        if not isinstance(source, BoundTable):
            raise TypeError("Supply a bound table.")
        declaration = source.description
        if len(declaration.key_names) != 1:
            raise ValueError("Expected one explicit item key.")
        if self.key is not None and (not isinstance(self.key, (list, tuple))
                                     or tuple(self.key) != declaration.key_names):
            raise ValueError(f"Expected item key {declaration.key_names!r}, got {self.key!r}.")
        identifier, = declaration.key_names
        if not isinstance(self.inputs, (list, tuple)) or len(self.inputs) != 1:
            raise ValueError("Expected one channel per item.")
        channel, = self.inputs
        attribute = declaration.attributes.get(channel)
        if channel == identifier or attribute is None or attribute.value_type != "quantitative":
            raise ValueError(f"Expected a quantitative input for {channel!r}.")
        if (self.reference in (identifier, channel)
                or declaration.attributes.get(self.reference) != self.classes.attribute):
            raise ValueError("Class mapping must match a separate reference attribute.")
        if not isinstance(split, CatalogueSplit):
            raise TypeError("Supply a catalogue split for items.")
        if self.evaluation not in ("train", "validation", "test"):
            raise ValueError(f"Unknown evaluation partition {self.evaluation!r}.")
        name = split.partition
        membership = declaration.attributes.get(name)
        if (name in (identifier, self.reference, channel) or membership is None
                or membership.axes or membership.value_type != "categorical"):
            raise ValueError("Expected a separate categorical partition field.")

        index = snapshot(source, (identifier, channel, self.reference, name))
        object.__setattr__(self, "inputs", (channel,))
        object.__setattr__(self, "description", declaration)
        parts = partition(index, split, seed=None, evaluation=self.evaluation)
        counts = self.classes.coverage(index[k][self.reference] for k in parts["train"])
        object.__setattr__(self, "key", declaration.key_names)
        object.__setattr__(self, "part", source.name)
        object.__setattr__(self, "partitions", parts)
        object.__setattr__(self, "coverage", counts)
        object.__setattr__(self, "_index", index)

    def stream(self, split, size, *, keys=None) -> TrainingStream:
        """Start a fresh ordered stream over one partition.

        Parameters
        ----------
        split : {"train", "validation", "test"}
            Use the selected membership in sorted key order.
        size : int
            Positive number of numerical positions per block.
        keys : list or tuple, optional
            Override the traversal with occurrences from this partition.
            Repeats keep their own positions and do not change coverage.
        """
        if type(size) is not int or size < 1:
            raise ValueError("Expected a positive integer batch size.")
        members = self.partitions[split]
        if keys is None:
            keys = members
        else:
            if not isinstance(keys, (list, tuple)):
                raise TypeError("Supply an ordered list or tuple of item keys.")
            identifier, = self.key
            allowed = set(map(_identifier, members))
            for key in keys:
                self.description.attributes[identifier].check(key)
                if _identifier(key) not in allowed:
                    raise KeyError(f"Unknown {identifier} {key!r} in {split!r}.")
        return TrainingStream(self._index, keys, size, seed=None)

    def arrays(self, batch: TrainingBatch):
        """Materialise independent NumPy arrays for one batch from this reader.

        Returns
        -------
        inputs, targets, valid : tuple of numpy.ndarray
            Unscaled float32 inputs ``(B, *input_shape)``, int32 logit
            positions (B,) and Boolean validity (B,). B includes padding.
            Padded slots contain zeros and have no entry in ``batch.keys``.
            A real zero target is valid when its mask is true.
        """
        import numpy as np

        n, size = len(batch.keys), len(batch.valid)
        if (not 0 < n <= size or len(batch.records) != n
                or any(type(flag) is not bool for flag in batch.valid)
                or any(batch.valid[n:])):
            raise ValueError("Misaligned item keys, records or padding mask.")
        identifier, = self.key
        channel, = self.inputs
        inputs = np.zeros((size, *self.description.attribute_shape(channel)), dtype=np.float32)
        targets = np.zeros(size, dtype=np.int32)
        with np.errstate(over="raise", invalid="raise"):
            for i, (key, row) in enumerate(zip(batch.keys, batch.records)):
                if (self._index.get(key) is not row
                        or _identifier(key) != _identifier(row[identifier])):
                    raise ValueError(f"Misaligned item record for {key!r} at position {i}.")
                try:
                    inputs[i] = row[channel]
                except (FloatingPointError, OverflowError, TypeError) as error:
                    raise ValueError(f"Invalid float32 {channel} for {key!r}.") from error
                targets[i] = self.classes.encode(row[self.reference])
        return inputs, targets, np.asarray(batch.valid)
