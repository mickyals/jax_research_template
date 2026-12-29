"""Resume an ordered finite stream by occurrence, independently of read-ahead."""

from . import training_batches


class TrainingStream:
    """Prefetch one batch and checkpoint the next unread occurrence.

    Parameters
    ----------
    index : mapping
        Borrowed finite snapshot indexed by source key. Records need not
        repeat the key in a column.
    keys : sequence
        Ordered occurrence keys. The same key can appear more than once.
    size : int
        Maximum real items per batch.
    seed : int or None
        Seed for the supplied pure epoch permutation. Unused without it.
    order : callable, optional
        Derive the order from keys, seed and zero-based epoch.

    Notes
    -----
    A cursor advances on delivery. Recovery rebuilds the same order and
    fetches any pending records by key, without scanning preceding batches.
    Use one active iterator per stream.
    """

    version = 1
    export = False

    def __init__(self, index, keys, size, *, seed, order=None):
        self._index = index
        self._keys = tuple(keys)
        self._size = size
        self._seed = seed
        self._order = order
        self._epoch = self._offset = 0

    def _sequence(self, epoch):
        if self._order is None:
            return self._keys
        return self._order(self._keys, self._seed, epoch)

    def batches(self, epoch):
        """Yield batches from the restored offset, including one masked tail."""
        if epoch != self._epoch:
            raise ValueError("Epoch differs from the training cursor.")
        sequence = self._sequence(epoch)
        batches = training_batches(self._index, sequence[self._offset:], self._size,
                                   seed=self._seed, epoch=epoch)
        pending = next(batches, None)
        while pending is not None:
            current, pending = pending, next(batches, None)
            self._offset += len(current.keys)
            yield current
        self._epoch += 1
        self._offset = 0

    def describe(self):
        """Identify the cursor and the reconstruction scheme for buffered IDs."""
        return {"lifetime": "preparation", "train_writer": "batches", "export": False,
                "dtype": "int", "shape": [], "entries": ["epoch", "offset"],
                "seed": self._seed, "size": self._size, "prefetch": 1,
                "order": "membership" if self._order is None else "seeded epoch permutation"}

    def capture(self):
        """Return coordinates of the first unread occurrence, including lookahead."""
        return {"epoch": self._epoch, "offset": self._offset}

    def check(self, snapshot):
        """Reject a cursor outside a reproducible epoch before taking a batch."""
        if (snapshot.keys() != {"epoch", "offset"}
                or any(type(v) is not int or v < 0 for v in snapshot.values())
                or snapshot["offset"] > len(self._keys)
                or (snapshot["offset"] != len(self._keys) and snapshot["offset"] % self._size)):
            raise ValueError("Invalid training cursor.")

    def restore(self, snapshot):
        """Resume at the next occurrence, independent of the old prefetch buffer."""
        self.check(snapshot)
        self._epoch, self._offset = snapshot["epoch"], snapshot["offset"]
