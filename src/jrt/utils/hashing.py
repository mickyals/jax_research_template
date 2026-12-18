"""Compute reproducible SHA-256 fingerprints for research inputs."""

import hashlib
import json
from pathlib import Path


def _check_keys(value: object) -> None:
    """Prevent JSON from silently converting keys such as 1 to '1'."""
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON dictionary keys must be strings, got {key!r}.")
            _check_keys(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_keys(child)


def fingerprint(obj: object) -> str:
    """Fingerprint a JSON-compatible value for comparison across runs.

    Parameters
    ----------
    obj : object
        A JSON-compatible value with string dictionary keys and finite
        numbers. Dictionary key order is irrelevant at every level.
        List order is significant.

    Returns
    -------
    str
        The SHA-256 digest as 64 lowercase hexadecimal characters.

    Raises
    ------
    TypeError
        If a dictionary key is not a string or a value cannot be encoded as JSON.
    ValueError
        If a number is NaN or infinite.

    Notes
    -----
    For the same inputs, reordering dictionary keys at any depth preserves
    the digest. Sequence order is significant. Serialisation leaves the
    caller's containers unchanged and retains no state between calls.

    The caller decides which numbers are equivalent. For example, convert
    a pressure field to its declared type before fingerprinting a data model.

    Examples
    --------
    >>> settings = {"width": 128, "depth": 4}
    >>> fingerprint(settings) == fingerprint({"depth": 4, "width": 128})
    True
    >>> fingerprint({"pressure": 1000}) == fingerprint({"pressure": 1000.0})
    False
    """
    _check_keys(obj)

    # Sort keys at every level and omit formatting spaces. List order stays intact.
    canonical_json = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    # SHA-256 operates on bytes. Store the digest as text in experiment records.
    payload = canonical_json.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute a SHA-256 fingerprint of a file's exact bytes.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a source file. Keep its contents stable while hashing.

    Returns
    -------
    str
        The 64-character lowercase hexadecimal digest. Renaming the file
        preserves the digest if its contents stay the same.

    Raises
    ------
    OSError
        If the file cannot be opened or read, including FileNotFoundError
        for a missing file.

    Notes
    -----
    Only file bytes contribute to the digest. The path, timestamps and
    chunk boundaries have no effect. Each call reads the file anew.

    Examples
    --------
    The space after the colon belongs to the file. Re-encoding the same
    settings with ``fingerprint`` omits that space.

    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as folder:
    ...     path = Path(folder) / "settings.json"
    ...     _ = path.write_bytes(b'{"width": 128}')
    ...     sha256_file(path) == fingerprint({"width": 128})
    False
    """
    # Binary mode preserves line endings. file_digest reads the file in chunks.
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()
