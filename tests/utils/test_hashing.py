"""Test the fingerprints used to compare research inputs."""

import pytest

from jrt.utils.hashing import fingerprint, sha256_file


# ---------------------------------------------------------------------------
# Configuration fingerprints
# ---------------------------------------------------------------------------

def test_fingerprint_is_invariant_to_dictionary_key_order():
    """Reordering keys at the root or inside a model leaves the settings unchanged."""
    # Arrange
    original = {"model": {"width": 128, "depth": 4}, "seed": 42}
    reordered = {"seed": 42, "model": {"depth": 4, "width": 128}}

    # Act
    original_digest = fingerprint(original)
    reordered_digest = fingerprint(reordered)

    # Assert
    assert original_digest == reordered_digest
    # Canonicalisation must leave the caller's insertion order intact.
    assert list(reordered) == ["seed", "model"]
    assert list(original["model"]) == ["width", "depth"]


def test_fingerprint_changes_with_a_model_setting():
    """Hash the values as well as the names of the settings."""
    assert fingerprint({"width": 128}) != fingerprint({"width": 256})


def test_fingerprint_preserves_layer_order():
    """An encoder and its reversed sequence of widths have different identities."""
    encoder = {"layers": [128, 64, 32]}
    decoder = {"layers": [32, 64, 128]}

    assert fingerprint(encoder) != fingerprint(decoder)


def test_fingerprint_matches_known_utf8_digest():
    """Pin the exact JSON bytes, including the degree sign, and the SHA-256 algorithm."""
    # Calculated independently with: printf '%s' '{"unit":"°C","value":20}' | sha256sum
    expected = "79d92a05be64142555a9f127c2e365aceb00c56cdced02dc77e1b86c3d3d0f92"

    assert fingerprint({"value": 20, "unit": "°C"}) == expected


# ---------------------------------------------------------------------------
# Inputs that cannot be represented faithfully in JSON
# ---------------------------------------------------------------------------

def test_fingerprint_rejects_nonfinite_numbers():
    """Python can emit NaN by default, but JSON has no such number."""
    with pytest.raises(ValueError):
        fingerprint({"weight": float("nan")})


def test_fingerprint_rejects_non_string_keys_in_nested_settings():
    """JSON would silently turn channel index 1 into the string key "1"."""
    with pytest.raises(TypeError, match="string"):
        fingerprint({"channels": [{1: "temperature"}]})


# ---------------------------------------------------------------------------
# Source file fingerprints
# ---------------------------------------------------------------------------

def test_sha256_file_hashes_exact_bytes(tmp_path):
    """Preserve binary data and Windows line endings without text decoding."""
    path = tmp_path / "observations.bin"
    path.write_bytes(b"\x00\xff\r\n")
    # Calculated independently with: printf '\000\377\015\012' | sha256sum
    expected = "e9489f37fb3051e9efa1dc916004d7274e7b63975e3209708947267f2393a9be"

    assert sha256_file(path) == expected
    renamed = path.rename(tmp_path / "copy.bin")
    assert sha256_file(renamed) == expected
    renamed.write_bytes(b"updated")
    assert sha256_file(renamed) != expected


def test_sha256_file_reports_missing_input(tmp_path):
    """A missing source must never receive an empty file's fingerprint."""
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "missing.nc")
