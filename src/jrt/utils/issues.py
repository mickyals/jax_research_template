"""Diagnostics shared by declaration checks and host execution."""

from dataclasses import dataclass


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
