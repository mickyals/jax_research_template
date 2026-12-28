"""Describe mappings independently of the data reader and numerical backend."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Representation:
    """Associate one input mapping and optional target transforms with a study.

    Notes
    -----
    The experiment supplies read-only selectors. Each target name refers to
    one request. Omission preserves the reference in its declared space.
    No transform is fitted or applied here.
    """

    inputs: Mapping
    targets: Mapping[str, Mapping]

    def target_for(self, request: str) -> Mapping | None:
        """Return the declared transform or None for an unchanged reference."""
        return self.targets.get(request)
