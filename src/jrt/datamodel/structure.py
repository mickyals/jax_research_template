"""Define the validation contract for relationships among items."""

from abc import ABC, abstractmethod
from collections.abc import Mapping

from . import itemset, spec


class Structure(ABC):
    """Base class for declarations that relate items in a catalogue.

    Subclasses check their own fields at construction and implement
    ``validate`` for checks that require named specs and item sets.
    The base class stores no catalogue state.

    Examples
    --------
    A custom structure can require a quantitative height for each station.

    >>> from jrt.datamodel.itemset import ItemSet
    >>> from jrt.datamodel.model import Model
    >>> from jrt.datamodel.spec import Spec
    >>> class StationHeights(Structure):
    ...     def validate(self, specs, items):
    ...         if "stations" not in items or "height" not in items["stations"].membership:
    ...             raise ValueError("Stations must have a height.")
    ...         if specs["height"].value_type != "quantitative":
    ...             raise ValueError("Height must be quantitative.")
    >>> model = Model(
    ...     specs={"id": Spec("categorical"), "height": Spec("quantitative", unit="m")},
    ...     items={"stations": ItemSet(key=["id"], variables=["height"])},
    ... )
    >>> StationHeights().validate(model.specs, model.items)
    """

    @abstractmethod
    def validate(
        self, specs: Mapping[str, spec.Spec], items: Mapping[str, itemset.ItemSet]
    ) -> None:
        """Check this declaration against a structured catalogue without reading data.

        Parameters
        ----------
        specs : mapping of str to Spec
            Read-only variable declarations in catalogue order.
        items : mapping of str to ItemSet
            Named item sets whose membership has been checked against ``specs``.

        Returns
        -------
        None
            The declaration is compatible with the supplied catalogue.

        Raises
        ------
        ValueError
            If a required reference is missing or incompatible.

        Notes
        -----
        Implementations leave both mappings unchanged on success and failure.
        Use them only for the duration of this check.
        """
