"""Representations of catalogues of particles, generated from the mock data generator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Final


__all__: Final[list[str]] = ["ParticleCatalogue"]


@dataclass(frozen=True, kw_only=True)
class ParticleCatalogue[P]:
    """Mock data catalogue of particles.

    Attributes
    ----------
    points : Points
        The points/coordinates of the particles in some representation.

    """

    points: P

    def transform[Q](self, converter: Callable[[P], Q]) -> ParticleCatalogue[Q]:
        """Transform the catalogue from one representation to another given a transformation function.

        Parameters
        ----------
        converter : Callable[[P], Q]
            A function that can convert points in P to points in Q.

        Returns
        -------
        catalogue : ParticleCatalogue[Q]
            The new catalogue with points in Q.

        """
        return ParticleCatalogue(points=converter(self.points))
