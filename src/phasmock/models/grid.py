"""Module containing classes and routines to implement grid sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from phasmock.catalogue import ParticleCatalogue
from phasmock.coordinates import Points

if TYPE_CHECKING:
    from typing import Final

    from optype import numpy as onp


__all__: Final[list[str]] = ["ModelGrid"]


@dataclass(frozen=True, kw_only=True)
class ModelGrid[P: Points]:
    density: onp.Array2D[np.float64]
    first_edges: onp.Array1D[np.float64]
    second_edges: onp.Array1D[np.float64]
    point_type: type[P]

    def sample(self, num_particles: int, *, rng: np.random.Generator | int | None = None) -> ParticleCatalogue[P]:
        """Sample particles from the model.

        Parameters
        ----------
        num_particles : int
            The requested number of particles.
        rng : np.random.Generator | int | None
            A numpy RNG or a seed for the default RNG. If `None` is given an unseeded generator will be created.

        Returns
        -------
        points : P
            The sampled points.

        """
        _rng: np.random.Generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        areas = np.diff(self.second_edges)[:, None] * np.diff(self.first_edges)[None, :]
        masses = self.density * areas
        total_mass = np.sum(masses)
        bin_probability = masses / total_mass

        flat_indices = _rng.choice(self.density.size, size=num_particles, p=bin_probability.ravel())
        row, col = np.unravel_index(flat_indices, self.density.shape)

        first = _rng.uniform(self.first_edges[col], self.first_edges[col + 1])
        second = _rng.uniform(self.second_edges[row], self.second_edges[row + 1])

        return ParticleCatalogue(points=self.point_type.make(first, second))
