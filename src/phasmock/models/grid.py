"""Module containing classes and routines to implement grid sampling."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from phasmock._validation import (
    validate_array_finite,
    validate_array_nonnegative,
    validate_bin_edges,
    validate_positive,
)
from phasmock.catalogue import ParticleCatalogue
from phasmock.coordinates import Points

if TYPE_CHECKING:
    from typing import Final

    from optype import numpy as onp


__all__: Final[list[str]] = ["ModelGrid"]


class ModelGrid[P: Points]:
    """An interface to sample particles from a discrete grid.

    Attributes
    ----------
    density : Array2D[f64]
        The evaluated density at the grid centres.
    first_edges : Array1D[f64]
        The bin edges along the first axis.
    second_edges : Array1D[f64]
        The bin edges along the second axis.
    point_type : type[P]
        The supported point type.

    """

    def __init__(
        self,
        *,
        density: onp.Array2D[np.float64],
        first_edges: onp.Array1D[np.float64],
        second_edges: onp.Array1D[np.float64],
        point_type: type[P],
    ) -> None:
        """Validate the grid and compute its bin probabilities."""
        self._density: Final[onp.Array2D[np.float64]] = density.copy()
        self._first_edges: Final[onp.Array1D[np.float64]] = first_edges.copy()
        self._second_edges: Final[onp.Array1D[np.float64]] = second_edges.copy()
        self._point_type: Final[type[P]] = point_type

        first_widths = validate_bin_edges("first_edges", self._first_edges)
        second_widths = validate_bin_edges("second_edges", self._second_edges)

        expected_shape = (self._second_edges.size - 1, self._first_edges.size - 1)
        if self._density.shape != expected_shape:
            msg = f"`density` must have shape {expected_shape}, got {self._density.shape}."
            raise ValueError(msg)

        flat_density = self._density.ravel()
        validate_array_finite("density", flat_density)
        validate_array_nonnegative("density", flat_density)
        masses, total_mass = self._bin_masses(first_widths, second_widths)
        self._bin_probabilities = masses / total_mass

        # Keep the cached probabilities tied to the grid that produced them.
        for array in (self._density, self._first_edges, self._second_edges, self._bin_probabilities):
            array.setflags(write=False)

    @property
    def density(self) -> onp.Array2D[np.float64]:
        """Array2D[f64]: The evaluated density at the grid centres."""
        return self._density

    @property
    def first_edges(self) -> onp.Array1D[np.float64]:
        """Array1D[f64]: The bin edges along the first axis."""
        return self._first_edges

    @property
    def second_edges(self) -> onp.Array1D[np.float64]:
        """Array1D[f64]: The bin edges along the second axis."""
        return self._second_edges

    @property
    def point_type(self) -> type[P]:
        """type[P]: The supported point type."""
        return self._point_type

    def _bin_masses(
        self, first_widths: onp.Array1D[np.float64], second_widths: onp.Array1D[np.float64]
    ) -> tuple[onp.Array1D[np.float64], np.float64]:
        """Calculate bin masses while validating fields.

        Parameters
        ----------
        first_widths : Array1D[f64]
            The validated bin widths along the first axis.
        second_widths : Array1D[f64]
            The validated bin widths along the second axis.

        Returns
        -------
        masses : Array1D[f64]
            The masses for each bin, flattened from a 2D array.
        total_mass : float
            The total mass over all bins.

        """
        with np.errstate(over="ignore", invalid="ignore"):
            areas = second_widths[:, None] * first_widths[None, :]
            masses = (self.density * areas).ravel()
            total_mass = np.sum(masses)

        validate_array_finite("bin masses", masses)
        validate_positive("total bin mass", total_mass)
        return masses, total_mass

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
        particles : ParticleCatalogue[P]
            The sampled particle catalogue.

        """
        _rng: np.random.Generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        flat_indices = _rng.choice(self.density.size, size=num_particles, p=self._bin_probabilities)
        row, col = np.unravel_index(flat_indices, self.density.shape)

        first = _rng.uniform(self.first_edges[col], self.first_edges[col + 1])
        second = _rng.uniform(self.second_edges[row], self.second_edges[row + 1])

        return ParticleCatalogue(points=self.point_type.make(first, second))
