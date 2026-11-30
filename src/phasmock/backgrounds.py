"""Module containing various background distributions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from phasmock.coordinates import ZVz

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Final

    from optype import numpy as onp


__all__: Final[list[str]] = ["ExponentialAction", "GaussianComponent", "GaussianMixture"]


@dataclass(frozen=True, kw_only=True)
class GaussianComponent:
    """A Gaussian term for the Gaussian mixture background.

    Attributes
    ----------
    weight : float
        The weight relative to other components.
    sigma_z : float
        The standard deviation in z.
    sigma_vz : float
        The standard deviation in Vz.
    mean_z : float
        The mean z which determines the centre in z.
    mean_vz : float
        The mean Vz which determines the centre in Vz.

    """

    weight: float
    sigma_z: float
    sigma_vz: float
    mean_z: float = 0.0
    mean_vz: float = 0.0

    def __post_init__(self) -> None:
        """Validate fields."""
        _validate_positive("weight", self.weight)
        _validate_positive("sigma_z", self.sigma_z)
        _validate_positive("sigma_vz", self.sigma_vz)
        _validate_finite("mean_z", self.mean_z)
        _validate_finite("mean_vz", self.mean_vz)


@dataclass(frozen=True, kw_only=True)
class GaussianMixture:
    """A Gaussian mixture background.

    Attributes
    ----------
    components : Sequence[GaussianComponent]
        The Gaussian components which comprise the Gaussian mixture.

    """

    components: tuple[GaussianComponent, ...]

    def __post_init__(self) -> None:
        """Validate fields."""
        if len(self.components) == 0:
            msg = "Gaussian mixture model must have at least one Gaussian component!"
            raise ValueError(msg)

    def density(self, points: ZVz) -> onp.Array1D[np.float64]:
        """Evaluate the probability density at given points in z-Vz.

        Parameters
        ----------
        points : ZVz
            The points.

        Returns
        -------
        densities : Array1D[f64]
            The probability densities.

        """
        densities = np.zeros((points.vz.size), dtype=np.float64)

        weights = _get_normalised_gaussian_weights(self.components)

        for com, weight in zip(self.components, weights, strict=True):
            u = (points.z - com.mean_z) / com.sigma_z
            v = (points.vz - com.mean_vz) / com.sigma_vz

            current_density = np.exp(-0.5 * (np.square(u) + np.square(v))) / (2.0 * np.pi * com.sigma_z * com.sigma_vz)
            densities += weight * current_density
        return densities

    def sample(self, num_particles: int, *, rng: np.random.Generator | int | None = None) -> ZVz:
        """Sample particles from the Gaussian mixture model.

        Parameters
        ----------
        num_particles : int
            The requested number of particles.
        rng : np.random.Generator | int | None
            A numpy RNG or a seed for the default RNG. If `None` is given an unseeded generator will be created.

        Returns
        -------
        points : ZVz
            The sampled points.

        """
        _rng: np.random.Generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        weights = _get_normalised_gaussian_weights(self.components)
        mean_z: onp.Array1D[np.float64] = np.array([com.mean_z for com in self.components], dtype=np.float64)
        mean_vz: onp.Array1D[np.float64] = np.array([com.mean_vz for com in self.components], dtype=np.float64)
        sigma_z: onp.Array1D[np.float64] = np.array([com.sigma_z for com in self.components], dtype=np.float64)
        sigma_vz: onp.Array1D[np.float64] = np.array([com.sigma_vz for com in self.components], dtype=np.float64)

        indices: onp.Array1D[np.int64] = _rng.choice(len(self.components), size=num_particles, p=weights)

        z = _rng.normal(loc=mean_z[indices], scale=sigma_z[indices])
        vz = _rng.normal(loc=mean_vz[indices], scale=sigma_vz[indices])

        return ZVz(z=z, vz=vz)


def _get_normalised_gaussian_weights(components: Sequence[GaussianComponent]) -> onp.Array1D[np.float64]:
    """Calculate the normalised weights for a series of Gaussian components.

    Parameters
    ----------
    components : Sequence[GaussianComponent]
        The components.

    Returns
    -------
    weights : Array1D[f64]
        The normalised weights.

    """
    weights: onp.Array1D[np.float64] = np.array([com.weight for com in components], dtype=np.float64)
    weights /= np.max(weights)
    weights /= np.sum(weights)
    if np.any(~np.isfinite(weights)):
        msg = "Weights must be all finite."
        raise ValueError(msg)
    return weights


@dataclass(frozen=True, kw_only=True)
class ExponentialAction:
    """An exponential action background.

    Jz follows an approximately exponential distribution, assuming the other actions are fixed.

    Attributes
    ----------
    scale : float
        The scale of the distribution which is equal to the mean Jz.

    """

    scale: float

    def __post_init__(self) -> None:
        """Validate fields."""
        _validate_positive("scale", self.scale)

    def density(self, jz: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
        """Evaluate the probability density at the given actions Jz.

        Parameters
        ----------
        jz : Array1D[f64]
            The vertical actions.

        Returns
        -------
        densities : Array1D[f64]
            The probability densities.

        """
        densities = np.zeros((jz.size), dtype=np.float64)
        mask = jz >= 0.0
        densities[mask] = 1.0 / self.scale * np.exp(-jz[mask] / self.scale)
        return densities

    def sample(self, num_particles: int, *, rng: np.random.Generator | int | None = None) -> onp.Array1D[np.float64]:
        """Sample particles from the exponential action distribution.

        Parameters
        ----------
        num_particles : int
            The requested number of particles.
        rng : np.random.Generator | int | None
            A numpy RNG or a seed for the default RNG. If `None` is given an unseeded generator will be created.

        Returns
        -------
        jz : Array1D[f64]
            The sampled actions.

        """
        _rng: np.random.Generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        jz: onp.Array1D[np.float64] = _rng.exponential(scale=self.scale, size=num_particles)
        return jz


def _validate_positive(name: str, value: float) -> None:
    """Validate `name` is positive and finite.

    Parameters
    ----------
    name : str
        The name of the value.
    value : float
        The value to check.

    """
    if not (value > 0.0) or not np.isfinite(value):
        msg = f"{name} must be positive and finite!"
        raise ValueError(msg)


def _validate_nonnegative(name: str, value: float) -> None:
    """Validate `name` is non-negative.

    Parameters
    ----------
    name : str
        The name of the value.
    value : float
        The value to check.

    """
    if not (value >= 0.0) or not np.isfinite(value):
        msg = f"{name} must be non-negative!"
        raise ValueError(msg)


def _validate_finite(name: str, value: float) -> None:
    """Validate `name` is finite.

    Parameters
    ----------
    name : str
        The name of the value.
    value : float
        The value to check.

    """
    if not np.isfinite(value):
        msg = f"{name} must be finite!"
        raise ValueError(msg)
