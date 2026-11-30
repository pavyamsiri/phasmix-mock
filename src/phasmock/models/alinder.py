"""Alinder et al. 2023 based models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import numpy as np
from scipy import special

from phasmock._sampling import sample_selected, selection_probabilities
from phasmock._validation import (
    validate_bin_edges,
    validate_finite,
    validate_nonnegative,
    validate_positive,
    validate_unit_factor,
)
from phasmock.catalogue import ParticleCatalogue
from phasmock.coordinates import ActionAngle, Points, ZVz
from phasmock.models.grid import ModelGrid

if TYPE_CHECKING:
    from typing import Final

    from optype import numpy as onp

    from phasmock.backgrounds import ExponentialAction, GaussianMixture
    from phasmock.selection import Selection


__all__: Final[list[str]] = ["Alinder", "AlinderSpiral"]


@dataclass(frozen=True, kw_only=True)
class AlinderSpiral:
    """A phase spiral model from Alinder et al. 2023.

    Except for the scale factor which is incorporated in another layer.

    Attributes
    ----------
    alpha : float
        The spiral amplitude.
    b : float
        The linear winding amplitude.
    c : float
        The quadratic winding amplitude.
    theta0 : float
        The angle offset in radians.
    rho : float
        The flattening function distance in phase radius units.
    winding : -1 or +1
        The winding direction i.e., the sign of phi_s(r).
    flattening_strength : float
        The strength of the flattening in phase radius units.

    """

    alpha: float
    b: float
    c: float
    theta0: float
    rho: float
    winding: Literal[-1, 1] = 1
    flattening_strength: float = 0.1

    def __post_init__(self) -> None:
        """Validate fields."""
        validate_positive("b", self.b)
        validate_positive("flattening_strength", self.flattening_strength)

        validate_unit_factor("alpha", self.alpha)
        validate_nonnegative("c", self.c)
        validate_nonnegative("rho", self.rho)

        validate_finite("theta0", self.theta0)

        if self.winding not in (-1, 1):
            msg = "`winding` must be either -1 or 1."
            raise ValueError(msg)

    def modulation(self, radius: onp.Array1D[np.float64], angle: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
        """Calculate the spiral perturbation.

        Parameters
        ----------
        radius : Array1D[f64]
            The radii.
        angle : Array1D[f64]
            The angles.

        Returns
        -------
        modulation : Array1D[f64]
            The perturbation.

        """
        phase = self._spiral_phase(radius)
        flattening = special.expit((radius - self.rho) / self.flattening_strength)
        return 1.0 + self.alpha * flattening * np.cos(self.winding * angle - phase - self.theta0)

    @property
    def upper_bound(self) -> float:
        """float: The upper modulation bound."""
        return 1.0 + self.alpha

    def _spiral_phase(self, radius: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
        """Compute the phase angle of the spiral phi_s(r).

        Parameters
        ----------
        radius : Array1D[f64]
            The phase distance.

        Returns
        -------
        phase : Array1D[f64]
            The spiral phase in radians.

        """
        # phi_s(r) = (-b/2c + sqrt((b/2c)^2 + r/c))
        if self.c != 0.0:
            half_b_over_c = 0.5 * self.b / self.c
            phase = -half_b_over_c + np.sqrt(half_b_over_c**2 + radius / self.c)
        # phi_s(r) = r / b
        else:
            phase = radius / self.b
        return phase


@runtime_checkable
class _AlinderVariant[P: Points](Protocol):
    """Internal protocol to act as a unified interface for z-Vz and Xz-Yz spirals."""

    @property
    def point_type(self) -> type[P]:
        """type[P]: The supported point type."""
        ...

    def density(self, points: P) -> onp.Array1D[np.float64]:
        """Evaluate the density at the points.

        Parameters
        ----------
        points : P
            The points to evaluate at.

        Returns
        -------
        density : Array1D[f64]
            The density at the given points.

        """
        ...

    def sample(self, num_particles: int, *, rng: np.random.Generator | int | None = None, max_retries: int | None = None) -> P:
        """Sample particles from the model.

        Parameters
        ----------
        num_particles : int
            The requested number of particles.
        rng : np.random.Generator | int | None
            A numpy RNG or a seed for the default RNG. If `None` is given an unseeded generator will be created.
        max_retries : int | None
            The maximum number of proposal batches, including the initial batch.
            If `None` is given, the number of batches is unlimited.

        Returns
        -------
        points : P
            The sampled points.

        """
        ...


@dataclass(frozen=True, kw_only=True)
class _AlinderZVz:
    """The Alinder phase spiral model in z-Vz.

    Attributes
    ----------
    spiral : AlinderSpiral
        The Alinder spiral component.
    background : GaussianMixture
        The Gaussian mixture background.
    scale_factor : float
        The scale factor.
    point_type : type[ZVz]
        The supported point type.

    """

    spiral: AlinderSpiral
    background: GaussianMixture
    scale_factor: float
    point_type: type[ZVz] = ZVz

    def __post_init__(self) -> None:
        """Validate fields."""
        validate_positive("scale_factor", self.scale_factor)

    def modulation(self, points: ZVz) -> onp.Array1D[np.float64]:
        """Calculate the spiral perturbation.

        Parameters
        ----------
        points : ZVz
            The points in z-Vz.

        Returns
        -------
        modulation : Array1D[f64]
            The perturbation.

        """
        radius = np.hypot(points.z, points.vz / self.scale_factor)
        angles = np.arctan2(points.vz / self.scale_factor, points.z)
        return self.spiral.modulation(radius, angles)

    def density(self, points: ZVz) -> onp.Array1D[np.float64]:
        """Evaluate the density at the points.

        Parameters
        ----------
        points : ZVz
            The points to evaluate at.

        Returns
        -------
        density : Array1D[f64]
            The density at the given points.

        """
        return self.background.density(points) * self.modulation(points)

    def sample(self, num_particles: int, *, rng: np.random.Generator | int | None = None, max_retries: int | None = None) -> ZVz:
        """Sample particles from the model.

        Parameters
        ----------
        num_particles : int
            The requested number of particles.
        rng : np.random.Generator | int | None
            A numpy RNG or a seed for the default RNG. If `None` is given an unseeded generator will be created.
        max_retries : int | None
            The maximum number of proposal batches, including the initial batch.
            If `None` is given, the number of batches is unlimited.

        Returns
        -------
        points : ZVz
            The sampled points.

        """
        if max_retries is not None:
            validate_nonnegative("max_retries", max_retries)
        _rng: np.random.Generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        z: onp.Array1D[np.float64] = np.empty(num_particles, dtype=np.float64)
        vz: onp.Array1D[np.float64] = np.empty(num_particles, dtype=np.float64)

        remaining = np.arange(num_particles)

        num_trials: int = 0
        while remaining.size > 0:
            if max_retries is not None and num_trials >= max_retries:
                msg = f"Accepted {num_particles - remaining.size} of {num_particles} z-Vz pairs after {num_trials} trials."
                raise RuntimeError(msg)
            proposal = self.background.sample(remaining.size, rng=_rng)
            probability = self.modulation(proposal) / self.spiral.upper_bound
            accepted = _rng.random(remaining.size) < probability

            z[remaining[accepted]] = proposal.z[accepted]
            vz[remaining[accepted]] = proposal.vz[accepted]
            remaining = remaining[~accepted]

            num_trials += 1
        return ZVz(z=z, vz=vz)


@dataclass(frozen=True, kw_only=True)
class _AlinderActionAngle:
    """The Alinder phase spiral model in action-angle coordinates.

    Attributes
    ----------
    spiral : AlinderSpiral
        The Alinder spiral component.
    background : ExponentialAction
        The background distribution in Jz.
    point_type : type[ActionAngle]
        The supported point type.

    """

    spiral: AlinderSpiral
    background: ExponentialAction
    point_type: type[ActionAngle] = ActionAngle

    def modulation(self, points: ActionAngle) -> onp.Array1D[np.float64]:
        """Calculate the spiral perturbation.

        Parameters
        ----------
        points : ActionAngle
            The action-angle coordinates.

        Returns
        -------
        modulation : Array1D[f64]
            The perturbation.

        """
        return self.spiral.modulation(np.sqrt(points.jz), points.thetaz)

    def density(self, points: ActionAngle) -> onp.Array1D[np.float64]:
        """Evaluate the density at the points.

        Parameters
        ----------
        points : ActionAngle
            The points to evaluate at.

        Returns
        -------
        density : Array1D[f64]
            The density at the given points.

        """
        return 0.5 * self.background.density(points.jz) * self.modulation(points) / np.pi

    def sample(
        self, num_particles: int, *, rng: np.random.Generator | int | None = None, max_retries: int | None = None
    ) -> ActionAngle:
        """Sample particles from the model.

        Parameters
        ----------
        num_particles : int
            The requested number of particles.
        rng : np.random.Generator | int | None
            A numpy RNG or a seed for the default RNG. If `None` is given an unseeded generator will be created.
        max_retries : int | None
            The maximum number of proposal batches, including the initial batch.
            If `None` is given, the number of batches is unlimited.

        Returns
        -------
        points : ActionAngle
            The sampled points.

        """
        if max_retries is not None:
            validate_nonnegative("max_retries", max_retries)
        _rng: np.random.Generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        jz: onp.Array1D[np.float64] = self.background.sample(num_particles, rng=_rng)
        thetaz: onp.Array1D[np.float64] = np.empty(num_particles, dtype=np.float64)

        radius = np.sqrt(jz)

        remaining = np.arange(num_particles)

        num_trials: int = 0
        while remaining.size > 0:
            if max_retries is not None and num_trials >= max_retries:
                msg = f"Accepted {num_particles - remaining.size} of {num_particles} angles after {num_trials} trials."
                raise RuntimeError(msg)
            proposal = _rng.uniform(0.0, 2 * np.pi, size=remaining.size)

            probability = self.spiral.modulation(radius[remaining], proposal) / self.spiral.upper_bound

            accepted = _rng.random(remaining.size) < probability

            thetaz[remaining[accepted]] = proposal[accepted]
            remaining = remaining[~accepted]
            num_trials += 1

        return ActionAngle(jz=jz, thetaz=thetaz)


@dataclass(frozen=True, kw_only=True)
class Alinder[P: Points]:
    """The Alinder phase spiral model."""

    _variant: _AlinderVariant[P]

    @property
    def point_type(self) -> type[P]:
        """type[P]: The supported point type."""
        return self._variant.point_type

    def density(self, points: P) -> onp.Array1D[np.float64]:
        """Evaluate the density at the points.

        Parameters
        ----------
        points : P
            The points to evaluate at.

        Returns
        -------
        density : Array1D[f64]
            The density at the given points.

        """
        return self._variant.density(points)

    def sample(
        self,
        num_particles: int,
        *,
        rng: np.random.Generator | int | None = None,
        max_retries: int | None = None,
        selection: Selection[P] | None = None,
        max_selection_batches: int | None = 1_000,
    ) -> ParticleCatalogue[P]:
        """Sample particles from the model.

        Parameters
        ----------
        num_particles : int
            The requested number of particles.
        rng : np.random.Generator | int | None
            A numpy RNG or a seed for the default RNG. If `None` is given an unseeded generator will be created.
        max_retries : int | None
            The maximum number of proposal batches, including the initial batch.
            If `None` is given, the number of batches is unlimited.
        selection : Selection[P] or None
            The optional selection applied to complete intrinsic draws.
        max_selection_batches : int or None
            The limit on batches of intrinsic draws when selection is supplied.
            If `None` is given, the number of batches is unlimited.

        Returns
        -------
        particles : ParticleCatalogue[P]
            The sampled particle catalogue.

        """
        if selection is None:
            points = self._variant.sample(num_particles, rng=rng, max_retries=max_retries)
        else:
            generator = np.random.default_rng(rng)
            points = sample_selected(
                num_particles,
                rng=generator,
                point_type=self.point_type,
                draw_intrinsic=lambda count: self._variant.sample(count, rng=generator, max_retries=max_retries),
                selection=selection,
                max_selection_batches=max_selection_batches,
            )
        return ParticleCatalogue(points=points)

    def on_grid(
        self,
        first_edges: onp.Array1D[np.float64],
        second_edges: onp.Array1D[np.float64],
        *,
        selection: Selection[P] | None = None,
    ) -> ModelGrid[P]:
        """Evaluate the model at the centres of native-coordinate bins.

        Parameters
        ----------
        first_edges : Array1D[f64]
            The finite, strictly increasing bin edges along the first axis.
            For an action-angle model, these edges must be nonnegative.
        second_edges : Array1D[f64]
            The finite, strictly increasing bin edges along the second axis.
        selection : Selection[P] or None
            The optional selection evaluated at bin centres.
            Jitter can cross a selection boundary inside a bin.

        Returns
        -------
        grid : ModelGrid[P]
            The evaluated grid for sampling in the model's coordinates.

        """
        first_widths = validate_bin_edges("first_edges", first_edges)
        second_widths = validate_bin_edges("second_edges", second_edges)
        if self.point_type is ActionAngle:
            validate_nonnegative("lowest Jz edge", first_edges[0])

        first_centres = first_edges[:-1] + 0.5 * first_widths
        second_centres = second_edges[:-1] + 0.5 * second_widths
        first_mesh, second_mesh = np.meshgrid(first_centres, second_centres)

        points = self.point_type.make(first_mesh.ravel(), second_mesh.ravel())
        density = self.density(points)
        if selection is not None:
            density = density * selection_probabilities(selection, points)

        return ModelGrid(
            density=density.reshape(first_mesh.shape),
            first_edges=first_edges,
            second_edges=second_edges,
            point_type=self.point_type,
        )

    @staticmethod
    def zvz(*, spiral: AlinderSpiral, background: GaussianMixture, scale_factor: float) -> Alinder[ZVz]:
        """Construct the Alinder phase spiral model in z-Vz.

        Parameters
        ----------
        spiral : AlinderSpiral
            The Alinder spiral component.
        background : GaussianMixture
            The Gaussian mixture background.
        scale_factor : float
            The scale factor.

        Returns
        -------
        Alinder[ZVz]
            The phase spiral model over z-Vz.

        """
        return Alinder(_variant=_AlinderZVz(spiral=spiral, background=background, scale_factor=scale_factor))

    @staticmethod
    def action_angle(*, spiral: AlinderSpiral, background: ExponentialAction) -> Alinder[ActionAngle]:
        """Construct the Alinder phase spiral model in action-angle coordinates Jz-thetaz.

        Parameters
        ----------
        spiral : AlinderSpiral
            The Alinder spiral component.
        background : ExponentialAction
            The Gaussian mixture background.

        Returns
        -------
        Alinder[ActionAngle]
            The phase spiral model over action-angle Jz-thetaz.

        """
        return Alinder(_variant=_AlinderActionAngle(spiral=spiral, background=background))
