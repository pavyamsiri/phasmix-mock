"""Frankel et al. 2023 based models."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from phasmock._sampling import sample_selected, selection_probabilities
from phasmock._validation import (
    validate_array_finite,
    validate_array_nonnegative,
    validate_array_positive,
    validate_bin_edges,
    validate_common_shape,
    validate_finite,
    validate_nonnegative,
    validate_positive,
    validate_unit_factor,
)
from phasmock.catalogue import ParticleCatalogue
from phasmock.coordinates import ActionAngle, FrequencyAngle, ZVz
from phasmock.models.grid import ModelGrid

if TYPE_CHECKING:
    from typing import Final

    from optype import numpy as onp

    from phasmock.backgrounds import ExponentialAction
    from phasmock.selection import Selection


__all__: Final[list[str]] = ["ActionAngleTransforms", "Frankel", "FrequencyRelation", "PowerLawRelation"]


@runtime_checkable
class FrequencyRelation(Protocol):
    """Interface for transformations between Jz and Omegaz."""

    def to_omegaz(self, jz: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
        """Transform Jz to Omegaz.

        Parameters
        ----------
        jz : Array1D[f64]
            The vertical action Jz.

        Returns
        -------
        omegaz : Array1D[f64]
            The vertical orbital frequencies Omegaz.

        """
        ...

    def to_jz(self, omegaz: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
        """Transform Omegaz to Jz.

        Parameters
        ----------
        omegaz : Array1D[f64]
            The vertical orbital frequencies Omegaz.

        Returns
        -------
        jz : Array1D[f64]
            The vertical action Jz.

        """
        ...


@dataclass(frozen=True, kw_only=True)
class PowerLawRelation:
    """A decreasing frequency-action power law.

    Attributes
    ----------
    scale_jz : float
        The positive reference action.
    scale_omegaz : float
        The frequency at zero action.
    exponent : float
        The positive exponent controlling the decline in frequency.

    """

    scale_jz: float = 6.0
    scale_omegaz: float = 70.0
    exponent: float = 0.25

    def __post_init__(self) -> None:
        """Validate fields."""
        validate_positive("scale_jz", self.scale_jz)
        validate_positive("scale_omegaz", self.scale_omegaz)
        validate_positive("exponent", self.exponent)

    def to_omegaz(self, jz: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
        """Transform Jz to Omegaz.

        Parameters
        ----------
        jz : Array1D[f64]
            The finite, nonnegative vertical action Jz.

        Returns
        -------
        omegaz : Array1D[f64]
            The vertical orbital frequencies Omegaz.

        """
        validate_array_finite("jz", jz)
        validate_array_nonnegative("jz", jz)
        with np.errstate(over="ignore", under="ignore"):
            omegaz = self.scale_omegaz * np.exp(-self.exponent * np.log1p(jz / self.scale_jz))
        validate_array_finite("omegaz", omegaz)
        validate_array_positive("omegaz", omegaz)
        return omegaz

    def to_jz(self, omegaz: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
        """Transform Omegaz to Jz.

        Parameters
        ----------
        omegaz : Array1D[f64]
            The frequencies Omegaz in the interval (0, scale_omegaz].

        Returns
        -------
        jz : Array1D[f64]
            The vertical action Jz.

        """
        validate_array_finite("omegaz", omegaz)
        validate_array_positive("omegaz", omegaz)
        if np.any(omegaz > self.scale_omegaz):
            msg = "omegaz must be at most scale_omegaz."
            raise ValueError(msg)

        with np.errstate(divide="ignore", over="ignore"):
            jz = self.scale_jz * np.expm1(-np.log(omegaz / self.scale_omegaz) / self.exponent)
        validate_array_finite("jz", jz)
        return jz


@dataclass(frozen=True, kw_only=True)
class ActionAngleTransforms:
    """Convert action-angle points using a supplied frequency relation.

    Attributes
    ----------
    relation : FrequencyRelation
        The relation that supplies the frequency at each action.

    """

    relation: FrequencyRelation

    def to_frequency_angle(self, points: ActionAngle) -> FrequencyAngle:
        """Convert action-angle points to the frequency-angle plane.

        Parameters
        ----------
        points : ActionAngle
            The action-angle points.

        Returns
        -------
        transformed : FrequencyAngle
            The frequencies and original angles.

        """
        return FrequencyAngle(omegaz=_frequencies(self.relation, points.jz), thetaz=points.thetaz)

    def to_harmonic_z_vz(self, points: ActionAngle) -> ZVz:
        """Map action-angle points to harmonic orbits with an upward crossing at angle zero.

        Parameters
        ----------
        points : ActionAngle
            The action-angle points.

        Returns
        -------
        transformed : ZVz
            The positions and velocities in the harmonic approximation.

        """
        omegaz = _frequencies(self.relation, points.jz)
        action_scale = np.sqrt(2.0) * np.sqrt(points.jz)
        frequency_scale = np.sqrt(omegaz)
        z = action_scale / frequency_scale * np.sin(points.thetaz)
        vz = action_scale * frequency_scale * np.cos(points.thetaz)
        return ZVz(z=z, vz=vz)


@dataclass(frozen=True, kw_only=True)
class Frankel:
    """A vertical phase spiral with frequency-dependent winding.

    Attributes
    ----------
    amplitude : float
        The cosine modulation amplitude in [0, 1].
    time : float
        The elapsed time in units reciprocal to those of the frequency.
    offset : float
        The reference peak angle at zero elapsed time, in radians.
    background : ExponentialAction
        The unperturbed action distribution.
    relation : FrequencyRelation
        The relation from action to vertical orbital frequency.
    m : int
        The positive harmonic number, which gives the number of arms.

    """

    amplitude: float
    time: float
    offset: float
    background: ExponentialAction
    relation: FrequencyRelation
    m: int = 1

    def __post_init__(self) -> None:
        """Validate fields."""
        validate_unit_factor("amplitude", self.amplitude)
        validate_nonnegative("time", self.time)
        validate_finite("offset", self.offset)
        if isinstance(self.m, bool) or index(self.m) < 1:
            msg = "`m` must be a positive integer."
            raise ValueError(msg)

    @property
    def point_type(self) -> type[ActionAngle]:
        """type[ActionAngle]: The native point type."""
        return ActionAngle

    def density(self, points: ActionAngle) -> onp.Array1D[np.float64]:
        """Evaluate the density with respect to action and angle.

        Parameters
        ----------
        points : ActionAngle
            The points where the density is evaluated.

        Returns
        -------
        density : Array1D[f64]
            The probability density at each point.

        """
        psi = points.thetaz - self._phase(points.jz)
        return self.background.density(points.jz) * self._modulation(psi) / (2.0 * np.pi)

    def on_grid(
        self,
        first_edges: onp.Array1D[np.float64],
        second_edges: onp.Array1D[np.float64],
        *,
        selection: Selection[ActionAngle] | None = None,
    ) -> ModelGrid[ActionAngle]:
        """Evaluate the model at the centres of action-angle bins.

        Parameters
        ----------
        first_edges : Array1D[f64]
            The finite, strictly increasing, nonnegative action bin edges.
        second_edges : Array1D[f64]
            The finite, strictly increasing angle bin edges.
        selection : Selection[ActionAngle] or None
            The optional selection evaluated at bin centres.
            Jitter can cross a selection boundary inside a bin.

        Returns
        -------
        grid : ModelGrid[ActionAngle]
            The evaluated grid for sampling in action-angle coordinates.

        """
        first_widths = validate_bin_edges("first_edges", first_edges)
        second_widths = validate_bin_edges("second_edges", second_edges)
        validate_nonnegative("lowest Jz edge", first_edges[0])

        jz_centres = first_edges[:-1] + 0.5 * first_widths
        thetaz_centres = second_edges[:-1] + 0.5 * second_widths
        jz, thetaz = np.meshgrid(jz_centres, thetaz_centres)
        points = ActionAngle(jz=jz.ravel(), thetaz=thetaz.ravel())
        density = self.density(points)
        if selection is not None:
            density = density * selection_probabilities(selection, points)
        return ModelGrid(
            density=density.reshape(jz.shape),
            first_edges=first_edges,
            second_edges=second_edges,
            point_type=self.point_type,
        )

    def _phase(self, jz: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
        """Compute the reference peak angle at each vertical action.

        Parameters
        ----------
        jz : Array1D[f64]
            The vertical actions.

        Returns
        -------
        phase : Array1D[f64]
            One peak angle per action in radians, wrapped to [0, 2π).

        """
        omegaz = _frequencies(self.relation, jz)
        with np.errstate(over="ignore"):
            phase = omegaz * self.time + self.offset
        validate_array_finite("phase", phase)
        return np.mod(phase, 2.0 * np.pi)

    def _modulation(self, psi: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
        """Evaluate the spiral's cosine modulation.

        Parameters
        ----------
        psi : Array1D[f64]
            The angles relative to the peak, in radians.

        Returns
        -------
        modulation : Array1D[f64]
            The density multiplier at each relative angle.

        """
        return 1.0 + self.amplitude * np.cos(self.m * psi)

    def sample(
        self,
        num_particles: int,
        *,
        rng: np.random.Generator | int | None = None,
        max_retries: int | None = None,
        selection: Selection[ActionAngle] | None = None,
        max_selection_batches: int | None = 1_000,
    ) -> ParticleCatalogue[ActionAngle]:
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
        selection : Selection[ActionAngle] or None
            The optional selection applied to complete intrinsic draws.
        max_selection_batches : int or None
            The limit on batches of intrinsic draws when selection is supplied.
            If `None` is given, the number of batches is unlimited.

        Returns
        -------
        particles : ParticleCatalogue[ActionAngle]
            The sampled particle catalogue.

        """
        if max_retries is not None:
            validate_nonnegative("max_retries", max_retries)
        generator = np.random.default_rng(rng)
        if selection is None:
            points = self._sample_intrinsic(num_particles, rng=generator, max_retries=max_retries)
        else:
            points = sample_selected(
                num_particles,
                rng=generator,
                point_type=self.point_type,
                draw_intrinsic=lambda count: self._sample_intrinsic(count, rng=generator, max_retries=max_retries),
                selection=selection,
                max_selection_batches=max_selection_batches,
            )
        return ParticleCatalogue(points=points)

    def _sample_intrinsic(self, num_particles: int, *, rng: np.random.Generator, max_retries: int | None) -> ActionAngle:
        """Draw complete action-angle points from the intrinsic model.

        Parameters
        ----------
        num_particles : int
            The number of particles to draw.
        rng : Generator
            The random number generator.
        max_retries : int or None
            The maximum number of angle proposal batches, or None for unlimited batches.

        Returns
        -------
        points : ActionAngle
            The sampled actions and angles.

        """
        jz: onp.Array1D[np.float64] = self.background.sample(num_particles, rng=rng)
        psi: onp.Array1D[np.float64] = np.empty(num_particles, dtype=np.float64)

        phase = self._phase(jz)

        remaining = np.arange(num_particles)

        num_trials: int = 0
        while remaining.size > 0:
            if max_retries is not None and num_trials >= max_retries:
                msg = f"Accepted {num_particles - remaining.size} of {num_particles} angles after {num_trials} trials."
                raise RuntimeError(msg)
            proposal = rng.uniform(0.0, 2 * np.pi, size=remaining.size)

            probability = self._modulation(proposal) / (1.0 + self.amplitude)

            accepted = rng.random(remaining.size) < probability

            psi[remaining[accepted]] = proposal[accepted]
            remaining = remaining[~accepted]
            num_trials += 1

        thetaz = np.mod(psi + phase, 2.0 * np.pi)

        return ActionAngle(jz=jz, thetaz=thetaz)


def _frequencies(relation: FrequencyRelation, jz: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
    """Evaluate and validate the vertical frequencies.

    Parameters
    ----------
    relation : FrequencyRelation
        The relation that maps vertical actions to frequencies.
    jz : Array1D[f64]
        The vertical actions.

    Returns
    -------
    omegaz : Array1D[f64]
        One finite, strictly positive frequency per input action.

    """
    omegaz = relation.to_omegaz(jz)
    validate_common_shape(("jz", jz), ("omegaz", omegaz))
    validate_array_finite("omegaz", omegaz)
    validate_array_positive("omegaz", omegaz)
    return omegaz
