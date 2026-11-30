"""Representations of selection functions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
from scipy.special import expit

from phasmock._validation import validate_nonnegative, validate_positive, validate_unit_factor
from phasmock.coordinates import ActionAngle, ActionCartesian, FrequencyAngle, Points, ZVz

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Final

    from optype import numpy as onp


__all__: Final[list[str]] = ["BoxSelection", "ConvertedSelection", "MidplaneExtinction", "Selection"]


@runtime_checkable
class Selection[P: Points](Protocol):
    """Protocol representing selection functions implemented for a particular coordinate representation.

    Attributes
    ----------
    point_type : type[P]
        The point type supported by the selection.

    """

    @property
    def point_type(self) -> type[P]:
        """The point type supported by the selection."""
        ...

    def probability(self, points: P) -> onp.Array1D[np.float64]:
        """Evaluate the probability of the points.

        Parameters
        ----------
        points : Points
            The points to evaluate at.

        Returns
        -------
        probabilities : Array1D[f64]
            The probabilities evaluted at the given points.

        """
        ...


@dataclass(frozen=True, kw_only=True)
class ConvertedSelection[P: Points, Q: Points]:
    """Evaluate a selection after converting points to its coordinate system.

    Attributes
    ----------
    point_type : type[P]
        The native point type accepted by this selection.
    convert : Callable[[P], Q]
        The conversion from native points to the target plane.
    target_selection : Selection[Q]
        The selection in the target plane.

    """

    point_type: type[P]
    convert: Callable[[P], Q]
    target_selection: Selection[Q]

    def probability(self, points: P) -> onp.Array1D[np.float64]:
        """Evaluate the target selection at converted points.

        Parameters
        ----------
        points : P
            The native-coordinate points.

        Returns
        -------
        probabilities : Array1D[f64]
            The selection probabilities in input order.

        """
        return self.target_selection.probability(self.convert(points))


@dataclass(frozen=True, kw_only=True)
class MidplaneExtinction:
    """Reduce completeness near the midplane with a smooth top-hat profile.

    Attributes
    ----------
    amplitude : float
        The depth of the extinction profile in [0, 1].
    half_width : float
        The absolute height where completeness is halfway between 1 and
        `1 - amplitude`, in the same units as z.
    transition_width : float
        The positive scale of the sigmoid transition, in the same units as z.

    """

    amplitude: float
    half_width: float
    transition_width: float

    def __post_init__(self) -> None:
        """Validate fields."""
        validate_unit_factor("amplitude", self.amplitude)
        validate_nonnegative("half_width", self.half_width)
        validate_positive("transition_width", self.transition_width)

    @property
    def point_type(self) -> type[ZVz]:
        """type[ZVz]: The supported point type."""
        return ZVz

    def probability(self, points: ZVz) -> onp.Array1D[np.float64]:
        """Evaluate the probability of observing each point.

        Parameters
        ----------
        points : ZVz
            The points whose heights determine the extinction.

        Returns
        -------
        probabilities : Array1D[f64]
            The completeness probabilities in input order.

        """
        with np.errstate(over="ignore"):
            scaled_height = (np.abs(points.z) - self.half_width) / self.transition_width
        return (1.0 - self.amplitude) + self.amplitude * expit(scaled_height)


@dataclass(frozen=True, kw_only=True)
class BoxSelection[P: Points]:
    """Select only particles that fall within the specified window.

    Attributes
    ----------
    point_type : type[P]
        The point type.
    first_bounds : tuple[float, float]
        The bounds on the coordinates along the first axis.
    second_bounds : tuple[float, float]
        The bounds on the coordinates along the second axis.

    """

    point_type: type[P]
    first_bounds: tuple[float, float]
    second_bounds: tuple[float, float]

    def probability(self, points: P) -> onp.Array1D[np.float64]:
        """Evaluate the probability of the points.

        Parameters
        ----------
        points : Points
            The points to evaluate at.

        Returns
        -------
        probabilities : Array1D[f64]
            The probabilities evaluted at the given points.

        """
        first_axis = points.first_axis()
        second_axis = points.second_axis()

        probabilities = np.zeros((first_axis.size), dtype=np.float64)

        mask = np.logical_and(first_axis >= self.first_bounds[0], first_axis <= self.first_bounds[1]) & np.logical_and(
            second_axis >= self.second_bounds[0], second_axis <= self.second_bounds[1]
        )
        probabilities[mask] = 1.0
        return probabilities

    @staticmethod
    def zvz(z_bounds: tuple[float, float], vz_bounds: tuple[float, float]) -> BoxSelection[ZVz]:
        """Construct a box selection in z-Vz.

        Parameters
        ----------
        z_bounds : tuple[float, float]
            The bounds in z.
        vz_bounds : tuple[float, float]
            The bounds in Vz.

        Returns
        -------
        selection : BoxSelection[ZVz]
            The selection in z-Vz.

        """
        return BoxSelection(point_type=ZVz, first_bounds=z_bounds, second_bounds=vz_bounds)

    @staticmethod
    def action_angle(jz_bounds: tuple[float, float], thetaz_bounds: tuple[float, float]) -> BoxSelection[ActionAngle]:
        """Construct a box selection in Jz-thetaz.

        Parameters
        ----------
        jz_bounds : tuple[float, float]
            The bounds in Jz.
        thetaz_bounds : tuple[float, float]
            The bounds in thetaz.

        Returns
        -------
        selection : BoxSelection[ActionAngle]
            The selection in Jz-thetaz.

        """
        return BoxSelection(point_type=ActionAngle, first_bounds=jz_bounds, second_bounds=thetaz_bounds)

    @staticmethod
    def action_cartesian(xz_bounds: tuple[float, float], yz_bounds: tuple[float, float]) -> BoxSelection[ActionCartesian]:
        """Construct a box selection in Xz-Yz.

        Parameters
        ----------
        xz_bounds : tuple[float, float]
            The bounds in Xz.
        yz_bounds : tuple[float, float]
            The bounds in Yz.

        Returns
        -------
        selection : BoxSelection[ActionCartesian]
            The selection in Xz-Yz.

        """
        return BoxSelection(point_type=ActionCartesian, first_bounds=xz_bounds, second_bounds=yz_bounds)

    @staticmethod
    def frequency_angle(omegaz_bounds: tuple[float, float], thetaz_bounds: tuple[float, float]) -> BoxSelection[FrequencyAngle]:
        """Construct a box selection in Omegaz-thetaz.

        Parameters
        ----------
        omegaz_bounds : tuple[float, float]
            The bounds in Omegaz.
        thetaz_bounds : tuple[float, float]
            The bounds in thetaz.

        Returns
        -------
        selection : BoxSelection[FrequencyAngle]
            The selection in Omegaz-thetaz.

        """
        return BoxSelection(point_type=FrequencyAngle, first_bounds=omegaz_bounds, second_bounds=thetaz_bounds)


if __name__ == "__main__":
    # Type check protocols
    box: Selection[ZVz] = BoxSelection.zvz((-1.0, 1.0), (-60.0, 60.0))
    extinction: Selection[ZVz] = MidplaneExtinction(amplitude=0.9, half_width=0.1, transition_width=0.05)
    action_box: Selection[ActionAngle] = BoxSelection.action_angle((0.0, 20.0), (0.0, np.pi))
    cartesian_box: Selection[ActionCartesian] = BoxSelection.action_cartesian((-1.0, 1.0), (-2.0, 2.0))
    frequency_box: Selection[FrequencyAngle] = BoxSelection.frequency_angle((20.0, 60.0), (0.0, np.pi))
