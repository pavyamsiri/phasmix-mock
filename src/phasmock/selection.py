"""Representations of selection functions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from phasmock.coordinates import ActionAngle, ActionCartesian, FrequencyAngle, Points, ZVz

if TYPE_CHECKING:
    from typing import Final

    from optype import numpy as onp


__all__: Final[list[str]] = ["BoxSelection", "Selection"]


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
    action_box: Selection[ActionAngle] = BoxSelection.action_angle((0.0, 20.0), (0.0, np.pi))
    cartesian_box: Selection[ActionCartesian] = BoxSelection.action_cartesian((-1.0, 1.0), (-2.0, 2.0))
    frequency_box: Selection[FrequencyAngle] = BoxSelection.frequency_angle((20.0, 60.0), (0.0, np.pi))
