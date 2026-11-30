"""Module containing routines to convert and model points in different coordinate planes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from phasmock._validation import (
    validate_array_finite,
    validate_array_nonnegative,
    validate_array_positive,
    validate_common_shape,
    validate_ndim,
)

if TYPE_CHECKING:
    from typing import Final, Self

    from optype import numpy as onp

__all__: Final[list[str]] = ["ActionAngle", "ActionCartesian", "FrequencyAngle", "ZVz"]


@runtime_checkable
class Points(Protocol):
    def first_axis(self) -> onp.Array1D[np.float64]:
        """Return the 'first' axis."""
        ...

    def second_axis(self) -> onp.Array1D[np.float64]:
        """Return the 'second' axis."""
        ...

    @classmethod
    def make(cls, first: onp.Array1D[np.float64], second: onp.Array1D[np.float64]) -> Self:
        """Construct the points.

        Parameters
        ----------
        first : Array1D[f64]
            The coordinates along the first axis.
        second : Array1D[f64]
            The coordinates along the second axis.

        Returns
        -------
        points : Points
            The constructed points.

        """
        ...


@dataclass(frozen=True, kw_only=True)
class ZVz:
    """Points in the vertical z-Vz plane.

    Attributes
    ----------
    z : Array1D[f64]
        The height z.
    Vz : Array1D[f64]
        The vertical velocity Vz.

    """

    z: onp.Array1D[np.float64]
    vz: onp.Array1D[np.float64]

    def __post_init__(self) -> None:
        """Validate fields."""
        validate_ndim("z", self.z, ndim=1)
        validate_common_shape(("z", self.z), ("vz", self.vz))
        validate_array_finite("z", self.z)
        validate_array_finite("vz", self.vz)

    def first_axis(self) -> onp.Array1D[np.float64]:
        """Return the 'first' axis."""
        return self.z

    def second_axis(self) -> onp.Array1D[np.float64]:
        """Return the 'second' axis."""
        return self.vz

    @classmethod
    def make(cls, first: onp.Array1D[np.float64], second: onp.Array1D[np.float64]) -> Self:
        """Construct the points.

        Parameters
        ----------
        first : Array1D[f64]
            The coordinates along the first axis.
        second : Array1D[f64]
            The coordinates along the second axis.

        Returns
        -------
        points : Points
            The constructed points.

        """
        return cls(z=first, vz=second)


@dataclass(frozen=True, kw_only=True)
class ActionAngle:
    """Points in the vertical action-angle Jz-thetaz plane.

    Attributes
    ----------
    jz : Array1D[f64]
        The vertical action Jz.
    thetaz : Array1D[f64]
        The vertical conjugate angle thetaz.

    """

    jz: onp.Array1D[np.float64]
    thetaz: onp.Array1D[np.float64]

    def __post_init__(self) -> None:
        """Validate fields."""
        validate_ndim("jz", self.jz, ndim=1)
        validate_common_shape(("jz", self.jz), ("thetaz", self.thetaz))
        validate_array_nonnegative("jz", self.jz)
        validate_array_finite("thetaz", self.thetaz)

    @staticmethod
    def to_cartesian(points: ActionAngle) -> ActionCartesian:
        """Convert vertical action-angle coordinates to its Cartesian representation.

        Parameters
        ----------
        points : ActionAngle
            The action-angle coordinates.

        Returns
        -------
        cartesian_points : ActionCartesian
            The transformed points.

        """
        radius = np.sqrt(points.jz)
        return ActionCartesian(
            xz=radius * np.cos(points.thetaz),
            yz=radius * np.sin(points.thetaz),
        )

    def first_axis(self) -> onp.Array1D[np.float64]:
        """Return the 'first' axis."""
        return self.jz

    def second_axis(self) -> onp.Array1D[np.float64]:
        """Return the 'second' axis."""
        return self.thetaz

    @classmethod
    def make(cls, first: onp.Array1D[np.float64], second: onp.Array1D[np.float64]) -> Self:
        """Construct the points.

        Parameters
        ----------
        first : Array1D[f64]
            The coordinates along the first axis.
        second : Array1D[f64]
            The coordinates along the second axis.

        Returns
        -------
        points : Points
            The constructed points.

        """
        return cls(jz=first, thetaz=second)


@dataclass(frozen=True, kw_only=True)
class ActionCartesian:
    """Points in the Cartesian representation of the vertical action-angle plane.

    Attributes
    ----------
    xz : Array1D[f64]
        The Xz coordinate given by Xz = sqrt(Jz)cos(thetaz).
    yz : Array1D[f64]
        The Yz coordinate given by Yz = sqrt(Jz)sin(thetaz).

    """

    xz: onp.Array1D[np.float64]
    yz: onp.Array1D[np.float64]

    def __post_init__(self) -> None:
        """Validate fields."""
        validate_ndim("xz", self.xz, ndim=1)
        validate_common_shape(("xz", self.xz), ("yz", self.yz))
        validate_array_finite("xz", self.xz)
        validate_array_finite("yz", self.yz)

    @staticmethod
    def to_action_angle(points: ActionCartesian) -> ActionAngle:
        """Convert Cartesian vertical action-angle coordinates to its actions and angles.

        Parameters
        ----------
        points : ActionCartesian
            The Cartesian representation of the action-angle coordinates.

        Returns
        -------
        action_angles : ActionAngles
            The transformed points.

        """
        jz = np.square(points.xz) + np.square(points.yz)
        thetaz = np.arctan2(points.yz, points.xz)
        return ActionAngle(jz=jz, thetaz=thetaz)

    def first_axis(self) -> onp.Array1D[np.float64]:
        """Return the 'first' axis."""
        return self.xz

    def second_axis(self) -> onp.Array1D[np.float64]:
        """Return the 'second' axis."""
        return self.yz

    @classmethod
    def make(cls, first: onp.Array1D[np.float64], second: onp.Array1D[np.float64]) -> Self:
        """Construct the points.

        Parameters
        ----------
        first : Array1D[f64]
            The coordinates along the first axis.
        second : Array1D[f64]
            The coordinates along the second axis.

        Returns
        -------
        points : Points
            The constructed points.

        """
        return cls(xz=first, yz=second)


@dataclass(frozen=True, kw_only=True)
class FrequencyAngle:
    """Points in the vertical frequency-angle Omegaz-thetaz plane.

    The action Jz is also included.

    Attributes
    ----------
    omegaz : Array1D[f64]
        The vertical frequency Omegaz.
    thetaz : Array1D[f64]
        The vertical conjugate angle thetaz.

    """

    omegaz: onp.Array1D[np.float64]
    thetaz: onp.Array1D[np.float64]

    def __post_init__(self) -> None:
        """Validate fields."""
        validate_ndim("omegaz", self.omegaz, ndim=1)
        validate_common_shape(("omegaz", self.omegaz), ("thetaz", self.thetaz))
        validate_array_positive("omegaz", self.omegaz)
        validate_array_finite("thetaz", self.thetaz)

    def first_axis(self) -> onp.Array1D[np.float64]:
        """Return the 'first' axis."""
        return self.omegaz

    def second_axis(self) -> onp.Array1D[np.float64]:
        """Return the 'second' axis."""
        return self.thetaz

    @classmethod
    def make(cls, first: onp.Array1D[np.float64], second: onp.Array1D[np.float64]) -> Self:
        """Construct the points.

        Parameters
        ----------
        first : Array1D[f64]
            The coordinates along the first axis.
        second : Array1D[f64]
            The coordinates along the second axis.

        Returns
        -------
        points : Points
            The constructed points.

        """
        return cls(omegaz=first, thetaz=second)


if __name__ == "__main__":
    # Type checks for protocols
    zvz: Points = ZVz(z=np.array([1.0]), vz=np.array([0.0]))
    aa: Points = ActionAngle(jz=np.array([1.0]), thetaz=np.array([0.0]))
    ac: Points = ActionCartesian(xz=np.array([1.0]), yz=np.array([0.0]))
    fa: Points = FrequencyAngle(omegaz=np.array([1.0]), thetaz=np.array([0.0]))
