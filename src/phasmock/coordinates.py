"""Module containing routines to convert and model points in different coordinate planes."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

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
        _validate_same_shape(self)
        _validate_finite("z", self.z)
        _validate_finite("vz", self.vz)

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
        _validate_same_shape(self)
        _validate_nonnegative("jz", self.jz)
        _validate_finite("thetaz", self.thetaz)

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
        _validate_same_shape(self)
        _validate_finite("xz", self.xz)
        _validate_finite("yz", self.yz)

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
        _validate_same_shape(self)
        _validate_positive("omegaz", self.omegaz)
        _validate_finite("thetaz", self.thetaz)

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


def _validate_positive(name: str, values: onp.Array1D[np.float64]) -> None:
    """Validate that `name` has only positive `values`.

    Parameters
    ----------
    name : str
        The name of the values.
    values : Array1D[f64]
        The values to test.

    """
    valid = values > 0.0
    if np.count_nonzero(valid) != values.size:
        msg = f"{name} must all be positive!"
        raise ValueError(msg)


def _validate_nonnegative(name: str, values: onp.Array1D[np.float64]) -> None:
    """Validate that `name` has only non-negative `values`.

    Parameters
    ----------
    name : str
        The name of the values.
    values : Array1D[f64]
        The values to test.

    """
    valid = values >= 0.0
    if np.count_nonzero(valid) != values.size:
        msg = f"{name} must all be non-negative!"
        raise ValueError(msg)


def _validate_finite(name: str, values: onp.Array1D[np.float64]) -> None:
    """Validate that `name` has only finite values.

    Parameters
    ----------
    name : str
        The name of the values.
    values : Array1D[f64]
        The values to test.

    """
    valid = np.isfinite(values)
    if np.count_nonzero(valid) != values.size:
        msg = f"{name} must all be finite!"
        raise ValueError(msg)


def _validate_same_shape(points: ZVz | ActionAngle | ActionCartesian | FrequencyAngle) -> None:
    """Validate that all attributes (assumed to be arrays) have the same shape.

    Parameters
    ----------
    points : ZVz, ActionAngle, ActionCartesian, FrequencyAngle
        The points which is an instance of one of the four classes.

    """
    first, *rest = dataclasses.fields(points)
    expected = getattr(points, first.name).shape

    if len(expected) != 1:
        msg = f"{first.name} must be 1D!"
        raise ValueError(msg)

    for field in rest:
        actual = getattr(points, field.name).shape
        if actual != expected:
            msg = f"{field.name} has shape {actual}, expected {expected} to match {first.name}"
            raise ValueError(msg)


if __name__ == "__main__":
    # Type checks for protocols
    zvz: Points = ZVz(z=np.array([1.0]), vz=np.array([0.0]))
    aa: Points = ActionAngle(jz=np.array([1.0]), thetaz=np.array([0.0]))
    ac: Points = ActionCartesian(xz=np.array([1.0]), yz=np.array([0.0]))
    fa: Points = FrequencyAngle(omegaz=np.array([1.0]), thetaz=np.array([0.0]))
