"""Module containing routines to convert and model points in different coordinate planes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Final

    import numpy as np
    from optype import numpy as onp

__all__: Final[list[str]] = []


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


@dataclass(frozen=True, kw_only=True)
class FrequencyAngle:
    """Points in the vertical frequency-angle Omegaz-thetaz plane.

    Attributes
    ----------
    omegaz : Array1D[f64]
        The vertical frequency Omegaz.
    thetaz : Array1D[f64]
        The vertical conjugate angle thetaz.

    """

    omegaz: onp.Array1D[np.float64]
    thetaz: onp.Array1D[np.float64]
