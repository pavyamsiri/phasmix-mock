"""Shared validation helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Final

    from optype import numpy as onp


__all__: Final[list[str]] = [
    "validate_array_finite",
    "validate_array_nonnegative",
    "validate_array_positive",
    "validate_bin_edges",
    "validate_common_shape",
    "validate_dtype",
    "validate_finite",
    "validate_ndim",
    "validate_nonnegative",
    "validate_positive",
    "validate_unit_factor",
]


def validate_bin_edges(name: str, edges: onp.Array1D[np.float64]) -> onp.Array1D[np.float64]:
    """Validate finite, strictly increasing bin edges and return their widths.

    Parameters
    ----------
    name : str
        The name of the edge array.
    edges : Array1D[f64]
        The bin edges to check.

    Returns
    -------
    widths : Array1D[f64]
        The finite, positive widths of the bins.

    """
    validate_ndim(name, edges, ndim=1)
    if edges.size < 2:
        msg = f"`{name}` must contain at least two bin edges."
        raise ValueError(msg)
    validate_array_finite(name, edges)

    with np.errstate(over="ignore", invalid="ignore"):
        widths = np.diff(edges)
    validate_array_finite(f"{name} bin widths", widths)
    validate_array_positive(f"{name} bin widths", widths)
    return widths


def validate_unit_factor(name: str, value: float) -> None:
    """Validate `name` is in [0, 1].

    Parameters
    ----------
    name : str
        The name of the value.
    value : float
        The value to check.

    """
    if not np.isfinite(value) or not (value >= 0.0 and value <= 1.0):
        msg = f"`{name}` must be in [0, 1]."
        raise ValueError(msg)


def validate_positive(name: str, value: float) -> None:
    """Validate `name` is positive and finite.

    Parameters
    ----------
    name : str
        The name of the value.
    value : float
        The value to check.

    """
    if not np.isfinite(value) or value <= 0.0:
        msg = f"`{name}` must be positive: {value} !> 0.0"
        raise ValueError(msg)


def validate_nonnegative(name: str, value: float) -> None:
    """Validate `name` is non-negative and finite.

    Parameters
    ----------
    name : str
        The name of the value.
    value : float
        The value to check.

    """
    if not np.isfinite(value) or value < 0.0:
        msg = f"`{name}` must be non-negative: {value} !>= 0.0"
        raise ValueError(msg)


def validate_finite(name: str, value: float) -> None:
    """Validate `name` is finite.

    Parameters
    ----------
    name : str
        The name of the value.
    value : float
        The value to check.

    """
    if not np.isfinite(value):
        msg = f"`{name}` must be finite: {value} is not finite."
        raise ValueError(msg)


def validate_array_positive(name: str, values: onp.Array1D[np.float64]) -> None:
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


def validate_array_nonnegative(name: str, values: onp.Array1D[np.float64]) -> None:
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


def validate_array_finite(name: str, values: onp.Array1D[np.float64]) -> None:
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


def validate_ndim(name: str, arr: np.ndarray, *, ndim: int) -> None:
    """Validate the number of dimensions of an array.

    Parameters
    ----------
    name : str
        The name of the array.
    arr : ndarray
        The array to check.
    ndim : int
        The required number of dimensions.

    """
    if arr.ndim != ndim:
        msg = f"`{name}` must be a {ndim}-dim array: {arr.ndim} != {ndim}"
        raise ValueError(msg)


def validate_dtype[T: np.generic](name: str, arr: np.ndarray, *, dtype: np.dtype[T] | type[T]) -> None:
    """Validate the dtype of an array.

    Parameters
    ----------
    name : str
        The name of the array.
    arr : ndarray
        The array to check.
    dtype : dtype or type
        The required dtype or its NumPy scalar type.

    """
    if arr.dtype != dtype:
        msg = f"`{name}` must be an array with dtype {dtype}: {arr.dtype} != {dtype}"
        raise ValueError(msg)


def validate_common_shape(*arrays: tuple[str, np.ndarray]) -> None:
    """Validate that all supplied arrays have the same shape.

    Parameters
    ----------
    *arrays : tuple[str, ndarray]
        Pairs containing an array name and the corresponding array.

    """
    shape: tuple[int, ...] | None = None
    for name, arr in arrays:
        if shape is not None:
            if arr.shape != shape:
                msg = f"`{name}` must have shape {shape} but it has shape {arr.shape}"
                raise ValueError(msg)
        else:
            shape = arr.shape
