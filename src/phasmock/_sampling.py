"""Shared routines for applying selection during sampling."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from phasmock._validation import validate_common_shape, validate_nonnegative

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Final

    from optype import numpy as onp

    from phasmock.coordinates import Points
    from phasmock.selection import Selection

__all__: Final[list[str]] = ["sample_selected", "selection_probabilities"]


def selection_probabilities[P: Points](selection: Selection[P], points: P) -> onp.Array1D[np.float64]:
    """Evaluate and validate one selection probability per point.

    Parameters
    ----------
    selection : Selection[P]
        The selection in the coordinates of the input points.
    points : P
        The points where the selection is evaluated.

    Returns
    -------
    probabilities : Array1D[f64]
        The finite probabilities in [0, 1], in input order.

    """
    if not isinstance(points, selection.point_type):
        msg = f"Selection expects {selection.point_type.__name__} points, got {type(points).__name__}."
        raise TypeError(msg)

    probabilities = selection.probability(points)
    validate_common_shape(("points", points.first_axis()), ("selection probabilities", probabilities))
    if not np.all((probabilities >= 0.0) & (probabilities <= 1.0)):
        msg = "Selection probabilities must be finite and in [0, 1]."
        raise ValueError(msg)
    return probabilities


def sample_selected[P: Points](
    num_particles: int,
    *,
    rng: np.random.Generator,
    point_type: type[P],
    draw_intrinsic: Callable[[int], P],
    selection: Selection[P],
    max_selection_batches: int | None,
) -> P:
    """Draw a fixed count of points that pass selection.

    Parameters
    ----------
    num_particles : int
        The requested number of particles.
    rng : Generator
        The random number generator used for selection.
    point_type : type[P]
        The native point type returned by the model.
    draw_intrinsic : Callable[[int], P]
        Draw a fresh batch of complete intrinsic points.
    selection : Selection[P]
        The selection to apply to each batch.
    max_selection_batches : int or None
        The maximum number of batches, including the first. None allows unlimited batches.

    Returns
    -------
    points : P
        The points that passed selection.

    """
    if max_selection_batches is not None:
        validate_nonnegative("max_selection_batches", max_selection_batches)

    first = np.empty(num_particles, dtype=np.float64)
    second = np.empty(num_particles, dtype=np.float64)
    filled = 0
    batches = 0

    while filled < num_particles:
        if max_selection_batches is not None and batches >= max_selection_batches:
            msg = f"Selection accepted {filled} of {num_particles} particles after {batches} batches."
            raise RuntimeError(msg)

        points = draw_intrinsic(num_particles - filled)
        probabilities = selection_probabilities(selection, points)
        keep = rng.random(probabilities.size) < probabilities
        stop = filled + int(np.count_nonzero(keep))
        first[filled:stop] = points.first_axis()[keep]
        second[filled:stop] = points.second_axis()[keep]
        filled = stop
        batches += 1

    return point_type.make(first, second)
