"""Build version-2 recipe generators using the model API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

from phasmock._validation import validate_finite, validate_nonnegative, validate_positive
from phasmock.models import (
    ActionAngle,
    ActionAngleTransforms,
    Alinder,
    AlinderSpiral,
    BoxSelection,
    ConvertedSelection,
    ExponentialAction,
    Frankel,
    GaussianComponent,
    GaussianMixture,
    MidplaneExtinction,
    PowerLawRelation,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    from optype import numpy as onp

    from phasmock._recipe_types import GridEdges, ModelRecipeData, SelectionData, SpiralData
    from phasmock.coordinates import Points, ZVz
    from phasmock.models import ModelGrid, ParticleCatalogue, Selection


class _RecipeModel[P: Points](Protocol):
    """Methods needed to build a recipe generator."""

    def sample(
        self,
        num_particles: int,
        *,
        rng: np.random.Generator,
        max_retries: int | None,
        selection: Selection[P] | None,
        max_selection_batches: int | None,
    ) -> ParticleCatalogue[P]: ...

    def on_grid(
        self,
        first_edges: onp.Array1D[np.float64],
        second_edges: onp.Array1D[np.float64],
        *,
        selection: Selection[P] | None,
    ) -> ModelGrid[P]: ...


type RecipeModel = Alinder[ZVz] | Alinder[ActionAngle] | Frankel
type _Generator = Callable[[np.random.Generator], ParticleCatalogue[ActionAngle] | ParticleCatalogue[ZVz]]


def build_model_and_generator(data: ModelRecipeData) -> tuple[RecipeModel, _Generator]:
    """Build the model and bind its selection and sampler."""
    model = data["model"]
    selection = data.get("selection")
    match model["type"]:
        case "alinder-z-vz":
            parameters = model["parameters"]
            physical = Alinder.zvz(
                spiral=_spiral(parameters["spiral"]),
                background=GaussianMixture(components=tuple(GaussianComponent(**term) for term in parameters["background"])),
                scale_factor=parameters["scale_factor"],
            )
            return physical, _generator(data, physical, _physical_selection(selection))
        case "alinder-action-angle":
            parameters = model["parameters"]
            action = Alinder.action_angle(
                spiral=_spiral(parameters["spiral"]),
                background=ExponentialAction(**parameters["background"]),
            )
            return action, _generator(data, action, _action_selection(selection))
        case "frankel":
            parameters = model["parameters"]
            relation = PowerLawRelation(**parameters["relation"])
            frankel = Frankel(
                amplitude=parameters["amplitude"],
                time=parameters["time"],
                offset=parameters["offset"],
                background=ExponentialAction(**parameters["background"]),
                relation=relation,
                m=parameters.get("m", 1),
            )
            selected = _action_selection(selection, transforms=ActionAngleTransforms(relation=relation))
            return frankel, _generator(data, frankel, selected)


def _spiral(data: SpiralData) -> AlinderSpiral | tuple[AlinderSpiral, ...]:
    """Construct either a single arm or a sequence from the recipe."""
    if isinstance(data, list):
        return tuple(AlinderSpiral(**arm) for arm in data)
    return AlinderSpiral(**data)


def _generator[P: Points](
    data: ModelRecipeData, model: _RecipeModel[P], selection: Selection[P] | None
) -> Callable[[np.random.Generator], ParticleCatalogue[P]]:
    """Bind a model and selection to the recipe's sampling settings."""
    count = data["sampling"]["count"]
    validate_nonnegative("sampling count", count)
    if data["sampler"] == "grid-jitter-v2":
        grid = model.on_grid(
            _grid_edges("first_edges", data["grid"]["first_edges"]),
            _grid_edges("second_edges", data["grid"]["second_edges"]),
            selection=selection,
        )
        return lambda rng: grid.sample(count, rng=rng)

    max_retries = _batch_limit("max_retries", data["sampling"].get("max_retries", "unlimited"))
    max_selection_batches = _batch_limit("max_selection_batches", data["sampling"].get("max_selection_batches", 1_000))
    return lambda rng: model.sample(
        count, rng=rng, max_retries=max_retries, selection=selection, max_selection_batches=max_selection_batches
    )


def _batch_limit(name: str, value: int | Literal["unlimited"]) -> int | None:
    """Validate a batch limit and convert the unlimited marker to None."""
    if value == "unlimited":
        return None
    validate_nonnegative(name, value)
    return value


def _grid_edges(name: str, edges: GridEdges) -> onp.Array1D[np.float64]:
    """Expand a uniform bin specification or convert explicit edges."""
    if isinstance(edges, list):
        return np.asarray(edges, dtype=np.float64)

    lower, upper = _bounds(name, [edges["min"], edges["max"]])
    bins = edges["bins"]
    validate_positive(f"{name} bins", bins)
    return np.linspace(lower, upper, bins + 1, dtype=np.float64)


def _bounds(name: str, edges: list[float]) -> tuple[float, float]:
    """Validate the lower and upper bounds of an axis."""
    lower, upper = edges
    validate_finite(name, lower)
    validate_finite(name, upper)
    if lower >= upper:
        msg = f"{name} must have a lower bound strictly below its upper bound."
        raise ValueError(msg)
    return lower, upper


def _physical_selection(data: SelectionData | None) -> Selection[ZVz] | None:
    """Build an optional selection for physical Alinder."""
    if data is None:
        return None
    if data["type"] == "midplane-extinction":
        return MidplaneExtinction(**data["parameters"])
    parameters = data["parameters"]
    if parameters["plane"] != "z-vz":
        msg = "Physical Alinder recipes require a box selection in z-vz."
        raise ValueError(msg)
    return BoxSelection.zvz(
        _bounds("first_bounds", parameters["first_bounds"]), _bounds("second_bounds", parameters["second_bounds"])
    )


def _action_selection(
    data: SelectionData | None, *, transforms: ActionAngleTransforms | None = None
) -> Selection[ActionAngle] | None:
    """Build an optional native or converted selection for an action-angle model."""
    if data is None:
        return None
    if data["type"] == "midplane-extinction":
        if transforms is None:
            msg = "Midplane extinction requires z-vz coordinates or a Frankel frequency relation."
            raise ValueError(msg)
        return ConvertedSelection(
            point_type=ActionAngle, convert=transforms.to_harmonic_z_vz, target_selection=MidplaneExtinction(**data["parameters"])
        )

    parameters = data["parameters"]
    first = _bounds("first_bounds", parameters["first_bounds"])
    second = _bounds("second_bounds", parameters["second_bounds"])
    plane = parameters["plane"]
    if plane == "action-angle":
        return BoxSelection.action_angle(first, second)
    if plane == "action-cartesian":
        return ConvertedSelection(
            point_type=ActionAngle,
            convert=ActionAngle.to_cartesian,
            target_selection=BoxSelection.action_cartesian(first, second),
        )
    if transforms is None:
        msg = f"A {plane} box on an action-angle model requires a Frankel frequency relation."
        raise ValueError(msg)
    if plane == "frequency-angle":
        return ConvertedSelection(
            point_type=ActionAngle,
            convert=transforms.to_frequency_angle,
            target_selection=BoxSelection.frequency_angle(first, second),
        )
    return ConvertedSelection(
        point_type=ActionAngle, convert=transforms.to_harmonic_z_vz, target_selection=BoxSelection.zvz(first, second)
    )
