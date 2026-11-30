"""Shared typed structures used by the recipe format parsers."""

from __future__ import annotations

from typing import Final, Literal, NotRequired, TypedDict


class AxisData(TypedDict):
    min: float
    max: float
    bins: int


class _Grid(TypedDict):
    x: AxisData
    y: AxisData


class _GaussianParameters(TypedDict):
    x_scale: float
    y_scale: float
    amplitude: float
    variance: float
    x_offset: float
    y_offset: float


class _AlinderParameters(TypedDict):
    alpha: float
    b: float
    c: float
    theta0: float
    scale_factor: float
    rho: float
    winding: Literal[-1, 1]
    flattening_strength: float


class _GaussianEntry(TypedDict):
    type: Literal["gaussian-v1"]
    parameters: _GaussianParameters


class _AlinderEntry(TypedDict):
    type: Literal["alinder-v1"]
    parameters: _AlinderParameters


type ComponentEntry = _GaussianEntry | _AlinderEntry


class _Sampling(TypedDict):
    count: int
    seed: int
    bit_generator: Literal["PCG64"]


class ParsedRecipeData(TypedDict):
    """Typed dictionary returned by a validated recipe parser."""

    format: Literal["phasmix"]
    version: Literal[1]
    sampler: Literal["grid-jitter-v1"]
    grid: _Grid
    background: list[ComponentEntry]
    signal: list[ComponentEntry]
    sampling: _Sampling
    metadata: NotRequired[dict[str, str]]


class _Spiral(TypedDict):
    alpha: float
    b: float
    c: float
    theta0: float
    rho: float
    winding: NotRequired[Literal[-1, 1]]
    flattening_strength: NotRequired[float]


type SpiralData = _Spiral | list[_Spiral]


class _GaussianTerm(TypedDict):
    weight: float
    sigma_z: float
    sigma_vz: float
    mean_z: NotRequired[float]
    mean_vz: NotRequired[float]


class _ActionBackground(TypedDict):
    scale: float


class _PowerLaw(TypedDict):
    scale_jz: float
    scale_omegaz: float
    exponent: float


class _PhysicalParameters(TypedDict):
    spiral: SpiralData
    background: list[_GaussianTerm]
    scale_factor: float


class _ActionParameters(TypedDict):
    spiral: SpiralData
    background: _ActionBackground


class _FrankelParameters(TypedDict):
    amplitude: float
    time: float
    offset: float
    background: _ActionBackground
    relation: _PowerLaw
    m: NotRequired[int]


class _PhysicalModel(TypedDict):
    type: Literal["alinder-z-vz"]
    parameters: _PhysicalParameters


class _ActionModel(TypedDict):
    type: Literal["alinder-action-angle"]
    parameters: _ActionParameters


class _FrankelModel(TypedDict):
    type: Literal["frankel"]
    parameters: _FrankelParameters


class _BoxParameters(TypedDict):
    plane: Literal["z-vz", "action-angle", "action-cartesian", "frequency-angle"]
    first_bounds: list[float]
    second_bounds: list[float]


class _Box(TypedDict):
    type: Literal["box"]
    parameters: _BoxParameters


class _ExtinctionParameters(TypedDict):
    amplitude: float
    half_width: float
    transition_width: float


class _Extinction(TypedDict):
    type: Literal["midplane-extinction"]
    parameters: _ExtinctionParameters


type SelectionData = _Box | _Extinction


class _ModelSampling(_Sampling):
    max_retries: NotRequired[int | Literal["unlimited"]]
    max_selection_batches: NotRequired[int | Literal["unlimited"]]


class _ModelGrid(TypedDict):
    first_edges: list[float]
    second_edges: list[float]


class _ModelRecipeBase(TypedDict):
    format: Literal["phasmix"]
    version: Literal[2]
    model: _PhysicalModel | _ActionModel | _FrankelModel
    selection: NotRequired[SelectionData]
    metadata: NotRequired[dict[str, str]]


class _ContinuousRecipe(_ModelRecipeBase):
    sampler: Literal["continuous-v2"]
    sampling: _ModelSampling


class _GridRecipe(_ModelRecipeBase):
    sampler: Literal["grid-jitter-v2"]
    sampling: _Sampling
    grid: _ModelGrid


type ModelRecipeData = _ContinuousRecipe | _GridRecipe


__all__: Final[list[str]] = ["AxisData", "ComponentEntry", "ModelRecipeData", "ParsedRecipeData", "SelectionData", "SpiralData"]
