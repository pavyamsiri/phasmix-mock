"""YAML-specific schema and loading for recipes."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

import strictyaml
from strictyaml.validators import Validator

if TYPE_CHECKING:
    from collections.abc import Mapping
    from os import PathLike
    from typing import Literal

    from strictyaml.yamllocation import YAMLChunk

    from phasmock._recipe_types import ModelRecipeData


class _TaggedSchema(Validator):
    """Select a parameter schema using the required type tag."""

    def __init__(self, parameters: dict[str, strictyaml.Map]) -> None:
        self._parameters: Final[Mapping[str, strictyaml.Map]] = parameters
        self._envelope: strictyaml.Map = strictyaml.Map(
            {"type": strictyaml.Enum(list(parameters)), "parameters": strictyaml.Any()}
        )

    @override
    def __call__(self, chunk: YAMLChunk) -> strictyaml.YAML:
        component = self._envelope(chunk)
        parameter_name = cast("str", component["type"].data)
        component["parameters"].revalidate(self._parameters[parameter_name])
        return component

    def to_yaml(self, data: object) -> object:
        """Serialize data using the map for its type tag."""
        component = cast("dict[str, object]", data)
        tag = component.get("type")
        if not isinstance(tag, str) or tag not in self._parameters:
            msg = f"Unsupported recipe type {tag!r}."
            raise ValueError(msg)
        component_schema = strictyaml.Map(
            {
                "type": strictyaml.Enum(list(self._parameters)),
                "parameters": self._parameters[tag],
            }
        )
        return component_schema.to_yaml(component)


def model_recipe_schema(sampler: Literal["continuous-v2", "grid-jitter-v2"]) -> strictyaml.Map:
    """Build the version-2 YAML schema for the given sampler."""
    arm = strictyaml.Map(
        {
            "alpha": strictyaml.Float(),
            "b": strictyaml.Float(),
            "c": strictyaml.Float(),
            "theta0": strictyaml.Float(),
            "rho": strictyaml.Float(),
            strictyaml.Optional("winding", default=1): strictyaml.Enum([-1, 1], item_validator=strictyaml.Int()),
            strictyaml.Optional("flattening_strength", default=0.1): strictyaml.Float(),
        }
    )
    spiral = arm | strictyaml.Seq(arm)
    gaussian = strictyaml.Map(
        {
            "weight": strictyaml.Float(),
            "sigma_z": strictyaml.Float(),
            "sigma_vz": strictyaml.Float(),
            strictyaml.Optional("mean_z", default=0.0): strictyaml.Float(),
            strictyaml.Optional("mean_vz", default=0.0): strictyaml.Float(),
        }
    )
    exponential = strictyaml.Map({"scale": strictyaml.Float()})
    model = _TaggedSchema(
        {
            "alinder-z-vz": strictyaml.Map(
                {"spiral": spiral, "background": strictyaml.Seq(gaussian), "scale_factor": strictyaml.Float()}
            ),
            "alinder-action-angle": strictyaml.Map({"spiral": spiral, "background": exponential}),
            "frankel": strictyaml.Map(
                {
                    "amplitude": strictyaml.Float(),
                    "time": strictyaml.Float(),
                    "offset": strictyaml.Float(),
                    strictyaml.Optional("m", default=1): strictyaml.Int(),
                    "background": exponential,
                    "relation": strictyaml.Map(
                        {
                            "scale_jz": strictyaml.Float(),
                            "scale_omegaz": strictyaml.Float(),
                            "exponent": strictyaml.Float(),
                        }
                    ),
                }
            ),
        }
    )
    selection = _TaggedSchema(
        {
            "box": strictyaml.Map(
                {
                    "plane": strictyaml.Enum(["z-vz", "action-angle", "action-cartesian", "frequency-angle"]),
                    "first_bounds": strictyaml.FixedSeq([strictyaml.Float(), strictyaml.Float()]),
                    "second_bounds": strictyaml.FixedSeq([strictyaml.Float(), strictyaml.Float()]),
                }
            ),
            "midplane-extinction": strictyaml.Map(
                {
                    "amplitude": strictyaml.Float(),
                    "half_width": strictyaml.Float(),
                    "transition_width": strictyaml.Float(),
                }
            ),
        }
    )
    sampling: dict[object, Validator] = {
        "count": strictyaml.Int(),
        "seed": strictyaml.Int(),
        "bit_generator": strictyaml.Enum(["PCG64"]),
    }
    fields: dict[object, Validator] = {
        "format": strictyaml.Enum(["phasmix"]),
        "version": strictyaml.Enum([2], item_validator=strictyaml.Int()),
        "sampler": strictyaml.Enum([sampler]),
        "sampling": strictyaml.Map(sampling),
        "model": model,
        strictyaml.Optional("selection"): selection,
        strictyaml.Optional("metadata"): strictyaml.MapPattern(strictyaml.Str(), strictyaml.Str()),
    }
    if sampler == "continuous-v2":
        limit = strictyaml.Int() | strictyaml.Enum(["unlimited"])
        sampling[strictyaml.Optional("max_retries")] = limit
        sampling[strictyaml.Optional("max_selection_batches")] = limit
        fields["sampling"] = strictyaml.Map(sampling)
    else:
        edges = strictyaml.Seq(strictyaml.Float()) | strictyaml.Map(
            {"min": strictyaml.Float(), "max": strictyaml.Float(), "bins": strictyaml.Int()}
        )
        fields["grid"] = strictyaml.Map({"first_edges": edges, "second_edges": edges})
    return strictyaml.Map(fields)


def load_recipe_data(path: str | PathLike[str]) -> ModelRecipeData:
    """Read a YAML recipe and validate it against the version-2 sampler schema."""
    contents = Path(path).read_text(encoding="utf-8")
    header = strictyaml.MapCombined(
        {
            "version": strictyaml.Int(),
            "sampler": strictyaml.Str(),
        },
        strictyaml.Str(),
        strictyaml.Any(),
    )
    data = strictyaml.load(contents, header)
    version = data["version"].data
    if version != 2:
        msg = f"Unsupported recipe version {version!r}. This release requires version 2."
        raise ValueError(msg)

    sampler = data["sampler"].data
    if sampler == "continuous-v2":
        return cast("ModelRecipeData", strictyaml.load(contents, model_recipe_schema("continuous-v2")).data)
    if sampler == "grid-jitter-v2":
        return cast("ModelRecipeData", strictyaml.load(contents, model_recipe_schema("grid-jitter-v2")).data)
    msg = f"Unsupported sampler {sampler!r} for recipe version 2."
    raise ValueError(msg)


def model_recipe_document(data: ModelRecipeData) -> strictyaml.YAML:
    """Validate a version-2 recipe dictionary and create its YAML document."""
    return strictyaml.as_document(data, model_recipe_schema(data["sampler"]))
