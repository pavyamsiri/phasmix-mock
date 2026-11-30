"""Portable, versioned recipes for (mostly)-deterministic mock generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, assert_never, cast

import numpy as np

from phasmock._recipe_types import ModelRecipeData
from phasmock._recipe_v2 import build_model_and_generator
from phasmock._recipe_yaml import load_recipe_data, model_recipe_document

if TYPE_CHECKING:
    from os import PathLike
    from typing import Final, Literal

    from phasmock.models import ActionAngle, Alinder, Frankel, ParticleCatalogue, ZVz

__all__: Final[list[str]] = ["ModelRecipe", "ModelRecipeData", "RngSpec", "load_recipe"]

type SupportedRng = Literal["PCG64"]


@dataclass(frozen=True)
class RngSpec:
    """Specification of the RNG used for mock data generators.

    Attributes
    ----------
    kind : SupportedRng
        The type of RNG.
    seed : int
        The RNG seed.

    """

    kind: SupportedRng
    seed: int

    def __post_init__(self) -> None:
        """Validate the bit generator kind."""
        if self.kind != "PCG64":
            msg = f"{self.kind} is not a supported RNG."
            raise ValueError(msg)

    def to_generator(self) -> np.random.Generator:
        """Create a fresh generator initialized with this recipe seed."""
        match self.kind:
            case "PCG64":
                return np.random.Generator(np.random.PCG64(self.seed))
            case kind:  # pyright: ignore[reportUnnecessaryComparison]
                assert_never(kind)


class ModelRecipe:
    """A version-2 recipe for generating a catalogue with the model API."""

    def __init__(self, data: ModelRecipeData) -> None:
        """Validate and bind a recipe's model and sampling settings.

        Parameters
        ----------
        data : ModelRecipeData
            The version-2 recipe configuration.

        """
        # Retain the validated YAML so the serialized recipe stays tied to the generator.
        document = model_recipe_document(data)
        parsed = cast("ModelRecipeData", document.data)
        sampling = parsed["sampling"]
        if sampling["seed"] < 0:
            msg = "The RNG seed must be nonnegative."
            raise ValueError(msg)

        self._yaml: Final[str] = document.as_yaml()
        self._rng: Final[RngSpec] = RngSpec(kind=sampling["bit_generator"], seed=sampling["seed"])
        self._num_samples: Final[int] = sampling["count"]
        self._description: Final[str | None] = parsed.get("metadata", {}).get("description")
        self._model, self._generate = build_model_and_generator(parsed)

    @property
    def model(self) -> Alinder[ZVz] | Alinder[ActionAngle] | Frankel:
        """The model configured by the recipe."""
        return self._model

    @property
    def rng(self) -> RngSpec:
        """RngSpec: The RNG specification used for each generation."""
        return self._rng

    @property
    def num_samples(self) -> int:
        """int: The requested number of particles."""
        return self._num_samples

    @property
    def description(self) -> str | None:
        """The recipe description, if supplied."""
        return self._description

    def generate(self) -> ParticleCatalogue[ZVz] | ParticleCatalogue[ActionAngle]:
        """Generate a catalogue in the model's native coordinates."""
        return self._generate(self._rng.to_generator())

    @classmethod
    def from_yaml(cls, path: str | PathLike[str]) -> ModelRecipe:
        """Load a version-2 YAML recipe.

        Parameters
        ----------
        path : str or PathLike[str]
            The YAML recipe path.

        Returns
        -------
        recipe : ModelRecipe
            The validated recipe.

        """
        return cls(load_recipe_data(path))

    def save_yaml(self, path: str | PathLike[str]) -> None:
        """Save the validated recipe as YAML.

        Parameters
        ----------
        path : str or PathLike[str]
            The output path.

        """
        _ = Path(path).write_text(self._yaml, encoding="utf-8")


def load_recipe(path: str | PathLike[str]) -> ModelRecipe:
    """Load a version-2 YAML recipe."""
    return ModelRecipe.from_yaml(path)
