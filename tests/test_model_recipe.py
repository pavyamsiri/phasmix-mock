"""Version-2 recipe generation and YAML round-trip tests."""

from pathlib import Path

import numpy as np
import pytest
from strictyaml import YAMLValidationError

from phasmock.models import ActionAngle, Frankel, ZVz
from phasmock.recipe import ModelRecipe, load_recipe

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

PHYSICAL_MODEL = """\
model:
  type: alinder-z-vz
  parameters:
    spiral:
      alpha: 0.5
      b: 0.2
      c: 0.0
      theta0: 0.0
      rho: 0.1
    background:
    - weight: 1.0
      sigma_z: 0.4
      sigma_vz: 20.0
    scale_factor: 40.0
selection:
  type: midplane-extinction
  parameters:
    amplitude: 0.9
    half_width: 0.1
    transition_width: 0.05
"""
ACTION_MODEL = """\
model:
  type: alinder-action-angle
  parameters:
    spiral:
      alpha: 0.5
      b: 0.2
      c: 0.0
      theta0: 0.0
      rho: 0.1
    background:
      scale: 4.0
selection:
  type: box
  parameters:
    plane: action-cartesian
    first_bounds:
    - -2.0
    - 2.0
    second_bounds:
    - -2.0
    - 2.0
"""
SAMPLING = """\
sampling:
  count: 64
  seed: 43
  bit_generator: PCG64
"""
GRID = """\
grid:
  first_edges:
  - 0.0
  - 0.1
  - 1.0
  second_edges:
  - 0.0
  - 0.5
  - 1.0
"""


@pytest.mark.parametrize("sampler", ["continuous-v2", "grid-jitter-v2"])
@pytest.mark.parametrize(
    ("model", "point_type"),
    [(PHYSICAL_MODEL, ZVz), (ACTION_MODEL, ActionAngle), ("frankel", ActionAngle)],
)
def test_recipe_round_trip(tmp_path: Path, model: str, point_type: type[ZVz | ActionAngle], sampler: str) -> None:
    """Both sampling modes reload with identical seeded particle coordinates."""
    if model == "frankel":
        contents = (EXAMPLES / "frankel-grid.yaml").read_text(encoding="utf-8")
        if sampler == "continuous-v2":
            start = contents.index("grid:\n")
            stop = contents.index("selection:\n")
            contents = (contents[:start] + contents[stop:]).replace("grid-jitter-v2", sampler)
    else:
        contents = f"format: phasmix\nversion: 2\nsampler: {sampler}\n" + model + SAMPLING
        if sampler == "grid-jitter-v2":
            contents += GRID
        else:
            contents += "  max_retries: 50\n  max_selection_batches: unlimited\n"
    source = tmp_path / "source.yaml"
    _ = source.write_text(contents, encoding="utf-8")
    recipe = load_recipe(source)
    assert isinstance(recipe, ModelRecipe)
    points = recipe.generate().points
    assert isinstance(points, point_type)
    assert points.first_axis().size == recipe.num_samples

    target = tmp_path / "round-trip.yaml"
    recipe.save_yaml(target)
    reloaded = ModelRecipe.from_yaml(target)
    assert reloaded.rng == recipe.rng
    assert reloaded.description == recipe.description
    reloaded_points = reloaded.generate().points
    np.testing.assert_array_equal(reloaded_points.first_axis(), points.first_axis())
    np.testing.assert_array_equal(reloaded_points.second_axis(), points.second_axis())


@pytest.mark.parametrize(
    ("sampler", "grid"),
    [("continuous-v2", GRID), ("grid-jitter-v2", "")],
)
def test_sampler_grid_mismatch(tmp_path: Path, sampler: str, grid: str) -> None:
    """Require edges only for the grid sampler."""
    source = tmp_path / "invalid.yaml"
    _ = source.write_text(
        f"format: phasmix\nversion: 2\nsampler: {sampler}\n" + ACTION_MODEL + SAMPLING + grid,
        encoding="utf-8",
    )
    with pytest.raises(YAMLValidationError):
        _ = load_recipe(source)


def test_uniform_grid_edges_round_trip(tmp_path: Path) -> None:
    """Uniform and explicit edges produce identical seeded catalogues."""
    header = "format: phasmix\nversion: 2\nsampler: grid-jitter-v2\n" + ACTION_MODEL + SAMPLING
    source = tmp_path / "grid.yaml"
    _ = source.write_text(header + GRID, encoding="utf-8")
    expected = load_recipe(source).generate().points

    compact = GRID.replace("  - 0.0\n  - 0.5\n  - 1.0\n", "    min: 0.0\n    max: 1.0\n    bins: 2\n")
    _ = source.write_text(header + compact, encoding="utf-8")
    recipe = load_recipe(source)
    recipe.save_yaml(source)
    assert "bins: 2" in source.read_text(encoding="utf-8")
    actual = load_recipe(source).generate().points
    np.testing.assert_array_equal(actual.first_axis(), expected.first_axis())
    np.testing.assert_array_equal(actual.second_axis(), expected.second_axis())


def test_version_one_rejected(tmp_path: Path) -> None:
    """Report the unsupported recipe version before validating model fields."""
    source = tmp_path / "v1.yaml"
    _ = source.write_text("format: phasmix\nversion: 1\nsampler: grid-jitter-v1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported recipe version 1"):
        _ = load_recipe(source)


def test_multiple_arms_round_trip(tmp_path: Path) -> None:
    """A version-2 recipe can store and reload a sequence of Alinder arms."""
    contents = ACTION_MODEL.replace(
        "      alpha: 0.5\n      b: 0.2\n      c: 0.0\n      theta0: 0.0\n      rho: 0.1\n",
        "    - alpha: 0.5\n      b: 0.2\n      c: 0.0\n      theta0: 0.0\n      rho: 0.1\n"
        "    - alpha: 0.5\n      b: 0.2\n      c: 0.0\n      theta0: 3.141592653589793\n      rho: 0.1\n",
    )
    source = tmp_path / "multiple-arms.yaml"
    _ = source.write_text("format: phasmix\nversion: 2\nsampler: grid-jitter-v2\n" + contents + SAMPLING + GRID, encoding="utf-8")
    recipe = ModelRecipe.from_yaml(source)
    target = tmp_path / "saved.yaml"
    recipe.save_yaml(target)
    assert "3.141592653589793" in target.read_text(encoding="utf-8")
    np.testing.assert_array_equal(
        recipe.generate().points.second_axis(),
        ModelRecipe.from_yaml(target).generate().points.second_axis(),
    )


def test_frankel_harmonic_round_trip(tmp_path: Path) -> None:
    """Preserve an explicit Frankel harmonic and its seeded grid sample."""
    source = tmp_path / "two-arm-frankel.yaml"
    contents = (EXAMPLES / "frankel-grid.yaml").read_text(encoding="utf-8")
    contents = "".join(line for line in contents.splitlines(keepends=True) if not line.startswith("    m:"))
    _ = source.write_text(contents.replace("  parameters:\n", "  parameters:\n    m: 2\n", 1), encoding="utf-8")
    recipe = ModelRecipe.from_yaml(source)
    assert isinstance(recipe.model, Frankel)
    assert recipe.model.m == 2
    target = tmp_path / "saved.yaml"
    recipe.save_yaml(target)
    reloaded = ModelRecipe.from_yaml(target)
    assert isinstance(reloaded.model, Frankel)
    assert reloaded.model.m == 2
    np.testing.assert_array_equal(recipe.generate().points.second_axis(), reloaded.generate().points.second_axis())
