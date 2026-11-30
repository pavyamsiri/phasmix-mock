# phasmix-mock

Generate mock stellar phase spirals in vertical position–velocity or
action–angle coordinates. Construct a model in Python or describe the model
and sampling settings in a [version 2 YAML recipe](docs/recipe-v2.md).

## Installation

Use Python 3.13 or newer. Install from Git into your environment with one of
these commands. Use `uv add` to add the dependency to a uv project.

```bash
python -m pip install git+https://github.com/pavyamsiri/phasmix-mock.git@main
uv pip install git+https://github.com/pavyamsiri/phasmix-mock.git@main
uv add git+https://github.com/pavyamsiri/phasmix-mock.git@main
```

## Construct a model in Python

The physical Alinder model represents the density in the vertical phase plane
as the product of a smooth background and a spiral modulation.

$$
N(z, V_z) = P(z, V_z) \, B(z, V_z)
$$

In the example below, a Gaussian mixture supplies the background $B$ and an
Alinder spiral supplies the modulation $P$. The model also accepts a sequence
of arms and uses the strongest modulation at each point.
[Alinder et al. (2023)](https://doi.org/10.1051/0004-6361/202346560)

```python
from phasmock.models import Alinder, AlinderSpiral, GaussianComponent, GaussianMixture

model = Alinder.zvz(
    spiral=AlinderSpiral(alpha=0.8, b=0.12, c=0.0, theta0=0.4, rho=0.08),
    background=GaussianMixture(
        components=(GaussianComponent(weight=1.0, sigma_z=0.35, sigma_vz=13.0),)
    ),
    scale_factor=35.0,
)

catalogue = model.sample(10_000, rng=2023)
z, vz = catalogue.points.z, catalogue.points.vz
```

| Model | Construction | Catalogue coordinates |
| --- | --- | --- |
| Physical Alinder | `Alinder.zvz(spiral=..., background=..., scale_factor=...)` with a `GaussianMixture` background | `ZVz` with `z` and `vz` |
| Action–angle Alinder | `Alinder.action_angle(spiral=..., background=...)` with an `ExponentialAction` background | `ActionAngle` with `jz` and `thetaz` |
| Frankel | `Frankel(amplitude=..., time=..., offset=..., background=..., relation=..., m=1)` with an `ExponentialAction` background and a frequency relation such as `PowerLawRelation` | `ActionAngle` with `jz` and `thetaz` |

Use `model.density(points)` to evaluate the density at supplied coordinates.
Use `model.on_grid(first_edges, second_edges)` to evaluate it at grid cell
centres. The resulting `ModelGrid` exposes `density` and provides
`grid.sample(count, rng=seed)` for sampling within cells. Physical grids take
position and velocity edges. Action–angle grids take action and angle edges.

Both `sample()` and `on_grid()` accept a `selection` argument. Use
`MidplaneExtinction` to model reduced coverage near the midplane or
`BoxSelection` to restrict the sample to coordinate bounds. Use
`ConvertedSelection` to apply a selection in a different coordinate system.
`ParticleCatalogue.transform()` converts the resulting coordinates, for
example to action–Cartesian with `ActionAngle.to_cartesian` or to frequency–angle
with `ActionAngleTransforms.to_frequency_angle`.

## Recipes

A recipe records a model, a sampler, the particle count and PCG64 seed, and
optionally a selection. Each call to `generate()` starts from the recipe's
seed. Use `ModelRecipe.from_yaml()` or `load_recipe()` to read a file,
`ModelRecipe(data)` to build a recipe from a Python mapping, and `save_yaml()`
to write it to disk.

```python
from phasmock.recipe import ModelRecipe

recipe = ModelRecipe.from_yaml("examples/alinder-continuous.yaml")
catalogue = recipe.generate()
recipe.save_yaml("my-recipe.yaml")
```

The [version 2 recipe reference](docs/recipe-v2.md) describes the fields,
defaults, and supported coordinate planes. The bundled recipes demonstrate
[a two-arm physical grid](examples/two-arm.yaml),
[continuous Alinder sampling with extinction](examples/alinder-continuous.yaml),
and [a Frankel grid with a frequency–angle selection](examples/frankel-grid.yaml).

## Version 0.1.0

Use [v0.1.0][legacy-readme] for the original Python API and version 1 recipes.
See the [version 1 YAML reference](docs/recipe-v1.md) for that format.

[legacy-readme]: https://github.com/pavyamsiri/phasmix-mock/blob/v0.1.0/README.md
