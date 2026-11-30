# phasmix-mock

Generate mock stellar phase spirals in physical or action-angle coordinates.
The package requires Python 3.13 or newer.

For the previous release, see the [v0.1.0 README][legacy-readme] and the
[version 1 YAML reference](docs/recipe-v1.md).

[legacy-readme]: https://github.com/pavyamsiri/phasmix-mock/blob/v0.1.0/README.md

## Sampling from a recipe

Version 2 recipes configure physical Alinder, action-angle Alinder, or Frankel.
They return a particle catalogue in the model's native coordinates.

```python
from phasmock.recipe import ModelRecipe

recipe = ModelRecipe.from_yaml("examples/frankel-grid.yaml")
catalogue = recipe.generate()
recipe.save_yaml("my-recipe.yaml")
```

Use `grid-jitter-v2` with explicit `first_edges` and `second_edges`, or use
`continuous-v2` and omit `grid`. Grid axes are `z` and `vz` for physical
Alinder and `Jz` and `thetaz` for the action-angle models. Both samplers record
the particle count and the PCG64 seed. An optional selection can specify a box
or midplane extinction. The [Frankel example](examples/frankel-grid.yaml) uses
a frequency-angle box on an action-angle grid.

An Alinder recipe's `spiral` can be a single parameter mapping or a sequence
of arm parameter mappings. The model uses the strongest arm modulation at
each point. In action-angle coordinates, it normalizes that modulation at
each action to preserve the intrinsic action distribution.

For Frankel, set `m` in the model parameters to choose the number of arms for
a single event. The default is `m: 1`.

`phasmock.recipe.load_recipe()` accepts either version. Version 1 recipes,
such as [the two-arm example](examples/two-arm.yaml), use the original
`grid-jitter-v1` sampler and return legacy mock particles.

Plot the legacy grid, version 2 continuous, and version 2 grid examples together:

```bash
uv run python examples/sample_recipes.py
```

Pass `--output recipes.png` to save the figure.
