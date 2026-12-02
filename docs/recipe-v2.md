# Version 2 YAML recipe reference

A version 2 recipe describes a model, a sampler, and optionally a selection.
Load it with `ModelRecipe.from_yaml(path)` or `phasmock.recipe.load_recipe(path)`.
Both return a `ModelRecipe` whose `generate()` method produces a
`ParticleCatalogue` in the model's native coordinates.

## Top-level fields

| Field | Value |
| --- | --- |
| `format` | Required. `phasmix` |
| `version` | Required. Integer `2` |
| `sampler` | Required. `continuous-v2` or `grid-jitter-v2` |
| `model` | Required. Mapping with `type` and `parameters` |
| `sampling` | Required. Particle count and random number settings |
| `grid` | Required for `grid-jitter-v2` only. Contains `first_edges` and `second_edges` |
| `selection` | Optional. Mapping with `type` and `parameters` |
| `metadata` | Optional mapping of string keys to string values. `description` is exposed as `recipe.description` |

Write YAML sequences as block lists with a dash on each item.

## Samplers

| Sampling field | Value |
| --- | --- |
| `count` | Required nonnegative integer number of particles |
| `seed` | Required nonnegative integer. Each call to `generate()` restarts from this seed |
| `bit_generator` | Required. `PCG64` |
| `max_retries` | Continuous only. Maximum intrinsic proposal batches, including the initial batch. A nonnegative integer or `unlimited` (default) |
| `max_selection_batches` | Continuous only. Maximum selection batches, including the initial batch. A nonnegative integer or `unlimited`. Default `1000` |

`continuous-v2` draws from the model and applies selection to the proposed
points. Omit `grid` for this sampler. Sampling raises an error if a batch limit
is reached before the requested count is filled.

`grid-jitter-v2` evaluates the density and any selection at cell centres.
It chooses cells in proportion to the resulting density times cell area and
draws points uniformly within them. Selection therefore applies to the cell
centre, and a jittered point can cross a selection boundary.

For each axis, use an explicit list of at least two finite, strictly increasing
edges for custom spacing, or a mapping with `min`, `max`, and `bins` for equal
spacing. The mapping requires finite bounds with `min < max` and a positive
integer bin count. It generates `bins + 1` edges, including both endpoints.
You can mix the two forms in one grid.

```yaml
grid:
  first_edges:
    min: -1.0
    max: 1.0
    bins: 100
  second_edges:
    min: -40.0
    max: 60.0
    bins: 100
```

| Model | `first_edges` | `second_edges` |
| --- | --- | --- |
| `alinder-z-vz` | Vertical position | Vertical velocity |
| `alinder-action-angle`, `frankel` | Nonnegative vertical action | Vertical angle in radians |

## Models

All model parameters below are required unless a default is given.

### `alinder-z-vz`

- `spiral` takes one arm mapping or a nonempty list of arm mappings.
- `scale_factor` is a positive scale relating vertical velocity to position.
- `background` is a nonempty list of Gaussian terms. Each term requires a
  positive `weight`, `sigma_z`, and `sigma_vz`. The mixture normalizes the
  weights. Each term can set `mean_z` and `mean_vz`, both defaulting to `0.0`.

The catalogue contains `ZVz` points.

### `alinder-action-angle`

- `spiral` takes the same arm mapping or list as `alinder-z-vz`.
- `background` is a mapping with a positive exponential action `scale`.

The catalogue contains `ActionAngle` points. The model normalizes the spiral
modulation over angle at each action to preserve the background action
distribution.

### Alinder arm parameters

| Field | Meaning | Default |
| --- | --- | --- |
| `alpha` | Modulation amplitude in [0, 1] | Required |
| `b` | Positive linear winding coefficient | Required |
| `c` | Nonnegative quadratic winding coefficient | Required |
| `theta0` | Angular offset in radians | Required |
| `rho` | Nonnegative midpoint of the flattening transition in phase-radius units | Required |
| `winding` | Integer direction, `-1` or `1` | `1` |
| `flattening_strength` | Positive width of the flattening transition | `0.1` |

When several arms are supplied, the model uses the strongest modulation at
each point.

### `frankel`

| Field | Meaning | Default |
| --- | --- | --- |
| `amplitude` | Modulation amplitude in [0, 1] | Required |
| `time` | Nonnegative elapsed time, in units reciprocal to the frequency scale | Required |
| `offset` | Phase offset in radians | Required |
| `m` | Positive integer number of arms for a single event | `1` |
| `background` | Mapping with a positive exponential action `scale` | Required |
| `relation` | Mapping with positive `scale_jz`, `scale_omegaz`, and `exponent` | Required |

The catalogue contains `ActionAngle` points. The relation gives the vertical
frequency at each action.

$$
\Omega_z(J_z) = \mathrm{scale\_omegaz}
\left(1 + \frac{J_z}{\mathrm{scale\_jz}}\right)^{-\mathrm{exponent}}
$$

## Selection

Omit `selection` to sample the full model. A `box` requires `plane`,
`first_bounds`, and `second_bounds`. Each bounds list contains two finite
numbers in lower-to-upper order with the lower bound strictly smaller.
The box includes both endpoints.

| Box plane | First bounds | Second bounds | Supported models |
| --- | --- | --- | --- |
| `z-vz` | Vertical position | Vertical velocity | Physical Alinder, Frankel |
| `action-angle` | Vertical action | Vertical angle | Action–angle Alinder, Frankel |
| `action-cartesian` | Action–Cartesian X | Action–Cartesian Y | Action–angle Alinder, Frankel |
| `frequency-angle` | Vertical frequency | Vertical angle | Frankel |

`midplane-extinction` requires `amplitude` in [0, 1], a nonnegative
`half_width`, and a positive `transition_width`. Both widths use vertical
position units. This selection is available for physical Alinder and
Frankel. Frankel uses its frequency relation to convert points into
harmonic position–velocity coordinates for a `z-vz` box or midplane extinction.
The catalogue stays in the model's native coordinates.

## Examples

This recipe continuously samples a single Alinder arm in action–angle
coordinates.

```yaml
format: phasmix
version: 2
sampler: continuous-v2
model:
  type: alinder-action-angle
  parameters:
    spiral:
      alpha: 0.8
      b: 0.25
      c: 0.0
      theta0: 0.4
      rho: 0.3
    background:
      scale: 4.0
sampling:
  count: 10000
  seed: 2023
  bit_generator: PCG64
```

The bundled recipes show additional configurations.

- [Continuous physical Alinder with midplane extinction](../examples/alinder-continuous.yaml)
- [Two-arm physical Alinder on a position–velocity grid](../examples/two-arm.yaml)
- [Frankel on an unequal action–angle grid with a frequency–angle box](../examples/frankel-grid.yaml)
