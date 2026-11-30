# Recipe V1

phasmix-mock v0.1.0 reads version 1 recipes with `MockRecipe.from_yaml()`.
A recipe specifies the components of the model, the sampling grid, and the
random number generator. The [two-arm recipe from the v0.1.0 tag][two-arm-v1]
is a complete example.

[two-arm-v1]: https://github.com/pavyamsiri/phasmix-mock/blob/v0.1.0/examples/two-arm.yaml

## Top-level fields

| Field | Value |
| --- | --- |
| `format` | `phasmix` |
| `version` | Integer `1` |
| `sampler` | `grid-jitter-v1` |
| `grid` | Mappings for both axes, `x` (vertical position) and `y` (vertical velocity) |
| `background` | List containing at least one component |
| `signal` | List of components, or `[]` for a background-only model |
| `sampling` | Particle count and random number generator settings |
| `metadata` | Optional mapping of string keys to string values |

All top-level fields except `metadata` are required. The loader uses
`metadata.description` as the recipe description. Other metadata entries are
discarded when loading the recipe into Python.

## Grid and sampling

Each axis requires numeric `min` and `max` bounds and a positive integer
`bins` count. Use `min < max`. The bounds span `bins` equally spaced cells,
so an axis with 256 bins has 257 edges. When saving a recipe from Python,
provide strictly increasing, evenly spaced edges on both axes.

The `sampling` mapping requires these three fields.

| Field | Value |
| --- | --- |
| `count` | Positive integer number of particles |
| `seed` | Nonnegative integer seed |
| `bit_generator` | `PCG64` |

The sampler evaluates the model at cell centres, selects cells in proportion
to their weights, and draws positions uniformly within the selected cells.

## Components

Each component requires a `type` tag and a `parameters` mapping. The schema
accepts either component type in either list. Typically `gaussian-v1` supplies
the smooth background and `alinder-v1` supplies the spiral modulation.
`MockModel` sums the background components and takes the maximum of the
signal components at each grid cell. An empty signal supplies a factor of one.

### `gaussian-v1`

| Parameter | Meaning | Default |
| --- | --- | --- |
| `x_scale` | Positive scale along the vertical position axis | Required |
| `y_scale` | Positive scale along the vertical velocity axis | Required |
| `amplitude` | Nonnegative peak amplitude | Required |
| `variance` | Positive width parameter in scaled coordinates | Required |
| `x_offset` | Finite position offset field | `0.0` |
| `y_offset` | Finite velocity offset field | `0.0` |

In v0.1.0, the Gaussian evaluator ignores both offset fields and evaluates the
component about the origin.

### `alinder-v1`

| Parameter | Meaning | Default |
| --- | --- | --- |
| `alpha` | Nonnegative spiral amplitude | Required |
| `b` | Positive linear winding coefficient | Required |
| `c` | Nonnegative quadratic winding coefficient | Required |
| `theta0` | Finite angular offset in radians | Required |
| `scale_factor` | Positive scale relating vertical velocity to position | Required |
| `rho` | Nonnegative phase radius at the midpoint of the flattening transition | Required |
| `winding` | Integer winding direction, `-1` or `1` | `1` |
| `flattening_strength` | Positive width of the flattening transition in phase-radius units | `0.1` |
