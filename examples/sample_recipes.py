# ruff: noqa: INP001
"""Plot particles from legacy and version-2 YAML recipes.

Run with `uv run python examples/sample_recipes.py`. Pass YAML paths to plot
your own recipes, or pass `--output recipes.png` to save the figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from phasmock.models import ActionAngle, ActionAngleTransforms, Frankel
from phasmock.recipe import MockRecipe, load_recipe


def main() -> None:
    """Load each recipe, generate its particles, and plot their counts."""
    examples = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recipes",
        nargs="*",
        type=Path,
        default=[examples / name for name in ("two-arm.yaml", "alinder-continuous.yaml", "frankel-grid.yaml")],
        help="YAML recipes to run. Defaults to the three bundled examples.",
    )
    parser.add_argument("--output", type=Path, help="Save the figure to this path.")
    args = parser.parse_args()
    paths: list[Path] = args.recipes
    output: Path | None = args.output
    fig = plt.figure(figsize=(4.5 * len(paths), 4.5), layout="constrained")  # pyright: ignore[reportUnknownMemberType]

    for index, path in enumerate(paths, start=1):
        recipe = load_recipe(path)
        if isinstance(recipe, MockRecipe):
            particles = recipe.generate()
            first, second = particles.x, particles.y
            xlabel, ylabel = r"$z$", r"$v_z$"
        else:
            points = recipe.generate().points
            model = recipe.model
            if isinstance(points, ActionAngle):
                if isinstance(model, Frankel):
                    frequency = ActionAngleTransforms(relation=model.relation).to_frequency_angle(points)
                    first, second = frequency.thetaz, frequency.omegaz
                    xlabel, ylabel = r"$\theta_z$", r"$\Omega_z$"
                else:
                    cartesian = ActionAngle.to_cartesian(points)
                    first, second = cartesian.xz, cartesian.yz
                    xlabel, ylabel = r"$X_z$", r"$Y_z$"
            else:
                first, second = points.z, points.vz
                xlabel, ylabel = r"$z$", r"$v_z$"

        ax = fig.add_subplot(1, len(paths), index)
        ax.hexbin(first, second, gridsize=45, mincnt=1, cmap="viridis")  # pyright: ignore[reportUnknownMemberType]
        ax.set_title(f"{path.stem}\n{first.size:,} particles, seed {recipe.rng.seed}")  # pyright: ignore[reportUnknownMemberType]
        ax.set_xlabel(xlabel)  # pyright: ignore[reportUnknownMemberType]
        ax.set_ylabel(ylabel)  # pyright: ignore[reportUnknownMemberType]

    if output is None:
        plt.show()  # pyright: ignore[reportUnknownMemberType]
    else:
        fig.savefig(output, dpi=160)  # pyright: ignore[reportUnknownMemberType]
    plt.close(fig)


if __name__ == "__main__":
    main()
