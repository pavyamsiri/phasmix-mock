# ruff: noqa: INP001
"""Plot physical and Cartesian Alinder samples and frequency-angle Frankel samples.

Run with `uv run python examples/sample_models.py`. Pass `--output samples.png`
to save the figure instead of opening a window.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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


def main() -> None:
    """Generate and plot continuous and grid catalogues with and without selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=8_000, help="Particles per panel.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output", type=Path, help="Save the figure to this path.")
    args = parser.parse_args()
    count = int(args.count)
    rng = np.random.default_rng(int(args.seed))
    output: Path | None = args.output

    physical = Alinder.zvz(
        spiral=AlinderSpiral(alpha=0.8, b=0.12, c=0.0, theta0=0.4, rho=0.08),
        background=GaussianMixture(
            components=(
                GaussianComponent(weight=3.0, sigma_z=0.35, sigma_vz=13.0),
                GaussianComponent(weight=1.0, sigma_z=0.65, sigma_vz=23.0),
            )
        ),
        scale_factor=35.0,
    )
    action = Alinder.action_angle(
        spiral=AlinderSpiral(alpha=0.8, b=0.25, c=0.0, theta0=0.4, rho=0.3),
        background=ExponentialAction(scale=4.0),
    )
    relation = PowerLawRelation()
    frankel = Frankel(amplitude=0.8, time=0.65, offset=0.3, background=ExponentialAction(scale=4.0), relation=relation)

    z_edges = np.linspace(-1.8, 1.8, 121)
    vz_edges = np.linspace(-60.0, 60.0, 121)
    jz_edges = np.linspace(0.0, 24.0, 121)
    angle_edges = np.linspace(0.0, 2.0 * np.pi, 121)

    extinction = MidplaneExtinction(amplitude=0.9, half_width=0.1, transition_width=0.05)
    action_window = BoxSelection.action_angle((1.0, 12.0), (0.0, 1.5 * np.pi))
    transforms = ActionAngleTransforms(relation=relation)
    frequency_window = ConvertedSelection(
        point_type=ActionAngle,
        convert=transforms.to_frequency_angle,
        target_selection=BoxSelection.frequency_angle((52.0, 65.0), (0.0, 2.0 * np.pi)),
    )

    # The grid paths apply selection at cell centres before jittering.
    physical_samples = (
        physical.sample(count, rng=rng).points,
        physical.on_grid(z_edges, vz_edges).sample(count, rng=rng).points,
        physical.sample(count, rng=rng, selection=extinction).points,
        physical.on_grid(z_edges, vz_edges, selection=extinction).sample(count, rng=rng).points,
    )
    action_samples = (
        action.sample(count, rng=rng),
        action.on_grid(jz_edges, angle_edges).sample(count, rng=rng),
        action.sample(count, rng=rng, selection=action_window),
        action.on_grid(jz_edges, angle_edges, selection=action_window).sample(count, rng=rng),
    )
    action_cartesian = tuple(sample.transform(ActionAngle.to_cartesian).points for sample in action_samples)
    frankel_samples = (
        frankel.sample(count, rng=rng),
        frankel.on_grid(jz_edges, angle_edges).sample(count, rng=rng),
        frankel.sample(count, rng=rng, selection=frequency_window),
        frankel.on_grid(jz_edges, angle_edges, selection=frequency_window).sample(count, rng=rng),
    )
    frankel_frequency = tuple(transforms.to_frequency_angle(sample.points) for sample in frankel_samples)

    rows = (
        ("Physical Alinder", r"$z$", r"$v_z$", tuple((points.z, points.vz) for points in physical_samples)),
        ("Action-angle Alinder", r"$X_z$", r"$Y_z$", tuple((points.xz, points.yz) for points in action_cartesian)),
        ("Frankel", r"$\theta_z$", r"$\Omega_z$", tuple((points.thetaz, points.omegaz) for points in frankel_frequency)),
    )
    titles = ("Continuous", "Grid", "Continuous with selection", "Grid with selection")
    fig = plt.figure(figsize=(13, 9), layout="constrained")  # pyright: ignore[reportUnknownMemberType]
    for row_index, (name, xlabel, ylabel, samples) in enumerate(rows):
        # Use the same axis limits across a row so the effect of selection is visible.
        first_axis = np.concatenate([x for x, _ in samples])
        second_axis = np.concatenate([y for _, y in samples])
        for col_index, (title, (x, y)) in enumerate(zip(titles, samples, strict=True)):
            ax = fig.add_subplot(len(rows), len(titles), row_index * len(titles) + col_index + 1)
            ax.hexbin(x, y, gridsize=45, mincnt=1, cmap="viridis")  # pyright: ignore[reportUnknownMemberType]
            ax.set_title(title)  # pyright: ignore[reportUnknownMemberType]
            ax.set_xlabel(xlabel)  # pyright: ignore[reportUnknownMemberType]
            ax.set_ylabel(f"{name}\n{ylabel}" if col_index == 0 else ylabel)  # pyright: ignore[reportUnknownMemberType]
            if count:
                ax.set_xlim(float(first_axis.min()), float(first_axis.max()))
                ax.set_ylim(float(second_axis.min()), float(second_axis.max()))

    if output is None:
        plt.show()  # pyright: ignore[reportUnknownMemberType]
    else:
        fig.savefig(output, dpi=160)  # pyright: ignore[reportUnknownMemberType]
    plt.close(fig)


if __name__ == "__main__":
    main()
