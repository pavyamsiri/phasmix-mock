"""Checks for Frankel's single-event harmonic."""

import numpy as np
import pytest

from phasmock.models import ActionAngle, ExponentialAction, Frankel, PowerLawRelation


def test_two_arm_density_and_sampling() -> None:
    """A two-arm model repeats every half turn and preserves the action marginal."""
    relation = PowerLawRelation()
    background = ExponentialAction(scale=4.0)
    model = Frankel(amplitude=0.8, time=0.65, offset=0.3, background=background, relation=relation, m=2)
    actions = np.full(4, 3.0)
    phase = relation.to_omegaz(actions) * model.time + model.offset
    points = ActionAngle(jz=actions, thetaz=phase + np.arange(4) * (np.pi / 2.0))
    density = model.density(points)
    baseline = background.density(actions) / (2.0 * np.pi)
    np.testing.assert_allclose(density / baseline, [1.8, 0.2, 1.8, 0.2])
    assert model.density(points).mean() == pytest.approx(float(baseline[0]))

    count = 20_000
    sampled = model.sample(count, rng=42).points
    np.testing.assert_array_equal(sampled.jz, background.sample(count, rng=42))
    grid = model.on_grid(np.linspace(0, 32, 161), np.linspace(0, 2.0 * np.pi, 129))
    for draw in (sampled, grid.sample(count, rng=43).points):
        relative_angle = draw.thetaz - relation.to_omegaz(draw.jz) * model.time - model.offset
        assert np.cos(relative_angle).mean() == pytest.approx(0.0, abs=0.02)
        assert np.cos(2.0 * relative_angle).mean() == pytest.approx(0.4, abs=0.02)


def test_default_harmonic_matches_explicit_one() -> None:
    """Omitting the harmonic preserves the seeded single-arm sampler."""
    background = ExponentialAction(scale=4.0)
    relation = PowerLawRelation()
    default = Frankel(amplitude=0.8, time=0.65, offset=0.3, background=background, relation=relation)
    explicit = Frankel(amplitude=0.8, time=0.65, offset=0.3, background=background, relation=relation, m=1)
    np.testing.assert_array_equal(default.sample(128, rng=42).points.thetaz, explicit.sample(128, rng=42).points.thetaz)


@pytest.mark.parametrize("m", [0, -1])
def test_harmonic_must_be_positive(m: int) -> None:
    """Reject zero and negative harmonics."""
    with pytest.raises(ValueError, match="positive integer"):
        _ = Frankel(
            amplitude=0.8, time=0.65, offset=0.3, background=ExponentialAction(scale=4.0), relation=PowerLawRelation(), m=m
        )
