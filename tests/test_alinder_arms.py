"""Regression checks for the pointwise maximum of Alinder arms."""

from dataclasses import replace

import numpy as np
import pytest

from phasmock.component import AlinderComponent as LegacyArm
from phasmock.models import ActionAngle, Alinder, AlinderSpiral, ExponentialAction, GaussianComponent, GaussianMixture, ZVz


def test_physical_maximum_matches_legacy_arms() -> None:
    """Physical Alinder evaluates the legacy pointwise maximum."""
    first = AlinderSpiral(alpha=0.5, b=0.2, c=0.1, rho=0.1, theta0=0.0)
    second = replace(first, theta0=np.pi)
    background = GaussianMixture(components=(GaussianComponent(weight=1.0, sigma_z=0.5, sigma_vz=15.0),))
    model = Alinder.zvz(spiral=(first, second), background=background, scale_factor=35.0)
    points = ZVz(z=np.linspace(-1.0, 1.0, 11), vz=np.linspace(-15.0, 20.0, 11))

    legacy = [
        LegacyArm(alpha=arm.alpha, b=arm.b, c=arm.c, rho=arm.rho, theta0=arm.theta0, scale_factor=35.0) for arm in (first, second)
    ]
    expected = background.density(points) * np.maximum(legacy[0](points.z, points.vz), legacy[1](points.z, points.vz))
    np.testing.assert_allclose(model.density(points), expected)
    assert model.sample(64, rng=42).points.z.size == 64


def test_action_density_and_sampler_preserve_the_action_marginal() -> None:
    """Normalize the envelope at each action, including arms with different phases and winding."""
    first = AlinderSpiral(alpha=0.8, b=0.2, c=0.0, rho=0.2, theta0=0.1)
    arms = (first, replace(first, alpha=0.4, b=0.5, c=0.15, winding=-1), replace(first, theta0=3.0))
    background = ExponentialAction(scale=4.0)
    model = Alinder.action_angle(spiral=arms, background=background)
    actions = np.array([0.0, 0.1, 1.0, 8.0])
    angles = np.linspace(0.0, 2.0 * np.pi, 24_000, endpoint=False)
    jz, thetaz = np.meshgrid(actions, angles)
    points = ActionAngle(jz=jz.ravel(), thetaz=thetaz.ravel())
    density = model.density(points).reshape(jz.shape)
    np.testing.assert_allclose(density.mean(axis=0) * (2.0 * np.pi), background.density(actions), rtol=1e-7)

    sampled = model.sample(512, rng=42).points
    np.testing.assert_array_equal(sampled.jz, background.sample(512, rng=42))
    with pytest.raises(ValueError, match="At least one"):
        _ = Alinder.action_angle(spiral=(), background=background)


def test_single_arm_sequence_preserves_seeded_sampling() -> None:
    """A one-element sequence preserves the single-arm API behavior."""
    arm = AlinderSpiral(alpha=0.8, b=0.2, c=0.0, rho=0.2, theta0=0.1)
    background = ExponentialAction(scale=4.0)
    single = Alinder.action_angle(spiral=arm, background=background).sample(128, rng=42).points
    sequence = Alinder.action_angle(spiral=[arm], background=background).sample(128, rng=42).points
    np.testing.assert_array_equal(single.jz, sequence.jz)
    np.testing.assert_array_equal(single.thetaz, sequence.thetaz)
