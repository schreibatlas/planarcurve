from __future__ import annotations

import pytest

from planarcurve.fitting.chain import (
    TrajectoryChainFitOptions,
    TrajectoryChainSegmentModel,
    fit_trajectory_family_chain,
)
from planarcurve.fitting.family import TrajectoryFamilyModel, TrajectoryVariationPolicy
from planarcurve.trajectory import HeadingRateChange, HeadingRateProfile, Trajectory2D
from planarcurve.trajectory_chain import (
    DirectedTrajectory,
    TrajectoryChain,
    evaluate_trajectory_chain,
)
from planarcurve.transforms import Similarity2D


def _family():
    profile = HeadingRateProfile(
        start_rate_deg_per_u=0.0,
        end_rate_deg_per_u=10.0,
        changes=(HeadingRateChange(0.32, 60.0), HeadingRateChange(0.74, -35.0)),
    )
    trajectory = Trajectory2D(1.8, 12.0, profile)
    return TrajectoryFamilyModel(trajectory, 2, {}, 1, {})


def _varied(family, middle_offset):
    profile = family.trajectory.heading_rate
    return Trajectory2D(
        family.trajectory.length,
        family.trajectory.start_heading_deg,
        HeadingRateProfile(
            start_rate_deg_per_u=profile.start_rate_deg_per_u,
            end_rate_deg_per_u=profile.end_rate_deg_per_u,
            changes=(
                HeadingRateChange(
                    profile.changes[0].at,
                    profile.changes[0].heading_rate_deg_per_u + middle_offset,
                ),
                profile.changes[1],
            ),
            interpolation=profile.interpolation,
        ),
    )


def _observation(trajectory):
    points = evaluate_trajectory_chain(
        TrajectoryChain((DirectedTrajectory(trajectory),)), samples_per_segment=128
    ).xy
    return Similarity2D(scale=1.2, rotation_deg=26.0, dx=-2.0, dy=4.0).apply(points)


def _fit(family, observation, sigma):
    model = TrajectoryChainSegmentModel(
        "same-family",
        family,
        variation_policy=TrajectoryVariationPolicy(rate_sigma=sigma),
    )
    return fit_trajectory_family_chain(
        observation,
        [model],
        options=TrajectoryChainFitOptions(samples_per_segment=48, max_nfev=180),
    )


def test_bounded_rate_variation_is_recovered_without_changing_family_identity():
    family = _family()
    result = _fit(family, _observation(_varied(family, 12.0)), sigma=25.0)

    assert result.success
    assert result.segments[0].family is family
    assert result.segments[0].rate_deviation[1] == pytest.approx(12.0, abs=4.0)
    assert not result.variation_constrained
    assert result.variation_cost > 0.0


def test_rate_variation_beyond_policy_bounds_is_reported_as_constrained():
    family = _family()
    result = _fit(family, _observation(_varied(family, 50.0)), sigma=20.0)

    assert result.success
    assert result.segments[0].family is family
    assert result.segments[0].rate_deviation[1] == pytest.approx(20.0, abs=1e-3)
    assert result.segments[0].constrained
    assert result.variation_constrained
