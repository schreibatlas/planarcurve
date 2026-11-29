from __future__ import annotations

from planarcurve.fitting.chain import (
    TrajectoryChainFitOptions,
    TrajectoryChainSegmentModel,
    fit_trajectory_family_chain,
)
from planarcurve.fitting.family import TrajectoryFamilyModel
from planarcurve.trajectory import HeadingRateChange, HeadingRateProfile, Trajectory2D
from planarcurve.trajectory_chain import (
    DirectedTrajectory,
    TrajectoryChain,
    evaluate_trajectory_chain,
)
from planarcurve.transforms import Similarity2D


def _asymmetric_family():
    profile = HeadingRateProfile(
        start_rate_deg_per_u=15.0,
        end_rate_deg_per_u=-25.0,
        changes=(
            HeadingRateChange(0.23, 210.0),
            HeadingRateChange(0.71, -80.0),
        ),
    )
    trajectory = Trajectory2D(2.3, 18.0, profile)
    return TrajectoryFamilyModel(trajectory, 2, {}, 1, {})


def _observation(family):
    chain = TrajectoryChain((DirectedTrajectory(family.trajectory),))
    points = evaluate_trajectory_chain(chain, samples_per_segment=128).xy
    return Similarity2D(scale=1.4, rotation_deg=-31.0, dx=5.0, dy=2.0).apply(points)


def test_reversed_observation_is_not_silently_recovered_in_forward_direction():
    family = _asymmetric_family()
    observation = _observation(family)

    forward = fit_trajectory_family_chain(
        observation[::-1],
        [TrajectoryChainSegmentModel("forward", family)],
        options=TrajectoryChainFitOptions(samples_per_segment=48),
    )
    explicitly_reversed = fit_trajectory_family_chain(
        observation[::-1],
        [TrajectoryChainSegmentModel("reverse", family, reversed=True)],
        options=TrajectoryChainFitOptions(samples_per_segment=48),
    )

    assert explicitly_reversed.success
    assert explicitly_reversed.position_rmse < 0.01
    assert explicitly_reversed.heading_rmse_deg < 2.0
    assert forward.position_rmse > explicitly_reversed.position_rmse + 0.05
    assert forward.robust_cost > explicitly_reversed.robust_cost


def test_directional_sequence_is_not_replaced_by_another_family():
    family = _asymmetric_family()
    observation = _observation(family)

    result = fit_trajectory_family_chain(
        observation[::-1],
        [TrajectoryChainSegmentModel("requested", family)],
        options=TrajectoryChainFitOptions(samples_per_segment=40),
    )

    assert result.segments[0].family is family
    assert result.segments[0].segment_id == "requested"
    assert result.position_rmse > 0.05
