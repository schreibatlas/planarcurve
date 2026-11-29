from __future__ import annotations

import numpy as np
import pytest

from planarcurve.fitting.chain import (
    TrajectoryChainFitOptions,
    TrajectoryChainSegmentModel,
    fit_trajectory_family_chain,
)
from planarcurve.fitting.family import TrajectoryFamilyModel
from planarcurve.fitting.parameters import ordered_gaps_from_logits, ordered_gaps_to_logits
from planarcurve.trajectory import HeadingRateProfile, Trajectory2D
from planarcurve.trajectory_chain import (
    DirectedTrajectory,
    TrajectoryChain,
    evaluate_trajectory_chain,
)


def _family(length: float, turn: float) -> TrajectoryFamilyModel:
    trajectory = Trajectory2D(length, 0.0, HeadingRateProfile(turn, turn))
    return TrajectoryFamilyModel(trajectory, 0, {}, 1, {})


def _expected_fractions(points, segment_count, samples_per_segment):
    cumulative = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    return [
        cumulative[(index + 1) * samples_per_segment - 1] / cumulative[-1]
        for index in range(segment_count - 1)
    ]


def test_positive_gap_logits_round_trip_and_respect_every_minimum_span():
    logits = np.array([1.4, -0.7, 0.2, 0.8])

    gaps = ordered_gaps_from_logits(logits, minimum_gap=0.08)
    decoded = ordered_gaps_from_logits(
        ordered_gaps_to_logits(gaps, minimum_gap=0.08), minimum_gap=0.08
    )

    assert np.all(gaps >= 0.08)
    assert gaps.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(decoded, gaps)
    boundaries = np.cumsum(gaps)[:-1]
    assert np.all(np.diff(boundaries) > 0.0)


def test_short_occurrence_moves_boundaries_without_violating_minimum_span():
    families = [_family(1.0, 45.0), _family(1.0, -80.0), _family(1.0, 120.0)]
    short_occurrence = Trajectory2D(
        0.22,
        families[1].trajectory.start_heading_deg,
        families[1].trajectory.heading_rate,
    )
    occurrences = [
        families[0].trajectory,
        short_occurrence,
        families[2].trajectory,
    ]
    generated = evaluate_trajectory_chain(
        TrajectoryChain(tuple(DirectedTrajectory(item) for item in occurrences)),
        samples_per_segment=96,
    ).xy
    expected = _expected_fractions(generated, 3, 96)
    segments = [
        TrajectoryChainSegmentModel("first", families[0]),
        TrajectoryChainSegmentModel("short", families[1], length_scale_bounds=(0.15, 1.2)),
        TrajectoryChainSegmentModel("last", families[2]),
    ]

    result = fit_trajectory_family_chain(
        generated,
        segments,
        options=TrajectoryChainFitOptions(
            samples_per_segment=24,
            minimum_observation_fraction=0.04,
            max_nfev=180,
        ),
    )

    fitted = [boundary.observation_fraction for boundary in result.boundaries]
    np.testing.assert_allclose(fitted, expected, atol=0.07)
    assert fitted[0] > 0.38
    assert fitted[1] < 0.62
    spans = np.diff([0.0, *fitted, 1.0])
    assert np.all(spans >= 0.04)
    assert np.all(np.diff(fitted) > 0.0)
    assert abs(fitted[0] - 1.0 / 3.0) > 0.05
    assert result.segments[1].length_scale < 0.5
