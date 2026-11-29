from __future__ import annotations

import numpy as np
import pytest

from planarcurve.fitting.chain import (
    TrajectoryChainFitOptions,
    TrajectoryChainSegmentModel,
    fit_trajectory_family_chain,
)
from planarcurve.fitting.family import TrajectoryFamilyModel, fit_trajectory_family_occurrence
from planarcurve.fitting.trajectory import TrajectoryFitOptions
from planarcurve.trajectory import HeadingRateProfile, Trajectory2D
from planarcurve.trajectory_chain import (
    DirectedTrajectory,
    TrajectoryChain,
    evaluate_trajectory_chain,
)
from planarcurve.transforms import Similarity2D, SimilarityFitBounds


def _family(length: float, turn: float, start_heading: float = 0.0) -> TrajectoryFamilyModel:
    profile = HeadingRateProfile(turn, turn)
    trajectory = Trajectory2D(length, start_heading, profile)
    return TrajectoryFamilyModel(trajectory, 0, {}, 1, {})


def _observation(families, *, transform=None, samples=80):
    chain = TrajectoryChain(tuple(DirectedTrajectory(family.trajectory) for family in families))
    points = evaluate_trajectory_chain(chain, samples_per_segment=samples).xy
    return (transform or Similarity2D()).apply(points), points


def _models(families, ids=None):
    labels = ids or [f"occ-{index}" for index in range(len(families))]
    return [
        TrajectoryChainSegmentModel(label, family)
        for label, family in zip(labels, families, strict=True)
    ]


def _options(**overrides):
    values = {"samples_per_segment": 24, "max_nfev": 120}
    values.update(overrides)
    return TrajectoryChainFitOptions(**values)


def _expected_fractions(points, segment_count, samples_per_segment):
    cumulative = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    return [
        cumulative[(index + 1) * samples_per_segment - 1] / cumulative[-1]
        for index in range(segment_count - 1)
    ]


def test_exact_synthetic_recovery_and_known_global_similarity():
    families = [_family(1.0, 45.0), _family(2.2, -55.0), _family(0.8, 95.0)]
    truth = Similarity2D(scale=1.7, rotation_deg=23.0, dx=-4.0, dy=6.0)
    observation, local_points = _observation(families, transform=truth, samples=100)

    result = fit_trajectory_family_chain(observation, _models(families), options=_options())

    assert result.success
    assert result.position_rmse < 0.01
    assert result.transform.scale == pytest.approx(truth.scale, rel=0.02)
    assert result.transform.rotation_deg == pytest.approx(truth.rotation_deg, abs=0.5)
    np.testing.assert_allclose(
        [result.transform.dx, result.transform.dy], [truth.dx, truth.dy], atol=0.03
    )
    expected = _expected_fractions(local_points, 3, 100)
    np.testing.assert_allclose(
        [boundary.observation_fraction for boundary in result.boundaries], expected, atol=0.02
    )
    assert len(result.segments) == 3
    assert result.optimizer_evaluations > 0


def test_unequal_canonical_lengths_initialize_and_recover_proportional_boundaries():
    families = [_family(0.6, 35.0), _family(2.4, -75.0), _family(0.9, 115.0)]
    observation, local_points = _observation(families, samples=100)

    result = fit_trajectory_family_chain(observation, _models(families), options=_options())

    expected = _expected_fractions(local_points, 3, 100)
    np.testing.assert_allclose(
        [boundary.observation_fraction for boundary in result.boundaries], expected, atol=0.025
    )
    assert result.position_rmse < 0.02


def test_repeated_family_keeps_distinct_occurrence_ids_and_identity():
    first, repeated, last = _family(1.0, 50.0), _family(1.2, -70.0), _family(0.8, 110.0)
    families = [first, repeated, repeated, last]
    observation, _ = _observation(families, samples=72)
    segments = _models(families, ["first", "repeat-a", "repeat-b", "last"])

    result = fit_trajectory_family_chain(observation, segments, options=_options())

    assert result.success
    assert [segment.segment_id for segment in result.segments] == [
        "first",
        "repeat-a",
        "repeat-b",
        "last",
    ]
    assert result.segments[1].family is repeated
    assert result.segments[2].family is repeated
    assert result.segments[1].family is result.segments[2].family
    assert len(result.boundaries) == 3
    assert all(
        left.observation_fraction < right.observation_fraction
        for left, right in zip(result.boundaries[:-1], result.boundaries[1:], strict=True)
    )


def test_one_segment_metrics_are_consistent_with_occurrence_fit():
    family = _family(1.4, 105.0)
    truth = Similarity2D(scale=1.3, rotation_deg=-17.0, dx=2.0, dy=-3.0)
    observation, _ = _observation([family], transform=truth, samples=96)

    chain_result = fit_trajectory_family_chain(
        observation, [TrajectoryChainSegmentModel("only", family)], options=_options()
    )
    occurrence_result = fit_trajectory_family_occurrence(
        family,
        observation,
        fit_options=TrajectoryFitOptions(change_count=0, samples=32, restarts=0),
    )

    assert chain_result.success
    assert len(chain_result.boundaries) == 0
    assert chain_result.position_rmse == pytest.approx(occurrence_result.position_rmse, abs=0.02)
    assert chain_result.heading_rmse_deg == pytest.approx(
        occurrence_result.heading_rmse_deg, abs=3.0
    )
    assert chain_result.endpoint_error == pytest.approx(occurrence_result.endpoint_error, abs=0.02)


def test_invalid_observations_sequences_ids_and_minimum_spans_are_rejected():
    family = _family(1.0, 45.0)
    model = TrajectoryChainSegmentModel("only", family)
    with pytest.raises(ValueError, match="at least one"):
        fit_trajectory_family_chain(np.array([[0.0, 0.0], [1.0, 0.0]]), [])
    with pytest.raises(ValueError, match="shape"):
        fit_trajectory_family_chain(np.array([[0.0, 0.0]]), [model])
    with pytest.raises(ValueError, match="finite"):
        fit_trajectory_family_chain(np.array([[0.0, 0.0], [np.nan, 1.0]]), [model])
    with pytest.raises(ValueError, match="nonzero arc length"):
        fit_trajectory_family_chain(np.zeros((3, 2)), [model])
    with pytest.raises(ValueError, match="unique"):
        fit_trajectory_family_chain(np.array([[0.0, 0.0], [1.0, 0.0]]), [model, model])
    with pytest.raises(ValueError, match="impossible"):
        fit_trajectory_family_chain(
            np.array([[0.0, 0.0], [1.0, 0.0]]),
            [model, TrajectoryChainSegmentModel("second", family)],
            options=_options(minimum_observation_fraction=0.5),
        )


def test_repeated_run_is_deterministic():
    families = [_family(1.0, 35.0), _family(1.5, -90.0)]
    observation, _ = _observation(families, samples=64)
    models = _models(families)
    options = _options(seed=41)

    first = fit_trajectory_family_chain(observation, models, options=options)
    second = fit_trajectory_family_chain(observation, models, options=options)

    assert first == second


def test_bounded_global_placement_reports_a_hit_similarity_bound():
    family = _family(1.4, 85.0)
    observation, _ = _observation([family], transform=Similarity2D(rotation_deg=30.0), samples=80)

    result = fit_trajectory_family_chain(
        observation,
        [TrajectoryChainSegmentModel("only", family)],
        options=_options(),
        placement_bounds=SimilarityFitBounds.symmetric_rotation(5.0),
    )

    assert result.placement_constrained
    assert abs(result.transform.rotation_deg) == pytest.approx(5.0)


def test_model_and_option_bounds_are_validated():
    family = _family(1.0, 45.0)
    with pytest.raises(ValueError, match="positive"):
        TrajectoryChainSegmentModel("bad-length", family, length_scale_bounds=(0.0, 1.0))
    with pytest.raises(ValueError, match="ordered"):
        TrajectoryChainSegmentModel("unordered", family, length_scale_bounds=(1.2, 0.8))
    with pytest.raises(ValueError, match=r"\[-180, 180\]"):
        TrajectoryChainSegmentModel("bad-heading", family, heading_delta_bounds_deg=(-181.0, 0.0))
    with pytest.raises(ValueError, match="positive and finite"):
        _options(heading_scale_deg=0.0)


def test_chain_api_is_exported_from_the_fitting_package():
    import planarcurve.fitting as fitting

    assert fitting.TrajectoryChainSegmentModel is TrajectoryChainSegmentModel
    assert fitting.TrajectoryChainFitOptions is TrajectoryChainFitOptions
    assert fitting.fit_trajectory_family_chain is fit_trajectory_family_chain
