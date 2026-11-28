import pytest

from planarcurve import (
    CubicBezier,
    CubicSegment,
    cubic_join_metrics,
    is_directed_g1,
)


def test_exact_c0_and_directed_g1_join():
    left = CubicBezier((0.0, 0.0), (1.0 / 3.0, 0.0), (2.0 / 3.0, 0.0), (1.0, 0.0))
    right = CubicBezier((1.0, 0.0), (4.0 / 3.0, 0.0), (5.0 / 3.0, 0.0), (2.0, 0.0))

    metrics = cubic_join_metrics(left, right)

    assert metrics.position_error == pytest.approx(0.0)
    assert metrics.tangent_dot == pytest.approx(1.0)
    assert metrics.tangent_cross == pytest.approx(0.0)
    assert metrics.angle_rad == pytest.approx(0.0)
    assert is_directed_g1(metrics, position_tolerance=0.0, cross_tolerance=1e-12)


def test_small_position_error_can_be_accepted_with_explicit_tolerance():
    left = CubicBezier((0.0, 0.0), (1.0 / 3.0, 0.0), (2.0 / 3.0, 0.0), (1.0, 0.0))
    right = CubicBezier(
        (1.0001, 0.0),
        (4.0 / 3.0 + 0.0001, 0.0),
        (5.0 / 3.0 + 0.0001, 0.0),
        (2.0001, 0.0),
    )

    metrics = cubic_join_metrics(left, right)

    assert metrics.position_error == pytest.approx(1e-4)
    assert is_directed_g1(metrics, position_tolerance=2e-4, cross_tolerance=1e-12)
    assert not is_directed_g1(metrics, position_tolerance=1e-5, cross_tolerance=1e-12)


def test_antiparallel_tangents_are_not_directed_g1():
    left = CubicBezier((0.0, 0.0), (1.0 / 3.0, 0.0), (2.0 / 3.0, 0.0), (1.0, 0.0))
    reversed_right = CubicBezier(
        (1.0, 0.0),
        (2.0 / 3.0, 0.0),
        (1.0 / 3.0, 0.0),
        (0.0, 0.0),
    )

    metrics = cubic_join_metrics(left, reversed_right)

    assert metrics.tangent_dot == pytest.approx(-1.0)
    assert abs(metrics.tangent_cross) == pytest.approx(0.0, abs=1e-12)
    assert not is_directed_g1(metrics, position_tolerance=0.0, cross_tolerance=1e-12)


def test_nonzero_join_angle_and_degenerate_tangents_are_distinguished():
    left = CubicBezier((0.0, 0.0), (1.0 / 3.0, 0.0), (2.0 / 3.0, 0.0), (1.0, 0.0))
    turning_right = CubicBezier((1.0, 0.0), (1.0, 1.0 / 3.0), (1.0, 2.0 / 3.0), (1.0, 1.0))
    turn = cubic_join_metrics(left, turning_right)
    assert turn.angle_rad == pytest.approx(1.57079632679)
    assert not is_directed_g1(turn, position_tolerance=0.0, cross_tolerance=1e-12)

    degenerate_left = CubicBezier((0.0, 0.0), (1.0 / 3.0, 0.0), (1.0, 0.0), (1.0, 0.0))
    degenerate = cubic_join_metrics(degenerate_left, turning_right)
    assert not degenerate.left_tangent_valid
    assert degenerate.right_tangent_valid
    assert degenerate.tangent_dot is None
    assert degenerate.angle_rad is None
    assert not is_directed_g1(degenerate, position_tolerance=0.0, cross_tolerance=1.0)


def test_segment_inputs_use_the_implied_chain_join():
    left = CubicSegment((1.0 / 3.0, 0.0), (2.0 / 3.0, 0.0), (1.0, 0.0))
    right = CubicSegment((4.0 / 3.0, 0.0), (5.0 / 3.0, 0.0), (2.0, 0.0))

    metrics = cubic_join_metrics(left, right)

    assert metrics.position_error == 0.0
    assert is_directed_g1(metrics, position_tolerance=0.0, cross_tolerance=0.0)
