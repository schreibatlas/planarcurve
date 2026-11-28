import numpy as np
import pytest

from planarcurve import (
    CubicBezier,
    CubicPath,
    CubicSegment,
    cubic_path_arc_map,
    evaluate_cubic_path_at_arclength,
    sample_cubic_path_by_arclength,
)
from planarcurve.bezier import evaluate_cubic


def _line_segment(start, end):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    return CubicSegment(
        tuple(start + (end - start) / 3.0),
        tuple(start + 2.0 * (end - start) / 3.0),
        tuple(end),
    )


def test_multisegment_arc_map_and_normalized_state_are_deterministic():
    path = CubicPath(
        (0.0, 0.0),
        (_line_segment((0.0, 0.0), (1.0, 0.0)), _line_segment((1.0, 0.0), (5.0, 0.0))),
    )
    arc_map = cubic_path_arc_map(path)

    assert arc_map.segment_lengths == pytest.approx((1.0, 4.0), abs=1e-6)
    assert arc_map.total_length == pytest.approx(sum(arc_map.segment_lengths))
    assert arc_map.cumulative_lengths == pytest.approx((0.0, 1.0, 5.0))

    start = evaluate_cubic_path_at_arclength(arc_map, 0.0, normalized=True)
    join = evaluate_cubic_path_at_arclength(arc_map, 0.2, normalized=True)
    end = evaluate_cubic_path_at_arclength(arc_map, 1.0, normalized=True)
    assert start.point == pytest.approx((0.0, 0.0))
    assert start.segment_index == 0
    assert start.segment_t == pytest.approx(0.0)
    assert join.point == pytest.approx((1.0, 0.0), abs=1e-6)
    assert join.segment_index == 1
    assert join.segment_t == pytest.approx(0.0, abs=1e-6)
    assert end.point == pytest.approx((5.0, 0.0))
    assert end.segment_index == 1
    assert end.segment_t == pytest.approx(1.0)

    anchor = evaluate_cubic_path_at_arclength(arc_map, 0.73, normalized=True)
    repeated = evaluate_cubic_path_at_arclength(arc_map, 0.73, normalized=True)
    assert (anchor.segment_index, anchor.segment_t, anchor.point) == (
        repeated.segment_index,
        repeated.segment_t,
        repeated.point,
    )
    assert anchor.point == pytest.approx((3.65, 0.0), abs=1e-6)
    assert anchor.tangent_valid
    assert anchor.tangent == pytest.approx((1.0, 0.0))
    assert anchor.heading_rad == pytest.approx(0.0)
    assert anchor.curvature == pytest.approx(0.0, abs=1e-12)


def test_arc_sampling_resolution_does_not_change_anchor_evaluation():
    path = CubicPath((0.0, 0.0), (_line_segment((0.0, 0.0), (3.0, 4.0)),))
    direct = evaluate_cubic_path_at_arclength(path, 0.4, normalized=True)
    sparse = sample_cubic_path_by_arclength(path, 6)
    dense = sample_cubic_path_by_arclength(path, 31)

    assert sparse[2].point == pytest.approx((1.2, 1.6), abs=1e-6)
    assert dense[12].point == pytest.approx((1.2, 1.6), abs=1e-6)
    assert direct.point == pytest.approx((1.2, 1.6), abs=1e-6)
    assert sample_cubic_path_by_arclength(path, 0) == ()


def test_signed_curvature_and_heading_are_analytic():
    path = CubicPath((0.0, 0.0), (CubicSegment((1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),))

    state = evaluate_cubic_path_at_arclength(path, 0.5, normalized=True)

    assert state.tangent_valid
    assert state.heading_rad == pytest.approx(np.pi / 2.0)
    assert state.curvature is not None and state.curvature > 0.0


def test_degenerate_derivative_is_explicit_and_degenerate_path_fails():
    cusp_start = CubicPath((0.0, 0.0), (CubicSegment((0.0, 0.0), (1.0, 0.0), (1.0, 0.0)),))
    state = evaluate_cubic_path_at_arclength(cusp_start, 0.0)

    assert not state.tangent_valid
    assert state.tangent == (0.0, 0.0)
    assert state.heading_rad is None
    assert state.curvature is None

    degenerate = CubicPath((0.0, 0.0), (CubicSegment((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),))
    with pytest.raises(ValueError, match="positive finite arc length"):
        cubic_path_arc_map(degenerate)


def test_arc_length_inputs_and_tolerance_are_validated():
    path = CubicPath((0.0, 0.0), (_line_segment((0.0, 0.0), (1.0, 0.0)),))

    with pytest.raises(ValueError, match="tolerance"):
        cubic_path_arc_map(path, tolerance=0.0)
    with pytest.raises(ValueError, match="normalized"):
        evaluate_cubic_path_at_arclength(path, 1.01, normalized=True)
    with pytest.raises(ValueError, match="total_length"):
        evaluate_cubic_path_at_arclength(path, 1.01)


def _path_from_bezier(curve):
    return CubicPath(curve.p0, (CubicSegment(curve.p1, curve.p2, curve.p3),))


def test_seeded_arc_states_match_bezier_points_and_finite_difference_tangents():
    rng = np.random.default_rng(7231)
    curve = CubicBezier(*(tuple(point) for point in rng.normal(size=(4, 2))))
    path = _path_from_bezier(curve)

    for fraction in (0.17, 0.43, 0.81):
        state = evaluate_cubic_path_at_arclength(path, fraction, normalized=True)
        parameter = state.segment_t
        expected = evaluate_cubic(curve, np.array([parameter]))[0]
        finite_difference = (
            evaluate_cubic(curve, np.array([parameter + 1e-6]))[0]
            - evaluate_cubic(curve, np.array([parameter - 1e-6]))[0]
        )
        finite_difference /= np.linalg.norm(finite_difference)

        assert state.segment_index == 0
        assert state.point == pytest.approx(expected, abs=1e-10)
        assert state.tangent == pytest.approx(finite_difference, abs=1e-7)


def test_curvature_is_translation_invariant_and_scales_with_inverse_length():
    curve = CubicBezier((0.0, 0.0), (0.4, 1.2), (1.5, 1.8), (2.0, 0.1))
    original = evaluate_cubic_path_at_arclength(_path_from_bezier(curve), 0.41, normalized=True)
    scale = 3.7
    shift = np.array([11.0, -8.0])
    transformed_points = tuple(
        tuple(scale * np.asarray(point) + shift)
        for point in (curve.p0, curve.p1, curve.p2, curve.p3)
    )
    transformed = CubicBezier(*transformed_points)
    moved = evaluate_cubic_path_at_arclength(_path_from_bezier(transformed), 0.41, normalized=True)

    assert original.curvature is not None
    assert moved.curvature == pytest.approx(original.curvature / scale, rel=2e-5)
    assert np.sign(moved.curvature) == np.sign(original.curvature)


def test_reversed_curve_preserves_stored_direction_and_heading_wraps_in_radians():
    curve = CubicBezier((0.0, 0.0), (0.4, 0.2), (1.2, 1.4), (2.0, 1.0))
    forward = _path_from_bezier(curve)
    reversed_curve = CubicBezier(curve.p3, curve.p2, curve.p1, curve.p0)
    reverse = _path_from_bezier(reversed_curve)
    forward_start = evaluate_cubic_path_at_arclength(forward, 0.0)
    forward_end = evaluate_cubic_path_at_arclength(forward, 1.0, normalized=True)
    reverse_start = evaluate_cubic_path_at_arclength(reverse, 0.0)

    assert reverse_start.point == pytest.approx(forward_end.point)
    assert reverse_start.tangent == pytest.approx(-np.asarray(forward_end.tangent))

    leftward = CubicBezier(
        (0.0, 0.0),
        (-1.0 / 3.0, -1e-5),
        (-2.0 / 3.0, -2e-5),
        (-1.0, -3e-5),
    )
    heading = evaluate_cubic_path_at_arclength(_path_from_bezier(leftward), 0.0).heading_rad
    assert forward_start.heading_rad is not None
    assert heading is not None and -np.pi < heading < -np.pi + 1e-3
