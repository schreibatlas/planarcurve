"""Arc-length state evaluation for directed, multi-segment cubic paths."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np

from .bezier import (
    cubic_derivative,
    cubic_length,
    cubic_second_derivative,
    evaluate_cubic,
    split_cubic,
)
from .types import (
    CubicBezier,
    CubicPath,
    CubicSegment,
    FloatArray,
    Point2D,
    _require_integer,
)


@dataclass(frozen=True)
class CubicPathArcMap:
    """Reusable approximate segment-length map for a :class:`CubicPath`.

    ``cumulative_lengths`` contains the initial zero followed by one cumulative
    offset per segment. Lengths use the absolute tolerance recorded here.
    """

    path: CubicPath
    segment_lengths: tuple[float, ...]
    cumulative_lengths: tuple[float, ...]
    total_length: float
    tolerance: float
    _beziers: tuple[CubicBezier, ...] = field(repr=False, compare=False)


@dataclass(frozen=True)
class CubicPathState:
    """Analytic state at one physical or normalized path arc length."""

    point: Point2D
    tangent: Point2D
    tangent_valid: bool
    heading_rad: float | None
    curvature: float | None
    segment_index: int
    segment_t: float
    arc_length: float
    normalized_arc_length: float


@dataclass(frozen=True)
class CubicJoinMetrics:
    """Position and directed tangent relationship at a cubic join."""

    position_error: float
    left_tangent_valid: bool
    right_tangent_valid: bool
    tangent_dot: float | None
    tangent_cross: float | None
    angle_rad: float | None


def cubic_path_arc_map(path: CubicPath, *, tolerance: float = 1e-6) -> CubicPathArcMap:
    """Build a reusable arc-length map for a non-degenerate cubic path.

    The path direction is its stored segment order. Zero-length segments are
    retained in the map and skipped deterministically during traversal.
    """
    if not isinstance(path, CubicPath):
        raise TypeError("path must be a CubicPath")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be positive and finite")
    beziers = tuple(path.to_beziers())
    if not beziers:
        raise ValueError("path must contain at least one cubic segment")

    segment_lengths = tuple(cubic_length(curve, tolerance=float(tolerance)) for curve in beziers)
    cumulative_lengths = [0.0]
    for length in segment_lengths:
        cumulative_lengths.append(cumulative_lengths[-1] + length)
    total_length = cumulative_lengths[-1]
    if not np.isfinite(total_length) or total_length <= 0.0:
        raise ValueError("path must have positive finite arc length")
    return CubicPathArcMap(
        path=path,
        segment_lengths=segment_lengths,
        cumulative_lengths=tuple(cumulative_lengths),
        total_length=total_length,
        tolerance=float(tolerance),
        _beziers=beziers,
    )


def _partial_length(curve: CubicBezier, t: float, tolerance: float) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return cubic_length(curve, tolerance=tolerance)
    left, _ = split_cubic(curve, t)
    return cubic_length(left, tolerance=tolerance)


def _parameter_at_length(
    curve: CubicBezier, target: float, length: float, tolerance: float
) -> float:
    if target <= 0.0:
        return 0.0
    if target >= length:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(48):
        middle = (low + high) / 2.0
        if _partial_length(curve, middle, tolerance) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def evaluate_cubic_path_at_arclength(
    path_or_map: CubicPath | CubicPathArcMap,
    arc_length: float,
    *,
    normalized: bool = False,
    tangent_epsilon: float = 1e-12,
) -> CubicPathState:
    """Evaluate directed path position and differential state at arc length.

    Physical arc lengths must lie in ``[0, total_length]``. With
    ``normalized=True``, ``arc_length`` is a fraction in ``[0, 1]``. Endpoints
    are not silently clamped. At an interior join, the following nonzero
    segment owns the state; the final endpoint belongs to the last nonzero
    segment.
    """
    arc_map = (
        path_or_map if isinstance(path_or_map, CubicPathArcMap) else cubic_path_arc_map(path_or_map)
    )
    if not np.isfinite(arc_length):
        raise ValueError("arc_length must be finite")
    if not np.isfinite(tangent_epsilon) or tangent_epsilon < 0.0:
        raise ValueError("tangent_epsilon must be finite and non-negative")
    requested = float(arc_length)
    if normalized:
        if not 0.0 <= requested <= 1.0:
            raise ValueError("normalized arc_length must lie in [0, 1]")
        distance = requested * arc_map.total_length
    else:
        distance = requested
        if not 0.0 <= distance <= arc_map.total_length:
            raise ValueError("arc_length must lie in [0, total_length]")

    lengths = arc_map.segment_lengths
    beziers = arc_map._beziers
    cumulative = arc_map.cumulative_lengths
    if distance == arc_map.total_length:
        segment_index = max(index for index, length in enumerate(lengths) if length > 0.0)
        segment_t = 1.0
    else:
        segment_index = bisect_right(cumulative, distance) - 1
        while segment_index < len(lengths) and lengths[segment_index] == 0.0:
            segment_index += 1
        within_segment = distance - cumulative[segment_index]
        curve = beziers[segment_index]
        segment_t = _parameter_at_length(
            curve, within_segment, lengths[segment_index], arc_map.tolerance
        )

    curve = beziers[segment_index]
    point_array = evaluate_cubic(curve, np.array([segment_t], dtype=float))[0]
    derivative = cubic_derivative(curve, np.array([segment_t], dtype=float))[0]
    speed = float(np.linalg.norm(derivative))
    if speed > tangent_epsilon:
        tangent = derivative / speed
        heading_rad: float | None = math.atan2(float(derivative[1]), float(derivative[0]))
        second = cubic_second_derivative(curve, np.array([segment_t], dtype=float))[0]
        cross = float(derivative[0] * second[1] - derivative[1] * second[0])
        curvature: float | None = cross / speed**3
    else:
        tangent = np.zeros(2, dtype=float)
        heading_rad = None
        curvature = None

    return CubicPathState(
        point=(float(point_array[0]), float(point_array[1])),
        tangent=(float(tangent[0]), float(tangent[1])),
        tangent_valid=speed > tangent_epsilon,
        heading_rad=heading_rad,
        curvature=curvature,
        segment_index=segment_index,
        segment_t=segment_t,
        arc_length=distance,
        normalized_arc_length=distance / arc_map.total_length,
    )


def sample_cubic_path_by_arclength(
    path_or_map: CubicPath | CubicPathArcMap,
    count: int,
    *,
    include_endpoints: bool = True,
) -> tuple[CubicPathState, ...]:
    """Return states at uniformly spaced path arc lengths.

    ``count`` is the total number of returned states. When endpoints are
    excluded, samples are evenly spaced strictly inside the path.
    """
    count = _require_integer(count, name="count", minimum=0)
    if not isinstance(include_endpoints, (bool, np.bool_)):
        raise ValueError("include_endpoints must be a boolean")
    arc_map = (
        path_or_map if isinstance(path_or_map, CubicPathArcMap) else cubic_path_arc_map(path_or_map)
    )
    if count == 0:
        return ()
    if include_endpoints:
        distances: FloatArray = np.linspace(0.0, arc_map.total_length, count)
    else:
        distances = arc_map.total_length * np.arange(1, count + 1, dtype=float) / (count + 1)
    return tuple(
        evaluate_cubic_path_at_arclength(arc_map, float(distance)) for distance in distances
    )


def cubic_join_metrics(
    left_bezier_or_segment: CubicBezier | CubicSegment,
    right_bezier_or_segment: CubicBezier | CubicSegment,
    *,
    tangent_epsilon: float = 1e-12,
) -> CubicJoinMetrics:
    """Measure C0 error and directed tangent compatibility at a join.

    A ``CubicBezier`` supplies its actual endpoint. A ``CubicSegment`` has no
    stored start point, so its start is inferred from the left endpoint, matching
    the absolute chained-segment representation used by :class:`CubicPath`.
    Tangent dot and cross values are computed from unit tangents.
    """
    accepted = (CubicBezier, CubicSegment)
    if not isinstance(left_bezier_or_segment, accepted) or not isinstance(
        right_bezier_or_segment, accepted
    ):
        raise TypeError("join inputs must be CubicBezier or CubicSegment values")
    if not np.isfinite(tangent_epsilon) or tangent_epsilon < 0.0:
        raise ValueError("tangent_epsilon must be finite and non-negative")

    left_end = np.asarray(
        left_bezier_or_segment.p3
        if isinstance(left_bezier_or_segment, CubicBezier)
        else left_bezier_or_segment.end,
        dtype=float,
    )
    if isinstance(right_bezier_or_segment, CubicBezier):
        right_start = np.asarray(right_bezier_or_segment.p0, dtype=float)
        right_derivative = cubic_derivative(right_bezier_or_segment, np.array([0.0]))[0]
    else:
        right_start = left_end
        right_derivative = 3.0 * (np.asarray(right_bezier_or_segment.c1) - right_start)

    if isinstance(left_bezier_or_segment, CubicBezier):
        left_derivative = cubic_derivative(left_bezier_or_segment, np.array([1.0]))[0]
    else:
        left_derivative = 3.0 * (
            np.asarray(left_bezier_or_segment.end) - np.asarray(left_bezier_or_segment.c2)
        )
    left_speed = float(np.linalg.norm(left_derivative))
    right_speed = float(np.linalg.norm(right_derivative))
    left_valid = left_speed > tangent_epsilon
    right_valid = right_speed > tangent_epsilon

    tangent_dot: float | None = None
    tangent_cross: float | None = None
    angle_rad: float | None = None
    if left_valid and right_valid:
        left_tangent = left_derivative / left_speed
        right_tangent = right_derivative / right_speed
        tangent_dot = float(np.dot(left_tangent, right_tangent))
        tangent_cross = float(
            left_tangent[0] * right_tangent[1] - left_tangent[1] * right_tangent[0]
        )
        angle_rad = math.atan2(tangent_cross, tangent_dot)

    return CubicJoinMetrics(
        position_error=float(np.linalg.norm(left_end - right_start)),
        left_tangent_valid=left_valid,
        right_tangent_valid=right_valid,
        tangent_dot=tangent_dot,
        tangent_cross=tangent_cross,
        angle_rad=angle_rad,
    )


def is_directed_g1(
    metrics: CubicJoinMetrics,
    *,
    position_tolerance: float,
    cross_tolerance: float,
    minimum_dot: float = 0.0,
) -> bool:
    """Return whether metrics satisfy position-compatible directed G1 continuity.

    Both tangents must be valid and aligned, and their dot product must be
    positive. Antiparallel tangents are therefore never accepted as G1.
    """
    if not isinstance(metrics, CubicJoinMetrics):
        raise TypeError("metrics must be CubicJoinMetrics")
    for value, name in (
        (position_tolerance, "position_tolerance"),
        (cross_tolerance, "cross_tolerance"),
    ):
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    if not np.isfinite(minimum_dot) or not 0.0 <= minimum_dot <= 1.0:
        raise ValueError("minimum_dot must lie in [0, 1]")
    return bool(
        metrics.position_error <= position_tolerance
        and metrics.left_tangent_valid
        and metrics.right_tangent_valid
        and metrics.tangent_cross is not None
        and abs(metrics.tangent_cross) <= cross_tolerance
        and metrics.tangent_dot is not None
        and metrics.tangent_dot > 0.0
        and metrics.tangent_dot >= minimum_dot
    )
