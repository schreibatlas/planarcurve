# CubicPath arc-length and directed-join APIs

`CubicPath` stores an explicit starting point followed by cubic segments whose control points and endpoints are absolute. Segment order is traversal direction. IGML's relative control-point serialization is a downstream format concern and is not part of PlanarCurve.

## Arc-length mapping and state

`cubic_path_arc_map(path, tolerance=...)` computes the approximate length of each segment once and stores cumulative offsets, including the initial zero and final total. The map retains zero-length segments, but rejects paths with no segments or no positive finite total length. Its tolerance must be finite and positive.

Use `evaluate_cubic_path_at_arclength(path_or_map, s)` to evaluate physical arc length, or pass `normalized=True` to interpret `s` as a fraction from zero to one. Values outside the requested range raise `ValueError`; endpoints are not silently clamped. Interior joins belong to the next nonzero segment, and the final endpoint belongs to the last nonzero segment. The result includes `segment_index`, `segment_t`, physical and normalized arc length, and point metadata. Arc-length inversion is refined against the cubic rather than relying on display-sampling resolution.

`CubicPathState.tangent` is a unit tangent when `tangent_valid` is true. If the analytic derivative is below `tangent_epsilon`, the state reports a zero tangent, `tangent_valid=False`, and `None` heading and curvature. Heading is radians from `atan2(dy, dx)`. Curvature is analytic and signed. Compare headings with a circular difference.

`sample_cubic_path_by_arclength(path_or_map, count, include_endpoints=True)` returns state objects, not only points. `count` is the number of returned states. With endpoints excluded, the samples lie strictly inside the path. A sampled state carries the same path-location metadata as direct evaluation.

## Directed joins

`cubic_join_metrics(left, right)` reports C0 position error and, when both endpoint derivatives are valid, the unit-tangent dot product, cross product, and signed angle. `CubicBezier` arguments provide their actual endpoints. A `CubicSegment` has no stored start point, so a segment join infers the right start from the left endpoint, as in a chained `CubicPath`.

`is_directed_g1(metrics, position_tolerance=..., cross_tolerance=..., minimum_dot=0.0)` requires position compatibility, two valid tangents, a sufficiently small cross product, and a positive tangent dot product meeting `minimum_dot`. Antiparallel tangents are not directed G1, even though they share an undirected tangent line. PlanarCurve reports the join geometry and does not smooth or classify intentional turns for callers.

```{automodule} planarcurve.cubic_path
:members:
:undoc-members:
:show-inheritance:
:member-order: bysource
```
