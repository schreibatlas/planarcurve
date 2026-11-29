# `planarcurve.fitting`

Optional fitting utilities require SciPy. Install with `python -m pip install 'planarcurve[fit]'`.

## Stable public fitting API

The package exports `fit_polyline_spline()` with `PolylineSplineFitOptions`, `PolylineSplineFitResult`, `PolylineSplineFitDiagnostics`, and `PolylineSplineCandidateScore`, in addition to spline and trajectory APIs such as `HeadingRateParameterization`, `TrajectoryFamilyModel`, `TrajectoryModelSelectionOptions`, and `fit_trajectory_family()`. Progressive single-trajectory refinement adds `TrajectoryFitSeed`, `TrajectoryRefinementOptions`, `TrajectoryRefinementResult`, `TrajectoryRefinementStep`, and `refine_trajectory_model()`. These fitting APIs require SciPy. Install the optional extra with `python -m pip install 'planarcurve[fit]'`. Lower-level initialization helpers remain in their implementation modules.

```{automodule} planarcurve.fitting
:members:
:undoc-members:
:show-inheritance:
:member-order: bysource
```

## High-level polyline reconstruction

`fit_polyline_spline(points, *, weights=None, options=None)` returns an ordinary `BSplineCurve` and a diagnostics record containing the selected control count, normalized geometric residuals, optional weighted RMS, target status, and per-candidate scores. `PolylineSplineFitOptions` controls candidate counts, residual fractions of total arc length, smoothness, robust fitting, and the existing `SplineEndpointPolicy`. The default endpoint policy is anchored, and the lowest-control-count candidate satisfying both RMS and p95 targets wins.

The existing `CurveEvaluation` supplies analytic unit tangents and signed curvature. For normalized arc-length progress `q`, the heading rate is `d(theta)/dq = curvature * total_arc_length`; no separate curvature approximation is needed. See the [fitting guide](../guides/fitting.md#reconstruct-a-polyline-as-a-regularized-spline) for a worked example and metric definitions.

## Endpoint policy

```{automodule} planarcurve.fitting.policy
:members:
:undoc-members:
:show-inheritance:
:member-order: bysource
```

## Optimization parameterization utilities

```{automodule} planarcurve.fitting.parameters
:members:
:undoc-members:
:show-inheritance:
:member-order: bysource
```

## Spline fitting

```{automodule} planarcurve.fitting.spline
:members:
:undoc-members:
:show-inheritance:
:member-order: bysource
```

## Trajectory fitting

```{automodule} planarcurve.fitting.trajectory
:members:
:undoc-members:
:show-inheritance:
:member-order: bysource
```

## Shared trajectory family fitting

```{automodule} planarcurve.fitting.family
:members:
:undoc-members:
:show-inheritance:
:member-order: bysource
```
## Directed trajectory-family chain fitting

`fit_trajectory_family_chain()` jointly fits a caller-supplied ordered sequence of reusable families to one observed ordered polyline. It propagates segment poses as one connected chain, estimates arc-length boundaries with an order-preserving minimum-span parameterization, and uses one positive similarity placement. It does not search reversed observations, reverse a family implicitly, replace families, or permute the supplied sequence. A segment's `reversed=True` flag is the explicit way to request reverse traversal.

Given an observation and three previously fitted family models:

```python
from planarcurve.fitting import (
    TrajectoryChainSegmentModel,
    fit_trajectory_family_chain,
)

result = fit_trajectory_family_chain(
    observed_polyline,
    [
        TrajectoryChainSegmentModel("part-a", family_a),
        TrajectoryChainSegmentModel("part-b", family_b),
        TrajectoryChainSegmentModel("part-c", family_c),
    ],
)

for segment in result.segments:
    print(segment.segment_id, segment.observation_start_fraction, segment.observation_end_fraction)
```

Each segment result retains its family identity and independent position, heading, endpoint, turn, and variation measurements. `result.boundaries` maps occurrence joins to observation fractions and arc lengths. Inspect `success` and constraint flags before interpreting a fit; boundary stability is not estimated by the initial implementation.

```{automodule} planarcurve.fitting.chain
:members:
:undoc-members:
:show-inheritance:
:member-order: bysource
```


## Trajectory model selection

```{automodule} planarcurve.fitting.model_selection
:members:
:undoc-members:
:show-inheritance:
:member-order: bysource
```
