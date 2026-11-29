"""Joint fitting of ordered directed trajectory-family chains to polylines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

try:
    from scipy.optimize import least_squares
except ImportError as exc:  # pragma: no cover - optional fitting extra
    raise ImportError("planarcurve.fitting.chain requires SciPy; install planarcurve[fit]") from exc

from ..trajectory import (
    HeadingRateChange,
    HeadingRateProfile,
    Pose2D,
    Trajectory2D,
    trajectory_total_turn,
)
from ..trajectory_chain import (
    DirectedTrajectory,
    TrajectoryChain,
    evaluate_trajectory_chain,
    reverse_trajectory,
)
from ..transforms import (
    Similarity2D,
    SimilarityFitBounds,
    fit_bounded_similarity,
)
from ..types import _require_integer
from .family import TrajectoryFamilyModel, TrajectoryVariationPolicy, _soft_l1_cost
from .parameters import ordered_gaps_from_logits, ordered_gaps_to_logits
from .trajectory import estimate_polyline_heading


@dataclass(frozen=True)
class TrajectoryChainSegmentModel:
    """One caller-identified occurrence of a reusable trajectory family.

    ``reversed`` explicitly selects traversal orientation. The fitter does not
    search direction, family identity, or sequence order.
    """

    id: str
    family: TrajectoryFamilyModel
    reversed: bool = False
    length_scale_bounds: tuple[float, float] = (1.0, 1.0)
    heading_delta_bounds_deg: tuple[float, float] = (0.0, 0.0)
    variation_policy: TrajectoryVariationPolicy | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("segment id must be a nonblank string")
        if not isinstance(self.family, TrajectoryFamilyModel):
            raise TypeError("family must be a TrajectoryFamilyModel")
        if not isinstance(self.reversed, bool):
            raise TypeError("reversed must be a boolean")
        length_bounds = _bounds_pair(self.length_scale_bounds, name="length_scale_bounds")
        if length_bounds[0] <= 0.0:
            raise ValueError("length_scale_bounds must be positive")
        heading_bounds = _bounds_pair(
            self.heading_delta_bounds_deg, name="heading_delta_bounds_deg"
        )
        if heading_bounds[0] < -180.0 or heading_bounds[1] > 180.0:
            raise ValueError("heading_delta_bounds_deg must lie in [-180, 180]")
        if self.variation_policy is not None:
            if not isinstance(self.variation_policy, TrajectoryVariationPolicy):
                raise TypeError("variation_policy must be a TrajectoryVariationPolicy or None")
            if self.variation_policy.allow_change_position_offsets:
                raise ValueError("change-position variation is not supported for chain fitting")
        object.__setattr__(self, "length_scale_bounds", length_bounds)
        object.__setattr__(self, "heading_delta_bounds_deg", heading_bounds)


@dataclass(frozen=True)
class TrajectoryChainFitOptions:
    """Sampling, weighting, and optimization settings for chain fitting."""

    samples_per_segment: int = 48
    minimum_observation_fraction: float = 0.03
    position_weight: float = 1.0
    heading_weight: float = 0.25
    endpoint_weight: float = 0.5
    total_turn_weight: float = 0.15
    boundary_prior_weight: float = 0.05
    variation_weight: float = 0.1
    robust_scale: float = 0.05
    max_nfev: int = 1000
    seed: int = 0
    heading_smoothing_window: int = 5
    heading_scale_deg: float = 30.0
    total_turn_scale_deg: float = 30.0

    def __post_init__(self) -> None:
        for name, minimum in (
            ("samples_per_segment", 2),
            ("max_nfev", 1),
            ("heading_smoothing_window", 1),
        ):
            object.__setattr__(
                self,
                name,
                _require_integer(getattr(self, name), name=name, minimum=minimum),
            )
        object.__setattr__(self, "seed", _require_integer(self.seed, name="seed"))
        if (
            not np.isfinite(self.minimum_observation_fraction)
            or self.minimum_observation_fraction < 0.0
        ):
            raise ValueError("minimum_observation_fraction must be nonnegative and finite")
        weights = (
            self.position_weight,
            self.heading_weight,
            self.endpoint_weight,
            self.total_turn_weight,
            self.boundary_prior_weight,
            self.variation_weight,
        )
        if not np.isfinite(weights).all() or any(weight < 0.0 for weight in weights):
            raise ValueError("fit weights must be nonnegative and finite")
        if not np.isfinite(self.robust_scale) or self.robust_scale <= 0.0:
            raise ValueError("robust_scale must be positive and finite")
        scales = (self.heading_scale_deg, self.total_turn_scale_deg)
        if not np.isfinite(scales).all() or any(scale <= 0.0 for scale in scales):
            raise ValueError("heading and total-turn scales must be positive and finite")


@dataclass(frozen=True)
class TrajectoryChainBoundaryFit:
    """One fitted boundary between adjacent occurrence IDs.

    Stability is not estimated in the initial implementation. ``ambiguous`` is
    therefore ``None`` until a stability diagnostic has been computed.
    """

    boundary_index: int
    observation_fraction: float
    observation_arc_length: float
    left_segment_id: str
    right_segment_id: str
    stability_cost: float | None = None
    ambiguous: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "boundary_index",
            _require_integer(self.boundary_index, name="boundary_index", minimum=1),
        )
        if (
            not np.isfinite([self.observation_fraction, self.observation_arc_length]).all()
            or not 0.0 < self.observation_fraction < 1.0
            or self.observation_arc_length < 0.0
        ):
            raise ValueError("boundary position must be finite and inside the observation")
        if (
            not isinstance(self.left_segment_id, str)
            or not self.left_segment_id.strip()
            or not isinstance(self.right_segment_id, str)
            or not self.right_segment_id.strip()
        ):
            raise ValueError("boundary segment IDs must be nonblank strings")
        if self.stability_cost is not None and (
            not np.isfinite(self.stability_cost) or self.stability_cost < 0.0
        ):
            raise ValueError("stability_cost must be nonnegative and finite")
        if self.ambiguous is not None and not isinstance(self.ambiguous, bool):
            raise TypeError("ambiguous must be a boolean or None")


@dataclass(frozen=True)
class TrajectoryChainSegmentFit:
    """Fitted interval, variation, and independent residuals for one occurrence."""

    segment_id: str
    family: TrajectoryFamilyModel
    observation_start_fraction: float
    observation_end_fraction: float
    length_scale: float
    heading_delta_deg: float
    rate_deviation: tuple[float, ...]
    position_rmse: float
    heading_rmse_deg: float
    endpoint_error: float
    turn_error_deg: float
    variation_cost: float
    constrained: bool

    def __post_init__(self) -> None:
        if not isinstance(self.segment_id, str) or not self.segment_id.strip():
            raise ValueError("segment_id must be a nonblank string")
        if not isinstance(self.family, TrajectoryFamilyModel):
            raise TypeError("family must be a TrajectoryFamilyModel")
        object.__setattr__(self, "rate_deviation", tuple(float(v) for v in self.rate_deviation))
        values = (
            self.observation_start_fraction,
            self.observation_end_fraction,
            self.length_scale,
            self.heading_delta_deg,
            *self.rate_deviation,
            self.position_rmse,
            self.heading_rmse_deg,
            self.endpoint_error,
            self.turn_error_deg,
            self.variation_cost,
        )
        if not np.isfinite(values).all():
            raise ValueError("segment fit values must be finite")
        if not (0.0 <= self.observation_start_fraction < self.observation_end_fraction <= 1.0):
            raise ValueError("segment observation fractions must be strictly ordered in [0, 1]")
        if self.length_scale <= 0.0 or any(
            value < 0.0
            for value in (
                self.position_rmse,
                self.heading_rmse_deg,
                self.endpoint_error,
                self.turn_error_deg,
                self.variation_cost,
            )
        ):
            raise ValueError("segment scales and error metrics must be nonnegative")
        if not isinstance(self.constrained, bool):
            raise TypeError("constrained must be a boolean")


@dataclass(frozen=True)
class TrajectoryChainFitResult:
    """Joint chain fit, global placement, boundaries, metrics, and diagnostics."""

    transform: Similarity2D
    segments: tuple[TrajectoryChainSegmentFit, ...]
    boundaries: tuple[TrajectoryChainBoundaryFit, ...]
    success: bool
    position_rmse: float
    heading_rmse_deg: float
    endpoint_error: float
    total_turn_error_deg: float
    boundary_prior_cost: float
    variation_cost: float
    robust_cost: float
    samples_per_segment: int
    optimizer_evaluations: int
    boundary_constrained: bool
    placement_constrained: bool
    variation_constrained: bool

    def __post_init__(self) -> None:
        if not isinstance(self.transform, Similarity2D):
            raise TypeError("transform must be a Similarity2D")
        segments, boundaries = tuple(self.segments), tuple(self.boundaries)
        if not segments or not all(isinstance(v, TrajectoryChainSegmentFit) for v in segments):
            raise ValueError("segments must contain at least one segment fit")
        if len(boundaries) != len(segments) - 1 or not all(
            isinstance(v, TrajectoryChainBoundaryFit) for v in boundaries
        ):
            raise ValueError("boundaries must contain one fit per adjacent segment pair")
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "boundaries", boundaries)
        if not isinstance(self.success, bool):
            raise TypeError("success must be a boolean")
        metrics = (
            self.position_rmse,
            self.heading_rmse_deg,
            self.endpoint_error,
            self.total_turn_error_deg,
            self.boundary_prior_cost,
            self.variation_cost,
            self.robust_cost,
        )
        if not np.isfinite(metrics).all() or any(value < 0.0 for value in metrics):
            raise ValueError("chain fit metrics must be nonnegative and finite")
        object.__setattr__(
            self,
            "samples_per_segment",
            _require_integer(self.samples_per_segment, name="samples_per_segment", minimum=2),
        )
        object.__setattr__(
            self,
            "optimizer_evaluations",
            _require_integer(self.optimizer_evaluations, name="optimizer_evaluations", minimum=0),
        )
        if not all(
            isinstance(value, bool)
            for value in (
                self.boundary_constrained,
                self.placement_constrained,
                self.variation_constrained,
            )
        ):
            raise TypeError("constraint diagnostics must be booleans")

    @property
    def segment_count(self) -> int:
        """Number of fitted family occurrences."""
        return len(self.segments)


def _bounds_pair(bounds: tuple[float, float], *, name: str) -> tuple[float, float]:
    try:
        values = tuple(float(value) for value in bounds)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain two finite bounds") from exc
    if len(values) != 2 or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain two finite bounds")
    if values[0] > values[1]:
        raise ValueError(f"{name} must be ordered")
    return values


def _resample_interval(
    points: np.ndarray,
    cumulative: np.ndarray,
    start: float,
    end: float,
    count: int,
) -> np.ndarray:
    distances = np.linspace(start, end, count)
    return np.column_stack(
        (
            np.interp(distances, cumulative, points[:, 0]),
            np.interp(distances, cumulative, points[:, 1]),
        )
    )


def _heading_delta(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return (first - second + 180.0) % 360.0 - 180.0


def _apply_rate_offsets(trajectory: Trajectory2D, offsets: np.ndarray) -> Trajectory2D:
    profile = trajectory.heading_rate
    values = np.asarray(offsets, dtype=float)
    expected = len(profile.changes) + 2
    if values.shape != (expected,):
        raise ValueError(f"rate offsets must have shape ({expected},)")
    changes = tuple(
        HeadingRateChange(change.at, change.heading_rate_deg_per_u + float(offset))
        for change, offset in zip(profile.changes, values[1:-1], strict=True)
    )
    return Trajectory2D(
        trajectory.length,
        trajectory.start_heading_deg,
        HeadingRateProfile(
            start_rate_deg_per_u=profile.start_rate_deg_per_u + float(values[0]),
            end_rate_deg_per_u=profile.end_rate_deg_per_u + float(values[-1]),
            changes=changes,
            interpolation=profile.interpolation,
        ),
    )


def fit_trajectory_family_chain(
    observation: ArrayLike,
    segments: Sequence[TrajectoryChainSegmentModel],
    *,
    options: TrajectoryChainFitOptions | None = None,
    placement_bounds: SimilarityFitBounds | None = None,
) -> TrajectoryChainFitResult:
    """Fit the supplied directed family sequence jointly to one ordered polyline.

    The function fits the supplied direction. It does not test global reversal,
    per-segment reversal, family substitutions, or family permutations. Use a
    segment's explicit ``reversed=True`` value to request reversed traversal.
    """
    fit_options = options or TrajectoryChainFitOptions()
    if not isinstance(fit_options, TrajectoryChainFitOptions):
        raise TypeError("options must be a TrajectoryChainFitOptions or None")
    if placement_bounds is not None and not isinstance(placement_bounds, SimilarityFitBounds):
        raise TypeError("placement_bounds must be SimilarityFitBounds or None")
    models = tuple(segments)
    if not models:
        raise ValueError("at least one chain segment is required")
    if not all(isinstance(model, TrajectoryChainSegmentModel) for model in models):
        raise TypeError("segments must contain TrajectoryChainSegmentModel values")
    ids = [model.id for model in models]
    if len(set(ids)) != len(ids):
        raise ValueError("segment IDs must be unique")
    count = len(models)
    minimum_gap = fit_options.minimum_observation_fraction
    if count * minimum_gap >= 1.0:
        raise ValueError("minimum observation fraction is impossible for this segment count")

    points = np.asarray(observation, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("observation must have shape (N, 2) with N >= 2")
    if not np.isfinite(points).all():
        raise ValueError("observation must contain only finite coordinates")
    chord_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate(([True], chord_lengths > 1e-12))
    points = points[keep]
    if len(points) < 2:
        raise ValueError("observation must have nonzero arc length")
    cumulative = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    observation_length = float(cumulative[-1])
    if not np.isfinite(observation_length) or observation_length <= 0.0:
        raise ValueError("observation must have positive finite arc length")

    canonical_lengths = np.asarray(
        [model.family.trajectory.length for model in models], dtype=float
    )
    canonical_spans = canonical_lengths / canonical_lengths.sum()
    initial_spans = (
        canonical_spans.copy()
        if np.all(canonical_spans > minimum_gap)
        else minimum_gap + (1.0 - count * minimum_gap) * canonical_spans
    )
    if count > 1:
        initial_boundary_logits = ordered_gaps_to_logits(initial_spans, minimum_gap=minimum_gap)[
            :-1
        ]
    else:
        initial_boundary_logits = np.empty(0, dtype=float)

    initial: list[float] = list(initial_boundary_logits)
    lower: list[float] = [-27.0] * len(initial_boundary_logits)
    upper: list[float] = [27.0] * len(initial_boundary_logits)
    layout: list[dict[str, object]] = []
    fixed: list[dict[str, object]] = []

    def add_parameter(value: float, low: float, high: float) -> int | None:
        if low == high:
            return None
        index = len(initial)
        initial.append(float(np.clip(value, low, high)))
        lower.append(low)
        upper.append(high)
        return index

    for model in models:
        length_low, length_high = model.length_scale_bounds
        heading_low, heading_high = model.heading_delta_bounds_deg
        scale_index = add_parameter(1.0, length_low, length_high)
        heading_index = add_parameter(0.0, heading_low, heading_high)
        base_trajectory = model.family.trajectory
        if model.reversed:
            base_trajectory = reverse_trajectory(base_trajectory)
        rate_count = len(base_trajectory.heading_rate.changes) + 2
        rate_slice: slice | None = None
        if model.variation_policy is not None and model.variation_policy.allow_rate_offsets:
            sigma = model.variation_policy.rate_sigma
            rate_start = len(initial)
            initial.extend([0.0] * rate_count)
            lower.extend([-sigma] * rate_count)
            upper.extend([sigma] * rate_count)
            rate_slice = slice(rate_start, rate_start + rate_count)
        layout.append({"scale": scale_index, "heading": heading_index, "rates": rate_slice})
        fixed.append(
            {
                "scale": length_low if scale_index is None else None,
                "heading": heading_low if heading_index is None else None,
            }
        )

    initial_values = np.asarray(initial, dtype=float)
    lower_values = np.asarray(lower, dtype=float)
    upper_values = np.asarray(upper, dtype=float)
    start_pose = Pose2D(np.zeros(2, dtype=float), 0.0, 0.0)
    bounds = placement_bounds or SimilarityFitBounds()

    def decode(values: np.ndarray):
        if count == 1:
            spans = np.ones(1, dtype=float)
        else:
            spans = ordered_gaps_from_logits(
                np.concatenate((values[: count - 1], [0.0])),
                minimum_gap=minimum_gap,
            )
        spans[-1] = 1.0 - float(spans[:-1].sum())
        trajectories: list[Trajectory2D] = []
        scales: list[float] = []
        headings: list[float] = []
        rate_deviations: list[np.ndarray] = []
        for model, entry, constants in zip(models, layout, fixed, strict=True):
            scale_index = entry["scale"]
            heading_index = entry["heading"]
            scale = float(values[scale_index]) if scale_index is not None else constants["scale"]
            heading_delta = (
                float(values[heading_index]) if heading_index is not None else constants["heading"]
            )
            rate_slice = entry["rates"]
            rates = (
                values[rate_slice].copy()
                if rate_slice is not None
                else np.zeros(len(model.family.trajectory.heading_rate.changes) + 2)
            )
            base = model.family.trajectory
            if model.reversed:
                base = reverse_trajectory(base)
            varied = _apply_rate_offsets(base, rates)
            trajectories.append(
                Trajectory2D(
                    length=varied.length * float(scale),
                    start_heading_deg=varied.start_heading_deg + float(heading_delta),
                    heading_rate=varied.heading_rate,
                )
            )
            scales.append(float(scale))
            headings.append(float(heading_delta))
            rate_deviations.append(rates)
        chain = TrajectoryChain(tuple(DirectedTrajectory(item) for item in trajectories))
        sample = evaluate_trajectory_chain(
            chain,
            samples_per_segment=fit_options.samples_per_segment,
            start_pose=start_pose,
        )
        target_parts = tuple(
            _resample_interval(
                points,
                cumulative,
                float(observation_length * spans[:index].sum()),
                float(observation_length * spans[: index + 1].sum()),
                fit_options.samples_per_segment,
            )
            for index in range(count)
        )
        target_headings = tuple(
            estimate_polyline_heading(part, smooth_window=fit_options.heading_smoothing_window)
            for part in target_parts
        )
        target_points = np.concatenate(target_parts)
        placement = fit_bounded_similarity(target_points, sample.xy, bounds=bounds)
        return (
            spans,
            trajectories,
            scales,
            headings,
            rate_deviations,
            sample,
            target_parts,
            target_headings,
            placement,
        )

    def variation_values(scales, headings, rate_deviations, active_models=None) -> list[np.ndarray]:
        residuals = []
        selected_models = models if active_models is None else active_models
        for model, scale, heading_delta, rates in zip(
            selected_models, scales, headings, rate_deviations, strict=True
        ):
            values = []
            low, high = model.length_scale_bounds
            if low != high:
                scale_norm = max(abs(np.log(low)), abs(np.log(high)), 0.05)
                values.append(np.log(scale) / scale_norm)
            low, high = model.heading_delta_bounds_deg
            if low != high:
                heading_norm = max(abs(low), abs(high), 1.0)
                values.append(heading_delta / heading_norm)
            if model.variation_policy is not None and model.variation_policy.allow_rate_offsets:
                values.extend(rates / model.variation_policy.rate_sigma)
            residuals.append(np.asarray(values, dtype=float))
        return residuals

    def residuals(values: np.ndarray) -> np.ndarray:
        (
            spans,
            trajectories,
            scales,
            headings,
            rate_deviations,
            sample,
            target_parts,
            target_headings,
            placement,
        ) = decode(values)
        transform = placement.transform
        blocks = []
        samples_per_segment = fit_options.samples_per_segment
        for index, (target, target_heading) in enumerate(
            zip(target_parts, target_headings, strict=True)
        ):
            generated = sample.xy[index * samples_per_segment : (index + 1) * samples_per_segment]
            generated_heading = (
                np.rad2deg(
                    np.arctan2(
                        sample.tangent[
                            index * samples_per_segment : (index + 1) * samples_per_segment,
                            1,
                        ],
                        sample.tangent[
                            index * samples_per_segment : (index + 1) * samples_per_segment,
                            0,
                        ],
                    )
                )
                + transform.rotation_deg
            )
            mapped = transform.apply(generated)
            heading_error = _heading_delta(generated_heading, target_heading)
            blocks.extend(
                (
                    (
                        (mapped - target)
                        / observation_length
                        * np.sqrt(fit_options.position_weight)
                    ).ravel(),
                    (
                        heading_error
                        / fit_options.heading_scale_deg
                        * np.sqrt(fit_options.heading_weight)
                    ),
                    np.concatenate((mapped[0] - target[0], mapped[-1] - target[-1]))
                    / observation_length
                    * np.sqrt(fit_options.endpoint_weight),
                )
            )
            signed_turn_error = trajectory_total_turn(trajectories[index]) - float(
                target_heading[-1] - target_heading[0]
            )
            blocks.append(
                np.asarray(
                    [
                        signed_turn_error
                        / fit_options.total_turn_scale_deg
                        * np.sqrt(fit_options.total_turn_weight)
                    ]
                )
            )
        blocks.append((spans - canonical_spans) * np.sqrt(fit_options.boundary_prior_weight))
        for values_for_segment in variation_values(scales, headings, rate_deviations):
            if values_for_segment.size:
                blocks.append(values_for_segment * np.sqrt(fit_options.variation_weight))
        return np.concatenate(blocks)

    if initial_values.size:
        optimized = least_squares(
            residuals,
            initial_values,
            bounds=(lower_values, upper_values),
            loss="soft_l1",
            f_scale=fit_options.robust_scale,
            max_nfev=fit_options.max_nfev,
        )
        fitted_values = optimized.x
        success = bool(optimized.success)
        optimizer_evaluations = int(optimized.nfev)
    else:
        fitted_values = initial_values
        success = True
        optimizer_evaluations = 0

    (
        spans,
        trajectories,
        scales,
        headings,
        rate_deviations,
        sample,
        target_parts,
        target_headings,
        placement,
    ) = decode(fitted_values)
    transform = placement.transform
    result_segments: list[TrajectoryChainSegmentFit] = []
    all_position_squared = []
    all_heading_squared = []
    endpoint_errors = []
    total_turn_error = 0.0
    variation_cost = 0.0
    variation_constrained = False
    samples_per_segment = fit_options.samples_per_segment
    for index, (model, target, target_heading, trajectory) in enumerate(
        zip(models, target_parts, target_headings, trajectories, strict=True)
    ):
        section = slice(index * samples_per_segment, (index + 1) * samples_per_segment)
        generated = transform.apply(sample.xy[section])
        tangent = sample.tangent[section]
        generated_heading = (
            np.rad2deg(np.arctan2(tangent[:, 1], tangent[:, 0])) + transform.rotation_deg
        )
        position_errors = np.linalg.norm(generated - target, axis=1)
        heading_errors = _heading_delta(generated_heading, target_heading)
        endpoint_error = float(max(position_errors[0], position_errors[-1]) / observation_length)
        turn_error = abs(
            trajectory_total_turn(trajectory) - float(target_heading[-1] - target_heading[0])
        )
        variation_residual = variation_values(
            [scales[index]],
            [headings[index]],
            [rate_deviations[index]],
            active_models=[model],
        )[0]
        segment_variation_cost = float(fit_options.variation_weight * np.sum(variation_residual**2))
        variation_cost += segment_variation_cost
        constrained = False
        scale_low, scale_high = model.length_scale_bounds
        if scale_low != scale_high:
            constrained |= bool(
                np.isclose(scales[index], scale_low, atol=1e-6, rtol=0.0)
                or np.isclose(scales[index], scale_high, atol=1e-6, rtol=0.0)
            )
        heading_low, heading_high = model.heading_delta_bounds_deg
        if heading_low != heading_high:
            constrained |= bool(
                np.isclose(headings[index], heading_low, atol=1e-5, rtol=0.0)
                or np.isclose(headings[index], heading_high, atol=1e-5, rtol=0.0)
            )
        if model.variation_policy is not None and model.variation_policy.allow_rate_offsets:
            sigma = model.variation_policy.rate_sigma
            constrained |= bool(
                np.any(np.isclose(np.abs(rate_deviations[index]), sigma, atol=1e-5))
            )
        variation_constrained |= constrained
        all_position_squared.extend(position_errors**2)
        all_heading_squared.extend(heading_errors**2)
        endpoint_errors.append(endpoint_error)
        total_turn_error += turn_error
        result_segments.append(
            TrajectoryChainSegmentFit(
                segment_id=model.id,
                family=model.family,
                observation_start_fraction=float(spans[:index].sum()),
                observation_end_fraction=float(spans[: index + 1].sum()),
                length_scale=scales[index],
                heading_delta_deg=headings[index],
                rate_deviation=tuple(float(value) for value in rate_deviations[index]),
                position_rmse=float(np.sqrt(np.mean(position_errors**2)) / observation_length),
                heading_rmse_deg=float(np.sqrt(np.mean(heading_errors**2))),
                endpoint_error=endpoint_error,
                turn_error_deg=float(turn_error),
                variation_cost=segment_variation_cost,
                constrained=constrained,
            )
        )

    boundary_results = []
    for index in range(count - 1):
        fraction = float(spans[: index + 1].sum())
        boundary_results.append(
            TrajectoryChainBoundaryFit(
                boundary_index=index + 1,
                observation_fraction=fraction,
                observation_arc_length=fraction * observation_length,
                left_segment_id=models[index].id,
                right_segment_id=models[index + 1].id,
            )
        )
    boundary_constrained = bool(np.any(spans <= fit_options.minimum_observation_fraction + 1e-5))
    boundary_prior_cost = float(
        fit_options.boundary_prior_weight * np.sum((spans - canonical_spans) ** 2)
    )
    final_residuals = residuals(fitted_values)
    return TrajectoryChainFitResult(
        transform=transform,
        segments=tuple(result_segments),
        boundaries=tuple(boundary_results),
        success=success,
        position_rmse=float(np.sqrt(np.mean(all_position_squared)) / observation_length),
        heading_rmse_deg=float(np.sqrt(np.mean(all_heading_squared))),
        endpoint_error=float(max(endpoint_errors)),
        total_turn_error_deg=float(total_turn_error),
        boundary_prior_cost=boundary_prior_cost,
        variation_cost=variation_cost,
        robust_cost=_soft_l1_cost(final_residuals, fit_options.robust_scale),
        samples_per_segment=fit_options.samples_per_segment,
        optimizer_evaluations=optimizer_evaluations,
        boundary_constrained=boundary_constrained,
        placement_constrained=bool(placement.rotation_constrained or placement.scale_constrained),
        variation_constrained=variation_constrained,
    )
