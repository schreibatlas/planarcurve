"""Deterministic, bounded monotone alignment over caller-provided costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .types import _require_integer


class AlignmentWorkLimitError(RuntimeError):
    """Raised when a requested alignment exceeds its configured cell budget."""


@dataclass(frozen=True)
class MonotoneAlignmentOptions:
    """Costs and work constraints for :func:`monotone_alignment`.

    ``open_left`` permits the alignment to start at any matrix cell, leaving
    leading observations from either sequence unaligned without penalty.
    ``open_right`` permits it to end at any matrix cell, leaving trailing
    observations from either sequence unaligned without penalty.
    ``band_width`` constrains cells to this many target-index cells from the
    normalized diagonal between the matrix corners.
    """

    open_left: bool = False
    open_right: bool = False
    diagonal_penalty: float = 0.0
    advance_a_penalty: float = 1.0
    advance_b_penalty: float = 1.0
    max_cells: int = 1_000_000
    band_width: int | None = None

    def __post_init__(self) -> None:
        for value, name in (
            (self.open_left, "open_left"),
            (self.open_right, "open_right"),
        ):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean")
        for value, name in (
            (self.diagonal_penalty, "diagonal_penalty"),
            (self.advance_a_penalty, "advance_a_penalty"),
            (self.advance_b_penalty, "advance_b_penalty"),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        object.__setattr__(
            self, "max_cells", _require_integer(self.max_cells, name="max_cells", minimum=1)
        )
        if self.band_width is not None:
            object.__setattr__(
                self,
                "band_width",
                _require_integer(self.band_width, name="band_width", minimum=0),
            )


@dataclass(frozen=True)
class MonotoneAlignmentResult:
    """An optimal ordered alignment path and its accumulated local cost."""

    a_indices: NDArray[np.intp]
    b_indices: NDArray[np.intp]
    total_cost: float
    normalized_cost: float
    visited_cells: int
    start: tuple[int, int]
    end: tuple[int, int]


def _in_band(i: int, j: int, shape: tuple[int, int], width: int | None) -> bool:
    if width is None or shape[0] == 1 or shape[1] == 1:
        return True
    expected_j = i * (shape[1] - 1) / (shape[0] - 1)
    return abs(j - expected_j) <= width


def monotone_alignment(
    local_cost: ArrayLike,
    *,
    options: MonotoneAlignmentOptions | None = None,
) -> MonotoneAlignmentResult:
    """Find a minimum-cost path through a 2D local-cost matrix.

    Allowed moves are diagonal ``(1, 1)``, candidate-only ``(1, 0)``, and
    target-only ``(0, 1)``. The returned index arrays contain every visited
    matrix cell, including repeated indices for one-sided advances. Ties prefer
    diagonal moves, then the one-sided move with the lower configured penalty,
    then candidate-only before target-only. Positive-infinite cells are
    forbidden; NaN and negative-infinite costs are invalid.
    """
    selected = MonotoneAlignmentOptions() if options is None else options
    if not isinstance(selected, MonotoneAlignmentOptions):
        raise TypeError("options must be MonotoneAlignmentOptions")
    costs = np.asarray(local_cost, dtype=float)
    if costs.ndim != 2 or costs.shape[0] == 0 or costs.shape[1] == 0:
        raise ValueError("local_cost must be a non-empty two-dimensional matrix")
    if np.isnan(costs).any() or np.isneginf(costs).any():
        raise ValueError("local_cost must not contain NaN or negative infinity")
    n_rows, n_cols = costs.shape
    required_cells = n_rows * n_cols
    if required_cells > selected.max_cells:
        raise AlignmentWorkLimitError(
            f"alignment requires {required_cells} cells, exceeding max_cells={selected.max_cells}"
        )

    accumulated = np.full(costs.shape, np.inf, dtype=float)
    parent_i = np.full(costs.shape, -1, dtype=np.intp)
    parent_j = np.full(costs.shape, -1, dtype=np.intp)
    visited_cells = 0

    for i in range(n_rows):
        for j in range(n_cols):
            if not _in_band(i, j, costs.shape, selected.band_width):
                continue
            visited_cells += 1
            local = costs[i, j]
            if np.isposinf(local):
                continue

            predecessors: list[tuple[float, int, int]] = []
            if i > 0 and j > 0:
                predecessors.append((selected.diagonal_penalty, i - 1, j - 1))
            one_sided = []
            if i > 0:
                one_sided.append((selected.advance_a_penalty, 1, i - 1, j))
            if j > 0:
                one_sided.append((selected.advance_b_penalty, 2, i, j - 1))
            one_sided.sort(key=lambda item: (item[0], item[1]))
            predecessors.extend((penalty, pi, pj) for penalty, _, pi, pj in one_sided)
            best_cost = np.inf
            best_parent: tuple[int, int] | None = None
            for penalty, pi, pj in predecessors:
                previous = accumulated[pi, pj]
                candidate = previous + penalty + local
                if candidate < best_cost:
                    best_cost = candidate
                    best_parent = (pi, pj)

            is_closed_start = i == 0 and j == 0
            is_open_start = selected.open_left
            if (is_closed_start or is_open_start) and local < best_cost:
                best_cost = float(local)
                best_parent = None

            accumulated[i, j] = best_cost
            if best_parent is not None:
                parent_i[i, j], parent_j[i, j] = best_parent

    terminals = [
        (i, j)
        for i in range(n_rows)
        for j in range(n_cols)
        if (selected.open_right or (i == n_rows - 1 and j == n_cols - 1))
        and _in_band(i, j, costs.shape, selected.band_width)
        and np.isfinite(accumulated[i, j])
    ]
    if not terminals:
        raise ValueError("no feasible monotone alignment reaches an allowed terminal cell")
    end = min(terminals, key=lambda cell: accumulated[cell])
    if not np.isfinite(accumulated[end]):
        raise ValueError("no feasible monotone alignment reaches the terminal cell")

    path: list[tuple[int, int]] = []
    current = end
    while True:
        path.append(current)
        pi = int(parent_i[current])
        pj = int(parent_j[current])
        if pi < 0 or pj < 0:
            break
        current = (pi, pj)
    path.reverse()
    a_indices = np.fromiter((cell[0] for cell in path), dtype=np.intp)
    b_indices = np.fromiter((cell[1] for cell in path), dtype=np.intp)
    total_cost = float(accumulated[end])
    return MonotoneAlignmentResult(
        a_indices=a_indices,
        b_indices=b_indices,
        total_cost=total_cost,
        normalized_cost=total_cost / len(path),
        visited_cells=visited_cells,
        start=path[0],
        end=end,
    )
