import numpy as np
import pytest

from planarcurve import (
    AlignmentWorkLimitError,
    MonotoneAlignmentOptions,
    monotone_alignment,
)


def test_identical_sequences_use_diagonal_path():
    result = monotone_alignment(np.zeros((3, 3)))

    assert result.a_indices.tolist() == [0, 1, 2]
    assert result.b_indices.tolist() == [0, 1, 2]
    assert result.total_cost == 0.0
    assert result.normalized_cost == 0.0
    assert result.start == (0, 0)
    assert result.end == (2, 2)
    assert result.visited_cells == 9


def test_one_sided_advances_preserve_order_and_charge_gap_penalties():
    costs = np.array([[0.0, np.inf, 0.0], [np.inf, 0.0, 0.0]])
    options = MonotoneAlignmentOptions(advance_a_penalty=0.5, advance_b_penalty=0.25)

    result = monotone_alignment(costs, options=options)

    assert result.a_indices.tolist() == [0, 1, 1]
    assert result.b_indices.tolist() == [0, 1, 2]
    assert np.all(np.diff(result.a_indices) >= 0)
    assert np.all(np.diff(result.b_indices) >= 0)
    assert result.total_cost == pytest.approx(0.25)


def test_ties_are_deterministic_and_diagonal_has_priority():
    costs = np.zeros((2, 2))
    options = MonotoneAlignmentOptions(advance_a_penalty=0.0, advance_b_penalty=0.0)

    first = monotone_alignment(costs, options=options)
    second = monotone_alignment(costs, options=options)

    assert first.a_indices.tolist() == [0, 1]
    assert first.b_indices.tolist() == [0, 1]
    assert first.start == second.start
    assert first.end == second.end
    assert np.array_equal(first.a_indices, second.a_indices)
    assert np.array_equal(first.b_indices, second.b_indices)


def test_open_left_and_right_allow_unmatched_prefix_and_suffix():
    costs = np.array([[5.0, 5.0, 5.0], [5.0, 0.0, 8.0], [5.0, 8.0, -1.0]])
    closed = monotone_alignment(costs)
    open_path = monotone_alignment(
        costs,
        options=MonotoneAlignmentOptions(open_left=True, open_right=True),
    )

    assert closed.total_cost == pytest.approx(4.0)
    assert open_path.start == (1, 1)
    assert open_path.end == (2, 2)
    assert open_path.total_cost == -1.0


def test_alignment_does_not_reverse_either_sequence():
    costs = np.full((3, 3), 10.0)
    costs[0, 2] = costs[1, 1] = costs[2, 0] = 0.0

    result = monotone_alignment(costs)

    assert np.all(np.diff(result.a_indices) >= 0)
    assert np.all(np.diff(result.b_indices) >= 0)
    assert result.start == (0, 0)
    assert result.end == (2, 2)
    assert not (
        np.array_equal(result.a_indices, [0, 1, 2]) and np.array_equal(result.b_indices, [2, 1, 0])
    )


def test_work_limit_and_explicit_band_constraints():
    with pytest.raises(AlignmentWorkLimitError, match="max_cells"):
        monotone_alignment(np.zeros((4, 4)), options=MonotoneAlignmentOptions(max_cells=15))

    result = monotone_alignment(np.zeros((3, 3)), options=MonotoneAlignmentOptions(band_width=0))
    assert result.visited_cells == 3
    with pytest.raises(ValueError, match="no feasible"):
        monotone_alignment(
            np.array([[0.0, 1.0, 1.0], [1.0, np.inf, 1.0], [1.0, 1.0, 0.0]]),
            options=MonotoneAlignmentOptions(band_width=0),
        )


def test_invalid_costs_and_infeasible_matrix_are_rejected():
    for value in (np.nan, -np.inf):
        with pytest.raises(ValueError, match="NaN or negative infinity"):
            monotone_alignment(np.array([[0.0, value], [0.0, 0.0]]))
    with pytest.raises(ValueError, match="no feasible"):
        monotone_alignment(np.full((2, 2), np.inf))
