# Generic monotone alignment

`monotone_alignment(local_cost, options=...)` aligns an ordered candidate sequence (matrix rows, A) with an ordered target sequence (columns, B). The caller constructs the cost matrix from its own features. PlanarCurve does not infer physical writing direction, reverse either sequence, or attach raster, handwriting, confidence, or radius semantics.

The dynamic program permits only diagonal `(1, 1)`, candidate-only `(1, 0)`, and target-only `(0, 1)` moves. Indices therefore never decrease. One-sided moves charge their configured advance penalty. The result arrays contain the indices of every visited matrix cell, including repeated indices for one-sided moves. `total_cost` includes visited local costs and transition penalties; `normalized_cost` is the total divided by the number of path cells.

## Open boundaries

`open_left=True` permits the path to start at any matrix cell. Prefix observations from either sequence before that cell are unaligned and uncharged. `open_right=True` permits the path to end at any matrix cell, leaving suffix observations from either sequence unaligned and uncharged. With either option false, the corresponding path boundary is fixed to the matrix corner `(0, 0)` or `(N-1, M-1)`. These flags refer to the alignment path's left/start and right/end boundaries, not to a particular sequence.

## Determinism and work limits

Equal-cost predecessors prefer diagonal, then the one-sided move with the lower configured penalty, then candidate-only before target-only. Positive-infinite local costs forbid cells. NaN and negative infinity are rejected. If no allowed path reaches the required terminal boundary, `ValueError` is raised rather than returning a partial result.

`max_cells` bounds the full `N * M` dynamic-programming problem before its working arrays are allocated. `visited_cells` reports cells examined in the search. An optional integer `band_width` constrains cells to that many target-index cells from the linearly normalized diagonal between the matrix corners. A band-constrained failure is explicit, and `max_cells` still applies to the full matrix size.

```{automodule} planarcurve.alignment
:members:
:undoc-members:
:show-inheritance:
:member-order: bysource
```
