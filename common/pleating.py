"""Dimensionless gather profiles and indexed cloth panels, independent of the garment frame."""
from __future__ import annotations

from typing import Final

from common.kinds import F64, Ints

import numpy as np


# One period in arc-length coordinates. Reuse the quadrature nodes, not fitted point data.
_ARC: Final[F64] = np.linspace(0., 1., 241)
_TURN: Final[F64] = np.sin(2 * np.pi * _ARC)


def gather_profile(angle: float, phase: F64) -> tuple[F64, F64]:
    """Integrate a rotating unit tangent, then sample at fractions of the cloth length.

    The peak tangent angle is in radians. The projected run may turn backwards;
    normalise it by its final displacement, not by its extrema or sorted x.
    """
    if not np.isfinite(angle):
        raise ValueError("褶角需要有限弧度")
    if abs(angle) < 1e-12:
        return np.clip(phase, 0., 1.), np.zeros_like(phase, dtype=float)
    a = angle * _TURN
    x: F64 = np.r_[0., np.cumsum(0.5 * (np.cos(a[1:]) + np.cos(a[:-1])))]
    y: F64 = np.r_[0., np.cumsum(0.5 * (np.sin(a[1:]) + np.sin(a[:-1])))]
    if abs(x[-1]) < 1e-10:
        raise ValueError("褶面投影宽度接近零，无法求纸样")
    x /= x[-1]
    y = (y - y.min()) / (y.max() - y.min())
    return np.interp(phase, _ARC, x), np.interp(phase, _ARC, y)


def fold_columns(count: int, divisions: int, *, endpoint: bool = False) -> tuple[Ints, F64]:
    """Fold index and local phase. A repeated seam is (count, 0), not (count - 1, 1)."""
    if min(count, divisions) < 1:
        raise ValueError("褶数和每褶分段数须为正数")
    col = np.arange(count * divisions + int(endpoint))
    return col // divisions, (col % divisions) / divisions


def fold_spans(edges: F64, fold: Ints, *, period: float | None = None) -> tuple[F64, F64]:
    """Origin and width of each column’s fold, reused for every row of a flounce.

    For a repeated seam extend the first interval into the next turn, rather
    than wrapping its origin back and creating an angular discontinuity.
    """
    if period is not None:
        edges = np.concatenate([edges, edges[1:2] + period])
    start = edges[fold]
    return start, edges[fold + 1] - start


def panel_quads(ids: Ints, *, ring: bool = False, by_column: bool = False) -> Ints:
    """Join a panel in its storage order; each quad goes down, across, up.

    `ids` is rows × columns, or columns × rows for by_column. Keep both axes
    on the result so a cut mask still selects the same cells and UV corners.
    A ring joins the last column to the first without adding any vertices.
    """
    cols = ids if by_column else ids.T
    other = np.roll(cols, -1, axis=0) if ring else cols[1:]
    if not ring:
        cols = cols[:-1]
    cells = np.stack((cols[:, :-1], cols[:, 1:], other[:, 1:], other[:, :-1]), axis=-1)
    return cells if by_column else cells.transpose(1, 0, 2)
