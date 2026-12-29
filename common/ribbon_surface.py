"""Ribbon mid-surfaces. Rows follow the cloth; columns run across it from -1 to 1."""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline

from .kinds import F64, Ints, Point
from .top_geo import lengths, ss, unit


def flared_width(
    t: F64, root: float, gain: float, *, open_at: float, taper: tuple[float, float] | None = None
) -> F64:
    """Half width as the cloth opens. Optional (start, loss) narrows the free edge independently."""
    width = root + gain * ss(0.0, open_at, t)
    if taper is not None:
        start, loss = taper
        width = width - loss * ss(start, 1.0, t)
    return width


class Mitre(NamedTuple):
    """Keep the slanted hem and its V cut separate: they can reach different distances up the strip."""

    across: F64
    bias: F64
    notch: F64


def mitre(q: F64, width: F64, skew: float, notch: float) -> Mitre:
    return Mitre(q * width, skew * q, notch * (1 - np.abs(q)))


def pleats(x: F64, edges: F64, peaks: Sequence[float], power: float) -> F64:
    """One rounded crest per interval between valleys, with independent heights."""
    i = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(peaks) - 1)
    u = np.clip((x - edges[i]) / (edges[i + 1] - edges[i]), 0, 1)
    return np.asarray(peaks)[i] * np.sin(np.pi * u) ** power


def natural_path(ps: Sequence[F64] | F64, n: int) -> F64:
    """Sample a natural spline uniformly by arc length along its oversampled chords."""
    p = np.array(ps)
    t = lengths(p)
    qs: F64 = CubicSpline(t, p, bc_type="natural")(np.linspace(0, float(t[-1]), n * 8))
    d = lengths(qs)
    q = np.linspace(0, float(d[-1]), n)
    return np.stack([np.interp(q, d, qs[:, j]) for j in range(3)], 1)


def hem_rows(fine: F64, n: int, reserve: float, hem: F64) -> tuple[F64, F64, float]:
    """Follow an arc-length path, then add rows at fixed distances from the end (furthest first)."""
    length = np.linalg.norm(np.diff(fine, axis=0), axis=1).sum()
    t: F64 = np.r_[np.linspace(0, 1 - reserve / length, n), 1 - hem / length]
    samples = np.linspace(0, 1, len(fine))
    c = np.stack([np.interp(t, samples, fine[:, j]) for j in range(3)], 1)
    return c, t, length


class RibbonFrame(NamedTuple):
    """One local frame per row. The cut advances along a fixed loop axis or the local tangent."""

    center: F64
    side: F64
    normal: F64
    forward: F64

    def surface(self, across: F64, relief: F64, advance: F64) -> F64:
        return (
            self.center[:, None]
            + self.side[:, None] * across[..., None]
            + self.normal[:, None] * relief[..., None]
            + self.forward[..., None, :] * advance[..., None]
        )


def hanging_frame(center: F64, out: F64) -> RibbonFrame:
    """Keep every row facing out as the centreline bends."""
    tangent = unit(np.gradient(center, axis=0))
    side = unit(np.cross(tangent, out))
    normal = np.cross(side, tangent)
    normal *= np.sign((normal * out).sum(1))[:, None]
    return RibbonFrame(center, side, normal, tangent)


def loop_frame(center: F64, axis: F64, out: F64, angles: F64, reference: F64, front: slice) -> RibbonFrame:
    """Twist about the loop axis. Orient the whole strip from the front run, not each row,
    so its normal turns continuously as the cloth doubles back.
    """
    tangent = unit(np.gradient(center, axis=0))
    angle = angles[:, None]
    side = unit(np.cross(axis, out)) * np.cos(angle) + out * np.sin(angle)
    normal = unit(np.cross(side, tangent))
    normal *= np.sign((normal[front] @ reference).mean())
    return RibbonFrame(center, side, normal, axis)


def cut(cols: int, rows: int, *, across: tuple[float, float] = (-1., 1.)) -> tuple[F64, F64]:
    """Sample a paper pattern by *cell* count, including both selvages."""
    width, length = np.meshgrid(np.linspace(*across, cols + 1), np.linspace(0., 1., rows + 1))
    return width, length


def braid(grid: F64, columns: Sequence[int], *, ground: int | Sequence[int], thread: int) -> Ints:
    """Weave longitudinal stripes directly into one or more plies of the same grid."""
    rows, cols = grid.shape[:2]
    base = np.asarray(ground, int)
    dye = np.broadcast_to(base[..., None, None], (*base.shape, rows - 1, cols - 1)).copy()
    dye[..., list(columns)] = thread
    return dye


def graded_shift(points: F64, span: tuple[float, float], delta: Point, *, mirror: int | None = None) -> F64:
    """Progressively set a seam or hem by height. Mirror just the transverse component."""
    shift = ss(*span, points[..., 2])[..., None] * np.asarray(delta, float)
    if mirror is not None:
        shift[..., mirror] *= np.sign(points[..., mirror])
    return points + shift


def _cubic(a: F64, b: F64, c: F64, d: F64, t: F64) -> F64:
    r = 1. - t
    return r**3 * a + 3. * r * t * (r * b + t * c) + t**3 * d


def matched_loft(
    fitted: F64, free: F64, join: tuple[int, int], *, relax: F64, passes: int
) -> F64:
    """Join a measured yoke and an independent pattern using their cross-sections and tangents.

    Only the leading rows through the first join plus one neighbour are needed.
    Relaxation acts across the grain, keeping the measured selvages fixed.
    """
    start, stop = join
    if not (0 < start < stop < len(free) - 1 and start + 1 < len(fitted)):
        raise ValueError("the loft needs one tangent row either side of both joins")
    top = fitted[:start + 2].copy()
    strength = relax[:start + 2, 1:-1, None]
    for _ in range(passes):
        top[:, 1:-1] += strength * (top[:, :-2] + top[:, 2:] - 2. * top[:, 1:-1])
    # A central derivative spans two rows, a cubic end tangent three handle lengths.
    scale = (stop - start) / 6.
    a, d = top[start], free[stop]
    b = a + scale * (top[start + 1] - top[start - 1])
    c = d - scale * (free[stop + 1] - free[stop - 1])
    t = np.linspace(0., 1., stop - start + 1)[:, None, None]
    return np.concatenate((top[:start], _cubic(a, b, c, d, t), free[stop + 1:]))


def rolled_rail(
    controls: Sequence[Sequence[float]], steps: Sequence[int], reference: Point,
) -> tuple[RibbonFrame, F64]:
    """Piecewise cubic XYZ, half-width and unwrapped roll (degrees), sampled together.

    The reference sets the cross-section plane at zero roll. Use the analytic
    tangent, not a neighbouring chord: the spans can have different resolutions.
    """
    poles = np.asarray(controls, float)
    if not steps or poles.shape != (3 * len(steps) + 1, 5) or min(steps) <= 0:
        raise ValueError("each cubic span needs three new poles and a positive step count")
    stations, tangents = [], []
    for k, count in enumerate(steps):
        a, b, c, d = poles[3 * k:3 * k + 4]
        t = np.arange(int(k > 0), count + 1)[:, None] / count
        r = 1. - t
        stations.append(_cubic(a, b, c, d, t))
        tangents.append(r*r*(b[:3] - a[:3]) + 2*r*t*(c[:3] - b[:3]) + t*t*(d[:3] - c[:3]))
    row = np.concatenate(stations)
    tangent = unit(np.concatenate(tangents))
    front = unit(np.cross(tangent, np.asarray(reference, float)))
    theta = row[:, 4:5] * (np.pi / 180.)
    across = np.sin(theta) * front - np.cos(theta) * np.cross(tangent, front)
    return RibbonFrame(row[:, :3], across, np.cross(tangent, across), tangent), row[:, 3:4]
