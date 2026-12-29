"""Sample a continuous draft at physical spacings, preserving folds and seam allowances."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
import math
from typing import NamedTuple

import numpy as np

from common.cloth_panels import unit
from common.flat_pattern import Cloth, Field, lerp
from common.kinds import F64


class Border(NamedTuple):
    """An edge of a sheet with the columns that keep their true distance from it: its place u, the direction into the
    cloth, width of the cloth at a height per metre of hem, distances of the columns."""

    at: float
    into: int
    scale: Callable[[F64], F64]
    off: Sequence[float]

    def widths(self, v: F64, limit: float) -> F64:
        """Convert trim distances into material coordinates near gathered edges."""
        return np.minimum(1 / self.scale(v), limit)


@dataclass(frozen=True, slots=True)
class Gauge:
    """Resolution policy, independent of cut, units and angular frame."""
    segments: int
    levels: tuple[float, ...]
    smooth: float
    reach: float
    clearance: float
    strip_gap: float
    strip_limit: float

    def _spacing(self, c: Cloth, length: float, angle: float, levels: Sequence[float]) -> F64:
        """Use the highest curvature cost across levels, softened in arc distance."""
        grid = [np.linspace(i, i + 1, self.segments, endpoint=False) for i in range(c.nk - 1)]
        q = np.concatenate([*grid, [c.nk - 1]])
        u = np.unique(np.round(np.interp(q, c.q, c.hem_arc), 7))
        step = np.diff(u)
        cost = np.zeros_like(step)
        for v in levels:
            d = np.diff(c.place(u, np.full(len(u), v))[0], axis=0)
            tangent = unit(d)
            turn = np.degrees(np.arccos(np.clip((tangent[1:] * tangent[:-1]).sum(1), -1, 1)))
            a = np.concatenate([turn[:1], (turn[1:] + turn[:-1]) / 2, turn[-1:]])
            cost = np.maximum(cost, np.hypot(np.linalg.norm(d, axis=1) / length, a / angle))
        mid = u[:-1] + step / 2
        kernel = np.exp(-.5 * (mid[:, None] - mid[None])**2 / self.smooth**2) * step
        density = (kernel * (cost / step)[None]).sum(1) / kernel.sum(1)
        count = np.r_[0., np.cumsum(density * step)]
        return np.interp(np.linspace(0., float(count[-1]), math.ceil(count[-1]) + 1), count, u)

    def panel(self, c: Cloth, length: float, angle: float, low: Sequence[float], up: int,
              edges: Sequence[Border], pack: float, *, levels: Sequence[float] | None = None,
              split: bool = False) -> tuple[F64, F64]:
        """Pin trim rows in metres; distribute upper rows over the remaining length.

        Free columns relax over ``reach``. In a narrow strip with several folds
        they instead share the entire space between neighbouring trim bundles.
        """
        us = self._spacing(c, length, angle, self.levels if levels is None else levels)
        s = np.linspace(0, 1, up + 1)[1:]**pack
        if split:
            return self._strips(c, us, low, s, edges)
        left = right = None
        for edge in edges:
            offsets = edge.off
            limit = offsets[-1] + .35 * (offsets[-1] - offsets[-2]) + self.clearance
            us = us[(us - edge.at) * edge.into > limit]
            if edge.into > 0:
                left = edge
            else:
                right = edge
        cols: list[tuple[Border | None, float]] = [(left, o) for o in left.off] if left else []
        cols.extend((None, float(u)) for u in us)
        if right:
            cols.extend((right, o) for o in reversed(right.off))
        u_all = np.empty((len(cols), len(low) + up))
        v_all = np.empty_like(u_all)
        for i, (follows, offset) in enumerate(cols):
            u0 = offset if follows is None else follows.at + follows.into * offset
            v = np.concatenate([low, lerp(low[-1], c.height(u0), s)])[::-1]
            u = np.full(len(v), u0)
            if follows:
                width = follows.widths(v, .9 * self.reach / follows.off[-1])
                u = follows.at + follows.into * offset * width
            else:
                for edge in (left, right):
                    if edge and (x := (u0 - edge.at) * edge.into) < self.reach:
                        margin = edge.off[-1]
                        w = margin * edge.widths(v, .9 * self.reach / margin)
                        u = edge.at + edge.into * (w + (x - margin) * (self.reach - w) / (self.reach - margin))
            u_all[i], v_all[i] = np.clip(u, 0, c.hem_arc[-1]), v
        return u_all, v_all

    def _strips(self, c: Cloth, us: F64, low: Sequence[float], s: F64, lines: Sequence[Border]) -> tuple[F64, F64]:
        up = len(s)
        top = min(c.height(float(u)) for u in (us[0], us.mean(), us[-1]))
        v: F64 = np.concatenate([low, lerp(low[-1], top, s)])[::-1]
        bundles: list[F64] = []  # every line with its columns, in rising order
        for e in lines:
            w = e.widths(v, self.strip_limit)
            k = e.at + e.into * np.asarray(e.off, float)[:, None] * w[None]
            bundles.append(k if e.into > 0 else k[::-1])
        cols = [bundles[0]]
        for a, b in pairwise(bundles):
            f = us[(us > a[-1, -1] + self.strip_gap) & (us < b[0, -1] - self.strip_gap)]
            g: F64 = (f - a[-1, -1]) / (b[0, -1] - a[-1, -1])
            cols += [a[-1][None] + g[:, None] * (b[0] - a[-1])[None], b]
        u_all = np.clip(np.concatenate(cols), 0, c.hem_arc[-1])
        v_all = np.tile(v, (len(u_all), 1))
        # the length differs from column to column: the upper rows share it
        h = np.array([c.height(float(u)) for u in u_all[:, -1]])
        v_all[:, :up] = low[-1] + (v_all[:, :up] - low[-1]) * ((h - low[-1]) / (v[0] - low[-1]))[:, None]
        return u_all, v_all


def envelope(layers: Iterable[tuple[F64, F64, F64]], *, high: float, low: float, step: float,
             divisions: int, samples: int, guard: int, blend: int, clear: float, flare: float,
             free: float) -> Field:
    """Upper bound below overlying sheets supplied as (angle, height, relief) grids.

    Sample the folds on the cylinder, erode across nearby angles, then limit
    expansion towards the free edge. The return value interpolates across the seam.
    """
    pitch = 360 / divisions
    zz = np.arange(high, low, -step)
    qs = np.full((divisions, len(zz)), -np.inf)
    fractions = np.linspace(0., 1., samples)
    for angles, heights, relief in layers:
        a = (np.degrees(angles) + 180) % 360 - 180
        for i in range(len(a) - 1):
            da = (a[i + 1] - a[i] + 180) % 360 - 180
            dz, dw = heights[i + 1] - heights[i], relief[i + 1] - relief[i]
            for t in fractions:
                z, p, w = heights[i] + dz * t, a[i] + da * t, relief[i] + dw * t
                order = np.argsort(z)
                j = np.where((zz >= z.min()) & (zz <= z.max()))[0]
                k = np.round((np.interp(zz[j], z[order], p[order]) + 180) / pitch).astype(int) % divisions
                np.maximum.at(qs, (k, j), np.interp(zz[j], z[order], w[order]))
    cap = np.where(qs < 0, free, qs - clear)
    cap = np.min([np.roll(cap, i, 0) for i in range(-guard, guard + 1)], 0)
    for j in range(1, len(zz)):
        cap[:, j] = np.minimum(cap[:, j], cap[:, j - 1] + flare * (zz[j - 1] - zz[j]))
    cap = np.mean([np.roll(cap, i, 0) for i in range(-blend, blend + 1)], 0)

    def ceiling(phi: F64, z: F64) -> F64:
        x = ((np.degrees(phi) + 180) % 360) / pitch
        y = np.clip((zz[0] - z) / step, 0, len(zz) - 1.001)
        i, j = np.floor(x).astype(int), y.astype(int)
        u, v = x - i, y - j
        a, b = i % divisions, (i + 1) % divisions
        return lerp(lerp(cap[a, j], cap[b, j], u), lerp(cap[a, j + 1], cap[b, j + 1], u), v)

    return ceiling
