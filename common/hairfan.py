"""Build parting fans and bent blades from independent, ordered control channels.

Widths are half widths. A rail can mix samples at physical heights, arc-length
fractions and distances from the root. Callers supply the scalp field, stations,
sampling tolerances and all style-dependent profiles.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
import math
from typing import NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.sparse import coo_matrix

from . import groom
from .kinds import F64, Ints, Row
from .runtime import NATIVE
from .sweep import Faces

if NATIVE:
    from .hairlock import Facing, Profile, Span, Table, added, along, dense, ss, unit, way
    from .hairsheet import Branch, Fork


type Channel = float | Row


def stations(*channels: Channel) -> F64:
    """One editable track per coordinate. Broadcast constant channels, never truncate a track."""
    tracks = [np.asarray(c, float) for c in channels]
    return np.stack(np.broadcast_arrays(*tracks), -1).reshape(-1, len(tracks))


def segment[T](place: Callable[..., T], *channels: Channel) -> list[T]:
    """Project a run through its own coordinate chart before joining it to the next run."""
    return [place(*row) for row in stations(*channels)]


def ramp(end: float, *knots: Span) -> list[Span]:
    """An offset/rotation relative to the incoming direction, with optional interior handles."""
    return [(0, 0), *knots, (1, end)]


class Fan(NamedTuple):
    """Natural inside-to-outside lanes. Only reverse lane order at the sheet boundary."""

    edges: list[float]
    lanes: list[Span]  # centre and radius on [-1, 1]

    @classmethod
    def weighted(cls, weights: Sequence[float]) -> Fan:
        total = np.cumsum(weights)
        edges = np.r_[-1, total / total[-1] * 2 - 1]
        return cls(edges[1:-1].tolist(), [((a + b) / 2, (b - a) / 2) for a, b in pairwise(edges)])

    def fork(self, branches: list[Branch], side: int, *, t: float = 0.0, z: float | None = None) -> Fork:
        if len(branches) != len(self.lanes):
            raise ValueError("Each lane must lead to one branch")
        if side < 0:
            return Fork([-x for x in reversed(self.edges)], branches[::-1], t=t, z=z)
        return Fork(self.edges, branches, t=t, z=z)


def curl_path(
    start: F64, tangent: F64, side: int, bearing: Span, radius: Span, turn: float, *, steps: int, count: int,
) -> F64:
    """Integrate a turning downward tangent with changing radius and azimuth (degrees).

    Bearing is relative to the local transverse tangent before mirroring. Use right
    endpoints on the fine grid, then select control stations including both ends.
    """
    t = np.linspace(0, 1, steps + 1)
    theta = np.radians(turn * t)
    a = np.radians(np.interp(t, [0, 1], bearing)) - math.atan2(tangent[1], -tangent[0])
    r = np.interp(t, [0, 1], radius)
    direction = np.stack([-side * np.cos(a), -np.sin(a), 0 * a], 1) * np.sin(theta)[:, None]
    direction -= np.array([0, 0, 1.0]) * np.cos(theta)[:, None]
    increments = (direction * (r * np.radians(turn) / steps)[:, None])[1:]
    path = start + np.concatenate([np.zeros((1, 3)), np.cumsum(increments, 0)])
    return path[np.linspace(0, steps, count).astype(int)]


@dataclass(frozen=True, slots=True)
class Descent:
    """Common longitudinal coordinate for a hanging fan, its relief and its chain."""

    line: F64
    length: float
    spacing: float
    _shares: dict[float, float] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __call__(self, height: float) -> float:
        # The same height often controls several ridges, widths and tone stops.
        if height not in self._shares:
            self._shares[height] = groom.height_share(self.line, height, rule="descent")
        return self._shares[height]

    def by_height(self, rows: Table) -> list[Span]:
        return [(self(z), v) for z, v in rows]

    def _distinct(self, rows: Table) -> list[Span]:
        # Compare consecutive source stations, not just retained ones: equal-height
        # samples can project to the same station near a horizontal turn.
        return [rows[0], *(b for a, b in pairwise(rows) if b[0] > a[0] + self.spacing)]

    def width(self, root: Table, below: Table, tip: float) -> list[Span]:
        rows = [(m / self.length, w) for m, w in root] + self.by_height(below)
        if rows[0][0] > 0:
            rows.insert(0, (0.0, rows[0][1]))
        return self._distinct([*rows, (1.0, tip)])

    def until(self, rows: Table, cut: float, value: float, reserve: float) -> list[Span]:
        lead = [p for p in self.by_height(rows) if p[0] < cut - reserve]
        return self._distinct([*lead, (cut, value)])


def thickness_ratio(width: F64, thickness: F64 | float, scale: float, floor: float, cap: float) -> F64:
    """Bound aspect ratio at pinched tips without changing the half-width track."""
    return np.minimum(thickness / (scale * np.maximum(width, floor)), cap)


def sample_indices(count: int, stride: int) -> Ints:
    """Subsample a dense run for lofting while always retaining its last station."""
    return np.r_[0 : count - 1 : stride, count - 1]


class Blade(NamedTuple):
    line: F64
    tangent: F64
    side: F64
    normal: F64
    width: F64
    curvature: F64
    share: F64

    def shifted(self, sign: int, amount: F64, translation: float) -> Blade:
        """Divide an edge correction between translation and widening, preserving the original frame."""
        return self._replace(
            line=self.line + self.side * (sign * translation * amount)[:, None],
            width=self.width + (1 - translation) * amount,
        )

    def facing(self, points: F64) -> F64:
        return self.normal[((points[:, None] - self.line[None]) ** 2).sum(-1).argmin(1)]

    def border(self, sign: int, minimum: float) -> tuple[F64, F64]:
        """Offset on the circular cross-section, returning the matching rotated normal."""
        k = np.maximum(self.curvature, minimum)
        a = self.width * k
        line = self.line + self.side * (sign * np.sin(a) / k)[:, None] - self.normal * ((1 - np.cos(a)) / k)[:, None]
        normal = self.normal * np.cos(a)[:, None] + self.side * (sign * np.sin(a))[:, None]
        return line, normal


def interpolate(rows: F64, field: Facing, *, exponent: float, count: int, units: float) -> Blade:
    """Position and roll are natural cubic; width is monotone cubic; curvature is linear.

    Sample the field in authoring units before converting lengths to metres.
    Roll is in degrees and curvature is already in inverse metres.
    """
    p = rows[:, :3]
    t = added(np.linalg.norm(np.diff(p, axis=0), axis=1) ** exponent)
    t /= t[-1]
    q = np.linspace(0, 1, count)
    center = CubicSpline(t, p, bc_type="natural")(q)
    tangent = unit(np.gradient(center, axis=0))
    f = field(center)
    n = unit(f - tangent * (f * tangent).sum(1, keepdims=True))
    side = np.cross(tangent, n)
    angle = np.radians(CubicSpline(t, rows[:, 4], bc_type="natural")(q))[:, None]
    c, s = np.cos(angle), np.sin(angle)
    d = way(center)
    width = np.maximum(PchipInterpolator(t, rows[:, 3])(q), 0)
    return Blade(center / units, tangent, side * c + n * s, n * c - side * s,
                 width / units, np.interp(q, t, rows[:, 5]), d / d[-1])


def bent_band(
    rows: F64, side: int, thickness: Profile, field: Facing, *, count: int, blend: float, stride: int,
) -> tuple[F64, F64, F64, F64, Facing | None]:
    """Mixed surface/free stations (m, mm, degrees). NaN angles follow the surface field.

    Project each control onto the dense path by distance; local reversals must not
    reorder controls. At the first free turn blend into the authored azimuth.
    """
    points = rows[:, :3] * [side, 1, 1]
    line = dense(points)
    t = np.maximum.accumulate(groom.station_shares(line, points, by_arc=True))
    t[-1] = 1.0
    q = np.linspace(0, 1, count)
    w = np.interp(q, t, rows[:, 3]) * 0.001
    h = np.full(count, float(thickness)) if isinstance(thickness, (int, float)) else along(q, thickness)
    finite = np.where(np.isfinite(rows[:, 4]))[0]
    if not len(finite):
        return points, q, w, h * 0.001, None
    distance = way(line)
    turned, angles = t[finite], rows[finite, 4]
    start = float(turned[0])

    def facing(ps: F64) -> F64:
        nearest = ((ps[:, None] - line[None, ::stride]) ** 2).sum(-1).argmin(1) * stride
        u = distance[nearest] / distance[-1]
        a = np.radians(np.interp(u, turned, angles))
        target = np.stack([side * np.cos(a), np.sin(a), 0 * a], 1)
        mix = ss(start - blend, start, u)[:, None]
        return unit(field(ps) * (1 - mix) + target * mix)

    return points, q, w, h * 0.001, facing


def spread(values: F64, faces: Faces, pair: Ints, passes: int) -> F64:
    """Diffuse contact displacements on the paired front/back sheet without losing peak clearance."""
    edges = pair[np.array([(f[i], f[i - 1]) for f in faces if len(f) < 5 for i in range(len(f))])]
    edges = edges[edges[:, 0] != edges[:, 1]]
    ends = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    adjacency = coo_matrix((np.ones(2 * len(edges)), ends), shape=(len(values), len(values))).tocsr()
    adjacency.data[:] = 1.0
    degree = np.maximum(np.asarray(adjacency.sum(1)).ravel(), 1)
    d = values.copy()
    for _ in range(passes):
        d = np.maximum(values, 0.5 * d + 0.5 * (adjacency @ d) / degree)
    return d[pair]
