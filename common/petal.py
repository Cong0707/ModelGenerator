"""Closed blades and radial ornaments. Geometry only; UVs follow face corners, not vertices."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise
import math

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .kinds import F64, Row
from .sweep import Faces

type Part = tuple[F64, Faces, F64]
type Frame = tuple[F64, F64, F64]  # right, up, normal


def basis(normal: Row, up: Row = (0, 0, 1)) -> tuple[F64, F64, F64]:
    """right, up, normal (orthonormal, right-handed) of an ornament that looks along `normal`"""
    n: F64 = np.array(normal, float)
    n /= np.linalg.norm(n)
    u: F64 = np.asarray(up, float)
    u = u - n * u.dot(n)
    if np.linalg.norm(u) < 1e-5:
        u = np.array([1.0, 0, 0])
        u = u - n * u.dot(n)
    u /= np.linalg.norm(u)
    return np.cross(u, n), u, n


def place(vs: F64, o: Row, axis: Row = (0, 0, -1), x: Row = (1, 0, 0)) -> F64:
    """local (x,y,z) -> world with local -Z along `axis` at origin o"""
    z: F64 = -np.asarray(axis, float)
    z /= np.linalg.norm(z)
    xs: F64 = np.asarray(x, float)
    xs = xs - z * xs.dot(z)
    xs /= np.linalg.norm(xs)
    ys = np.cross(z, xs)
    return np.asarray(o, float) + vs[:, 0:1] * xs + vs[:, 1:2] * ys + vs[:, 2:3] * z


def outward(vs: F64, fs: Sequence[Sequence[int]], uv: F64) -> Part:
    """make a closed part's winding point outwards (signed volume) and keep its per-loop uv in step"""
    c = vs.mean(0)
    vol = 0.0
    for f in fs:
        a: F64 = vs[f[0]] - c
        for i in range(1, len(f) - 1):
            b: F64 = vs[f[i]] - c
            d: F64 = vs[f[i + 1]] - c
            vol += a.dot(np.cross(b, d))
    if vol >= 0:
        return vs, [tuple(f) for f in fs], uv
    gs: Faces = []
    ws: list[F64] = []
    n = 0
    for f in fs:
        gs.append(tuple(f[::-1]))
        ws.append(uv[n : n + len(f)][::-1])
        n += len(f)
    return vs, gs, np.concatenate(ws)


def joined(parts: Sequence[Part]) -> Part:
    n = 0
    fs: Faces = []
    for v, f, _uv in parts:
        fs += [tuple(i + n for i in q) for q in f]
        n += len(v)
    return np.concatenate([v for v, _, _ in parts]), fs, np.concatenate([uv for _, _, uv in parts])


def _bands(rows: int, sides: int) -> Faces:
    """Adjacent loops, row first; wrap only the last column."""
    return [
        (a + k, a + (k + 1) % sides, a + sides + (k + 1) % sides, a + sides + k)
        for a in range(0, (rows - 1) * sides, sides)
        for k in range(sides)
    ]


def _capped(v: F64, sides: int, uv: float | tuple[float, float]) -> Part:
    """Solid with two n-gon ends, sampling a single texel."""
    fs = _bands(len(v) // sides, sides)
    fs += [tuple(range(sides))[::-1], tuple(range(len(v) - sides, len(v)))]
    return outward(v, fs, np.full((sum(len(f) for f in fs), 2), uv))


def wire(ps: F64, r: F64, nm: Row, q: int = 6) -> Part:
    """Sweep a round wire, using the same reference normal at every station (not a transported frame)."""
    ts: F64 = np.gradient(ps, axis=0)
    ts /= np.linalg.norm(ts, axis=1, keepdims=True) + 1e-12
    bs = np.cross(ts, np.asarray(nm, float))
    bs /= np.linalg.norm(bs, axis=1, keepdims=True) + 1e-12
    ns = np.cross(bs, ts)
    a = np.arange(q) * 2 * np.pi / q

    v = (
        ps[:, None]
        + r[:, None, None] * (np.cos(a)[None, :, None] * bs[:, None] + np.sin(a)[None, :, None] * ns[:, None])
    ).reshape(-1, 3)
    return _capped(v, q, 0.5)


@dataclass(frozen=True, slots=True, eq=False)
class BladeProfile:
    """Normalized half-width curve, cupped section and two UV islands.

    The top crosses both margins; the underside returns between them without
    duplicating either margin. Fades are (run near the tip, residual fraction).
    The groove is a Gaussian (depth, half-width) fading out at the point.
    """
    stations: Row
    widths: Row
    top: F64
    underside: F64
    cup_power: float
    cup_fade: tuple[float, float]
    groove: tuple[float, float]
    wall_fade: tuple[float, float]
    top_half_u: float
    back_u: tuple[float, float]  # centre, half width
    root_uv: tuple[float, float]

    def surface(
        self, l0: float, l1: float, width: float, height: float, z: tuple[float, float, float],
        *, t: F64, bend: float, roll: float, cup: float, th: float, rim_start: int,
    ) -> tuple[Part, F64]:
        """Sample root to tip (t=0..1) along +X. Return a solid and its continuous left-tip-right rim."""
        n = len(t)
        wn: F64 = PchipInterpolator(self.stations, self.widths)(t)
        w = width * wn
        r = l0 + (l1 - l0) * t
        # Quadratic through root, middle and tip heights (not control ordinates).
        zz = (1 - t) ** 2 * z[0] + 2 * t * (1 - t) * (2 * z[1] - 0.5 * (z[0] + z[2])) + t * t * z[2]
        ss: F64 = np.r_[self.top, self.underside]
        nu, m = len(self.top), len(ss)
        c, s = math.cos(roll), math.sin(roll)
        run, floor = self.cup_fade
        cut, spread = self.groove
        wall_run, wall_floor = self.wall_fade
        scale = w.max() / max(width, 1e-9)

        def up(x: F64, q: float) -> F64:
            edge = cup * np.abs(x) ** self.cup_power * min(1.0, (1 - q) / run + floor)
            rib = cut * np.exp(-((x / spread) ** 2)) * (1 - q)
            return height * (edge - rib) * scale

        vs: list[F64] = []
        for i in range(n - 1):
            x = ss * w[i]
            wall = th * height * min(1.0, (1 - t[i]) / wall_run + wall_floor)
            y = up(ss, t[i]) - np.r_[np.zeros(nu), np.full(m - nu, wall)]
            vs.append(np.stack([np.full(m, r[i]), x * c - y * s + bend * t[i] ** 2, zz[i] + x * s + y * c], 1))
        vs.append(np.array([[r[-1], bend, zz[-1] + up(np.zeros(1), 1.0)[0]]]))
        tip = (n - 1) * m

        # Choose the UV island per face, so each shared margin has two loop UVs.
        front = self.top_half_u
        back, half = self.back_u

        def pu(i: int, k: int, below: bool) -> float:
            return back - half * ss[k] * wn[i] if below else front * (1 + ss[k] * wn[i])

        fs = _bands(n - 1, m)
        uv: list[tuple[float, float]] = []
        for i in range(n - 1):
            for k in range(m):
                k1 = (k + 1) % m
                b = k >= nu - 1
                uv += [(pu(i, k, b), t[i]), (pu(i, k1, b), t[i])]
                if i == n - 2:
                    fs.append((i * m + k, i * m + k1, tip))
                    uv.append((back if b else front, 1.0))
                else:
                    uv += [(pu(i + 1, k1, b), t[i + 1]), (pu(i + 1, k, b), t[i + 1])]
        fs.append(tuple(range(m))[::-1])
        uv += [self.root_uv] * m
        points = np.concatenate(vs)
        rings = points[:-1].reshape(n - 1, m, 3)[rim_start:]
        rim = np.concatenate([rings[:, 0], points[-1:], rings[::-1, nu - 1]])
        return outward(points, fs, np.array(uv)), rim

    def radial(
        self, part: Part, rim: F64, center: F64, frame: Frame, angle: float,
        *, tilt: tuple[float, float], spread: float,
    ) -> tuple[Part, F64, F64]:
        """Place blade and rim together. Tilt authored normals by row (not by nonuniform t)."""
        xs, u, ns = frame
        d = xs * math.sin(angle) + u * math.cos(angle)
        s = np.cross(ns, d)

        def world(qs: F64) -> F64:
            return center + qs[:, 0:1] * d + qs[:, 1:2] * s + qs[:, 2:3] * ns

        v, f, uv = part
        m = len(self.top) + len(self.underside)
        rows = (len(v) - 1) // m
        x: F64 = np.r_[np.tile(np.r_[self.top, self.underside], rows), 0.0][:, None]
        tt: F64 = np.r_[np.repeat(np.linspace(0, 1, rows + 1)[:-1], m), 1.0][:, None]
        # The last vertex is the single tip. All underside vertices face back.
        front = (np.arange(len(v)) % m < len(self.top))[:, None]
        q = ns + d * (tilt[0] + tilt[1] * tt) + x * s * spread
        return outward(world(v), f, uv), world(rim), np.where(front, q, -ns)


def lathe(prof: Sequence[tuple[float, float]], nu: int = 14, steps: int = 4) -> Part:
    """closed body of revolution round local Z from [(radius,z),...] top to bottom; first and last radius should be
    ~0. Returns vertices, faces, uv (per loop). The outline runs through the points as a curve of `steps` pieces each,
    and it is turned in at least 28 steps: `nu` and the points say what the form is, not how many corners it has"""
    if nu >= 12 or steps > 1:
        nu = nu * 2 if nu > 28 else 28
        p = np.asarray(prof, float)
        u: F64 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** 0.5)]
        at = [np.linspace(float(a), float(b), steps, endpoint=False) for a, b in pairwise(u)]
        q: F64 = CubicSpline(u, p, bc_type="natural")(np.concatenate([*at, u[-1:]]))
        k = np.repeat(np.arange(len(p) - 1), steps)
        lo, hi = np.minimum(p[:-1, 0], p[1:, 0])[k], np.maximum(p[:-1, 0], p[1:, 0])[k]
        q[:-1, 0] = np.clip(q[:-1, 0], lo * 0.97, hi * 1.03)  # a curve that does not swing out between two near points
        prof = [(x[0], x[1]) for x in q]
    n = len(prof)
    a = np.arange(nu) * 2 * math.pi / nu
    vs = np.concatenate([np.stack([r * np.cos(a), r * np.sin(a), np.full(nu, z)], 1) for r, z in prof])
    fs = _bands(n, nu)
    uv: list[tuple[float, float]] = []
    for j in range(n - 1):
        for i in range(nu):
            uv += [
                (i / nu, j / (n - 1)),
                ((i + 1) / nu, j / (n - 1)),
                ((i + 1) / nu, (j + 1) / (n - 1)),
                (i / nu, (j + 1) / (n - 1)),
            ]
    fs += [tuple(range(nu)), tuple((n - 1) * nu + i for i in range(nu))[::-1]]
    uv += [(0.5, 0.0)] * nu + [(0.5, 1.0)] * nu
    return outward(vs, fs, np.array(uv))


def bead(r: float, sq: float = 1.0, nu: int = 14, nv: int = 8) -> Part:
    """round bead; those of a ring of beads (nu below 12) stay simple"""
    t = np.linspace(0, math.pi, (nv if nu < 12 else 16) + 1)
    return lathe([(max(r * math.sin(x), r * 0.02), r * sq * math.cos(x)) for x in t], nu, 1)


def bead_ring(
    template: Part, center: F64, frame: Frame, radius: float, count: int, *, reverse: bool = False,
) -> Iterator[tuple[float, Part]]:
    """Copy a bead without spinning its local axes. Reverse turns both X and Z, preserving winding."""
    xs, u, ns = frame
    v, f, uv = template
    for i in range(count):
        b = 2 * math.pi * i / count
        if reverse:
            c = center + radius * (math.cos(b) * u - math.sin(b) * xs)
            placed = c - v[:, 0:1] * xs + v[:, 1:2] * u - v[:, 2:3] * ns
        else:
            c = center + radius * (math.sin(b) * xs + math.cos(b) * u)
            placed = c + v[:, 0:1] * xs + v[:, 1:2] * u + v[:, 2:3] * ns
        yield b, (placed, f, uv)


def plate(
    center: F64, frame: Frame, profile: Sequence[tuple[float, float]], sides: int, uv: tuple[float, float],
) -> Part:
    """Capped radial plate with circular (radius, axial offset) rings."""
    xs, u, ns = frame
    a = np.arange(sides) * 2 * math.pi / sides
    radial = np.sin(a)[:, None] * xs + np.cos(a)[:, None] * u
    v = np.concatenate([center + r * radial + z * ns for r, z in profile])
    return _capped(v, sides, uv)


def polar_dome(
    center: F64, frame: Frame, radius: float, offset: float, height: float, nu: int, nv: int,
) -> Part:
    """Ellipsoid in a local frame, starting on +up. Weld poles but keep separate loop UVs across the seam."""
    xs, u, ns = frame
    points: list[F64] = []
    for j in range(nv + 1):
        t = math.pi * j / nv
        for i in range(1 if j == 0 or j == nv else nu):
            b = 2 * math.pi * i / nu
            points.append(
                center
                + (offset + height * math.cos(t)) * ns
                + radius * math.sin(t) * (math.sin(b) * xs + math.cos(b) * u)
            )

    def index(y: int, x: int) -> int:
        if y == 0:
            return 0
        if y == nv:
            return len(points) - 1
        return 1 + (y - 1) * nu + x % nu

    faces: Faces = []
    places: list[tuple[float, float]] = []
    for j in range(nv):
        for i in range(nu):
            q = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            if j == 0:
                q = [q[0], q[2], q[3]]
            elif j == nv - 1:
                q = [q[0], q[1], q[2]]
            faces.append(tuple(index(y, x) for y, x in q))
            places += [(x / nu, y / nv) for y, x in q]
    return outward(np.array(points), faces, np.array(places))


def turned_back(
    part: Part, center: F64, frame: Frame, *, front_offset: float, back_offset: float, flatten: float,
) -> Part:
    """Turn a front piece about the up axis and compress its relief relative to the new centre."""
    xs, _, ns = frame
    vs, fs, uv = part
    qs = vs - center
    z = qs @ ns
    vb = (
        center
        + qs
        - 2 * (qs @ xs)[:, None] * xs
        + (-z - (back_offset + (z - front_offset) * flatten))[:, None] * ns
    )
    return vb, fs, uv
