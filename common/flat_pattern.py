"""Resolve angular drafting columns and their inverse map in true cloth distance.

The ruling, the supporting surface and the paint chart are independent. A key
may turn back through a pleat, so only the *material* coordinates are monotone.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import NamedTuple, Protocol, overload

import numpy as np

from common.kinds import F32, F64, Ints

type Shape = Callable[[F64], F64]
type Course = Sequence[tuple[float, float]]
type Spec = float | Course | Shape
type Field = Callable[[F64, F64], F64]


@overload
def lerp(a: float, b: float, t: float) -> float: ...
@overload
def lerp(a: F64, b: float | F64, t: float | F64) -> F64: ...
@overload
def lerp(a: float, b: F64, t: float | F64) -> F64: ...
@overload
def lerp(a: float, b: float, t: F64) -> F64: ...
def lerp(a: float | F64, b: float | F64, t: float | F64) -> float | F64:
    return a + (b - a) * t

def look(x: float, xs: F64, ys: F64) -> float:
    """one value from the table xs -> ys"""
    return float(np.interp(x, xs, ys))


def spec(v: Spec, z: F64) -> F64:
    if isinstance(v, (float, int)):
        return np.full(np.shape(z), float(v))
    if callable(v):
        return v(z)
    a = np.array(sorted(v), float)
    return np.interp(z, a[:, 0], a[:, 1])


@dataclass(slots=True)
class Key:
    """Angle (degrees), scaled relief and absolute relief as functions of height."""
    phi: Spec
    d: Spec
    hem: float
    e: Spec = 0.
    top: float | None = None


class Columns(Protocol):
    columns: list[Key]


@dataclass(frozen=True, slots=True)
class Chart:
    surface: Callable[[F64, F64, F64, F64], tuple[F64, F64]]
    levels: F64
    inverse_steps: int


class _Basis:
    """Centripetal knots. Cache the tangent operator for both drawing and cutting."""
    def __init__(self, hem: F64, mode: str) -> None:
        chord = np.linalg.norm(np.diff(hem[:, :2], axis=0), axis=1)
        self.t = np.r_[0., np.cumsum(np.sqrt(chord + 1e-5))]
        self.tangents = None
        if mode == "lin":
            return
        if mode != "cr":
            raise ValueError(f"Unknown interpolation rule: {mode}")
        n = len(self.t)
        op = np.zeros((n, n))
        dt = np.diff(self.t)
        op[0, 0], op[0, 1] = -1 / dt[0], 1 / dt[0]
        op[-1, -2], op[-1, -1] = -1 / dt[-1], 1 / dt[-1]
        i = np.arange(1, n - 1)
        a, b = dt[:-1], dt[1:]
        op[i, i + 1] = a / b / (a + b)
        op[i, i] = (b / a - a / b) / (a + b)
        op[i, i - 1] = -(b / a / (a + b))
        self.tangents = op

    def weights(self, k: Ints, q: F64) -> F64:
        weights = np.zeros((len(q), len(self.t)))
        i = np.arange(len(q))
        if self.tangents is None:
            weights[i, k], weights[i, k + 1] = 1 - q, q
        else:
            h = self.t[k + 1] - self.t[k]
            weights[i, k] = 2 * q**3 - 3 * q**2 + 1
            weights[i, k + 1] = -2 * q**3 + 3 * q**2
            a = (q**3 - 2 * q**2 + q) * h
            b = (q**3 - q**2) * h
            weights += a[:, None] * self.tangents[k] + b[:, None] * self.tangents[k + 1]
        return weights

    def divide(self, sub: int | Sequence[int]) -> tuple[F64, F64]:
        count = len(self.t) - 1
        steps = [sub] * count if isinstance(sub, int) else sub
        t = np.concatenate([*(np.arange(steps[i]) / steps[i] for i in range(count)), [1.]])
        k = np.concatenate([*(np.full(steps[i], i) for i in range(count)), [count - 1]])
        return self.weights(k, t), k + t


class Sample(NamedTuple):
    col: Ints
    across: F64
    row: Ints
    down: F64

    def read(self, grid: F64) -> F64:
        i, u, j, v = self
        return lerp(lerp(grid[i, j], grid[i + 1, j], u), lerp(grid[i, j + 1], grid[i + 1, j + 1], u), v)


def drops(ps: F64) -> F64:
    """Arc length down each ruling to its hem."""
    seg = np.linalg.norm(np.diff(ps, axis=1), axis=2)
    return np.concatenate([np.cumsum(seg[:, ::-1], 1)[:, ::-1], np.zeros((len(ps), 1))], 1)


class Cloth[K: Columns]:
    """Continuous sheet with a replaceable hem chart, independent of the final mesh."""
    def __init__(self, chart: Chart, keys: K, sub: int | Sequence[int], *, rows: int,
                 top: float | None = None, mode: str = "cr", pack: float = 1.25) -> None:
        self.chart, self.keys = chart, keys
        cols = keys.columns
        self.nk = len(cols)
        levels = chart.levels
        if top is None:
            top = float(levels[-1])
        self.fields = np.array([[spec(k.phi, levels), spec(k.d, levels), spec(k.e, levels)] for k in cols])
        zh = np.array([k.hem for k in cols], float)
        turns, self.hem_depth, edges = np.array([
            [look(h, levels, profile) for profile in controls]
            for h, controls in zip(zh, self.fields, strict=True)
        ]).T
        hem, _ = chart.surface(np.radians(turns), zh, self.hem_depth, edges)
        self.basis = _Basis(hem, mode)
        self.weights, self.q = self.basis.divide(sub)
        self.zh = self.weights @ zh
        self.rows = np.linspace(0, 1, rows)**(1 / pack)
        self.tops = np.array([top if k.top is None else k.top for k in cols], float)
        y = np.interp(self.q, np.arange(self.nk), self.tops)
        self.z = y[:, None] + (self.zh - y)[:, None] * self.rows[None]
        self.phi, self.d, self.e = self.at(self.z)
        self.grid, _ = chart.surface(self.phi, self.z, self.d, self.e)
        self.hem_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.grid[:, -1], axis=0), axis=1))]
        self.drops = drops(self.grid)
        # Body-space relief and cloth-space relief must not change the paint chart.
        self.drape: Field | None = None
        self.sag: Field | None = None

    def at(self, z: F64, w_all: F64 | None = None) -> tuple[F64, F64, F64]:
        ws = self.weights if w_all is None else w_all
        levels = self.chart.levels
        x = np.clip((z - levels[0]) / (levels[1] - levels[0]), 0, len(levels) - 1.001)
        i = x.astype(int)
        f = x - i
        channels = np.zeros((3, *z.shape))
        for k, controls in enumerate(self.fields):
            w = ws[:, k, None]
            if np.abs(w).max() >= 1e-9:
                for out, profile in zip(channels, controls, strict=True):
                    out += w * (profile[i] * (1 - f) + profile[i + 1] * f)
        return np.radians(channels[0]), channels[1], channels[2]

    def arc_at(self, q: float) -> float:
        return look(q, self.q, self.hem_arc)

    def cell(self, u: F64, v: F64) -> Sample:
        """Invert arc lengths in order: along the hem, then up the interpolated ruling."""
        x = np.interp(u, self.hem_arc, np.arange(len(self.hem_arc)))
        i = np.clip(x.astype(int), 0, len(self.hem_arc) - 2)
        f = x - i
        c: F64 = self.drops[i] * (1 - f)[:, None] + self.drops[i + 1] * f[:, None]
        j = np.clip((c > v[:, None]).sum(1) - 1, 0, len(c[0]) - 2)
        a, b = np.take_along_axis(c, j[:, None], 1)[:, 0], np.take_along_axis(c, j[:, None] + 1, 1)[:, 0]
        return Sample(i, f, j, np.clip((a - v) / np.maximum(a - b, 1e-9), 0, 1))

    def height(self, u: float) -> float:
        """length of the cloth from the hem to its top at u"""
        return look(u, self.hem_arc, self.drops[:, 0])

    def rise(self, q: F64, z: F64) -> F64:
        """distance v from the hem of the places at key coordinate q and height z"""
        x = np.interp(q, self.q, np.arange(len(self.q)))
        i = np.clip(x.astype(int), 0, len(self.q) - 2)
        a, b = (np.array([look(-h, -self.z[k], self.drops[k]) for h, k in zip(z, i + o)]) for o in (0, 1))
        return lerp(a, b, x - i)

    def place(self, u: F64, v: F64, sample: Sample | None = None) -> tuple[F64, F64, F64]:
        i, f, j, g = self.cell(u, v) if sample is None else sample
        q = lerp(self.q[i], self.q[i + 1], f)
        k = np.clip(q.astype(int), 0, self.nk - 2)
        ws = self.basis.weights(k, q - k)
        tp = np.interp(q, np.arange(self.nk), self.tops)
        h = lerp(self.zh[i], self.zh[i + 1], f)
        z = tp + (h - tp) * lerp(self.rows[j], self.rows[j + 1], g)
        p, d, e = (x[:, 0] for x in self.at(z[:, None], ws))
        if self.drape:
            e = e + self.drape(p, z)
        if self.sag:
            e = e + self.sag(u, v)
        return self.chart.surface(p, z, d, e)[0], p, z

    def inv(self, phi: F64, z: F64, q0: int, q1: int) -> F64:
        """key coordinate of the layer between keys q0..q1 at angle phi (deg), height z"""
        qq = np.linspace(q0, q1, self.chart.inverse_steps)
        ws = np.stack([np.interp(qq, self.q, self.weights[:, k]) for k in range(self.nk)], 1)
        out: list[float] = []
        for p, h in zip(phi, z):
            f = np.degrees(self.at(np.full((len(qq), 1), h), ws)[0][:, 0])
            o = np.argsort(f)
            out.append(look(p, f[o], qq[o]))
        return np.array(out)

    def slope(self, q0: int, q1: int) -> float:
        """mean rise of the hem (radians) between two keys"""
        i, j = (int(np.argmin(abs(self.q - q))) for q in (q0, q1))
        x, y, z = (float(q) for q in self.grid[j, -1] - self.grid[i, -1])
        return math.atan2(z, np.hypot(x, y))


def rib_field(azimuth: F64, descent: F64, ribs: int, links: int, prune: float) -> F32:
    """Tensor product of a periodic cubic basis and a clamped longitudinal pair."""
    n = len(azimuth)
    ws = np.zeros((n, ribs * links), np.float32)
    idx = np.arange(n)
    x = np.clip(descent, 0, 1) * links - .5
    i = np.clip(np.floor(x).astype(int), 0, links - 1)
    j = np.clip(i + 1, 0, links - 1)
    f = np.clip(x - i, 0, 1)
    f = f * f * (3 - 2 * f)
    q = (azimuth / (2 * math.pi) * ribs) % ribs
    r = np.floor(q).astype(int)
    t = q - r
    for o, w in (
        (-1, (1 - t) ** 3 / 6),
        (0, (3 * t**3 - 6 * t * t + 4) / 6),
        (1, (-3 * t**3 + 3 * t * t + 3 * t + 1) / 6),
        (2, t**3 / 6),
    ):
        rs = (r + o) % ribs
        np.add.at(ws, (idx, rs * links + i), w * (1 - f))
        np.add.at(ws, (idx, rs * links + j), w * f)
    ws[ws < prune] = 0
    ws /= ws.sum(1, keepdims=True)
    return ws
