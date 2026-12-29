from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
import hashlib
from itertools import pairwise
import math
import os
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, final, overload

from . import bow, flower, skirt_net
from common import bl, pleating, stitch
from common.catmull import smooth_path
from common.cloth_panels import Net, Patch, Turnover, normals
from common.flat_pattern import Chart, Cloth, Course, Field, Key, Shape, Spec, drops, lerp, look, rib_field, spec
from common.gathers import Gathers
from common.panel_layout import Border, Gauge, envelope
from common.top_geo import dark, lengths, resample, ss
from .skirt_net import Bead, Disc, Leaf, Sewing, Stem, Stitch, cord, cord_rows, open_cloth, tape, tape_rows
from . import top_shape
from . import skirt_boot, skirt_paint
from .skirt_paint import Scale
from common.bl import driver, skeleton
from common.kinds import F32, F64, Ints, Row
from common.paths import ROOT
from common.say import say

import numpy as np
from numpy import radians as rad
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from common.rig import Ctx, Faces, Weights

    import bpy

# one blend of bones for a whole piece
type Blend = list[tuple[str, float]]
# weights for places 0..1 along a ribbon
type Hold = Callable[[F64], Weights]

TEX: Final[str] = ROOT + "/tex/skirt"

# ================================================================ body coordinates
ZT: Final[float] = 1.15  # top of cloth and ribs, hidden inside the corset (see top_shape.waist)
_K: Final[F64] = np.array(
    [
        (1.20, 0.0600, -0.0880, 0.0290, 0.006),
        (1.167, 0.0630, -0.0915, 0.0310, 0.006),
        (1.14, 0.0835, -0.1005, 0.0410, 0.009),
        (1.10, 0.1035, -0.1120, 0.0515, 0.015),
        (1.05, 0.1225, -0.1225, 0.0640, 0.026),
        (0.98, 0.1500, -0.1285, 0.0840, 0.036),
        (0.91, 0.1790, -0.1380, 0.1100, 0.042),
        (0.84, 0.2090, -0.1490, 0.1400, 0.045),
        (0.77, 0.2460, -0.1610, 0.1680, 0.047),
        (0.70, 0.2830, -0.1730, 0.1950, 0.048),
        (0.63, 0.3210, -0.1860, 0.2230, 0.048),
        (0.56, 0.3560, -0.1990, 0.2480, 0.048),
        (0.49, 0.3860, -0.2120, 0.2710, 0.048),
        (0.42, 0.4070, -0.2220, 0.2930, 0.048),
        (0.35, 0.4260, -0.2310, 0.3110, 0.048),
        (0.28, 0.4430, -0.2400, 0.3270, 0.048),
        (0.21, 0.4580, -0.2500, 0.3420, 0.048),
        (0.10, 0.4760, -0.2630, 0.3600, 0.048),
    ]
)[::-1]
_ZS: Final[F64] = np.linspace(0.10, 1.20, 1101)

def _tab(c: int) -> F64:
    y = np.interp(_ZS, _K[:, 0], _K[:, c])
    g: F64 = np.exp(-0.5 * (np.arange(-60, 61) / 20.0) ** 2)
    g /= g.sum()
    e: F64 = np.concatenate([2 * y[0] - y[60:0:-1], y, 2 * y[-1] - y[-2:-62:-1]])
    return np.convolve(e, g, "valid")

_A0: Final[F64] = _tab(1)
_F0: Final[F64] = _tab(2)
_B0: Final[F64] = _tab(3)
_T0: Final[F64] = _tab(4)

def prof(z: float | F64) -> tuple[F64, F64, F64]:
    z = np.asarray(z, float)
    return np.interp(z, _ZS, _A0), np.interp(z, _ZS, _F0), np.interp(z, _ZS, _B0)

def mth(z: float | F64) -> F64:
    z = np.asarray(z, float)
    return np.interp(z, _ZS, _T0) / 0.048  # layers get thinner towards the waist

def body(phi: float | F64, z: float | F64, d: float | F64 = 0.0, e: float | F64 = 0.0) -> tuple[F64, F64]:
    """(phi rad, z, d metres at hem scale, e metres on top of that) -> xyz, horizontal outward normal"""
    phi, z, d, e = np.broadcast_arrays(
        np.asarray(phi, float), np.asarray(z, float), np.asarray(d, float), np.asarray(e, float)
    )
    a, f, b = prof(z)
    c = (f + b) / 2
    r = (b - f) / 2
    s, k = np.sin(phi), np.cos(phi)
    nx, ny = r * s, -a * k
    ls = np.hypot(nx, ny)
    nx, ny = nx / ls, ny / ls
    q = d * mth(z) + e
    return np.stack([a * s + nx * q, c - r * k + ny * q, z], -1), np.stack([nx, ny, 0 * z], -1)

@overload
def zhem(phi: float) -> float: ...
@overload
def zhem(phi: F64) -> F64: ...
def zhem(phi: float | F64) -> float | F64:
    return 0.165 + 0.047 * np.sin(phi) ** 2  # lowest hem: a little higher at the sides

@overload
def rib_s(phi: float, z: float) -> float: ...
@overload
def rib_s(phi: F64, z: F64) -> F64: ...
def rib_s(phi: float | F64, z: float | F64) -> float | F64:
    return (ZT - z) / (ZT - zhem(phi))

def over_waist(x: float, z: float, o: float, d: float) -> float:
    """extra height e that puts a layer d exactly o metres above the shared waist surface, at front position x, height
    z"""
    a = np.linspace(0, math.pi / 2, 400)
    p = top_shape.waist_xyz(a, np.full(400, z), o)
    y = float(np.interp(x, p[:, 0], p[:, 1]))
    half = float(prof(z)[0]) + d * float(mth(z))
    lo, hi = -0.01, 0.04
    e = 0.0
    for _ in range(30):
        e = (lo + hi) / 2
        q, _n = body(math.asin(min(0.999, x / (half + e))), z, d, e)
        lo, hi = (e, hi) if q[1] > y else (lo, e)
    return e

# ================================================================ ribs and skinning
NR: Final[int] = 32  # ribs
NK: Final[int] = 10  # nodes of each
RIB: Final[list[str]] = [f"skirt#{i:02d}" for i in range(NR)]

def ribs(ctx: Ctx) -> None:
    for i, n in enumerate(RIB):  # ribs run just under the outer cloth, so that sash and tails rest on it
        p = 2 * math.pi * i / NR
        z = ZT - (ZT - zhem(p)) * np.linspace(0, 1, NK)
        a = abs((math.degrees(p) + 180) % 360 - 180)
        ps, _ = body(np.full(NK, p), z, lerp(0.007, 0.030, ss(24, 46, a)))
        _ = ctx.chain(n, "hips", ps, stiff=0.14, damp=0.055, grav=1.0, wind=0.52, radius=0.022, group="skirt")

def rib_weights(phi: Row, z: Row, prune: float = 0.004) -> F32:
    """smooth skinning: cubic B-spline over four neighbouring ribs x two bones along each rib"""
    ph: F64 = np.asarray(phi, float).ravel()
    zs: F64 = np.asarray(z, float).ravel()
    return rib_field(ph, rib_s(ph, zs), NR, NK - 1, prune)

def _bone(b: int) -> str:
    """name of the bone that column b of rib_weights stands for"""
    k = NK - 1
    return f"{RIB[b // k]}.{b % k:02d}"

def rib_list(ws: F32) -> Weights:
    out: Weights = []
    for b in np.nonzero(ws.any(0))[0]:
        m = np.nonzero(ws[:, b])[0]
        out.append((_bone(int(b)), m, ws[m, b].astype(float)))
    return out

def rib_bone(phi: float, z: float) -> str:
    """name of the rib bone nearest to a point (parent for things that hang on the skirt)"""
    k = NK - 1
    return f"{RIB[round(phi / (2 * math.pi) * NR) % NR]}.{int(np.clip(rib_s(phi, z) * k, 0, k - 1)):02d}"

# Cloth sections use the same chart even if a panel ends below the waist.
_CHART = Chart(body, np.linspace(.15, ZT, 200), inverse_steps=240)
_GAUGE = Gauge(segments=24, levels=(.02, .16, .36), smooth=.004, reach=.085,
               clearance=.002, strip_gap=.0015, strip_limit=2.2)
_TURN = Turnover(rim=.0011, feather=.0003, steps=4, allowance=.8)
RIM: Final[float] = _TURN.rim

@dataclass(frozen=True, slots=True)
class Fold:
    """Where a fold is: numbers of the keys at its edge and at its inner turn, which layer lies on top (see
    Keys.fold), the heights it grows between, the angle of the edge."""

    edge: int
    inner: int
    up: bool
    z0: float
    z1: float
    pe: float = 0.0

# ================================================================ folds as key columns
@final
@dataclass(slots=True)
class Keys:
    """key columns that remember where the folds are (for the painter); lw: how much of its line a column has at a
    height"""

    columns: list[Key] = field(default_factory=list)
    folds: list[Fold] = field(default_factory=list)
    lw: dict[int, Shape] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.columns)

    def add(self, *k: tuple[Spec, Spec, float]) -> None:
        """columns as (phi, d, hem)"""
        self.columns += [Key(*q) for q in k]

    def fold(
        self,
        pe: float,
        ov: float,
        dt: float,
        dl: float,
        ze: float,
        zr: float,
        z0: float,
        z1: float,
        up: bool = False,
        soft: float = 3.0,
    ) -> None:
        """S-fold. The upper layer ends at pe (folded edge), the cloth runs back underneath by ov degrees and turns
        again.
        dt/dl = height of upper and lower layer, ze/zr = hem at the edge / at the inner turn, z0..z1 = where the fold
        grows from nothing to full.
        up=True mirrors it: the layer that comes NEXT lies on top. The hem keeps falling while the cloth turns, that
        makes the round S of a drawn swag."""

        def g(z: F64) -> F64:
            return 1 - ss(z1, z0, z)

        sg = -1 if up else 1
        dm = (dt + dl) / 2
        ds = zr - ze
        hs = dt - dl

        def turn(p: float, q: float) -> Shape:
            return lambda z: pe + sg * lerp(q, p, g(z))

        def rise(d: float) -> Shape:
            return lambda z: lerp(dm, d, g(z))

        ks = [
            Key(turn(p, q), rise(d), ze + ds * h)
            for p, q, d, h in (
                (-soft, -3.6, dt, -0.16),
                (-0.32, -2.2, dt - 0.045 * hs, 0.02),
                (0, -1.1, dt - 0.26 * hs, 0.24),
                (-0.20 * ov, 0, dl + 0.55 * hs, 0.46),
                (-0.80 * ov, 1.1, dl + 0.40 * hs, 0.70),
                (-ov, 2.2, dl + 0.17 * hs, 0.86),
                (-ov + min(soft, ov * 0.42), 3.6, dl, 1.03),
            )
        ]
        i = len(self)
        self.columns += ks[::-1] if up else ks
        self.lw.update({i + n: g for n in range(7)})
        self.folds.append(Fold(edge=i + (4 if up else 2), inner=i + (1 if up else 5), up=up, z0=z0, z1=z1, pe=pe))

    def relax(self) -> None:
        """above the start of a fold the cloth lies flat: give the keys between two folds an even spacing there, so
        nothing runs backwards"""
        for n, a in enumerate(self.folds):
            b = self.folds[n + 1] if n + 1 < len(self.folds) else None
            i0 = max(a.edge, a.inner) + (3 if a.up else 2)
            i1 = len(self) if b is None else min(b.edge, b.inner) - (1 if b.up else 2)
            if i1 <= i0:
                continue
            hi = b.pe - 4.4 if b else float(spec(self.columns[-1].phi, np.array([0.3]))[0]) + 2.0
            for i in range(i0, i1):
                u = (i - i0 + 0.5) / (i1 - i0)
                k = self.columns[i]
                k.phi = _relaxed(k.phi, lerp(a.pe + 4.4, hi, u), a, b or a, ss(0.35, 1, u))

def _relaxed(phi: Spec, flat: float, a: Fold, b: Fold, t: float) -> Shape:
    """phi where the folds a and b are, `flat` where both have ended; t: how near b is"""

    def g(z: F64) -> F64:
        return lerp(1 - ss(a.z1, a.z0, z), 1 - ss(b.z1, b.z0, z), t)

    return lambda z: lerp(flat, spec(phi, z), g(z))

def _minus(phi: Spec) -> Shape:
    return lambda z: -spec(phi, z)

def mirror(ks: Keys) -> Keys:
    n = len(ks) - 1
    return Keys(
        columns=[replace(k, phi=_minus(k.phi)) for k in ks.columns[::-1]],
        folds=[replace(f, edge=n - f.edge, inner=n - f.inner, up=not f.up, pe=-f.pe) for f in ks.folds[::-1]],
        lw={n - i: g for i, g in ks.lw.items()},
    )

def over_side(sd: int = 1, j: float = 0.0) -> Keys:
    """white overskirt from the front edge round the hip: small fall at the ornament, big swag, second swag, end under
    the back panel"""
    e = [(1.15, 22), (1.10, 26), (1.07, 35), (1.045, 40.5), (0.94, 39.5), (0.80, 34.5), (0.72, 31.5), (0.60, 30.5)]

    def sh(o: float, m: float = 0.0) -> list[tuple[float, float]]:
        return [(z, min(p + o, 41.8 - m)) for z, p in e]

    ks = Keys()
    ks.add(
        (sh(0, 1.5), [(1.15, 0.013), (1.05, 0.0165), (0.92, 0.0215), (0.80, 0.029)], 0.655),
        (sh(1.4, 1.0), [(1.15, 0.017), (1.05, 0.0210), (0.92, 0.0265), (0.80, 0.0335)], 0.654),
        (sh(4.4, 0.5), [(1.15, 0.022), (1.05, 0.0285), (0.92, 0.0345), (0.80, 0.0365)], 0.648),
        (
            [(1.15, 37), (1.10, 38.5), (1.05, 42), (0.94, 42), (0.80, 39.5), (0.6, 38.5)],
            [(1.15, 0.030), (1.05, 0.0345), (0.92, 0.0375), (0.80, 0.0385)],
            0.640,
        ),
    )
    ks.fold(47, 7.5, 0.0465, 0.0300, 0.622, 0.584, 0.80, 0.655, soft=2.6)
    ks.add(
        (49.5 + j, 0.0345, 0.572),
        (56.5, 0.0300, 0.561),
        (65.5 - j, 0.0415, 0.550),
        (75, 0.0320, 0.541),
        (86 + j, 0.0430, 0.529),
        (97, 0.0410, 0.513),
    )
    ks.fold(115.5 - j, 14, 0.0555, 0.0290, 0.490, 0.416, 1.10, 0.72)
    ks.add(
        (110.5, 0.0300, 0.413),
        (116.5, 0.0385, 0.410),
        (123 + j, 0.0315, 0.405),
        (129.5, 0.0420, 0.400),
        (136, 0.0430, 0.395),
    )
    ks.fold(145.5 + j, 12, 0.0500, 0.0275, 0.387, 0.320, 0.92, 0.50)
    ks.add(
        (141.5, 0.0290, 0.316), (147, 0.0345, 0.310), (153, 0.0290, 0.302), (159, 0.0260, 0.296), (166, 0.0240, 0.291)
    )
    ks.relax()

    # the swags stand off at the hips
    def puff(phi: Spec) -> Shape:
        def f(z: F64) -> F64:
            a = spec(phi, z)
            return 0.0155 * np.exp(-(((z - 0.505) / 0.070) ** 2)) * ss(60, 92, a) * (1 - ss(126, 150, a))

        return f

    for k in ks.columns:
        k.e = puff(k.phi)
    return ks if sd > 0 else mirror(ks)

def over_back() -> Keys:
    # Both sides share the outer turn; only the central swag is asymmetric.
    wing = (
        (160, 0.0275, 0.284),
        (155, 0.0280, 0.280),
        (151.2, 0.0305, 0.274),
        (150.4, 0.0350, 0.269),
    )
    k = Keys()
    k.add(
        *wing,
        (152.4, 0.0385, 0.2655),
        (159.5, 0.0345, 0.260),
        (166.5, 0.0405, 0.256),
        (172.5, 0.0340, 0.253),
    )
    k.fold(178.6, 6.5, 0.0425, 0.0275, 0.2490, 0.2525, 1.0, 0.60, up=True)
    k.add(
        (188.5, 0.0355, 0.252),
        (195, 0.0415, 0.256),
        (201, 0.0345, 0.260),
        (207.2, 0.0385, 0.2655),
        *((360 - phi, d, hem) for phi, d, hem in reversed(wing)),
    )
    return k

class Pleat(NamedTuple):
    """The visible part of a pleat: its first and its last key; whether it lies on top of its neighbours there."""

    first: int
    last: int
    over_start: bool
    over_end: bool

def pleats(
    bounds: Sequence[float],
    types: str,
    hi: float,
    lo: float,
    zh: Callable[[float], float],
    ov: float = 3.6,
    bulge: float = 0.003,
    arc: float = 0.004,
    step: float = 0.0025,
    n: int = 5,
) -> tuple[Keys, list[int], list[Pleat]]:
    """knife pleats with crisp edges. bounds in degrees; types[k]='L' the pleat after the boundary lies on top, 'R'
    the pleat before it does. -> keys, quads between them, pleats"""
    ks = Keys()
    sub: list[int] = []
    faces: list[Pleat] = []

    def add(p: float, d: float, z: float, m: int) -> None:
        ks.add((p, d, z))
        sub.append(m)

    def turn(p: float, entering: bool) -> None:
        """Trace a knife fold in either direction, starting or ending at its buried lip."""
        side = 1 if entering else -1
        lip = p + side * ov
        section = (
            (lip, lo, step, 1),
            (lip + side * 0.25, lo + 0.0016, step, 1),
            (lip - side * 0.4, lo + 0.0032, step * 0.7, 2),
            (p + side * 0.35, hi * 0.62, 0.001, 1),
            (p, hi * 0.80, 0.0005, 1),
        )
        for angle, depth, dz, quads in (section if entering else reversed(section)):
            add(angle, depth, zh(p) + dz, quads)

    ns = len(bounds) - 1
    for k in range(ns):
        a, b = bounds[k], bounds[k + 1]
        hs = types[k] == "L"
        he = types[k + 1] == "R"
        w = b - a
        if hs and k > 0:  # inner turn of the previous pleat, return, top edge
            turn(a, entering=True)
            add(a + 0.3, hi * 0.96, zh(a), 1)
        u = np.linspace(0, 1, n + 1)
        u = u if k == 0 else u[1:] if hs else u
        i0 = len(ks) - (1 if hs and k > 0 else 0)
        for t in u:
            h = lerp(
                a=hi if hs else lo + 0.0012,
                b=hi if he else lo + 0.0012,
                t=t ** (1.5 if he and not hs else 1) if not hs else 1 - (1 - t) ** 1.5 if not he else t,
            ) + bulge * 4 * t * (1 - t)
            add(
                p=a + w * t * (1 if not he else 0.985),
                d=h,
                z=zh(a + w * t) - arc * 4 * t * (1 - t) + (step if (not he and t > 0.9) or (not hs and t < 0.1) else 0),
                m=1,
            )
        faces.append(Pleat(i0, len(ks) - 1, hs, he))
        if he and k < ns - 1:
            turn(b, entering=False)
    return ks, sub[:-1], faces

# the pleats of the front: their edges in degrees, and which side lies on top there (see pleats)
PLEATS: Final[tuple[float, ...]] = (-50, -41, -32.5, -21.6, -12.6, -0.9, 10.6, 20.0, 27.6, 37, 47)
ON_TOP: Final[str] = "LLLLLLRRRRR"

def front_sheet() -> tuple[Cloth, list[Pleat]]:
    def lift(z: F64) -> F64:
        return 0.0065 * ss(0.44, 0.27, z)

    def zh(p: float) -> float:
        return 0.236 + 0.030 * np.sin(rad(p)) ** 2 + 0.045 * (ss(33.0, 36.0, -p) + ss(41.0, 43.0, p))

    ks, sub, faces = pleats(
        bounds=PLEATS,
        types=ON_TOP,
        hi=0.0140,
        lo=0.0010,
        zh=zh,
    )
    for k in ks.columns:  # at the sides, under the black and the orange cloth, the pleats lie flat
        p, d = k.phi, k.d
        if isinstance(p, (float, int)) and isinstance(d, (float, int)) and abs(p) >= 33:
            k.d = lerp(d, 0.0022 + 0.16 * d, min(1, (abs(p) - 33) / 3))
        k.e = lift
    return Cloth(_CHART, ks, sub, rows=30, mode="lin", pack=1.1), faces

def _pleat_columns(k: int, full: float) -> Sequence[tuple[float, float, float]]:
    """columns of the face of pleat k from its left to its right: place 0..1, height 0..1, hem in millimetres"""
    hs, he = ON_TOP[k] == "L", ON_TOP[k + 1] == "R"
    if hs and he:
        return [
            (0.0, 0.66, 0),
            (0.05, 0.88, -1),
            (0.15, 1.03, -2),
            (0.29, 0.99, -1.4),
            (0.42, 0.74, -0.2),
            (0.54, 0.62, 0.2),
            (0.66, 0.72, -0.2),
            (0.78, 0.93, -1.4),
            (0.88, 1.0, -2),
            (0.955, 0.88, -1),
            (1.0, 0.66, 0),
        ]
    q = [
        (0.0, 0.64, 0),
        (0.05, 0.86, -1),
        (0.15, 1.03, -2.2),
        (0.30, 1.05 * full, -2.2),
        (0.48, 0.80 * full, -1.0),
        (0.66, 0.46 * full, 0.6),
        (0.82, 0.19, 2.2),
        (0.94, 0.08, 3.0),
    ]
    return q if hs else [(1 - a, b, c) for a, b, c in q[::-1]]

def front_form(faces: Sequence[skirt_paint.Face]) -> Cloth:
    """the pleats as they hang: every one with a round front fold, a crest beside it and a face that falls away into
    the deep shade under its neighbour. They are pressed flat at the waist and open towards the hem. `faces` are the
    places of the pleats in the painting: every face keeps its picture"""
    r = np.random.default_rng(12)
    n = len(PLEATS) - 1

    def zh(p: float) -> float:
        """towards the side panels the hem rises until it is hidden behind theirs"""
        return (
            0.236
            + 0.030 * math.sin(rad(p)) ** 2
            + (0.045 * ss(33.0, 36.0, -p) + 0.013 * ss(29.0, 38.5, p) + 0.032 * ss(40.5, 43.5, p))
        )

    crest = np.interp(PLEATS[:-1], [-30, -12, 11, 24], [0.0168, 0.0180, 0.0180, 0.0156]) * (
        1 + 0.13 * (r.random(n) * 2 - 1)
    )
    low = 0.0006 + 0.0010 * r.random(n + 1)
    drop = 0.0018 * (r.random(n) * 2 - 1)
    ov = 4.4 + 0.9 * r.random(n + 1)
    full = 0.92 + 0.16 * r.random(n)
    # columns as (phi, d, hem), their places in the painting, quads between them
    ks: list[tuple[float, float, float]] = []
    us: list[float] = []
    sub: list[int] = []

    def add(p: float, d: float, z: float, u: float, m: int) -> None:
        ks.append((p, d, z))
        us.append(u)
        sub.append(m)

    def turn(edge: int, h: float, entering: bool) -> None:
        """Mirror one rounded return, keeping the painted intervals in forward order."""
        p = PLEATS[edge]
        lo = low[edge]
        width = min(ov[edge], 0.55 * (PLEATS[edge + 1] - p))
        section = (
            (0.10, 0.05, 3.2 * 1e-3, 3),
            (0.72, 0.00, 3.6 * 1e-3, 2),
            (0.97, 0.10, 3.4 * 1e-3, 2),
            (0.80, 0.26, 3.0 * 1e-3, 2),
            (0.32, 0.38, 0.0018, 2),
        )
        marks = (0.08, 0.30, 0.46, 0.60, 0.80) if entering else (0.20, 0.40, 0.54, 0.70, 0.92)
        for j, t in enumerate(marks):
            i = j if entering else len(section) - 1 - j
            x, y, dz, m = section[i]
            # The first three inner keys rise out of sight under the side panels.
            z = zh(p) + dz
            if abs(p) > 33 and i < 3:
                z += 0.009
            u = lerp(faces[edge - 1].end, faces[edge].start, t)
            add(p + width * x if entering else p - width * x, lo + (h - lo) * y, z, u, m)

    for k, face in enumerate(faces):
        a, b = PLEATS[k], PLEATS[k + 1]
        w = b - a
        h = crest[k]
        if ON_TOP[k] == "L" and k > 0:  # the cloth turns under this pleat and comes back to its edge
            turn(k, h, entering=True)
        lo = low[k + 1 if ON_TOP[k] == "L" else k]
        for t, y, z in _pleat_columns(k, full[k]):
            p = a + w * t
            add(p, lo + (h - lo) * y, zh(p) + z * 1.35e-3 + drop[k], lerp(face.start, face.end, t), 3)
        if ON_TOP[k + 1] == "R" and k < n - 1:
            turn(k + 1, h, entering=False)
    c = Cloth(_CHART, Keys([_swaying(p, d, z) for p, d, z in ks]), sub[:-1], rows=44, mode="cr", pack=1.1)
    c.hem_arc = np.maximum.accumulate(np.interp(c.q, np.arange(len(us)), us) + 1e-7 * np.arange(len(c.q)))
    return c

def _swaying(p: float, d: float, hem: float) -> Key:
    """a column of the pleats that is not quite straight; under the side panels, from 33 degrees at her right and 36 at
    her left, the pleats lie flat"""
    flat = lerp(d, 0.0022 + 0.16 * d, min(1, max(0, abs(p) - (33 if p < 0 else 36)) / 3))

    def turn(z: F64) -> F64:
        return p + 0.55 * np.sin(6.0 * z + 0.055 * p) * ss(1.10, 0.85, z) * ss(0.24, 0.42, z)

    def depth(z: F64) -> F64:
        return flat * (0.86 + 0.20 * ss(0.75, 0.25, z))

    def lift(z: F64) -> F64:
        return 0.0065 * ss(0.44, 0.27, z)

    return Key(turn, depth, hem, lift)

# ---------------------------------------------------------------- from the cloth to the net
@final
@dataclass(frozen=True, slots=True)
class Woven:
    """The net of a cloth: points, quads, material of every quad (0 cloth, 1 lining), place on the cloth, angle and
    height on the body and ink of every point. The first `own` points are the cloth itself, the others are sewn on."""

    points: F64
    faces: Ints
    mat: Ints
    u: F64
    v: F64
    phi: F64
    z: F64
    ink: F64
    own: int
    sewn: skirt_net.Applique | None

    def weights(self) -> Weights:
        """weights of the ribs; what is sewn on moves exactly like the polygons it lies on"""
        w = rib_weights(self.phi[: self.own], self.z[: self.own])
        if s := self.sewn:
            w = np.concatenate([w, (w[s.idx] * s.shares[..., None]).sum(1).astype(np.float32)])
        return rib_list(w)

    def drawn(self) -> F64:
        """ink of a hanging end: full everywhere but on its embroidery"""
        return np.where(np.arange(len(self.points)) < self.own, 1.0, 0.0)

def _fold_ink(c: Cloth) -> F64:
    """Thin the line at the waist and fade the edge as each fold relaxes."""
    weights = np.clip(c.weights, 0, 1)
    weights = weights / weights.sum(1, keepdims=True)
    w = np.zeros_like(c.z)
    for k in range(c.nk):
        line = c.keys.lw.get(k)
        w += weights[:, k, None] * (np.clip(line(c.z), 0, 1)**.7 if line else 1.)
    t = np.linspace(0., 1., c.z.shape[1])[None]
    return np.clip(w * (.22 + .78 * ss(0., .75, t)), 0., 1.)

def weave(c: Cloth, u: F64, v: F64, raised: F64, th: float | F64, face: float | F64, sewing: Sewing) -> Woven:
    """Use the same material coordinates for geometry, line attenuation and appliqué."""
    sample = c.cell(u.ravel(), v.ravel())
    ps, phi, z = c.place(u.ravel(), v.ravel(), sample)
    base = ps.reshape((*u.shape, 3))
    ns = normals(base)
    top = base + ns * raised[..., None]
    g = _TURN.close(top, base, ns, u, v, th, face)
    at = (g.col, g.row)
    phi, z = phi.reshape(u.shape)[at], z.reshape(u.shape)[at]
    ink = sample.read(_fold_ink(c)).reshape(u.shape)[at]
    n = len(g.points)
    if (s := skirt_net.sewn(Patch(top, ns, u, v), sewing)) is None:
        return Woven(g.points, g.faces, g.mat, g.u, g.v, phi, z, ink, n, None)
    turn: F64 = phi[s.idx]  # across the back the angle jumps by a whole turn
    turn = turn[:, :1] + (turn - turn[:, :1] + math.pi) % (2 * math.pi) - math.pi
    return Woven(
        points=np.concatenate([g.points, s.points]),
        faces=np.concatenate([g.faces, s.faces + n]),
        mat=np.concatenate([g.mat, np.zeros(len(s.faces), int)]),
        u=np.concatenate([g.u, s.u]),
        v=np.concatenate([g.v, s.v]),
        phi=np.concatenate([phi, (turn * s.shares).sum(1)]),
        z=np.concatenate([z, (z[s.idx] * s.shares).sum(1)]),
        ink=np.concatenate([ink, np.zeros(len(s.points))]),  # no ink line round every petal
        own=n,
        sewn=s,
    )

def front_net(info: skirt_paint.FrontInfo, log: Sequence[Stitch]) -> tuple[Cloth, Woven]:
    """white front: rolled hem, a gold thread and two silk cords over it"""
    c = front_form(info.faces)
    low = [RIM, 0.0034, 0.0046, 0.0100, *cord_rows(0.0150, 0.0024), *cord_rows(0.0205, 0.0024), 0.0245, 0.036]
    u, v = _GAUGE.panel(c, .0105, 24, low, 24, (), 1.12)
    h = 0.0005 * (1 - ss(0.0030, 0.0046, v)) + cord(v, 0.0150, 0.0024, 0.0008) + cord(v, 0.0205, 0.0024, 0.0008)
    a, b = info.faces[1].start, info.faces[8].end

    def shown(e: Stitch) -> bool:
        """the vine scrolls of the pleats that show"""
        if isinstance(e, Disc) or e.motif != "damask":
            return False
        x = e.origin[0] + e.x if isinstance(e, Leaf) else np.mean(e.line[:, 0]) if isinstance(e, Stem) else e.at[0]
        return bool(a < x < b)

    return c, weave(c, u, v, h, th=0.0020, face=0.012, sewing=Sewing(log, shown, open_cloth(c), high=0.0009))

@dataclass(frozen=True, slots=True)
class Swag:
    """A long fold on a sheet: a crest along a path of (angle in degrees, height), each side with its own width, that
    rises and runs out along its way. amp in metres; w = half widths at its start and its end; lean: > 0 the side of the
    larger angle is the steeper one; grow, fade = how much of the path it takes."""

    path: Course
    amp: float
    w: tuple[float, float]
    lean: float = 0.3
    grow: float = 0.35
    fade: float = 0.45

    def crest(self) -> Field:
        """its height at (phi, z)"""
        way = smooth_path([(rad(a) * float(prof(z)[0]), z, 0.0) for a, z in self.path], 48)[:, :2]
        behind = max(abs(a) for a, _ in self.path) > 125  # at the back the angle runs on past 180 degrees
        sg = 1.0 if self.path[-1][0] >= 0 else -1.0

        def f(phi: F64, z: F64) -> F64:
            half = prof(z)[0]
            x = ((phi + math.pi) % (2 * math.pi) - math.pi) * half
            if behind:
                x = np.where(x * sg < 0, x + sg * 2 * math.pi * half, x)
            at = np.stack([x, z], -1)
            k = ((at[..., None, :] - way) ** 2).sum(-1).argmin(-1)
            t_all: F64 = np.gradient(way, axis=0)[k]
            d: F64 = at - way[k]
            ls = (t_all * t_all).sum(-1)
            t = np.clip((k + (d * t_all).sum(-1) / ls) / (len(way) - 1), 0, 1)
            q: F64 = (t_all[..., 0] * d[..., 1] - t_all[..., 1] * d[..., 0]) * sg / np.sqrt(ls) / lerp(*self.w, t)
            q = np.abs(q / (1 - self.lean * np.tanh(3 * q)))  # one side steep, the other long
            env = ss(0, self.grow, t)
            if self.fade > 0:
                env = env * (1 - ss(1 - self.fade, 1.0, t))
            return self.amp * env * (np.exp(-q * q) - 0.22 * np.exp(-(((q - 1.9) / 0.8) ** 2)))

        return f

def crests(swags: Sequence[Swag], guard: Field) -> Field:
    """all long folds of a sheet as one function (phi, z); guard(phi, z) = 0 where nothing may rise"""
    fs = [q.crest() for q in swags]

    def f(phi: F64, z: F64) -> F64:
        h = np.zeros(phi.shape)
        for g in fs:
            h = h + g(phi, z)
        return h * guard(phi, z)

    return f

def painted_folds(d: skirt_paint.Drape) -> Field:
    """the valleys and crests the painter shades between two folded edges, as height (u, v)"""

    def f(u: F64, v: F64) -> F64:
        h = np.zeros(np.shape(u))
        for swells, a, b in ((d.valleys, -0.0032, 0.27), (d.ridges, 0.0024, 0.36)):
            for u0, w, v1 in swells:
                h += a * np.exp(-(((u - u0) / (b * min(w, 0.075))) ** 2)) * (1 - ss(0.25 * v1, 1.15 * v1, v))
        return h

    return f

def side(edge: skirt_paint.Edge, off: Sequence[float]) -> tuple[Field, Border]:
    """distance of (u, v) from a side edge of a painted sheet, and the columns the gauge keeps along it"""
    x = np.linspace(0, 1.1, 111)
    y = np.array([edge.scale(t) for t in x])

    def f(v: F64) -> F64:
        return np.interp(v, x, y)

    return (lambda u, v: (u - edge.at) * edge.into * f(v)), Border(edge.at, edge.into, f, off)

def black_net(c: Cloth, info: skirt_paint.BlackInfo, log: Sequence[Stitch]) -> Woven:
    """black panels: gold lace along hem and front edge, inside it a second band that runs on as a fine line beside the
    front edge, above it a thread"""
    c.sag = painted_folds(info.drape)
    k = info.front
    edges = info.drape.edges
    from_front, front = side(edges[k], [RIM, *tape_rows(0.0, 0.0086), *cord_rows(0.0176, 0.0026), 0.0215])
    from_back, behind = side(edges[1 - k], [RIM, 0.0024, 0.0040])
    low = [RIM, *tape_rows(0, 0.0082), *tape_rows(0.0163, 0.0230), *cord_rows(0.0302, 0.0020), 0.034, 0.046, 0.064]
    u, v = _GAUGE.panel(c, .0115, 13, low, 26, [front, behind] if k == 0 else [behind, front], 1.05)
    o = from_front(u, v)
    h = np.maximum(tape(v, -0.01, 0.0082, 0.0007), tape(o, -0.01, 0.0086, 0.0007))
    h = np.maximum(h, tape(v, 0.0163, 0.0230, 0.0007) * ss(0.0150, 0.0166, o))
    h = np.maximum(h, cord(v, 0.0302, 0.0020, 0.0007) * ss(0.029, 0.031, o))
    h = np.maximum(h, cord(o, 0.0176, 0.0026, 0.0008) * ss(0.0163, 0.0200, v))
    h = np.maximum(h, 0.0004 * (1 - ss(0.0022, 0.0036, from_back(u, v))))

    def suns(e: Stitch) -> bool:
        return isinstance(e, (Disc, Leaf)) or e.motif == "sun"

    return weave(c, u, v, h, th=0.0020, face=0.014, sewing=Sewing(log, suns, open_cloth(c), high=0.0011))

# the long folds of the overskirt start in the gathers of the waist or at the hip ornament that pins the swag up; some
# reach the hem and wave it
SWAG: Final[tuple[Swag, ...]] = (
    Swag([(63, 1.10), (68, 0.92), (73, 0.74), (78, 0.525)], 0.0068, (0.008, 0.026), fade=0.0, lean=0.35, grow=0.20),
    Swag([(83, 1.10), (89, 0.92), (95, 0.72), (100, 0.485)], 0.0078, (0.009, 0.030), fade=0.0, lean=0.35, grow=0.20),
    Swag([(126, 1.10), (130, 0.88), (133, 0.64), (135, 0.395)], 0.0056, (0.007, 0.025), fade=0.0),
    Swag([(53, 0.735), (58, 0.650), (61, 0.565)], 0.0046, (0.005, 0.015), fade=0.0, grow=0.5),
)
SWAG_BACK: Final[tuple[Swag, ...]] = (
    Swag([(167, 1.10), (165, 0.80), (162.5, 0.50), (161, 0.255)], 0.0046, (0.006, 0.022), fade=0.0),
    Swag([(174, 1.10), (173, 0.85), (170.5, 0.55), (169.5, 0.245)], 0.0040, (0.006, 0.018), fade=0.0, lean=-0.3),
    Swag([(186, 1.10), (187, 0.90), (188.5, 0.72), (190, 0.55)], 0.0036, (0.006, 0.017), fade=0.6),
    Swag([(192, 1.10), (194, 0.80), (196.5, 0.50), (198, 0.250)], 0.0048, (0.006, 0.023), fade=0.0),
    Swag([(183.5, 0.70), (184, 0.45), (184.5, 0.245)], 0.0034, (0.008, 0.017), fade=0.0, grow=0.6),
    Swag([(203, 1.05), (205, 0.75), (206, 0.50)], 0.0030, (0.006, 0.015), fade=0.5),
)

def _off_front(phi: F64) -> F64:
    """degrees from the middle of the front, on both sides"""
    return np.abs(np.degrees((phi + math.pi) % (2 * math.pi) - math.pi))

def _back_swags() -> Field:
    # calmer where the orange ends of the bow lie on it
    f = crests(SWAG_BACK, lambda _p, z: 0.25 + 0.75 * (1 - ss(0.60, 0.70, z)))
    # below the ends of the tails it stands off a little more: the side parts end under it
    return lambda p, z: f(p, z) + 0.0035 * (1 - ss(0.40, 0.50, z))

def _side_swags(sd: int) -> Field:
    r = np.random.default_rng(4)
    here: list[Swag] = []
    for q in SWAG:
        turn, size = (0.0, 1.0) if sd > 0 else (r.normal(0, 1.6), r.uniform(0.82, 1.18))  # her right side is no mirror
        here.append(replace(q, path=[(sd * (g + turn), z) for g, z in q.path], amp=q.amp * size))
    f = crests(here, lambda p, _z: ss(47, 57, _off_front(p)))

    def g(p: F64, z: F64) -> F64:  # and over the black panel the inner turn of the big fold keeps its distance
        a = _off_front(p)
        return (
            f(p, z)
            + 0.0030 * np.exp(-(((a - 106) / 9) ** 2) - ((z - 0.41) / 0.05) ** 2)
            - 0.0030 * ss(147, 152, a) * (1 - ss(0.80, 1.00, z))
        )

    return g

# heights of the keys between the folds of the side parts, from the front edge backwards
CALM: Final[dict[int, float]] = {
    11: 0.0340,
    12: 0.0352,
    13: 0.0382,
    14: 0.0400,
    15: 0.0418,
    16: 0.0428,
    24: 0.0305,
    25: 0.0345,
    26: 0.0368,
    27: 0.0395,
    28: 0.0412,
}

def over_form(old: Cloth, sd: int) -> Cloth:
    """a side part as it hangs: smooth between its folds, so that only the long folds of `_side_swags` show. `old` is
    what the painter knows"""
    ks = Keys([*old.keys.columns], old.keys.folds, old.keys.lw)
    for i, d in CALM.items():
        k = i if sd > 0 else len(ks) - 1 - i
        ks.columns[k] = replace(ks.columns[k], d=d)
    c = Cloth(_CHART, ks, 4, rows=36)
    c.hem_arc, c.drops = old.hem_arc, old.drops
    return c

def over_net(old: Cloth, info: skirt_paint.OverInfo, sd: int, log: Sequence[Stitch]) -> tuple[Cloth, Woven]:
    """white overskirt: gold lace along the hem, over it a cord, a silk band and a fine line; the front edge is turned
    over a thin roll of its orange lining and carries the same lace. sd: 1 her left, -1 her right, 0 the back"""
    c = over_form(old, sd) if sd else old
    c.drape = _side_swags(sd) if sd else _back_swags()
    edges = [side(e, [RIM, 0.0030, 0.0040, *tape_rows(0.0046, 0.0084)[1:]]) for e in info.edges]
    low = [
        RIM,
        *tape_rows(0, 0.0082),
        *cord_rows(0.0148, 0.0020)[:3],
        *tape_rows(0.0170, 0.0199, by=0.0006)[1:3],
        0.0185,
        0.0195,
        0.0203,
        *cord_rows(0.0218, 0.0016)[1:],
        0.0245,
        0.034,
        0.050,
    ]
    u, v = _GAUGE.panel(c, .0115, 13, low, 40, [b for _, b in edges], 1.05)
    h = tape(v, -0.01, 0.0082, 0.0007) + cord(v, 0.0148, 0.0020, 0.0006)
    h = h + tape(v, 0.0170, 0.0199, 0.0006) + cord(v, 0.0218, 0.0016, 0.0006)
    for away, _ in edges:
        o = away(u, v)
        h = np.where(o < 0.0120, np.maximum(h * ss(0.0040, 0.0048, o), tape(o, 0.0046, 0.0084, 0.0007)), h)
    face = np.full(len(u), 0.030)
    for f in c.keys.folds:  # where a fold turns over it shows the lining
        a, b = sorted((f.edge, f.inner))
        q = np.interp(u[:, -1], c.hem_arc, c.q)
        face[(q >= a - 0.6) & (q <= b + 1.2)] = 0.40

    def vines(e: Stitch) -> bool:
        """leaves and stems of the vines; the small cords of the trims are part of the net already"""
        match e:
            case Disc():
                return False
            case Leaf():
                y = e.origin[1] + e.y
            case Stem():
                y = np.min(e.line[:, 1])
            case Bead():
                y = e.at[1]
        return bool(y > 0.0265)

    return c, weave(c, u, v, h, th=0.0021, face=face, sewing=Sewing(log, vines, open_cloth(c), high=0.0009))

def black_sheet(sd: int) -> Cloth:
    def zh(p: float) -> float:
        return 0.247 + 0.032 * np.sin(rad(p)) ** 2

    ks = Keys()

    def k(p: float, d: float) -> tuple[float, float, float]:
        return (p, d, zh(p))

    if sd > 0:
        a, b = (39, 0.0125), ((43.5, 0.0150), (51, 0.0140), (57, 0.0200), (63, 0.0245))
        f1, f2 = 70, 108
        fe = [(0.97, 46), (0.80, 42), (0.60, 39), (0.24, 39)]
    else:
        a, b = (32.4, 0.0160), ((36, 0.0180), (42, 0.0150), (47, 0.0190), (52.5, 0.0245))
        f1, f2 = 60, 100
        fe = [(1.10, 41.5), (0.97, 41.0), (0.86, 37.5), (0.77, 35), (0.68, 33.4), (0.24, 32.4)]
    ks.add((fe, a[1], zh(a[0])))
    for i, (p, d) in enumerate(b):
        ks.add(([(0.97, max(p, 48.5 + i * 1.2)), (0.80, max(p, 44 + i * 1.3)), (0.60, p)], d, zh(p)))
    ks.fold(f1, 6.5, 0.0260, 0.0110, zh(f1), zh(f1) + 0.004, 0.78, 0.42, soft=2.2)
    m = (f1 + f2) / 2
    ks.add(k(f1 + 5, 0.0135), k(m - 5, 0.0185), k(m + 4, 0.0150), k(f2 - 12, 0.0215), k(f2 - 7, 0.0250))
    ks.fold(f2, 6.5, 0.0260, 0.0110, zh(f2), zh(f2) + 0.004, 0.78, 0.42, soft=2.2)
    ks.add(k(f2 + 5, 0.0130), k(f2 + 13, 0.0185), k(f2 + 22, 0.0140), k(137, 0.0180), k(143, 0.0145))

    def lift(z: F64) -> F64:
        return 0.0045 * ss(0.46, 0.31, z)

    for q in ks.columns:
        q.e = lift
    return Cloth(_CHART, ks if sd > 0 else mirror(ks), 4, rows=28, top=1.09, pack=1.1)

def _orange_edge(o: float) -> list[tuple[float, float]]:
    """course of the front edge of the orange panel, o degrees inside it"""
    fe = [(1.10, 41.0), (0.97, 41.0), (0.86, 36.5), (0.77, 32), (0.70, 29.4), (0.60, 27.6), (0.24, 26.2)]
    return [(z, min(p + o, 43)) for z, p in fe]

def orange_sheet() -> Cloth:
    ks = Keys()
    ks.add(
        (_orange_edge(0), 0.0205, 0.232),
        (_orange_edge(1.2), 0.0225, 0.238),
        (_orange_edge(5), 0.0235, 0.256),
        (_orange_edge(9.2), 0.0220, 0.277),
        (_orange_edge(13.5), 0.0285, 0.300),
    )
    ks.fold(45.9, 5, 0.0325, 0.0225, 0.330, 0.300, 0.555, 0.350, soft=2.2)
    del ks.columns[-1]

    def flat(d: Spec) -> Shape:
        """flat where the overskirt covers it"""

        def f(z: F64) -> F64:
            v = spec(d, z)
            return lerp(np.minimum(v, 0.0225), v, 1 - ss(0.45, 0.565, z))

        return f

    def lift(z: F64) -> F64:
        return 0.0080 * ss(0.46, 0.28, z)

    for k in ks.columns:
        k.d = flat(k.d)
        k.e = lift
    return Cloth(_CHART, ks, 4, rows=28, top=1.09, pack=1.1)

def orange_form(old: Cloth, info: skirt_paint.OrangeInfo) -> Cloth:
    """the orange panel as it hangs: a long point in front, the hem rises to the side, and there the edge rolls round
    and comes back underneath. The roll runs straight up under the overskirt"""
    ks = Keys()
    ks.add(
        (_orange_edge(0), 0.0205, 0.232),
        (_orange_edge(1.2), 0.0218, 0.238),
        (_orange_edge(5), 0.0222, 0.2565),
        (_orange_edge(9.2), 0.0232, 0.2785),
    )
    n = len(ks)

    def rolled(a: float) -> Shape:
        return lambda z: 45.4 + 0.7 * ss(0.30, 0.60, z) + a

    ks.add(
        *(
            (rolled(a), d, h)
            for a, d, h in (
                (-5.9, 0.0262, 0.3010),
                (-2.6, 0.0296, 0.3185),
                (-0.9, 0.0304, 0.3268),
                (-0.1, 0.0290, 0.3305),
                (0.0, 0.0262, 0.3300),
                (-0.7, 0.0236, 0.3252),
                (-2.3, 0.0221, 0.3155),
                (-4.6, 0.0214, 0.3040),
                (-7.0, 0.0211, 0.2935),
            )
        )
    )

    def covered(d: Spec) -> Shape:
        """flat where the overskirt covers it, and lower where the front edge of the overskirt lies low"""

        def f(z: F64) -> F64:
            deep = 0.0205 - 0.0038 * ss(0.82, 0.93, z)
            above = spec(d, z)
            under_it = deep + (0.36 - 0.20 * ss(0.64, 0.76, z)) * (above - 0.0205)
            return lerp(under_it, above, 1 - ss(0.50, 0.62, z))

        return f

    def lift(z: F64) -> F64:
        return 0.0080 * ss(0.46, 0.28, z)

    ks.columns = [replace(k, d=covered(k.d), e=lift) for k in ks.columns]
    c = Cloth(_CHART, ks, 6, rows=34, top=1.09, pack=1.1)
    # the picture stays where it was: the front keys keep their place, the roll is measured from its edge
    edge = info.drape.folds[0].edge
    x = [0.0, *(c.arc_at(i) for i in range(1, n)), c.arc_at(n + 1), c.arc_at(n + 3.6), c.arc_at(c.nk - 1)]
    y = [
        0.0,
        *(old.arc_at(i) for i in range(1, n)),
        edge - (c.arc_at(n + 3.6) - c.arc_at(n + 1)),
        edge,
        float(old.hem_arc[-1]),
    ]
    c.hem_arc = np.interp(c.hem_arc, x, y)
    return c

def orange_net(old: Cloth, info: skirt_paint.OrangeInfo, log: Sequence[Stitch]) -> tuple[Cloth, Woven]:
    """gold lace round front edge and hem, a cream thread inside it"""
    c = orange_form(old, info)
    rows = [RIM, *tape_rows(0.0, 0.0088), *cord_rows(0.0160, 0.0018), 0.0200]
    from_front, front = side(info.drape.edges[0], rows)
    low = [RIM, *tape_rows(0, 0.0096), *cord_rows(0.0170, 0.0018), 0.0205, 0.030, 0.044]
    u, v = _GAUGE.panel(c, .0090, 11, low, 28, [front], 1.05, levels=(.01, .08, .2))

    def sag(u: F64, v: F64) -> F64:
        h = np.zeros(u.shape)
        for u0, v0, a, w in (
            (0.052, 0.34, 0.0030, 0.011),
            (0.083, 0.42, 0.0026, 0.013),
            (0.030, 0.26, -0.0020, 0.010),
        ):
            h = h + a * np.exp(-(((u - u0) / w) ** 2)) * (1 - ss(0.3 * v0, 1.2 * v0, v))
        return h

    c.sag = sag
    o = from_front(u, v)
    h = np.maximum(tape(v, -0.01, 0.0096, 0.0007), tape(o, -0.01, 0.0088, 0.0007))
    h = np.maximum(h, cord(v, 0.0170, 0.0018, 0.0006) * ss(0.0150, 0.0166, o))
    h = np.maximum(h, cord(o, 0.0160, 0.0018, 0.0006) * ss(0.0160, 0.0176, v))
    face = np.where(np.interp(u[:, -1], c.hem_arc, c.q) > c.nk - 7.5, 0.30, 0.014)

    def free(e: Stitch) -> bool:
        """a leaf that does not lie on the lace"""
        return isinstance(e, Leaf) and bool(min(e.at(0)[1], e.at(e.length)[1]) > 0.0180)

    roots = np.array([e.at(0) for e in log if isinstance(e, Leaf) and free(e)])

    def sun(e: Stitch) -> bool:
        if isinstance(e, Disc) or e.motif == "sun" or free(e):
            return True
        # the beads at the roots of the leaves
        return isinstance(e, Bead) and bool(np.linalg.norm(roots - e.at, axis=1).min() < 0.0045)

    return c, weave(c, u, v, h, th=0.0019, face=face, sewing=Sewing(log, sun, open_cloth(c), high=0.0010))

@dataclass(frozen=True, slots=True)
class End:
    """A hanging end: x of its folded and of its free edge, extra height e over the cloth below, its top and how far
    down it hangs."""

    fold: Course
    free: Course
    e: Course
    top: float
    foot: float

def tail_keys(
    end: End,
    h_e: float,
    h_f: float,
    h_u: float,
    g_u: float,
    d: float,
    wave: tuple[float, float, float, float, float],
    back: bool = False,
    top_u: float = 0.97,
) -> Keys:
    """hanging end with one diagonal fold. Seen from outside: front part between the folded edge and the free edge,
    its hem runs
    from h_e to h_f; the cloth turns under at the fold and comes back below, down to h_u at the fraction g_u of the
    width."""

    def mix(g: float) -> Shape:
        return lambda z: lerp(xphi(spec(end.fold, z), z, d, back), xphi(spec(end.free, z), z, d, back), g)

    def es(o: float) -> Shape:
        return lambda z: spec(end.e, z) + o

    def height_at(g: float) -> float:
        return lerp(h_e - 0.004, h_u, g / g_u)

    return Keys(
        columns=[
            *(Key(mix(g), d - 0.006, height_at(g), es(-0.0012), top_u) for g in (g_u, g_u * 0.66, g_u * 0.33)),
            Key(mix(0.045), d - 0.0050, height_at(0.045), es(-0.0010)),
            Key(mix(0.0), d - 0.0025, h_e, es(0)),
            Key(mix(0.035), d - 0.0003, lerp(h_e, h_f, 0.045), es(0)),
            *(Key(mix(g), d + w, lerp(h_e, h_f, g), es(0)) for g, w in zip((0.25, 0.45, 0.66, 0.86, 1.0), wave)),
        ],
        folds=[Fold(edge=4, inner=3, up=True, z0=1.1, z1=0.6)],
    )

SASH: Final[End] = End(
    fold=[
        (1.15, 0.0375),
        (1.133, 0.0370),
        (1.10, 0.0375),
        (1.05, 0.0395),
        (0.98, 0.0385),
        (0.91, 0.0367),
        (0.84, 0.0297),
        (0.77, 0.0245),
        (0.71, 0.0190),
        (0.60, 0.012),
    ],
    free=[
        (1.15, 0.0540),
        (1.133, 0.0590),
        (1.10, 0.0710),
        (1.05, 0.0860),
        (0.98, 0.099),
        (0.91, 0.114),
        (0.84, 0.133),
        (0.60, 0.165),
    ],
    e=[
        *(
            (z, over_waist(0.047, z, o, 0.0245))
            for z, o in (
                (1.15, 0.0078),
                (1.132, 0.0080),
                (1.112, 0.0094),
                (1.09, 0.0100),
                (1.075, 0.0100),
                (1.045, 0.0088),
            )
        ),
        (0.985, 0.0040),
        (0.60, 0.0035),
    ],
    top=1.146,
    foot=0.655,
)
TAIL: Final[End] = End(
    fold=[
        (1.16, 0.017),
        (1.146, 0.0225),
        (1.05, 0.061),
        (0.96, 0.0875),
        (0.875, 0.108),
        (0.787, 0.131),
        (0.70, 0.157),
        (0.63, 0.184),
        (0.577, 0.198),
        (0.516, 0.211),
        (0.45, 0.22),
    ],
    free=[
        (1.16, 0.006),
        (1.146, 0.0115),
        (1.05, 0.033),
        (0.96, 0.049),
        (0.875, 0.063),
        (0.787, 0.079),
        (0.70, 0.093),
        (0.63, 0.106),
        (0.577, 0.111),
        (0.45, 0.120),
    ],
    e=[(1.17, 0.0110), (1.12, 0.0105), (1.06, 0.0090), (0.45, 0.0085)],
    top=1.165,
    foot=0.470,
)
# the orange tail: top, and how far down it hangs
OTAIL: Final[tuple[float, float]] = (1.160, 0.690)
END_SUB: Final[tuple[int, ...]] = (3, 3, 3, 2, 2, 3, 3, 3, 3, 3)

def sash_sheet() -> Cloth:
    keys = tail_keys(
        end=SASH,
        h_e=0.711,
        h_f=0.835,
        h_u=0.651,
        g_u=0.86,
        d=0.0245,
        wave=(0.0022, -0.0008, 0.0026, 0.0, 0.0012),
    )
    return Cloth(_CHART, keys, END_SUB, rows=26, top=SASH.top, pack=1.15)

def tail_sheet(sd: int) -> Cloth:
    k = tail_keys(
        end=TAIL,
        h_e=0.516,
        h_f=0.577,
        h_u=0.466,
        g_u=0.56,
        d=0.0490,
        wave=(0.0018, -0.0006, 0.0020, 0.0002, 0.0),
        back=True,
        top_u=0.80,
    )
    if sd < 0:
        return Cloth(_CHART, mirror(k), END_SUB[::-1], rows=30, top=TAIL.top, pack=1.1)
    return Cloth(_CHART, k, END_SUB, rows=30, top=TAIL.top, pack=1.1)

def otail_sheet(sd: int) -> Cloth:
    e = [(1.17, 0.0080), (1.10, 0.0068), (1.05, 0.0048), (0.6, 0.0046)]

    def across(x: float) -> Shape:
        t = [
            (1.16, 0.010 + x * 0.10),
            (1.05, 0.0114 + (x - 0.0114) * 0.62),
            (0.90, 0.0100 + (x - 0.010) * 0.86),
            (0.80, x),
            (0.60, x),
        ]
        return lambda z: xphi(spec(t, z), z, 0.047, True)

    def es(o: float) -> Shape:
        return lambda z: spec(e, z) + o

    k = Keys(
        columns=[
            Key(across(x), d, h, es(o), t)
            for x, h, d, o, t in (
                (0.094, 0.696, 0.0425, -0.0022, 0.92),
                (0.076, 0.709, 0.0428, -0.0022, 0.92),
                (0.058, 0.7235, 0.0430, -0.0022, 0.92),
                (0.0455, 0.7345, 0.0436, -0.0018, 0.95),
                (0.0425, 0.7385, 0.0450, -0.0012, 1.0),
                (0.0475, 0.7440, 0.0458, -0.0008, 1.05),
                (0.062, 0.7555, 0.0460, -0.0006, 1.12),
                (0.0705, 0.7630, 0.0465, -0.0004, 1.16),
                (0.0725, 0.7665, 0.0480, 0, 1.16),
                (0.0695, 0.7705, 0.0498, 0, 1.16),
                (0.054, 0.7795, 0.0512, 0, 1.16),
                (0.034, 0.7910, 0.0498, 0, 1.16),
                (0.012, 0.8050, 0.0506, 0, 1.16),
            )
        ],
        folds=[Fold(edge=8, inner=4, up=True, z0=1.0, z1=0.8)],
    )
    return Cloth(_CHART, k if sd > 0 else mirror(k), 3, rows=22, top=OTAIL[0], pack=1.1)

# ================================================================ what the painter needs to know about a sheet
def _scale(c: Cloth, i: int, j: int, along: int) -> Scale:
    """width of the cloth between columns i and j at a height (measured on the column `along`), per metre of its hem"""
    across: F64 = c.grid[j] - c.grid[i]
    r = np.linalg.norm(across, axis=1) / abs(c.hem_arc[j] - c.hem_arc[i])
    v: F64 = c.drops[along]
    return lambda t: look(t, v[::-1], r[::-1])

def mid_scale(c: Cloth, q0: int, q1: int) -> Scale:
    """the same between two keys"""
    i, j = (int(np.argmin(abs(c.q - q))) for q in (q0, q1))
    return _scale(c, i, j, (i + j) // 2)

def drape(c: Cloth) -> skirt_paint.Drape:
    um = float(c.hem_arc[-1])
    folds = c.keys.folds
    ph = np.degrees(c.phi[:, -1])
    fs: list[skirt_paint.Fold] = []
    for f in folds:
        pe = ph[np.argmin(abs(c.q - f.edge))]
        i = int(np.argmin(abs(c.q - f.inner)))
        sg = -1 if f.up else 1
        j = i
        while 0 < j < len(ph) - 1 and (ph[j] - pe) * sg < 0:
            j += sg
        fs.append(skirt_paint.Fold(c.arc_at(f.edge), float(c.hem_arc[j]), min(0.95, (f.z0 - c.zh[i]) * 1.12)))
    fk = {q for f in folds for q in range(min(f.edge, f.inner) - 2, max(f.edge, f.inner) + 3)}
    dh = c.hem_depth
    val: list[skirt_paint.Swell] = []
    rid: list[skirt_paint.Swell] = []
    for i in range(1, c.nk - 1):
        if i in fk and i - 1 in fk and i + 1 in fk:
            continue
        w = (c.arc_at(i + 1) - c.arc_at(i - 1)) * 0.5
        if dh[i] < dh[i - 1] and dh[i] < dh[i + 1]:
            val.append(skirt_paint.Swell(c.arc_at(i), w, 0.52 + 0.12 * math.sin(i * 2.3)))
        if dh[i] > dh[i - 1] and dh[i] > dh[i + 1]:
            rid.append(skirt_paint.Swell(c.arc_at(i), w, 0.52 + 0.12 * math.cos(i * 1.9)))
    sp: list[tuple[float, float]] = []
    a = 0.0
    for f, q in zip(folds, fs):
        sp.append((a, q.low if f.up else q.edge))
        a = q.edge if f.up else q.low
    sp.append((a, um))
    edges = (skirt_paint.Edge(0.0, 1, _scale(c, 0, 2, 0)), skirt_paint.Edge(um, -1, _scale(c, -1, -3, -1)))
    return skirt_paint.Drape(um, fs, val, rid, sp, edges)

def u_at(c: Cloth, phi: float) -> float:
    """hem position of the top layer at angle phi (deg)"""
    p = np.degrees(c.phi[:, -1])
    d: F64 = c.d[:, -1]
    found: list[tuple[float, float]] = []
    for i in range(len(p) - 1):
        if (p[i] - phi) * (p[i + 1] - phi) <= 0 and p[i] != p[i + 1]:
            t = (phi - p[i]) / (p[i + 1] - p[i])
            found.append(
                (float(d[i] + (d[i + 1] - d[i]) * t), float(c.hem_arc[i] + (c.hem_arc[i + 1] - c.hem_arc[i]) * t))
            )
    return max(found, key=lambda q: q[0])[1]

def u_col(c: Cloth, phi: float, z: float) -> tuple[float, float]:
    """(hem coordinate, distance from the hem) of the outermost cloth column at angle phi (deg), height z"""
    p, d, _ = c.at(np.full((len(c.q), 1), z))
    near = np.argsort(abs(np.degrees(p[:, 0]) - phi))[:6]
    i = near[np.argmax(d[near, 0])]
    return float(c.hem_arc[i]), look(-z, -c.z[i], c.drops[i])

def rl(
    m: bpy.types.Material,
    img: str,
    metal: bool = True,
    gain: float | None = None,
    into: float | None = None,
    size: float | None = None,
) -> bpy.types.Material:
    """the relief picture that belongs to a painted cloth goes to the shader (costume_fx)"""
    from common import costume_fx

    return costume_fx.relief(m, img[:-4] + "_h.png", metal=metal, gain=gain, into=into, size=size)

type Info = (
    skirt_paint.FrontInfo
    | skirt_paint.OverInfo
    | skirt_paint.BlackInfo
    | skirt_paint.OrangeInfo
    | skirt_paint.SashInfo
    | skirt_paint.TailInfo
    | skirt_paint.BandInfo
    | skirt_boot.BootInfo
)
type Told = Info | skirt_paint.Drape | skirt_paint.EndInfo | float | str | Scale | Sequence[Told] | None

def told(x: Told) -> str:
    """everything a painter is told, as text that does not depend on the last digits of a number"""
    if x is None or isinstance(x, (str, int)):
        return repr(x)
    if isinstance(x, float):
        return repr(round(float(x), 4))
    if is_dataclass(x):
        return "(" + ", ".join(told(getattr(x, f.name)) for f in fields(x)) + ")"
    if callable(x):
        return told([x(t) for t in (0.0, 0.2, 0.5, 0.8)])
    return "[" + ", ".join(told(v) for v in x) + "]"

def tex(name: str, paint: Callable[[str], None], known: str = "", source: str = skirt_paint.__file__) -> str:
    """draw a texture once; redraw when the painter (its file is `source`) or what it knows of the panel changes"""
    sig = hashlib.md5((stitch.sources(source, stitch.__file__) + known).encode()).hexdigest()[:10]
    p = f"{TEX}/{name}_{sig}.png"  # the name carries the version: a model that is already in use keeps its own pictures
    if not os.path.exists(p):
        os.makedirs(TEX, exist_ok=True)
        paint(p)
    return p

@final
@dataclass(frozen=True, slots=True)
class Dress[T: Info]:
    """A sheet of cloth, its painter and what that is told."""

    cloth: Cloth
    info: T
    paint: skirt_net.Painter[T]

    def picture(self, name: str) -> str:
        return tex(name, lambda p: self.paint(self.info, p, skirt_paint.Panel), told(self.info))

    def stitches(self) -> list[Stitch]:
        return skirt_net.embroidery(self.paint, self.info)

type Big = (
    Dress[skirt_paint.FrontInfo]
    | Dress[skirt_paint.OverInfo]
    | Dress[skirt_paint.BlackInfo]
    | Dress[skirt_paint.OrangeInfo]
)

@dataclass(frozen=True, slots=True)
class SmallSheets:
    """The hanging ends; of the tails only her left ones."""

    sash: Dress[skirt_paint.SashInfo]
    tail: Dress[skirt_paint.TailInfo]
    otail: Dress[skirt_paint.SashInfo]

    def pictures(self) -> dict[str, str]:
        return {
            "sash": self.sash.picture("sash"),
            "tail": self.tail.picture("tail"),
            "otail": self.otail.picture("otail"),
        }

def sheets() -> dict[str, Big]:
    """all big sheets with what their painters have to know"""
    s_all: dict[str, Big] = {}
    c, faces = front_sheet()
    s_all["front"] = Dress(
        cloth=c,
        info=skirt_paint.FrontInfo(
            umax=float(c.hem_arc[-1]),
            faces=[skirt_paint.Face(c.arc_at(a), c.arc_at(b), hs, he) for a, b, hs, he in faces],
        ),
        paint=skirt_paint.tex_front,
    )
    for sd, n, seed in ((1, "L", 1), (-1, "R", 2)):
        c = Cloth(_CHART, over_side(sd, 0.0 if sd > 0 else 1.2), 4, rows=36)
        d = drape(c)
        last = len(d.spans) - 1 if sd > 0 else 0
        s_all["over" + n] = Dress(
            cloth=c,
            info=skirt_paint.OverInfo(
                drape=d,
                spans=[skirt_paint.Span(a, b, "mid" if i == last else "vine") for i, (a, b) in enumerate(d.spans)],
                seed=seed,
                edges=[d.edges[0 if sd > 0 else 1]],
                gather=(u_col(c, sd * 46.5, 0.80), sd),
            ),
            paint=skirt_paint.tex_over,
        )
        c = black_sheet(sd)
        s_all["black" + n] = Dress(
            cloth=c,
            info=skirt_paint.BlackInfo(
                drape=drape(c),
                front=0 if sd > 0 else 1,
                flowers=[
                    skirt_paint.Flower(u_at(c, sd * q), 0.082, r)
                    for q, r in (
                        ((87, 0.028), (125, 0.025), (57, 0.0245))
                        if sd > 0
                        else ((47, 0.029), (82, 0.0265), (122, 0.0255))
                    )
                ],
                seed=seed,
            ),
            paint=skirt_paint.tex_black,
        )
    c = Cloth(_CHART, over_back(), 4, rows=36)
    d = drape(c)
    s_all["overB"] = Dress(
        cloth=c,
        info=skirt_paint.OverInfo(
            drape=d,
            spans=[
                skirt_paint.Span(a + (0.05 if i == 0 else 0), b - (0.05 if i == 1 else 0), "tall")
                for i, (a, b) in enumerate(d.spans)
            ],
            seed=3,
        ),
        paint=skirt_paint.tex_over,
    )
    c = orange_sheet()
    s_all["orange"] = Dress(
        cloth=c,
        info=skirt_paint.OrangeInfo(drape(c), slope=c.slope(0, 4), flower=(0.047, 0.060)),
        paint=skirt_paint.tex_orange,
    )
    return s_all

def small_sheets() -> SmallSheets:
    def end(c: Cloth, height: float) -> skirt_paint.EndInfo:
        f = c.keys.folds[0]
        return skirt_paint.EndInfo(
            umax=float(c.hem_arc[-1]),
            height=height,
            edge=c.arc_at(f.edge),
            scale=mid_scale(c, f.edge, f.edge + (4 if f.up else -4)),
            slope=c.slope(f.edge + 1, f.edge + 5),
            slope_low=c.slope(0, f.inner - 1),
        )

    c = sash_sheet()
    sash = Dress(
        cloth=c,
        info=skirt_paint.SashInfo(
            end=end(c, 0.56),
            streaks=[
                skirt_paint.Streak(0.20, 0.10, 0.42),
                skirt_paint.Streak(0.55, 0.14, 0.30),
                skirt_paint.Streak(0.80, 0.09, 0.45),
                skirt_paint.Streak(0.38, 0.05, 0.55),
                skirt_paint.Streak(0.93, 0.07, 0.2),
            ],
            twigs=3,
            seed=1,
        ),
        paint=skirt_paint.tex_sash,
    )
    c = tail_sheet(1)
    e = end(c, 0.76)
    tail = Dress(
        cloth=c,
        info=skirt_paint.TailInfo(e, skirt_paint.Flower(lerp(e.edge, e.umax, 0.50), 0.066, 0.0225), seed=1),
        paint=skirt_paint.tex_tail,
    )
    c = otail_sheet(1)
    e = end(c, 0.50)
    otail = Dress(
        cloth=c,
        info=skirt_paint.SashInfo(
            end=e,
            streaks=[skirt_paint.Streak(0.25, 0.12, 0.2), skirt_paint.Streak(0.62, 0.16, 0.1)],
            twigs=2,
            seed=2,
            sides=[e.umax],
            size=0.9,
        ),
        paint=skirt_paint.tex_sash,
    )
    return SmallSheets(sash, tail, otail)

# ---------------------------------------------------------------- the nets of the hanging ends
@dataclass(frozen=True, slots=True)
class Trims:
    """What is sewn on a hanging end that is folded once, and its long folds.

    lace: width of the gold lace along its hem; threads: above it (height, width, up to which u); cords: along its outer
    edge below, along the fold and along the free edge (distance, width, height); soft: length folds (place 0..1 between
    the fold and the free edge, height of the crest, width)."""

    lace: float
    threads: Sequence[tuple[float, float, float]]
    cords: tuple[Sequence[tuple[float, float, float]], ...]
    soft: Sequence[tuple[float, float, float]]

def end_net(c: Cloth, end: skirt_paint.EndInfo, trims: Trims, log: Sequence[Stitch]) -> Woven:
    """net of a hanging end that is folded once"""
    um, ue = end.umax, end.edge

    def sag(u: F64, v: F64) -> F64:  # soft length folds, and the free edge rolls up a little
        x = (u - ue) / (um - ue)
        h = np.zeros(np.shape(v))
        for x0, a, w in trims.soft:
            h = h + a * np.exp(-(((x - x0) / w) ** 2))
        return h * ss(-0.02, 0.10, x) + 0.0010 * np.exp(-(((um - u) / 0.0055) ** 2))

    def scale(v: F64) -> F64:
        return np.array([end.scale(x) for x in v])

    c.sag = sag
    places = ((0.0, 1), (ue, 1), (um, -1))
    lines: list[Border] = []
    for (at, into), cords in zip(places, trims.cords, strict=True):
        off = [0.0 if at == ue else RIM]
        for x, w, _high in cords:
            off += cord_rows(x, w)
        lines.append(Border(at, into, scale, [*off, off[-1] + 0.0022]))
    low = [RIM, *tape_rows(0, trims.lace)]
    for y, w, _far in trims.threads:
        low += cord_rows(y, w)
    low += [low[-1] + 0.003, low[-1] + 0.012, low[-1] + 0.028]
    u, v = _GAUGE.panel(c, .0075, 13, low, 30, lines, 1.05, levels=(.02, .15, .30), split=True)
    h = tape(v, -0.01, trims.lace, 0.0006)
    for y, w, far in trims.threads:
        h = np.maximum(h, cord(v, y, w, 0.0007) * (1 - ss(far - 0.004, far, u)))
    heights = np.linspace(0, 1, 51)
    wide = np.interp(v, heights, scale(heights))
    for (at, into), cords in zip(places, trims.cords, strict=True):
        o: F64 = (u - at) * into * wide
        for x, w, high in cords:
            h = np.maximum(h, np.where(o > -0.0005, cord(o, x, w, high), 0))
    # the part that is folded under shows its inner side: there the trims stand on that side
    below = 1 - ss(ue - 0.006, ue - 0.001, u)

    def shown(e: Stitch) -> bool:
        """not the lines along hem and edge"""
        match e:
            case Leaf() | Disc():
                return bool(e.origin[0] + e.x > ue + 0.004)
            case Bead():
                return bool(e.at[0] > ue + 0.004 and e.at[1] > 0.0155)
            case Stem():
                small = np.ptp(e.line, axis=0).max() < 0.08 and e.line[:, 1].min() > 0.0185
                return bool(np.min(e.line[:, 0]) > ue + 0.004 and (e.motif or small))

    sewing = Sewing(log, shown, open_cloth(c, (ue + um) / 2), high=0.0010)
    return weave(c, u, v, h * (1 - below), th=0.0018 + h * below, face=9.0, sewing=sewing)

def sash_net(c: Cloth, info: skirt_paint.SashInfo, log: Sequence[Stitch]) -> Woven:
    trims = Trims(
        lace=0.0088,
        threads=[(0.0136, 0.0018, 9.0), (0.0190, 0.0014, info.end.edge * 0.9)],
        cords=((), (), ()),
        soft=[(0.20, -0.0008, 0.09), (0.36, 0.0018, 0.12), (0.55, -0.0008, 0.08), (0.70, 0.0016, 0.11)],
    )
    return end_net(c, info.end, trims, log)

def tail_net(c: Cloth, info: skirt_paint.TailInfo, log: Sequence[Stitch]) -> Woven:
    cords = [(0.0049, 0.0040, 0.0008)]
    trims = Trims(
        lace=0.0082,
        threads=[(0.0165, 0.0032, 9.0)],
        cords=(cords, cords, cords),
        soft=[(0.22, -0.0010, 0.08), (0.36, 0.0018, 0.11), (0.52, -0.0008, 0.09), (0.68, 0.0015, 0.12)],
    )
    return end_net(c, info.end, trims, log)

def otail_net(c: Cloth, info: skirt_paint.SashInfo, log: Sequence[Stitch]) -> Woven:
    trims = Trims(
        lace=0.0088,
        threads=[(0.0136, 0.0018, 9.0), (0.0190, 0.0014, info.end.edge * 0.9)],
        cords=((), (), [(0.0031, 0.0018, 0.0006)]),
        soft=[(0.25, -0.0008, 0.09), (0.42, 0.0015, 0.13), (0.64, -0.0008, 0.10), (0.80, 0.0012, 0.10)],
    )
    return end_net(c, info.end, trims, log)

# ================================================================ gathered underskirt
SEAM: Final[float] = .092


@dataclass(frozen=True, slots=True)
class _Gathered:
    waves: int
    divisions: int
    seed: int
    spacing: float
    amplitude: float
    variation: float
    bias: float
    stagger: float
    root: float
    low: float
    high: float
    release: float
    rows: F64


_PETTI = _Gathered(32, 16, 8, .40, .0165, .36, .22, .0045, 46., 60., 86., .85,
                   np.r_[np.linspace(0., .92, 12), .937, .945, .953, .960, .968, .9965])
_LIP = _Gathered(54, 22, 5, .20, .0190, .20, .20, .0016, 24., 71., 96., .75,
                 np.r_[0., .035, .08, .14, np.linspace(.21, .90, 11), .945, .958, .975, .989])


def _flounce(pattern: _Gathered, cap: Field | None = None) -> tuple[F64, F64, F64, F64, F64, F64]:
    """The underlayer averages normals across a duplicate selvage. The free lip
    uses cyclic differences and dissipates three finer gathers per main fold."""
    n, m = pattern.waves, pattern.divisions
    rng = np.random.default_rng(pattern.seed)
    step, height, skew, stagger = rng.random((4, n)) * 2 - 1
    w = 1 + pattern.spacing * step
    edges = np.r_[0., np.cumsum(w)] / w.sum() * 2 * math.pi
    peaks = pattern.low + (pattern.high - pattern.low) * rng.permutation((np.arange(n) + .5) / n)
    joined = cap is None
    run = Gathers(edges, m, peaks, root=pattern.root, power=pattern.release,
                  shear=.8 * (pattern.bias * skew), endpoint=joined, continuous=not joined)
    high = run.smooth(pattern.amplitude * (1 + pattern.variation * height))
    ds = run.smooth(pattern.stagger * stagger)
    if cap is None:
        def section(q: float, ph: F64, y: F64) -> tuple[F64, F64]:
            hem = zhem(ph)
            z = lerp(hem + 0.435, hem + 0.052 - 0.008 * y + 0.008 * 0.55 + ds, q)
            d: F64 = lerp(-0.012, -0.034, q) + high * (0.25 + 0.75 * q**1.1) * y
            return z, d
    else:
        x_ = run.grain
        # fine gathers: their phase and depth wander, their ends lie at different heights
        ph3 = 2 * np.pi * (3 * x_ + 0.45 * np.sin(2 * np.pi * x_ / n * 7) + 0.30 * np.sin(2 * np.pi * x_ / n * 17 + 1))
        fine = 0.62 * (1 - np.abs(np.sin(ph3 / 2))) ** 0.8 - 0.31
        fine_a = 0.0030 * (1 + 0.35 * np.sin(2 * np.pi * x_ / n * 23 + 2))
        end = 0.46 + 0.14 * np.sin(2 * np.pi * x_ / n * 31) + 0.10 * np.sin(2 * np.pi * x_ / n * 11 + 3)

        def section(v: float, ph: F64, y: F64) -> tuple[F64, F64]:
            hem = zhem(ph)
            z = lerp(hem + SEAM, hem - 0.009 * y + 0.0045 + ds, v)
            d: F64 = lerp(0.0015, 0.004, v) + high * (0.10 + 0.90 * ss(0.02, 0.95, v)) * y
            # Soft ceiling in physical relief, then the finer sewn gathers.
            limit = cap(ph, z)
            low = np.minimum(d, limit)
            s = .0012
            d = low - s * np.log(np.exp(-(d - low) / s) + np.exp(-(limit - low) / s))
            d += fine_a * fine * (1 - ss(0., 1., v / end)) * ss(-.02, .05, v)
            return z, d

    fabric = run.loft(pattern.rows, section, lambda ph, z, d: body(ph, z, d)[0])
    grid = fabric.points.transpose(1, 0, 2).copy()
    ns = normals(grid, ring=not joined)
    if joined:
        seam = ns[0] + ns[-1]
        ns[0] = seam / np.linalg.norm(seam, axis=1, keepdims=True)
    length = n * m
    across = np.repeat(run.grain[:length, None], len(pattern.rows), 1)
    up = np.tile(1 - pattern.rows, (length, 1))
    return grid[:length], ns[:length], across, up, fabric.angle.T[:length], fabric.height.T[:length]

def merged(parts: Iterable[tuple[str, Ints, F64]]) -> Weights:
    """weights with one entry for every bone"""
    ws: dict[str, tuple[list[Ints], list[F64]]] = {}
    for b, i, w in parts:
        idx, share = ws.setdefault(b, ([], []))
        idx.append(i)
        share.append(w)
    return [(b, np.concatenate(i), np.concatenate(w)) for b, (i, w) in ws.items()]

def _normal(vs: F64, f: Sequence[int]) -> F64:
    """direction a face looks to, by its first, second and fourth corner"""
    a: F64 = vs[f[0]]
    b: F64 = vs[f[1]]
    d: F64 = vs[f[3]]
    return np.cross(b - a, d - a)

def _turned(fs: Faces) -> Faces:
    return [f[::-1] for f in fs]

def shifted(fs: Faces, n: int) -> Faces:
    return [tuple(i + n for i in f) for f in fs]

def petticoat(ctx: Ctx, um: bpy.types.Material, v0: F64, f0: Faces, u0: F64, ph0: F64, zz0: F64) -> None:
    """the underskirt and, inside it, what one sees when the hem flies up: a gathered tier of muslin with an edge of
    openwork, closed above the knees by a ceiling of the same cloth"""
    from common import toon

    im = tex("petti", skirt_paint.tex_petti)
    pm = toon.toon("sk_under_petti", "ivory", image=im, mult=(0.60, 0.475, 0.445), rim_depth=0.55, tones=toon.CLOTH)
    pm = rl(pm, im)
    n = _PETTI.waves
    p, ns, u, up, ph, zz = _flounce(_PETTI)
    v = up * 0.40
    lace = cord(v, 0.0210, 0.0026, 0.0007) + 0.0005 * (1 - ss(0.0010, 0.0030, v))  # cord over the openwork edge
    net = _TURN.close(p + ns * lace[..., None], p, ns, u, v, 0.0014, 9.0, ring=True)
    m = len(p)
    x0, y0, z0 = p[:, 0, 0], p[:, 0, 1], p[:, 0, 2]
    ym, zm = float(y0.mean()), float(z0.mean()) - 0.045
    q = np.array([1.0, 0.72, 0.44, 0.18, 0.02])
    v2 = np.concatenate([np.stack([lerp(0.0, x0, a), lerp(ym, y0, a), lerp(zm, z0, a**1.6)], 1) for a in q])
    f2 = np.array(_rings(len(q), m))
    if _normal(v2, f2[5])[2] >= 0:
        f2 = f2[:, ::-1]
    x: F64 = np.tile(u[:, 0] / 8.0, len(q))[f2]
    x = x + np.where(x < x.max(1, keepdims=True) - n / 16.0, n / 8.0, 0.0)
    y: F64 = (np.repeat(1 - 0.45 * (1 - q), m) * 0.90)[f2]
    g = np.repeat(ss(1.0, 0.50, q), m)  # it hangs from the ribs and is carried by the thighs
    n0, n1 = len(v0), len(net.points)
    at = (net.col, net.row)
    wr = rib_list(rib_weights(np.tile(ph[:, 0], len(q)), np.tile(zz[:, 0], len(q))))
    i2 = np.arange(len(v2)) + n0 + n1
    wl = ss(-0.05, 0.05, v2[:, 0])
    ws = merged(
        [
            *rib_list(rib_weights(np.r_[ph0, ph[at]], np.r_[zz0, zz[at]])),
            *((b, i + n0 + n1, w * (1 - g[i])) for b, i, w in wr),
            ("thigh.L", i2, g * wl),
            ("thigh.R", i2, g * (1 - wl)),
        ]
    )
    _ = ctx.mesh(
        name="sk_under",
        v=np.concatenate([v0, net.points, v2]),
        fs=np.concatenate([np.array(f0), net.faces + n0, f2 + n0 + n1]),
        mats=[um, pm],
        weights=ws,
        uv=np.concatenate([u0, net.loops(n, (8.0, 0.40)), np.stack([x.ravel(), y.ravel()], 1)]),
        outline=0,
        normals="keep",
        mat_idx=[0] * len(f0) + [1] * (len(net.faces) + len(f2)),
        fine=0,
    )

def _rings(rows: int, k: int, first: int = 0) -> Faces:
    """quads between rings of k points that follow each other; first: number of the first point"""
    return [
        (first + i * k + j, first + i * k + (j + 1) % k, first + (i + 1) * k + (j + 1) % k, first + (i + 1) * k + j)
        for i in range(rows - 1)
        for j in range(k)
    ]

def drawers(ctx: Ctx, um: bpy.types.Material, n: str, sd: int) -> None:
    """long drawers of the same muslin, gathered into a stitched band under the knee; a small ruffle falls over the
    calf"""
    low = [0.475, 0.455, 0.440, 0.430, 0.423, 0.418, 0.4148, 0.4135, 0.4085, 0.4030, 0.4012, 0.3985]
    z = np.concatenate([np.linspace(0.80, 0.50, 11), low])
    lg = np.interp(z, [0.39, 0.46, 0.52, 0.60, 0.75, 0.95], [0.0500, 0.0500, 0.0475, 0.054, 0.070, 0.084])
    # close to the thigh: on her knees they would come through the front sheet that is drawn tight over them (S17)
    ea = np.interp(
        z,
        [0.3985, 0.4030, 0.4135, 0.418, 0.430, 0.45, 0.52, 0.60, 0.68, 0.80],
        [0.0034, 0.0040, 0.0040, 0.0034, 0.0085, 0.0100, 0.0095, 0.0040, 0.0010, 0.0010],
    )
    cx = np.interp(z, [0.095, 0.34, 0.52, 0.95], [0.0455, 0.0460, 0.056, 0.064])
    cy = np.interp(z, [0.30, 0.34, 0.42, 0.52, 0.95], [0.0445, 0.0430, 0.0290, 0.0070, 0.004])
    k = 88
    a = np.arange(k) * 2 * np.pi / k
    fo = np.interp(z, [0.4135, 0.430, 0.47, 0.60, 0.80], [0.0, 0.0022, 0.0030, 0.0016, 0.0])
    leg: list[F64] = []
    for h, r, e, f, x, y in zip(z, lg, ea, fo, cx, cy):
        q = r + e + f * np.sin(11 * a + 3 * h * 20) + f * 0.6 * np.sin(7 * a + 1.0 + h * 9)
        leg.append(np.stack([x + q * np.cos(a), y + q * np.sin(a), np.full(k, h)], 1))
    fs = _rings(len(z), k)
    us = np.stack(
        [np.tile(np.arange(k) / k * 2.6, len(z)), np.repeat(np.interp(z, [0.3985, 0.80], [0.55, 0.98]), k)], 1
    )
    # ruffle: twelve gathers
    f = 12
    m = f * 12
    t = np.concatenate([np.linspace(0, 0.9, 7), [0.97, 1.0]])
    b = np.arange(m) * 2 * np.pi / m
    w = 0.5 + 0.5 * np.cos(b * f + 0.6 * np.sin(b * 3))
    n0 = len(z) * k
    rs: list[F64] = []
    for q in t:
        h: float = 0.4010 - 0.036 * q
        r = 0.0535 + 0.0025 * np.sin(q * np.pi) + (0.0045 + 0.0095 * q) * q**0.6 + 0.0085 * q**0.8 * (w - 0.35)
        x = np.interp(h, [0.095, 0.34, 0.52], [0.0455, 0.0460, 0.056]) + r * np.cos(b)
        y = np.interp(h, [0.34, 0.42], [0.0430, 0.0290]) + r * np.sin(b)
        rs.append(np.stack([x, y, h - 0.004 * w * q], 1))
    frs = _rings(len(t), m, n0)
    ur = np.stack([np.tile(np.arange(m) / m * 3.0, len(t)), np.repeat(1 - t, m)], 1)
    vs = np.concatenate([*leg, *rs])
    # the two legs do not run through each other
    apart = 0.0012 + 0.003 * np.log1p(np.exp((vs[:, 0] - 0.0012) / 0.003))
    vs[:, 0] = lerp(apart, vs[:, 0], ss(0.52, 0.66, vs[:, 2]))
    loop: list[F64] = []
    for faces, uv, first, per in ((fs, us, 0, 2.6), (frs, ur, n0, 3.0)):
        for face in faces:
            u: F64 = uv[np.array(face) - first].copy()
            u[:, 0] += np.where(u[:, 0] < u[:, 0].max() - per / 2, per, 0.0)
            loop.append(u)  # the last quad closes the ring
    import bpy

    fr = bl.find(bpy.data.materials, "top_frill") or um
    i_ = np.arange(len(vs))
    zv = vs[:, 2]
    th = ss(0.44, 0.60, zv)
    h_ = ss(0.86, 0.97, zv)
    fa = [*fs, *frs]
    f0 = fa[2 * k]
    inwards = _normal(vs, f0) @ (vs[f0[0]] - np.array([cx[2], cy[2], vs[f0[0]][2]])) < 0
    if bool(inwards) != (sd < 0):  # mirrored it turns once more
        fa = _turned(fa)
        loop = [q[::-1] for q in loop]
    _ = ctx.mesh(
        name="sk_drawers" + n,
        v=vs * np.array([sd, 1, 1]),
        fs=fa,
        mats=[um, fr],
        weights=[("shin." + n, i_, 1 - th), ("thigh." + n, i_, th * (1 - h_)), ("hips", i_, th * h_)],
        uv=np.concatenate(loop),
        outline=0.0016,
        line="#5A3630",
        normals="keep",
        mat_idx=[0] * len(fs) + [1] * len(frs),
        fine=0,
    )

# ================================================================ small parts
def _lids(rows: int, k: int) -> Faces:
    """the two ends of a tube of `rows` rings"""
    return [tuple(range(k))[::-1], tuple((rows - 1) * k + i for i in range(k))]

@final
class Parts:
    """collects small closed pieces into one mesh"""

    def __init__(self) -> None:
        self.verts: list[F64] = []
        self.faces: Faces = []
        self.uvs: list[F64] = []
        self.mats: list[int] = []
        self.weights: Weights = []
        self.taper: list[F64] = []
        self.shade: list[F64] = []
        self.n: int = 0

    def add(
        self,
        vs: F64,
        fs: Faces | Ints,
        w: str | Blend | Weights,
        uv: F64 | None = None,
        mat: int | list[int] = 0,
        line: float = 1.0,
        dk: float | F64 = 0.0,
    ) -> None:
        """w: the bone, the blend or the weights per point that carry the piece; mat: one for all or one per face"""
        n = len(vs)
        self.shade.append(np.broadcast_to(np.asarray(dk, float), (n,)))
        self.verts.append(vs)
        self.faces += [tuple(int(i) + self.n for i in f) for f in fs]
        self.uvs.append(np.zeros((n, 2)) if uv is None else uv)
        self.mats += [mat] * len(fs) if isinstance(mat, int) else mat
        self.taper.append(np.full(n, line))
        for b in [(w, 1.0)] if isinstance(w, str) else w:
            if len(b) == 2:
                self.weights.append((b[0], np.arange(n) + self.n, np.full(n, b[1])))
            else:
                self.weights.append((b[0], b[1] + self.n, b[2]))
        self.n += n

    def out(
        self,
        ctx: Ctx,
        name: str,
        mats: bpy.types.Material | list[bpy.types.Material],
        outline: float = 0.0018,
        line: str = "line",
        sharp: int | None = None,
    ) -> None:
        o = ctx.mesh(
            name=name,
            v=np.concatenate(self.verts),
            fs=self.faces,
            mats=mats,
            weights=merged(self.weights),
            uv=np.concatenate(self.uvs),
            mat_idx=self.mats,
            outline=outline,
            normals="keep",
            thick_w=np.concatenate(self.taper) if min(t.min() for t in self.taper) < 1 else None,
            line=line,
            sharp=sharp,
        )
        dark(o, np.concatenate(self.shade))

@final
@dataclass(frozen=True, slots=True)
class Wares:
    """The small parts of the skirt, by what they are made of: metal, silk of the tassels, black ribbon, orange cloth
    under the hip bows, orange ends."""

    gold: Parts = field(default_factory=Parts)
    silk: Parts = field(default_factory=Parts)
    bows: Parts = field(default_factory=Parts)
    cloth: Parts = field(default_factory=Parts)
    ends: Parts = field(default_factory=Parts)

def rigid(phi: float, z: float, n: int = 6) -> Blend:
    """one weight blend for a stiff thing sitting on the skirt at (phi,z)"""
    ws: F32 = rib_weights([phi], [z])[0]
    o = np.argsort(-ws)[:n]
    o = o[ws[o] > 0.01]
    w = ws[o] / ws[o].sum()
    return [(_bone(int(b)), float(x)) for b, x in zip(o, w)]

def unit(v: Row) -> F64:
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

def ball(c: F64, r: tuple[float, float, float], ax: F64, nu: int = 12, nv: int = 8) -> tuple[F64, Faces]:
    """ellipsoid; ax = 3x3 rows (directions of r)"""
    vs: list[F64] = [c + ax[2] * r[2]]
    fs: Faces = []
    for j in range(1, nv):
        t = math.pi * j / nv
        for i in range(nu):
            a = 2 * math.pi * i / nu
            vs.append(
                c
                + ax[0] * r[0] * math.sin(t) * math.cos(a)
                + ax[1] * r[1] * math.sin(t) * math.sin(a)
                + ax[2] * r[2] * math.cos(t)
            )
    vs.append(c - ax[2] * r[2])

    def q(j: int, i: int) -> int:
        return 1 + (j - 1) * nu + i % nu

    e = len(vs) - 1
    for i in range(nu):
        fs.append((0, q(1, i), q(1, i + 1)))
        fs.append((e, q(nv - 1, i + 1), q(nv - 1, i)))
        for j in range(1, nv - 1):
            fs.append((q(j, i), q(j + 1, i), q(j + 1, i + 1), q(j, i + 1)))
    return np.array(vs), fs if np.linalg.det(ax) > 0 else _turned(fs)

def tube(
    ps: F64, r: float, n: int = 8, up: tuple[float, float, float] = (0, -1, 0), flat: float = 1.0, phase: float = 0.0
) -> tuple[F64, Faces]:
    """round (or flattened) rope along ps, closed ends, outward winding"""
    m = len(ps)
    t = unit(np.gradient(ps, axis=0))
    side: list[F64] = [unit(np.asarray(up, float) - t[0] * t[0].dot(up))]
    for i in range(1, m):
        q = side[-1] - t[i] * side[-1].dot(t[i])
        side.append(unit(q))
    ns = np.array(side)
    s_all = np.cross(t, ns)
    a = 2 * np.pi * (np.arange(n) + phase) / n
    v = (
        ps[:, None]
        + s_all[:, None] * (np.cos(a)[None, :, None] * r)
        + ns[:, None] * (np.sin(a)[None, :, None] * r * flat)
    ).reshape(-1, 3)
    return v, [*_rings(m, n), *_lids(m, n)]

def hoop(ps: F64, r: float, n: int, up: Row = (0, 0, 1.0)) -> tuple[F64, Faces]:
    """closed round cord through the ring of points ps, which turns about the direction up"""
    t = unit(np.roll(ps, -1, 0) - np.roll(ps, 1, 0))
    sides = unit(np.cross(t, np.asarray(up, float)))
    ns = np.cross(sides, t)
    a = 2 * np.pi * np.arange(n) / n
    v = ps[:, None] + (sides[:, None] * np.cos(a)[None, :, None] + ns[:, None] * np.sin(a)[None, :, None]) * r
    m = len(ps)
    fs: Faces = [
        (i * n + k, i * n + (k + 1) % n, (i + 1) % m * n + (k + 1) % n, (i + 1) % m * n + k)
        for i in range(m)
        for k in range(n)
    ]
    return v.reshape(-1, 3), fs

def links(ps: F64, pitch: float, wd: float, r: float, up: F64, seg: int, sec: int) -> list[tuple[F64, Faces, float]]:
    """gold chain: flat oval links along the path, every second one turned by 90 degrees. ->
    list of (vertices, faces, t)"""
    ls = lengths(ps)
    n = max(2, round(ls[-1] / pitch))
    c = (np.arange(n) + 0.5) / n * ls[-1]

    def at(q: float) -> F64:
        return np.stack([np.interp(q, ls, ps[:, k]) for k in range(3)], -1)

    out: list[tuple[F64, Faces, float]] = []
    a = 2 * np.pi * np.arange(seg) / seg
    b = 2 * np.pi * np.arange(sec) / sec
    for i, q in enumerate(c):
        t = unit(at(q + pitch * 0.4) - at(q - pitch * 0.4))
        u = unit(up[min(len(up) - 1, int(q / ls[-1] * len(up)))])
        u = unit(u - t * u.dot(t))
        s_ = np.cross(t, u)
        wide = s_ if i % 2 == 0 else u * 0.9 + s_ * 0.42
        wide = unit(wide - t * wide.dot(t))
        bs = np.cross(t, wide)
        hl = pitch * 0.80
        x = np.cos(a)
        y = np.sin(a)
        ce = at(q) + t * (x * hl * (1 - 0.10 * y * y))[:, None] + wide * (y * wd / 2)[:, None]
        rd = unit(t * (x / hl)[:, None] + wide * (y / (wd / 2))[:, None])
        v = (
            ce[:, None] + rd[:, None] * (np.cos(b) * r)[None, :, None] + bs[None, None] * (np.sin(b) * r)[None, :, None]
        ).reshape(-1, 3)
        out.append((v, _closed_rings(seg, sec), float(q / ls[-1])))
    return out

def _closed_rings(rows: int, k: int) -> Faces:
    """quads between rings of k points that follow each other, the last one joins the first"""
    return [
        (j * k + i, ((j + 1) % rows) * k + i, ((j + 1) % rows) * k + (i + 1) % k, j * k + (i + 1) % k)
        for j in range(rows)
        for i in range(k)
    ]

def link_dk(seg: int, sec: int) -> F64:
    # a link is dark where the next one passes through it
    return np.repeat(0.62 * ss(0.45, 0.95, np.abs(np.cos(2 * np.pi * np.arange(seg) / seg))), sec)

# height over the path for y and t; where a column ends
type Ripple = Callable[[F64, F64], F64]
type Cut = Callable[[float], float]

def strip(cs: F64, n: F64, w: F64, y: F64, end: Cut | None, ripple: Ripple, at: F64) -> tuple[F64, F64, F64]:
    """ribbon along path cs (n,3) with normals n, half widths w; y = columns across (-1..1); end(y) = where a column
    stops (0..1);
    ripple(y,t) = height above the path; at = places of the rows, 0..1 of every column. -> grids of points and normals
    (columns x rows), t grid"""
    ls = lengths(cs)
    ls /= ls[-1]
    ts = unit(np.gradient(cs, axis=0))
    ns = unit(n - ts * np.sum(n * ts, 1, keepdims=True))
    s_all = np.cross(ns, ts)
    e = np.ones(len(y)) if end is None else np.array([end(q) for q in y])
    t = at[None] * e[:, None]

    def f(arr: F64) -> F64:
        return np.stack([np.interp(t, ls, arr[:, k]) for k in range(3)], -1)

    ws = np.interp(t, ls, w)
    h = np.broadcast_to(ripple(y[:, None], t), t.shape)
    p = f(cs) + f(s_all) * (ws * y[:, None])[..., None] + f(ns) * h[..., None]
    return p, normals(p), t

def xphi(x: float | F64, z: float | F64, d: float = 0.02, back: bool = False) -> F64:
    """angle (deg) at which the skirt surface d has the given x at height z"""
    a, _, _ = prof(z)
    p: F64 = np.degrees(np.arcsin(np.clip(np.asarray(x, float) / (a + d * mth(z)), -0.999, 0.999)))
    return 180 - p if back else p

# ================================================================ build
IV: Final[tuple[float, float, float]] = (0.644, 0.533, 0.521)
BK: Final[tuple[float, float, float]] = (0.40, 0.34, 0.35)
OR: Final[tuple[float, float, float]] = (0.46, 0.33, 0.36)  # lit -> shade factors of ivory, black and orange cloth

@dataclass(frozen=True, slots=True)
class Stuffs:
    """Materials of the small parts."""

    black: bpy.types.Material
    pipe: bpy.types.Material
    gold: bpy.types.Material
    orange: bpy.types.Material
    silk: bpy.types.Material

def materials() -> Stuffs:
    from common import toon

    return Stuffs(
        black=bow.black("sk_satin", 0.45),
        pipe=toon.gold("sk_piping", wrap=(0.0017, 0.15)),
        gold=toon.gold("sk_gold"),
        orange=toon.toon("sk_cloth_or", "orange"),
        silk=toon.toon("sk_silk", "#ECC5A2", image=tex("tassel", skirt_paint.tex_tassel), mult=(0.60, 0.44, 0.36)),
    )

@final
class Rope:
    """polyline with arc length: at(x) the point, dir(x) the direction there"""

    def __init__(self, ps: F64) -> None:
        self.line: F64 = ps
        self.way: F64 = lengths(ps)
        self.len: float = float(self.way[-1])

    def at(self, x: float | F64) -> F64:
        return np.stack([np.interp(np.asarray(x, float), self.way, self.line[:, k]) for k in range(3)], -1)

    def dir(self, x: float | F64) -> F64:
        return unit(
            self.at(np.minimum(np.asarray(x) + 0.004, self.len)) - self.at(np.maximum(np.asarray(x) - 0.004, 0))
        )

# half profile of the cap of a tassel: radius, height
CAP: Final[tuple[tuple[float, float], ...]] = (
    (0.02, -1.30),
    (0.26, -1.28),
    (0.40, -1.14),
    (0.30, -0.98),
    (0.46, -0.84),
    (0.52, -0.74),
    (0.70, -0.62),
    (0.94, -0.28),
    (1.04, 0.10),
    (0.98, 0.40),
    (0.90, 0.50),
    (1.05, 0.58),
    (1.10, 0.68),
    (1.04, 0.78),
    (0.94, 0.82),
    (1.03, 0.90),
    (1.03, 1.0),
    (0.88, 1.04),
    (0.02, 0.90),
)

def cap_mesh(c: F64, rr: float, ax: F64, nu: int = 48) -> tuple[F64, Faces, F64]:
    """turned gold cap of a tassel: neck, twelve gadroons, two rings. ax rows: side, front, down"""
    a = np.arange(nu) * 2 * np.pi / nu
    fl = np.abs(np.sin(6 * a)) ** 0.7
    rings: list[F64] = []
    ks: list[F64] = []
    for j, (r, z) in enumerate(CAP):
        g = 1.0 - 0.13 * (1 - fl) * (5 < j < 10)
        rings.append(c + rr * (np.outer(r * g * np.cos(a), ax[0]) + np.outer(r * g * np.sin(a), ax[1]) + z * ax[2]))
        ks.append(0.85 * (1 - fl) * (5 < j < 10) + (0.75 if j in (3, 10, 14) else 0.0))
    fs = [*_rings(len(CAP), nu), *_lids(len(CAP), nu)]
    vs = np.concatenate(rings)
    f = fs[7 * nu]
    outwards = _normal(vs, f) @ (vs[f[0]] - c) > 0
    return vs, fs if outwards else _turned(fs), np.concatenate(ks)

def tassel(
    ctx: Ctx,
    wares: Wares,
    chain: str,
    ps: F64,
    beads: Sequence[tuple[float, float, float]],
    s0: float,
    rs: float,
    seed: int,
    out: F64,
    cap: float,
    lead: Sequence[F64] = (),
    hold: Blend | None = None,
) -> None:
    """gold beads on a cord, cap and silk skirt along the chain nodes ps. beads = [(distance, radius, stretch)], s0 =
    where the silk starts; lead = points through which the cord comes to the chain, carried by the weights `hold`"""

    r = np.random.default_rng(seed)
    ks = Rope(ps)

    def w(x: F64) -> Weights:
        return ctx.chain_w(chain, np.clip(x / ks.len, 0, 1))

    def axes(d: float) -> F64:
        """side, front, down at a place of the cord"""
        ts = ks.dir(d)
        u = unit(out - ts * np.dot(ts, out))
        return np.array([np.cross(u, ts), u, ts])

    x = np.linspace(0, s0 - 0.002, 14)
    course = np.concatenate([np.array(lead, float).reshape(-1, 3), ks.at(x[:: 3 if lead else 1])])
    way = lengths(course)
    fine = np.linspace(0, float(way[-1]), max(14, int(way[-1] / 0.0022)))
    v, f = tube(CubicSpline(way, course)(fine), 0.0010, 8)
    x = np.repeat(fine - way[len(lead)], 8)
    k = ss(-0.004, 0.004, x) if lead else np.ones(len(x))  # above the chain it stays where it is sewn on
    i = np.arange(len(x))
    fixed: Weights = [(b, i, (1 - k) * share) for b, share in hold or ()]
    wares.gold.add(v, f, [*((b, j, share * k[j]) for b, j, share in w(np.maximum(x, 0))), *fixed])
    d = s0 - cap * 0.62
    ax = axes(d)
    v, f, dk = cap_mesh(ks.at(d), cap, ax)
    wares.gold.add(v, f, w(np.clip(d + (v - ks.at(d)) @ ax[2], 0, ks.len)), dk=dk)
    for d, rr, st in beads:
        ax = axes(d)
        v, f = ball(ks.at(d), (rr, rr, rr * st), ax, 12, 8)
        wares.gold.add(v, f, w(d + (v - ks.at(d)) @ ax[2]))
    m = 48
    n = 9
    t = np.linspace(0, 1, n)
    wide = np.interp(t, [0, 0.10, 0.30, 0.62, 0.86, 1], [0.36, 0.50, 0.62, 0.80, 0.94, 1.0]) * rs
    ls = ks.len - s0
    ph = np.arange(m) * 2 * np.pi / m
    flute = 1 + 0.070 * np.sin(ph * 12) + 0.045 * np.sin(ph * 5 + 1.0)
    ends = 1 + 0.022 * np.sin(ph * 3 + r.random() * 6) - 0.030 * np.abs(np.sin(ph * 6))
    vs: list[F64] = []
    xs: list[F64] = []
    uv: list[F64] = []
    fronts: list[F64] = []
    sides: list[F64] = []
    for j in range(n):
        x: F64 = s0 - 0.001 + ls * t[j] * np.where(t[j] > 0.5, 1 + (ends - 1) * (t[j] - 0.5) * 2, 1.0)
        ts = ks.dir(np.full(m, s0 + ls * t[j]))
        u = unit(out - ts * (ts @ out)[:, None])
        sd = np.cross(u, ts)
        rr = wide[j] * lerp(1.0, flute, min(1, 0.25 + t[j]))
        fronts.append(u[0])
        sides.append(sd[0])
        vs.append(
            ks.at(np.minimum(x, ks.len + 0 * x))
            + ts * np.maximum(x - ks.len, 0)[:, None]
            + sd * (np.cos(ph) * rr)[:, None]
            + u * (np.sin(ph) * rr)[:, None]
        )
        xs.append(np.minimum(x, ks.len))
        uv.append(np.stack([ph / 2 / np.pi, np.full(m, 1 - t[j])], 1))
    us = np.stack(fronts)
    ds = np.stack(sides)
    g3 = np.stack(vs)
    x3 = np.stack(xs)
    cen = np.stack([ks.at(s0 - 0.001 + ls * q) for q in t])
    g4 = cen[:, None] + (g3 - cen[:, None]) * 1.06
    r2 = np.random.default_rng(seed + 90)  # the threads: every column of the core carries one, each with its own end
    vt: list[F64] = []
    ft: Faces = []
    xt: list[F64] = []
    ut: list[F64] = []
    o_ = 0
    for k in range(m):
        e = 1 + r2.uniform(-0.05, 0.05)
        pk: F64 = g4[:, k].copy()
        pk[1:] = pk[:1] + (pk[1:] - pk[:1]) * np.linspace(1, e, n - 1)[:, None]
        v, f, _uv = flower.wire(
            ps=pk,
            r=np.interp(t, [0, 0.06, 0.9, 1], [0.7, 1, 1.05, 0.55]) * rs * 0.052 * r2.uniform(0.85, 1.3),
            nm=pk[n // 2] - cen[n // 2],
            q=5,
        )
        vt.append(v)
        ft += shifted(f, o_)
        xt.append(np.repeat(x3[:, k], 5))
        ut.append(np.full((len(v), 2), ((k * 0.618) % 1, 0.5)))
        o_ += len(v)
    for k in range(38):  # the inner ones, only their ends show
        a = k * 2.39996
        rr = 0.93 * math.sqrt((k + 0.5) / 38)
        e = 1 + r2.uniform(-0.075, 0.035)
        js = np.arange(4, n)
        pk = cen[js] + (ds[js] * math.cos(a) + us[js] * math.sin(a)) * (wide[js] * rr)[:, None]
        pk = np.concatenate([pk[:1], pk[:1] + (pk[1:] - pk[:1]) * np.linspace(1, e, len(js) - 1)[:, None]])
        v, f, _uv = flower.wire(
            ps=pk,
            r=np.interp(np.linspace(0, 1, len(js)), [0, 0.9, 1], [1, 1.05, 0.6]) * rs * 0.056 * r2.uniform(0.85, 1.3),
            nm=(math.cos(a + 1.0), math.sin(a + 1.0), 0.1),
            q=5,
        )
        vt.append(v)
        ft += shifted(f, o_)
        xt.append(np.repeat(x3[js].mean(1), 5))
        ut.append(np.full((len(v), 2), ((k * 0.618 + 0.3) % 1, 0.5)))
        o_ += len(v)
    wares.silk.add(np.concatenate(vt), ft, w(np.concatenate(xt)), uv=np.concatenate(ut), mat=2)
    vs[-1] = cen[-3] + (vs[-1] - cen[-1]) * 0.62
    vs[-2] = cen[-3] + (vs[-2] - cen[-2]) * 0.90
    xs[-1] = np.minimum(xs[-1], xs[-3])
    xs[-2] = np.minimum(xs[-2], xs[-3])  # the core is hollow underneath
    v = np.concatenate([*vs, vs[-1], cen[-4:-3]])
    fs: Faces = [
        (j * m + k, (j + 1) * m + k, (j + 1) * m + (k + 1) % m, j * m + (k + 1) % m)
        for j in range(n - 1)
        for k in range(m)
    ]
    fs += [(n * m + (k + 1) % m, n * m + k, n * m + m) for k in range(m)]
    if _normal(v, fs[0]) @ (v[fs[0][0]] - ks.at(s0)) <= 0:
        fs = _turned(fs)
    wares.silk.add(
        vs=v,
        fs=fs,
        w=w(np.concatenate([*xs, xs[-1], [ks.len]])),
        uv=np.concatenate([*uv, np.zeros((m + 1, 2))]),
        mat=[0] * ((n - 1) * m) + [1] * m,
    )

def slip(ps: F64, ns: F64) -> Net:
    """a strip of cloth with two sides and round borders all round"""
    u, v = np.meshgrid(np.linspace(0, 1, len(ps)), np.linspace(1, 0, len(ps[0])), indexing="ij")
    return _TURN.close(ps, ps, ns, u, v, 0.0014, 9.0, ends=True)

def ribbon(q: Parts, cs: F64, ns: F64, w: F64, wfn: Hold, end: Cut, ripple: Ripple, sewn: str, rows: int = 14) -> None:
    """closed thin ribbon; wfn(t) -> weights. sewn: 'tail' or 'plain' = which part of the cloth of the hair bow (bow.py)
    it is cut from; it is gathered into the same five folds"""
    y = bow.X

    def gathered(y_: F64, t: F64) -> F64:
        return ripple(y_, t) + 0.11 * float(np.max(w)) * (bow.pleat(y_) - 0.45) * np.exp(-t / 0.42)

    ps, nn, t = strip(cs, ns, w, y, end, gathered, np.linspace(0, 1, rows))
    net = slip(ps, nn)
    tt = t[net.col, net.row]
    q.add(net.points, net.faces, wfn(tt), uv=bow.place(y[net.col], tt, sewn), dk=0.65 * (1 - ss(0, 0.20, tt)))

def tongue(
    q: Parts,
    cs: F64,
    ns: F64,
    w: F64,
    wfn: Hold,
    end: Cut,
    folds: Sequence[tuple[float, float, float]],
    rows: int = 26,
    hem: float = 0.0062,
    height: float | None = None,
) -> None:
    """end of a plain ribbon: a turned border along both sides, a broader hem, soft folds that open towards the free
    end. folds = [(place across -1..1, half width, height)], end(y) = where a column stops; height of its picture in
    metres, measured from the hem (None: the picture is as long as the ribbon)"""
    edge = 0.0030
    we = float(w.max())
    ln = float(np.linalg.norm(np.diff(cs, axis=0), axis=1).sum())
    e: F64 = np.array([0.0005, 0.0018, edge - 0.0004, edge + 0.0004, edge + 0.0013]) / we
    inner = float(e[-1])
    y = np.concatenate([-1 + e, np.linspace(-1 + inner, 1 - inner, 13)[1:-1], 1 - e[::-1]])
    v: F64 = np.array([0.0006, 0.0022, hem - 0.0014, hem - 0.0004, hem + 0.0004, hem + 0.0016]) / ln
    at = np.concatenate([np.linspace(0, 1 - float(v[-1]), rows), 1 - v[-2::-1]])

    def rip(y_: F64, t: F64) -> F64:
        h = np.zeros(np.broadcast_shapes(y_.shape, t.shape))
        for a, b, high in folds:
            h = h + high * np.exp(-(((y_ - a) / b) ** 2))
        return h * ss(0.06, 0.75, t)

    ps, nn, t = strip(cs, ns, w, y, end, rip, at)
    from_side: F64 = (1 - np.abs(y))[:, None] * we * np.interp(t, np.linspace(0, 1, len(w)), w / we)
    up = drops(ps)
    h = 0.0006 * np.maximum(1 - ss(edge - 0.0004, edge + 0.0004, from_side), 1 - ss(hem - 0.0004, hem + 0.0004, up))
    across = np.repeat(y[:, None], len(up[0]), 1)
    net = _TURN.close(ps + nn * h[..., None], ps, nn, across, up, 0.0013, 9.0, ends=True)
    at = (net.col, net.row)
    q.add(
        vs=net.points,
        fs=net.faces,
        w=wfn(t[at]),
        uv=np.stack([y[net.col] * 0.5 + 0.5, 1 - t[at]], 1)
        if height is None
        else np.stack([(y[net.col] + 1) / 2, up[at] / height], 1),
    )

class Knot(NamedTuple):
    """How a loop goes into its knot: half width, height, depth of its folds there."""

    w: float
    h: float
    open: float

def loop(
    q: Parts,
    arr: F64,
    ax: F64,
    n: Row,
    w0: float,
    w1: float,
    wfn: Hold,
    h0: float,
    h1: float,
    crease: float = 0.0045,
    conc: float = 0.006,
    seed: int = 0,
    rows: int = 22,
    knot: Knot | None = None,
) -> None:
    """bow loop: a ribbon that leaves the knot at arr along ax (as long as that is), turns round at the tip and comes
    back behind. n = outward normal. Cut from the cloth of the hair bow (bow.py). In the knot the cloth is pressed
    together, the folds open behind it"""
    ln = float(np.linalg.norm(ax))
    ax = unit(ax)
    n = np.asarray(n, float)
    n = unit(n - ax * np.dot(n, ax))
    s0 = np.cross(n, ax)
    a = np.linspace(0, 1, rows) * 2 * np.pi * 0.985
    f = (1 - np.cos(a)) / 2
    x = ln * f**0.80
    h = h0 + (h1 - h0) * 0.55 + np.sin(a) * (h1 - h0) * 0.62 * (0.30 + 0.70 * f)
    w = lerp(w0, w1, ss(-0.05, 0.95, x / ln))
    gather: F64 = np.exp(-((x / ln / 0.50) ** 2))
    if knot:
        g = ss(0.05, 0.42, x / ln)
        h = lerp(np.where(a < np.pi, knot.h, -knot.h), h, g)
        w = lerp(knot.w, w, ss(0.0, 0.50, x / ln))
        gather = lerp(knot.open, 1, g) * gather
    cs = arr + ax * x[:, None] + n * h[:, None]
    ns = np.cross(unit(np.gradient(cs, axis=0)), s0)
    y = bow.X
    p = np.random.default_rng(seed).uniform(-0.6, 0.6)

    places = np.linspace(0, 1, rows)

    def way(t: F64) -> F64:
        """distance from the knot"""
        return np.interp(t, places, x)

    def rip(y_: F64, t: F64) -> F64:
        return (
            crease * 1.7 * np.interp(t, places, gather) * (bow.pleat(y_) - 0.45)
            + 0.0022 * np.sin(y_ * 3.4 + p * 2) * way(t) / ln
        )

    ps, _nn, t = strip(cs, ns, w, y, None, rip, places)
    ps = ps + ax * (conc * (y[:, None] ** 2) * (way(t) / ln) ** 3)[..., None]
    net = slip(ps, normals(ps))
    tt = t[net.col, net.row]
    out = way(tt) / ln
    q.add(net.points, net.faces, wfn(out), uv=bow.place(y[net.col], tt, "loop"), dk=0.75 * (1 - ss(0, 0.32, out)))

# ---------------------------------------------------------------- pieces
class Strap(NamedTuple):
    """Outer side of a black band, points and normals: the hip chains hang from it."""

    points: F64
    normals: F64

# the painted band: its gold runs at these shares of the width, from the corset to the end in the fold
BAND: Final[skirt_paint.BandInfo] = skirt_paint.BandInfo(t=(0.0, 0.45), u=((0.115, 0.115), (0.885, 0.885)))
BAND_ZS: Final[F64] = np.array([1.125, 1.10, 1.05, 0.99, 0.93, 0.88, 0.845, 0.815, 0.792])

def _calm(y: F64) -> F64:
    """a course without its small bumps"""
    g: F64 = np.exp(-0.5 * (np.arange(-5, 6) / 2.4) ** 2)
    g /= g.sum()
    return np.convolve(np.pad(y, 5, "reflect", reflect_type="odd"), g, "valid")

def _band_course(z: F64) -> F64:
    """angle of the bands in degrees at the heights z"""
    angles = np.array([39.0, 41.5, 51, 62, 71, 81, 91, 101, 110.0])
    # up to the waist it runs on the band of the corset
    x = top_shape.waist_xyz(top_shape.band_angle(z), z, 0.0040)[:, 0]
    pt: F64 = np.degrees(np.arcsin(np.clip(x / (prof(z)[0] + 0.040 * mth(z) + 0.0026), 0, 0.999)))
    return _calm(lerp(np.interp(z, BAND_ZS[::-1], angles[::-1]), pt, ss(0.975, 1.02, z)))

@final
class _Hip:
    """The overskirt at one hip and its big fold, round whose edge the band goes."""

    def __init__(self, c: Cloth, sd: int) -> None:
        self.c: Cloth = c
        self.sd: int = sd
        edge = next(f.edge for f in c.keys.folds if 100 < abs(f.pe) < 130)
        self.span: tuple[int, int] = (0, edge) if sd > 0 else (edge, c.nk - 1)
        self.edge: float = c.arc_at(edge)

    def middle(self) -> F64:
        """the middle line of the band in cloth coordinates, run on round the edge of the fold"""
        z = np.linspace(1.125, 0.792, 46)
        q = self.c.inv(_band_course(z) * self.sd, z, *self.span)
        u = np.interp(q, self.c.q, self.c.hem_arc)
        v = self.c.rise(q, z)
        n = int(np.argmax((u - self.edge) * self.sd > -0.030)) or len(u) - 1  # from here it heads straight for the edge
        m = np.array([0.45, 1.0, 1.45])
        slope = (v[n] - v[n - 8]) / (u[n] - u[n - 8])
        near = (self.edge - u[n]) * self.sd > 0.012
        ux = lerp(float(u[n]), self.edge, m) if near else u[n] + self.sd * 0.028 * m
        uu, vv = np.concatenate([u[:n], ux]), np.concatenate([v[:n], v[n] + slope * 0.55 * (ux - u[n])])
        return smooth_path(np.stack([uu, vv, 0 * uu], 1), 420)[:, :2]

    def across(self, line: F64, x: F64) -> tuple[F64, F64]:
        """cloth coordinates of the places x metres beside the line (columns x rows), at right angles to it on the cloth
        itself"""
        c = self.c
        u0: F64 = line[:, 0]
        v0: F64 = line[:, 1]
        h = 0.002
        gu = (c.place(u0 + h, v0)[0] - c.place(u0 - h, v0)[0]) / (2 * h)
        gv = (c.place(u0, v0 + h)[0] - c.place(u0, v0 - h)[0]) / (2 * h)
        t = unit(gu * np.gradient(u0)[:, None] + gv * np.gradient(v0)[:, None])
        side_ = unit(np.cross(unit(np.cross(gv, gu)), t))
        a, b, d = (gu * gu).sum(1), (gu * gv).sum(1), (gv * gv).sum(1)
        ku, kv = (gu * side_).sum(1), (gv * side_).sum(1)
        step: F64 = np.stack([d * ku - b * kv, a * kv - b * ku], 1) / (a * d - b * b)[:, None]
        k = int(np.argmax((u0 - self.edge) * self.sd > -0.034))  # round the edge of the fold it runs on straight
        step[k:] = step[k - 4 : k].mean(0)
        u, v = u0 + x * step[:, 0], v0 + x * step[:, 1]
        # before that, where the sheet is gathered, the outline follows from the shape of the body
        _, p, z = c.place(u0, v0)
        out = body(p, z)[1]
        lies: F64 = (side_ * out).sum(1)
        side_ = np.where((lies**2 < 2)[:, None], unit(side_ - out * lies[:, None]), side_)
        r = np.linalg.norm(body(p + 0.01, z, 0.040)[0] - body(p, z, 0.040)[0], axis=1) / 0.01
        ep = np.stack([-out[:, 1], out[:, 0], 0 * p], 1)
        ph: F64 = (p + x * (side_ * ep).sum(1) / r)[:, :k]
        zz: F64 = (z + x * side_[:, 2])[:, :k]
        q = c.inv(np.degrees(ph).ravel(), zz.ravel(), *self.span)

        def calm(y: F64) -> F64:
            return np.stack([_calm(_calm(row)) for row in y.reshape(-1, k)])

        on = ss(k - 9, k - 1, np.arange(k, dtype=float))
        u[:, :k] = lerp(calm(np.interp(q, c.q, c.hem_arc)), u[:, :k], on)
        v[:, :k] = lerp(calm(c.rise(q, zz.ravel())), v[:, :k], on)
        return u, v

def bands(ctx: Ctx, pipe: bpy.types.Material, left: Cloth, right: Cloth) -> dict[int, Strap]:
    """black strips from under the corset round the hips, one net each with a cord along both edges. Above they follow
    the course that the top lays out for them beside its peplum (top_shape.JOINT), then they settle on the overskirt and
    follow the cloth in its own coordinates, round the edge of the big fold at the hip into the fold, where they end out
    of sight. -> their outer sides, 1 her left, -1 her right"""
    from common import toon

    ib = tex("band", lambda p: skirt_paint.tex_band(BAND, p), told(BAND))
    widths = np.array([0.0230, 0.0205, 0.0162, 0.0128, 0.0120, 0.0117, 0.0114, 0.0110, 0.0106])
    straps: dict[int, Strap] = {}
    for sd, nm, c in ((1, "L", left), (-1, "R", right)):
        joint = top_shape.JOINT.get(sd)  # missing when the skirt is built alone: then the strips begin on the overskirt
        hip = _Hip(c, sd)
        line = hip.middle()
        ps = c.place(line[:, 0], line[:, 1])[0]
        ls = lengths(ps)
        if joint:  # way along the strip, 0 where it begins to leave the course beside the peplum
            r0 = int(np.argmax(joint.rows > 0.68))
            mid: F64 = joint.points[:, len(joint.points[0]) // 2]
            begin: F64 = mid[r0]
            sr: F64 = lengths(mid)
            sr = sr - sr[r0]
            l0 = float(ls[np.argmin(np.linalg.norm(ps - begin, axis=1))])
            way = np.concatenate([np.linspace(float(sr[0]), 0, 32)[:-1], np.linspace(0, float(ls[-1]) - l0, 90)])
        else:
            sr = np.zeros(1)
            l0 = look(-1.0700, -ps[:, 2], ls)
            way = np.linspace(0, float(ls[-1]) - l0, 90)
        t = l0 + way
        line = np.stack([np.interp(t, ls, line[:, k]) for k in (0, 1)], 1)
        w = np.interp(np.interp(t, ls, ps[:, 2]), BAND_ZS[::-1], widths[::-1])
        on = 1 - ss(0, float(sr[-1]) * 0.97, way) if joint else np.zeros(len(way))
        if joint:  # half width: that of the course above, that of the band below
            wide = np.linalg.norm(joint.points[:, 0] - joint.points[:, -1], axis=1)
            w = lerp(w, np.interp(np.clip(way, sr[0], sr[-1]), sr, wide) / 2, on)
        x, high = _band_profile(w)
        u, v = hip.across(line, x)
        base, p, zz = (q.reshape((*u.shape, *q.shape[1:])) for q in c.place(u.ravel(), v.ravel()))
        ns = normals(base)
        if (ns[12, -40] @ body(p[12, -40], zz[12, -40])[1]) < 0:  # the columns must run to the other side
            x, base, p, zz, high = (q[::-1] for q in (x, base, p, zz, high))
            ns = normals(base)
        lying: F64 = base + ns * 0.0020
        if joint:
            f = x / w * 0.5 + 0.5
            q: F64 = lying[int(np.argmin(f[:, -40])), -40] - lying[int(np.argmax(f[:, -40])), -40]
            f = f if q @ (joint.points[-1, 0] - joint.points[-1, -1]) > 0 else 1 - f  # which edge has the share 0
            lying = lerp(lying, _beside_peplum(joint, sr, np.clip(way, sr[0], sr[-1]), f), on[None, :, None])
            gap = np.maximum(0.0020 - ((lying - base) * ns).sum(-1), 0) * ss(0.012, 0.030, t)  # never into the skirt
            lying = lying + ns * gap[..., None]
            ns = normals(lying)
        outer = lying + ns * high[..., None]
        straps[sd] = Strap(outer.reshape(-1, 3), ns.reshape(-1, 3))
        up = (way - way[0]) / (way[-1] - way[0]) * 0.996 + 0.002
        net = _TURN.close(
            ps=outer,
            base=lying,
            ns=ns,
            u=x / w * 0.5 + 0.5,
            v=np.tile(up, (len(x), 1)),
            th=0.0012,
            face=9.0,
            ends=True,
        )
        # carried like the peplum beside it: by the hips under the corset, below that by the ribs of the skirt
        if joint:
            j = net.col * len(t) + net.row
            ws: Weights = [(b, np.nonzero(k[j])[0], k[j][k[j] > 0]) for b, k in joint.weights(lying).items() if k.any()]
            # the ink fades out where the strip leaves the peplum
            ink = np.clip(0.02 + ss(way[0], way[0] + 0.004, way) - ss(-0.045, 0.0, way), 0, 1)[net.row]
        else:
            ws = rib_list(rib_weights(p[net.col, net.row], zz[net.col, net.row]))
            ink = None
        black = toon.toon("sk_black_band", "#2A2426", image=ib, mult=BK, rim=0.45, tones=toon.Tones(contact=0.4))
        o = ctx.mesh(
            name="sk_band" + nm,
            v=net.points,
            fs=net.faces,
            mats=[rl(black, ib), pipe],
            weights=ws,
            uv=np.stack([net.u, net.v], 1),
            outline=0.0028 if joint else 0,
            thick_w=ink,
            normals="keep",
            mat_idx=0 * net.mat,
            fine=0,
        )
        if joint and joint.chains:
            lines = np.concatenate([resample(q, max(8, len(q))) for q in joint.chains])
            _shade_under(o, net.points, lines, 0.72, 0.0060)
    return straps

def _shade_under(o: bpy.types.Object, vs: F64, chains: F64, k: float, r: float) -> None:
    """soft contact shade on the cloth o (points vs) along chains that lie on it"""
    d, _ = cKDTree(chains).query(vs)
    dark(o, k * np.exp(-((np.maximum(d - 0.0035, 0) / r) ** 2)))

def _band_profile(w: F64) -> tuple[F64, F64]:
    """columns across a band of the half width w (per row): their distance from the middle line and their height.
    Rounded edges, and where the painted gold runs a round cord like the piping of the panel, with a groove at both
    sides"""
    cw = 0.0019
    golds = [np.full(len(w), u[0] * 2 - 1) for u in BAND.u]

    def cords(y: F64) -> list[F64]:
        return [y * w + k * cw for k in (-0.86, -0.53, -0.46, -0.27, 0.0, 0.27, 0.46, 0.53, 0.86)]

    x = np.stack(
        [
            -w + 0.0006,
            *cords(golds[0]),
            *(k * w for k in (-0.48, -0.30, -0.12, 0.12, 0.30, 0.48)),
            *cords(golds[1]),
            w - 0.0006,
        ]
    )
    from_cord = np.minimum(abs(x - golds[0] * w), abs(x - golds[1] * w)) / cw
    return x, 0.0010 * np.interp(from_cord, [0, 0.27, 0.46, 0.53], [1, 0.86, 0.40, 0])

def _beside_peplum(joint: top_shape.Joint, sr: F64, way: F64, share: F64) -> F64:
    """points of the course that the top lays out, at the ways `way` (its rows lie at sr) and the shares `share` of its
    width (columns x rows)"""
    rows = np.stack(
        [[np.interp(way, sr, joint.points[:, k, j]) for k in range(len(joint.share))] for j in range(3)], -1
    )  # columns x rows x 3
    ps = np.stack([[np.interp(share[:, k], joint.share, rows[:, k, j]) for k in range(len(way))] for j in range(3)], -1)
    return ps.swapaxes(0, 1)

def eye(q: Parts, c: F64, n: F64, up: Row, r: float, w: str | Blend) -> None:
    """small gold stud sewn on the cloth, the ring of a cord or a chain goes round it. c place, n normal"""
    n = unit(n)
    u = unit(np.asarray(up, float) - n * np.dot(up, n))
    q.add(*ball(c + n * r * 0.25, (r, r, r * 0.62), np.array([np.cross(u, n), u, n]), 14, 8), w)
    a = np.linspace(0, 2 * np.pi, 21)[:-1]
    ps = c + (np.cross(u, n) * np.cos(a)[:, None] + u * np.sin(a)[:, None]) * r * 1.12 + n * r * 0.12
    q.add(*hoop(ps, r * 0.24, 6, n), w)

ORN: Final[tuple[float, float]] = (44.0, 0.815)  # hip ornaments: angle, height

class _Tail(NamedTuple):
    """A tail of a hip bow at four places of its length: outwards, down, height, half width; and its slanting cut."""

    name: str
    a: Sequence[float]
    b: Sequence[float]
    h: Sequence[float]
    w: Sequence[float]
    cut: tuple[float, float]

def ornament(ctx: Ctx, sd: int, wares: Wares, strap: Strap) -> F64:
    """sun flower on a black bow with orange cloth and gold tassel, carried by the skirt; loose ends have their own
    chains. strap: the band from which the thin chain hangs. -> the way of that chain, which lies on the overskirt"""

    n = "L" if sd > 0 else "R"
    p0, z0 = rad(ORN[0]), ORN[1]
    cb = 0.915
    rw = rigid(p0 * sd, z0)
    par = rib_bone(p0 * sd, z0)

    def at(a: float | F64, b: float | F64, h: float | F64) -> tuple[F64, F64]:
        """a outwards along the hip, b down the cloth, h above it"""
        a, b, h = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float), np.asarray(h, float))
        z: F64 = z0 - b * cb
        p1, _ = body(p0 + 0.02, z)
        p0s, _ = body(p0, z)
        rs = np.linalg.norm(p1 - p0s, axis=-1) / 0.02
        ph = (p0 + a / rs) * sd
        d = np.interp(z, [0.60, 0.68, 0.80], [0.049, 0.0475, 0.0395])
        ps, nn = body(ph, z, d, h + 0.0015)
        return ps, unit(nn + np.array([0, 0, 0.40]))

    def cw(name: str) -> Hold:
        return lambda t: ctx.chain_w(name, t)

    # orange cloth behind, small cascade at its hem
    b = np.linspace(0.012, 0.150, 6)
    cs, _ = at(np.interp(b, [0.012, 0.150], [0.002, -0.006]), b, 0.0040)
    _ = ctx.chain(f"hip{n}_cloth", par, cs, stiff=0.34, damp=0.09, wind=0.40, grav=0.6, radius=0.004)

    b2 = np.linspace(0.012, 0.172, 18)
    c2, n2 = at(np.interp(b2, [0.012, 0.172], [0.002, -0.007]), b2, 0.0036)
    tongue(
        q=wares.cloth,
        cs=c2,
        ns=n2,
        w=np.interp(b2, [0.012, 0.05, 0.172], [0.010, 0.022, 0.036]),
        wfn=cw(f"hip{n}_cloth"),
        end=lambda y: 1.0 - 0.16 * (0.5 + 0.5 * y * sd),
        folds=((-0.66, 0.24, 0.0034), (-0.10, 0.22, 0.0044), (0.52, 0.26, 0.0040)),
        hem=0.0082,  # the painted lace
        height=0.18,
    )
    # long outer tail, short inner tail
    for q in (
        _Tail(
            name="tail",
            a=(0.004, 0.022, 0.044, 0.062),
            b=(0.028, 0.074, 0.120, 0.158),
            h=(0.010, 0.0130, 0.0105, 0.0090),
            w=(0.009, 0.021, 0.0315, 0.0365),
            cut=(0.87, 0.13),
        ),
        _Tail(
            name="tail2",
            a=(-0.004, -0.014, -0.026, -0.034),
            b=(0.028, 0.058, 0.086, 0.112),
            h=(0.009, 0.0105, 0.0090, 0.0080),
            w=(0.008, 0.0150, 0.0205, 0.0200),
            cut=(0.82, 0.18),
        ),
    ):
        t = np.linspace(0, 1, 12)

        def f(v: Sequence[float], t: F64 = t) -> F64:
            return np.interp(t, [0, 0.34, 0.68, 1], v)

        def slanted(y: float, cut: tuple[float, float] = q.cut) -> float:
            return cut[0] + cut[1] * -(y * sd)

        cs, ns = at(f(q.a), f(q.b), f(q.h))
        ks = np.linspace(0, 1, 5)
        c5 = np.stack([np.interp(ks, t, cs[:, k]) for k in range(3)], 1)
        name = f"hip{n}_{q.name}"
        _ = ctx.chain(name, par, c5, stiff=0.36, damp=0.09, wind=0.42, grav=0.6, radius=0.005)
        ribbon(
            q=wares.bows,
            cs=cs,
            ns=ns,
            w=f(q.w),
            wfn=cw(name),
            end=slanted,
            ripple=lambda y, t: 0.0042 * np.sin(y * 4.4 * sd + 0.8) * np.clip(t * 1.5, 0, 1) * (1 - 0.3 * t),
            sewn="tail",
        )

    # loops and flower: stiff
    def stiff(t: F64) -> Weights:
        return [(b_, np.arange(t.size), np.full(t.size, w_)) for b_, w_ in rw]

    for a0, b0, a1, b1, w1, seed in (
        (0.006, 0.022, 0.058, 0.046, 0.0265, 1),
        (-0.006, 0.024, -0.046, 0.062, 0.0250, 2),
    ):
        root, nn = at(a0, b0, 0.0085)
        tip, _ = at(a1, b1, 0.0080)
        loop(
            q=wares.bows,
            arr=root,
            ax=tip - root,
            n=nn,
            w0=0.0085,
            w1=w1,
            wfn=stiff,
            h0=0.0015,
            h1=0.0165,
            seed=seed + (4 if sd < 0 else 0),
        )
    c, nn = at(0, 0, 0.0205)
    flower.sunflower(
        ctx=ctx,
        name="sk_flower" + n,
        center=c,
        normal=unit(nn + np.array([0, -0.10, 0.05])),
        radius=0.0405,
        weights=rw,
        seg=9,
        seed=3 if sd > 0 else 8,
        spin=0.1 * sd,
    )
    six = np.linspace(0, 1, 6)
    cs, ns = at(
        a=np.interp(six, [0, 1], [0.003, -0.014]),
        b=np.interp(six, [0, 1], [0.036, 0.160]),
        h=np.interp(six, [0, 0.3, 1], [0.026, 0.024, 0.0225]),
    )
    name = f"hip{n}_tassel"
    _ = ctx.chain(name, par, cs, stiff=0.09, damp=0.05, wind=0.30, grav=1.0, radius=0.010)
    tassel(
        ctx=ctx,
        wares=wares,
        chain=name,
        ps=cs,
        beads=[(0.024, 0.0056, 1.0)],
        s0=0.051,
        rs=0.0150,
        seed=3 + sd,
        out=ns[2],
        cap=0.0062,
        # its cord comes from behind the flower
        lead=[
            at(a, b, h)[0] for a, b, h in ((0.0045, 0.010, 0.0110), (0.0042, 0.018, 0.0165), (0.0037, 0.027, 0.0222))
        ],
        hold=rw,
    )
    # thin chain from the band to the flower
    zc = np.linspace(1.020, 0.846, 44)
    pc = np.interp(zc, [0.846, 0.92, 1.02], [45.2, 47.2, 52.2])
    p, nn = body(rad(pc) * sd, zc, 0.0385, np.interp(zc, [0.99, 1.005, 1.02], [0.0042, 0.0022, -0.0035]))
    # it hangs from a stud on the band
    near: F64 = p[0] * 0.55 + p[5] * 0.45
    k = int(np.argmin(np.linalg.norm(strap.points - near, axis=1)))
    stud: F64 = strap.points[k]
    out: F64 = strap.normals[k]
    eye(wares.gold, stud, out, (0, 0, 1), 0.0036, rigid(rad(52.2) * sd, 1.012, 4))
    begin = stud + unit(out) * 0.0014
    height = float(begin[2])
    p = p[p[:, 2] < height - 0.0005]
    lift: F64 = begin - p[0]
    p = np.concatenate([begin[None], p + lift * ss(0.030, 0.0, height - p[:, 2])[:, None]])
    zc = p[:, 2]
    places = np.linspace(0, 1, len(zc))
    for vs, fs, t in links(p, pitch=0.0088, wd=0.0056, r=0.00105, up=nn[-len(p) :], seg=14, sec=6):
        z_ = look(t, places, zc)
        angle = rad(float(np.interp(z_, [0.846, 0.92, 1.02], [45.2, 47.2, 52.2])))
        wares.gold.add(vs, fs, rigid(angle * sd, z_, 4), line=0.6, dk=link_dk(14, 6))
    return p

def sash(ctx: Ctx, wares: Wares, sheet: Dress[skirt_paint.SashInfo], im: str) -> None:
    from common import toon

    c = sash_sheet()
    z0, z1 = SASH.top, SASH.foot

    def middle(z: float) -> float:
        """angle of the middle of the sash"""
        at = np.array([z])
        return float(lerp(xphi(spec(SASH.fold, at), at, 0.0245), xphi(spec(SASH.free, at), at, 0.0245), 0.5)[0])

    def e(z: float) -> float:
        return float(spec(SASH.e, np.array([z]))[0])

    ps = np.stack([body(rad(middle(z)), z, 0.0245, e(z))[0] for z in np.linspace(z0, z1, 10)])
    _ = ctx.chain("sash", "hips", ps, stiff=0.24, damp=0.08, wind=0.42, grav=1.0, radius=0.008)
    net = sash_net(c, sheet.info, sheet.stitches())
    m = rl(toon.toon("sk_sash", "orange", image=im, mult=OR), im)
    _ = ctx.mesh(
        name="sk_sash",
        v=net.points,
        fs=net.faces,
        mats=[m, m],
        weights=ctx.chain_w("sash", (z0 - net.z) / (z0 - z1)),
        uv=np.stack([net.u / c.hem_arc[-1], net.v / 0.56], 1),
        outline=0.0026,
        normals="keep",
        mat_idx=net.mat,
        thick_w=net.drawn(),
        fine=0,
    )

    def pt(x: float, z: float, o: float) -> tuple[F64, F64]:
        return body(rad(float(xphi(x, z, 0.0245))), z, 0.0275, e(z) + o)

    def path(tab: Course, o: float, n: int, soft: bool = False) -> tuple[F64, F64]:
        """points and normals over the sash through (x, z); soft: in one curve, for the ribbons themselves"""
        q = np.array(tab, float)
        t, at = np.linspace(0, 1, n), np.linspace(0, 1, len(q))
        xs, zs = ((CubicSpline(at, q[:, k])(t) if soft else np.interp(t, at, q[:, k])) for k in (0, 1))
        rs = [pt(float(x), float(z), o) for x, z in zip(xs, zs)]
        return np.stack([a for a, _ in rs]), unit(np.stack([b for _, b in rs]) + np.array([0, 0, 0.2]))

    # short tail and black ribbon
    rt = [(0.0480, 1.138), (0.0600, 1.088), (0.0635, 1.040), (0.0745, 0.985), (0.0700, 0.938), (0.0775, 0.896)]

    # the black ribbon lies on the sash: it goes where the sash goes (over a thigh, into the wind) and plays only a
    # little by itself. As a free chain it falls through the sash when she kneels (S17)
    def lying(t: F64) -> Weights:
        on = 0.78 * ss(0.10, 0.48, t)
        z = np.interp(t, np.linspace(0, 1, len(rt)), [q[1] for q in rt])
        return [(b, i, w * (1 - on[i])) for b, i, w in ctx.chain_w("sash_ribbon", t)] + [
            (b, i, w * on[i]) for b, i, w in ctx.chain_w("sash", (z0 - z) / (z0 - z1))
        ]

    short = [(0.0425, 1.140), (0.0385, 1.090), (0.0350, 1.044)]
    _ = ctx.chain("sash_short", "hips", path(short, 0.0013, 5)[0], 0.34, 0.09, wind=0.40, grav=0.8, radius=0.005)
    cs, ns = path(short, 0.0034, 14, soft=True)  # clear of the sash
    tongue(
        q=wares.ends,
        cs=cs,
        ns=ns,
        w=np.interp(np.linspace(0, 1, 14), [0, 0.3, 1], [0.006, 0.0095, 0.0150]),
        wfn=_held(ctx, "sash_short"),
        end=lambda y: 1 - 0.17 * (y + 1) / 2 + 0.022 * (1 - y * y),  # slanted, a little rounded
        folds=((-0.62, 0.26, 0.0032), (0.02, 0.22, 0.0024), (0.60, 0.24, 0.0034)),
    )
    _ = ctx.chain("sash_ribbon", "hips", path(rt, 0.0021, 7)[0], 0.24, 0.08, wind=0.42, grav=1.0, radius=0.005)
    cs, ns = path(rt, 0.0046, 24, soft=True)
    ribbon(
        q=wares.bows,
        cs=cs,
        ns=ns,
        w=np.interp(
            np.linspace(0, 1, 24), [0, 0.25, 0.45, 0.62, 0.80, 1], [0.0035, 0.0075, 0.0118, 0.0112, 0.0140, 0.0172]
        ),
        wfn=lying,
        end=lambda y: 1 - 0.115 * (1 - y) / 2,
        ripple=lambda y, t: (
            (
                0.0030 * (1 + np.sin(y * 4.7 + 0.6 + 2.4 * t))
                + 0.0044 * (1 + np.sin(9.5 * t - 0.6) * (1 + 0.12 * y))
                + 0.0060 * ss(0.80, 1.02, t)
            )
            * ss(0.14, 0.60, t)
        ),
        rows=24,
        sewn="plain",
    )
    # big tassel from the knot, small tassel in the fold
    cs, ns = path([(0.0480, 1.136), (0.0550, 1.075), (0.0620, 0.990)], 0.0155, 8)
    _ = ctx.chain("sash_tassel", "hips", cs, stiff=0.09, damp=0.05, wind=0.28, grav=1.0, radius=0.010)
    eye(wares.gold, cs[0] - ns[0] * 0.0014, ns[0], (0, 0, 1), 0.0036, "hips")  # it hangs from a stud on the fan
    tassel(
        ctx=ctx,
        wares=wares,
        chain="sash_tassel",
        ps=cs,
        beads=[
            (0.010, 0.0040, 1.5),
            (0.0200, 0.0030, 1.2),
            (0.0275, 0.0030, 1.2),
            (0.0350, 0.0030, 1.2),
            (0.0425, 0.0030, 1.2),
            (0.0500, 0.0030, 1.2),
            (0.0575, 0.0030, 1.2),
            (0.0650, 0.0030, 1.2),
            (0.0720, 0.0034, 1.2),
        ],
        s0=Rope(cs).len - 0.058,
        rs=0.0165,
        seed=11,
        out=ns[3],
        cap=0.0066,
    )
    cs, ns = path([(0.0890, 0.790), (0.0920, 0.735), (0.0945, 0.674)], 0.0110, 7)
    _ = ctx.chain("sash_tassel2", "sash.06", cs, stiff=0.09, damp=0.05, wind=0.28, grav=1.0, radius=0.008)
    at, up = path([(0.0888, 0.796), (0.0890, 0.790)], 0.0042, 2)
    held = [(b, float(w[0])) for b, _i, w in ctx.chain_w("sash", np.array([(z0 - 0.796) / (z0 - z1)]))]
    eye(wares.gold, at[0], up[0], (0, 0, 1), 0.0034, held)
    tassel(
        ctx=ctx,
        wares=wares,
        chain="sash_tassel2",
        ps=cs,
        beads=[
            (0.012, 0.0026, 1.3),
            (0.0185, 0.0026, 1.3),
            (0.0250, 0.0026, 1.3),
            (0.0315, 0.0026, 1.3),
            (0.0380, 0.0026, 1.3),
            (0.0450, 0.0030, 1.2),
        ],
        s0=Rope(cs).len - 0.050,
        rs=0.0125,
        seed=12,
        out=ns[3],
        cap=0.0052,
        lead=[at[0] + up[0] * 0.0016, (at[0] + cs[0]) / 2 + up[0] * 0.0014],
        hold=held,
    )

def back(ctx: Ctx, wares: Wares, small: SmallSheets, pictures: Mapping[str, str]) -> None:
    """long tails over the skirt back, bow with gold knot on the corset"""
    from common import toon

    tail = tail_net(tail_sheet(1), small.tail.info, small.tail.stitches())
    otail = otail_net(otail_sheet(1), small.otail.info, small.otail.stitches())
    for sd, n in ((1, "L"), (-1, "R")):
        zn = np.linspace(TAIL.top, TAIL.foot, 10)
        middle = lerp(xphi(spec(TAIL.fold, zn), zn, 0.049, True), xphi(spec(TAIL.free, zn), zn, 0.049, True), 0.5) * sd
        ps = body(rad(middle), zn, 0.049, spec(TAIL.e, zn))[0]
        _ = ctx.chain("tail" + n, "hips", ps, stiff=0.12, damp=0.06, wind=0.62, grav=1.0, radius=0.008)
        im = pictures["tail"]
        black = rl(toon.toon("sk_tail", "black", image=im, mult=BK, rim=0.45), im)
        size = (float(tail_sheet(sd).hem_arc[-1]), 0.76)
        _hanging(ctx, "tail" + n, tail, sd, (TAIL.top, TAIL.foot), black, size, 0.0030)
        zn = np.linspace(*OTAIL, 8)
        ps = body(
            phi=rad(xphi(np.interp(zn, [0.69, 0.80, 1.16], [0.05, 0.043, 0.014]), zn, 0.047, True)) * sd,
            z=zn,
            d=0.047,
            e=0.004,
        )[0]
        _ = ctx.chain("otail" + n, "hips", ps, stiff=0.15, damp=0.065, wind=0.55, grav=1.0, radius=0.005)
        im = pictures["otail"]
        orange = rl(toon.toon("sk_otail", "orange", image=im, mult=OR), im)
        size = (float(otail_sheet(sd).hem_arc[-1]), 0.50)
        _hanging(ctx, "otail" + n, otail, sd, OTAIL, orange, size, 0.0024)
        _short_ends(ctx, wares, sd, n)
        # loops
        root = np.array([sd * 0.009, 0.0555, 1.186])
        tip = np.array([sd * 0.069, 0.0455, 1.178])
        q = np.linspace(0, 1, 4)[:, None]
        nodes = root * (1 - q) + tip * q
        _ = ctx.chain("bow" + n, "spine", nodes, stiff=0.70, damp=0.12, wind=0.40, grav=0.4, radius=0.008)
        loop(
            q=wares.bows,
            arr=root,
            ax=tip - root,
            n=(0, 1, 0.12),
            w0=0.0150,
            w1=0.0275,
            wfn=_held(ctx, "bow" + n),
            h0=0.001,
            h1=0.022,
            seed=21 + sd,
            crease=0.0055,
            conc=0.007,
            rows=38,
            knot=Knot(0.0128, 0.0026, 0.34),
        )
    _bow_knot(wares)

def _bow_knot(wares: Wares) -> None:
    """a band of the same cloth, laid in three folds round the middle, a gold cord along both edges"""
    ws = [("hips", 0.35), ("spine", 0.65)]
    m, k = 25, 48
    x = np.linspace(-1, 1, m)
    a = np.arange(k) * 2 * np.pi / k
    rb = 1 - 0.10 * np.exp(-((x / 0.42) ** 2)) - 0.16 * ss(0.80, 1.0, np.abs(x))
    lay: F64 = 0.0011 * np.cos(x * 2 * np.pi * 1.5)[:, None] * (0.7 + 0.3 * np.sin(a * 2 + 0.7))[None]
    lay = lay + 0.0006 * np.sin(a * 3 + x[:, None] * 2.2) * (1 - x[:, None] ** 2)
    lay = lay * (1 - ss(0.62, 0.80, np.abs(x)))[:, None]
    ry, rz = 0.0148 * rb[:, None] + lay, 0.0212 * rb[:, None] + lay
    c = np.array([0, 0.0575, 1.186])

    def ring(x: float, y: float | F64, z: float | F64) -> F64:
        return np.stack([np.full(k, x), c[1] + y * np.cos(a), c[2] + z * np.sin(a)], -1)

    vs = np.concatenate(
        [
            # both ends are turned in, the loops come out from under them
            *(ring(0.0142 * -1 * i, ry[0] * f, rz[0] * f) for i, f in ((0.72, 0.60), (0.90, 0.80))),
            *(ring(x[i] * 0.0142, ry[i], rz[i]) for i in range(m)),
            *(ring(0.0142 * i, ry[-1] * f, rz[-1] * f) for i, f in ((0.90, 0.80), (0.72, 0.60))),
        ]
    )
    n = len(vs) // k
    fs = _rings(n, k)
    f0 = fs[(n // 2) * k]
    if _normal(vs, f0) @ (vs[f0[0]] - c) <= 0:
        fs = _turned(fs)
    wares.bows.add(vs, fs, ws, uv=np.full((len(vs), 2), (0.21, 0.5)))
    for x_ in (-0.0112, 0.0112):
        r = look(x_ / 0.0142, x, rb)
        wares.gold.add(*hoop(ring(x_, 0.0148 * r + 0.0005, 0.0212 * r + 0.0005), 0.0016, 8, (1.0, 0, 0)), ws)

def _short_ends(ctx: Ctx, wares: Wares, sd: int, n: str) -> None:
    """short ends of the bow: over the long tails, the black end over the orange one"""

    def lean(y: float) -> float:
        return 1 - 0.16 * (1 + y * sd) / 2

    def hang(name: str, xs: Sequence[float], zs: Sequence[float], o: float) -> Hold:
        _ = ctx.chain(name, "hips", _bow_end(5, xs, zs, sd, o)[0], 0.32, 0.09, wind=0.45, grav=0.8, radius=0.005)
        return _held(ctx, name)

    xs, zs, o = (0.009, 0.026, 0.041), (1.170, 1.128, 1.090), 0.0150
    held = hang("bow_end" + n, xs, zs, o)
    cs, ns = _bow_end(10, xs, zs, sd, o, 0.0042)
    ribbon(
        q=wares.bows,
        cs=cs,
        ns=ns,
        w=np.interp(np.linspace(0, 1, 10), [0, 0.5, 1], (0.006, 0.012, 0.0160)),
        wfn=held,
        end=lean,
        ripple=lambda y, t: 0.003 * np.sin(y * 4) * np.clip(t * 1.5, 0, 1),
        rows=12,
        sewn="tail",
    )
    xs, zs, o = (0.011, 0.036, 0.059), (1.168, 1.122, 1.077), 0.0105
    held = hang("bow_oend" + n, xs, zs, o)
    cs, ns = _bow_end(14, xs, zs, sd, o, 0.0024)
    tongue(
        q=wares.ends,
        cs=cs,
        ns=ns,
        w=np.interp(np.linspace(0, 1, 14), [0, 0.5, 1], (0.006, 0.011, 0.0140)),
        wfn=held,
        end=lean,
        folds=((-0.50, 0.30, 0.0026), (0.12, 0.24, 0.0018), (0.64, 0.24, 0.0024)),
        rows=16,
    )

def _held(ctx: Ctx, chain: str) -> Hold:
    return lambda t: ctx.chain_w(chain, t)

def _hanging(
    ctx: Ctx,
    chain: str,
    net: Woven,
    sd: int,
    reach: tuple[float, float],
    m: bpy.types.Material,
    size: tuple[float, float],
    outline: float,
) -> None:
    """one of the tails, net is her left one, her right one is its mirror image: it hangs on its chain from reach[0] to
    reach[1]; size of its picture in metres"""
    _ = ctx.mesh(
        name="sk_" + chain,
        v=net.points if sd > 0 else net.points * np.array([-1, 1, 1]),
        fs=net.faces if sd > 0 else net.faces[:, ::-1],
        mats=[m, m],
        weights=ctx.chain_w(chain, (reach[0] - net.z) / (reach[0] - reach[1])),
        uv=np.stack([net.u / size[0], net.v / size[1]], 1),
        outline=outline,
        normals="keep",
        mat_idx=net.mat,
        thick_w=net.drawn(),
        fine=0,
    )

def _bow_end(k: int, xs: Sequence[float], zs: Sequence[float], sd: int, o: float, up: float = 0.0) -> tuple[F64, F64]:
    """path and normals of a short end of the bow, k points; from its middle on it lies `up` higher"""
    ps: list[F64] = []
    ns: list[F64] = []
    for t in np.linspace(0, 1, k):
        z = float(np.interp(t, [0, 0.5, 1], zs))
        phi = rad(float(xphi(float(np.interp(t, [0, 0.5, 1], xs)), z, 0.05, True))) * sd
        p, n = body(phi, z, 0.046, o + up * ss(0, 0.5, t))
        ps.append(p)
        ns.append(n)
    return np.stack(ps), unit(np.stack(ns) + np.array([0, 0, 0.3]))

# ================================================================ boots and legs (left side, mirrored for the right)
from common import upper_surface as bootform

# 一站同时定脚背 YZ、鞋底/筒后 YZ 及半宽。十分之一毫米格保留鞋尖和弓腰刻度。
_LAST_RAILS = np.array([
    (-1068, 240, -1068, 165, 45), (-1035, 345, -1030, 118, 170),
    (-945, 450, -920, 108, 292), (-800, 530, -760, 108, 375),
    (-635, 585, -550, 108, 403), (-490, 635, -300, 115, 398),
    (-395, 715, -60, 160, 375), (-310, 835, 170, 300, 350),
    (-230, 965, 410, 500, 338), (-160, 1095, 680, 650, 334),
    (-100, 1230, 915, 770, 332), (-50, 1380, 1030, 980, 326),
    (-10, 1540, 1010, 1240, 318), (15, 1720, 940, 1480, 310),
    (25, 1980, 895, 1830, 312), (10, 2380, 900, 2350, 345),
    (-20, 2880, 920, 2850, 380), (-40, 3250, 930, 3250, 400),
], dtype=float) / 10000.
_LAST_RAILS[:, 4] *= .955
BX: Final[float] = .044


def _section_powers(k, sine):
    # 外底和腰窝趋方，鞋头向上略收。满帮段按原方位角改半径，横穿的带面没有折角。
    low = np.clip((8 - k) / 3, 0, 1) * (sine < 0)
    degree = 2 + 2.*ss(10.6, 7.4, k)*(sine < 0) - .18*ss(7, 5, k)*(sine > 0)
    return lerp(1., .55, low), lerp(1., .80, low), degree


_LAST = bootform.RailLast(_LAST_RAILS, BX, _section_powers)
boot_skin = bootform.Surface(lambda k, a: _LAST.point(k, a, ss(.2, 2.6, k)),
                             len(_LAST_RAILS) - 1, (.06, .7), extend=.1, normalize=unit)


def heel_top() -> F64:
    outline = _heel_outline(np.linspace(0, 2*np.pi, 33)[:-1], .025, (.044 + .103)/2, (.103 - .044)/2, .34)
    return np.column_stack((outline, _seat(outline[:, 1])))

def _seat(y: F64) -> F64:
    """height of the line on which the heel meets the sole"""
    return np.interp(y, [0.044, 0.068, 0.0915, 0.103], [0.0520, 0.0655, 0.0790, 0.0935]) + 0.0010

def heel_line() -> list[tuple[float, float]]:
    """heel top outline as (angle, section) on the leather, outer half"""
    h = heel_top()
    h = h[h[:, 0] >= BX - 1e-6]
    h = h[np.argsort(h[:, 1])]
    k, a = np.meshgrid(np.linspace(6.5, 12.5, 121), np.linspace(-90, 40, 131), indexing="ij")
    p = _LAST.point(k, a)
    out: list[tuple[float, float]] = []
    for q in h:
        i = np.argmin(((p - q) ** 2).sum(-1))
        out.append((round(float(a.ravel()[i]), 2), round(float(k.ravel()[i]), 3)))
    return out

def boot_info() -> tuple[F64, F64, skirt_boot.BootInfo]:
    """numbers of the sections the leather is painted for, the way along the boot at each of them, both for the
    painter"""
    ka: F64 = np.r_[np.linspace(0, 2, 6)[:-1], np.linspace(2, 13, 34)[:-1], np.linspace(13, 17, 8)]
    rail = bootform.stations(_LAST_RAILS, ka)
    ls = lengths((rail[:, :2] + rail[:, 2:4])/2)
    turn = np.linspace(-90, 270, 120)
    rings = _LAST.point(ka[:, None], turn)
    girth = np.linalg.norm(np.diff(rings, axis=1), axis=2).sum(axis=1)
    return (
        ka,
        ls,
        skirt_boot.BootInfo(
            ka=[round(float(q), 4) for q in ka],
            way=[round(float(q), 5) for q in ls],
            girth=[round(float(q), 5) for q in girth],
            heel=heel_line(),
        ),
    )

class _BootPictures(NamedTuple):
    leather: str
    heel: str
    sole: str
    lace: str

def boot_tex(info: skirt_boot.BootInfo) -> _BootPictures:
    """leather, heel, edge of the sole, braided lace: painted by skirt_boot.py"""
    by = skirt_boot.__file__
    return _BootPictures(
        leather=tex("boot", lambda p: skirt_boot.tex_boot(info, p), told(info), by),
        heel=tex("heel", skirt_boot.tex_heel, source=by),
        sole=tex("sole", skirt_boot.tex_sole, source=by),
        lace=tex("lace", skirt_boot.tex_lace, source=by),
    )

def outw(vs: F64, fs: Faces) -> Faces:
    """winding that points outwards (signed volume)"""
    c = vs.mean(0)
    vol = 0.0
    for f in fs:
        for k in range(1, len(f) - 1):
            a: F64 = vs[f[k]] - c
            b: F64 = vs[f[k + 1]] - c
            vol += (vs[f[0]] - c) @ np.cross(a, b)
    return fs if vol > 0 else _turned(fs)

# y and z of the joint at the ball of the foot: from here back the sole lifts off the floor. The boot bends here
# (bones toe.L/R, turned by anim.py)
TOE: Final[tuple[float, float]] = (-0.052, 0.012)

def toe_share(vs: F64) -> F64:
    """how much of a point of the boot belongs to the front of the foot. Under the sole the change is short and lies
    behind the joint, so nothing is pressed into the floor; over the instep it is spread as far as the leather is that
    folds there"""
    u = ss(TOE[1], 0.058, vs[:, 2])
    a = lerp(TOE[0] - 0.0015, -0.079, u)
    b = lerp(TOE[0] + 0.0310, -0.030, u)
    return 1 - ss(0, 1, (vs[:, 1] - a) / (b - a))

def vamp_folds(kk: F64, aa: F64) -> F64:
    """height of the folds that the leather throws over the joint when the boot is bent (shape key BEND): three
    valleys across the vamp, wide apart on top, running together at the sides towards the place where the sole bends;
    sharp at the bottom, round between them, the middle one deepest, none like the other"""
    y, yb = np.moveaxis(bootform.stations(_LAST_RAILS[:, (0, 2)], kk), -1, 0)
    u = np.clip((1 - np.sin(rad(aa))) / 1.75, 0, 1)
    s = lerp(y, yb, u * 0.55)
    h = 0 * s
    for c, w, d, e, sk in (
        (-0.0672, 0.0044, 0.0021, 0.62, 0.0010),
        (-0.0560, 0.0050, 0.0032, 0.80, -0.0008),
        (-0.0440, 0.0047, 0.0025, 0.70, 0.0012),
    ):
        m = lerp(c, -0.0455, u**1.25) + sk * np.sin(rad(aa) * 2 + c * 900)
        f = np.clip(1 - (u / e) ** 2.2, 0, 1)
        g = (s - m) / (w * (1 - 0.35 * u))
        # a ridge on both sides of every valley
        h = h - d * f * np.exp(-(np.abs(g) ** 1.3)) + 0.55 * d * f * np.exp(-(((np.abs(g) - 1.75) / 0.75) ** 2))
    return h * ss(0.98, 0.72, u)

def bend_drive(rig: bpy.types.Object, key: bpy.types.ShapeKey, n: str) -> None:
    """BEND follows the angle of the toe bone: 1 at 33 degrees"""
    u = skeleton(rig).bones["toe." + n].matrix_local.to_3x3()
    d = driver(key, "value")
    turns: tuple[tuple[str, Literal["ROT_X", "ROT_Z"]], ...] = (("p", "ROT_X"), ("q", "ROT_Z"))
    for v_, ch in turns:
        v = d.variables.new()
        v.name = v_
        v.type = "TRANSFORMS"
        g = v.targets[0]
        g.id = rig
        g.bone_target = "toe." + n
        g.transform_type = ch
        g.transform_space = "LOCAL_SPACE"
        g.rotation_mode = "SWING_TWIST_Y"
    d.expression = f"min(1,max(0,-({u[0][0]:.4f}*p+{u[0][2]:.4f}*q)/.576))"

# The seams of the upper as (degrees from the instep, section): skirt_boot.py paints shade and stitches at these places
# half width of the opening over the tongue and outer edge of the lace panel, here as (section, degrees)
TONGUE: Final[Course] = (
    (5.9, 0.5),
    (5.95, 0.9),
    (6.03, 5.0),
    (6.15, 9.0),
    (6.35, 11.8),
    (7.0, 14.6),
    (9.0, 16.5),
    (14.0, 19.0),
    (17.2, 19.0),
)
FACING: Final[Course] = ((5.5, 61.0), (6.6, 60.0), (8.0, 54.0), (10.0, 47.0), (12.5, 43.0), (17.2, 41.0))
# front edge of the lace panel
LOBE: Final[Course] = ((0, 6.0), (8, 5.79), (20, 5.56), (42, 5.75), (60, 6.6), (66, 6.95))
VAMP: Final[Course] = ((0, 6.25), (40, 6.4), (60, 6.6), (82, 6.9), (110, 7.2), (134, 7.0), (160, 6.4), (180, 6.2))
# sections of the band round the top and of the eyelets
TOP_BAND: Final[float] = 16.32
EYELETS: Final[F64] = np.linspace(6.35, 15.6, 11)
MM: Final[float] = 1e-3

class Break(NamedTuple):
    """A fold that walking has left in the ankle: its line as (angle, section), depth and width in metres."""

    line: Course
    depth: float
    width: float

# They run from under the lace panel to the heel on the outer side; past 90 degrees it is the inner side; the last one
# goes round the back above the counter. No boot is worn like the other one
BREAKS: Final[dict[str, tuple[Break, ...]]] = {
    "L": (
        Break(((62, 9.2), (44, 9.1), (22, 8.95), (-8, 9.45), (-36, 10.45)), 0.0017, 0.0042),
        Break(((62, 10.7), (46, 10.5), (20, 10.25), (-10, 10.85), (-44, 11.8)), 0.0021, 0.0050),
        Break(((62, 12.55), (47, 12.4), (24, 12.15), (0, 12.6), (-20, 13.1)), 0.0013, 0.0044),
        Break(((118, 10.15), (136, 10.0), (160, 9.85), (190, 10.4), (220, 11.3)), 0.0017, 0.0047),
        Break(((118, 11.9), (133, 11.8), (156, 11.6), (180, 12.0), (202, 12.7)), 0.0014, 0.0044),
        Break(((-150, 14.8), (-118, 14.6), (-90, 14.78), (-62, 14.6), (-30, 15.0)), 0.0011, 0.0046),
    ),
    "R": (
        Break(((62, 9.75), (44, 9.6), (18, 9.45), (-14, 10.05), (-46, 11.2)), 0.0020, 0.0048),
        Break(((62, 11.75), (46, 11.55), (24, 11.3), (0, 11.7), (-22, 12.35)), 0.0015, 0.0045),
        Break(((118, 9.35), (136, 9.2), (158, 9.05), (184, 9.5), (210, 10.3)), 0.0014, 0.0043),
        Break(((118, 10.95), (134, 10.8), (158, 10.6), (188, 11.15), (222, 12.1)), 0.0019, 0.0049),
        Break(((118, 12.9), (132, 12.75), (152, 12.6), (172, 12.95)), 0.0010, 0.0042),
        Break(((-138, 15.05), (-108, 14.75), (-80, 14.85), (-48, 15.2)), 0.0012, 0.0046),
    ),
}

# section of a seam at the degrees from the instep
type Seam = Callable[[F64], F64]

def boot_side(a: float | F64) -> F64:
    """degrees away from the instep, 0 front .. 180 sole or back"""
    return np.abs((np.asarray(a, float) + 90) % 360 - 180)

def boot_curve(course: Course, x: F64) -> F64:
    """smooth curve through the points of the course, held at its ends"""
    t = np.array(course, float)
    return PchipInterpolator(t[:, 0], t[:, 1], extrapolate=False)(np.clip(x, t[0, 0], t[-1, 0]))

def boot_cap(angle: F64) -> F64:
    """seam of the toe cap: section at s degrees from the instep"""
    s = boot_side(angle)
    return 3.55 - np.where(s < 90, np.abs(np.sin(rad(s))), 1.0) ** 2.2 - 0.002 * np.maximum(0, s - 90)

def boot_vamp(angle: F64) -> F64:
    """seam where the quarters lie over the vamp"""
    return boot_curve(VAMP, boot_side(angle))

def _pressed(d: F64, depth: float, rows: Sequence[float]) -> F64:
    """how far rows of stitches, at these distances from an edge, press the leather in"""
    h = np.zeros(np.shape(d))
    for q in rows:
        h = h + depth * np.exp(-(((d - q) / 0.00055) ** 2))
    return h

def boot_lap(d: F64, t: float, rows: Sequence[float] = (0.0021, 0.0043)) -> F64:
    """height of a piece of leather of thickness t whose turned edge lies at d = 0: a round shoulder, pressed in where
    the rows of stitches run"""
    e = np.clip(d / (0.95 * t), 0, 1)
    h = t * np.sqrt(1 - (1 - e) ** 2) - np.where(d < 0, 0.00012 * np.exp(-((d / 0.0008) ** 2)), 0)
    return h - _pressed(d, 0.24 * t, rows)

def _ankle_relief(foot: str):
    """同一只靴的鞋面、盖片、跟杯共用六条真实曲面折痕及最近点索引。"""
    tracks = []
    for line, depth, width in BREAKS[foot]:
        q = bootform.spline(line, 400, scale=(1., 30.), samples=1200)
        tree = cKDTree(boot_skin(q[:, 1], q[:, 0]))
        u = np.arange(len(q)) / (len(q) - 1)
        fade = np.sin(np.pi*u)**1.2 if line[0][0] < 0 else ss(0, .30, u)*(1 - ss(.42, 1, u))
        tracks.append((tree, q[:, 1], depth*fade, width))

    def relief(k: F64, a: F64) -> F64:
        ps = boot_skin(k, a).reshape(-1, 3)
        h = np.zeros(len(ps))
        for tree, sections, amount, width in tracks:
            d, j = tree.query(ps)
            x = d*np.where(k.ravel() > sections[j], 1., -1.)/width
            h += amount[j]*(-1.25*np.exp(-(x*x))
                            + (.42 + .10*np.tanh(x))*np.exp(-((np.abs(x) - 1.6)**2)))
        return h.reshape(k.shape)

    return relief


def boot_height(k: F64, a: F64, relief: Callable) -> F64:
    """height of the leather that is cut in one with the last: vamp, toe cap over it, quarters over the vamp, the
    tongue lying deeper between them, a strip over the back seam, the band round the top"""
    s = boot_side(a)
    tg = (1 - ss(-0.5, 5, s - boot_curve(TONGUE, k))) * ss(5.8, 6.15, k)
    dc, _ = boot_skin.seam(boot_cap, k, a, .05)
    dq, _ = boot_skin.seam(boot_vamp, k, a, .05)
    h = boot_lap(-dc, 0.0008)
    h = h + boot_lap(dq, 0.0008) * ss(44, 54, s) * (1 - tg)
    db = (180 - s) * boot_skin.across(k, a)
    h = h + (0.0006 * (1 - ss(0.0024, 0.0032, db)) - 0.0003 * np.exp(-((db / 0.0006) ** 2))) * ss(8.0, 9.0, k)
    h = h - 0.0006 * tg
    # the laces press the tongue in, between them it swells
    e = np.exp(-(((((k - 6.35) / 0.925 + 0.5) % 1 - 0.5) / 0.20) ** 2))
    h = h - 0.00030 * e * tg * ss(6.6, 7.4, k)
    band = boot_lap((k - TOP_BAND) * 0.040, 0.0006, (0.0066,))
    return h + band * (1 - tg) + relief(k, a) * (1 - 0.8 * tg) * (1 - 0.5 * ss(165, 178, s))

def boot_bend(k: F64, a: F64) -> F64:
    """the folds of BEND end in front of the laces: these lie on calm leather"""
    return vamp_folds(np.minimum(k, 17), a) * (1 - ss(5.85, 6.25, k))

PANEL: Final[float] = 0.00170  # height of the lace panel above the last

def boot_eye(k: float | F64) -> F64:
    """degrees from the instep to the eyelets"""
    return np.asarray(np.interp(k, [6, 9, 14, 16], [19.0, 22.0, 25.0, 25.0]) + 1.5)

@final
class BootNet:
    """同侧各裁片共用折痕和皮面图。凸件按基底赋权，卷边与鞋尖保留弯折态。"""

    def __init__(self, ka: F64, way: F64, relief=None) -> None:
        self.relief = relief
        self.ka: F64 = ka
        self.way: F64 = way
        self.points: list[F64] = []
        self.faces: Faces = []
        self.uvs: list[F64] = []
        self.mats: list[int] = []
        self.under: list[F64] = []
        self.bent: list[F64] = []
        self.shade: list[F64] = []
        self.lines: list[F64] = []
        self.n: int = 0

    def add(
        self,
        vs: F64,
        fs: Faces,
        uv: F64,
        under: F64 | None = None,
        bent: F64 | None = None,
        mat: int | Sequence[int] = 0,
        dk: float | F64 = 0.0,
        line: float | F64 = 1.0,
    ) -> None:
        """uv per vertex or per corner; under = points of the last below the vertices: the weights are taken there, so a
        raised piece moves exactly like the leather under it; bent = the vertices when the boot is bent"""
        n = len(vs)
        self.points.append(vs)
        self.under.append(vs if under is None else under)
        self.bent.append(vs if bent is None else bent)
        self.shade.append(np.broadcast_to(np.asarray(dk, float), (n,)))
        self.lines.append(np.broadcast_to(np.asarray(line, float), (n,)))
        self.uvs.append(uv[np.array([i for f in fs for i in f])] if len(uv) == n else uv)
        self.faces += shifted(fs, self.n)
        self.mats += [mat] * len(fs) if isinstance(mat, int) else mat
        self.n += n

    def patch(self, k: F64, a: F64, h: F64, line=None, drop=(), *, crown=None) -> None:
        # 绘稿上下各留过滤边；圆头、盖片与后套三处均按同一个楦面弧长着色。
        def chart(q, u):
            v = .006 + .988*np.interp(q, self.ka, self.way)/self.way[-1]
            return np.stack((u, v), -1)

        points, faces, uv, under, bent = bootform.raised_panel(
            boot_skin, k, a, h, flex=boot_bend, chart=chart, seam=-90., period=360., holes=drop, crown=crown)
        ink = 1. if line is None else np.concatenate((line, np.repeat(line[-1:], len(k) - len(line), 0))).ravel()
        self.add(points, faces, uv, under, bent, line=ink)

    def out(
        self,
        ctx: Ctx,
        name: str,
        mats: bpy.types.Material | list[bpy.types.Material],
        weights: Callable[[F64], Weights],
        sd: int,
        outline: float,
        sharp: float | None = None,
    ) -> bpy.types.Object:
        """sd: 1 as it is, -1 mirrored"""
        uv = np.concatenate(self.uvs)
        if sd < 0:
            ends = np.cumsum([0] + [len(f) for f in self.faces]).tolist()
            uv = np.concatenate([uv[a:b][::-1] for a, b in pairwise(ends)])
        o = ctx.mesh(
            name=name,
            v=np.concatenate(self.points) * np.array([sd, 1, 1.0]),
            fs=self.faces if sd > 0 else _turned(self.faces),
            mats=mats,
            weights=weights(np.concatenate(self.under)),
            uv=uv,
            outline=outline,
            normals="keep",
            mat_idx=self.mats,
            thick_w=np.concatenate(self.lines),
            sharp=sharp,
            fine=0,
        )
        dark(o, np.concatenate(self.shade))
        return o

    def bend_key(self, o: bpy.types.Object, sd: int) -> bpy.types.ShapeKey:
        _ = o.shape_key_add(name="Basis", from_mix=False)
        key = o.shape_key_add(name="BEND", from_mix=False)
        at: F64 = np.concatenate(self.bent) * np.array([sd, 1, 1.0])
        bl.fill(key.data, "co", at.astype(np.float32).ravel())
        key.value = 0.0
        return key

def boot_ink(d: F64) -> F64:
    """width of the ink at the distance d from the edge of a piece: the hull of a step of one millimetre would only draw
    scraps of a line there"""
    return 0.12 + 0.88 * ss(0.0016, 0.0070, d)

def boot_upper(net: BootNet) -> None:
    """vamp, toe cap, quarters and tongue in one net: its rows run along the toe cap and the vamp seam, its columns
    stand close together at the back seam"""
    nh = 50
    j = np.arange(2 * nh)
    r = np.minimum(j, 2 * nh - j)  # column number, from the back seam to the instep
    a0 = np.interp(r, [0, 13, nh], [180.0, 124.0, 0.0])  # round the foot: few under the sole
    sign = np.where(j <= nh, -1, 1)

    def at(seam: Seam) -> Callable[[float], F64]:
        """sections of the row that runs beside a seam, d millimetres behind it"""
        angle = 90 + sign*a0
        q, m = seam(angle), boot_skin.seam(seam, 0.*a0, angle, .05)[1]
        return lambda d: q + MM * d / m

    cap, vamp = at(boot_cap), at(boot_vamp)
    # millimetres from the seam of the cap, from that of the vamp, from the band round the top
    by_cap = [-5.2, -4.3, -3.4, -2.7, -2.1, -1.5, -0.8, -0.4, -0.15, -0.04, 0.05, 0.8, 2.0]
    by_vamp = [-1.6, -0.6, -0.04, 0.0, 0.04, 0.15, 0.35, 0.8, 1.5, 2.1, 2.7, 3.5, 4.3, 5.2]
    by_band = [-1.2, -0.05, 0.04, 0.15, 0.6, 2.0, 5.0, 6.0, 6.6, 7.2, 9.0, 13.0, 18.0, 23.0]
    k0, k1, k2, k3 = cap(by_cap[0]), cap(by_cap[-1]), vamp(by_vamp[0]), vamp(by_vamp[-1])
    rows = [k0 * q / 1.95 for q in (0, 0.05, 0.14, 0.27, 0.42, 0.58, 0.75, 0.92, 1.09, 1.26, 1.43, 1.60, 1.77)]
    rows += [cap(d) for d in by_cap]
    rows += [lerp(k1, k2, q) for q in np.linspace(0, 1, 27)[1:-1]]
    rows += [vamp(d) for d in by_vamp]
    # the rows behind the seam take over its curve and lose it within the instep, and those of the ankle run along its
    # folds, which climb towards the heel
    s = np.interp(r, [0, 5, 41, 44, nh], [180, 172, 40, 16, 0.0])
    fold = boot_curve(((0, 0.0), (44, 0.0), (68, -0.2), (98, 0.35), (128, 1.2), (180, 1.2)), s)
    rows += [
        q + (k3 - 6.75) * (1 - ss(6.75, 9.0, q)) + fold * np.interp(q, [7.2, 9.6, 11.8, 15.8], [0, 1, 1, 0])
        for q in (
            *np.linspace(6.75, 8.4, 13)[1:],
            *np.linspace(8.4, 13.4, 40)[1:],
            *np.linspace(13.4, TOP_BAND - 0.12, 20)[1:],
        )
    ]
    rows += [TOP_BAND + MM * d / 0.040 + 0 * a0 for d in by_band]
    k = np.array(rows)
    # up the shaft: close beside the back seam, few under the lace panels
    back_seam: F64 = (
        180
        - MM * np.array([0, 1.1, 2.2, 2.7, 3.2, 4.2]) / boot_skin.across(np.clip(k, 8, 17), np.full_like(k, -90.0))[:, :1]
    )
    shaft = np.stack([np.interp(r, [*range(6), 41, 44, nh], [*b, 40.0, 16.0, 0.0]) for b in back_seam])
    a = 90 + sign * lerp(a0, shaft, ss(7.6, 9.2, k))
    h = boot_height(k, a, net.relief)
    # the edge is turned in over the thickness of the leather and goes down inside; the tongue stands a little higher
    tg = 1 - ss(21, 30, boot_side(a[-1]))
    rs, ho = lerp(0.0015, 0.0009, tg), lerp(0.0014, -0.0006, tg)
    kt: F64 = 17 - rs / 0.040 + 0.11 * tg
    k[-3:] = lerp(k[-4], kt, np.array([0.33, 0.66, 0.9])[:, None])
    t = rad(np.linspace(0, 180, 9))[:, None]
    ins = MM * np.array([4, 14, 30, 48.0])[:, None]
    a = np.concatenate([a, np.repeat(a[-1:], 13, 0)])
    k = np.concatenate([k, kt + rs * np.sin(t) / 0.040, kt - ins / 0.040])
    h = np.concatenate([h, ho - rs + rs * np.cos(t), ho - 2 * rs + 0 * ins])
    toe = bootform.Crown((.10, .36, .68), join=1.15, axis=1, direction=-1, follow=0,
                          clearance=.0002, tangent=1.05, uv=(.5, .006))
    net.patch(k, a, h, crown=toe)

def panel_height(k: F64, a: F64, d: F64, lo: F64, relief: Callable) -> F64:
    """height of the lace panel at the distance d from its edge, which goes down to lo"""
    e = boot_lap(d, 0.0009, ()) / 0.0009
    seam = (boot_curve(FACING, k) - boot_side(a)) * boot_skin.across(k, a)
    hi = PANEL + 0.45 * relief(k, a) + boot_lap((k - TOP_BAND) * 0.040, 0.0006, (0.0066,))
    hi = hi - _pressed(seam, 0.00022, (0.0021, 0.0043))
    return lerp(lo, hi, e)

@final
class _Facing:
    """The course of the columns of a lace panel, g: 1 on the outer, -1 on the inner side: rows that round its turned
    edges, one column at each side of the eyelets."""

    def __init__(self, g: int) -> None:
        self.g: int = g
        # millimetres from the edge
        self.out: F64 = np.array([5.1, 4.3, 3.5, 2.7, 2.1, 1.5, 0.9, 0.4, 0.15, 0.04, 0.0])
        self.inn: F64 = np.array([0.0, 0.04, 0.15, 0.4, 0.9, 1.7])
        self.eye: int = 8  # column on the inner side of the eyelets
        self.between: int = 5
        self.nc: int = self.eye + 2 + self.between + 11

    def degrees(self, k: F64) -> F64:
        """degrees from the instep; k: section of every column"""

        def m(k: F64, s: F64) -> F64:
            return boot_skin.across(k, 90 - self.g * s)

        i, o, e = boot_curve(TONGUE, k)[:6], boot_curve(FACING, k)[-11:], boot_eye(k)
        c0, c1 = i + MM * self.inn / m(k[:6], i), o - MM * self.out / m(k[-11:], o)
        at = slice(self.eye, self.eye + 2)
        e = e[at] + MM * HOLE * np.array([-1, 1]) / m(k[at], e[at])
        n = self.between
        return np.concatenate(
            [
                c0,
                lerp(float(c0[-1]), float(e[0]), np.array([1, 2]) / 3),
                e,
                lerp(float(e[1]), float(c1[0]), np.arange(1, n + 1) / (n + 1)),
                c1,
            ]
        )

    def per(self, k: float) -> float:
        """metres per section along the row of eyelets"""
        two = boot_skin(np.array([k - 0.05, k + 0.05]), 90 - self.g * boot_eye(k))
        return float(np.linalg.norm(np.diff(two, axis=0))) * 10

HOLE: Final[float] = 1.3  # millimetres: half the cell that is left out under an eyelet

def boot_panel(net: BootNet, g: int) -> None:
    """one of the two pieces of leather that carry the eyelets, a thickness above everything else; g: outer or inner
    side. Under every eyelet one cell is left out"""
    way = _Facing(g)
    nc, ne = way.nc, way.eye
    arc = np.array([0, 0.04, 0.15, 0.4, 0.9, 1.5, 2.1, 2.9])
    x, y = np.array(LOBE, float).T
    front_edge = CubicSpline(x, y, bc_type="natural")

    def lobe(s: F64) -> F64:
        return front_edge(np.clip(s, 0, 66))

    rows: list[F64] = []
    for d in arc:
        k = np.full(nc, 5.9)
        for _ in range(12):
            s = way.degrees(k)
            scale = boot_skin.seam(lambda a: lobe(boot_side(a)), 0*s, 90 - g*s, .05)[1]
            k = lerp(k, lobe(s) + MM*d/scale, .6)
        rows.append(k)
    q0 = float(rows[-1][ne : ne + 2].mean())
    q, omitted = bootform.pierced_rows(q0, TOP_BAND - .08, EYELETS, MM*HOLE, .0033, way.per)
    cells = [(len(arc) - 1 + i, ne) for i in omitted]
    by_band = np.array([-0.05, 0.04, 0.15, 0.6, 2.0, 5.0, 6.0, 6.6, 7.2, 9.0, 13.0, 18.0, 22.0])
    q += (TOP_BAND + MM * by_band / 0.040).tolist()
    # above the lobe the rows run level, at the lobe they follow its curve
    last = rows[-1]
    rows += [np.where(x < 8.1, last + (x - q0) * (8.1 - last) / (8.1 - q0), x) for x in q[1:]]
    k = np.array(rows)
    a = np.array([90 - g * way.degrees(row) for row in k])
    ps = boot_skin(k, a)
    d, _ = cKDTree(np.concatenate([ps[0], ps[:, 0], ps[:, -1]])).query(ps.reshape(-1, 3))
    # the nearest edge by its points, then the exact offset where the rows and columns know it
    d = d.reshape(k.shape)
    d[: len(arc)] = np.minimum(d[: len(arc)], MM * arc[:, None])
    d[:, :6] = np.minimum(d[:, :6], MM * way.inn)
    d[:, -11:] = np.minimum(d[:, -11:], MM * way.out)
    lo = np.interp(np.arange(nc), [0, ne, nc - 1], [-0.0011, -0.0003, 0.0003])[None] * np.ones((len(k), 1))
    lo[: len(arc)] = np.minimum(lo[: len(arc)], -0.0003)
    h = panel_height(k, a, d, lo, net.relief)
    # over the edge of the boot
    t = rad(np.linspace(0, 115, 7))[1:, None]
    kt = 17 - 0.0014 / 0.040
    e = np.clip((h[-1] - lo[-1]) / (PANEL + 0.0006 - lo[-1]), 0, 1)
    a = np.concatenate([a, np.repeat(a[-1:], 7, 0)])
    k = np.concatenate([k, np.full((1, nc), kt), kt + (0.0003 + 0.0017 * e) * np.sin(t) / 0.040])
    h = np.concatenate([h, h[-1:], -0.0002 + (h[-1:] + 0.0002) * np.cos(t)])
    net.patch(k, a, h, boot_ink(d), cells)

def boot_counter(net: BootNet) -> None:
    """the stiff piece round the heel, laid over the quarters; the painted rows of stitches run along its edge"""
    # degrees from the back, section: half of the outline, from the breast of the heel round to the back seam
    upper = [(36, 9.3), (47, 10.0), (55.5, 11.0), (56.5, 12.0), (51, 13.0), (40, 13.75), (22, 14.15), (0, 14.25)]
    outline = bootform.spline(upper, 120, samples=1200, scale=(1., 30.))
    lower = bootform.spline([(36, 9.3), (34.5, 9.8), (31, 10.05), (25, 10.4), (13, 10.65), (0, 10.7)],
                            60, samples=1200, scale=(1., 30.))

    def on(q: F64) -> F64:
        return boot_skin(q[:, 1], -90 - q[:, 0])

    def whole(half: F64) -> PchipInterpolator:
        """both halves of a line, by the share 0..1 of the way along it"""
        q = np.concatenate([half, (half * np.array([-1, 1]))[::-1][1:]])
        s = lengths(on(q))
        return PchipInterpolator(s / s[-1], q)

    f, g = whole(outline), whole(lower)
    c = 0.27  # share of the outline that is side, the rest is top
    near = np.array([0, 0.04, 0.15, 0.4, 0.8, 1.4, 2.1, 2.9, 4.0])
    width, height = 72.0, 58.0
    u: F64 = np.concatenate([near / width, np.linspace(float(near[-1]) / width, 0.5, 12)[1:]])
    u = np.concatenate([u, (1 - u)[::-1][1:]])
    v: F64 = np.concatenate([np.linspace(0, 1 - float(near[-1]) / height, 17)[:-1], 1 - near[::-1] / height])
    x = bootform.outlined_panel(f, g, c, u, v)
    k, a = x[..., 1], -90 - x[..., 0]
    d, _ = cKDTree(on(f(np.linspace(0, 1, 6000)))).query(boot_skin(k, a).reshape(-1, 3))
    d = d.reshape(k.shape)
    d[-1] = d[:, 0] = d[:, -1] = 0.0
    h = boot_height(k, a, net.relief) - 0.0003 + boot_lap(d, 0.0012, (0.0017, 0.0039))
    net.patch(k, a, h, boot_ink(d))

LACE: Final[float] = 0.00145  # half the width of the cord

def boot_lace(net: BootNet, k: F64, a: F64, h: F64, r: float | F64 = LACE, dk: float | F64 = 0.0) -> None:
    """a braided cord whose middle runs h above the last at (k, a); flat where it lies on the leather"""
    sec = 8
    base, up = boot_skin.frame(k, a)
    cs = base + up*h[:, None]
    t = unit(np.gradient(cs, axis=0))
    n = unit(up - t*(up*t).sum(1, keepdims=True))
    m = len(cs)
    rs = np.broadcast_to(np.asarray(r, float), (m,))
    tube_ = bootform.cord(cs, np.cross(t, n), n, rs, .80, sec, phase=.5)
    vs = np.concatenate([tube_.reshape(-1, 3), cs[:1] - t[:1]*rs[0]*.5, cs[-1:] + t[-1:]*rs[-1]*.5])
    lattice = bootform.quads(m, sec)
    fs = bootform.corners(lattice, m, sec)
    fs += [((q + 1) % sec, q, m * sec) for q in range(sec)]
    fs += [((m - 1) * sec + q, (m - 1) * sec + (q + 1) % sec, m * sec + 1) for q in range(sec)]
    uv = bootform.uv_grid(lattice, np.arange(sec + 1)/sec, lengths(cs)/.0066)

    def ends(q: F64) -> F64:
        """values of the rings for every vertex"""
        return np.concatenate([np.repeat(q, sec, 0), q[:1], q[-1:]])

    net.add(
        vs=vs,
        fs=outw(vs, fs),
        uv=np.concatenate([uv, np.full((6 * sec, 2), (0.5, 0.5))]),
        under=ends(base),
        dk=ends(np.broadcast_to(np.asarray(dk, float), (m,))),
        line=0.75,
    )

def boot_lacing(cords: BootNet, eyes: BootNet) -> None:
    """The cord goes from eyelet to eyelet. It comes up through the ring, lies on the panel, is drawn tight over the
    edge down to the tongue and crosses there; the ends are tied to a small bow at the top"""
    rows = EYELETS.tolist()
    for k in rows:
        for g in (1, -1):
            a = 90 - g * boot_eye(k)
            base, n = boot_skin.frame(k, a)
            axis = unit(np.cross(n, np.array([1., 0., 0.])))
            vs, fs, _, _ = bootform.rolled_loop(base + n*(PANEL + .0002), axis, np.cross(n, axis),
                                                (.0021, .0021), (.00075, .0006), 16, 6)
            fs = [(p, s, r, q) for p, q, r, s in fs]
            eyes.add(vs, outw(vs, fs), np.full((len(vs), 2), .5), under=np.repeat(base[None], len(vs), 0))
    rest = PANEL + 0.80 * LACE
    on = -0.0006 + 0.85 * LACE

    t = np.r_[0., .025, .055, .095, .15, np.linspace(.22, .78, 11), .85, .905, .945, .975, 1.]
    profile = ((0., .0007, .0015, .0024, .0033, .0046), (-.0002, .0012, .0024, .0030, .0030, rest + .0001))
    widths = ((0., .0015, .003, .006), (.55, .68, .85, 1.))

    def cross(k0: float, k1: float, g: int, over: bool) -> None:
        a = lerp(float(90 - g * boot_eye(k0)), float(90 + g * boot_eye(k1)), t)
        k, h, w, d = bootform.crossed_lacing(
            boot_skin, a, k0, k1, t, guide=90., clearance=.0007, derivative=.5, lift_curve=profile,
            width_curve=widths, transition=lambda x, span: ss(.0038, span, x),
            seat=on + (1.6*LACE if over else 0.), gauge=LACE)
        boot_lace(cords, k, a, h, w, dk=.9*(1 - ss(.0004, .0026, d)))

    for i, (k0, k1) in enumerate(pairwise(rows)):
        for g in (1, -1):
            cross(k0, k1, g, over=(g > 0) == (i % 2 == 0))
    cross(rows[0], rows[0], 1, over=False)
    _shoe_bow(cords)

def _shoe_bow(cords: BootNet) -> None:
    """x to the outer side, z up the shaft, both in mm from the knot, and the height above the last"""
    k0 = 15.95
    mm, mk = float(boot_skin.across(k0, 90.0)) * 1e3, 40.0

    def free(points: F64, n: int, w: float | F64 = LACE) -> None:
        ps = bootform.spline(points, n, samples=1200)
        boot_lace(cords, k0 + ps[:, 1] / mk, 90 - ps[:, 0] / mm, ps[:, 2] * MM, w)

    for g, size in ((1, 1.0), (-1, 0.92)):
        side_ = np.array([g, 1, 1.0])
        loop_ = [
            (0.5, 0, 3.2),
            (4, 2.6, 4.6),
            (9, 4.6 * size, 5.4),
            (15 * size, 3.4, 5.6),
            (18.5 * size, -1.5, 5.0),
            (15 * size, -5.6, 4.6),
            (9, -5.0, 4.4),
            (4, -2.0, 4.2),
            (0.5, 0, 3.4),
        ]
        free(np.array(loop_) * side_, 34)
        tail = [
            (0.5, 0, 3.4),
            (3.4, -4, 5.4),
            (6.0 * size, -11, 5.6),
            (7.2, -19, 5.0),
            (6.4, -27 * size, 5.0),
            (7.4, -33 * size, 5.2),
        ]
        free(np.array(tail) * side_, 22, LACE * np.interp(np.arange(22), [0, 17, 17.5, 21], [1, 1, 0.72, 0.72]))
        k1 = float(EYELETS[-1])
        e = float(90 - (90 - g * boot_eye(k1))) * mm
        from_eye = [
            (e, (k1 - k0) * mk + 0.8, 0.0),
            (e * 0.985, (k1 - k0) * mk + 1.6, 2.6),
            (e * 0.72, (k1 - k0) * mk + 5.0, 3.0),
            (g * 5.5, -3.0, 2.6),
            (g * 0.8, -0.4, 2.6),
        ]
        free(np.array(from_eye), 18)
    knot = [(0.2, 3.0, 2.2), (0.3, 3.1, 4.6), (0.1, 1.4, 6.6), (-0.1, -1.0, 6.7), (-0.3, -2.8, 4.8), (-0.2, -2.8, 2.2)]
    free(np.array(knot), 14, 0.0021)

# profile of the edge of the sole in mm: outwards, down from the top or up from the ground, v on the painted edge
WELT: Final[tuple[tuple[float, float, float], ...]] = (
    (-6.0, 0.7, 1.0),
    (-2.2, 0.35, 0.965),
    (0.35, 0.05, 0.92),
    (1.0, -0.22, 0.88),
    (1.36, -0.75, 0.84),
    (1.36, -1.45, 0.80),
    (1.05, -1.95, 0.77),
    (0.45, -2.20, 0.755),
    (-0.15, -2.45, 0.735),
    (0.40, -2.75, 0.715),
    (0.95, -3.05, 0.69),
    (1.25, -3.6, 0.66),
)
OUTSOLE: Final[tuple[tuple[float, float, float], ...]] = (
    (1.30, 2.6, 0.30),
    (1.15, 1.3, 0.14),
    (0.70, 0.45, 0.06),
    (-0.1, 0.07, 0.02),
    (-1.6, 0.0, 0.0),
)

def boot_sole(net: BootNet) -> None:
    """welt, groove and outsole in one body: a profile that goes round the outline, closed below by rungs from side to
    side"""
    kk = np.linspace(0, 8.9, 420)
    rail = bootform.stations(_LAST_RAILS, kk)
    g = rail[:, 2:4]
    w = rail[:, 4] + np.interp(kk, [0, 1, 3, 6.6], [.0026, .0026, .0020, .0009])
    y = g[:, 0] - np.interp(kk, [0, 0.6, 2.5], [0.0026, 0.0016, 0])
    # under the arch it is drawn in and its edge lies on the leather, up to the breast of the heel, in which it ends
    edge = boot_skin(kk, boot_curve(((5.0, -38), (6.0, -43), (7.0, -48), (8.0, -52.5), (8.9, -56)), kk), 0.0010)
    up = ss(4.8, 6.7, kk)
    w = lerp(w, edge[:, 0] - BX, up) - 0.0060 * ss(8.42, 8.9, kk)
    y = lerp(y, edge[:, 1], up)
    # the tip of the sole is an arc, no matter how the last ends there
    y = np.concatenate([[y[0] - 0.0017, y[0] - 0.0011], y])
    w = np.concatenate([[0.0, w[0] * 0.68], w])
    ls: F64 = np.concatenate([np.zeros(1), np.cumsum(np.hypot(np.diff(y), np.diff(w)))])
    end = float(ls[-1])
    n = 60
    q = end * np.interp(np.arange(n), [0, 16, n - 1], [0, 0.20, 1.0])
    fine = np.linspace(-end, end, 4001)
    raw = np.stack([np.interp(np.abs(fine), ls, w), np.interp(np.abs(fine), ls, y)], 1)
    raw = raw * np.stack([np.sign(fine), np.ones(4001)], 1)
    calm: F64 = gaussian_filter1d(raw, 0.0035 / (fine[1] - fine[0]), axis=0, mode="nearest")
    line = lerp(calm, raw, ss(0.030, 0.050, np.abs(fine))[:, None])

    def at(x: F64) -> F64:
        return np.stack([np.interp(x, fine, line[:, 0]), np.interp(x, fine, line[:, 1])], 1)

    x = np.concatenate([-q[::-1], q[1:]])
    ps = at(x)
    t = unit(at(x + 0.001) - at(x - 0.001))
    ns = np.stack([t[:, 1], -t[:, 0]], 1)
    ns = ns * np.sign((ns * (ps - np.array([0, -0.05]))).sum(1))[:, None]
    k = np.interp(np.abs(x), ls, np.concatenate([np.zeros(2), kk]))
    zt = lerp(0.0118, np.interp(k, kk, g[:, 1]) + 0.0016, ss(2.6, 5.0, k))
    zt = lerp(zt, np.interp(k, kk, edge[:, 2]), ss(4.8, 6.7, k))
    # flat on the floor as far as the joint, then one calm arch up to the breast of the heel
    arch = ((-502, 0), (-400, 7), (-300, 30), (-180, 68), (-60, 114), (170, 252), (410, 462), (485, 529), (660, 660))
    zb = boot_curve([(a * 1e-4, b * 1e-4) for a, b in arch], ps[:, 1])
    f = np.minimum(1.0, (zt - zb) / 0.0080) * (1 - 0.35 * ss(5.5, 7.5, k))
    rings: list[F64] = []
    uv: list[F64] = []
    for profile, z0 in ((WELT, zt), (OUTSOLE, zb)):
        for o, z, v in profile:
            rings.append(np.column_stack([ps + ns * (MM * o * f)[:, None], z0 + MM * z * f]))
            uv.append(np.stack([x / 0.30, np.full(len(x), v)], 1))
    c, m = len(x), len(rings)
    # the sole is laid out across: x of the outline is measured from the middle line of the foot
    vs = np.concatenate(rings) + np.array([BX, 0, 0])
    fs = bootform.corners(bootform.quads(m, c, wrap=False), m, c)
    b = (m - 1) * c
    rungs: Faces = [(j, j + 1, c - 2 - j, c - 1 - j) for j in range(n - 2)]
    rungs.append((n - 2, n - 1, n))
    fs += shifted(rungs, b) + _turned(rungs)
    fs.append(tuple([i * c for i in range(m)] + [i * c + c - 1 for i in range(m)][::-1]))
    net.add(vs, outw(vs, fs), np.concatenate(uv))

def heel_seat(top_: F64) -> F64:
    """the points of the heel top laid on the leather, as (section, angle)"""
    q = boot_skin.project(top_, np.linspace(7.4, 12.5, 160), np.linspace(-170, -10, 161),
                          steps=(.02, .5), limits=(.1, 3.), iterations=12)
    return gaussian_filter1d(q, 2.2, axis=0, mode="wrap")

def _heel_outline(a: F64, hx: float, cy: float, hy: float, p: float) -> F64:
    """straight front whose corners are the sharper the smaller p is, round back"""
    ca, sa = np.cos(a), np.sin(a)
    x = bootform.signed(ca, np.where(sa < 0, p, .72))
    y = bootform.signed(sa, np.where(sa < 0, p, .82))
    return np.stack([BX + hx * x, cy + hy * y], 1)

def boot_heel(net: BootNet) -> None:
    """block heel covered with leather, on three lifts; its top edge is rolled in and lies on the leather all round"""
    n = 96
    # evenly along the outline, starting at the middle of the front; the leather is painted by the angle
    a = np.linspace(-np.pi / 2, 1.5 * np.pi, 4001)
    way = lengths(_heel_outline(a, 0.0250, 0.0735, 0.0295, 0.24))
    a = np.interp(np.linspace(0, float(way[-1]), n + 1), way, a)
    u = (a + np.pi / 2) / (2 * np.pi)
    cy = 0.07175
    top_ = _heel_outline(a[:-1], 0.0250, 0.0735, 0.0295, 0.24)
    foot = _heel_outline(a[:-1], 0.0192, cy, 0.02275, 0.34)
    q = heel_seat(np.column_stack([top_, _seat(top_[:, 1])]))
    # round the back it lies on the counter, not on the quarters
    under_it = np.maximum(boot_height(q[:, 0], q[:, 1], net.relief), 0) + 0.0008 * (q[:, 0] > 9.3)
    hs = np.asarray(gaussian_filter1d(under_it, 2.2, mode="wrap"), float)
    e = unit(np.stack([foot[:, 0] - BX, foot[:, 1] - cy], 1))
    seat = boot_skin(q[:, 0], q[:, 1], hs + 0.0009)
    rows: list[F64] = []
    levels: list[float] = []
    mats: list[int] = []
    ink: list[F64] = []

    def ring(vs: F64, v: float, mat: int | None) -> None:
        """mat: that of the quads down to the ring before it"""
        rows.append(vs)
        levels.append(v)
        ink.append(np.full(n, 0.45 if v < 0.65 and mat != 1 else 1.0))  # calm ink between the lifts
        if mat is not None:
            mats.extend([mat] * n)

    # height and overhang in mm: three rounded lifts with a groove between them
    lift = ((0.05, 0.0), (0.35, 0.35), (1.0, 0.45), (1.55, 0.35), (1.85, 0.0), (2.0, -0.1))
    lifts = [(0.0, -0.9), (0.10, -0.25), (0.45, 0.25), *lift[2:]] + [(z + k, o) for k in (2.1, 4.2) for z, o in lift]
    for i, (z, o) in enumerate(lifts):
        ring(np.column_stack([foot + e * MM * o, np.full(n, MM * z)]), 0.02 + 0.60 * z / 6.2, 0 if i else None)
    ring(np.column_stack([foot, np.full(n, MM * 6.3)]), 0.076, 1)
    for t in (0.03, 0.12, 0.25, 0.4, 0.55, 0.7, 0.82, 0.91, 0.97):
        # waisted a little, as before, and then out to the seat on the leather
        xy = lerp(foot, seat[:, :2], max(0, t - 0.10 * np.sin(np.pi * t)))
        ring(np.column_stack([xy, lerp(0.0063, seat[:, 2], t)]), lerp(0.076, 0.97, t), 1)
    lip = unit(rows[-1] - rows[-2])
    for o, h, v in ((0.0, 0.0009, 0.985), (0.0005, 0.0007, 0.99), (0.0008, 0.0002, 0.995), (0.0007, -0.0006, 1.0)):
        ring(boot_skin(q[:, 0], q[:, 1], hs + h) + lip * o, v, 1)
    vs = np.concatenate(rows)
    lattice = bootform.quads(len(rows), n)
    fs = bootform.corners(lattice, len(rows), n)
    fs.append(tuple(range(n))[::-1])
    uv = bootform.uv_grid(lattice, u, levels).reshape(-1, 4, 2)
    bottom = np.column_stack((np.arange(n)/n, np.zeros(n)))[::-1]
    if outw(vs, fs)[0] != fs[0]:
        fs, uv, bottom = _turned(fs), uv[:, ::-1], bottom[::-1]
    corners = np.concatenate((uv.reshape(-1, 2), bottom))
    net.add(vs, fs, corners, mat=[*mats, 0], line=np.concatenate(ink))

@dataclass(frozen=True, slots=True)
class Leathers:
    """Materials of the removable boots."""

    boot: bpy.types.Material
    sole: bpy.types.Material
    heel: bpy.types.Material
    lace: bpy.types.Material

def leathers(tx: _BootPictures) -> Leathers:
    from common import toon

    le = (0.73, 0.63, 0.60)
    bm = toon.toon(
        name="sk_boot",
        base="boot",
        image=tx.leather,
        mult=le,
        spec=0.75,
        spec_col="#FFFBF6",
        spec_size=0.972,
        back="boot_s",
        cast=0.55,
        rim_depth=0.15,
        tones=toon.Tones(half=(0.20, 0.55), contact=0.6),
    )
    so = toon.toon("sk_sole", "#8E5641", image=tx.sole, mult=(0.62, 0.50, 0.48), cast=0.7)
    he = toon.toon(
        name="sk_heel",
        base="#F5E9E4",
        image=tx.heel,
        mult=le,
        cast=0.55,
        rim_depth=0.10,
        tones=toon.Tones(half=(0.20, 0.55)),
    )
    la = toon.toon("sk_lace", "#A35A35", image=tx.lace, mult=(0.56, 0.46, 0.44), rim_depth=0.02)
    return Leathers(
        boot=rl(bm, tx.leather, metal=False, gain=1.15, into=0.55),
        sole=rl(so, tx.sole, metal=False),
        heel=rl(he, tx.heel, metal=False, into=0.55),
        lace=rl(la, tx.lace, metal=False, size=0.0013),
    )

def boots(ctx: Ctx, gold: bpy.types.Material) -> None:
    ka, way, info = boot_info()
    ms = leathers(boot_tex(info))
    cords, eyes = BootNet(ka, way), BootNet(ka, way)
    boot_lacing(cords, eyes)
    keys: list[tuple[bpy.types.ShapeKey, str]] = []
    for sd, n in ((1, "L"), (-1, "R")):
        relief = _ankle_relief(n)
        upper, sole = BootNet(ka, way, relief), BootNet(ka, way, relief)
        boot_upper(upper)
        for g in (1, -1):
            boot_panel(upper, g)
        boot_counter(upper)
        boot_sole(sole)
        boot_heel(sole)
        _ = ctx.bone("toe." + n, "foot." + n, (sd * BX, TOE[0], TOE[1]), (sd * BX, -0.107, TOE[1]))

        def foot(vs: F64, n: str = n) -> Weights:
            """the sole does not follow the shin"""
            i, b = np.arange(len(vs)), toe_share(vs)
            return [("foot." + n, i, 1 - b), ("toe." + n, i, b)]

        def flex(vs: F64, n: str = n) -> Weights:
            i, b = np.arange(len(vs)), toe_share(vs)
            t = ss(0.092, 0.158, vs[:, 2])
            return [("foot." + n, i, (1 - t) * (1 - b)), ("toe." + n, i, (1 - t) * b), ("shin." + n, i, t)]

        o = upper.out(ctx, "sk_boot" + n, ms.boot, flex, sd, outline=0.0030)
        keys.append((upper.bend_key(o, sd), n))
        _ = sole.out(ctx, "sk_sole" + n, [ms.sole, ms.heel], foot, sd, outline=0.0026, sharp=50)
        _ = cords.out(ctx, "sk_laces" + n, ms.lace, flex, sd, outline=0.0010)
        _ = eyes.out(ctx, "sk_eyelets" + n, gold, flex, sd, outline=0.0008)

    def bend(rig: bpy.types.Object) -> None:
        for key, n in keys:
            bend_drive(rig, key, n)

    ctx.after.append(bend)

# ================================================================ all together
def _net(n: str, s: Big) -> tuple[Cloth, Woven]:
    """the form in which a big sheet hangs, and its net"""
    log = s.stitches()
    match s.info:
        case skirt_paint.FrontInfo():
            return front_net(s.info, log)
        case skirt_paint.BlackInfo():
            return s.cloth, black_net(s.cloth, s.info, log)
        case skirt_paint.OverInfo():
            return over_net(s.cloth, s.info, {"L": 1, "R": -1, "B": 0}[n[-1]], log)
        case skirt_paint.OrangeInfo():
            return orange_net(s.cloth, s.info, log)

def _dressed(ctx: Ctx, n: str, s: Big, net: Woven, mats: list[bpy.types.Material]) -> bpy.types.Object:
    """the mesh of a big sheet"""
    return ctx.mesh(
        name="sk_" + n,
        v=net.points,
        fs=net.faces,
        mats=mats,
        weights=net.weights(),
        uv=np.stack([net.u / s.cloth.hem_arc[-1], skirt_paint.gv(net.v)], 1),
        outline=0.0024 if n == "front" else 0.0030,
        normals="keep",
        mat_idx=net.mat,
        thick_w=net.ink,
        line="#6E4A44" if n == "front" else "#4A2A25" if n.startswith("over") else "line",
        fine=0,
    )

def _underskirt(ctx: Ctx, cap: Field, inside: bpy.types.Material) -> bpy.types.Material:
    """underskirt, flounce, seam cord; cap: how high they may stand. -> material of the underskirt"""
    from common import toon

    nu = 144
    # heights over the seam, with those of three pin tucks: they show when she walks
    tucks = (0.0135, 0.0225, 0.0315)
    hs = np.array(
        [
            *(0.55, 0.42, 0.30, 0.20, 0.12, 0.075, 0.050, 0.041),
            *(y + k for y in tucks[::-1] for k in (0.0036, 0.0022, 0.0003, -0.0003)),
            *(0.009, 0.004, 0.0, -0.004),
        ]
    )
    nv = len(hs) + 3
    ph = np.repeat(np.linspace(0, 2 * np.pi, nu, endpoint=False), nv)
    seam: F64 = zhem(ph) + SEAM
    zz = np.concatenate([np.concatenate([np.linspace(ZT, float(z) + 0.62, 4)[:3], z + hs]) for z in seam[::nv]])
    zt = (ZT - zz) / (ZT - seam + 0.004)
    folded = np.zeros(len(zz))
    for y in tucks:
        k: F64 = zz - seam - y
        folded = folded + 0.0009 * ss(-0.0003, 0.0003, k) * (1 - ss(0.0020, 0.0036, k))
    vs, _ = body(
        phi=ph,
        z=zz,
        d=0.0015
        - 0.0036 * (1 - ss(0.90, 0.95, zt))  # clear of the lowest pleats
        - 0.0030 * ss(0.965, 0.995, zt)
        + folded,
    )
    ids = np.arange(nu * nv).reshape(nu, nv)
    cells = pleating.panel_quads(ids, ring=True, by_column=True)
    fs: Faces = list(map(tuple, cells.reshape(-1, 4).tolist()))
    # The closing cells refer to column zero in space but advance one turn in the picture.
    x = cells // nv
    x[-1, :, 2:] = nu
    hv = np.clip((zz - zhem(ph) - SEAM) / 0.100, 0.002, 0.995)
    us = np.stack((x.ravel() / nu * 19, hv[cells.ravel()]), axis=1)
    dim, dim_shade = "#BDA29C", "#937872"
    im = tex("under", skirt_paint.tex_under)
    m = toon.toon(
        name="sk_under",
        base="ivory",
        image=im,
        mult=IV,
        back=dim,
        back_shade=dim_shade,
        rim_depth=0.55,
        tones=toon.CLOTH,
    )
    um = rl(m, im)
    petticoat(ctx, um, vs, fs, us, ph, zz)
    base, ns, u, v, ph, zz = _flounce(_LIP, cap)
    hem = (0.00045 * (1 - ss(0.030, 0.046, v)))[..., None]  # narrow turned hem
    net = _TURN.close(base + ns * hem, base, ns, u, v * 0.100, 0.0015, 0.0045, ring=True)
    im = tex("flounce", skirt_paint.tex_flounce)
    m = toon.toon(
        name="sk_flounce",
        base="ivory",
        image=im,
        mult=IV,
        back=dim,
        back_shade=dim_shade,
        rim_depth=0.55,
        tones=toon.CLOTH,
    )
    at = (net.col, net.row)
    _ = ctx.mesh(
        name="sk_flounce",
        v=net.points,
        fs=net.faces,
        mats=[rl(m, im), inside],
        weights=rib_list(rib_weights(ph[at], zz[at])),
        uv=net.loops(_LIP.waves, (8.0, 0.100)),
        outline=0.0024,
        line="#5A3630",
        normals="keep",
        mat_idx=net.mat,
        thick_w=np.clip(0.30 + 0.70 * ss(0.1, 0.7, 1 - net.v / 0.100), 0, 1),
        fine=0,
    )
    # corded seam: the gathers are set into it
    i = np.linspace(0, len(base), 396, endpoint=False).astype(int)
    tv, tf = hoop(base[i, 0] + ns[i, 0] * 0.0009 + np.array([0, 0, 0.0004]), 0.00145, 8)
    _ = ctx.mesh(
        name="sk_seamcord",
        v=tv,
        fs=tf,
        mats=um,
        weights=rib_list(rib_weights(np.repeat(ph[i, 0], 8), np.repeat(zz[i, 0], 8))),
        uv=np.full((len(tv), 2), (0.5, 0.8)),
        outline=0.0009,
        line="#5A3630",
        normals="keep",
        fine=0,
    )
    return um

def build(ctx: Ctx) -> None:
    from common import costume_fx, toon

    costume_fx.hook(ctx)
    s = sheets()
    small = small_sheets()
    ribs(ctx)
    ms = materials()
    lin = toon.toon("sk_lining", "orange")
    blk = toon.toon("sk_black_in", "black", rim=0.3)
    ivs = toon.toon("sk_ivory_in", "ivory", "ivory_s")
    # the inside of the front sheet has the tone of the flounce: where a pleat dips below the gathers nothing flashes
    ivf = toon.toon("sk_ivory_in_front", "#BDA29C", "#937872")
    white = toon.CLOTH
    satin = toon.Tones(contact=0.4)
    ob: dict[str, bpy.types.Object] = {}
    forms: dict[str, Cloth] = {}  # in which the sheets hang
    for n, sheet in s.items():
        img = sheet.picture(n)
        nm = "sk_" + n
        if n == "front":
            m = toon.toon(nm, "ivory", image=img, mult=IV, back="#CBB1AB", back_shade="#A78B85", tones=white)
            inside = ivf
        elif n.startswith("over"):
            m = toon.toon(nm, "ivory", image=img, mult=IV, back="orange", tones=white)
            inside = lin
        elif n.startswith("black"):
            m = toon.toon(nm, "black", image=img, mult=BK, back="black", rim=0.45, tones=satin)
            inside = blk
        else:
            m = toon.toon(nm, "orange", image=img, mult=OR, back="orange")
            inside = lin
        m = rl(m, img)
        forms[n], net = _net(n, sheet)
        ob[n] = _dressed(ctx, n, sheet, net, [m, inside])
    layers = ((c.phi, c.z, c.d * mth(c.z) + c.e) for c in forms.values())
    cap = envelope(layers, high=.46, low=.14, step=.003, divisions=720, samples=7,
                   guard=4, blend=3, clear=.0066, flare=.95, free=9.)
    um = _underskirt(ctx, cap, ivs)
    straps = bands(ctx, ms.pipe, forms["overL"], forms["overR"])
    boots(ctx, ms.gold)
    for sd, n in ((1, "L"), (-1, "R")):
        drawers(ctx, um, n, sd)
    wares = Wares()
    ims = small.pictures()
    for p in [ornament(ctx, sd, wares, straps[sd]) for sd in (1, -1)]:  # the chains leave a soft shade on the overskirt
        o = ob["overL" if p[:, 0].mean() > 0 else "overR"]
        vs = np.array([v.co[:] for v in bl.mesh(o).vertices])
        _shade_under(o, vs, resample(p, 120), 0.60, 0.0065)
    sash(ctx, wares, small.sash, ims["sash"])
    back(ctx, wares, small, ims)
    wares.gold.out(ctx, "sk_goldware", ms.gold, outline=0.0012)
    wares.silk.out(
        ctx=ctx,
        name="sk_tassels",
        mats=[ms.silk, toon.toon("sk_silk_in", "#A2664A", "#6E3F2C"), flower.silk_mat()],
        outline=0.0008,
        line="#5A3214",
    )
    wares.bows.out(ctx, "sk_bows", [ms.black, ms.pipe], outline=0.0022)
    wares.ends.out(ctx, "sk_orange_ends", ms.orange, outline=0.0020)
    oc = tex("orncloth", skirt_paint.tex_orncloth)
    wares.cloth.out(ctx, "sk_orn_cloth", rl(toon.toon("sk_orn_cloth", "orange", image=oc, mult=OR), oc), outline=0.0020)

if __name__ == "__main__":
    for n, d in sheets().items():
        say(n, round(d.info.umax, 3), d.picture(n))
    say(*small_sheets().pictures().values())
    say(
        tex("flounce", skirt_paint.tex_flounce),
        tex("tassel", skirt_paint.tex_tassel),
        tex("orncloth", skirt_paint.tex_orncloth),
    )
