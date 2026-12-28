"""Ring-based cranium, neck and ears with shared sculpt and painted-surface coordinates."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import pairwise
import math
from typing import TYPE_CHECKING, Final, NamedTuple, final

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree

from common.catmull import smooth_path
from common.design import section, value, volumetric
from common.kinds import Bools, F64
from common.runtime import NATIVE

if TYPE_CHECKING:
    from common.facedraw import Place
    from common.rig import Ctx

_head = section("head")
_neck = _head["neck"]
_ear = _head["ear"]
_, E, _eye_dy, _ = value("facedraw", "placement")
SOCKET: Final[float] = E + _eye_dy / 1000 + _head["socket"][0]

# Piecewise profiles in metres. Their domains also anchor relief and UV sampling.
YF: Final[list[Place]] = _head["front"]
YP: Final[list[Place]] = _head["profile"]
W_: Final[list[Place]] = _head["width"]
YS: Final[list[Place]] = _head["side"]
YB: Final[list[Place]] = _head["back"]
MF: Final[list[Place]] = _head["front_form"]
MB: Final[list[Place]] = _head["back_form"]
Z0, Z1 = W_[0][0], W_[-1][0]

@final
class Curve:
    """a smooth curve through (place, value) that never overshoots them"""

    def __init__(self, keys: Sequence[Place]) -> None:
        p: F64 = np.array(keys, float)
        self.f: PchipInterpolator = PchipInterpolator(p[:, 0], p[:, 1])

    def __call__(self, x: float | F64) -> F64:
        return self.f(x)

FRONT: Final[Curve] = Curve(YF)
PROFILE: Final[Curve] = Curve(YP)
WIDTH: Final[Curve] = Curve(W_)
SIDE: Final[Curve] = Curve(YS)
BACK: Final[Curve] = Curve(YB)
FRONT_FORM: Final[Curve] = Curve(MF)
BACK_FORM: Final[Curve] = Curve(MB)

def levels(n: int) -> F64:
    """heights of the rings: dense where the form turns quickly (chin, jaw underside, crown)"""
    z = np.linspace(Z0, Z1, 4000)
    c = np.stack([FRONT(z), WIDTH(z), 0.55 * BACK(z)], 1)
    d: F64 = np.r_[0, np.cumsum(np.sqrt((np.diff(c, axis=0) ** 2).sum(1) + np.diff(z) ** 2))]
    samples = np.interp(np.linspace(0, float(d[-1]), n), d, z)
    # A terminal fraction below one gives the polar fan a finite ring without
    # redistributing any of the other sampling rows, including the eye seats.
    fraction = _head["terminal_fraction"]
    if not 0 < fraction <= 1:
        raise ValueError("terminal_fraction must lie in (0, 1]")
    if fraction < 1:
        samples[-1] = samples[-2] + fraction * (samples[-1] - samples[-2])
    return samples

def _lift(z: float | F64) -> F64:
    amount, pivot = _head["chin_lift"]
    return amount * ss(pivot, Z0, z)

def ring(z: float, ph: F64, ins: float = 0.0) -> tuple[F64, F64]:
    """points of one horizontal section. ph 0 front .. pi back"""
    yf, w, ys, yb, mf, mb = (c(z) for c in (FRONT, WIDTH, SIDE, BACK, FRONT_FORM, BACK_FORM))
    scale, fullness, centre, sigma, fade = _head["cheek"]
    height = z + _lift(z)
    w = w * scale + fullness * np.exp(-(((height - centre) / sigma) ** 2)) * ss(*fade, height)
    w: F64 = np.maximum(w - ins, 0)
    yf = yf + ins * 1.2
    yb = yb - ins
    ys = np.clip(ys, yf + 1e-4, yb - 1e-4) if ins else ys
    sn: F64 = np.sin(ph)
    cs: F64 = np.cos(ph)
    fr = cs >= 0
    m: F64 = np.where(fr, mf, mb)
    a_: F64 = np.abs(sn)
    x: F64 = np.where(fr, w * a_, w * a_ ** (2 / m))
    c: F64 = np.where(fr, np.maximum(1 - a_**m, 0) ** (1 / m), np.abs(cs) ** (2 / m))
    return x, np.where(fr, ys - (ys - yf) * c, ys + (yb - ys) * c)

def g2(x: F64, c: float, s: float) -> F64:
    return np.exp(-(((x - c) / s) ** 2))

from common.catmull import smoothstep as ss

NOSE_W: Final[Curve] = Curve(_head["nose_width"])
PLATE: Final[PchipInterpolator] = PchipInterpolator(*(np.array(a) / 1000 for a in _head["plate"]))

def relief(x: F64, z: F64) -> tuple[F64, F64]:
    """displacement towards the viewer (metres) on the front of the face: (middle line: nose, lips, chin; soft forms)"""
    ax: F64 = np.abs(x)
    plane = np.clip(z, YP[0][0], YP[-1][0])
    top = np.maximum(FRONT(plane) - PROFILE(plane), 0) * np.where(z > YP[-1][0], 0, 1)
    keys = _head["nose_width"]
    r = ax / NOSE_W(np.clip(z, keys[0][0], keys[-1][0]))
    fn = np.exp(-(r ** np.interp(z, *_head["nose_power"])))
    fm = np.exp(-((ax / np.interp(z, *_head["lip_width"])) ** 2.1))
    k = ss(*_head["lip_blend"], z)
    nose = top * (fn * (1 - k) + fm * k)
    _, hollow, cx, inner, outer, lower, upper = _head["socket"]
    height, mx, rx, mz, rz = _head["malar"]
    soft = -hollow * np.where(ax < cx, g2(ax, cx, inner), g2(ax, cx, outer)) * np.where(
        z < SOCKET, g2(z, SOCKET, lower), g2(z, SOCKET, upper)
    ) + height * g2(ax, mx, rx) * g2(z, mz, rz)
    return nose, soft

def plate(x: F64, z: F64) -> tuple[F64, F64]:
    """share of the eye plane at a place, and its depth: a calm, nearly flat field under the drawn eye, so that the
    far eye keeps its width in three-quarter view"""
    ax: F64 = np.abs(x)
    ez = (z - SOCKET) * 1000
    cx, left, right, up, down, span = _head["plate_axis"]
    q = np.hypot((ax - cx) / np.where(ax < cx, left, right), ez / np.where(ez > 0, up, down))
    w = ss(1.06, 0.36, q) * ss(*span, ax)
    return w, PLATE(np.minimum(ax, PLATE.x[-1])) - 0.0009 * (1 - np.clip(ez / 10.0, -1, 1) ** 2) + 0.00006 * ez

def uv_u(x: F64, y: F64) -> F64:
    """planar from the front, gently unrolled towards the sides: u = x + UNROLL (arc length - x). x,y (rings, points)
    from the front middle"""
    s: F64 = np.concatenate([np.zeros((len(x), 1)), np.cumsum(np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)), 1)], 1)
    x_: F64 = np.maximum.accumulate(x, axis=1)
    return x_ + UNROLL * (s - x_)

UNROLL: Final[float] = 0.25

@final
class Skull(NamedTuple):
    """Half rings (front to back) for x>=0. levels: height of the rings; around: angle of their points, 0 front .. pi
    back; x, y, z: places (ring, point); base: y without relief"""

    levels: F64
    around: F64
    x: F64
    y: F64
    z: F64
    base: F64

def skull(nz: int = 190, na: int = 84, ins: float = 0.0, feat: bool = True) -> Skull:
    if nz < 3 or na < 3:
        raise ValueError("a skull requires at least three rings and three points per half-ring")
    z = levels(nz)
    u: F64 = np.linspace(0, 1, na)
    ph: F64 = np.pi * (u - 0.10 * np.sin(2 * np.pi * u) / (2 * np.pi) * 1.0)
    rings = [ring(a, ph, ins) for a in z]
    xs: F64 = np.array([x for x, _ in rings])
    ys: F64 = np.array([y for _, y in rings])
    xs[:, 0] = xs[:, -1] = 0
    zs: F64 = np.repeat(z[:, None], na, 1)
    lift = _lift(z)
    zs = zs + lift[:, None]
    yb0 = ys.copy()
    if feat:
        fr = ss(np.pi * 0.56, np.pi * 0.40, ph)[None]
        n, o = relief(xs, zs)
        w, p = plate(xs, zs)
        w = w * fr
        ys = (ys - o * fr) * (1 - w) + p * w - n * fr * (1 - w)
    drop, start, stop = _head["crown"]
    zs = zs - drop * ss(start, stop, zs)
    return Skull(levels=z + lift, around=ph, x=xs, y=ys, z=zs, base=yb0)

def mirror(x: F64, y: F64, z: F64) -> F64:
    """half rings -> closed rings, vertex order: front middle, her left side, back, her right side"""

    def f(a: F64, s: int = 1) -> F64:
        return np.concatenate([a, s * a[:, -2:0:-1]], 1)

    return np.stack([f(x, -1), f(y), f(z)], -1)

def tube(rings: F64) -> tuple[F64, list[tuple[int, ...]]]:
    """rings (ring, point, xyz) as a skin that is closed at both ends"""
    n, m, _ = rings.shape
    vs: F64 = rings.reshape(-1, 3)
    fs: list[tuple[int, ...]] = [
        (i * m + k, i * m + (k + 1) % m, (i + 1) * m + (k + 1) % m, (i + 1) * m + k)
        for i in range(n - 1)
        for k in range(m)
    ]
    c0, c1 = len(vs), len(vs) + 1
    vs = np.concatenate([vs, rings[0].mean(0)[None], rings[-1].mean(0)[None]])
    fs += [(c0, (k + 1) % m, k) for k in range(m)] + [
        (c1, (n - 1) * m + k, (n - 1) * m + (k + 1) % m) for k in range(m)
    ]
    return vs, fs

# hollow of the cheek: where the shadow edge swings in (+) or out (-) while the light travels around the face;
# elevation of the shading normal in degrees
HOLLOW: Final[Curve] = Curve(_head["hollow"])
ELEV: Final[Curve] = Curve(_head["elevation"])

def clean_normals(rings: F64, ph: F64, z: F64) -> F64:
    """simplified shading normals. The azimuth follows the face contour (so a shadow edge runs parallel to the cheek
    and jaw with one soft swing), the elevation is almost
    level on the face and points down under the jaw. Eyes, nose and lips do not exist for the light (the planes of
    light on the nose and the cheek: face.PLANES, in the material)."""
    x: F64 = rings[..., 0]
    q: F64 = np.concatenate([ph, ph[-2:0:-1]])[None]
    # After a lift, the measured ring width no longer matches its nominal z.
    extent = np.max(np.abs(x), axis=1) if _head["chin_lift"][0] else WIDTH(z)
    s: F64 = np.clip(np.abs(x) / np.maximum(extent, 1e-5)[:, None], 0, 1)
    a: F64 = np.arcsin(s)
    a = a * (1 + HOLLOW(z)[:, None] * np.sin(2 * a))
    a = np.where(q <= np.pi / 2 + 1e-9, a, np.pi - np.arcsin(s))
    psi: F64 = np.where(x < 0, -1, 1) * a
    el: F64 = np.radians(ELEV(z))[:, None] * np.ones_like(x)
    start, stop, angle = _head["under_jaw"]
    under = ss(np.pi * 0.505, np.pi * 0.60, q) * ss(start, stop, z)[:, None]
    el = el * (1 - under) + np.radians(angle) * under
    return np.stack([np.sin(psi) * np.cos(el), -np.cos(psi) * np.cos(el), np.sin(el)], -1)

def polish(ps: F64) -> F64:
    """Relax the front without moving the eyes, then inset the dome under the hair."""
    x: F64 = np.abs(ps[..., 0]) * 1000
    eye_z = E + _eye_dy / 1000 if volumetric() else E
    z: F64 = (ps[..., 2] - eye_z) * 1000
    front = ss(0.0, -0.030, ps[..., 1])
    centre, radius, height = _head["polish_eye_mm"]
    eye = ss(1.0, 1.35, np.hypot((x - centre) / radius, z / height))
    # how far (mm) a place is smoothed
    fore = 7.0 * ss(20, 34, z) * ss(110, 70, z)
    brow = 4.0 * ss(9, 16, z) * ss(40, 26, z) * ss(6, 14, x)
    nose = (1.3 + 1.5 * ss(2.0, 7.0, x)) * ss(22, 14, x) * ss(-40, -34, z) * ss(26, 8, z)
    mouth = (2.4 + 1.2 * ss(3, 9, x)) * ss(-66, -58, z) * ss(-36, -41, z) * ss(34, 22, x)
    cheek = 4.0 * ss(-11, -17, z) * ss(-44, -34, z) * ss(9, 18, x) * ss(62, 52, x)
    r: F64 = np.maximum.reduce([fore, brow, nose, mouth, cheek]) * front * eye
    ahead, behind = (np.linalg.norm(np.roll(ps, way, 1) - ps, axis=2) for way in (-1, 1))
    h = 0.5 * (ahead + behind) * 1000
    v = np.gradient(z, axis=0)
    y: F64 = ps[..., 1].copy()
    n = 240
    a = np.minimum(r**2 / n / np.maximum(h, 0.15) ** 2, 0.24)
    b = np.minimum(r**2 / n / np.maximum(v, 0.15) ** 2, 0.24)
    for _ in range(n):
        d = a * (np.roll(y, 1, 1) + np.roll(y, -1, 1) - 2 * y)
        d[1:-1] += b[1:-1] * (y[2:] + y[:-2] - 2 * y[1:-1])
        y += d
    q = ps.copy()
    q[..., 1] = y
    # under the hair the skull steps back, so that it does not look out between two sheets
    amount, vertical, depth, origin = _head["hair_clearance"]
    back = amount * ss(*vertical, ps[..., 2]) * ss(*depth, ps[..., 1])
    out = q - np.array(origin)
    return q - out / np.linalg.norm(out, axis=2, keepdims=True) * back[..., None]

@final
class Head(NamedTuple):
    """The mesh of the head. thick: share of the ink line per point; rings: its points (ring, round, xyz)"""

    points: F64
    faces: list[tuple[int, ...]]
    uv: F64
    thick: F64
    normals: F64
    rings: F64
    around: F64
    levels: F64

def head_data(nz: int = 300, na: int = 176) -> Head:
    """everything the head mesh needs, without Blender"""
    z, ph, xs, ys, zs, y0s = skull(nz, na)
    p = mirror(xs, ys, zs)
    v, f = tube(p)
    n, m = p.shape[:2]
    us = uv_u(xs, y0s)
    us = np.concatenate([us, -us[:, -2:0:-1]], 1)
    zz: F64 = np.linspace(Z0, Z1, 3000)
    vv: F64 = np.interp(z, zz, zz)
    vvs: F64 = np.repeat(vv[:, None], m, 1)
    x0, y0, x1, y1 = value("facedraw", "FULL")
    uv: F64 = np.stack([(us * 1000 - x0) / (x1 - x0), ((vvs - E) * 1000 - y0) / (y1 - y0)], -1).reshape(-1, 2)
    uv = np.concatenate([uv, uv[:m].mean(0)[None], uv[-m:].mean(0)[None]])
    uv[-1] = (0.5, 3)
    q: F64 = np.concatenate([ph, ph[-2:0:-1]])
    x: F64 = p[..., 0]
    y: F64 = p[..., 1]
    tw: F64 = np.ones((n, m))
    zzs: F64 = np.repeat(z[:, None], m, 1)
    fr = y < 0
    mid: F64 = np.exp(-((x / 0.019) ** 4)) * fr
    tw *= 1 - mid * np.interp(zzs, *_head["outline_front"])
    tw *= ss(0.034, 0.006, y)
    tw *= 1 - ss(*_head["outline_fade"], z)[:, None]
    tw *= 1 - 0.9 * ss(-0.030, 0.004, y) * (np.minimum(q, 2 * np.pi - q) > np.pi * 0.5)
    ns = clean_normals(p, ph, z).reshape(-1, 3)
    thick = np.r_[tw.ravel(), 0.8, 0.0]
    normals = np.concatenate([ns, np.array([[0, -0.3, -1]]), np.array([[0, 0, 1]])])
    return Head(
        points=v,
        faces=f,
        uv=uv,
        thick=thick,
        normals=normals,
        rings=p,
        around=ph,
        levels=z,
    )

def polished_points(h: Head) -> F64:
    """Re-evaluate the two polar fans after smoothing. The vertex order stays fixed."""
    form = polish(h.rings)
    return np.concatenate([form.reshape(-1, 3), form[0].mean(0)[None], form[-1].mean(0)[None]])

def vault(vertices: F64, h: Head) -> F64:
    """A continuous parietal dome and occiput, without the step once used to clear a wig."""
    surface = vertices.copy()
    rings = surface[:-2].reshape(h.rings.shape)
    z = h.levels[:, None]
    ph = np.concatenate((h.around, 2*np.pi - h.around[-2:0:-1]))[None, :]
    x, y, depth = (rings[..., i] for i in range(3))
    # Use the original ring order, but let the last fan sit at the horizontal tangent.
    axis = E + .033
    baseline = _head["ear"]["anchor"][1] - .009
    height = Z1 - axis
    t = np.clip((z - axis) / height, 0., 1.)
    r = np.sqrt(np.maximum(0., 1. - t*t))
    cap = ss(E + .018, E + .076, z)
    # The covered cranium keeps clearance under fitted hair. Only its back and top change.
    clearance = _head["crown"][0] + (value("head_v8_watertight", "dome")[0] if volumetric() else 0.)
    apex = Z1 - clearance - .0075
    probe = axis + (apex - axis) * t
    width = max(w for _, w in W_) * (.95 if volumetric() else .982)
    dome = np.sin(ph) * width * r
    front = np.cos(ph) > 0.
    arch = np.where(front, baseline - min(yf for _, yf in YF), max(yb for _, yb in YB) - baseline - .007)
    arch *= .979 if volumetric() else 1.
    horizon = baseline - arch * r * np.cos(ph)
    # The occipital bulge is broadest just above the ears. Give the nape a single tangent.
    lower = np.minimum((z-axis)/.086, 0.)
    under = baseline - arch * np.cos(ph) * np.sqrt(np.maximum(0., 1. - lower*lower))
    rear = ss(.006, -.66, np.cos(ph)) * ss(E - .046, E + .002, z)
    y[:] += rear * (1.-cap) * (under - y)
    x[:] += cap * (dome - x)
    y[:] += cap * (horizon - y)
    depth[:] += cap * (probe - depth)
    # The back follows a shorter occipital radius than the facial hemisphere.
    # Bring it over the cervical column without flattening the eyes or jaw.
    crown = ss(E-.076, E-.011, z)
    axis_y = _head["ear"]["anchor"][1] - .012
    d = y - axis_y
    posterior = ss(-.021, .045, d)
    y[:] -= crown * posterior * .29 * d
    # Smooth the join to the occipital plane under the ear by arclength, not by latitude.
    from scipy.ndimage import gaussian_filter1d
    back = ss(.0, .048, y) * ss(E-.073, E-.042, z) * ss(E+.084, E+.040, z)
    y[:] += back * (gaussian_filter1d(y, len(rings)*.046, axis=0, mode="nearest") - y)
    y[:] += .005 * ss(-.014, -.070, y) * cap
    x[:] *= 1. - .059 * crown * posterior * ss(.010, .050, d)
    # Ease the mandibular angle over a long arc, without relaxing the lip or lid edges.
    lower_face = ss(E-.004, E-.046, z) * ss(Z0+.009, Z0+.025, z)
    corner = lower_face * ss(.015, .046, np.abs(x)) * ss(.041, .011, y)
    contour = gaussian_filter1d(x, len(rings)*.043, axis=0, mode="nearest")
    x[:] += .86 * corner * (contour - x)
    surface[-1] = rings[-1].mean(axis=0)
    surface[-1, 2] = apex
    return surface

def geometry(h: Head) -> F64:
    """Return the exact rest vertices supplied to the mesh builder in either portrait mode."""
    if volumetric():
        from common import head_v8_watertight

        return head_v8_watertight.geometry(h)
    return vault(polished_points(h), h)

class Neck(NamedTuple):
    points: F64
    faces: list[tuple[int, ...]]
    levels: F64
    head: F64
    chest: F64

def neck_data() -> Neck:
    """tube from inside the skull into the collar; its rings lean up at the back so that the nape disappears under the
    occiput"""
    ks = np.array(_neck["stations"])
    window, depth, rise = _neck["nape"]
    f = [CubicSpline(ks[::-1, 0], ks[::-1, i]) for i in (1, 2, 3)]
    zs: F64 = np.linspace(ks[0, 0], ks[-1, 0], 36)
    a: F64 = np.linspace(0, 2 * np.pi, 56, endpoint=False)
    bk: F64 = (1 - np.cos(a)) / 2
    ps: list[F64] = []
    for z in zs:
        w, y0, y1 = (float(g(z)) for g in f)
        up = float(ss(*window, np.array(z)))
        ps.append(
            np.stack(
                [
                    w * np.sin(a),
                    (y0 + y1) / 2 - (y1 - y0) / 2 * np.cos(a) + depth * up * bk**2,
                    z + rise * up * bk**1.5,
                ],
                1,
            )
        )
    vs, fs = tube(np.array(ps))
    q: F64 = np.r_[np.repeat(zs, len(a)), zs[0], zs[-1]]
    return Neck(vs, fs, q, ss(*_neck["to_head"], q), ss(*_neck["to_chest"], q))

# ---------------------------------------------------------------- ears
def curve(p: Sequence[Place], n: int = 400) -> F64:
    """points on a smooth curve through p, evenly spaced"""
    ps = np.asarray(p, float)
    t = _arc(ps)
    way: F64 = CubicSpline(t, ps)(np.linspace(0, float(t[-1]), n * 4))
    s = _arc(way)
    q = np.linspace(0, float(s[-1]), n)
    return np.stack([np.interp(q, s, way[:, k]) for k in range(ps.shape[1])], 1)

def _arc(ps: F64) -> F64:
    """how far along a line its points lie"""
    return np.concatenate([np.zeros(1), np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))])

@final
class Fold:
    """a line on the ear, millimetres in its plane"""

    def __init__(self, p: Sequence[Place], n: int = 500) -> None:
        self.line: F64 = curve(p, n)
        self.tree: cKDTree = cKDTree(self.line)

    def __call__(self, p: F64) -> tuple[F64, F64]:
        """how far places are from the line, and how far along it (0..1) the nearest point of it lies"""
        d, i = self.tree.query(p)
        return d, i / (len(self.line) - 1)

# inner fold
FOLD: Final[Fold] = Fold(_ear["fold"])
FORK: Final[Fold] = Fold(_ear["fork"])
RIM_ROOT: Final[Fold] = Fold(_ear["rim_root"])
BOWL: Final[list[Place]] = _ear["bowl"]

def within(c: F64, p: F64) -> Bools:
    """inside the closed curve c?"""
    a, b = c, np.roll(c, -1, 0)
    y = p[..., 1:2]
    cut = (a[:, 1] > y) != (b[:, 1] > y)
    x = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1, b[:, 1] - a[:, 1])
    return (cut & (p[..., 0:1] < x)).sum(-1) % 2 == 1

def ear_form(p: F64, d: F64) -> F64:
    """the form of the ear after the drawn one (facedraw.draw_ear): height (mm) over the ear plane. p: places, d:
    distance from the outline"""
    x: F64 = p[..., 0]
    y: F64 = p[..., 1]

    def hump(q: F64, w: float) -> F64:
        return np.exp(-((q / w) ** 2))

    lobe = ss(-11.5, -17.0, y)  # no rim at the lobe, a soft cushion
    front = ss(1.5, -1.0, x) * ss(4.0, -4.0, y)
    rim = 2.7 * hump(d - 2.0, 1.55) * (1 - lobe) * (1 - 0.75 * front)
    groove = -1.5 * hump(d - 5.0, 1.5) * ss(-13.0, -3.0, y) * (1 - front)
    h = rim + groove + 1.6 * lobe * hump(d - 5.2, 3.6)
    f, t = FOLD(p)
    h = h + 2.3 * hump(f, 1.9) * ss(0.0, 0.10, t) * ss(1.0, 0.62, t)
    f, t = FORK(p)
    h = h + 1.5 * hump(f, 1.8) * ss(1.0, 0.45, t)
    c = curve(BOWL + BOWL[:1], 300)
    q: F64 = cKDTree(c).query(p)[0] * np.where(within(c, p), 1, -1)
    h = h - 5.2 * ss(-0.6, 4.6, q) - 2.2 * hump(np.hypot((x - 6.6) / 1.2, (y + 4.8) / 1.3), 2.0)
    f, t = RIM_ROOT(p)
    h = h + 2.4 * hump(f, 1.5) * ss(1.0, 0.35, t) * ss(0, 0.2, t)
    h = h + 3.0 * hump(np.hypot((x - 2.6) / 1.0, (y + 4.6) / 1.35), 2.3)  # the little flap before the canal
    h = h + 0.9 * hump(np.hypot(x - 9.0, y + 12.4), 3.0)
    # Keep the rolled helix and the pad of the lobe; let the painting carry the finer inner folds.
    relief = _ear.get("relief", .57)
    if relief:
        h *= 1. - .65 * relief * ss(1.6, 4.8, d) * ss(-19., -11., y)
    return h

# outline in the ear plane: (backwards, up)
EAR: Final[list[Place]] = _ear["rim"]
EAR_INK: Final[str] = _ear["ink"]
DISH: Final[list[Place]] = _ear["dish"]

class Ear(NamedTuple):
    side: str
    points: F64
    faces: list[tuple[int, ...]]
    uv: F64
    thick: F64
    normals: F64
    canvas: F64

def ear_data() -> Iterator[Ear]:
    """Separate the sculpted shell from the smooth support for the ear painting."""
    n = 168
    q: F64 = smooth_path([(a, b, 0) for a, b in EAR], n + 1, closed=True)[:-1, :2]
    c = np.array(_ear["center"])
    # rings from the rim to the middle in front, and behind it (size, height over the ear plane)
    tt: F64 = np.concatenate([[1, 0.992, 0.98, 0.965], np.linspace(0.945, 0.03, 40)])
    bk = _ear["back"]
    relief = _ear.get("relief", .57)
    wall = _ear.get("wall_relief", .0033)
    if wall:
        # Redistribute the same rings over a quarter turn, including the long span under the bowl.
        radii, depths = np.asarray(bk).T
        radius = np.cos(np.linspace(math.acos(radii[0]), math.acos(radii[-1]), len(bk)))
        bk = list(zip(radius, np.interp(-radius, -radii, depths), strict=True))
    posterior = [c + (q - c) * t for t, _ in bk]

    def back_height(p: F64, t: float, h: float) -> float | F64:
        if not wall:
            return h
        # Roll back from the rim, then ease into a shallow sulcus beside the conchal mound.
        a, b = p.T
        sulcus = ss(.010, .016, a) * ss(.022, .016, a) * ss(-.022, -.009, b) * ss(.022, .010, b)
        return h - wall * math.sqrt(1. - t*t) * (1. - .38 * sulcus)

    heights = [back_height(p, t, h) for p, (t, h) in zip(posterior, bk, strict=True)]
    front: F64 = c + (q - c) * tt[:, None, None]
    rim = cKDTree(np.concatenate([q + (np.roll(q, -1, 0) - q) * t for t in (0, 0.25, 0.5, 0.75)]) * 1000)
    d: F64 = rim.query(front * 1000)[0]
    form = ear_form(front * 1000, d) * ss(0, 1.6, d) / 1000 + 0.0007 * ss(0, 0.5, d)
    # below the hair only the lower third shows: there the forms run out softly into the lobe
    calm = 0.24 * ss(-0.002, -0.010, front[1:-1, :, 1])
    if relief:
        calm = np.maximum(calm, .065 * relief * ss(1.6, 3.8, d[1:-1]))
    for _ in range(70):
        beside = np.roll(form, 1, 1)[1:-1]
        form[1:-1] += calm * (form[2:] + form[:-2] + beside + np.roll(form, -1, 1)[1:-1] - 4 * form[1:-1])
    dish: F64 = np.interp(-tt, -np.array([t for t, _ in DISH]), [h for _, h in DISH])
    r, last = len(tt), (len(tt) + len(bk)) * n  # rings in front, points without the two middles
    middles = (r - 1, r + len(bk) - 1)

    def whole(rings: list[F64]) -> F64:
        """rings one after the other, and behind them the middle of the innermost ring in front and at the back"""
        return np.concatenate([*rings, *(rings[k].mean(0)[None] for k in middles)])

    # Carry the rim UV continuously around the turn. The posterior uses unpainted skin in ears().
    rear_uv = posterior if wall else [np.full((n, 2), [-0.0065, -0.027]) for _ in bk]
    us = whole([*front, *rear_uv])
    behind: Bools = np.zeros(len(us), bool)
    behind[r * n : last] = behind[-1] = True
    ahead: F64 = np.minimum(us[:, 0] + 0.0034, 0.006) / 0.006
    tw: F64 = np.clip(ahead, 0, 1) * 0.85 + 0.15
    # behind the rim as thick as on the rim: another width there cut the line into beads
    tw[:r*n] *= .12 + .88 * ss(.0015, .0080, front[..., 0].ravel())
    tw[r * n : last] = np.tile(tw[:n], len(bk))
    tw[: r * n] *= ss(0.0034, 0.0012, d.ravel() / 1000)  # only the rim is inked, the forms inside are painted
    if wall:
        tw[r * n : last] *= np.repeat(ss(.50, .93, radius), n)
        tw[-2:] = 0.
    uv = np.stack([(us[:, 0] + 0.008) / 0.040, (us[:, 1] + 0.030) / 0.060], 1)
    fs = _ear_faces(n, r, len(bk))
    for s, sd in ((1, "L"), (-1, "R")):
        back = [_on_head(p, h, s) for p, h in zip(posterior, heights, strict=True)]
        vs = whole([_on_head(p, h, s) for p, h in zip(front, form, strict=True)] + back)
        ds = whole([_on_head(p, h, s) for p, h in zip(front, dish, strict=True)] + back)
        ds += relief * (vs - ds)
        ns: F64 = ds - ds.mean(0)
        if wall:
            # No radial singularity at the middle of the dish, or flat lighting over the back.
            ns = ns * 17. + np.array([s * .84, -.54, .11])
            ns[behind] = (ds[behind] - ds.mean(0)) * 26. + np.array([-s * .55, .56, .05])
        else:
            ns = ns / np.linalg.norm(ns, axis=1, keepdims=True) * 0.40 + np.array([s * 0.80, -0.58, 0.10])
            ns[behind] = np.array([-s * 0.2, 0.9, -0.2]) + ns[behind] * 0.2
        yield Ear(sd, vs, fs, uv, tw, ns, ds)

def _ear_faces(n: int, front: int, back: int) -> list[tuple[int, ...]]:
    """front, back: number of rings of n points; the two middles are the last points of all"""
    fs: list[tuple[int, ...]] = [
        (k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i)
        for k in range(front - 1)
        for i in range(n)
    ]
    rings = [0, *(front + j for j in range(back))]
    fs += [
        (a * n + (i + 1) % n, a * n + i, b * n + i, b * n + (i + 1) % n) for a, b in pairwise(rings) for i in range(n)
    ]
    a, b, middle = (front - 1) * n, rings[-1] * n, (front + back) * n
    fs += [(a + i, a + (i + 1) % n, middle) for i in range(n)]
    fs += [(b + (i + 1) % n, b + i, middle + 1) for i in range(n)]
    return fs

def _on_head(p: F64, h: float | F64, side: int) -> F64:
    """Hinge the ear plane at the temporal anchor, opening it outwards and tilting back."""
    op, ti = map(math.radians, _ear["angles"])
    x, y, z = _ear["anchor"]
    a, b = p[:, 0], p[:, 1]
    a2 = a * math.cos(ti) - b * math.sin(ti)
    b2 = a * math.sin(ti) + b * math.cos(ti)
    mount = _ear.get("lobe_setback", 1.)
    root = ss(.006, -.003, a)
    cushion = .0041 * ss(.003, -.027, b2) + .0009 * ss(-.013, -.025, b2)
    if mount:
        # The free edge bows away from the temple and curls back instead of ending in a wedge.
        bow = .0018 * ss(.001, .016, a2) - .0027 * ss(.014, .028, a2)
        cushion -= bow * ss(-.025, -.008, b2)
    return np.stack(
        [
            side * (x + a2 * math.sin(op) + h * math.cos(op) - mount * (cushion + .0025 * root)),
            y + a2 * math.cos(op) - h * math.sin(op),
            z + b2,
        ],
        1,
    )

if NATIVE:
    import bpy

    from common import face, facedraw, toon
    from common.bl import fill, find, layer, mesh, put, setup, tree

    def set_normals(o: bpy.types.Object, normals: F64) -> None:
        n: F64 = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
        mesh(o).normals_split_custom_set_from_vertices(n.tolist())

    def canvas(o: bpy.types.Object, ps: F64) -> None:
        """where the points lie while she is drawn: rig.drawn_normals moves them there for every render, so the drawing
        keeps the calm surface it was made for and the solid view shows the polished form"""
        fill(layer(mesh(o), "flat", "FLOAT_VECTOR", "POINT").data, "vector", np.asarray(ps, np.float32).ravel())

    def ghost(o: bpy.types.Object, v: float = 1.0) -> None:
        """_shell 1: shadow rays pass through this mesh (it still receives shadows). .3: solid for everybody except the
        face"""
        g = find(o.vertex_groups, "_shell") or o.vertex_groups.new(name="_shell")
        g.add(list(range(len(mesh(o).vertices))), v, "REPLACE")

    def build(ctx: Ctx) -> None:
        tex = face.default_texture()
        m = face.face_material(*tex)
        skin = toon.toon("skin", "skin", tones=toon.Tones(term=toon.SKIN_EDGE))
        # ---- head
        h = head_data()
        v = h.points
        if volumetric():
            from common import head_v8_watertight

            o = head_v8_watertight.build(ctx, h, m)
            v = np.asarray([vertex.co[:] for vertex in mesh(o).vertices], dtype=float)
        else:
            form = geometry(h)
            o = ctx.mesh("head", form, h.faces, m, "head", h.uv, fine=0, outline=_head["outline"],
                         thick_w=h.thick, normals="auto")
            ghost(o)
            set_normals(o, h.normals)
            canvas(o, vault(h.points, h))
        o["face"] = 1
        # SDF is a front-facing painting. Blend towards actual curvature beyond the temples.
        dome = np.maximum(ss(-.021, .025, v[:, 1]), ss(E+.019, E+.072, v[:, 2]))
        layer(mesh(o), "vault", "FLOAT", "POINT").data.foreach_set("value", dome.astype(np.float32))
        width, start, stop, depth = _head["inline"]
        inl = (ss(*width, np.abs(v[:, 0])) * ss(*start, v[:, 2])
               * ss(*stop, v[:, 2]) * (v[:, 1] < depth))
        layer(mesh(o), "inl", "FLOAT", "POINT").data.foreach_set("value", inl.astype(np.float32))
        _ = face.face_ink()
        g = o.vertex_groups.new(name="_face")
        ymax, zmin = _head["face_limit"]
        g.add([int(i) for i in np.nonzero((v[:, 1] < ymax) & (v[:, 2] > zmin))[0]], 1.0, "REPLACE")
        # ---- hidden caster
        inner = skull(40, 30, ins=0.007, feat=False)
        v2, f2 = tube(mirror(inner.x, inner.y, inner.z)[2:-1])
        c = ctx.mesh("head_caster", v2, f2, skin, "head", fine=0, outline=0)
        ghost(c, 0.3)
        _ = setup(
            node=c,
            visible_camera=False,
            visible_diffuse=False,
            visible_glossy=False,
            visible_transmission=False,
            visible_volume_scatter=False,
            visible_shadow=False,
        )
        neck(ctx)
        ears(ctx)
        if volumetric():
            from common import face_v8

            face_v8.build(ctx, head_obj=o)
        else:
            from common import lashes

            front = lashes.Skin(uv=h.uv, normals=h.normals, rings=h.rings, around=h.around, heights=h.levels)
            lashes.build(ctx, front)

    def neck_mat() -> bpy.types.Material:
        """skin whose upper part always rests in the soft shade of the jaw (vertex group _lit), as on the sheet"""
        m = toon.toon("skin_neck", "skin", _neck["shade"], tones=toon.Tones(term=toon.SKIN_EDGE))
        nt = tree(m)
        if not find(nt.nodes, "LIT"):
            a = nt.nodes.new("ShaderNodeAttribute")
            a.name = "LIT"
            _ = setup(a, attribute_name="_lit")
            _ = nt.links.new(a.outputs["Fac"], nt.nodes["TOON"].inputs["Mask"])
        return m

    def neck(ctx: Ctx) -> None:
        vs, fs, q, h, c = neck_data()
        i = np.arange(len(vs))
        o = ctx.mesh(
            name="neck",
            v=vs,
            fs=fs,
            mats=neck_mat(),
            weights=[("head", i, h), ("neck", i, (1 - h) * (1 - c)), ("chest", i, c)],
            uv=None,
            outline=_neck["outline"],
            thick_w=ss(*_neck["ink_top"], q) * ss(*_neck["ink_low"], q),
        )
        vg = o.vertex_groups.new(name="_lit")
        for k, v in enumerate(ss(*_neck["lit"], q)):
            vg.add([int(k)], float(v), "REPLACE")

    def ears(ctx: Ctx) -> None:
        _ = face.calm_ink(toon.line_mat("LINE_" + EAR_INK, EAR_INK))
        img = face.ear_texture()
        m = toon.toon("ear", "skin", image=img, tones=toon.Tones(term=toon.SKIN_EDGE))
        _ = setup(tree(m).nodes["TOON"], node_tree=face.face_group())
        face.face_finish(tree(m).nodes["TOON"])
        mu = next(n for n in tree(m).nodes if n.type == "MIX")
        put(mu.inputs[7], (*facedraw.RATIO, 1))
        face.live_normal(tree(m))
        wall = _ear.get("wall_relief", .0033)
        outline = _ear["outline"]
        if wall:
            from common.bl import fed

            # Keep both sides on the same skin palette. A soft contact tone survives even in full shade.
            b = toon.Builder(tree(m))
            group = tree(m).nodes["TOON"]
            back = b.n("ShaderNodeAttribute", attribute_name="ear_back").outputs["Fac"]
            crease = b.n("ShaderNodeAttribute", attribute_name="ear_sulcus").outputs["Fac"]
            skin = b.mix(crease, toon.lin(facedraw.SKIN), toon.lin(facedraw.SKIN_S))
            pigment = b.mix(back, fed(mu.inputs[6]), skin)
            b.link(pigment, group.inputs["Base"])
            b.link(pigment, mu.inputs[6])
            put(group.inputs["Soft"], .15)
            outline *= .56
        for sd, vs, fs, uv, tw, ns, ds in ear_data():
            o = ctx.mesh("ear." + sd, vs, fs, m, "head", uv, outline=outline, thick_w=tw, line=EAR_INK)
            ghost(o)
            # tells the material of the face what is ear
            layer(mesh(o), "ear", "FLOAT", "POINT").data.foreach_set("value", np.ones(len(vs), np.float32))
            mesh(o).update()
            real = np.asarray([v.normal[:] for v in mesh(o).vertices])
            if wall:
                # Turn with the actual rim, not a constant rear normal. Distances refer to the rest hinge.
                op = math.radians(_ear["angles"][0])
                turn = real[:, 1] * math.sin(op) - real[:, 0] * np.sign(vs[:, 0]) * math.cos(op)
                x, _, z = _ear["anchor"]
                dz = vs[:, 2] - z
                root = ss(.010, -.001, np.abs(vs[:, 0]) - x) * ss(-.025, -.010, dz) * ss(.023, .010, dz)
                for name, field in (("ear_back", ss(-.04, .22, turn)), ("ear_sulcus", .53 * root)):
                    layer(mesh(o), name, "FLOAT", "POINT").data.foreach_set("value", field.astype(np.float32))
                blend = (.20 + .80 * ss(-.72, -.04, turn))[:, None]
                set_normals(o, ns + blend * (real - ns))
            else:
                set_normals(o, ns * .65 + real * .35)
            canvas(o, ds)
