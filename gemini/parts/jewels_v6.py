"""V6 Gemini jewel geometry and the original star-iris texture.

Pure numpy + standard library so it imports cheaply inside Blender.  ``build_star``
returns the rim / crystal vertex buffers consumed by
``gemini.parts.gemini_accessories.star``; the same file also makes the smooth earring
chain, the pearl drop and the spring hair clip that sits behind the hairpin star.

Coordinates: rest-space metres, +X = character left, front = -Y, Z up.

Every stacked setting component is separated from its neighbours by a positive micro gap
(``GAP``), so one rim mesh contains several closed shells that never intersect each
other in the sense of independent surface intersection testing.  The crystal is a
separate closed shell (returned as the second object of ``star``) and nests inside the
bezel without touching it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import tempfile
import zlib

import numpy as np

# material slots used by the jewellery meshes (index -> meaning)
GOLD, POLISH, DEEP = 0, 1, 2          # rim / clip / fittings gold slots
GEM, GEM_BACK = 0, 1                  # crystal slots
TEXTURE_FILE = "gemini_star_iris_v6_2048.png"
TEXTURE_SIZE = 2048

# ---- superellipse star outline ------------------------------------------------------
# x = sign(cos t) |cos t|^p, y = aspect * sign(sin t) |sin t|^p, i.e. the concave Lame star
# |x/radius|^(2/p) + |y/(radius*aspect)|^(2/p) = 1.  p = 3.6 reproduces the waist ratio
# r(45deg)/r(tip) = 2^(0.5 - p/2) = 0.405 measured on 道具1; the chubbier hairpin star of
# headdress_star.png uses p = 3.2.
DEFAULT_POWER = 3.6

# ---- thickness layout, in units of t = max(0.0022 m, 0.14 * radius) ----------------
# Front (camera side) is +N.  The crystal apex reaches +0.920 t and every back face is
# <= -0.270 t (0.0378 * radius).  Halo, bezel, claws and beads are stacked with gaps.
GAP = 5.0e-5                          # metres between distinct stacked components
HALO_TOP_Z = 0.400                    # halo plateau height (t units)
BEZEL_RISE = 0.205                    # bezel height above its base (t units)
HALO = np.array([
    (1.000, -0.060, POLISH), (1.000, 0.150, GOLD), (0.990, 0.285, POLISH),
    (0.970, 0.372, POLISH), (0.960, HALO_TOP_Z, GOLD), (0.944, HALO_TOP_Z, GOLD),
    (0.938, 0.362, DEEP), (0.926, 0.362, DEEP), (0.920, HALO_TOP_Z, GOLD),
    (0.898, HALO_TOP_Z, GOLD), (0.888, 0.352, POLISH), (0.878, 0.215, GOLD),
    (0.874, 0.060, DEEP), (0.878, -0.090, DEEP), (0.902, -0.205, POLISH),
    (0.948, -0.262, GOLD), (0.988, -0.215, POLISH),
], dtype=float)
# inner bezel outline scale; the halo overlaps the bezel base and a dark groove line runs
# along both the outer plateau (s 0.926..0.938) and the beaded bezel top (s 0.874..0.884)
CRYSTAL_SCALE = 0.820
CRYSTAL_GIRDLE_Z = 0.275
CRYSTAL_BACK_Z = -0.045
CRYSTAL_APEX_Z = 0.920
RING_B_SCALE, RING_C_SCALE = 0.355, 0.655
RING_B_Z_TIP, RING_B_Z_WAIST = 0.755, 0.600
RING_C_Z_TIP, RING_C_Z_MID, RING_C_Z_WAIST = 0.575, 0.440, 0.385
BEAD_SCALE = 0.879                    # middle of the bezel-top groove (0.874..0.884)
BEAD_RADIUS_UNITS = 0.0145            # fraction of star radius
CLAW_PATH_S = np.array([0.902, 0.892, 0.878, 0.860, 0.838, 0.814, 0.792, 0.772, 0.756])
CLAW_PATH_R = np.array([0.007, 0.013, 0.018, 0.020, 0.020, 0.018, 0.014, 0.009, 0.004])
CLAW_PATH_RISE = np.array([0.000, 0.008, 0.018, 0.026, 0.028, 0.022, 0.012, 0.006, 0.002])
CLAW_MARGIN = 2.0e-5                   # extra metres above the stacking gap


def unit(v):
    a = np.asarray(v, dtype=float)
    return a / max(1.0e-12, float(np.linalg.norm(a)))


def frame(normal=(0.0, -1.0, 0.0)):
    """Horizontal, vertical and outward axes for a star plane (same handedness as V5)."""
    n = unit(normal)
    v = np.array([0.0, 0.0, 1.0]) - n * float(n[2])
    if np.linalg.norm(v) < 1.0e-6:
        v = np.array([1.0, 0.0, 0.0]) - n * float(n[0])
    v = unit(v)
    u = unit(np.cross(v, n))
    return u, v, n


def outline_xy(theta, aspect, power=DEFAULT_POWER):
    """Star outline in radius units: x in [-1, 1], y in [-aspect, aspect]."""
    c = np.cos(theta)
    s = np.sin(theta)
    return np.sign(c) * np.abs(c) ** power, aspect * np.sign(s) * np.abs(s) ** power


def _arc_table(n_arcs, aspect, power):
    fine = np.linspace(0.0, math.pi / 2.0, 2049)
    c, s = np.cos(fine), np.sin(fine)
    speed = power * np.hypot(np.abs(c) ** (power - 1.0) * s, np.abs(s) ** (power - 1.0) * c * aspect)
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(fine))))
    targets = np.linspace(0.0, cum[-1], n_arcs + 1)
    t = np.interp(targets, cum, fine)
    t[-1] = math.pi / 2.0
    return fine, cum, t


def arc_thetas(n_arcs, aspect, power=DEFAULT_POWER):
    """4 * n_arcs outline parameters, equally spaced by arc length on every concave arc."""
    t = _arc_table(n_arcs, aspect, power)[2][:-1]
    return (np.arange(4, dtype=float)[:, None] * (math.pi / 2.0) + t[None, :]).ravel()


def arc_fraction(theta, aspect, power=DEFAULT_POWER):
    """Fraction (0..1) of the outline arc length at parameter theta (radians, 0..2pi)."""
    fine, cum, _ = _arc_table(32, aspect, power)
    local_cum = cum / max(1.0e-12, float(cum[-1]))
    arr = np.asarray(theta, dtype=float)
    out = np.zeros(arr.shape, dtype=float)
    for idx, th in np.ndenumerate(arr):
        t = float(th) % (2.0 * math.pi)
        q = min(3, int(t // (math.pi / 2.0)))
        rem = max(0.0, min(math.pi / 2.0, t - q * (math.pi / 2.0)))
        out[idx] = (q + float(np.interp(rem, fine, local_cum))) / 4.0
    return out


def _theta_at(quad, frac, n_arcs, aspect, power):
    """Parameter inside quadrant ``quad`` at local arc fraction ``frac`` (0..1)."""
    _, _, t = _arc_table(n_arcs, aspect, power)
    local = np.interp(frac, np.linspace(0.0, 1.0, len(t)), t)
    return quad * (math.pi / 2.0) + local


@dataclass(frozen=True)
class Star:
    center: np.ndarray
    radius: float
    aspect: float
    power: float
    roll: float
    u: np.ndarray
    v: np.ndarray
    n: np.ndarray
    ux: np.ndarray
    vx: np.ndarray
    thick: float

    @classmethod
    def make(cls, center, radius, normal=(0.0, -1.0, 0.0), aspect=1.0, power=DEFAULT_POWER, roll=0.0):
        u, v, n = frame(normal)
        c, s = math.cos(float(roll)), math.sin(float(roll))
        ux = u * c - v * s
        vx = u * s + v * c
        thick = max(0.0022, 0.14 * float(radius))
        return cls(np.asarray(center, dtype=float).reshape(3), float(radius), float(aspect),
                   float(power), float(roll), u, v, n, ux, vx, thick)

    def world(self, X, Y, Z):
        """X, Y in star-radius units (Y already includes aspect), Z in thickness units."""
        X = np.asarray(X, dtype=float).ravel()
        Y = np.asarray(Y, dtype=float).ravel()
        Z = np.asarray(Z, dtype=float).ravel()
        return (self.center[None, :] + (X * self.radius)[:, None] * self.ux[None, :]
                + (Y * self.radius)[:, None] * self.vx[None, :] + (Z * self.thick)[:, None] * self.n[None, :])

    def uv(self, X, Y):
        X = np.asarray(X, dtype=float).ravel()
        Y = np.asarray(Y, dtype=float).ravel()
        return np.stack([0.5 + 0.5 * X, 0.5 + 0.5 * Y / max(1.0e-9, self.aspect)], axis=1)


def merge_parts(parts):
    """Concatenate (verts, faces, face-material, uv) parts into one mesh record."""
    vs, fs, mi, uvs = [], [], [], []
    off = 0
    for v, f, m, t in parts:
        v_arr = np.asarray(v, dtype=float).reshape(-1, 3)
        vs.append(v_arr)
        fs.extend(tuple(int(i) + off for i in q) for q in f)
        mm = np.asarray(m, dtype=np.int32).reshape(-1)
        if len(mm) == 1 and len(f) != 1:
            mm = np.full(len(f), int(mm[0]), dtype=np.int32)
        mi.extend(mm.tolist())
        uvs.append(np.asarray(t, dtype=float).reshape(-1, 2))
        off += len(v_arr)
    return np.vstack(vs), fs, np.asarray(mi, dtype=np.int32), np.vstack(uvs)


def ring_mesh(st: Star, thetas, profile):
    """Sweep a closed (scale, z, material) profile around the star outline."""
    x, y = outline_xy(thetas, st.aspect, st.power)
    m, p = len(thetas), len(profile)
    scales = profile[:, 0][:, None] * np.ones((1, m))
    zs = profile[:, 1][:, None] * np.ones((1, m))
    X = (scales * x[None, :]).ravel()
    Y = (scales * y[None, :]).ravel()
    verts = st.world(X, Y, zs.ravel())
    uv = st.uv(X, Y)
    idx = np.arange(p * m).reshape(p, m)
    nxt = np.concatenate([idx[:, 1:], idx[:, :1]], axis=1)
    faces, mats = [], []
    for j in range(p):
        k = (j + 1) % p
        a, b = idx[j], nxt[j]
        c, d = nxt[k], idx[k]
        quads = np.stack([a, b, c, d], axis=1)
        faces.extend(map(tuple, quads.tolist()))
        mats.extend([int(profile[j, 2])] * m)
    return verts, faces, np.asarray(mats, dtype=np.int32), uv


def _bezel_profile(zb0):
    top = zb0 + BEZEL_RISE
    return np.array([
        (0.918, zb0, DEEP), (0.918, zb0 + 0.030, GOLD), (0.910, zb0 + 0.150, GOLD),
        (0.894, top, POLISH), (0.888, top, POLISH), (0.884, top - 0.035, DEEP),
        (0.874, top - 0.035, DEEP), (0.870, top, POLISH), (0.856, top, POLISH),
        (0.846, zb0 + 0.120, DEEP), (0.832, zb0 + 0.045, DEEP), (0.822, zb0 + 0.030, DEEP),
        (0.822, zb0, DEEP), (0.870, zb0, GOLD),
    ], dtype=float)

def _claw_mesh(st: Star, tip: int, zb_t: float, gap_t: float):
    """One slender inner claw arching from the bezel top over a crystal tip.

    Its whole lower surface stays at least GAP + CLAW_MARGIN above the bezel top plane,
    so it can never intersect the bezel / halo regardless of the coarse chord near a tip;
    it only hovers over the crystal (a separate, nested object)."""
    dirs = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    dx, dy = dirs[tip]
    margin_t = CLAW_MARGIN / st.thick
    rel = gap_t + margin_t + CLAW_PATH_R / 0.14 + CLAW_PATH_RISE
    pts = st.world(CLAW_PATH_S * dx, CLAW_PATH_S * dy, zb_t + rel)
    side = unit(st.ux * (-dy) + st.vx * dx)
    sides = 8
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    verts = []
    for i in range(len(pts)):
        t = unit(tang[i])
        e2 = unit(np.cross(t, side))
        rr = CLAW_PATH_R[i] * st.radius
        for j in range(sides):
            a = math.tau * j / sides
            verts.append(pts[i] + rr * (math.cos(a) * side + math.sin(a) * e2))
    faces = []
    for i in range(len(pts) - 1):
        for j in range(sides):
            j1 = (j + 1) % sides
            faces.append((i * sides + j, i * sides + j1, (i + 1) * sides + j1, (i + 1) * sides + j))
    c0 = len(verts)
    verts.append(pts[0])
    c1 = len(verts)
    verts.append(pts[-1])
    for j in range(sides):
        j1 = (j + 1) % sides
        faces.append((c0, j1, j))
        faces.append((c1, (len(pts) - 1) * sides + j, (len(pts) - 1) * sides + j1))
    v = np.asarray(verts, dtype=float).reshape(-1, 3)
    local = (v - st.center[None, :])
    X = local @ st.ux / st.radius
    Y = local @ st.vx / st.radius
    return v, faces, np.full(len(faces), POLISH, dtype=np.int32), st.uv(X, Y)

def _bead_parts(st: Star, n_arcs: int, zb_t: float, gap_t: float):
    per_arc = 4 if n_arcs >= 24 else (3 if n_arcs >= 20 else 2)
    fracs = np.linspace(0.0, 1.0, per_arc + 2)[1:-1]
    parts = []
    rb = BEAD_RADIUS_UNITS * st.radius
    z_m = (zb_t + gap_t) * st.thick + rb       # bead bottom exactly GAP above bezel top
    for q in range(4):
        for frac in fracs:
            th = _theta_at(q, float(frac), n_arcs, st.aspect, st.power)
            x, y = outline_xy(np.array([th]), st.aspect, st.power)
            p = st.world(x * BEAD_SCALE, y * BEAD_SCALE, 0.0)[0] + st.n * z_m
            v, f = ellipsoid(p, (rb, rb, rb), (st.ux, st.vx, st.n), nseg=8, nring=4)
            parts.append((v, f, np.full(len(f), POLISH, dtype=np.int32), np.zeros((len(v), 2))))
    return parts


def crystal_mesh(st: Star, thetas, gold_only: bool = False):
    """Multi-level cut: apex fan, B ring (8), C ring (16), girdle, pavilion fan."""
    m = len(thetas)
    verts, uvidx = [], []

    def add(X, Y, Z):
        verts.append(st.world(np.array([X]), np.array([Y]), np.array([Z]))[0])
        uvidx.append(st.uv(np.array([X]), np.array([Y]))[0])
        return len(verts) - 1

    a = add(0.0, 0.0, CRYSTAL_APEX_Z)
    b_idx = []
    for k in range(8):
        th = k * math.pi / 4.0
        x, y = outline_xy(np.array([th]), st.aspect, st.power)
        z = RING_B_Z_TIP if k % 2 == 0 else RING_B_Z_WAIST
        b_idx.append(add(float(x[0]) * RING_B_SCALE, float(y[0]) * RING_B_SCALE, z))
    c_idx, c_thetas = [], []
    for j in range(16):
        th = j * math.pi / 8.0
        x, y = outline_xy(np.array([th]), st.aspect, st.power)
        if j % 4 == 0:
            z = RING_C_Z_TIP
        elif j % 2 == 2:
            z = RING_C_Z_WAIST
        else:
            z = RING_C_Z_MID
        c_idx.append(add(float(x[0]) * RING_C_SCALE, float(y[0]) * RING_C_SCALE, z))
        c_thetas.append(th)
    d_idx = []
    ox, oy = outline_xy(thetas, st.aspect, st.power)
    for i in range(m):
        d_idx.append(add(float(ox[i]) * CRYSTAL_SCALE, float(oy[i]) * CRYSTAL_SCALE, CRYSTAL_GIRDLE_Z))
    back = add(0.0, 0.0, CRYSTAL_BACK_Z)
    faces, mats = [], []

    def tri(i, j, k, mat):
        faces.append((i, j, k))
        mats.append(mat)

    def front_mat(bit: bool) -> int:
        if gold_only:
            return POLISH if bit else GOLD
        return GEM

    for k in range(8):
        tri(a, b_idx[k], b_idx[(k + 1) % 8], front_mat(k % 2 == 0))
    for k in range(8):
        j = 2 * k
        tri(b_idx[k], c_idx[j], c_idx[(j + 1) % 16], front_mat(True))
        tri(b_idx[k], c_idx[(j + 1) % 16], b_idx[(k + 1) % 8], front_mat(False))
        tri(b_idx[(k + 1) % 8], c_idx[(j + 1) % 16], c_idx[(j + 2) % 16], front_mat(True))
    c_frac = arc_fraction(np.asarray(c_thetas), st.aspect, st.power)
    bounds = np.empty(17, dtype=int)
    bounds[:16] = np.rint(c_frac * m).astype(int)
    bounds[0] = 0
    bounds[16] = m
    if np.any(np.diff(bounds) <= 0):
        raise RuntimeError(f"crystal zipper bounds not increasing: {bounds.tolist()}")
    for j in range(16):
        lo, hi = int(bounds[j]), int(bounds[j + 1])
        cj, cj1 = c_idx[j], c_idx[(j + 1) % 16]
        for i in range(lo, hi):
            tri(cj, d_idx[i % m], d_idx[(i + 1) % m], front_mat((i - lo) % 2 == 0))
        tri(cj, d_idx[hi % m], cj1, front_mat((hi - lo) % 2 == 0))
    for i in range(m):
        tri(back, d_idx[(i + 1) % m], d_idx[i], GEM_BACK if not gold_only else DEEP)
    return (np.asarray(verts, dtype=float), faces, np.asarray(mats, dtype=np.int32),
            np.asarray(uvidx, dtype=float))


def build_star(center, radius, normal=(0.0, -1.0, 0.0), aspect=1.0, power=DEFAULT_POWER,
               roll=0.0, gold_only=False):
    """Return the complete rim + core mesh records for one star."""
    radius = float(radius)
    if radius <= 0.0:
        raise ValueError("star radius must be positive")
    st = Star.make(center, radius, normal, aspect, power, roll)
    n_arcs = 24 if radius >= 0.030 else (20 if radius >= 0.016 else 16)
    if st.aspect < 0.6 or st.aspect > 1.8:
        raise ValueError("star aspect outside 0.6..1.8")
    gap_t = GAP / st.thick
    zb0_t = HALO_TOP_Z + gap_t
    zb_t = zb0_t + BEZEL_RISE
    th = arc_thetas(n_arcs, st.aspect, st.power)
    halo = ring_mesh(st, th, HALO)
    bezel = ring_mesh(st, th, _bezel_profile(zb0_t))
    parts = [halo, bezel, *[_claw_mesh(st, k, zb_t, gap_t) for k in range(4)],
             *_bead_parts(st, n_arcs, zb_t, gap_t)]
    rim = merge_parts(parts)
    core = crystal_mesh(st, th, gold_only)
    stats = {
        "radius": radius, "aspect": st.aspect, "power": st.power, "roll": st.roll,
        "thickness": st.thick, "arc_segments": n_arcs, "gold_only": bool(gold_only),
        "front": CRYSTAL_APEX_Z * st.thick, "back": -0.270 * st.thick,
        "halo_top": HALO_TOP_Z * st.thick, "gap": GAP,
        "claw_top": (zb_t + 2.0 * (gap_t + CLAW_MARGIN / st.thick + 0.02 / 0.14) + 0.028) * st.thick,
    }
    return {"rim": rim, "core": core, "star": st, "stats": stats}

# --------------------------------------------------------------------------- generic primitives


def ellipsoid(center, radii, axes=None, nseg=10, nring=5):
    c = np.asarray(center, dtype=float)
    axes = np.eye(3) if axes is None else np.asarray(axes, dtype=float)
    ax, ay, az = (unit(a) for a in axes)
    rx, ry, rz = (float(r) for r in radii)
    vs = [c + az * rz]
    for i in range(1, nring):
        phi = math.pi * i / nring
        z, rr = math.cos(phi), math.sin(phi)
        for j in range(nseg):
            th = math.tau * j / nseg
            vs.append(c + ax * (math.cos(th) * rr * rx) + ay * (math.sin(th) * rr * ry) + az * (z * rz))
    vs.append(c - az * rz)
    fs = []
    for j in range(nseg):
        fs.append((0, 1 + j, 1 + (j + 1) % nseg))
    for i in range(nring - 2):
        a0 = 1 + i * nseg
        b0 = 1 + (i + 1) * nseg
        for j in range(nseg):
            j1 = (j + 1) % nseg
            fs.append((a0 + j, b0 + j, b0 + j1, a0 + j1))
    last = len(vs) - 1
    base = 1 + (nring - 2) * nseg
    for j in range(nseg):
        fs.append((last, base + (j + 1) % nseg, base + j))
    return np.asarray(vs, dtype=float), fs


def tube_path(points, radii, sides=8, caps=True):
    """Round tube along a 3-D polyline (parallel-transport frame)."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(p)
    rr = np.broadcast_to(np.asarray(radii, dtype=float), (n,))
    tang = np.zeros_like(p)
    tang[1:-1] = p[2:] - p[:-2]
    tang[0] = p[1] - p[0]
    tang[-1] = p[-1] - p[-2]
    tang = tang / (np.linalg.norm(tang, axis=1, keepdims=True) + 1.0e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(tang[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    nn = unit(np.cross(tang[0], ref))
    frames = [(nn, unit(np.cross(tang[0], nn)))]
    for i in range(1, n):
        prev = frames[-1][0] - tang[i] * float(np.dot(frames[-1][0], tang[i]))
        if np.linalg.norm(prev) < 1.0e-9:
            prev = np.cross(tang[i], ref)
        nn = unit(prev)
        frames.append((nn, unit(np.cross(tang[i], nn))))
    vs = []
    for i in range(n):
        nn, bb = frames[i]
        for j in range(sides):
            a = math.tau * j / sides
            vs.append(p[i] + rr[i] * (nn * math.cos(a) + bb * math.sin(a)))
    fs = []
    for i in range(n - 1):
        for j in range(sides):
            j1 = (j + 1) % sides
            fs.append((i * sides + j, i * sides + j1, (i + 1) * sides + j1, (i + 1) * sides + j))
    if caps:
        c0 = len(vs)
        vs.append(p[0])
        c1 = len(vs)
        vs.append(p[-1])
        for j in range(sides):
            j1 = (j + 1) % sides
            fs.append((c0, j1, j))
            fs.append((c1, (n - 1) * sides + j, (n - 1) * sides + j1))
    return np.asarray(vs, dtype=float), fs, rr, p


def ellipse_torus(center, rx, rz, tube, tilt=0.0, normal=(0.0, -1.0, 0.0), seg_major=28, seg_minor=8):
    """Smooth oval ring link lying in the plane perpendicular to ``normal``."""
    u, v, n = frame(normal)
    c, s = math.cos(tilt), math.sin(tilt)
    eu = unit(u * c - v * s)
    ev = unit(u * s + v * c)
    c0 = np.asarray(center, dtype=float).reshape(3)
    vs = []
    for i in range(seg_major):
        a = math.tau * i / seg_major
        pos = c0 + eu * (rx * math.cos(a)) + ev * (rz * math.sin(a))
        t = unit(eu * (-rx * math.sin(a)) + ev * (rz * math.cos(a)))
        radial = unit(np.cross(t, n))
        for j in range(seg_minor):
            b = math.tau * j / seg_minor
            vs.append(pos + tube * (radial * math.cos(b) + n * math.sin(b)))
    fs = []
    for i in range(seg_major):
        i1 = (i + 1) % seg_major
        for j in range(seg_minor):
            j1 = (j + 1) % seg_minor
            fs.append((i * seg_minor + j, i1 * seg_minor + j, i1 * seg_minor + j1, i * seg_minor + j1))
    return np.asarray(vs, dtype=float), fs


def helix_tube(center, axis, radius, tube, turns=2.2, pitch=0.0009, steps=36, sides=6):
    c0 = np.asarray(center, dtype=float)
    ax = unit(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = unit(np.cross(ax, ref))
    e2 = unit(np.cross(ax, e1))
    pts = []
    for i in range(steps + 1):
        t = i / steps
        a = math.tau * turns * t
        pts.append(c0 + ax * (pitch * turns * (t - 0.5)) + radius * (e1 * math.cos(a) + e2 * math.sin(a)))
    return tube_path(pts, tube, sides=sides, caps=True)[:2]


def rounded_rect(hw, hh, r, seg=5):
    r = max(0.0, min(r, hw, hh))
    pts = []
    for cx, cy, a0 in ((hw - r, hh - r, 0.0), (-(hw - r), hh - r, 90.0),
                       (-(hw - r), -(hh - r), 180.0), (hw - r, -(hh - r), 270.0)):
        for i in range(seg + 1):
            a = math.radians(a0 + 90.0 * i / seg)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.asarray(pts, dtype=float)


@dataclass(frozen=True)
class PinFrame:
    """Rolled local frame of the main hairpin star: U right, V up, N toward the camera."""
    origin: np.ndarray
    ux: np.ndarray
    vx: np.ndarray
    n: np.ndarray

    @classmethod
    def make(cls, center, normal, roll):
        u, v, n = frame(normal)
        c, s = math.cos(roll), math.sin(roll)
        return cls(np.asarray(center, dtype=float).reshape(3), u * c - v * s, u * s + v * c, n)

    def pt(self, U, V, N=0.0):
        return self.origin + self.ux * float(U) + self.vx * float(V) + self.n * float(N)

    def many(self, U, V, N):
        U = np.asarray(U, dtype=float).ravel()
        V = np.asarray(V, dtype=float).ravel()
        N = np.broadcast_to(np.asarray(N, dtype=float), U.shape).ravel()
        return (self.origin[None, :] + U[:, None] * self.ux[None, :] + V[:, None] * self.vx[None, :]
                + N[:, None] * self.n[None, :])


def rounded_plate(fr: PinFrame, cu, cv, hw, hh, corner, front, back, seg=5, bevel=0.00045,
                  mat_cap=GOLD, mat_bevel=POLISH, mat_edge=DEEP):
    """Bevelled rounded-rectangle plate lying in the (U, V) plane of ``fr``."""
    layers = [(bevel, front, mat_cap), (0.0, front - bevel, mat_bevel),
              (0.0, back + bevel, mat_bevel), (bevel, back, mat_cap)]
    rings = []
    for inset, z, _ in layers:
        pts = rounded_rect(hw - inset, hh - inset, max(corner - inset, 0.00015), seg)
        rings.append(fr.many(cu + pts[:, 0], cv + pts[:, 1], z))
    vs = list(np.vstack(rings))
    npts = len(rings[0])
    fs, mats = [], []
    for j in range(len(layers) - 1):
        a0, b0 = j * npts, (j + 1) * npts
        for i in range(npts):
            i1 = (i + 1) % npts
            fs.append((a0 + i, a0 + i1, b0 + i1, b0 + i))
            mats.append(int(layers[j][2]))
    cf = len(vs)
    vs.append(fr.pt(cu, cv, front))
    cb = len(vs)
    vs.append(fr.pt(cu, cv, back))
    for i in range(npts):
        i1 = (i + 1) % npts
        fs.append((cf, i, i1))
        mats.append(int(mat_cap))
        fs.append((cb, (len(layers) - 1) * npts + i1, (len(layers) - 1) * npts + i))
        mats.append(int(mat_cap))
    uv = np.zeros((len(vs), 2))
    return np.asarray(vs), fs, np.asarray(mats, dtype=np.int32), uv


def _tube_part(fr: PinFrame, pts, radii, sides=10, mat=POLISH):
    v, f = tube_path(pts, radii, sides=sides, caps=True)[:2]
    return v, f, np.full(len(f), mat, dtype=np.int32), np.zeros((len(v), 2))


def _sphere_part(center, radii, axes=None, nseg=10, nring=5, mat=POLISH):
    v, f = ellipsoid(center, radii, axes, nseg=nseg, nring=nring)
    return v, f, np.full(len(f), mat, dtype=np.int32), np.zeros((len(v), 2))


def clip_mesh(fr: PinFrame, sub_left=(-0.0045, -0.0367, -0.0039), sub_right=(0.0245, -0.0165, -0.0040)):
    """A shallow spring barrette behind the star.  Every articulated part keeps a micro gap.

    Measured fringe depth (V6 hair, rolled star frame): the fringe reaches forward to
    N = -7.4 mm near V = -26 mm, -10.7 mm near V = -22 mm and -11.8 mm near V = -18 mm,
    so the whole clip is kept in front of N = -10.2 mm and its leaves end above V = -21.6 mm.
    The spine is shifted 3.2 mm down the star plane so the lever knob never peeks around
    the upper-left silhouette; two thin mount bars reach the backs of the sub-stars."""
    fr0 = fr
    fr = PinFrame(fr.origin + fr.vx * (-0.0032), fr.ux, fr.vx, fr.n)
    parts = []
    # spring leaves (heights below are in this shifted frame; absolute V = frame V - 3.2 mm)
    parts.append(rounded_plate(fr, -0.0035, -0.00540, 0.0043, 0.01260, 0.0028, -0.00180, -0.00360))
    parts.append(rounded_plate(fr, -0.0035, -0.00560, 0.0040, 0.01280, 0.0026, -0.00780, -0.00960))
    # hinge barrel above both leaf ends (barrel bottom 0.00780 vs leaf top 0.0040 absolute V)
    v_bar = 0.00780 + 0.0022 + 0.0032
    p0, p1 = fr.pt(-0.0082, v_bar, -0.0070), fr.pt(0.0012, v_bar, -0.0070)
    parts.append(_tube_part(fr, [p0, p1], 0.0022, sides=18, mat=POLISH))
    # release lever tab above the barrel, then its rounded end knob (micro gaps each)
    tab_v0 = v_bar + 0.0022 + GAP + 0.0036
    parts.append(rounded_plate(fr, -0.0035, tab_v0, 0.0026, 0.0036, 0.0020, -0.0050, -0.0066,
                               mat_cap=GOLD, mat_bevel=POLISH, mat_edge=DEEP))
    knob_v = tab_v0 + 0.0036 + GAP + 0.0019
    parts.append(_sphere_part(fr.pt(-0.0035, knob_v, -0.0058), (0.0019, 0.0019, 0.0018),
                              (fr.ux, fr.vx, fr.n), nseg=10, nring=5, mat=POLISH))
    # spring coil around the barrel: centre-line radius = barrel + tube + gap
    coil_r = 0.0022 + 0.00046 + GAP
    coil = helix_tube(fr.pt(0.0014, v_bar, -0.0070), fr.ux, coil_r, 0.00046, turns=2.4,
                      pitch=0.00105, steps=48, sides=6)
    parts.append((coil[0], coil[1], np.full(len(coil[1]), POLISH, dtype=np.int32), np.zeros((len(coil[0]), 2))))
    # gripping teeth floating GAP in front of the bottom leaf inner face
    for vv in (-0.0133, -0.0098, -0.0063, -0.0028, 0.0007):
        parts.append(_sphere_part(fr.pt(-0.0035, vv, -0.00780 + GAP + 0.00085),
                                  (0.0026, 0.0013, 0.00085), (fr.ux, fr.vx, fr.n),
                                  nseg=8, nring=4, mat=POLISH))
    # rivet buttons on the BACK of the top leaf (never touch the star rim)
    for vv in (0.0037, -0.0076):
        parts.append(_sphere_part(fr.pt(-0.0035, vv, -0.00360 - GAP - 0.0010),
                                  (0.0010, 0.0010, 0.0010), (fr.ux, fr.vx, fr.n),
                                  nseg=8, nring=4, mat=POLISH))
    # mount bars: back of top leaf -> backs of the sub-stars, endpoints gap-separated
    rp = 0.0010
    n_start = -0.00360 - GAP - rp
    n_l = float(sub_left[2]) - 0.272 * 0.0022 - GAP - rp
    n_r = float(sub_right[2]) - 0.272 * 0.0022 - GAP - rp
    parts.append(_tube_part(fr, [fr.pt(-0.0068, -0.0103, n_start), fr.pt(-0.0068, -0.0168, n_l - 0.00015),
                                  fr0.pt(sub_left[0], sub_left[1], n_l)], rp, sides=8))
    parts.append(_tube_part(fr, [fr.pt(-0.0005, -0.0103, n_start - 0.0002),
                                  fr.pt(0.0085, -0.0168, n_r - 0.00015),
                                  fr0.pt(sub_right[0], sub_right[1], n_r)], rp, sides=8))
    return merge_parts(parts)

def earring_layout(side: float) -> dict:
    """Rest-space placement of the smooth chain, pearl drop and star pendant.

    The earring is a vertical stack of closed shells: every neighbour is separated by
    GAP metres, so no two findings intersect inside the single chain mesh."""
    s = float(side)
    cur = 1.5763
    lay: dict = {"side": s}
    # stud
    hz = 0.00125
    lay["stud"] = (s * 0.0860, -0.0718, cur - hz)
    cur -= 2.0 * hz + GAP
    # top oval loop
    hz = 0.00185 + 0.00042
    lay["hook"] = (s * 0.0868, -0.0722, cur - hz)
    cur -= 2.0 * hz + GAP
    # three interlocking-looking oval chain links, stacked with micro gaps
    links = []
    specs = ((0.0882, -0.0726, 0.00165, 0.00325, 0.00046, 0.30),
             (0.0894, -0.0729, 0.00165, 0.00305, 0.00046, -0.30),
             (0.0906, -0.0732, 0.00155, 0.00275, 0.00044, 0.26))
    for x, y, rx, rz, tube, tilt in specs:
        hz = rz + tube
        links.append((s * x, y, cur - hz, rx, rz, tube, tilt * s))
        cur -= 2.0 * hz + GAP
    lay["links"] = links
    # bail, gold bead caps and the smooth pearl
    hz = 0.00205 + 0.00042
    lay["bail"] = (s * 0.0922, -0.0735, cur - hz)
    cur -= 2.0 * hz + GAP
    hz = 0.00075
    lay["cap_top"] = (s * 0.0926, -0.0736, cur - hz)
    cur -= 2.0 * hz + GAP
    hz = 0.00360
    lay["pearl"] = (s * 0.0928, -0.0736, cur - hz)
    cur -= 2.0 * hz + GAP
    hz = 0.00075
    lay["cap_bottom"] = (s * 0.0930, -0.0736, cur - hz)
    cur -= 2.0 * hz + GAP
    # star pendant: its topmost vertex hangs GAP below the bottom cap
    sr, saspect, spower, sroll = 0.0074, 1.18, 2.8, -0.09 * s
    snormal = (0.20 * s, -0.96, 0.10)
    probe = build_star((0.0, 0.0, 0.0), sr, snormal, aspect=saspect, power=spower, roll=sroll)
    top_rel = max(float(probe["rim"][0][:, 2].max()), float(probe["core"][0][:, 2].max()))
    cz = cur - top_rel
    lay["star_center"] = (s * 0.0936, -0.0728, cz)
    lay["star_radius"] = sr
    lay["star_aspect"] = saspect
    lay["star_power"] = spower
    lay["star_roll"] = sroll
    lay["star_normal"] = snormal
    lay["star_top"] = cur
    return lay


def earring_chain(side: float):
    """Gold findings + fine link chain of one earring; pearl and star are separate objects."""
    lay = earring_layout(side)
    s = float(side)
    parts = []
    parts.append(_sphere_part(lay["stud"], (0.00130, 0.00110, 0.00125), nseg=12, nring=6, mat=POLISH))
    hx, hy, hz = lay["hook"]
    v, f = ellipse_torus((hx, hy, hz), 0.00125, 0.00185, 0.00042, tilt=0.20 * s,
                         normal=(0.12 * s, -0.98, 0.08), seg_major=24, seg_minor=8)
    parts.append((v, f, np.full(len(f), GOLD, dtype=np.int32), np.zeros((len(v), 2))))
    for k, (cx, cy, cz, rx, rz, tube, tilt) in enumerate(lay["links"]):
        v, f = ellipse_torus((cx, cy, cz), rx, rz, tube, tilt=tilt,
                             normal=(0.14 * s, -0.975, 0.08), seg_major=26, seg_minor=8)
        parts.append((v, f, np.full(len(f), GOLD if k % 2 else POLISH, dtype=np.int32), np.zeros((len(v), 2))))
    bx, by, bz = lay["bail"]
    v, f = ellipse_torus((bx, by, bz), 0.00135, 0.00205, 0.00042, tilt=0.0,
                         normal=(0.14 * s, -0.975, 0.08), seg_major=24, seg_minor=8)
    parts.append((v, f, np.full(len(f), GOLD, dtype=np.int32), np.zeros((len(v), 2))))
    for key in ("cap_top", "cap_bottom"):
        parts.append(_sphere_part(lay[key], (0.00105, 0.00105, 0.00075), nseg=10, nring=5, mat=POLISH))
    return merge_parts(parts)


def earring_pearl(side: float):
    lay = earring_layout(side)
    v, f = ellipsoid(lay["pearl"], (0.00265, 0.00245, 0.00360), nseg=16, nring=8)
    return v, f, np.zeros((len(v), 2))

# --------------------------------------------------------------------------- original iris texture


def _rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _ss(a, b, t):
    x = np.clip((t - a) / (b - a + 1.0e-12), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _tri_mask(x, y, tri, soft=0.012):
    (ax, ay), (bx, by), (cx, cy) = tri
    d1 = (x - bx) * (ay - by) - (ax - bx) * (y - by)
    d2 = (x - cx) * (by - cy) - (bx - cx) * (y - cy)
    d3 = (x - ax) * (cy - ay) - (cx - ax) * (y - ay)
    neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    inside = ~(neg & pos)
    area = abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) + 1.0e-9
    md = np.minimum(np.abs(d1), np.minimum(np.abs(d2), np.abs(d3))) / math.sqrt(area)
    return inside.astype(np.float32) * np.clip(md / soft, 0.0, 1.0)


def _facet_blocks(size: int = TEXTURE_SIZE):
    """Rasterise the crown facets in star-UV space and derive a cut-glass light model.

    Returns (label, gain, hi, lo, amt): ``label`` is the facet index per pixel (-1 outside),
    ``gain`` a luminance multiplier, ``hi``/``lo`` the facet highlight / shadow tints and
    ``amt`` how strongly the facet light model pulls the base gradient toward them.  The
    layout uses the same A/B/C/D rings as ``crystal_mesh`` (arc sampling 24) so the blocks
    line up with the real geometry for every star (UV is normalised by radius & aspect)."""
    m = 96
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []

    def vert(xx, yy, zz):
        xs.append(float(xx))
        ys.append(float(yy))
        zs.append(float(zz) * 0.14)
        return len(xs) - 1

    a = vert(0.0, 0.0, CRYSTAL_APEX_Z)
    b = []
    for k in range(8):
        ox, oy = outline_xy(np.array([k * math.pi / 4.0]), 1.0, DEFAULT_POWER)
        b.append(vert(float(ox[0]) * RING_B_SCALE, float(oy[0]) * RING_B_SCALE,
                      RING_B_Z_TIP if k % 2 == 0 else RING_B_Z_WAIST))
    c = []
    for j in range(16):
        ox, oy = outline_xy(np.array([j * math.pi / 8.0]), 1.0, DEFAULT_POWER)
        if j % 4 == 0:
            z = RING_C_Z_TIP
        elif j % 2 == 2:
            z = RING_C_Z_WAIST
        else:
            z = RING_C_Z_MID
        c.append(vert(float(ox[0]) * RING_C_SCALE, float(oy[0]) * RING_C_SCALE, z))
    th = arc_thetas(24, 1.0, DEFAULT_POWER)
    dox, doy = outline_xy(th, 1.0, DEFAULT_POWER)
    d = [vert(float(dox[i]) * CRYSTAL_SCALE, float(doy[i]) * CRYSTAL_SCALE, CRYSTAL_GIRDLE_Z) for i in range(m)]
    tris = []
    for k in range(8):
        tris.append((a, b[k], b[(k + 1) % 8]))
    for k in range(8):
        j = 2 * k
        tris.append((b[k], c[j], c[(j + 1) % 16]))
        tris.append((b[k], c[(j + 1) % 16], b[(k + 1) % 8]))
        tris.append((b[(k + 1) % 8], c[(j + 1) % 16], c[(j + 2) % 16]))
    cf = arc_fraction(np.arange(16) * math.pi / 8.0, 1.0, DEFAULT_POWER)
    bounds = np.empty(17, dtype=int)
    bounds[:16] = np.rint(cf * m).astype(int)
    bounds[0] = 0
    bounds[16] = m
    for j in range(16):
        lo, hi = int(bounds[j]), int(bounds[j + 1])
        cj, cj1 = c[j], c[(j + 1) % 16]
        for i in range(lo, hi):
            tris.append((cj, d[i % m], d[(i + 1) % m]))
        tris.append((cj, d[hi % m], cj1))
    v3 = np.array([xs, ys, zs], dtype=np.float64).T
    tri_arr = np.asarray(tris, dtype=np.int32)
    p0, p1, p2 = v3[tri_arr[:, 0]], v3[tri_arr[:, 1]], v3[tri_arr[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1.0e-12
    n *= np.where(n[:, 2] < 0, -1.0, 1.0)[:, None]          # outward = toward +z (viewer)
    light = np.array([-0.50, 0.60, 0.62])
    light /= np.linalg.norm(light)
    half = light + np.array([0.0, 0.0, 1.0])
    half /= np.linalg.norm(half)
    lam = n @ light
    spec = np.clip(n @ half, 0.0, 1.0) ** 14
    gain = np.clip(0.90 + 0.42 * (lam - 0.55), 0.66, 1.20) + 0.20 * spec
    hi = np.empty((len(tris), 3), dtype=np.float32)
    lo = np.empty((len(tris), 3), dtype=np.float32)
    icy, royal = _rgb("#C8F4FF"), _rgb("#1232B4")
    rose, indigo = _rgb("#FFC6F2"), _rgb("#3A12A0")
    left = n[:, 0] < 0.0
    hi[left] = icy
    hi[~left] = rose
    lo[left] = royal
    lo[~left] = indigo
    # facet light amount: grazing facets lean toward the shadow tint, facing ones toward highlight
    facing = np.clip((lam + 0.35) / 1.25, 0.0, 1.0)
    amt = np.clip(np.abs(facing - 0.52) * 1.35 + 0.10, 0.0, 0.62)
    # pixel rasterisation
    g = ((np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0)
    label = np.full((size, size), -1, dtype=np.int16)
    for t_idx, (i0, i1, i2) in enumerate(tris):
        q0, q1, q2 = v3[i0], v3[i1], v3[i2]
        j0 = int(np.clip(math.floor((min(q0[0], q1[0], q2[0]) + 1.0) * 0.5 * size) - 1, 0, size - 1))
        j1 = int(np.clip(math.ceil((max(q0[0], q1[0], q2[0]) + 1.0) * 0.5 * size) + 1, 0, size))
        k0 = int(np.clip(math.floor((min(q0[1], q1[1], q2[1]) + 1.0) * 0.5 * size) - 1, 0, size - 1))
        k1 = int(np.clip(math.ceil((max(q0[1], q1[1], q2[1]) + 1.0) * 0.5 * size) + 1, 0, size))
        gx = g[j0:j1][None, :]
        gy = g[k0:k1][:, None]
        e0 = (q1[0] - q0[0]) * (q2[1] - q0[1]) - (q1[1] - q0[1]) * (q2[0] - q0[0])
        if abs(e0) < 1.0e-14:
            continue
        w1 = ((gx - q0[0]) * (q2[1] - q0[1]) - (gy - q0[1]) * (q2[0] - q0[0])) / e0
        w2 = ((q1[0] - q0[0]) * (gy - q0[1]) - (q1[1] - q0[1]) * (gx - q0[0])) / e0
        inside = (w1 >= -1.0e-4) & (w2 >= -1.0e-4) & (w1 + w2 <= 1.0 + 1.0e-4)
        sub = label[k0:k1, j0:j1]
        sub[inside] = t_idx
    return label, gain, hi, lo, amt, n


def _facet_shade(c, size):
    """Apply the facet light model + crisp cut lines to an (H, W, 3) float image."""
    label, gain, hi, lo, amt, nrm = _facet_blocks(size)
    valid = label >= 0
    lab = label[valid]
    cc = c[valid]
    g = gain[lab].astype(np.float32)
    a = amt[lab].astype(np.float32)
    w = np.clip(1.0 + nrm[lab][:, 0] * 1.6, 0.0, 1.0)[:, None].astype(np.float32)
    hi_px = hi[lab]
    lo_px = lo[lab]
    cc = cc * g[:, None]
    mixc = lo_px * (1.0 - w) + hi_px * w
    cc = cc + (mixc - cc) * a[:, None]
    # saturation lift on the facet blocks
    mean = cc.mean(axis=1, keepdims=True)
    cc = np.clip(mean + (cc - mean) * 1.22, 0.0, 1.0)
    c[valid] = cc
    # crisp cut lines on facet borders (1 px light edge + darker sub-edge is too busy; light only)
    lab32 = label.astype(np.int32)
    edge = (lab32 != np.roll(lab32, 1, axis=0)) | (lab32 != np.roll(lab32, 1, axis=1))
    edge &= valid
    c[edge] = np.clip(c[edge] * 1.0 + (_rgb("#FFFFFF") - c[edge]) * 0.30, 0.0, 1.0)
    # and a soft inner shadow just inside each border for depth
    inner = ~edge & ((lab32 != np.roll(lab32, 2, axis=0)) | (lab32 != np.roll(lab32, 2, axis=1))) & valid
    c[inner] = c[inner] * 0.82
    return c

def star_iris_rgb(size: int = TEXTURE_SIZE) -> np.ndarray:
    """Original refraction gradient / starburst for the crystal crown (sRGB floats).

    Layer order: aurora gradient -> cut-glass facet blocks (gain + per-facet tints + cut
    lines) -> prismatic ribbons -> small colour shards -> refraction shadows -> slim white
    star rays with a small central flare -> sparkles -> girdle band -> fine grain."""
    g = (np.arange(size, dtype=np.float32) + 0.5) / size
    uu, vv = np.meshgrid(g, g)
    x = uu * 2.0 - 1.0
    y = vv * 2.0 - 1.0
    ax, ay = np.abs(x), np.abs(y)
    # ---- horizontal aurora: ice-blue arms on the left, orchid-violet on the right
    stops = [-1.0, -0.82, -0.58, -0.32, -0.08, 0.04, 0.18, 0.44, 0.68, 0.88, 1.0]
    cols = [_rgb(c) for c in ("#0C74E4", "#1590EC", "#1FA9F4", "#35BCF8", "#A8D6FF", "#FFDDFF",
                              "#EC90F4", "#AC55EE", "#8335DC", "#6A2ACB", "#4B1CB2")]
    c = np.stack([np.interp(x, stops, [col[k] for col in cols]) for k in range(3)], axis=-1).astype(np.float32)
    # ---- vertical refraction lobes (kept gentle: the facet blocks carry the contrast)
    tl = _ss(0.0, 1.0, -x) * _ss(-0.15, 1.0, y)
    bl = _ss(0.0, 1.0, -x) * _ss(-0.15, 1.0, -y)
    tr = _ss(0.0, 1.0, x) * _ss(-0.15, 1.0, y)
    br = _ss(0.0, 1.0, x) * _ss(-0.15, 1.0, -y)
    c += tl[..., None] * (_rgb("#B4F0FF") - c) * 0.26
    c += bl[..., None] * (_rgb("#143EC2") - c) * 0.38
    c += tr[..., None] * (_rgb("#FFA6EC") - c) * 0.28
    c += br[..., None] * (_rgb("#35109E") - c) * 0.44
    # ---- cut-glass facets (aligned with the real crown triangles)
    c = _facet_shade(c, size)
    # ---- prismatic caustic ribbons laid along the four crystal arms
    def ribbon(gx, gy, angle, width, curve, phase):
        a = math.radians(angle)
        d = (x - gx) * math.sin(a) - (y - gy) * math.cos(a) + curve * np.sin(6.0 * y + 1.1 * x + phase)
        return np.exp(-(d / width) ** 2).astype(np.float32)
    wing_l = _ss(0.10, 0.34, -x) * (1.0 - _ss(0.10, 0.26, ay))
    wing_r = _ss(0.10, 0.34, x) * (1.0 - _ss(0.10, 0.26, ay))
    wing_t = _ss(0.12, 0.34, y) * (1.0 - _ss(0.08, 0.24, ax))
    wing_b = _ss(0.12, 0.34, -y) * (1.0 - _ss(0.08, 0.24, ax))
    r1 = ribbon(-0.56, 0.055, 13.0, 0.036, 0.030, 0.4) * wing_l
    r2 = ribbon(-0.44, -0.085, -12.0, 0.030, 0.028, 1.9) * wing_l
    r3 = ribbon(0.52, 0.055, -14.0, 0.034, 0.030, 2.7) * wing_r
    r4 = ribbon(0.44, -0.085, 15.0, 0.028, 0.028, 0.9) * wing_r
    r5 = ribbon(-0.055, 0.50, 78.0, 0.034, 0.024, 2.1) * wing_t
    r6 = ribbon(0.055, -0.48, -78.0, 0.034, 0.024, 1.3) * wing_b
    c += r1[..., None] * (_rgb("#D8FAFF") - c) * 0.46
    c += r2[..., None] * (_rgb("#6FD4FF") - c) * 0.40
    c += r3[..., None] * (_rgb("#FFD6F8") - c) * 0.44
    c += r4[..., None] * (_rgb("#EE9EFF") - c) * 0.38
    c += r5[..., None] * (_rgb("#FFC8F4") - c) * 0.40
    c += r6[..., None] * (_rgb("#82DCFF") - c) * 0.38
    # ---- soft rainbow shimmer (total internal reflection)
    irid = 0.5 + 0.5 * np.cos(math.tau * (1.15 * (x * 0.72 + y * 0.41) + 0.10 * np.sin(3.4 * y - 1.2 * x)))
    rainbow = np.stack([0.55 + 0.45 * np.cos(math.tau * (irid * 0.82 + 0.00)),
                        0.58 + 0.42 * np.cos(math.tau * (irid * 0.82 + 0.30)),
                        0.62 + 0.38 * np.cos(math.tau * (irid * 0.82 + 0.62))], axis=-1).astype(np.float32)
    c = c * 0.92 + (c * rainbow) * 0.08
    # ---- cut-glass colour shards (pale ice on the left, rose-violet on the right)
    shards = [
        ([(-0.74, 0.030), (-0.28, 0.120), (-0.45, -0.090)], "#CFF7FF", 0.44),
        ([(-0.62, 0.140), (-0.38, 0.030), (-0.52, 0.090)], "#A8E6FF", 0.36),
        ([(-0.60, -0.050), (-0.38, -0.170), (-0.25, -0.060)], "#6CC4FF", 0.36),
        ([(0.28, 0.030), (0.52, 0.105), (0.45, 0.015)], "#FFD0F6", 0.48),
        ([(0.24, -0.050), (0.54, -0.110), (0.46, -0.030)], "#DEA2FF", 0.42),
        ([(0.55, 0.045), (0.76, 0.035), (0.64, -0.035)], "#B06EFF", 0.40),
        ([(-0.040, 0.260), (0.055, 0.500), (-0.060, 0.430)], "#FFD4F4", 0.40),
        ([(0.045, 0.320), (0.100, 0.450), (0.010, 0.430)], "#F0ACFF", 0.36),
        ([(-0.050, -0.300), (-0.100, -0.560), (0.020, -0.470)], "#7CD4FF", 0.40),
        ([(0.040, -0.260), (0.140, -0.450), (0.050, -0.500)], "#5E3AD8", 0.38),
    ]
    for tri, col, alpha in shards:
        m = _tri_mask(x, y, tri, soft=0.009)
        c += m[..., None] * (_rgb(col) - c) * alpha
    # ---- refraction shadow beneath the horizontal ray and right of the vertical ray
    sh = np.exp(-((y + 0.036 * (1.0 - ax) + 0.019) / (0.021 + 0.038 * (1.0 - ax))) ** 2) * _ss(0.08, 0.30, ax)
    sv = np.exp(-((x - 0.036 * (1.0 - ay) - 0.012) / (0.021 + 0.032 * (1.0 - ay))) ** 2) * _ss(0.08, 0.30, ay)
    c += np.clip(sh + sv, 0.0, 1.0)[..., None] * (_rgb("#24209A") - c) * 0.28
    # ---- four slim white star rays from the centre to the tips + small central flare
    wy = 0.011 + 0.030 * (1.0 - ax) ** 1.6
    wx = 0.011 + 0.030 * (1.0 - ay) ** 1.6
    ray = np.maximum(np.exp(-(y / wy) ** 2) * _ss(1.05, 0.90, ax),
                     np.exp(-(x / wx) ** 2) * _ss(1.05, 0.90, ay))
    core = np.exp(-((x * x + y * y) / 0.0042) ** 1.08)
    c += np.clip(ray * 0.76 * (0.70 + 0.30 * (1.0 - np.hypot(x, y))), 0.0, 1.0)[..., None] * (_rgb("#FFFFFF") - c)
    c += np.clip(core * 0.78, 0.0, 1.0)[..., None] * (_rgb("#FFFFFF") - c)
    # ---- tiny four-point sparkles (as on the ribbon star of 道具4, kept subtle)
    for gx, gy, sx, sy, amp in ((-0.36, 0.050, 0.036, 0.032, 0.55), (0.34, -0.050, 0.036, 0.032, 0.50),
                                (0.036, 0.355, 0.028, 0.036, 0.46), (-0.036, -0.345, 0.028, 0.036, 0.42)):
        dx, dy = (x - gx) / sx, (y - gy) / sy
        gl = np.exp(-np.abs(dx) * 4.6) * np.exp(-(dy / 0.16) ** 2) + np.exp(-np.abs(dy) * 4.8) * np.exp(-(dx / 0.15) ** 2)
        c += np.clip(gl * amp, 0.0, 1.0)[..., None] * (_rgb("#FFFFFF") - c)
    # ---- total internal reflection band at the crystal girdle
    q = ax ** (2.0 / DEFAULT_POWER) + ay ** (2.0 / DEFAULT_POWER)
    edge = np.exp(-((q - 0.930) / 0.040) ** 2)
    inner = np.exp(-((q - 0.800) / 0.045) ** 2)
    c += (edge * 0.20)[..., None] * (_rgb("#FFF2FF") - c)
    c += inner[..., None] * (_rgb("#2A50E0") - c) * 0.26 * _ss(0.0, 0.35, -x)[..., None]
    c += inner[..., None] * (_rgb("#FF6ADE") - c) * 0.24 * _ss(0.0, 0.35, x)[..., None]
    # ---- very light film grain / dither so the 8-bit gradient does not band
    rng = np.random.default_rng(20261227)
    c += rng.normal(0.0, 0.0045, size=(*c.shape[:2], 1)).astype(np.float32)
    return np.clip(c, 0.0, 1.0).astype(np.float32)

def _write_png(path: Path, rgb_u8: np.ndarray) -> None:
    h, w, _ = rgb_u8.shape
    rows = [b"\x00" + rgb_u8[row].tobytes() for row in range(h)]
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def texture_dir() -> Path:
    from common.paths import ROOT
    target = Path(ROOT) / "jewels"
    try:
        target.mkdir(parents=True, exist_ok=True)
        probe = target / ".probe"
        probe.write_bytes(b"1")
        probe.unlink(missing_ok=True)
        return target
    except OSError:
        return Path(tempfile.gettempdir()) / "gemini_v6_jewel_textures"


def ensure_iris_texture(force: bool = False) -> Path:
    """Generate (once) the packed-source 2048x2048 star iris PNG and return its path."""
    target = texture_dir()
    target.mkdir(parents=True, exist_ok=True)
    path = target / TEXTURE_FILE
    if path.exists() and not force:
        try:
            head = path.read_bytes()[:24]
            w, h = struct.unpack(">II", head[16:24])
            if w == TEXTURE_SIZE and h == TEXTURE_SIZE:
                return path
        except Exception:
            pass
    rgb = star_iris_rgb(TEXTURE_SIZE)
    img = (rgb * 255.0 + 0.5).astype(np.uint8)[::-1].copy()   # PNG row 0 = top = V 1
    _write_png(path, img)
    return path
