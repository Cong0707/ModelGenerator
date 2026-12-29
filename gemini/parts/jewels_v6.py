"""星饰的镶口、爪珠、刻面与折射画稿。成网和画稿共用同一份切面拓扑。"""
from __future__ import annotations

import math
from pathlib import Path
import struct
import zlib

import numpy as np

from common import ornament as metal

# material slots used by the jewellery meshes (index -> meaning)
GOLD, POLISH, DEEP = 0, 1, 2          # rim / clip / fittings gold slots
GEM, GEM_BACK = 0, 1                  # crystal slots
TEXTURE_FILE = "gemini_star_iris_v6_2048.png"
TEXTURE_SIZE = 2048

# 凹超椭圆：幂次控制腰身；半径决定分段与镶口厚度，不能用变换后的外接框重分档。
DEFAULT_POWER = 3.6
ARC_SAMPLES = 2049
THICK_RATIO = .14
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
RING_C_Z_TIP, RING_C_Z_MID = .575, .440
BEAD_SCALE = 0.879                    # middle of the bezel-top groove (0.874..0.884)
BEAD_RADIUS_UNITS = 0.0145            # fraction of star radius
CLAW_PATH_S = np.array([0.902, 0.892, 0.878, 0.860, 0.838, 0.814, 0.792, 0.772, 0.756])
CLAW_PATH_R = np.array([0.007, 0.013, 0.018, 0.020, 0.020, 0.018, 0.014, 0.009, 0.004])
CLAW_PATH_RISE = np.array([0.000, 0.008, 0.018, 0.026, 0.028, 0.022, 0.012, 0.006, 0.002])
CLAW_MARGIN = 2.0e-5                   # extra metres above the stacking gap


def thickness(radius):
    return max(.0022, THICK_RATIO*radius)


def _bezel_profile(zb0):
    top = zb0 + BEZEL_RISE
    return np.array([
        (0.918, zb0, DEEP), (0.918, zb0 + 0.030, GOLD), (0.910, zb0 + 0.150, GOLD),
        (0.894, top, POLISH), (0.888, top, POLISH), (0.884, top - 0.035, DEEP),
        (0.874, top - 0.035, DEEP), (0.870, top, POLISH), (0.856, top, POLISH),
        (0.846, zb0 + 0.120, DEEP), (0.832, zb0 + 0.045, DEEP), (0.822, zb0 + 0.030, DEEP),
        (0.822, zb0, DEEP), (0.870, zb0, GOLD),
    ], dtype=float)


def _crown(outline):
    """冠顶、八点圈、十六点圈、腰棱；返回两个用途共用的局部坐标与三角形。"""
    b, c = np.arange(8), np.arange(16)
    at = c*math.pi/8
    x, y = outline.xy(b*math.pi/4)
    xb, yb = x*RING_B_SCALE, y*RING_B_SCALE
    xc, yc = outline.xy(at)
    xd, yd = outline.xy(outline.theta)
    m = len(xd)
    # 十六点圈仅四个轴尖升高，其余切面在同一台阶上。
    vertices = np.column_stack((
        np.r_[0., xb, xc*RING_C_SCALE, xd*CRYSTAL_SCALE],
        np.r_[0., yb, yc*RING_C_SCALE, yd*CRYSTAL_SCALE],
        np.r_[CRYSTAL_APEX_Z, np.where(b%2 == 0, RING_B_Z_TIP, RING_B_Z_WAIST),
              np.where(c%4 == 0, RING_C_Z_TIP, RING_C_Z_MID), np.full(m, CRYSTAL_GIRDLE_Z)],
    ))
    first = 1 + len(b)
    waist = first + len(c)
    faces, bright = [], []

    def cut(i, j, k, polish):
        faces.append((i, j, k))
        bright.append(polish)

    for i in range(len(b)):
        cut(0, 1+i, 1+(i+1)%8, i%2 == 0)
    for i in range(len(b)):
        left, right, mid = 1+i, 1+(i+1)%8, first+2*i+1
        cut(left, mid-1, mid, True)
        cut(left, mid, right, False)
        cut(right, mid, first+(2*i+2)%16, True)
    bounds = outline.indices(at)
    for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        for j in range(lo, hi):
            cut(first+i, waist+j, waist+(j+1)%m, (j-lo)%2 == 0)
        cut(first+i, waist+hi%m, first+(i+1)%16, (hi-lo)%2 == 0)
    return vertices, faces, bright


def _crystal(plane, outline, radius, depth, gold_only):
    xyz, faces, bright = _crown(outline)
    m, back = len(outline.theta), len(xyz)
    waist = back-m
    faces.extend((back, waist+(i+1)%m, waist+i) for i in range(m))
    front = np.where(bright, POLISH, GOLD) if gold_only else np.full(len(bright), GEM)
    slots = np.r_[front, np.full(m, DEEP if gold_only else GEM_BACK)]
    x, y, z = np.vstack((xyz, (0., 0., CRYSTAL_BACK_Z))).T
    uv = np.stack((.5 + .5*x, .5 + .5*y/outline.aspect), axis=1)
    return metal.part(plane.pt(x*radius, y*radius, z*depth), faces, slots, uv)


def _rim(plane, outline, radius, depth, divisions):
    gap = GAP/depth
    floor = HALO_TOP_Z + gap
    top = floor + BEZEL_RISE
    for profile in (HALO, _bezel_profile(floor)):
        yield metal.bezel(plane, outline, profile, radius, depth)

    # 四个爪共用同一拱线，沿各自的径向平面弯起，端面各保留一个中心点。
    height = top + (gap + CLAW_MARGIN/depth + CLAW_PATH_R/THICK_RATIO + CLAW_PATH_RISE)
    for dx, dy in ((1., 0.), (0., 1.), (-1., 0.), (0., -1.)):
        line = plane.pt(CLAW_PATH_S*dx*radius, CLAW_PATH_S*dy*radius, height*depth)
        v, f, slots, _ = metal.wire(line, CLAW_PATH_R*radius, 8, POLISH, side=plane.vx*dx - plane.ux*dy)
        local = v - plane.origin
        uv = np.stack((.5 + .5*(local @ plane.ux/radius),
                       .5 + .5*(local @ plane.vx/radius)/outline.aspect), axis=1)
        yield v, f, slots, uv

    # 按实际采样弧内插，不拿极角间距代替珠距。
    count = divisions//4 - 2
    fraction = np.linspace(0., 1., count+2)[1:-1]
    t = np.interp(fraction, np.linspace(0., 1., divisions+1), outline.quarter)
    r = BEAD_RADIUS_UNITS*radius
    axes = plane.ux, plane.vx, plane.n
    for q in range(4):
        x, y = outline.xy(q*(math.pi/2) + t)
        centers = plane.pt(x*BEAD_SCALE*radius, y*BEAD_SCALE*radius, (top+gap)*depth+r)
        for center in centers:
            yield metal.bead(center, (r, r, r), POLISH, segments=8, rings=4, axes=axes)


def build_star(center, radius, normal=(0., -1., 0.), aspect=1., power=DEFAULT_POWER,
               roll=0., gold_only=False):
    """构成独立金属围托与刻面芯；尺寸、法线与旋向在静息米制空间指定。"""
    radius = float(radius)
    if radius <= 0. or not .6 <= aspect <= 1.8:
        raise ValueError("星饰需正半径及 0.6–1.8 的纵横比")
    divisions = 24 if radius >= .030 else (20 if radius >= .016 else 16)
    plane = metal.Plane.rolled(center, normal, roll)
    outline = metal.Lame(aspect, power, divisions, ARC_SAMPLES)
    depth = thickness(radius)
    return {"rim": metal.join(_rim(plane, outline, radius, depth, divisions)),
            "core": _crystal(plane, outline, radius, depth, gold_only),
            "girdle": slice(-len(outline.theta)-1, -1)}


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
    """按与实物相同的切面工艺栅格化 24 段标准画稿；不含背锥。"""
    v3, tris, _ = _crown(metal.Lame(1., DEFAULT_POWER, 24, ARC_SAMPLES))
    v3[:, 2] *= THICK_RATIO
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


def ensure_iris_texture(force: bool = False) -> Path:
    """Generate the packed-source crystal map once under the active asset root."""
    from common.paths import ROOT
    target = Path(ROOT) / "jewels"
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
