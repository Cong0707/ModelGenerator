"""无场景依赖的布面画笔：米制纸样、周期 UV、局部绣印与色层。

坐标、染料和图案排布由画稿传入。路径总是调用传入画布本身的画笔，
以便同一份画稿既可着色，也可在小样上记录刺绣的立体轨迹。
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from common import stitch
from common.stitch import TAU, Thread, ss

type Point = tuple[float, float]
type Line = Callable[[float], Point]
type Range = float | tuple[float, float]
type Field = np.ndarray


def rgb(h: str, *, dtype=np.float32) -> Field:
    """Decode at the requested precision: never widen a rounded thread swatch."""
    h = h.strip()
    if dtype is np.float32:
        return stitch.hexc(h)
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=dtype)


def tohex(c: Any) -> str:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return "#" + "".join(f"{int(round(float(v) * 255.0)):02X}" for v in c[:3])


def mix_hex(a: str, b: str, t: float) -> str:
    return tohex(rgb(a) * (1.0 - t) + rgb(b) * t)


def scale_hex(a: str, k: float) -> str:
    return tohex(rgb(a) * k)


def hex_luma(h: str) -> float:
    c = rgb(h)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def linear_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


def srgb_hex(rgb_linear: Sequence[float]) -> str:
    return tohex([linear_to_srgb(v) for v in rgb_linear[:3]])


def hsv(h: str) -> tuple[float, float, float]:
    c = rgb(h)
    r, g, b = (float(v) for v in c)
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d < 1e-6:
        hue = 0.0
    elif mx == r:
        hue = ((g - b) / d) % 6.0
    elif mx == g:
        hue = (b - r) / d + 2.0
    else:
        hue = (r - g) / d + 4.0
    return hue / 6.0, (d / mx if mx > 1e-6 else 0.0), mx


def gradient(values: Field, positions: Sequence[float], stops: Sequence[str]) -> Field:
    """Interpolate RGB independently; only the supplied strip, not the entire fabric."""
    t = np.array(positions, dtype=np.float32)
    colours = np.array([rgb(c) for c in stops], dtype=np.float32)
    return np.stack([np.interp(values, t, channel) for channel in colours.T], axis=-1).astype(np.float32)


def thread_ramp(light: Field, pal: Thread) -> Field:
    """A three-stop specular ramp shared by curved and faceted embroidery."""
    d, m, l = (rgb(c) for c in pal)
    lo = d + (m - d) * np.clip(light * 2.0, 0, 1)[..., None]
    hi = m + (l - m) * np.clip(light * 2.0 - 1.0, 0, 1)[..., None]
    return np.where((light < 0.5)[..., None], lo, hi).astype(np.float32)


def pixel_noise(rng: np.random.Generator, h: int, w: int, sigma: float) -> Field:
    """零均值、单位方差的平滑噪声（sigma 像素）的 float32 数组。"""
    q = rng.standard_normal((h, w), dtype=np.float32)
    if sigma > 0.05:
        q = gaussian_filter(q, sigma, mode=("reflect", "wrap"))
    q -= q.mean()
    sd = float(q.std())
    return (q / max(sd, 1e-6)).astype(np.float32)


def _ridge_pair(a: Field, b: Field, width: float) -> Field:
    """Distance fields from both diagonals, width in repeat units."""
    return np.maximum(np.exp(-((a / width) ** 2)), np.exp(-((b / width) ** 2)))


def diamond_net(w: int, h: int, cells: int, width_px: float, offset: float = 0.0, *,
                relative: bool = False) -> Field:
    """Periodically close the diagonal mesh; optionally specify width as a fraction of a cell."""
    x = (np.arange(w, dtype=np.float32) + 0.5)[None, :]
    y = (np.arange(h, dtype=np.float32) + 0.5)[:, None]
    s = w / cells
    q1 = np.mod((x + y + offset * s) / s + 0.5, 1.0) - 0.5
    q2 = np.mod((x - y + offset * s) / s + 0.5, 1.0) - 0.5
    return _ridge_pair(q1, q2, width_px if relative else width_px / s).astype(np.float32)


def figured_grid(u: Field, v: Field, cell: float, line: float, *, aspect: float, rays: int,
                 halo: Point, dot: float, ring: Point, resolution: Field | None = None) -> Field:
    """Lozenge repeat with a radial centre; a coarse row averages unresolved spokes only."""
    x, y = u / cell, v / (cell * aspect)
    a, b = x + y, x - y
    net = _ridge_pair(np.abs(a - np.round(a)), np.abs(b - np.round(b)), line)
    i, j = np.round(a - 0.5), np.round(b - 0.5)
    dx, dy = x - (i + j + 1) / 2, (y - (i - j) / 2) * aspect
    radius = np.hypot(dx, dy)
    lit = np.cos(np.arctan2(dy, dx) * rays) > 0
    if resolution is None:
        spokes = 0.35 + 0.65 * lit
    else:
        visibility = np.clip(cell * halo[0] * TAU / rays / resolution - 0.5, 0, 1)[:, None]
        spokes = 0.675 + (0.65 * lit - 0.325) * visibility
    fringe = np.exp(-(((radius - halo[0]) / halo[1]) ** 2)) * spokes
    centre = np.exp(-((radius / dot) ** 2))
    rim = np.exp(-(((radius - ring[0]) / ring[1]) ** 2))
    return np.clip(net * 0.75 + fringe + centre + 0.8 * rim, 0, 1)


def metric_twill(x: Field, y: Field, pitch: float, gain: float, *,
                 resolution: Field | None = None, fade: float = 0.0) -> Field:
    """Single rib in physical units; preserve the per-row sampling of non-linear layout maps."""
    if resolution is not None:
        gain = gain * np.clip(pitch / resolution - fade, 0, 1)[:, None]
    return gain * np.sin((x + y) * TAU / pitch)


def twill_field(u1: np.ndarray, v1: np.ndarray, nu: int, nv: int, slant: float = 1.0, seed: float = 0.0) -> np.ndarray:
    """2/2 斜纹的平行斜向浮线 + 细经纱/纬纱颤动，约 [-1, 1]。u1 (1,W), v1 (H,1)。

    主项是沿布面斜走的平行浮线（不是菱形网格）；第二项是同一斜纹的两倍频细棱；
    第三项沿经纱方向缓慢起伏，给每根纱一点无规则的手织感。"""
    p = nu * u1 + slant * nv * v1
    rib = np.sin(TAU * p + seed)
    fine = np.sin(TAU * (2.0 * p + 0.18) + seed * 0.7 + 0.35 * np.sin(TAU * 0.5 * p))
    warp = np.sin(TAU * (2.0 * nu * u1 - slant * 0.11 * nv * v1) + 0.7)
    return (0.64 * rib + 0.21 * fine + 0.15 * warp).astype(np.float32)


def plain_field(u1: np.ndarray, v1: np.ndarray, nu: int, nv: int, seed: float = 0.0) -> np.ndarray:
    """平纹/细纱：经纬交叉点的小方粒，约 [-1, 1]。"""
    a = np.cos(TAU * nu * u1 + seed) * np.cos(TAU * nv * v1 + 0.4 + seed * 0.3)
    b = np.sin(TAU * (nu * u1 + 0.5) + seed * 1.3) * 0.35
    return (0.8 * a + b).astype(np.float32)


def chevron(u: Field, v: Field, count: Point, slant: float, phase: float,
            width: float, gain: float, reverse: float | None = None) -> Field:
    """One or two oppositely sloping zigzag thread families."""
    tri = np.abs(np.mod(u * count[0], 1.0) - 0.5) * 2.0
    a = v * count[1]
    lines = np.exp(-((((a + tri * slant) + phase) % 1.0 - 0.5) / width) ** 2)
    if reverse is not None:
        lines += np.exp(-((((a - tri * slant + phase) % 1.0) - 0.5) / reverse) ** 2)
    return np.clip(lines * gain, 0.0, 1.0).astype(np.float32)


def cosine_sheen(sheet: stitch.Sheet, phase: Field, power: float, amount: float) -> None:
    band = (0.5 + 0.5 * np.cos(TAU * phase)) ** power
    sheet.light[:] = np.maximum(sheet.light, (amount * band).astype(np.float32))


def folds(cv: WovenUV, waves: Sequence[tuple[float, float, float]], seed: float = 0.0) -> Field:
    """不可公度波叠加的垂坠场，约 [-1, 1]；(ku, kv, amp)。"""
    rng = np.random.default_rng(cv.seed + int(seed * 977))
    f = np.zeros((cv.h, cv.w), dtype=np.float32)
    norm = 0.0
    for ku, kv, amp in waves:
        f += np.float32(amp) * np.sin(TAU * (ku * cv.u1 + kv * cv.v1) + rng.uniform(0.0, TAU)).astype(np.float32)
        norm += abs(amp)
    return f / max(norm * 0.62, 1e-6)


def light_folds(cv: WovenUV, f: Field, depth: float, light: float, weight: Field | None = None) -> None:
    w = 1.0 if weight is None else weight
    neg = np.clip(-f, 0.0, 1.6)
    pos = np.clip(f, 0.0, 1.6)
    cv.s.tone[:] = np.clip(cv.s.tone + depth * neg * w, 0.0, 1.35)
    cv.s.light[:] = np.maximum(cv.s.light, light * pos * w)


def gather_field(cv: WovenUV, rng: np.random.Generator, rings: Sequence[tuple[int, float, float, float]]) -> Field:
    """环向聚褶场（u 周期闭合）：rings = [(lobes, width 均值, width 抖动, 幅值)]。"""
    u = cv.u1
    out = np.zeros((cv.h, cv.w), dtype=np.float32)
    for lobes, width, jitter, amp in rings:
        for i in range(lobes):
            c = (i + 0.5 + rng.uniform(-0.35, 0.35)) / lobes
            w = max(0.004, width * (1.0 + rng.uniform(-jitter, jitter)))
            a = amp * rng.uniform(0.55, 1.0) * (1.0 if rng.random() < 0.6 else -0.7)
            du = np.mod(u - c + 0.5, 1.0) - 0.5
            out += np.float32(a) * np.exp(-0.5 * (du / w) ** 2).astype(np.float32)
    return out


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def fold_rows(painter: Any, rows: Iterable[tuple], controls: Sequence[Point], *,
              axis: float = 0.0, direction: int = 1, start_y: float | None = None, **profile) -> None:
    """Lay out endpoint-driven folds. Control fractions in the two axes are independent.

    start_y lets a path begin beyond the edge without stretching the drawing inside.
    Iterate the input lazily: a stroke may itself consume the next random number.
    """
    for u0, v0, u1, v1, width, side, amp in rows:
        def xy(u, v):
            return (axis + direction * u, v)
        path = [xy(u0, v0 if start_y is None else start_y)]
        path.extend(xy(lerp(u0, u1, a), lerp(v0, v1, b)) for a, b in controls)
        path.append(xy(u1, v1))
        painter.fold(path, width, side, amp, **profile)


def fan(painter: Any, rng: np.random.Generator, rows: Iterable[tuple], *, head: float, pivot: Point,
        lean: float, stretch: float = 0.0, **profile) -> None:
    """Pinned folds with a common pivot ratio and independent lateral drift.

    Consume one row at a time so that the next anchor is sampled after the previous stroke.
    """
    for x, y, width, side, amplitude in rows:
        offset = lean * rng.normal()
        end = y * (1 + stretch * rng.normal()) if stretch else y
        guide = [(x, head), (x + offset * pivot[0], y * pivot[1]), (x + offset, end)]
        if side is None:
            side = 1 if rng.random() < 0.5 else -1
        painter.fold(guide, width, side, amplitude, **profile)


def tuck(painter: Any, rng: np.random.Generator, x: float, base_y: float, end: float,
         jitter: Point, width: Range, amp: Range, *, side: int | None = None,
         project: Callable[[float, float], Point] | None = None, head: float | None = None,
         middle: float | None = None, **profile) -> None:
    """A pinned seam gather with independently wandering midpoint and tail."""
    at = project if project is not None else lambda u, v: (u, v)
    path = [at(x, base_y if head is None else head),
            at(x + jitter[0] * rng.normal(), lerp(base_y, end, 0.5) if middle is None else middle),
            at(x + jitter[1] * rng.normal(), end)]
    w = rng.uniform(*width) if isinstance(width, tuple) else width
    if side is None:
        side = 1 if rng.random() < 0.5 else -1
    depth = rng.uniform(*amp) if isinstance(amp, tuple) else amp
    painter.fold(path, w, side, depth, **profile)


def gathered_edge(painter: Any, rng: np.random.Generator, span: Point, y: float, direction: int,
                  length: Point, pitch: Point, *, midpoint: float = 0.5, **style) -> None:
    """Independent pitch and reach, progressing along either edge of the cloth."""
    x, stop = span
    while x < stop:
        side = 1 if rng.random() < 0.5 else -1
        reach = rng.uniform(*length)
        tuck(painter, rng, x, y, y + direction * reach, middle=y + direction * reach * midpoint, side=side, **style)
        x += rng.uniform(*pitch)


def pinches(painter: Any, rng: np.random.Generator, x: float, starts: Sequence[Point], *,
            head: float, drift: Point, jitter: tuple[float, float, float], stretch: float,
            width: float, amplitude: Point, **profile) -> None:
    """Short folds clustered around a seam. A fixed station consumes no random samples."""
    for offset, reach in starts:
        side = 1 if rng.random() < 0.5 else -1
        root = x + offset + jitter[0] * rng.normal()
        middle = x + offset * drift[0]
        if jitter[1]:
            middle += jitter[1] * rng.normal()
        end = x + offset * drift[1] + jitter[2] * rng.normal()
        path = [(root, head), (middle, reach * 0.5), (end, reach * (1 + stretch * rng.normal()))]
        amp = amplitude[0] + amplitude[1] * rng.normal() if amplitude[1] else amplitude[0]
        painter.fold(path, width, side, amp, **profile)


def repeat_pleats(sheet: stitch.Sheet, rng: np.random.Generator, repeat: int, size: Point, rows, *,
                  head: float, controls: Sequence[tuple[float, float, float]], tip: Point, **profile) -> None:
    """Convert local repeats to sheet metres. Each station carries lean, travel and noise."""
    ux, vy = size
    for a, lean, end, width, side, depth in rows:
        def locate(dx, v, noise):
            u = a + lean * dx
            if noise:
                u += noise * rng.normal()
            return (repeat + u) * ux, v * vy

        path = [((repeat + a) * ux, head * vy)]
        path.extend(locate(dx, lerp(1.0, end, t), noise) for dx, t, noise in controls)
        path.append(locate(tip[0], end, tip[1]))
        sheet.fold(path, width * ux, side, depth, **profile)


def braided_trim(sheet: stitch.Sheet, length: float, edges: Point, seed: int, *,
                 side: tuple[float, int, Callable] | None = None, clip=None, samples: int | None = None) -> None:
    """Braid between constant offsets on a hem or a tapering side, optionally mitre the corner."""
    def guide(offset: float) -> Line:
        if side is None:
            return lambda t: (t, offset)
        at, sign, scale = side
        return lambda t: (at + sign * offset / scale(t), t)

    if clip is not None:
        sheet.clip(clip)
    try:
        sheet.braid(guide(edges[0]), guide(edges[1]), length, seed=seed, n=samples)
    finally:
        if clip is not None:
            sheet.clip()


def cross_lacing(painter: Any, uv, rows: Sequence[float], *, axis: float, half: float, rise: float,
                 width: float, thread: Thread, hole: Point) -> None:
    """Cross two cords through a wrap seam, placing both eyelets after each crossing."""
    for y in rows:
        for sign in (1, -1):
            painter.cord([uv(sign * (axis - half), y), uv(sign * (axis + half), y + rise)], width, thread, 0.0)
        for sign in (1, -1):
            x, v = uv(sign * (axis - half - hole[0]), y)
            painter.knot(x, v, hole[1])


def seams(painter: Any, span: Point, offsets: Iterable[float], *, vertical: bool = False, **ink) -> None:
    """Send each row through the painter: preserve its wrap splitting and recording policy."""
    for at in offsets:
        painter.sew([(at, t) if vertical else (t, at) for t in span], **ink)


def offset_path(edge: float, distance: float, scale: Callable[[float], float], t: Field) -> Field:
    """Keep an inset at fixed physical distance on a sheet which narrows or widens."""
    return np.stack([edge + distance / np.array([scale(v) for v in t]), t], 1)


def ellipse(x: float, y: float, a: float, b: float, samples: int, sweep: float = TAU) -> list[Point]:
    """A signed pair of radii also describes reversed scallops and half-arches."""
    return [(x + a * math.cos(t), y + b * math.sin(t)) for t in np.linspace(0, sweep, samples)]


def lace_arcs(sheet: stitch.Sheet, span: Point, y: float, height: float, pitch: float, *,
              power: float, samples: int, width: float, thread: Thread, bead: Point) -> None:
    """Fit a whole number of arches, then work the joining beads above the cords."""
    start, end = span
    n = max(1, round((end - start) / pitch))
    d = (end - start) / n
    q = np.linspace(0, 1, samples)
    rim = y + height * np.sin(np.pi * q) ** power
    for i in range(n):
        sheet.cord(np.stack([start + d * (i + q), rim], 1), width, thread, n=0)
    for i in range(n + 1):
        sheet.knot(start + d * i, y + bead[0], bead[1])


def petals(rng: np.random.Generator, count: int, centre: Point, radius: float, *,
           inner: float, length: Point, alternate: float, twist: float, curve: float):
    """Radial petal starts, lengths and bends; interleaved with the caller’s satin stitches."""
    x, y = centre
    for i in range(count):
        angle = i * 360 / count + rng.normal(0, twist)
        size = radius * (length[0] + length[1] * rng.random()) * (1.0 if i % 2 else alternate)
        a = math.radians(angle)
        yield x + radius * inner * math.cos(a), y + radius * inner * math.sin(a), angle, size, rng.normal(0, curve)


def leafy_stem(sheet: Any, centre: Point, angle: float, length: float, lean: float, thread: Thread,
               width: float, stations: Sequence[float], taper: float, tip: tuple[float, float, float],
               pairs: Iterable[tuple[float, float, float, float]], *, stagger: float,
               bend: float, shorter: float, dye: Thread | None, samples: int) -> None:
    """Embroider a bent stem. Each pair is (distance, opening angle, length, width)."""
    a = math.radians(angle)
    d = np.array([math.cos(a), math.sin(a)])
    n = np.array([-d[1], d[0]])
    origin = np.array(centre)

    def at(t: float) -> Field:
        return origin + d * length * t + n * lean * length * t * t

    def base(t: float) -> Point:
        x, y = at(t)
        return float(x), float(y)

    sheet.cord([at(t) for t in stations], width, thread, metal=0.0, taper=taper, n=samples)
    delta = at(1) - at(tip[0])
    heading = math.degrees(math.atan2(delta[1], delta[0]))
    sheet.leaf(*base(tip[0]), heading, length * tip[1], length * tip[2], pal=dye)
    for t, opening, h, w in pairs:
        sheet.leaf(*base(t), heading + opening, h, w, -bend, dye)
        sheet.leaf(*base(t - stagger), heading - opening, h * shorter, w, bend, dye)


class Motif:
    """Map a reversible, mirrored sketch to cloth. Work stems, leaves, then beads.

    Leaf dimensions track the vertical scale, thread thickness and bead sizes their
    own physical units. Mirroring changes the angle and curvature as well as x.
    """
    def __init__(self, sheet, origin: Point, scale: Point, flip: int, *,
                 cord_unit: float, bead_unit: float, samples: int) -> None:
        self.sheet, self.origin, self.scale, self.flip = sheet, origin, scale, flip
        self.cord_unit, self.bead_unit, self.samples = cord_unit, bead_unit, samples
        self.leaves: list[tuple] = []
        self.beads: list[tuple] = []

    def point(self, a: float, b: float, side: int) -> Point:
        return self.origin[0] + a * side * self.scale[0] * self.flip, self.origin[1] + b * self.scale[1]

    def stems(self, side: int, dye: Thread, paths: Iterable[tuple]) -> None:
        for path, root, tip in paths:
            self.sheet.cord([self.point(a, b, side) for a, b in path], root * self.cord_unit, dye,
                            metal=0.0, taper=1 - tip / root, n=self.samples)

    def foliage(self, side: int, rows: Iterable[tuple]) -> None:
        for a, b, angle, length, width, *curvature in rows:
            bend = curvature[0] if curvature else 0.0
            for sign in (side, self.flip):
                if sign < 0:
                    angle, bend = 180 - angle, -bend
            self.leaves.append((*self.point(a, b, side), angle, length * self.scale[1], width * self.scale[1], bend))

    def jewels(self, side: int, rows: Iterable[tuple]) -> None:
        self.beads.extend((*self.point(a, b, side), r * self.bead_unit) for a, b, r in rows)

    def finish(self) -> None:
        for spec in self.leaves:
            self.sheet.leaf(*spec)
        for spec in self.beads:
            self.sheet.knot(*spec)


def _rotate(x: Field, y: Field, angle: float) -> tuple[Field, Field]:
    c, s = math.cos(angle), math.sin(angle)
    return x * c + y * s, -x * s + y * c


def _spikes(x: Field, y: Field, axes: Point, secondary: Point | None) -> Field:
    """Superellipse gauge; union with the rotated second set for eight rays."""
    def gauge(u, v, pair, power):
        return (np.abs(u) / max(pair[0], 1e-9)) ** power + (np.abs(v) / max(pair[1], 1e-9)) ** power

    distance = gauge(x, y, axes, 0.60)
    if secondary is not None:
        rx, ry = _rotate(x, y, math.pi / 4)
        distance = np.minimum(distance, gauge(rx, ry, secondary, 0.62))
    return distance


class WovenUV:
    """Pixel-centred periodic UV field and metre-scale embroidery on one sheet.

    A painter specifies its physical span and thread family. Bright thread can
    keep an opaque alpha even where a metallic cord is worked next to it.
    """
    span: float
    seam: str
    piping: Thread
    beads: Thread
    inset: Thread
    reflective: bool

    def __init__(self, w: int, h: int, seed: int = 1, wrap: bool = True, canvas: float | None = None) -> None:
        self.w: int = int(w)
        self.h: int = int(h)
        self.canvas: float = float(self.span if canvas is None else canvas)
        self.wrap: bool = bool(wrap)
        self.dx: float = self.canvas / self.w
        self.dy: float = self.canvas / self.h
        ys = -(np.arange(self.h, dtype=np.float64) + 0.5) / self.h * self.canvas
        self.s: stitch.Sheet = stitch.Sheet(self.w, self.h, 0.0, self.dx, ys, wrap=self.wrap, seed=seed)
        self.seed: int = seed
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.u1: np.ndarray = ((np.arange(self.w, dtype=np.float32) + 0.5) / self.w).reshape(1, -1)
        self.v1: np.ndarray = (1.0 - (np.arange(self.h, dtype=np.float32) + 0.5) / self.h).reshape(-1, 1)

    def X(self, u: Any) -> np.ndarray:
        return np.asarray(u, dtype=np.float64) * self.canvas

    def Y(self, v: Any) -> np.ndarray:
        return (np.asarray(v, dtype=np.float64) - 1.0) * self.canvas

    def hline(self, v: float, u0: float = 0.0, u1: float = 1.0, waves: float = 0.0, count: float = 1.0, phase: float = 0.0, n: int = 2) -> np.ndarray:
        """水平线（沿 u），可选正弦游丝 waves~0.01（UV 幅度）count 个周期。"""
        uu = np.linspace(u0, u1, max(2, n))
        vv = v + waves * np.sin(TAU * (count * uu) + phase)
        return np.stack([self.X(uu), self.Y(vv)], axis=1)

    def vline(self, u: float, v0: float = 0.0, v1: float = 1.0, waves: float = 0.0, count: float = 1.0, phase: float = 0.0, n: int = 2) -> np.ndarray:
        vv = np.linspace(v0, v1, max(2, n))
        uu = u + waves * np.sin(TAU * (count * vv) + phase)
        return np.stack([self.X(uu), self.Y(vv)], axis=1)

    def sew_h(self, v: float, col: str | None = None, on: float = 0.0023, off: float = 0.00105, w: float = 0.00058,
              u0: float = 0.0, u1: float = 1.0, waves: float = 0.0, count: float = 1.0, phase: float = 0.0) -> None:
        points = self.hline(v, u0, u1, waves, count, phase, 160 if waves > 0 else 2)
        self.s.sew(points, self.seam if col is None else col, on, off, w, n=0 if waves > 0 else 2)

    def sew_v(self, u: float, col: str | None = None, on: float = 0.0023, off: float = 0.00105, w: float = 0.00058,
              v0: float = 0.0, v1: float = 1.0, waves: float = 0.0, count: float = 1.0, phase: float = 0.0) -> None:
        points = self.vline(u, v0, v1, waves, count, phase, 160 if waves > 0 else 2)
        self.s.sew(points, self.seam if col is None else col, on, off, w, n=120 if waves > 0 else 2)

    def cord_h(self, v: float, w: float = 0.0022, pal: Thread | None = None, u0: float = 0.0, u1: float = 1.0,
               waves: float = 0.0, count: float = 1.0, phase: float = 0.0) -> None:
        points = self.hline(v, u0, u1, waves, count, phase, 180 if waves > 0 else 2)
        self.s.cord(points, w, pal or self.piping, n=0 if waves > 0 else 2, metal=1.0, pitch=w * 1.25)

    def cord_v(self, u: float, w: float = 0.0022, pal: Thread | None = None, v0: float = 0.0, v1: float = 1.0,
               waves: float = 0.0, count: float = 1.0, phase: float = 0.0) -> None:
        points = self.vline(u, v0, v1, waves, count, phase, 180 if waves > 0 else 2)
        self.s.cord(points, w, pal or self.piping, n=140 if waves > 0 else 2, metal=1.0, pitch=w * 1.25)

    def bead_h(self, v: float, step: float, r: float = 0.0019, pal: Thread | None = None, metal: float = 1.0,
               phase: float = 0.0, waves: float = 0.0, count: float = 1.0) -> None:
        count_ = max(1, int(round(1.0 / step)))
        for i in range(count_):
            uu = ((i + 0.5 + phase) / count_) % 1.0
            vv = v + waves * float(np.sin(TAU * (count * uu)))
            self.s.knot(uu * self.canvas, (vv - 1.0) * self.canvas, r, pal or self.beads, metal if self.reflective else 0.0)

    def bead_v(self, u: float, step: float, r: float = 0.0019, pal: Thread | None = None, metal: float = 1.0,
               phase: float = 0.0) -> None:
        count_ = max(1, int(round(1.0 / step)))
        for i in range(count_):
            vv = (i + 0.5 + phase) / count_
            self.s.knot(u * self.canvas, (vv - 1.0) * self.canvas, r, pal or self.beads, metal if self.reflective else 0.0)

    def border(self, rows: Sequence[float], seam: str, stitch_size: tuple[float, float, float], *,
               beads: Sequence[float] = (), bead_size: Point | None = None, pal: Thread | None = None,
               sides: Sequence[float] = (), side_width: float | None = None) -> None:
        """Sew the runs before placing beads and side returns; order affects thread height."""
        on, off, width = stitch_size
        for v in rows:
            self.sew_h(v, seam, on, off, width)
        if bead_size is not None:
            count, radius = bead_size
            for v in beads:
                self.bead_h(v, 1.0 / count, r=radius, pal=pal)
        for u in sides:
            self.sew_v(u, seam, on, off, width if side_width is None else side_width)

    def _patch(self, u: float, v: float, rx: float, ry: float, angle: float, *, pixels: bool = False):
        """Clip once. Pixel masks and metre-scale stamps have distinct centre conventions."""
        cx, cy = float(np.mod(u, 1.0)) * self.w, (1.0 - float(v)) * self.h
        rx, ry = math.ceil(rx) + 2, math.ceil(ry) + 2
        c0, c1 = max(0, int(math.floor(cx - rx))), min(self.w, int(math.ceil(cx + rx)) + 1)
        r0, r1 = max(0, int(math.floor(cy - ry))), min(self.h, int(math.ceil(cy + ry)) + 1)
        if c1 <= c0 or r1 <= r0:
            return None
        col = np.arange(c0, c1) + 0.5
        row = np.arange(r0, r1) + 0.5
        if pixels:
            xs, ys = col - cx, cy - row
        else:
            xs = (col / self.w - float(u)) * self.canvas
            ys = (1.0 - row / self.h - float(v)) * self.canvas
        x, y = np.broadcast_arrays(xs.astype(np.float32)[None, :], ys.astype(np.float32)[:, None])
        return (slice(r0, r1), slice(c0, c1)), *_rotate(x, y, -angle)

    def _inlay(self, win, distance: Field, radius: float, pal: Thread | None, metal: float,
               light: Field, height: Field) -> None:
        cov = np.clip((1.0 - distance) * (radius / self.dx) * 0.85, 0.0, 1.0).astype(np.float32)
        if np.any(cov > 0):
            col = thread_ramp(light, pal or self.inset)
            self.s.put(win, cov, col, height.astype(np.float32), metal if self.reflective else 0.0)

    def star(self, u: float, v: float, r_m: float, rays: int = 8, pal: Thread | None = None, metal: float = 1.0,
             rot: float = 0.0, lift: float = 0.0007, long: float = 1.22, thin: float = 1.0) -> None:
        r = r_m
        patch = self._patch(u, v, r * 2.1 / self.dx, r * 2.1 / self.dy, rot)
        if patch is None:
            return
        win, x, y = patch
        secondary = (r * 0.58 * thin, r * 0.74) if rays >= 8 else None
        f = _spikes(x, y, (r * thin, r * long), secondary)
        edge = np.clip(f, 0, 2)
        light = np.clip(0.42 + 0.38 * (-0.55 * x + 0.82 * y) / max(r, 1e-9)
                        + 0.30 * (1.0 - edge) - 0.18 * edge, 0.0, 1.0)
        light = np.clip(light + 0.55 * np.exp(-((x * x + y * y) / max(0.28 * r, 1e-9) ** 2)), 0.0, 1.0)
        height = lift * (0.30 + 0.70 * np.sqrt(np.clip(1.0 - f, 0.0, 1.0)))
        self._inlay(win, f, r, pal, metal, light, height)

    def lozenge(self, u: float, v: float, a_m: float, b_m: float, pal: Thread | None = None, metal: float = 1.0,
                rot: float = 0.0, lift: float = 0.0006) -> None:
        reach = max(a_m, b_m) * 1.8
        patch = self._patch(u, v, reach / self.dx, reach / self.dy, rot)
        if patch is None:
            return
        win, x, y = patch
        f = np.abs(x) / max(a_m, 1e-9) + np.abs(y) / max(b_m, 1e-9)
        rise = np.clip(1.0 - f, 0, 1)
        light = np.clip((np.sign(x) * 0.5 + 0.5) * 0.35 + rise * 0.5 + 0.12, 0.0, 1.0)
        self._inlay(win, f, min(a_m, b_m), pal, metal, light, lift * (0.35 + 0.65 * rise))

    def star_mask(self, u: float, v: float, r_px: float, rays: int = 8, rot: float = 0.0, long: float = 1.2,
                  out: Field | None = None) -> Field:
        if out is None:
            out = np.zeros((self.h, self.w), dtype=np.float32)
        patch = self._patch(u, v, r_px * 2.2, r_px * 2.2, rot, pixels=True)
        if patch is not None:
            win, x, y = patch
            secondary = (r_px * 0.56, r_px * 0.72) if rays >= 8 else None
            f = _spikes(x, y, (r_px / long, r_px * long), secondary)
            cov = np.clip((1.0 - f) * r_px * 0.9, 0.0, 1.0).astype(np.float32)
            out[win] = np.maximum(out[win], cov)
        return out

    def chain(self, count: int, v: float, star: tuple[float, Thread],
              facet: tuple[float, float, Thread], *, interleave: bool = False) -> None:
        """Alternate stamps, or set a facet between every pair of star centres."""
        for i in range(count):
            u = (i + 0.5) / count
            if interleave or i % 2 == 0:
                self.star(u, v, star[0], rays=8, pal=star[1])
            if interleave or i % 2:
                self.lozenge((i + 1.0) / count if interleave else u, v, *facet)

    def scatter(self, rng: np.random.Generator, count: int, u_bounds: Point, v_bounds: Point,
                radius: Point, pal: Thread, *, avoid: tuple[float, float, float] | None = None,
                ray_chance: float | None = None, second: tuple[float, Thread] | None = None) -> None:
        for _ in range(count):
            u, v = float(rng.uniform(*u_bounds)), float(rng.uniform(*v_bounds))
            if avoid is not None and abs(v - avoid[0]) < avoid[1]:
                v += avoid[2]
            r = float(rng.uniform(*radius))
            rays = 4 if ray_chance is None or rng.random() < ray_chance else 8
            ink = pal if second is None or rng.random() < second[0] else second[1]
            self.star(u, v, r, rays=rays, pal=ink)

    def dust(self, rng: np.random.Generator, count: int, size: Point, *, rays: int,
             v_bounds: Point, rotation: Point) -> Field:
        out = np.zeros((self.h, self.w), dtype=np.float32)
        for _ in range(count):
            u, v = float(rng.uniform(0.0, 1.0)), float(rng.uniform(*v_bounds))
            r_px = float(rng.uniform(*size)) * self.w
            self.star_mask(u, v, r_px, rays=rays, rot=float(rng.uniform(*rotation)), out=out)
        return out


def scallop_band(cv: WovenUV, y0: float, y1: float, k: int, depth: float = 0.045,
                 phase: float = 0.0, *, power: float = 0.72, width: float = 0.0045) -> tuple[Field, Field]:
    """Periodic parabolic edge: return the inner fabric and a soft highlight along its rim."""
    fr = np.mod(cv.u1 * k + phase, 1.0)
    lobe = 1.0 - (2.0 * fr - 1.0) ** 2
    edge = y1 + depth * (lobe ** power).astype(np.float32)
    band = ((cv.v1 >= y0) & (cv.v1 <= edge)).astype(np.float32)
    return band, np.exp(-(((cv.v1 - edge) / width) ** 2)).astype(np.float32)


def eyelets(cv: WovenUV, count: int, y: float, radius: float, *, opening: Point,
            inner: Point, outer: tuple[float, float, float], petals: int, fringe: Point):
    """Hole, double stitched rim and radial fringe, each addressable as a mask."""
    du = (np.mod(cv.u1 * count, 1.0) - 0.5) / count
    dv = cv.v1 - y
    rr = np.sqrt(du * du + dv * dv)
    def ring(q: float, w: float):
        return np.exp(-(((rr - radius * q) / (radius * w)) ** 2))
    hole = (1.0 - ss(radius * opening[0], radius * opening[1], rr)).astype(np.float32)
    ang = np.arctan2(dv, du)
    petal = ((0.5 + 0.5 * np.cos(petals * ang + math.pi)) ** 2 * ring(*fringe)).astype(np.float32)
    return hole, ring(*inner).astype(np.float32), (outer[2] * ring(*outer[:2])).astype(np.float32), petal


@dataclass(slots=True)
class Layers:
    """Adjust the fabric beneath the threads, preserving the coverage of the stitching."""

    hi: str | None = None
    lo: str | None = None
    weave: np.ndarray | None = None
    weave_hi: float = 0.0
    weave_lo: float = 0.0
    motif: np.ndarray | None = None
    motif_hi: str | None = None
    motif_amp: float = 0.0
    recolor: np.ndarray | None = None        # (H,1,3) 或 (H,W,3)：虹彩/渐变，直接替换布料基色
    dark: np.ndarray | None = None           # 0..1 同色加深（镂空孔/褶皱凹处）
    dark_amt: float = 0.0
    shadow: np.ndarray | None = None         # 0..1 透底/镂空孔：向 shadow_col 混色（不变成灰黑）
    shadow_col: str | None = None
    shadow_amt: float = 0.0
    glow: np.ndarray | None = None           # 0..1 加亮（蕾丝高光/虹彩柱闪）
    glow_col: str | None = None
    glow_amt: float = 0.0

    def apply(self, cs: Field, coverage: Field, base: str, reference: str, highlight: str, strength: float) -> Field:
        cs = np.asarray(cs, dtype=np.float32).copy()
        cloth = np.clip(1.0 - coverage, 0.0, 1.0).astype(np.float32)
        weight = cloth[..., None]
        basis = rgb(base).reshape(1, 1, 3)
        if self.recolor is not None:
            rc = np.asarray(self.recolor, dtype=np.float32)
            if rc.ndim == 2:
                rc = rc[:, None, :]
            ref = rgb(reference).reshape(1, 1, 3)
            ratio = np.clip(cs / np.maximum(ref, 0.05), 0.25, 1.50).astype(np.float32)
            new = np.clip(rc * ratio, 0.0, 1.0).astype(np.float32)
            cs = cs * (1.0 - weight) + new * weight
            basis = rc if rc.shape == cs.shape else np.broadcast_to(rc, cs.shape).astype(np.float32)
            del new, ratio
        rel = np.clip(cs / np.maximum(basis, 0.05), 0.30, 1.35).astype(np.float32)

        def tint(mask: Field, swatch: str, gain: float) -> None:
            amount = (mask * np.float32(gain * strength)).astype(np.float32)[..., None] * rel * weight
            cs[:] += (rgb(swatch).reshape(1, 1, 3) - basis) * amount

        if self.weave is not None:
            if self.hi is not None and self.weave_hi > 0:
                tint(np.clip(self.weave, 0.0, 1.0), self.hi, self.weave_hi)
            if self.lo is not None and self.weave_lo > 0:
                tint(np.clip(-self.weave, 0.0, 1.0), self.lo, self.weave_lo)
        if self.motif is not None and self.motif_amp > 0:
            tint(self.motif, self.motif_hi or self.hi or highlight, self.motif_amp)
        if self.dark is not None and self.dark_amt > 0:
            factor = 1.0 - np.clip(self.dark_amt * strength * self.dark * cloth, 0.0, 0.7)
            cs *= factor[..., None].astype(np.float32)
        if self.shadow is not None and self.shadow_amt > 0 and self.shadow_col is not None:
            k = np.clip(self.shadow * np.float32(self.shadow_amt * strength) * cloth, 0.0, 0.9)
            cs += (rgb(self.shadow_col).reshape(1, 1, 3) - cs) * k[..., None].astype(np.float32)
        if self.glow is not None and self.glow_amt > 0 and self.glow_col is not None:
            k = self.glow * np.float32(self.glow_amt * strength) * cloth
            cs += rgb(self.glow_col).reshape(1, 1, 3) * k.astype(np.float32)[..., None]
        np.clip(cs, 0.0, 1.0, out=cs)
        return cs


def balance(cs: Field, mask: Field, swatch: str, *, ceiling: float, tolerance: float, steps: int) -> list[float]:
    """Find the exposure of unembroidered cloth, retaining headroom for crests."""
    target = rgb(swatch)
    headroom = min(1.0, ceiling / max(float(target.max()), 1e-6))
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    luma = cs @ weights
    values = luma[mask] if bool(mask.any()) else luma.ravel()
    level = float((target * headroom) @ weights)
    lo, hi = 1.0 - tolerance, 1.0 + tolerance
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if float(np.clip(values * mid, 0.0, 1.0).mean()) < level:
            lo = mid
        else:
            hi = mid
    gain = np.float32(0.5 * (lo + hi))
    cs *= gain
    np.clip(cs, 0.0, 1.0, out=cs)
    return [float(gain)] * 3
