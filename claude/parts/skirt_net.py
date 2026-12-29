from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Literal, NamedTuple, final, override

from common import pleating, stitch
from common.cloth_panels import Patch, unit
from common.flat_pattern import Cloth, Field, lerp
from common.kinds import F64, Ints
from common.stitch import GOLD, SILK, Thread, Way, ss
from . import skirt_paint

import numpy as np

# ---------------------------------------------------------------- profiles of what is sewn on
def cord(x: F64, x0: float, w: float, h: float) -> F64:
    """couched cord of width w on the line x0"""
    return h * (1 - ss(0.22, 0.66, np.abs(x - x0) / w))

def tape(x: F64, a: float, b: float, h: float, s: float = 0.0004) -> F64:
    """band between a and b, a little fuller in its middle"""
    m = np.clip((x - (a + b) / 2) / ((b - a) / 2), -1, 1)
    return h * ss(a - s, a + s, x) * (1 - ss(b - s, b + s, x)) * (1 + 0.22 * (1 - m * m))

def cord_rows(x0: float, w: float) -> list[float]:
    return [x0 - 0.66 * w, x0 - 0.30 * w, x0 + 0.30 * w, x0 + 0.66 * w]

def tape_rows(a: float, b: float, s: float = 0.0004, by: float = 0.0009) -> list[float]:
    """rows for a band; beside each of its two steps runs one more row at the distance `by`: it keeps the step crisp"""
    k = [a - s - by, a - s, a + s, a + s + by] if a > 0.001 else [(a + b) / 2]
    return [*k, b - s - by, b - s, b + s, b + s + by]

# ---------------------------------------------------------------- embroidery
# what a stitch belongs to; None: to no motif
type Motif = Literal["sun", "damask", "sprig"] | None

class Leaf(NamedTuple):
    """A leaf in satin stitch, in the local frame (origin, axes) of its motif: root, direction in degrees, length,
    width, bend."""

    motif: Motif
    origin: F64
    axes: F64
    x: float
    y: float
    ang: float
    length: float
    width: float
    bend: float

    def at(self, t: float) -> F64:
        """place on the cloth, t metres from the root"""
        a = math.radians(self.ang)
        return self.origin + self.axes @ np.array([self.x + t * math.cos(a), self.y + t * math.sin(a)])

class Stem(NamedTuple):
    """A cord or a stem, its line on the cloth. tied: both of its ends lie under something else."""

    motif: Motif
    line: F64
    width: float
    taper: float
    tied: bool = False

class Bead(NamedTuple):
    motif: Motif
    at: F64
    radius: float
    axes: F64

class Disc(NamedTuple):
    """The ringed middle of a sun."""

    origin: F64
    axes: F64
    x: float
    y: float
    radius: float

type Stitch = Leaf | Stem | Bead | Disc
# paints a sheet that it is told about into a file, on a panel of the given class
type Painter[T] = Callable[[T, str, type[skirt_paint.Panel]], None]

def embroidery[T](paint: Painter[T], info: T) -> list[Stitch]:
    """what the painter sews on a sheet, in cloth coordinates: found by letting it paint a very small picture and
    writing down where it puts the leaves and cords"""
    log: list[Stitch] = []

    @final
    class Small(skirt_paint.Panel):
        def __init__(
            self,
            umax: float,
            width: int = 4096,
            height: int = 2048,
            seed: int = 1,
            vmax: float | None = None,
            cloth: str = "ivory",
            wrap: bool = False,
        ) -> None:
            super().__init__(umax, min(width, 320), min(height, 320), seed, vmax, cloth, wrap)
            self.motif: Motif = None

        def on_cloth(self, ps: Way) -> F64:
            return self.origin + np.asarray(ps, float) @ self.axes.T

        @override
        def satin(
            self,
            x: float,
            y: float,
            ang: float,
            length: float,
            w: float,
            pal: Thread = SILK,
            bend: float = 0.0,
            phi: float = 40.0,
            pitch: float = 0.00095,
            lift: float = 0.00095,
            rim: tuple[float, Thread] | None = None,
            vein: bool = True,
            up: tuple[float, float, float] = (0.78, 0.85, 0.54),
            lo: tuple[float, float, float] = (0.86, 0.95, 0.46),
            metal: float = 0.0,
        ) -> None:
            log.append(Leaf(self.motif, self.origin.copy(), self.axes.copy(), x, y, ang, length, w, bend))
            super().satin(x, y, ang, length, w, pal, bend, phi, pitch, lift, rim, vein, up, lo, metal)

        @override
        def cord(
            self,
            ps: Way,
            w: float,
            pal: Thread = GOLD,
            pitch: float | None = None,
            n: int = 10,
            metal: float = 1.0,
            lean: float = 1.0,
            taper: float = 0.0,
        ) -> None:
            course = stitch.smooth(ps, n) if n and len(ps) > 2 else ps
            log.append(Stem(self.motif, self.on_cloth(course), w, taper))
            super().cord(ps, w, pal, pitch, n, metal, lean, taper)

        @override
        def knot(self, x: float, y: float, r: float, pal: Thread = stitch.BEAD, metal: float = 1.0) -> None:
            log.append(Bead(self.motif, self.on_cloth([(x, y)])[0], r, self.axes.copy()))
            super().knot(x, y, r, pal, metal)

        @override
        def sunflower(
            self, x: float, y: float, rs: float, pal: Thread | None = None, seed: int = 0, tend: bool = True
        ) -> None:
            log.append(Disc(self.origin.copy(), self.axes.copy(), x, y, rs))
            self.motif = "sun"
            super().sunflower(x, y, rs, pal, seed, tend)
            self.motif = None

        @override
        def damask(
            self, x: float, y: float, height: float, width: float, flip: int = 1, top: float = 0.0, kind: int = 0
        ) -> None:
            self.motif = "damask"
            super().damask(x, y, height, width, flip, top, kind)
            self.motif = None

        @override
        def sprig(
            self,
            x: float,
            y: float,
            ang: float,
            s: float,
            pairs: int = 3,
            pal: Thread | None = None,
            stem: float = 0.66,
            lean: float = 0.0,
            spal: Thread | None = None,
        ) -> None:
            before, self.motif = self.motif, self.motif or "sprig"
            super().sprig(x, y, ang, s, pairs, pal, stem, lean, spal)
            self.motif = before

        @override
        def save(self, p: str) -> None:
            """nobody looks at the small picture"""

    paint(info, "", Small)
    return log

class Applique(NamedTuple):
    """What is sewn on a net: points, quads, places on the cloth; the four points of the net that carry every point and
    their shares."""

    points: F64
    faces: Ints
    u: F64
    v: F64
    idx: Ints
    shares: F64

def leaf_points(leaf: Leaf, nt: int, na: int = 5) -> tuple[F64, F64]:
    """padded leaf: outline as the painter's satin stitch, two bellies beside a vein. -> (nt x na) places on the cloth
    and heights as share of the padding"""
    a = math.radians(leaf.ang)
    d, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    t = np.concatenate([[0.0, 0.08], np.linspace(0.24, 0.80, nt - 4), [0.94, 1.0]])
    hw: F64 = np.sin(np.pi * np.clip(t, 0.018, 0.984) ** 0.86) ** 0.8 * leaf.width * 0.56
    q = np.array([-1.0, -0.56, 0.0, 0.56, 1.0])
    k = q if na == 5 else np.linspace(-1, 1, na)
    ys = hw[:, None] * k[None] + (leaf.bend * leaf.length * t * t)[:, None]
    xs = np.repeat((t * leaf.length)[:, None], na, 1)
    h = np.interp(k, q, [-0.25, 0.88, 0.64, 0.88, -0.25])[None] * np.ones((nt, 1))
    h[0], h[-1] = -0.25, -0.25
    at = np.stack([leaf.x + xs * d[0] + ys * n[0], leaf.y + xs * d[1] + ys * n[1]], -1)
    return leaf.origin + at @ leaf.axes.T, h

def open_cloth(c: Cloth, at: float | None = None) -> Field:
    """function (u, v): metres to the next edge where the cloth c turns back (a pleat, a rolled or folded edge), below 0
    where it runs back behind that edge. A soft wave has no edge. at = a place u that lies open; without it that is the
    direction in which most of the cloth runs"""
    vs = np.arange(0.012, 0.290, 0.016)
    u = np.arange(0, c.hem_arc[-1], 0.0005)
    way = np.zeros((len(vs), len(u)))
    for k, v in enumerate(vs):
        p = np.unwrap(c.place(u, np.full(len(u), v))[1])
        d: F64 = np.gradient(np.convolve(np.pad(p, 2, "edge"), np.ones(5) / 5, "valid"))
        s = np.sign(d.sum()) if at is None else np.sign(np.interp(at, u, d))
        f = d * s > 0
        e = u[1:][f[1:] != f[:-1]]
        x = np.abs(u[:, None] - e[None]).min(1) if len(e) else np.full(len(u), 1.0)
        way[k] = np.where(f, x, -x)

    def g(x: F64, y: F64) -> F64:
        i = np.clip(np.interp(x, u, np.arange(len(u))), 0, len(u) - 1.001)
        j = np.interp(y, vs, np.arange(len(vs)))
        a, b = i.astype(int), np.clip(j.astype(int), 0, len(vs) - 2)
        i, j = i - a, j - b
        return lerp(lerp(way[b, a], way[b, a + 1], i), lerp(way[b + 1, a], way[b + 1, a + 1], i), j)

    return g

def _dots(line: F64) -> list[F64]:
    """points close together on a line, twelve on every piece"""
    out: list[F64] = []
    for i in range(len(line) - 1):
        a: F64 = line[i]
        b: F64 = line[i + 1]
        out.append(np.linspace(a, b, 12))
    return out

def joined(log: Sequence[Stitch]) -> Sequence[Stitch]:
    """the running vines of a hem (cords that belong to no motif) made fast: each begins in the bead at the foot of its
    twig and ends on the stem of the next one; the painter leaves up to 4 mm between them"""
    knots = [e.at for e in log if isinstance(e, Bead) and e.radius > 0.0012]
    stems = [e.line for e in log if isinstance(e, Stem) and e.motif == "sprig"]
    if not knots or not stems:
        return log
    beads = np.array(knots)
    dots = np.concatenate([d for s in stems for d in _dots(s)])
    out: list[Stitch] = []
    for e in log:
        if isinstance(e, Stem) and e.motif is None and e.width > 0.0012 and np.ptp(e.line[:, 0]) < 0.12:
            line = e.line.copy()
            first: F64 = e.line[0]
            last: F64 = e.line[-1]
            a, b = np.linalg.norm(beads - first, axis=1), np.linalg.norm(dots - last, axis=1)
            x = np.linspace(0, 1, len(line))[:, None]
            if a.min() < 0.007:
                line += (beads[a.argmin()] - line[0]) * ss(0.35, 0, x)
            if b.min() < 0.007:
                line += (dots[b.argmin()] - line[-1]) * ss(0.65, 1, x)
            out.append(e._replace(line=line, tied=bool(a.min() < 0.007 and b.min() < 0.007)))
        else:
            out.append(e)
    return out

@dataclass(frozen=True, slots=True)
class Sewing:
    """What of the embroidery stands up from the cloth: which stitches; the distance to the next edge (see open_cloth):
    over the last 2 mm before an edge the padding sinks into the cloth, so that the edge stays clean, and of what lies
    behind it no scraps are left; height of the padding."""

    log: Sequence[Stitch]
    take: Callable[[Stitch], bool]
    edge: Field
    high: float = 0.0010

@final
class _Needle:
    """collects the pieces of an embroidery: places on the cloth, heights over it, quads"""

    def __init__(self, edge: Field) -> None:
        self.edge: Field = edge
        self.places: list[F64] = []
        self.heights: list[F64] = []
        self.faces: list[Ints] = []
        self.n: int = 0

    def shown(self, ps: F64) -> F64:
        """0 where a place lies behind an edge, 1 where it lies open"""
        return ss(0.0008, 0.0028, self.edge(ps[..., 0].ravel(), ps[..., 1].ravel()).reshape(ps.shape[:-1]))

    def grid(self, ps: F64, h: F64, k: F64, wrap: bool = False) -> None:
        a, b = len(ps), len(ps[0])
        self.places.append(ps.reshape(-1, 2))
        self.heights.append(lerp(-0.0005, h, k).ravel())
        ids = self.n + np.arange(a * b).reshape(a, b)
        self.faces.append(pleating.panel_quads(ids, ring=wrap).reshape(-1, 4))
        self.n += a * b

    def leaf(self, e: Leaf, high: float) -> None:
        ps, h = leaf_points(e, 6 if e.length < 0.0085 else 7 if e.length < 0.016 else 8)
        k = self.shown(ps)
        if k[1:-1, 2].mean() <= 0.40:
            return
        if k.min() < 1:  # it runs out at an edge: a finer net, so that it ends smoothly beside it
            ps, h = leaf_points(e, max(10, int(e.length / 0.0011)), 13)
            k = self.shown(ps)
        self.grid(ps, h * min(high, 0.17 * e.width + 0.0002), k)

    def disc(self, e: Disc, high: float) -> None:
        r = np.array([0.015, 0.075, 0.125, 0.170, 0.205, 0.243, 0.285, 0.335]) * e.radius
        h = np.array([1.35, 1.20, 0.75, 0.90, 0.95, 0.55, 1.15, -0.30]) * high
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ps: F64 = e.origin + np.stack([e.x + r[:, None] * np.cos(a), e.y + r[:, None] * np.sin(a)], -1) @ e.axes.T
        self.grid(ps, np.repeat(h[:, None], 24, 1), self.shown(ps), wrap=True)

    def bead(self, e: Bead) -> None:
        if e.radius <= 0.0006:
            return
        r = e.radius * np.array([0.10, 0.55, 0.95, 1.12])
        h = np.array([1.0, 0.85, 0.35, -0.25]) * e.radius
        a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        ps: F64 = e.at + np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a)], -1) @ e.axes.T
        k = self.shown(ps)
        if k.min() > 0.5:
            self.grid(ps, np.repeat(h[:, None], 8, 1), k, wrap=True)

    def stem(self, e: Stem) -> None:
        w = e.width
        way: F64 = np.concatenate([np.zeros(1), np.cumsum(np.linalg.norm(np.diff(e.line, axis=0), axis=1))])
        end = float(way[-1])
        m = max(4, math.ceil(end / (0.0045 if w > 0.0010 else 0.0022)) + 1)
        f = np.linspace(0, end, 6 * m)
        fine = np.stack([np.interp(f, way, e.line[:, k]) for k in (0, 1)], 1)
        k = self.shown(fine)
        # the parts in the open: a part of less than 6 mm that belongs to something behind an edge is a scrap
        z = np.flatnonzero(np.diff(np.concatenate([[0], (k > 0.05).astype(int), [0]])))
        for a, b in zip(z[::2], z[1::2]):
            size = float(f[b - 1] - f[a])
            if b - a < 3 or (size < 0.006 and size < 0.8 * end):
                continue
            c = max(4, math.ceil(size / end * m))
            first, last = float(f[a]), float(f[b - 1])
            x: F64 = np.concatenate([[first, first + 0.0006], np.linspace(first, last, c)[1:-1], [last - 0.0006, last]])
            ps = np.stack([np.interp(x, f, fine[:, i]) for i in (0, 1)], 1)
            t, on = unit(np.gradient(ps, axis=0)), np.interp(x, f, k)
            s = w * 0.62 * (1 - e.taper * x / end) * (0.35 + 0.65 * on)
            # it grows out of its bead or stem and runs out into a point, also where it comes to an edge
            if a:
                s = s * lerp(0.25, 1, ss(0, 0.0035, x - float(x[0])))
            if not e.tied or b < len(k):
                s = s * lerp(0.25, 1, ss(0, 0.0035, float(x[-1]) - x))
            h = np.array([-0.0003, 0.55 * w, 0.55 * w, -0.0003])[None] * np.ones((len(x), 1))
            h[0] = h[-1] = -0.0003
            s = s[:, None] * np.array([-1, -0.45, 0.45, 1.0])[None]
            self.grid(np.stack([ps[:, :1] - t[:, 1:] * s, ps[:, 1:] + t[:, :1] * s], -1), h, on[:, None])

def sewn(patch: Patch, sewing: Sewing) -> Applique | None:
    """geometry of the embroidery, everything that is painted: padded leaves, wrapped stems (half round) that run out
    into a point, beads where stems meet and the ringed discs of the suns"""
    needle = _Needle(sewing.edge)
    for e in joined(sewing.log):
        if not sewing.take(e):
            continue
        match e:
            case Leaf():
                needle.leaf(e, sewing.high)
            case Disc():
                needle.disc(e, sewing.high)
            case Bead():
                needle.bead(e)
            case Stem() if np.linalg.norm(e.line[0] - e.line[-1]) > 1e-6:
                needle.stem(e)
            case Stem():
                pass
    if not needle.places:
        return None
    at, h = np.concatenate(needle.places), np.concatenate(needle.heights)
    ps, ns, idx, shares = patch.at(at[:, 0], at[:, 1])
    faces = np.concatenate(needle.faces)
    ps = ps + ns * h[:, None]
    q = np.cross(ps[faces[:, 1]] - ps[faces[:, 0]], ps[faces[:, 3]] - ps[faces[:, 0]])
    inwards = (q * ns[faces[:, 0]]).sum(1) < 0
    faces[inwards] = faces[inwards][:, ::-1]
    return Applique(ps, faces, at[:, 0], at[:, 1], idx, shares)
