from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    from collections.abc import Callable, Sequence
    from dataclasses import dataclass, replace
    from functools import cache, partial
    import math
    import os
    from typing import Final, NamedTuple, final

    from common import facedraw, groom, hairlook, hairskin, toon
    from . import flower
    from common.hairlock import (
        C0,
        HA,
        HBB,
        HBF,
        HC,
        INK,
        SEC,
        Build,
        Facing,
        Lock,
        Profile,
        Rim,
        Span,
        Style,
        Swing,
        Table,
        aim,
        along,
        bed,
        body_n,
        dense,
        hull_n,
        joined,
        on_hull,
        plen,
        read,
        slope,
        scale_profile,
        ss,
        strike,
        unit,
        way,
    )
    from common.groom import Combed
    from common.hairsheet import Branch, Fork, Ridge, Sheet, orient_fork, relief, sheet, uncross
    from common.rig import ROUND, Ctx, Faces, Weights, sweep
    from common.bl import layer, mesh
    from common.kinds import F64, U8, Ints, Point
    from common.paths import ROOT
    from common.say import say

    import bpy
    from mathutils.bvhtree import BVHTree
    from mathutils.interpolate import poly_3d_calc
    import numpy as np
    from scipy.interpolate import PchipInterpolator, RectBivariateSpline
    from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter

    R_: Final[str] = ROOT
    TEX: Final[str] = R_ + "/tex/hair"

    # (place along, place across -1..1) -> extra lift in metres
    type Edge = Callable[[F64, F64], F64]

    def solid(o: bpy.types.Object) -> BVHTree:
        """the surface of a finished part, for rays"""
        me = mesh(o)
        return BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])

    def part_of(ctx: Ctx, name: str) -> bpy.types.Object | None:
        return next((o for o in ctx.objs if o.name == name), None)

    def az(deg: float, z: float = C0[2], off: float = 0.0) -> F64:
        """point at azimuth deg (0 = back, 90 = her left, -90 = her right, 180 = front) on the hull at height z"""
        t = math.radians(deg)
        s, c = math.sin(t), math.cos(t)
        b = HBB if c > 0 else HBF
        r = 1 / math.sqrt((s / HA) ** 2 + (c / b) ** 2)
        ps = np.array([r * s, C0[1] + r * c, z])
        if z > C0[2]:
            k = math.sqrt(max(0, 1 - ((z - C0[2]) / HC) ** 2))
            ps = on_hull(np.array([C0 + np.array([s * k * HA, c * b * k, z - C0[2]])]))[0]
        return ps + hull_n(ps) * off

    # ------------------------------------------------------------------ cached pictures (ribbons; the strand maps of the
    # hair are made in hairlook.py)
    VER: Final[str] = "w3"

    def _put(p: str, arr: U8) -> str:
        from PIL import Image

        os.makedirs(TEX, exist_ok=True)
        t = f"{p}.{os.getpid()}.tmp.png"
        Image.fromarray(arr).save(t)
        try:
            os.replace(t, p)
        except OSError:
            os.remove(t)
        return p

    def even_nape(b: Build, crown: dict[str, Sheet]) -> None:
        """level() ends a little over the widest place of the head and left a ledge there, all round the back: the one
        straight bar of light. Here the outside of the back runs from the crown to the nape as one curve: seen from the
        axis, its distance by height is laid through a smooth line for every direction, and all bodies of a place move by
        the difference. The steps between them stay"""
        tree = groom.surface(b, ("back",))
        turns = np.arange(-104.0, 104.1, 4.0)  # 0 = straight behind her, + = her left
        zs = np.arange(1.450, 1.6951, 0.0035)
        a, z = np.meshgrid(np.radians(turns), zs, indexing="ij")
        o = np.stack([np.sin(a), np.cos(a), 0 * a], -1)
        ps = np.stack([0 * a, 0 * a + C0[1], z], -1)
        hits = groom.depths(tree, ps + o * 0.25, o, 0.25)
        ok = np.isfinite(hits) & (hits != 0)
        rs = groom.measured_blur(np.where(ok, 0.25 - hits, 0), ok * 1.0, (1.6, 0.8), 1e-6)
        t = np.linspace(-1, 1, len(zs))
        w = 0.25 + ss(1.0, 0.75, np.abs(t))

        def smoothed(r: F64) -> F64:
            curve: F64 = np.polyfit(t, r, 6, w=w)
            return np.asarray(np.polyval(curve, t), float)

        d = np.array([smoothed(r) - r for r in rs])
        d = np.clip(d, -0.0035, 0.0035) * ss(1.475, 1.520, zs) * ss(1.690, 1.665, zs) * ss(88, 60, np.abs(turns))[:, None]
        say("HAIR nape evened by", np.round([1000 * d.min(), 1000 * d.max()], 1), "mm")
        for e in crown.values():
            v = b.points(e.lock)
            out = v[:, :2] - C0[:2]
            f = np.degrees(np.arctan2(out[:, 0], out[:, 1]))
            at = [(f - turns[0]) / 4.0, (v[:, 2] - zs[0]) / 0.0035]
            q = map_coordinates(d, at, order=1, mode="constant")
            v[:, :2] += out / np.linalg.norm(out, axis=1)[:, None] * q[:, None]

    def layers(b: Build, crown: dict[str, Sheet]) -> None:
        """the relief of the bodies behind, on the crown: level() has just taken every broad wave out of the common surface
        there, so their crests are raised and the furrows between them pressed in now, about a millimetre each way"""
        even_nape(b, crown)
        for name, e in crown.items():
            v = b.points(e.lock)
            n, m = e.lock.rows()
            qs = v[: n * m].reshape(n, m, 3)
            _, _, h = aim(qs)
            t: F64 = e.lock.share[:n]
            q = relief(e.ridges, t[:, None], e.lock.sec.x[None])
            q = np.clip(q - 0.6 * q[:, : e.lock.sec.upper].max(1, keepdims=True) + 0.0003, -0.0012, 0.0016)
            q = np.minimum(q, 0) if name[-1] == "6" else q  # flower and ribbons lie on this one
            q = q * ss(6, 22, h) * (0.35 + 0.65 * ss(0.030, 0.075, t * e.lock.length))[:, None]
            v[: n * m] += dome_n(qs.reshape(-1, 3)) * q.reshape(-1, 1)
        # from the parting down to the nape, where press() takes over, the order of the panels stays the same now that their
        # relief is made: no border jumps aside
        for sd in "LR":
            for p, q in ("65", "53", "32", "21"):
                tuck(b, (f"hair_b{sd}{q}",), (f"hair_b{sd}{p}",), 0.0004, -46, 120)

    def flyaways(b: Build) -> None:
        """a few single hairs that stand away from the outline of the long hair: none on the crown, no two alike. They
        leave the big locks near the ears and hang on their chains"""
        # main lock | offset sideways at the root and at the tip | outwards at the root and at the tip (metres) | where it
        # leaves the main lock and ends | half width | how much its end bends
        for i, (k, x0, x1, d0, d1, a, e, w, curl) in enumerate(
            [
                ("R6", -0.010, -0.024, 0.001, 0.013, 0.31, 0.56, 0.00080, 0.03),
                ("R3", -0.004, 0.010, 0.002, 0.017, 0.17, 0.50, 0.00072, -0.03),
                ("R5", 0.012, 0.004, 0.001, 0.010, 0.20, 0.41, 0.00055, 0.02),
                ("L2", 0.010, -0.002, 0.001, 0.014, 0.18, 0.49, 0.00070, 0.03),
                ("L3", -0.012, -0.020, 0.002, 0.009, 0.23, 0.45, 0.00055, -0.02),
                ("L1", 0.004, 0.016, 0.001, 0.010, 0.26, 0.52, 0.00060, -0.03),
            ]
        ):
            name = "hair_b" + k
            rng = np.random.default_rng(11100 + i)
            t = np.linspace(a, e, 14)
            g = np.linspace(0, 1, 14)
            f = g**1.5
            ph = rng.random(2) * 6.28
            near = 1 - 0.35 * ss(0.45, 1.0, g)  # towards its end it comes back a little
            aside = (x0 + (x1 - x0) * f) * near + 0.004 * np.sin(ph[0] + g * 7) * f + curl * np.clip(g - 0.55, 0, 1) ** 2
            off = (d0 + (d1 - d0) * f) * near + 0.004 * 0.8 * np.sin(ph[1] + g * 6) * f
            p = groom.follow(b, name, t, aside, off)
            rigid = b.paths[name].rigid
            _ = b.lock(
                bag="fly_f",
                p=p,
                w=w,
                h=1.0,
                sec="hair",
                n=30,
                style=Style(
                    chains=name,
                    rigid=rigid if rigid and p[0, 2] > rigid[0] else None,
                    tone=[(0, 0.3), (0.25, 0), (1, 0)],
                    under=0.1,
                    line=0.0,
                    twist=[(0, 0), (1, rng.normal(0, 0.6))],
                    tw_root=0.36,
                    root=0.06,
                    span=(a, e),
                ),
            )

    # ------------------------------------------------------------------ the hairdo
    SOFT: Final[Swing] = Swing(stiff=0.055, damp=0.05, grav=0.55, wind=1.15, radius=0.018)
    MID: Final[Swing] = Swing(stiff=0.06, damp=0.05, grav=0.6, wind=1.0, radius=0.018)
    INN: Final[Swing] = Swing(stiff=0.08, damp=0.06, grav=0.7, wind=0.75, radius=0.02)
    FAN: Final[Swing] = Swing(stiff=0.05, damp=0.045, grav=0.5, wind=1.3, radius=0.014)
    SIDE: Final[Swing] = Swing(stiff=0.075, damp=0.06, grav=0.7, wind=0.95, radius=0.013)
    FRI: Final[Swing] = Swing(stiff=0.50, damp=0.14, grav=0.15, wind=0.40, radius=0.008)
    FRA: Final[Swing] = Swing(stiff=0.30, damp=0.10, grav=0.3, wind=0.6, radius=0.010)
    # ---- the long hair behind, drawn as bodies. A place is (x, z, d): metres outwards from the middle of her back, height,
    # and how far it lies over (+) or under (-) the common back of the hair, so who passes over whom can be read from the
    # tables. The two sides are drawn separately, they are no mirror copies
    # height | farthest point behind the axis | half width of that form | exponent (2 = ellipse, near 1 = roof)
    OVAL: Final[F64] = np.array(
        [
            (1.60, 0.136, 0.108, 2.0),
            (1.50, 0.148, 0.118, 2.0),
            (1.40, 0.174, 0.155, 2.0),
            (1.30, 0.214, 0.210, 1.8),
            (1.20, 0.268, 0.360, 1.4),
            (1.10, 0.322, 0.560, 1.25),
            (1.00, 0.352, 0.650, 1.25),
            (0.90, 0.366, 0.720, 1.25),
            (0.80, 0.362, 0.700, 1.25),
            (0.70, 0.355, 0.690, 1.25),
        ]
    )
    # upper ends of the big locks on her left, metres: x from the sheet's back/front view, y from its side view
    B1: Final[list[Point]] = [(0.019, 0.146, 1.50), (0.023, 0.161, 1.43), (0.032, 0.188, 1.35)]
    B2: Final[list[Point]] = [(0.056, 0.134, 1.50), (0.063, 0.151, 1.42), (0.079, 0.178, 1.33)]
    B3: Final[list[Point]] = [(0.083, 0.112, 1.50), (0.092, 0.132, 1.42), (0.106, 0.158, 1.33)]
    B4: Final[list[Point]] = [(0.086, 0.088, 1.56), (0.095, 0.098, 1.50), (0.106, 0.118, 1.42), (0.121, 0.145, 1.33)]
    B5: Final[list[Point]] = [(0.103, 0.074, 1.50), (0.113, 0.098, 1.42), (0.130, 0.130, 1.33)]
    F3: Final[list[Point]] = [(0.106, 0.062, 1.50), (0.118, 0.086, 1.43), (0.140, 0.114, 1.35), (0.178, 0.140, 1.265)]
    F2: Final[list[Point]] = [
        (0.090, 0.068, 1.56),
        (0.100, 0.074, 1.50),
        (0.114, 0.094, 1.44),
        (0.150, 0.124, 1.365),
        (0.195, 0.143, 1.285),
    ]
    M1: Final[list[Point]] = [(0.048, 0.125, 1.53), (0.050, 0.140, 1.42), (0.060, 0.162, 1.32)]
    M2: Final[list[Point]] = [(0.078, 0.098, 1.53), (0.090, 0.120, 1.42), (0.104, 0.142, 1.32)]
    M3: Final[list[Point]] = [(0.094, 0.068, 1.53), (0.104, 0.098, 1.42), (0.124, 0.126, 1.32)]
    I1: Final[list[Point]] = [(0.046, 0.086, 1.50), (0.054, 0.106, 1.40), (0.070, 0.130, 1.30)]
    I2: Final[list[Point]] = [(0.080, 0.052, 1.50), (0.096, 0.088, 1.41), (0.120, 0.118, 1.32)]

    @final
    class Curl(NamedTuple):
        """A C-curl: the hair hangs straight down, then bends to the direction `a` (degrees: 0 = along the back of the hair
        to its middle, below 0 rising from it, 90 = forwards into it, 180 = outwards; it turns on the way from the first to
        the second) with the radius `r` (it closes or opens) until its direction has turned by `turn` degrees"""

        a: Span
        r: Span
        turn: float

    @final
    class Tip(NamedTuple):
        """an end of a body"""

        share: float  # of the width
        at: Point  # where it hangs straight down
        curl: Curl
        long: bool = False  # drawn out, see LONG

    @final
    class Group(NamedTuple):
        """ends that stay together a little longer"""

        share: float
        z: float  # height where it forks
        ends: tuple[Tip | Group, ...]
        lead: int  # the end that its line follows

    @final
    class Crest(NamedTuple):
        """the ridge of a body that leads to one of its ends"""

        x: tuple[float, float, float, float]  # its place across (-1 = border to the middle, 1 = outer one) at the heights
        low: float  # how high it stands below the shoulders
        high: float  # and on the head, as a share of that
        lean: float  # which side falls off steeply (1 = the outer one)

    # the heights of Crest.x
    CREST: Final[tuple[float, float, float, float]] = (1.67, 1.55, 1.42, 1.30)

    @final
    @dataclass(frozen=True, slots=True)
    class Body:
        low: list[Point]  # its middle line below the shoulders
        w: Table  # half width by height, from above
        z: float  # where it comes apart
        lead: int  # the end that its chain runs in
        ends: tuple[Tip | Group, ...]  # from the middle of the back outwards
        crests: tuple[Crest, ...]  # one for each of them
        fy: float = 1.0  # depth

    # Outer lengths share the upper and terminal heights; the intervening
    # bellies, branch turns and leading tips are independent on each side.
    def mantle(top: float, *peaks: Span, hem: float) -> Table:
        return ((1.27, top), *peaks, (1.0, hem))

    # The bridge and the three middle panels have identical transverse
    # profiles left and right. The lining inherits the ridges, not the widths.
    BRIDGE_WIDTH: Final[Table] = ((1.56, 0.008), (1.48, 0.018), (1.30, 0.026), (1.12, 0.036), (1.0, 0.032))
    MIDDLE_WIDTHS = {
        lane: tuple(zip((1.62, 1.52, 1.32, 1.1, 1.0), widths, strict=True))
        for lane, widths in enumerate((
            (0.012, 0.022, 0.026, 0.032, 0.028),
            (0.012, 0.022, 0.026, 0.036, 0.032),
            (0.012, 0.020, 0.024, 0.040, 0.038),
        ), 1)
    }
    LINING_SHOULDER = {
        "L": (0.018, 0.021, 0.025),
        "R": (0.022, 0.028, 0.032),
    }
    LINING_HEM = {1: (0.033, 0.030), 2: (0.036, 0.032)}

    def lining(side: str, lane: int) -> Table:
        widths = (*LINING_SHOULDER[side], *LINING_HEM[lane])
        return tuple(zip((1.60, 1.50, 1.38, 1.1, 0.95), widths, strict=True))

    INNER_RELIEF = {
        "L1": (
            Crest((-0.45, -0.45, -0.40, -0.50), 0.9, 1, 0.3),
            Crest((0.50, 0.50, 0.45, 0.45), 1.0, 1, -0.3),
        ),
        "L2": (
            Crest((-0.50, -0.45, -0.45, -0.55), 0.9, 1, 0.3),
            Crest((0.45, 0.50, 0.40, 0.40), 1.0, 1, -0.4),
        ),
        "R1": (
            Crest((-0.40, -0.40, -0.35, -0.40), 1.0, 1, -0.3),
            Crest((0.55, 0.55, 0.50, 0.55), 0.8, 1, 0.3),
        ),
        "R2": (
            Crest((-0.45, -0.50, -0.40, -0.50), 1.0, 1, 0.4),
            Crest((0.50, 0.45, 0.50, 0.45), 0.9, 1, -0.3),
        ),
    }

    TRESS: Final[dict[str, Body]] = {
        "L1": Body(
            low=[(0.052, 1.27, 0.002), (0.079, 1.19, 0.002)],
            w=mantle(0.035, (1.18, 0.041), hem=0.032),
            z=1.19, lead=1,
            ends=(
                Tip(0.18, (0.100, 1.050, 0.008), Curl((-10, 10), (0.044, 0.028), 142)),
                Group(share=0.82, z=1.070, lead=0, ends=(
                    Tip(0.58, (0.138, 0.950, 0.008), Curl((6, 34), (0.082, 0.052), 112), long=True),
                    Tip(0.42, (0.186, 0.890, -0.010), Curl((10, 40), (0.110, 0.090), 42), long=True),
                )),
            ),
            crests=(
                Crest((-0.35, -0.50, -0.80, -0.74), 0.6, 0.2, 0.4),
                Crest((0.10, 0.30, -0.06, 0.12), 1.0, 1.0, -0.5),
            ),
        ),
        "L2": Body(
            low=[(0.103, 1.25, 0.003), (0.129, 1.17, 0.005)],
            w=mantle(0.036, (1.14, 0.044), hem=0.034),
            z=1.15, lead=1,
            ends=(
                Tip(0.30, (0.153, 0.865, 0.014), Curl((2, 28), (0.074, 0.046), 106), long=True),
                Group(share=0.70, z=1.000, lead=0, ends=(
                    Tip(0.62, (0.200, 0.805, 0.002), Curl((15, 45), (0.080, 0.054), 108)),
                    Tip(0.38, (0.228, 0.870, -0.016), Curl((10, 45), (0.100, 0.078), 54), long=True),
                )),
            ),
            crests=(
                Crest((-0.52, -0.40, -0.72, -0.60), 0.9, 0.3, 0.5),
                Crest((0.35, 0.10, 0.36, 0.18), 1.0, 1.0, -0.4),
            ),
        ),
        "L3": Body(
            low=[(0.120, 1.25, 0.005), (0.134, 1.17, 0.012)],
            w=mantle(0.026, (1.12, 0.030), hem=0.022),
            z=1.09, lead=0,
            ends=(
                Tip(0.66, (0.166, 0.905, 0.022), Curl((-4, 18), (0.096, 0.070), 64), long=True),
                Tip(0.34, (0.197, 0.945, 0.012), Curl((0, 30), (0.110, 0.085), 44), long=True),
            ),
            crests=(
                Crest((-0.10, 0.10, -0.40, -0.15), 1.0, 0.8, 0.6),
                Crest((0.70, 0.78, 0.50, 0.66), 0.7, 0.1, 0.3),
            ),
        ),
        "L5": Body(
            low=[(0.160, 1.22, -0.004), (0.190, 1.13, -0.008)],
            w=mantle(0.030, (1.12, 0.042), hem=0.034),
            z=1.13, lead=0,
            ends=(
                Group(share=0.74, z=1.000, lead=1, ends=(
                    Tip(0.44, (0.224, 0.905, 0.008), Curl((0, 30), (0.104, 0.080), 52), long=True),
                    Tip(0.56, (0.246, 0.850, -0.006), Curl((105, 125), (0.084, 0.058), 112)),
                )),
                Tip(0.26, (0.250, 0.920, -0.014), Curl((10, 45), (0.100, 0.080), 48), long=True),
            ),
            crests=(
                Crest((-0.20, 0.10, -0.40, -0.12), 0.9, 0.9, 0.5),
                Crest((0.70, 0.80, 0.52, 0.74), 0.8, 0.2, -0.4),
            ),
        ),
        "L6": Body(
            low=[(0.228, 1.175, 0.0), (0.281, 1.09, 0.0)],
            w=mantle(0.023, (1.15, 0.038), (1.05, 0.045), hem=0.040),
            z=1.165, lead=1,
            ends=(
                Tip(0.26, (0.250, 0.880, -0.012), Curl((10, 40), (0.090, 0.066), 62), long=True),
                Group(share=0.74, z=1.075, lead=0, ends=(
                    Group(share=0.72, z=0.985, lead=0, ends=(
                        Tip(0.58, (0.364, 0.828, -0.002), Curl((22, 50), (0.080, 0.054), 112)),
                        Tip(0.42, (0.388, 0.905, 0.010), Curl((-8, 10), (0.060, 0.040), 96)),
                    )),
                    Tip(0.28, (0.374, 1.000, 0.004), Curl((0, 25), (0.050, 0.036), 112)),
                )),
            ),
            crests=(
                Crest((-0.76, -0.72, -0.74, -0.72), 0.8, 0.1, 0.4),
                Crest((-0.24, 0.05, -0.20, 0.10), 1.0, 0.9, 0.5),
            ),
        ),
        "L4": Body(
            low=[(0.150, 1.22, -0.022), (0.176, 1.11, -0.026)],
            w=BRIDGE_WIDTH,
            z=1.00, lead=1, fy=0.96,
            ends=(
                Tip(0.42, (0.180, 0.830, -0.018), Curl((20, 60), (0.100, 0.080), 58)),
                Tip(0.58, (0.222, 0.790, -0.016), Curl((35, 80), (0.074, 0.054), 96)),
            ),
            crests=(
                Crest((-0.45, -0.45, -0.30, -0.55), 0.9, 1.0, 0.3),
                Crest((0.50, 0.50, 0.60, 0.40), 1.0, 1.0, -0.4),
            ),
        ),
        "L7": Body(
            low=[(0.246, 1.205, -0.008), (0.312, 1.130, -0.002)],
            w=[(1.56, 0.005), (1.48, 0.011), (1.30, 0.014), (1.15, 0.023), (1.06, 0.027), (1.0, 0.024)],
            z=1.10, lead=0,
            ends=(
                Tip(0.62, (0.414, 0.915, -0.004), Curl((-4, 20), (0.064, 0.044), 106), long=True),
                Tip(0.38, (0.438, 0.975, 0.006), Curl((0, 15), (0.074, 0.042), 114)),
            ),
            crests=(
                Crest((-0.45, -0.45, -0.30, -0.45), 1.0, 1.0, 0.4),
                Crest((0.50, 0.50, 0.60, 0.55), 0.8, 1.0, -0.3),
            ),
        ),
        "R1": Body(
            low=[(0.057, 1.27, 0.001), (0.090, 1.19, -0.002)],
            w=mantle(0.034, (1.16, 0.044), hem=0.034),
            z=1.17, lead=1,
            ends=(
                Tip(0.22, (0.114, 0.885, 0.004), Curl((0, 25), (0.064, 0.042), 100), long=True),
                Group(share=0.78, z=1.040, lead=0, ends=(
                    Tip(0.56, (0.167, 0.825, -0.004), Curl((10, 40), (0.084, 0.058), 104)),
                    Tip(0.44, (0.198, 0.930, -0.010), Curl((15, 45), (0.100, 0.080), 50), long=True),
                )),
            ),
            crests=(
                Crest((-0.52, -0.70, -0.40, -0.68), 0.8, 0.3, -0.5),
                Crest((0.20, -0.08, 0.36, 0.05), 1.0, 1.0, 0.5),
            ),
        ),
        "R2": Body(
            low=[(0.083, 1.25, 0.004), (0.095, 1.17, 0.009)],
            w=mantle(0.028, (1.12, 0.036), hem=0.026),
            z=1.11, lead=0,
            ends=(
                Tip(0.64, (0.123, 0.985, 0.018), Curl((6, 34), (0.078, 0.050), 112), long=True),
                Tip(0.36, (0.158, 0.935, 0.012), Curl((-2, 25), (0.100, 0.076), 56), long=True),
            ),
            crests=(
                Crest((-0.05, -0.36, 0.05, -0.28), 1.0, 0.9, -0.5),
                Crest((0.74, 0.60, 0.80, 0.66), 0.8, 0.2, 0.4),
            ),
        ),
        "R3": Body(
            low=[(0.128, 1.24, 0.003), (0.156, 1.15, 0.002)],
            w=mantle(0.036, (1.14, 0.047), hem=0.036),
            z=1.14, lead=1,
            ends=(
                Tip(0.20, (0.170, 0.880, 0.008), Curl((0, 25), (0.080, 0.056), 74), long=True),
                Group(share=0.80, z=1.030, lead=0, ends=(
                    Tip(0.44, (0.202, 0.835, 0.002), Curl((15, 45), (0.078, 0.054), 100)),
                    Group(share=0.56, z=0.955, lead=0, ends=(
                        Tip(0.58, (0.232, 0.890, -0.006), Curl((10, 40), (0.094, 0.070), 66), long=True),
                        Tip(0.42, (0.254, 0.835, -0.010), Curl((100, 120), (0.066, 0.048), 98)),
                    )),
                )),
            ),
            crests=(
                Crest((-0.66, -0.46, -0.76, -0.68), 0.7, 0.2, 0.4),
                Crest((0.0, 0.30, -0.12, 0.16), 1.0, 1.0, 0.5),
            ),
        ),
        "R5": Body(
            low=[(0.150, 1.24, 0.000), (0.170, 1.15, 0.002)],
            w=mantle(0.026, (1.12, 0.036), hem=0.026),
            z=1.075, lead=1,
            ends=(
                Tip(0.40, (0.193, 0.915, 0.014), Curl((0, 25), (0.110, 0.084), 50), long=True),
                Tip(0.60, (0.228, 0.865, 0.000), Curl((105, 125), (0.080, 0.056), 112)),
            ),
            crests=(
                Crest((-0.30, -0.46, -0.10, -0.50), 0.9, 0.9, 0.4),
                Crest((0.50, 0.38, 0.60, 0.34), 1.0, 0.3, -0.5),
            ),
        ),
        "R6": Body(
            low=[(0.226, 1.18, 0.0), (0.272, 1.10, 0.0)],
            w=mantle(0.027, (1.14, 0.040), (1.05, 0.046), hem=0.042),
            z=1.115, lead=1,
            ends=(
                Tip(0.26, (0.254, 0.900, -0.012), Curl((10, 40), (0.092, 0.068), 58), long=True),
                Group(share=0.74, z=0.985, lead=0, ends=(
                    Tip(0.46, (0.368, 0.812, 0.0), Curl((18, 45), (0.084, 0.056), 112)),
                    Tip(0.32, (0.382, 0.905, 0.010), Curl((-10, 10), (0.052, 0.036), 88)),
                    Tip(0.22, (0.404, 0.848, -0.006), Curl((5, 30), (0.068, 0.048), 98)),
                )),
            ),
            crests=(
                Crest((-0.60, -0.45, -0.72, -0.66), 0.9, 0.3, 0.4),
                Crest((0.15, 0.35, 0.0, 0.10), 1.0, 1.0, 0.4),
            ),
        ),
        "R4": Body(
            low=[(0.146, 1.22, -0.022), (0.172, 1.11, -0.026)],
            w=BRIDGE_WIDTH,
            z=1.03, lead=0, fy=0.96,
            ends=(
                Tip(0.60, (0.184, 0.800, -0.018), Curl((10, 50), (0.092, 0.070), 72)),
                Tip(0.40, (0.230, 0.865, -0.022), Curl((10, 40), (0.096, 0.074), 56), long=True),
            ),
            crests=(
                Crest((-0.40, -0.40, -0.55, -0.30), 1.0, 1.0, -0.4),
                Crest((0.55, 0.55, 0.42, 0.62), 0.8, 1.0, 0.3),
            ),
        ),
        "R7": Body(
            low=[(0.242, 1.205, -0.008), (0.304, 1.135, -0.002)],
            w=[(1.56, 0.005), (1.48, 0.011), (1.30, 0.014), (1.15, 0.023), (1.06, 0.028), (1.0, 0.024)],
            z=1.075, lead=0,
            ends=(
                Tip(0.44, (0.412, 0.970, 0.000), Curl((-4, 20), (0.060, 0.038), 122)),
                Tip(0.56, (0.440, 0.900, 0.006), Curl((0, 20), (0.086, 0.052), 118)),
            ),
            crests=(
                Crest((-0.50, -0.50, -0.65, -0.55), 0.8, 1.0, -0.3),
                Crest((0.45, 0.45, 0.35, 0.45), 1.0, 1.0, 0.4),
            ),
        ),
        "mL1": Body(
            low=[(0.080, 1.21, -0.018), (0.104, 1.10, -0.020)],
            w=MIDDLE_WIDTHS[1],
            z=1.04, lead=1,
            ends=(
                Tip(0.42, (0.130, 0.900, -0.018), Curl((0, 40), (0.110, 0.090), 34), long=True),
                Tip(0.58, (0.160, 0.845, -0.018), Curl((0, 40), (0.110, 0.090), 40), long=True),
            ),
            crests=INNER_RELIEF["L1"],
        ),
        "mL2": Body(
            low=[(0.126, 1.21, -0.034), (0.156, 1.10, -0.040)],
            w=MIDDLE_WIDTHS[2],
            z=0.99, lead=1, fy=0.88,
            ends=(
                Tip(0.42, (0.176, 0.880, -0.036), Curl((0, 60), (0.110, 0.090), 36)),
                Tip(0.58, (0.210, 0.850, -0.034), Curl((10, 45), (0.100, 0.080), 48), long=True),
            ),
            crests=INNER_RELIEF["L2"],
        ),
        "mL3": Body(
            low=[(0.164, 1.21, -0.030), (0.214, 1.10, -0.030)],
            w=MIDDLE_WIDTHS[3],
            z=1.06, lead=1, fy=0.9,
            ends=(
                Tip(0.34, (0.226, 0.915, -0.032), Curl((20, 60), (0.100, 0.080), 50), long=True),
                Group(share=0.66, z=0.960, lead=0, ends=(
                    Tip(0.55, (0.244, 0.850, -0.028), Curl((20, 50), (0.092, 0.070), 62), long=True),
                    Tip(0.45, (0.262, 0.815, -0.020), Curl((10, 40), (0.080, 0.058), 84)),
                )),
            ),
            crests=(
                Crest((-0.55, -0.55, -0.50, -0.62), 0.8, 1, 0.3),
                Crest((0.35, 0.35, 0.30, 0.35), 1.0, 1, 0.3),
            ),
        ),
        "mR1": Body(
            low=[(0.078, 1.21, -0.018), (0.100, 1.10, -0.020)],
            w=MIDDLE_WIDTHS[1],
            z=1.02, lead=0,
            ends=(
                Tip(0.60, (0.140, 0.875, -0.018), Curl((0, 40), (0.110, 0.090), 38), long=True),
                Tip(0.40, (0.166, 0.900, -0.020), Curl((10, 60), (0.110, 0.090), 34), long=True),
            ),
            crests=INNER_RELIEF["R1"],
        ),
        "mR2": Body(
            low=[(0.124, 1.21, -0.034), (0.150, 1.10, -0.040)],
            w=MIDDLE_WIDTHS[2],
            z=1.01, lead=0, fy=0.88,
            ends=(
                Tip(0.55, (0.186, 0.835, -0.032), Curl((0, 50), (0.110, 0.090), 44)),
                Tip(0.45, (0.214, 0.900, -0.034), Curl((10, 45), (0.100, 0.080), 48), long=True),
            ),
            crests=INNER_RELIEF["R2"],
        ),
        "mR3": Body(
            low=[(0.162, 1.21, -0.030), (0.210, 1.10, -0.030)],
            w=MIDDLE_WIDTHS[3],
            z=1.03, lead=0, fy=0.9,
            ends=(
                Group(share=0.70, z=0.955, lead=1, ends=(
                    Tip(0.42, (0.230, 0.885, -0.030), Curl((20, 60), (0.100, 0.080), 52), long=True),
                    Tip(0.58, (0.246, 0.850, -0.028), Curl((20, 50), (0.092, 0.070), 62), long=True),
                )),
                Tip(0.30, (0.276, 0.806, 0.004), Curl((14, 22), (0.078, 0.056), 86)),
            ),
            crests=(
                Crest((-0.30, -0.30, -0.25, -0.35), 1.0, 1, 0.3),
                Crest((0.70, 0.70, 0.65, 0.74), 0.8, 1, 0.3),
            ),
        ),
        "iL1": Body(
            low=[(0.094, 1.20, 0.0), (0.120, 1.10, 0.0)],
            w=lining("L", 1),
            z=1.03, lead=1, fy=0.55,
            ends=(
                Tip(0.45, (0.130, 0.945, 0.0), Curl((0, 40), (0.090, 0.070), 48)),
                Tip(0.55, (0.166, 0.900, 0.0), Curl((20, 60), (0.080, 0.060), 66)),
            ),
            crests=INNER_RELIEF["L1"],
        ),
        "iL2": Body(
            low=[(0.118, 1.255, 0.041), (0.134, 1.20, 0.022), (0.172, 1.09, 0.004)],
            w=lining("L", 2),
            z=1.00, lead=1, fy=0.58,
            ends=(
                Tip(0.40, (0.196, 0.900, 0.0), Curl((90, 110), (0.090, 0.070), 60)),
                Tip(0.60, (0.230, 0.850, 0.0), Curl((100, 125), (0.084, 0.062), 96)),
            ),
            crests=INNER_RELIEF["L2"],
        ),
        "iR1": Body(
            low=[(0.094, 1.20, 0.0), (0.120, 1.10, 0.0)],
            w=lining("R", 1),
            z=1.01, lead=0, fy=0.55,
            ends=(
                Tip(0.58, (0.134, 0.915, 0.024), Curl((0, 40), (0.084, 0.064), 62)),
                Tip(0.42, (0.170, 0.940, 0.0), Curl((20, 60), (0.090, 0.070), 46)),
            ),
            crests=INNER_RELIEF["R1"],
        ),
        "iR2": Body(
            low=[(0.118, 1.255, 0.041), (0.134, 1.20, 0.022), (0.170, 1.09, 0.004)],
            w=lining("R", 2),
            z=1.02, lead=0, fy=0.58,
            ends=(
                Tip(0.56, (0.202, 0.840, 0.0), Curl((95, 115), (0.088, 0.066), 88)),
                Tip(0.44, (0.236, 0.890, 0.0), Curl((100, 125), (0.086, 0.064), 78)),
            ),
            crests=INNER_RELIEF["R2"],
        ),
    }

    @final
    @dataclass(frozen=True, slots=True)
    class Loose:
        """a free strand"""

        chain: str  # of the body that it hangs on
        way: list[Point]
        at: Point  # where it hangs straight down
        curl: Curl
        w: float  # half width

    FREE: Final[list[Loose]] = [
        Loose(
            chain="hair_bL7",
            way=[(0.150, 1.33, -0.006), (0.205, 1.235, 0.004), (0.275, 1.155, 0.016), (0.360, 1.085, 0.022)],
            at=(0.458, 0.950, 0.018),
            curl=Curl((5, 35), (0.084, 0.046), 130),
            w=0.0056,
        ),
        Loose(
            chain="hair_bL3",
            way=[(0.104, 1.36, -0.008), (0.112, 1.26, 0.012), (0.122, 1.12, 0.026)],
            at=(0.128, 1.010, 0.032),
            curl=Curl((0, 25), (0.058, 0.038), 100),
            w=0.0046,
        ),
        Loose(
            chain="hair_bL2",
            way=[(0.040, 1.38, -0.008), (0.068, 1.27, 0.012), (0.122, 1.14, 0.028), (0.180, 1.03, 0.034)],
            at=(0.212, 0.950, 0.036),
            curl=Curl((-24, -6), (0.090, 0.070), 50),
            w=0.0040,
        ),
        Loose(
            chain="hair_bL2",
            way=[(0.060, 1.37, -0.006), (0.078, 1.29, 0.014), (0.104, 1.18, 0.042)],
            at=(0.148, 0.915, 0.050),
            curl=Curl((-10, 15), (0.066, 0.046), 84),
            w=0.0048,
        ),
        Loose(
            chain="hair_bR7",
            way=[(0.150, 1.33, -0.006), (0.212, 1.225, 0.004), (0.290, 1.150, 0.018), (0.392, 1.090, 0.024)],
            at=(0.466, 0.985, 0.020),
            curl=Curl((0, 25), (0.074, 0.038), 134),
            w=0.0052,
        ),
        Loose(
            chain="hair_bR2",
            way=[(0.024, 1.37, -0.008), (0.050, 1.26, 0.012), (0.112, 1.11, 0.030)],
            at=(0.164, 0.965, 0.032),
            curl=Curl((-10, 10), (0.090, 0.058), 82),
            w=0.0046,
        ),
        Loose(
            chain="hair_bR1",
            way=[(0.022, 1.36, -0.008), (0.036, 1.25, 0.002), (0.066, 1.13, 0.010)],
            at=(0.082, 1.010, 0.010),
            curl=Curl((-5, 15), (0.030, 0.020), 124),
            w=0.0034,
        ),
        Loose(
            chain="hair_bR2",
            way=[(0.070, 1.36, -0.006), (0.088, 1.27, 0.016), (0.110, 1.17, 0.040)],
            at=(0.128, 1.045, 0.050),
            curl=Curl((-12, 10), (0.044, 0.028), 118),
            w=0.0044,
        ),
    ]
    # ---- the ball: the one round form that all hair of the head lies on, like the solid shape a sculptor starts from. Its
    # outline in any view is one curve without a corner (radius 75 to 180 mm nearly everywhere).
    # azimuth (0 = her front, + = her left) | half width | height of the widest place over C0 | top over C0 | exponent (2
    # = ellipse); degrees and millimetres. It is where the OUTSIDE of the hair shall be
    BALL: Final[F64] = np.array(
        [
            (-180, 124.0, 0, 121.0, 2.22),
            (-150, 119.0, 0, 121.0, 2.18),
            (-135, 112.5, 0, 121.0, 2.14),
            (-120, 107.0, 0, 121.0, 2.08),
            (-105, 102.0, 0, 121.0, 2.04),
            (-90, 98.0, 0, 121.0, 2.02),
            (-75, 96.0, 0, 121.0, 2.02),
            (-60, 95.0, 0, 121.0, 2.03),
            (-45, 95.0, 4, 121.0, 2.04),
            (-25, 100.0, 12, 121.0, 2.07),
            (0, 103.5, 15, 121.0, 2.08),
            (25, 100.0, 12, 121.0, 2.07),
            (45, 94.0, 3, 121.0, 2.04),
            (60, 94.0, 0, 121.0, 2.0),
            (75, 97.0, 0, 121.0, 1.98),
            (90, 103.0, 0, 121.0, 1.98),
            (105, 109.0, 0, 121.0, 2.00),
            (120, 112.5, 0, 121.0, 2.05),
            (135, 114.5, 0, 121.0, 2.12),
            (150, 118.0, 0, 121.0, 2.18),
            (180, 124.0, 0, 121.0, 2.22),
        ],
        float,
    )

    # distance from C0 (metres) over height angle and azimuth (degrees)
    type Round = RectBivariateSpline

    BR: Final[Round] = groom.radial_profile(
        BALL, np.arange(-20.0, 90.1, 1.0), np.arange(-200.0, 200.1, 2.0), (40.0, 190.0),
    )

    def reach(h: F64, a: F64) -> F64:
        """how far the ball reaches from C0 at height angle h and azimuth a (degrees)"""
        return BR.ev(np.clip(h, -20, 90), a)

    # the panels are drawn on a form so much further in, their own thickness and lift bring their outside to the ball
    UNDER: Final[float] = 0.0040

    def _gd(ps: F64) -> F64:
        r, a, e = aim(ps)
        return r / (reach(e, a) - UNDER)

    def _gb(ps: F64) -> F64:
        r, a, e = aim(ps)
        return r / reach(e, a)

    def dome_n(ps: F64) -> F64:
        return slope(_gd, ps, 4e-4)

    def dome(ps: F64, off: float = 0.0) -> F64:
        """radial projection to that form, then `off` metres outwards"""
        q = ps
        for _ in range(7):
            q = C0 + (q - C0) / _gd(q)[..., None]
        return q + dome_n(q) * off

    def ball(ps: F64) -> tuple[F64, F64]:
        """Outer contour for the panels already shaped over the under-dome."""
        r, a, e = aim(ps)
        d = (ps - C0) / r[..., None]
        qs = C0 + d * reach(e, a)[..., None]
        return qs, slope(_gb, qs, 1e-3)

    def top_pt(x: float, y: float, off: float = 0.0) -> F64:
        """point of the crown seen at (x,y) from above; x<0 is her right"""
        a, b = 1.60, 1.76
        for _ in range(40):
            m = (a + b) / 2
            a, b = (m, b) if _gd(np.array([x, y, m])) < 1 else (a, m)
        ps = np.array([x, y, a])
        return ps + dome_n(ps) * off

    def _on_dome(ps: F64) -> tuple[F64, F64]:
        q = dome(ps)
        return q, dome_n(q)

    # Sample the rear guides in horizontal slices; the shoulder and the nape
    # release the upper surface at different heights.
    Curtain = partial(
        groom.GuideCurtain, axis_y=0.020, heights=(1.250, 1.6501, 0.005), angles=(-90, 90.1, 3.0),
        samples=400, penalties=(0.02, 0.05), padding=0.10, blur=(2.0, 1.0), steps=(0.03, 0.006),
        upper=_on_dome, blend=(1.556, 1.612), bounds=((1.30, 1.40), (1.63, 1.60)),
    )

    def wrap(
        b: Build,
        e: Lock,
        z0: float,
        z1: float,
        lift: Callable[[F64], F64] | None = None,
        edge: Edge | None = None,
        form: groom.GuideCurtain | None = None,
        deep: float = 0.0006,
    ) -> None:
        """Roll each sheet over the composite surface while preserving its centre height."""
        n, _ = e.rows()
        line = e.line[:n]
        w = ss(z0, z1, line[:, 2])
        if w.max() <= 0:
            return
        if lift is None:
            p, normal = _on_dome(line)
            height = ((line - p) * normal).sum(1)
        else:
            height = lift(e.share[:n])
        inset = deep * ss(1.60, 1.66, line[:, 2])[:, None]
        groom.conform(b, e, form or _on_dome, w, height, inset, edge, from_guide=True)

    def crown(
        root_y: float,
        azd: float,
        s: int,
        via: Point | None = None,
        over: float = 0.010,
        n: int = 5,
        sweep: float = 0.013,
    ) -> F64:
        """path over the skull for a panel: starts `over` metres beyond the parting (tucked under the other side) and
        `sweep` metres further in front, slants backwards from the line, then turns and passes azimuth azd at the widest
        height"""

        def at(x: float, y: float, z: float) -> F64:
            return on_hull(np.array([[x, y, z]]))[0]

        a = [at(-s * over, root_y - sweep, 1.72), at(s * 0.017, root_y - 0.10 * sweep, 1.715)]
        if via is not None:
            a.append(at(via[0] * s, via[1], via[2]))
        a.append(az(azd) * np.array([s, 1, 1]))
        qs = groom.over_hull(a, C0, on_hull, subdivisions=[2] * (len(a) - 2) + [n], radius=0.1)
        return qs[np.r_[0 : len(qs) - 2, len(qs) - 1]]

    def hairline(b: Build) -> None:
        """hair on the skin where the scalp is only painted: combed strips above the ears, on her left with the clean
        lower border that is open to the eye, and the dark ground under the arched loops"""
        if (o := part_of(b.ctx, "head")) is None:
            return
        t = solid(o)

        def skin(s: int, ls: Sequence[Span], lift: float | list[float]) -> F64:
            ps: list[Point] = []
            for (y, z), h in zip(ls, np.broadcast_to(lift, len(ls))):
                q = t.ray_cast((s * 0.13, y, z), (-s, 0, 0), 0.13)[0]
                ps.append((q.x + s * h if q is not None else s * 0.074, y, z))
            return np.array(ps)

        for s in (1, -1):
            for dz, w, tn in ((0.0195, 0.0066, 0.34), (0.0100, 0.0062, 0.26), (0.0015, 0.0050, 0.16)):
                if s > 0 and dz < 0.005:
                    continue
                _ = b.lock(
                    bag="tight",
                    p=skin(
                        s=s,
                        ls=[
                            (-0.034, 1.6085 + dz),
                            (-0.014, 1.6010 + dz),
                            (0.006, 1.5960 + dz),
                            (0.026, 1.5935 + dz),
                            (0.046, 1.5925 + dz),
                            (0.062, 1.5920 + dz),
                        ],
                        lift=0.0012 + dz * 0.05,
                    ),
                    w=[(0, w * 0.7), (0.3, w), (0.8, w * 0.85), (1, w * 0.2)],
                    h=0.26,
                    n=18,
                    style=Style(facing=hull_n, k=8.0, tone=tn, under=0.5, wob=0.06),
                )
        # strands that follow the arched front panels underneath their border, between them and the wings of the fringe
        # (three on each side, darker the deeper they lie); they lie on the ball, each a little lower than the one before
        c0 = np.array([0, 0.015, 1.600])
        support = groom.GuideSet(
            b, Style(facing=lambda r: unit(r - c0), k=9.0, under=0.4, line=0.9, tw_root=0.03,
                     tw_tip=0.08, melt=(0.0, 0.0), rigid=(1.600, 1.640), span=(0.02, 0.30)),
            "leaf", 0.16, 34,
        )
        # Three levels per side share the narrowing law after the buried root.
        # Depth, flow and the first width remain independent on all six rails.
        tapers = {
            "L": (0.0043, 0.0057, 0.006, 0.0059, 0.0057, 0.0054, 0.0053, 0.0015),
            "R": (0.0038, 0.0045, 0.0045, 0.0045, 0.0043, 0.0041, 0.0038, 0.0015),
        }
        arches = (
            ("L", 0.0040,
             (-0.0010, 0.011, 0.0194, 0.027, 0.0333, 0.0391, 0.0438, 0.048, 0.0603),
             (-0.0420, -0.0444, -0.0462, -0.0482, -0.0497, -0.0508, -0.0509, -0.0503, -0.0456),
             (1.6936, 1.6922, 1.6899, 1.6855, 1.6797, 1.6724, 1.6653, 1.6574, 1.6288)),
            ("L", 0.0044,
             (0.0000, 0.0104, 0.0178, 0.0245, 0.0302, 0.0356, 0.04, 0.0441, 0.057),
             (-0.0452, -0.0472, -0.0492, -0.051, -0.0525, -0.0534, -0.0536, -0.053, -0.0481),
             (1.6910, 1.688, 1.6851, 1.6807, 1.6752, 1.6685, 1.6621, 1.6549, 1.6266)),
            ("L", 0.0044,
             (0.0008, 0.0099, 0.0161, 0.022, 0.0271, 0.0321, 0.0363, 0.0401, 0.0538),
             (-0.0482, -0.05, -0.052, -0.0539, -0.0552, -0.0561, -0.0562, -0.0556, -0.0505),
             (1.6885, 1.6838, 1.6803, 1.6758, 1.6708, 1.6648, 1.6589, 1.6525, 1.6246)),
            ("R", 0.0040,
             (0.0006, -0.0121, -0.0218, -0.0311, -0.039, -0.0456, -0.0512, -0.0554, -0.0664),
             (-0.0424, -0.0453, -0.0464, -0.0461, -0.0447, -0.043, -0.0414, -0.0403, -0.0345),
             (1.6938, 1.6915, 1.6886, 1.6838, 1.6776, 1.6703, 1.6623, 1.6537, 1.6248)),
            ("R", 0.0042,
             (-0.0012, -0.0129, -0.0216, -0.03, -0.0372, -0.0434, -0.0488, -0.053, -0.0648),
             (-0.0450, -0.0468, -0.0476, -0.0475, -0.0465, -0.0452, -0.0438, -0.0427, -0.0365),
             (1.6908, 1.6872, 1.684, 1.6793, 1.6736, 1.667, 1.6597, 1.6519, 1.6235)),
            ("R", 0.0042,
             (-0.0028, -0.0137, -0.0214, -0.0289, -0.0355, -0.0412, -0.0464, -0.0505, -0.0634),
             (-0.0474, -0.0482, -0.0488, -0.0488, -0.0482, -0.0473, -0.0462, -0.0451, -0.0384),
             (1.6880, 1.6829, 1.6794, 1.6749, 1.6696, 1.6637, 1.6571, 1.65, 1.6222)),
        )
        tones = (0.3, 0.42, 0.54)
        for num, (sd, root, x, y, z) in enumerate(arches):
            lane = num % len(tones)
            tn = tones[lane]
            rows = flow.stations(x, y, z, (root, *tapers[sd]))
            b.named[f"H{sd}{lane}"] = support.lock(
                "fringe", 1, rows, chains="hair_c" + sd,
                tone=[(0, min(1.0, tn + 0.30)), (0.12, tn + 0.05), (0.5, tn), (1, 0.9)],
            )
        # the lowest strip on her left is the hairline: closed, clear of the skin, its lower border 2-3 mm below the
        # painted scalp (facedraw.HAIRLINE), from the framing panel to behind the top of the ear
        ls = [
            (-0.034, 1.6165),
            (-0.025, 1.6085),
            (-0.0145, 1.5990),
            (-0.0015, 1.5950),
            (0.013, 1.5930),
            (0.026, 1.5920),
            (0.040, 1.5920),
            (0.054, 1.5932),
            (0.066, 1.5960),
        ]
        _ = b.lock(
            bag="tight",
            p=skin(1, ls, [0.0014, 0.0016, 0.0017, 0.0017, 0.0017, 0.0018, 0.0020, 0.0020, 0.0020]),
            w=[(0, 0.0050), (0.12, 0.0080), (0.35, 0.0086), (0.7, 0.0084), (0.9, 0.0062), (1, 0.0035)],
            h=0.17,
            sec="leaf",
            n=34,
            style=Style(facing=hull_n, k=6.0, tone=[(0, 0.10), (0.5, 0.14), (1, 0.40)], under=0.5),
        )
        # one pointed lock along it, so that the border is no ruled line
        _ = b.lock(
            bag="tight",
            p=skin(
                s=1,
                ls=[
                    (-0.034, 1.6095),
                    (-0.024, 1.6010),
                    (-0.0125, 1.5940),
                    (0.000, 1.5898),
                    (0.012, 1.5868),
                    (0.0245, 1.5832),
                ],
                lift=[0.0030, 0.0036, 0.0036, 0.0035, 0.0032, 0.0024],
            ),
            w=[(0, 0.0030), (0.2, 0.0046), (0.45, 0.0048), (0.7, 0.0034), (0.88, 0.0014), (1, 0)],
            h=0.20,
            sec="leaf",
            n=30,
            style=Style(
                facing=hull_n,
                k=6.0,
                tone=[(0, 0.12), (0.5, 0.05), (1, 0.02)],
                under=0.4,
                line=0.7,
                span=(0.1, 0.6),
            ),
        )

    def line_up(o: bpy.types.Object) -> tuple[F64, F64, BVHTree]:
        """where the painted hairline of the face (facedraw.HAIRLINE) runs over the head: azimuth in degrees -> height in
        metres"""
        me = mesh(o)
        painted = me.uv_layers[0].data
        t = solid(o)
        x0, y0, x1, y1 = facedraw.FULL
        hx, hy = np.array(facedraw.HAIRLINE, float).T
        turns = np.arange(-84.0, 84.1, 3.0)
        zs: list[float] = []
        for a in turns.tolist():
            last = 58.0
            for h in np.arange(58.0, -8.0, -0.5).tolist():
                d = np.array(groom.meridian(a, h))
                p, _, f, _ = t.ray_cast((C0 + d * 0.2).tolist(), (-d).tolist(), 0.2)
                if p is None or f is None:
                    continue
                ps = me.polygons[f]
                w = poly_3d_calc([me.vertices[i].co[:] for i in ps.vertices], p[:])
                at = [painted[i].uv[:] for i in range(ps.loop_start, ps.loop_start + ps.loop_total)]
                u = sum(k * q[0] for k, q in zip(w, at))
                v = sum(k * q[1] for k, q in zip(w, at))
                x, y = x0 + u * (x1 - x0), y0 + v * (y1 - y0)
                if y < np.interp(abs(x), hx, hy):
                    break
                last = h
            zs.append(last)
        return turns, np.array(zs), t

    def hairroots(b: Build, chart, cap: BVHTree) -> None:
        """Three growth laws share one measured hairline, from closed roots to fine wisps."""
        turns, hs, skin = chart
        rng = np.random.default_rng(44)
        top = unit(np.array([0, -0.050, 0.108]))
        root = ((0, 0.40), (0.25, 0.80), (0.55, 1))
        full = (*root, (0.90, 0.96), (0.96, 0.62), (1, 0))
        slim = (*root, (0.76, 0.72), (0.90, 0.30), (1, 0))
        base = Style(facing=lambda r: unit(r - C0), k=9.0, under=0.3, tw_root=0.2, tw_tip=0.30,
                     melt=(0.0, 0.0), span=(0.02, 0.16), wob=0.05)
        n = 0
        for row, (step, dip, span, widths, tone, taper, h, section, rings, ink) in enumerate((
            (2.9, (-1.2, 1.4), (0.82, 0.93), (0.0036, 0.0048), 0.20, full, 0.13, "thin", 14, 0.35),
            (4.6, (0.5, 5.0), (0.60, 0.90), (0.0024, 0.0040), 0.14, slim, 0.13, "thin", 14, 0.35),
            (5.0, (2.0, 8.0), (0.22, 0.45), (0.0006, 0.0010), 0.10, slim, 0.60, "hair", 9, 0.00),
        )):
            style = replace(base, line=ink, tone=[(0, 0.7), (0.35, tone + 0.15), (0.75, tone), (1, tone * 0.4)])
            for p, w in groom.scatter_roots(
                (skin, cap), C0, top, (turns, hs), rng, angles=(-68.0, 68.0), spacing=step, stride=(0.8, 1.2),
                jitter=1.2, dip=dip, span=span, widths=widths, bend=0.03, count=9, reach=0.17,
                stand_off=0.0002, layer_lift=0.00045 * row, rise=0.0005, ramp=4.0,
            ):
                b.lock("fringe", p, scale_profile(taper, w), h=h, sec=section, n=rings, style=style)
                n += 1
        say("HAIR roots at the hairline", n)

    def shell(b: Build) -> tuple[tuple[F64, F64, BVHTree], BVHTree]:
        """the solid head of hair under the locks: a closed dark-orange form 2 to 3 mm below whatever lies outside, made
        last, from the finished locks. Between two locks one sees this and never the other side of the room; its lower
        border runs out on the skin above the hairline"""
        omit = {("fringe", e.index) for name, e in b.named.items() if name in ("S", "T1", "RT", "L1e")}
        t = groom.surface(b, ("back", "tight", "fringe"), skip=omit)
        if (o := part_of(b.ctx, "head")) is None:
            raise ValueError("the hair needs her head first")
        turns = np.arange(-180, 180, 3.0)
        es = np.arange(90, -16, -2.5)
        na, ne = len(turns), len(es)
        a, e = np.meshgrid(np.radians(np.arange(-180, 180, 1.0)), np.radians(np.arange(90, -15.1, -1.25)))
        ds = np.stack([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], -1)

        def outside(tree: BVHTree) -> F64:
            """how far out it reaches in every direction"""
            hits = groom.depths(tree, C0 + ds * 0.17, ds, 0.17)
            return np.where(np.isfinite(hits) & (hits != 0), 0.17 - hits, 0.0)

        rs = outside(t)
        chart = line_up(o)
        skin = outside(chart[2])
        rs = np.where(rs < skin, skin, rs)
        rs[:3] = rs[:3].min()
        rs = minimum_filter(np.concatenate([rs[:, -12:], rs, rs[:, :12]], 1), (5, 7), mode="nearest")
        rs = (
            np.minimum(gaussian_filter(rs, (1.6, 2.2), mode="nearest"), rs + 0.0005)[::2, 12:-12:3]
            - 0.0020
            - 0.0016 * np.exp(-((0.115 * np.sin(a) * np.cos(e) / 0.012) ** 2))[::2, ::3]
        )
        q = np.degrees(a), np.degrees(e)
        rs = rs - (0.0060 * ss(38, 50, q[0]) * ss(118, 104, q[0]) * ss(6, 14, q[1]) * ss(62, 50, q[1]))[::2, ::3]
        skin = skin[::2, ::3]
        ds = ds[::2, ::3]
        e = e[::2, ::3]
        low = np.interp(
            turns,
            [-180, -120, -105, -75, -60, -45, -20, 0, 20, 45, 60, 80, 100, 120, 140, 180],
            [-10, -8, 4, 12, 20, 24, 27, 28, 27, 24, 20, 18, 26, 26, 0, -10],
        )
        # Reuse the exact skin rays for both the shell lip and the growing roots.
        ha_, hl_, _ = chart
        low = np.maximum(low, (np.interp(turns, ha_, hl_) + 3.0) * (np.abs(turns) < 60) + low * (np.abs(turns) >= 60))
        k = ss(0, 9, np.degrees(e) - low[None])
        qs = C0 + ds * (skin + 0.0004 + (rs - skin - 0.0004) * k)[..., None]
        qs[0] = qs[0].mean(0)

        def at(i: int, j: int) -> int:
            return 1 + (i - 1) * na + j % na

        ps = np.concatenate([qs[:1, 0], qs[1:].reshape(-1, 3)])
        keep = np.degrees(e) > low[None] - 3.0
        fs = [(0, at(1, j), at(1, j + 1)) for j in range(na)]
        fs += [
            (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
            for i in range(1, ne - 1)
            for j in range(na)
            if keep[i + 1, j] or keep[i + 1, (j + 1) % na]
        ]
        used = np.unique(np.concatenate([np.array(f) for f in fs]))
        mp = np.full(len(ps), -1)
        mp[used] = np.arange(len(used))
        cap = b.ctx.mesh(
            name="hair_cap",
            v=ps[used],
            fs=[tuple(int(mp[i]) for i in f) for f in fs],
            mats=toon.toon("HAIR_CAP", "#A14F31", "#743422", threshold=0.1, rim=0.0),
            weights="head",
            outline=0,
        )
        me = mesh(cap)
        layer(me, "ishair", "FLOAT", "POINT").data.foreach_set("value", np.ones(len(me.vertices), np.float32))
        return chart, solid(cap)

    def puff_d(ps: F64) -> F64:
        """more body on her right side between temple and ear: there the outline would fall in, seen from the front left.
        How far a point of that place moves outwards (up to 8 mm at 1.594 m); nothing at the border of the face, at the
        crown and behind the ear"""
        a = np.degrees(np.arctan2(0.006 - ps[..., 1], -ps[..., 0]))
        return (
            _puff()(np.clip(ps[..., 2], 1.41, 1.79)) * ss(-48.0, 2.0, a) * (1 - ss(27.0, 49.0, a)) * (ps[..., 0] < -0.02)
        )[..., None] * np.array([-0.945, -0.327, 0.0])

    @cache
    def _puff() -> PchipInterpolator[tuple[()]]:
        return PchipInterpolator(
            x=[1.40, 1.500, 1.525, 1.5525, 1.5726, 1.594, 1.612, 1.628, 1.648, 1.80],
            y=[0, 0, 0.0012, 0.0036, 0.0060, 0.0082, 0.0068, 0.0034, 0, 0],
        )

    def puff(b: Build) -> None:
        """all hair of that place moves together, so locks, lines and layers stay as they are (the swept sheets have it in
        their rows)"""
        for k, bs in b.bags.items():
            for i, v in enumerate(bs.points):
                if (k, i) not in b.firm:
                    v += puff_d(v)

    def settle(b: Build) -> None:
        """the front hair joins the ball: its big panels spring from under the other side of the parting like the panels
        of the crown and lie on it, the roots of the fringe come up to them"""
        out = [
            (0, -0.0100),
            (0.010, -0.0046),
            (0.018, -0.0022),
            (0.028, -0.0009),
            (0.045, -0.0008),
            (0.080, -0.0010),
            (1, -0.0010),
        ]
        low = [(p, v - (0.0007 if p > 0.012 else 0)) for p, v in out]
        deep = [(p, v - 0.0020 * float(np.interp(p, [0.010, 0.020, 0.080, 0.100], [0, 1, 1, 0.6]))) for p, v in low]

        # the front border bends down to the fringe
        def dip(s: int, a: float) -> Edge:
            return lambda t, x: (
                -a * (0.5 * (1 + s * x)) ** 2 * np.interp(t, [0, 0.03, 0.09, 0.25, 0.40], [0, 0.4, 1.0, 1.0, 0])
            )

        onto(b, "R1d", deep, 1.600, 1.640)
        onto(b, "L1d", [(p, v - 0.0012) for p, v in low], 1.612, 1.655)
        onto(b, "L1c", low, 1.612, 1.655)
        onto(b, "R1c", out, 1.600, 1.640, dip(1, 0.0016))
        onto(b, "L1a", out, 1.612, 1.655, dip(-1, 0.0016))
        for sd in "LR":
            for k, h in enumerate((-0.0019, -0.0025, -0.0031)):
                onto(b, f"H{sd}{k}", [(0, -0.0045), (0.005, h - 0.0005), (0.011, h), (1, h)], 1.640, 1.662)
        fringe_up(
            b=b,
            names=("FR", "FL", "A1", "A2", "B1", "C2", "C1", "B2", "S", "R2", "L2"),
            rise=[(26, 0), (30, 0.4), (36, 1.7), (42, 3.2), (48, 4.2), (56, 4.5), (64, 4.1), (75, 3.4)],
        )
        fringe_up(b, ("R1a",), [(0, 0), (10, 1.0), (20, 2.4), (35, 3.4), (48, 3.9), (75, 3.0)], 0.0)

    # the calm form of the front hair: tenths of a millimetre over the ball on the plane of height angles seen from the top
    # (rows from the face, -137.5 degrees, to the back, columns from her right, -125 degrees, to her left, step 12.5)
    FORM: Final[list[list[int]]] = [
        [341, 261, 176, 85, -7, -92, -161, -211, -240, -254, -257, -253, -239, -208, -158, -94, -24, 44, 104, 152, 191],
        [300, 224, 143, 56, -34, -114, -177, -220, -242, -248, -247, -247, -240, -215, -168, -106, -35, 31, 86, 129, 163],
        [253, 183, 107, 23, -65, -138, -191, -226, -239, -233, -226, -234, -238, -220, -178, -118, -48, 18, 67, 101, 126],
        [199, 133, 61, -25, -104, -158, -195, -200, -187, -156, -137, -157, -187, -196, -183, -134, -68, 1, 42, 63, 78],
        [141, 80, 8, -76, -135, -149, -132, -130, -124, -87, -60, -87, -123, -129, -128, -133, -101, -28, 3, 11, 16],
        [87, 36, -28, -97, -117, -91, -74, -76, -77, -47, -19, -45, -76, -76, -75, -89, -103, -64, -49, -51, -53],
        [33, -6, -49, -68, -49, -32, -27, -34, -40, -22, -2, -21, -39, -35, -35, -50, -67, -82, -101, -110, -120],
        [-28, -66, -86, -41, -13, 0, 6, -1, -12, -10, -2, -9, -12, -4, -7, -32, -60, -88, -149, -167, -184],
        [-58, -115, -114, -58, -22, 1, 10, 11, 2, -5, -3, -6, 1, 7, -6, -35, -75, -116, -182, -223, -246],
        [-59, -119, -114, -74, -35, -7, 3, 6, 6, -3, -3, -4, 5, 1, -15, -44, -90, -143, -206, -271, -299],
        [-68, -114, -94, -65, -34, -9, -1, 0, 0, 2, -2, 1, 2, -2, -19, -49, -96, -152, -219, -304, -339],
        [-53, -87, -55, -35, -18, -4, 1, 1, 0, 0, 1, 0, -1, -1, -20, -55, -102, -156, -226, -322, -363],
        [1, -36, -8, 5, 9, 10, 5, 0, -1, -1, 1, 0, 0, -2, -21, -57, -103, -157, -230, -329, -375],
        [110, 57, 59, 67, 55, 41, 23, 6, -1, -1, 0, -1, 1, -2, -19, -53, -98, -152, -235, -327, -376],
        [292, 209, 161, 155, 125, 93, 60, 29, 6, -1, -1, 0, 3, 5, -9, -40, -85, -144, -244, -318, -369],
        [515, 395, 287, 253, 211, 161, 112, 65, 31, 14, 9, 10, 16, 19, 9, -21, -68, -143, -250, -303, -355],
        [670, 537, 408, 325, 279, 219, 157, 102, 62, 39, 30, 29, 33, 34, 24, -6, -59, -153, -234, -288, -341],
    ]

    def _smooth() -> Round:
        g = np.arange(-137.5, 126, 12.5)
        return RectBivariateSpline(g[: len(FORM)], g[1 : 1 + len(FORM[0])], np.array(FORM) * 0.1)

    SMOOTH: Final[Round] = _smooth()

    def over_form(ps: F64) -> F64:
        """millimetres over that form, measured from the middle of the head"""
        r, turns, h = aim(ps)
        t, a = 90 - h, np.radians(turns)
        f = SMOOTH.ev(np.clip(-t * np.cos(a), -137, 62), np.clip(t * np.sin(a), -124, 124))
        return (r - reach(h, np.degrees(a))) * 1000 - f

    # the borders of the two windows bend towards the forehead, or one looks through under the fringe in profile
    ROLL: Final[Table] = [(0, 0.5), (0.42, 0.6), (0.72, 3.8), (1, 2.5)]
    # the front borders of the framing locks bend towards the temple, or they cover the eyes in profile
    EYE: Final[Table] = [(0, 0.6), (0.50, 0.7), (0.77, 6.2), (0.88, 5.0), (1, 0)]

    # the locks of the front from the lowest to the uppermost; a name alone: all locks of this bag as they lie
    COMB: Final[list[Combed | str]] = [
        Combed("FR", [(0, 1.0), (0.3, -1.2), (0.6, -2.6)], 0.2, 0.2, 0.4),
        Combed("FL", [(0, 1.0), (0.3, -1.2), (0.6, -2.6)], 0.2, 0.2, 0.4),
        Combed("A2", [(0, -0.9), (0.42, -0.9), (0.72, -4.0), (1, -4.6)], ROLL, 0.5, 0.7),
        Combed("C1", [(0, -0.4), (0.60, -0.5), (0.85, -3.0), (1, -3.4)], 0.5, 0.5, 0.7),
        Combed("B1", [(0, -0.2), (0.42, -0.4), (0.72, -3.4), (1, -4.0)], 0.5, 0.5, 0.7),
        Combed("C2", 0.2, 0.7, 0.7, 0.8, ridges=(Ridge.straight(-0.30, 0.10, 0.7, 0.9), Ridge.straight(0.50, 0.25, 0.4, 0.6))),
        Combed("R1b", [(0, -3.0), (0.3, -6.5), (1, -8.0)], 0.4, 0.4, 0.7, fade=(-6, -26)),
        Combed("L1b", [(0, -3.0), (0.3, -6.5), (1, -8.0)], 0.4, 0.4, 0.7, fade=(-6, -26)),
        Combed(
            "L2", [(0, -0.4), (0.50, -0.7), (0.85, -4.4), (1, -6.5)], 0.6, ROLL, 0.8, ridges=(Ridge.straight(0.25, -0.20, 0.7, 0.9),)
        ),
        Combed(
            "R2", [(0, -0.4), (0.50, -0.7), (0.82, -4.4), (1, -7.0)], ROLL, 0.6, 0.8, ridges=(Ridge.straight(-0.25, 0.20, 0.7, 0.9),)
        ),
        Combed("A1", [(0, 0.4), (0.42, 0.2), (0.72, -2.8), (1, -3.4)], 0.5, ROLL, 0.7),
        Combed("B2", 0.9, 0.5, 0.5, 0.7),
        Combed("R1d", -0.9, 0.4, 0.4, 0.7, fade=(6, -14)),
        Combed("W11", -0.5, 0.4, 0.4, 0.7, fade=(12, -8)),
        Combed("W6", -0.9, 0.4, 0.4, 0.7, fade=(34, 12)),
        "back",
        Combed("W8", -0.1, 0.4, 0.4, 0.7, fade=(34, 12)),
        Combed("W0", 0.1, 0.4, 0.4, 0.7, fade=(34, 16)),
        Combed("W9", 0.3, 0.4, 0.4, 0.7, fade=(16, -6)),
        Combed("L1d", -0.3, 0.5, 0.5, 0.7, fade=(12, -8)),
        Combed("L1c", 0.3, 0.6, 0.6, 0.8, fade=(12, -8)),
        Combed("R1a", 0.4, EYE, 0.6, 0.8, fade=(-10, -28)),
        Combed("R1c", 1.0, 0.6, 0.6, 2.4, fade=(-6, -26)),
        Combed("L1a", 0.9, 0.6, EYE, 2.0, fade=(-6, -26)),
        Combed("T1", 1.2, 0.2, 0.2, 0.4),
        Combed("RT", 0.3, 0.2, 0.2, 0.5, fade=(20, -10)),
        Combed("S", 1.2, 0.3, 0.3, 0.6),
        Combed("L1e", 1.0, 0.3, 0.3, 0.8, fade=(30, 14)),
    ]
    # millimetres under that by the way from the root: from the middle of the whorl, from the other side of the parting,
    # from the parting itself
    WHORL: Final[list[tuple[float, float]]] = [(0, -4.6), (0.006, -3.2), (0.014, -1.5), (0.024, -0.5), (0.036, 0)]
    CROSS: Final[list[tuple[float, float]]] = [
        (0, -12.0),
        (0.005, -7.5),
        (0.010, -3.2),
        (0.017, -1.2),
        (0.025, -0.4),
        (0.038, 0),
    ]
    LINE: Final[list[tuple[float, float]]] = [(0, -5.0), (0.004, -2.9), (0.010, -1.3), (0.020, -0.35), (0.032, 0)]
    WHIRL: Final[tuple[str, ...]] = ("FR", "FL", "A1", "A2", "B1", "B2", "C1", "C2", "R1a", "R2", "L2", "S")

    # Layer order and individual offsets are authored here. The press itself
    # only sees the measured support and local relief, not the strand identifiers.
    PRESS = groom.LayerPress(
        C0, over_form, edge=groom.EdgeRoll(slim_width=0.004, roll_mm=(2.0, 4.5), margin=0.45,
                                           root_length=0.03, ridge_rise=(0.02, 0.06), ridge_fade=(1.0, 0.75)),
        passes=4, iterations=6, probe_mm=0.2, min_slope=0.3, max_step_mm=4, ray=0.20,
        clearance_mm=0.25, release=0.018, lift_mm=1.5, kernel=(9, 4.0), edge_mm=(3.0, 5.0), edge_blur=3.5,
    )
    FINE_PRESS = groom.Filament(gap_mm=0.35, limit_mm=3, blur=2.0, cast=(0.03, 0.033),
                                 distance=0.0304, kernel=(5, 1.5), min_alignment=0.4)

    def comb(b: Build) -> None:
        """Protect the frontal silhouette by favouring the sightline on forward-facing rows."""
        omit = {("fringe", e.index) for k, e in b.named.items() if k[0] == "H" or k in ("W10", "W12", "W13")}
        lifted = {}
        for c, e, ground in groom.stack(b, COMB, base=("tight", "fringe", "braid"), omit=omit):
            ps = b.rings(e)
            ns = hull_n(ps)
            w = ss(0.28, 0.55, -ns[..., 1])[..., None]
            direction = unit(ns * (1 - w) + np.array([0, -1.0, 0]) * w)
            blend = np.ones(e.rows()) if c.fade is None else ss(c.fade[1], c.fade[0], aim(ps)[2])
            root, free = (
                (LINE, 0.004) if c.name[0] == "W" else
                (0.0, -0.03) if e.line[0, 2] < 1.68 else
                (WHORL, 0.022) if c.name in WHIRL else (CROSS, 0.022)
            )
            lifted[c.name] = PRESS.lay(
                b, c, e, ground, root=root, free=free, direction=direction, blend=blend,
                filament=FINE_PRESS if c.name in ("L1e", "RT", "S") else None,
            )
        say("HAIR combed, still lifted at the last look (mm):", {k: v for k, v in lifted.items() if v > 0.3})

    def onto(b: Build, name: str, lift: Table, z0: float, z1: float, edge: Edge | None = None) -> None:
        """the upper part of a lock of the front lies on the ball with its whole width: fully above z1, not at all below
        z0. lift: metres over the ball by the way from its root (table); edge(t,x): extra lift, x -1..1 across"""
        e = b.named[name]
        n, m = e.rows()
        q = b.points(e)[:n * m].reshape(n, m, 3)
        weight = ss(z0, z1, q[:, m // 4, 2])
        down = e.share[:n] * e.length
        groom.conform(b, e, ball, weight, along(down, lift), 0.0009, edge, from_guide=False, flatten=0.55)
        b.bags[e.bag].ink[e.index][:n * m] *= np.repeat(ss(0.014, 0.030, down), m)

    PARTING = groom.Parting(axis=0.0, depth=0.0030, width=0.0070, softness=0.002, runout=(0.066, 0.040))

    def level(b: Build, step: float = 1.25, m: int = 80) -> None:
        """the outside of the hair is brought to the ball: looked at from all sides, every broad hollow and every bump of
        the common surface is taken out, all locks of a place move together. The steps between the locks (narrower than 5
        mm) stay.
        Two groups: the big panels lie on the ball itself (beside the parting in its furrow), the roots of the fringe a
        little below, under the border of the front panels. The last passes only fill pits in the furrow"""
        big = {
            (e.bag, e.index)
            for k, e in b.named.items()
            if k[0] == "W"
            or k in ("R1c", "R1d", "L1a", "L1c", "L1d", "tT0", "tT1")
            or (k[:6] == "hair_b" and k[7:] in "12356")
        }
        low = {
            (e.bag, e.index)
            for k, e in b.named.items()
            if k in ("FR", "FL", "A1", "A2", "B1", "C2", "C1", "B2", "R2", "L2", "R1a", "S") or k[0] == "H"
        }
        # All major sheets see the same measured surface before each relaxation.
        grid = groom.PolarGrid(C0, reach, step=step, count=m, distance=0.20)
        th, a, h, qs = grid.angle, grid.azimuth, grid.elevation, grid.points
        turns = [-180, -120, -90, -75, -60, -42, -30, 30, 45, 75, 90, 110, 180]
        zone = ss(
            a=np.interp(a, turns, [4, 4, 5, 5, 4, 8, 48, 48, 44, 44, 26, 4, 4]),
            b=np.interp(a, turns, [22, 24, 38, 42, 26, 30, 56, 56, 54, 54, 44, 22, 22]),
            x=h,
        ) * (th < m * step)
        front = ss(27, 50, h) * ss(54, 38, np.abs(a))
        pit = np.exp(-(((qs[..., 0] - PARTING.axis) / 0.013) ** 2))
        pit = pit * ss(-0.056, -0.048, qs[..., 1]) * ss(0.066, 0.050, qs[..., 1]) * zone
        panels = PARTING.recess(qs[..., 0], qs[..., 1]) + bed(a, h)
        fringe = -0.0005 - 0.0009 * ss(43, 55, h)
        broad = ((big, zone, panels), (low, front, fringe))
        seam = ((big, pit, panels),)
        for sigma, groups, mask in ((2.2, broad, (zone > 0) | (front > 0)), (1.1, seam, pit > 0.02)):
            for _ in range(3):
                grid.relax(b, ("back", "tight", "fringe", "braid"), aim, groups=groups,
                           sample=mask, sigma=sigma, clamp=0.006, coverage=0.12)

    def sew(b: Build, name: str, side: int, z0: float, z1: float, gap: float, most: float) -> None:
        """Bring just the outer rim down to the support; preserve the opposite border."""
        e = b.named[name]
        q = b.rings(e)
        x = e.sec.x
        tree = groom.surface(b, ("fringe", "tight"), skip={(e.bag, e.index)})
        w = ss(0.05, 1.0, side * np.clip(x, -1, 1))
        rail = q[:, int(np.argmax(side * x))]
        out = unit(rail - C0)
        start = -0.0002
        h = groom.depths(tree, rail + out * start, out, 0.02 + start)
        g = np.where(np.isfinite(h), np.clip(h - gap, 0, most), 0.0)
        fade = ss(z0, z0 + 0.012, rail[:, 2]) * ss(z1, z1 - 0.012, rail[:, 2])
        q -= unit(q - C0) * (groom.tent(g * fade, 4)[:, None] * w[None])[..., None]

    def hug(b: Build, names: tuple[str, ...], lift: float, z0: float, z1: float, past: tuple[str, ...] = ()) -> None:
        """The wisps follow the sheets but do not support one another."""
        omit = {("fringe", b.named[k].index) for k in (*names, *past)}
        tree = groom.surface(b, ("back", "tight", "fringe"), skip=omit)
        for name in names:
            groom.seat_rings(b.rings(b.named[name]), tree, C0, cast=(0.05, 0.09), gap=lift,
                             heights=(z0, z1), smooth=3)

    def tuck(
        b: Build, names: Sequence[str], over: tuple[str, ...], gap: float = 0.0009, low: int = 8, high: int = 120
    ) -> None:
        top = {(b.named[k].bag, b.named[k].index) for k in over}
        tree = groom.surface(b, {b.named[k].bag for k in over}, keep=top)
        for name in names:
            groom.limit_layers(b.rings(b.named[name]), tree, C0, aim, gap=gap, reach=0.20,
                               angles=(low, high), feather=(4, 6), window=(3, 3), blur=(1.6, 1.0))

    def fringe_up(b: Build, names: tuple[str, ...], rise: Table, side: float = 1.0) -> None:
        """the roots of the fringe come up to the ball: rise = millimetres by the height angle over the middle of the
        head. Below 26 degrees, where its points hang over the forehead, nothing moves"""
        for k in names:
            vs = b.points(b.named[k])
            r, a, h = aim(vs)
            d = along(h, rise) * (1 - side * ss(38.0, 62.0, np.abs(a)) * ss(56.0, 44.0, h))
            vs += (vs - C0) / r[:, None] * d[:, None] * 0.001

    # width of the ink line round the locks of a bag; the bags that are missing here have none
    INKED: Final[dict[str, float]] = {
        "back": 0.0019,
        "mid": 0.0015,
        "inner": 0.0013,
        "front": 0.0019,
        "fringe": 0.0021,
        "wisp": 0.0014,
        "tight": 0.0013,
        "braid": 0.0012,
    }

    def build(ctx: Ctx) -> None:
        b = Build(ctx)
        mat = hairlook.material("HAIR")
        _ = hairlook.ink(INK)
        crown = back(b)
        front(b)
        fringe_strands(b)
        swept(b)
        flyaways(b)
        from common.design import current
        if not current()["foundation"]:
            ornament(b)
        hairline(b)  # the groups, each lock as it is drawn
        # then everything comes together on one round head: first the common surface, then which lock lies over which,
        # last the shell under all of it and the parting
        puff(b)
        settle(b)
        level(b)
        onto(b, "W0", [(0, -0.0115), (0.012, -0.0040), (0.022, -0.0010), (0.036, -0.0002), (1, 0.0001)], 1.625, 1.650)
        upper = b.rings(b.named["W0"])
        groom.seat_rings(upper, groom.surface(b, ("back",)), C0, cast=(0.03, 0.04), gap=0.0010,
                         heights=(1.592, 1.700), smooth=3, outer_column=upper.shape[1] // 4, fade=0.015, peak=5)
        for sd in "LR":
            # on the crown the front panel lies over the one behind it from the parting down
            for p, q in ("65", "53", "32", "21"):
                tuck(b, (f"hair_b{sd}{q}",), (f"hair_b{sd}{p}",), 0.0003, 18)
        tuck(b, ("tT0",), ("hair_bL6",), 0.0002, 32)
        comb(b)
        tuck(b, [k for k in b.named if k[0] == "H"], ("R1c", "L1a", "L1c", "R1a", "R2", "L2"))
        # thin strands lie on what is below them
        hug(b, ("W12",), -0.0004, 1.575, 1.590, ("W11", "W13"))
        hug(b, ("W13",), -0.0001, 1.575, 1.590, ("W11", "W12"))
        hug(b, ("W3", "W4"), -0.0002, 1.530, 1.545)
        # before the flower: no dark gap between the crown and the strand that runs under the petals
        sew(b, "hair_bL6", 1, 1.652, 1.704, 0.0005, 0.0045)
        layers(b, crown)
        rims(b, hairskin.one(b))
        chart, cap = shell(b)
        hairroots(b, chart, cap)
        parting(b)
        b.renorm()
        # strands thinner than the rim light is wide must not glow like wires
        fine = hairlook.material("HAIR_F", rim=0.45, fine=True)
        for k, bs in b.bags.items():
            bs.flush(ctx, "hair_" + k, fine if k == "fly_f" else mat, INKED.get(k, 0.0))
            if k == "back":  # behind her left shoulder the outer sheet bends sharply
                uncross(mesh(ctx.objs[-1]), (0.160, 0.095, 1.250), (0.205, 0.130, 1.305))

    def parting(b: Build) -> None:
        """a drawn line in the valley where the panels of both sides meet, from the arched loops to the back of the crown"""
        t = groom.surface(b, ("back", "tight", "front", "fringe"), above=1.67)
        line, fs = PARTING.strip(
            t, height=1.76, xs=np.linspace(-0.0045, 0.0045, 13), ys=np.linspace(-0.043, 0.078, 60),
            penalty=0.12, limit=0.0022, smooth=(15, 5.5), half_width=0.00062,
            taper=((0, 0.2), (0.08, 1), (0.45, 0.9), (0.80, 0.4), (1, 0)),
            ripple=(0.20, 0.31, 1), lift=0.0001, relief=0.0003,
        )
        _ = b.ctx.mesh(
            name="hair_parting",
            v=line,
            fs=fs,
            mats=toon.toon("HAIR_INK", "#6E2A18", "#4E1A16", cast=0.0, rim=0.0),
            weights="head",
            outline=0,
            normals="keep",
        )

    def fringe_strands(b: Build) -> None:
        """the hair-thin ones: the long strand that crosses the fringe, the small tip at the bridge of the nose, the
        strand that falls over the corner of the right eye, a loose one beside the left ear"""
        blade(b, "S", "hair_fC", sec="hairline", tw_root=0.30, fine=0.0010, pale=0.024)
        blade(b, "T1", "hair_fC", sec="hairline", tw_root=0.10)
        blade(
            b=b,
            name="RT",
            chain="hair_fR",
            sec="hairline",
            tw_root=0.10,
            edges=[Border(-1, 1.584, 1.632, 1.6225)],
            meet=(-1, 1.6225, 0.0016),
        )
        blade(b, "L1e", "hair_cL", sec="hairline", tw_root=0.10, rigid=(1.625, 1.665))

    def ear(ps: F64) -> F64:
        """her left side: the locks behind the ear stay close to the neck above the shoulder so that ear, ribbons and
        tassel are free"""
        f = (ss(1.36, 1.48, ps[:, 2]) * ss(0.062, 0.098, np.abs(ps[:, 0])))[:, None]
        return f * np.array([-0.012, 0.014, 0])

    def spot(q: Point | Sequence[Point], s: int) -> F64:
        """places (x, z, d) of the tables in space, on her left (s = 1) or right (s = -1) side"""
        x, z, d = np.moveaxis(np.asarray(q, float), -1, 0)
        down: F64 = -z
        y0, x0, p = (np.interp(down, -OVAL[:, 0], OVAL[:, i]) for i in (1, 2, 3))
        y = y0 * np.clip(1 - np.clip(x / x0, 0, 1) ** p, 0.04, 1) ** (1 / p)
        r = np.hypot(x, y)
        return np.stack([s * x * (1 + d / r), y * (1 + d / r), z], -1)

    from common import hairfan as flow

    def hook(at: Point, s: int, curl: Curl, fy: float = 1.0) -> F64:
        """Sample the local slope before reflecting the curl across the parting."""
        x, z, d = at
        scale = [1, fy, 1]
        transverse = (spot((x - 0.01, z, d), 1) - spot((x + 0.01, z, d), 1)) * scale
        return flow.curl_path(spot(at, s) * scale, transverse, s, *curl, steps=199, count=8)

    def main_guide(q: Body, top: F64, s: int, fy: float) -> F64:
        tip = q.ends[q.lead]
        while isinstance(tip, Group):
            tip = tip.ends[tip.lead]
        return np.concatenate([top, spot(q.low, s) * [1, fy, 1], hook(tip.at, s, tip.curl, fy)])

    # how the width of an end runs from the fork to its point: full until the bottom of the curl
    FAT: Final[Table] = [(0, 1), (0.25, 1.04), (0.55, 1.0), (0.72, 0.80), (0.85, 0.50), (0.94, 0.23), (1, 0)]
    # and the ends beside the waist, seen from behind: drawn out over half their length, like a brush stroke
    LONG: Final[Table] = [(0, 1), (0.25, 1.0), (0.45, 0.84), (0.62, 0.60), (0.77, 0.36), (0.90, 0.15), (1, 0)]

    def branches(
        source: Body | Group, fan: flow.Fan, s: int, width: float, fy: float, cut: float = 0.0,
    ) -> Fork:
        """The main guide continues through a group along its leading child, before lane reversal."""
        leans = (0.4, -0.4, 0.3, -0.3) if isinstance(source, Group) else [c.lean for c in source.crests]
        children: list[Branch] = []
        for q, (_, radius), lean in zip(source.ends, fan.lanes, leans):
            w = width * radius
            if isinstance(q, Group):
                lanes = flow.Fan.weighted([end.share for end in q.ends])
                fork = branches(q, lanes, s, w, fy)
                guide = fork.to[q.lead if s > 0 else -1 - q.lead].path
                ridges = [
                    Ridge(s * m, [(0, 0.10 * w * r), (0.35, 0.34 * w * r), (1, 0.34 * w * r)], (1.05 * r, 1.05 * r))
                    for m, r in lanes.lanes
                ]
                children.append(Branch(path=guide, w=[(0, 1), (1, 1)], bow=0.10, ridges=ridges, fork=fork))
            else:
                forward = sum(q.curl.a) / 2 > 80
                ridge = Ridge(
                    x=[(0, 0.3 * lean * s), (0.6, 0.35 * s), (1, 0)],
                    h=[(0, 0.06 * w), (0.4, 0.16 * w), (1, 0.10 * w)],
                    r=(1 + 0.4 * s, 1 - 0.4 * s),
                )
                children.append(Branch(
                    path=hook(q.at, s, q.curl, fy), w=LONG if q.long else FAT, bow=0.24, ridges=[ridge],
                    facing=partial(body_n, ax=2.6) if forward else None, hold=0.8 if forward else 0.6,
                ))
        return fan.fork(children, s, t=cut, z=source.z if isinstance(source, Group) else None)

    class Layer(NamedTuple):
        """Shared binding and tessellation of one depth layer, in build order."""

        bag: str
        swing: Swing
        nodes: int
        start: float
        rigid: Span
        tone: Table
        under: float
        columns: int
        rows: int

    class Crown(NamedTuple):
        form: groom.GuideCurtain
        lift: Table
        swell: float
        edge: Edge

        def laid(self, b: Build, ridges: Sequence[Ridge], length: float) -> Callable[[Lock], None]:
            def edge(t: F64, x: F64) -> F64:
                peak = relief(ridges, t, np.linspace(-1, 1, 41)[None]).max(1, keepdims=True)
                return relief(ridges, t, x) - 0.6 * peak + self.edge(t * length, x)

            def lift(t: F64) -> F64:
                return along(t * length, self.lift) + self.swell * ss(0.18, 0.27, t * length)

            return lambda e: wrap(b, e, 1.270, 1.345, lift=lift, edge=edge, form=self.form, deep=0.0020)

    def tress(
        b: Build, name: str, q: Body, top: F64, s: int, layer: Layer, facing: Facing | None = None,
        *, root: Table = (), twist: Table = (), crown: Crown | None = None,
    ) -> Sheet:
        """Join the parting stations (root distances) to the lower fan (absolute heights)."""
        ps = main_guide(q, top, s, q.fy)
        b.trace(name, ps, body_n, layer.rigid)
        guide = b.paths[name]
        to = flow.Descent(guide.line, guide.length, spacing=1e-3)
        suspension = groom.Suspension("hair_" + layer.bag, layer.swing, layer.rigid, layer.start, "descent", 0.09)
        suspension.hang(b, name, ps, layer.nodes, line=guide.line)
        fan = flow.Fan.weighted([end.share for end in q.ends])
        cut = to(q.z)
        w = to.width(root, q.w, tip=0.004)
        v = float(np.interp(cut, [a for a, _ in w], [c for _, c in w]))
        ridges: list[Ridge] = []
        for (m, r), c in zip(fan.lanes, q.crests):
            high, lean = c.low * c.high, s * c.lean
            x = [(z, s * offset) for z, offset in zip(CREST, c.x)]
            h = [
                (1.70, 0.0), (1.66, 0.0011 * high), (1.55, 0.0015 * high),
                (1.42, 0.0024 * (c.low + high) / 2), (1.30, 0.0036 * c.low),
            ]
            ridges.append(Ridge(
                x=to.until(x, cut, s * m + 0.3 * lean * r, reserve=0.03),
                h=to.until(h, cut, 0.30 * v * r, reserve=0.03),
                r=(1.05 * r * (1 + 0.45 * lean), 1.05 * r * (1 - 0.45 * lean)),
            ))
        return sheet(
            b=b, bag=layer.bag, name=name, p=ps, w=w, rigid=layer.rigid, nt=layer.columns, n=layer.rows,
            fork=branches(q, fan, s, v, q.fy, cut), ridges=ridges,
            bow=[(0, 0), (to(1.35), 0.0010), (cut, 0.0035), (1, 0.0035)],
            k=[(0, 9), (to(1.45), 8.5), (to(1.32), 5.5), (cut, 3.0), (1, 3.0)],
            twist=to.by_height(twist) or 0.0, tone=to.by_height(layer.tone) or 0.0,
            h=0.028, under=layer.under, valley=0.15, facing=facing,
            offm=crown.lift if crown else None, shape=crown.laid(b, ridges, to.length) if crown else None,
        )

    def press(b: Build, bodies: Sequence[Sheet]) -> None:
        """the bodies in the order from the uppermost to the lowest: each one is pressed in wherever it would come through
        those over it (1.2 mm below their underside), softly and with both its sides. So every border that one sees is the
        border of a body and never the line where two of them cut each other. Nothing moves above 1.46 m; what lies deep
        inside is left alone"""
        vs: list[F64] = []
        over: Faces = []
        n0 = 0
        gap = 0.0012
        for e in bodies:
            v = b.points(e.lock)
            fs = [tuple(i - e.base for i in f) for f in b.bags[e.lock.bag].faces[slice(*e.faces)]]
            if vs:
                tree = BVHTree.FromPolygons(np.concatenate(vs).tolist(), over)
                o = unit(np.stack([0.7 * v[:, 0], np.maximum(v[:, 1], 0.02), 0 * v[:, 2]], 1))
                q = np.zeros(len(v))
                deep = 0.015 + 0.025 * ss(1.10, 1.19, v[:, 2])  # up there the curls of the others are far away
                for i in np.where((e.pair == np.arange(len(v))) & (v[:, 2] < 1.46))[0]:
                    a = float(deep[i])
                    if (h := strike(tree, v[i] - o[i] * a, o[i], a + gap)) is not None:
                        q[i] = a + gap - h
                v -= o * (flow.spread(q, fs, e.pair, passes=36) * ss(1.46, 1.40, v[:, 2]))[:, None]
            vs.append(v)
            over += [tuple(i + n0 for i in f) for f in fs]
            n0 += len(v)

    def bent(path: Sequence[Point], s: int, close: float = 0.145) -> F64:
        """an upper path on its side of her: behind her right ear and at the nape the hair stays closer to the neck"""
        ps = np.array(path, float)
        if s < 0:
            f = ss(1.34, 1.50, ps[:, 2])
            ps[:, 0] *= 1 - close * f * ss(0.160, 0.08, ps[:, 1])
            ps[:, 1] -= 0.008 * f * ss(0.07, 0.12, ps[:, 1])
        ps[:, 0] *= s
        return ps

    @final
    @dataclass(frozen=True, slots=True)
    class Panel:
        """the upper part of a big lock that runs from the parting over the crown to the hip"""

        top: F64  # its path down to the shoulders
        lift: float  # height over the form
        root: float  # half width at the parting
        width: float
        tilt: float  # how strongly it is tilted: its rear border lies on the panel behind it
        dip: float

    def outer(s: int) -> dict[str, Panel]:
        """the big locks of one side by their numbers"""
        r = s < 0
        # name, root on the parting, azimuth, via, start before the root, height over the form, half width at the root
        # and of the panel, tilt, dip, upper path. No two of the same width
        rows = (
            [
                ("1", 0.056, 7, None, 0.022, 0.0010, 0.009, 0.0300, 1.0, 0.0024, B1),
                ("2", 0.050, 25, None, 0.024, 0.0010, 0.011, 0.0250, 1.0, 0.0012, B2),
                ("3", 0.034, 42, None, 0.022, 0.0012, 0.012, 0.0330, 1.0, 0.0018, B3),
                ("5", 0.016, 57, None, 0.018, 0.0014, 0.011, 0.0240, 1.0, 0.0030, B5),
                ("6", 0.002, 69, None, 0.010, 0.0016, 0.010, 0.0270, 1.0, 0.0074, F3),
            ]
            if r
            else [
                ("1", 0.056, 9, None, 0.022, -0.0014, 0.009, 0.0285, 0.2, 0.0, B1),
                ("2", 0.052, 24, None, 0.026, 0.0006, 0.011, 0.0330, 1.0, 0.0010, B2),
                ("3", 0.034, 38, (0.040, 0.068, 1.70), 0.026, 0.0010, 0.0125, 0.0230, 1.0, 0.0016, B3),
                ("5", 0.010, 49.5, (0.060, 0.052, 1.690), 0.024, 0.0018, 0.0150, 0.0270, 1.0, 0.0026, B5),
                ("6", -0.016, 62, (0.067, 0.030, 1.684), 0.015, 0.0012, 0.0155, 0.0205, 1.0, 0.0036, F3),
            ]
        )
        panels: dict[str, Panel] = {}
        for k, ry, a, via, sw, lift, rw, w, tilt, dip, lower in rows:
            low = bent(lower, s, 0.080 if k == "6" else 0.120 if k == "5" else 0.145)
            low = low if r or k not in "56" else low + ear(low) * 0.75
            h_ = crown(ry, a, s, via, sweep=sw)
            top = np.concatenate([np.where((h_[:, 2] < 1.70)[:, None], dome(h_), h_), low])
            panels[k] = Panel(top, lift, rw, w, tilt, dip)
        return panels

    def fan_n(ps: F64) -> F64:
        """the fan beside the arms turns until it shows its broad side to front and back"""
        n = body_n(ps)
        return unit(n - np.array([1.0, 0, 0]) * (n[:, :1] * 0.62 * ss(1.33, 1.02, ps[:, 2])[:, None]))

    # in this order they lie over each other on each side
    ORDER: Final[tuple[str, ...]] = ("b6", "b5", "b3", "b2", "b1", "b7", "b4", "m3", "m1", "m2", "i2", "i1")

    def back(b: Build) -> dict[str, Sheet]:
        """the long hair behind her -> the bodies that begin on the crown"""
        sides = {"L": 1, "R": -1}
        panels = {sd: outer(s) for sd, s in sides.items()}
        # The common form is built at unit depth; each actual sheet then applies its own depth.
        form = Curtain([
            main_guide(TRESS[sd + k], p.top, s, 1.0)
            for sd, s in sides.items() for k, p in panels[sd].items()
        ])
        bodies: dict[str, Sheet] = {}
        for sd, s in sides.items():
            # crown panels that run on as the big outer locks: thin bands that lie on the form of the head, the front one
            # always over the one behind it. Down from the shoulders they gain body, pass over each other and come apart
            for k, p in panels[sd].items():
                bodies[f"hair_b{sd}{k}"] = crown_panel(b, form, p, s, k)
            bodies.update(underlayers(b, form, sd, s))
            between(b, f"hair_i{sd}1", f"hair_i{sd}2", end=0.98, w=0.026, seed=200 + (50 if s < 0 else 0),
                    lift=-0.004, h=0.25, tone=[(0, 0.90), (0.3, 0.78), (1, 0.66)])
        # a few slim free strands: some run across the bodies, some swing out in loops beside and behind them. They come out
        # from under a body and hang on its chain
        for q in FREE:
            s = 1 if q.chain[6] == "L" else -1
            w = q.w
            _ = b.lock(
                bag="wisp",
                p=np.concatenate([spot(q.way, s), hook(q.at, s, q.curl)]),
                w=[(0, w * 0.2), (0.12, w * 0.6), (0.35, w), (0.62, w), (0.80, w * 0.72), (0.92, w * 0.32), (1, 0)],
                h=0.50,
                sec="both",
                n=64,
                style=Style(chains=q.chain, steady=True, tw_root=0.10, under=0.1, wob=0.05),
            )
        between(b, "hair_iL1", "hair_iR1", end=0.34, w=0.030, seed=260,
                lift=-0.002, h=0.16, tone=[(0, 0.92), (0.3, 0.80), (1, 0.68)])
        for sd in sides:
            press(b, [bodies[f"hair_{k[0]}{sd}{k[1]}"] for k in ORDER])
        return {f"hair_b{sd}{k}": bodies[f"hair_b{sd}{k}"] for sd in sides for k in panels[sd]}

    def between(b: Build, one: str, two: str, end: float, w: float, seed: int, lift: float, h: float, tone: Table) -> None:
        """a dark lock in the middle between two bodies of the inner layer, skinned to both, so that the hair stays closed
        when it streams. end: how far it reaches, as a share of their length"""
        rng = np.random.default_rng(5000 + seed)
        q = np.linspace(0.0, end, 15)
        g = np.linspace(0, 1, 15)
        x, _t1, s1, n1 = b.at(one, q)
        y, _t2, _s2, n2 = b.at(two, q)
        ph = rng.random(2) * 6.28
        p = (
            x * 0.5
            + y * 0.5
            + unit(n1 * 0.5 + n2 * 0.5) * (lift + 0.0040 * np.sin(ph[0] + g * 6) * g)[:, None]
            + s1 * (0.0040 * np.sin(ph[1] + g * 7) * g)[:, None]
        )
        rigid = b.paths[one].rigid
        _ = b.lock(
            bag="inner",
            p=p,
            w=w,
            h=h,
            sec="mid",
            n=int(30 + 50 * end),
            style=Style(
                chains=[(one, 0.5), (two, 0.5)],
                rigid=rigid if rigid and p[0, 2] > rigid[0] else None,
                tone=tone,
                under=0.05,
                twist=[(0, 0), (1, rng.normal(0, 0.5))],
                tw_root=0.36,
                root=0.8,
                span=(0.0, end),
                melt=(0.055, 0.055),
                wob=0.10,
            ),
        )

    def crown_panel(b: Build, form: groom.GuideCurtain, q: Panel, s: int, k: str) -> Sheet:
        sd = "R" if s < 0 else "L"
        fan = k == "6"
        lift, w = q.lift, q.width

        def edge(m: F64, x: F64) -> F64:
            behind = [0, 0.0002, 0.0004, 0.0005, 0.0007, 0.0028, 0.0044]
            return q.tilt * 0.5 * (1 - s * x) * np.interp(m, [0, 0.016, 0.04, 0.072, 0.112, 0.19, 0.27], behind) - q.dip * (
                0.5 * (1 + s * x)
            ) ** np.interp(m, [0.104, 0.208], [4.0, 1.3]) * np.interp(
                m, [0, 0.024, 0.064, 0.20, 0.28], [0, 0.3, 1.0, 1.0, 0.30 if fan else 1.0]
            )

        start = {"1": 1.580, "2": 1.566, "3": 1.588, "5": 1.560, "6": 1.574}[k]
        layer = Layer("back", FAN if fan else SOFT, 12, start, (1.49, 1.590), (),
                      0.10 if fan else 0.5, 29 if k in "36" and s < 0 else 25, 112)
        root = [(0, q.root), (0.03, q.root + (w - q.root) * 0.45), (0.09, w * 0.97), (0.15, w)]
        twist = [(z, -s * a * q.tilt) for z, a in ((1.70, 0), (1.55, 0), (1.42, 0.08), (1.30, 0.14), (1.12, 0.10))]
        rise = [
            (0, -0.010), (0.010, -0.0032), (0.020, lift * 0.5 + 0.0008), (0.036, lift + 0.0021),
            (0.070, lift + 0.0019), (0.120, lift - 0.0007 * (not fan)), (0.24, lift - 0.0002 * (not fan)),
            (0.40, lift * 0.8), (0.64, 0),
        ]
        cap = Crown(form, rise, (0.0028 if s < 0 else 0.0016) * fan, edge)
        facing = fan_n if fan else partial(body_n, ax=1.5) if k == "5" else None
        return tress(b, f"hair_b{sd}{k}", TRESS[sd + k], q.top, s, layer, facing, root=root, twist=twist, crown=cap)

    def underlayers(b: Build, form: groom.GuideCurtain, sd: str, s: int) -> dict[str, Sheet]:
        """Interleaved, middle and inner panels. Build order is independent of contact order."""
        made: dict[str, Sheet] = {}
        right = s < 0

        def hang(
            key: str, upper: Sequence[Point], depth: float, layer: Layer, *,
            start: Sequence[Point | F64] = (), facing: Facing | None = None, ear_scale: float = 1.0,
        ) -> None:
            name = f"hair_{key[0]}{sd}{key[1]}"
            guide = bent(upper, s)
            if not right:
                guide = guide + ear(guide) * ear_scale
            if start:
                guide = np.concatenate([np.asarray(start), guide])
            body = TRESS[("" if key[0] == "b" else key[0]) + sd + key[1]]
            made[name] = tress(b, name, body, form.under(guide, depth), s, layer, facing)

        shadow = Layer("back", SOFT, 11, 1.555, (1.49, 1.56),
                       [(1.56, 0.35), (1.3, 0.22), (1.1, 0.10)], 0.5, 17, 80)
        light = [(1.56, 0.62), (1.42, 0.50), (1.28, 0.12), (1.1, 0.0)]
        hang("b4", B4, 0.006, shadow, ear_scale=0.8)
        hang("b7", F2, 0.007, shadow._replace(swing=FAN, tone=light, under=0.08), facing=fan_n, ear_scale=0.8)

        middle = Layer("mid", MID, 10, 1.57, (1.50, 1.58),
                       [(1.62, 0.62), (1.35, 0.55), (1.15, 0.44), (1.0, 0.36)], 0.4, 19, 70)
        for i, (upper, a) in enumerate(zip((M1, M2, M3), (21, 42, 66) if right else (18, 34, 47)), 1):
            front = [dome(az(a, z) * [s, 1, 1], off) if right else az(a, z, off) * [s, 1, 1]
                     for z, off in ((1.64, -0.013), (1.585, -0.012))]
            hang(f"m{i}", upper, 0.0145, middle, start=front, facing=fan_n if i == 3 else None)

        inner = Layer("inner", INN, 9, 1.56, (1.50, 1.57),
                      [(1.60, 0.90), (1.45, 0.80), (1.2, 0.70), (1.0, 0.60)], 0.08, 19, 60)
        m = np.array([s, 1, 1])
        central = dome(az(28, 1.60) * m, -0.020) if right else az(26, 1.60, -0.024)
        outer_start: list[Point | F64] = (
            [dome(az(50, 1.605) * m, -0.020), (-0.0590, 0.0860, 1.565), (-0.0655, 0.0745, 1.532)]
            if right else [az(48, 1.60, -0.022), (0.0700, 0.0820, 1.555), (0.0745, 0.0690, 1.525)]
        )
        hang("i1", I1, 0.022, inner, start=[central])
        hang("i2", I2, 0.022 if right else 0.016, inner, start=outer_start)
        return made

    from common.sweep import ring_skin

    class Drawn(NamedTuple):
        rows: F64  # visible xyz, width (mm), turn (degrees), curvature (1/m)
        rail: F64  # including the hidden root for lofting only, never for the chain
        th: float
        tz: float | None

    def pointed(
        *, x: flow.Channel, y: flow.Channel, z: flow.Channel, width: Sequence[float],
        turn: flow.Channel, curvature: flow.Channel, th: float = 1.6, tz: float | None = None,
        root: tuple[float, float, float, float] | None = None, entry_turn: float | None = None,
    ) -> Drawn:
        rows = flow.stations(x, y, z, (*width, 0), turn, curvature)
        if root is None:
            return Drawn(rows, rows, th, tz)
        roll = rows[0, 4] if entry_turn is None else entry_turn
        hidden = np.array([(*root, roll, rows[0, 5])])
        return Drawn(rows, np.concatenate([hidden, rows]), th, tz)

    @final
    class Border(NamedTuple):
        """a border that lies on the skin gets a drawn line of its own (rims): there the skin swallows the ink hull"""

        side: int
        z0: float  # heights in metres between which the hull gives way to it
        z1: float
        top: float  # height of the point where the borders of two locks meet
        swell: float = 0.0005  # how much the line swells there

    def blade_field(ps: F64) -> F64:
        """outward direction from which the turn of a lock is counted (millimetres)"""
        n = unit((ps - np.array([0, 12.0, 1600.0])) / np.array([106.0, 115.0, 120.5]) ** 2)
        z = (0.25 + 0.75 * ss(1590, 1640, ps[:, 2]))[:, None]
        return unit(n * np.concatenate([np.ones((len(ps), 2)), z], 1))

    # their rings lie closer together
    FINE: Final[tuple[str, ...]] = ("A2", "C1", "C2", "B1", "B2", "L1a", "L1b", "L1c", "L2")

    def blade(
        b: Build,
        name: str,
        chain: str,
        sec: str = "blade",
        rigid: Span | None = None,
        lk: float = 0.47,
        edges: Sequence[Border] = (),
        meet: tuple[int, float, float] | None = None,
        fine: float | None = None,
        pale: float = 0.0,
        tone: Profile = 0.0,
        under: float = 0.45,
        line: float = 1.0,
        tw_root: float = 0.05,
    ) -> None:
        """one lock of the front from its rows in FRONT; thin like cut paper. meet: above the point of a forehead window
        the two borders come together (which side, height of the point, metres); fine: where the lock is narrower than
        this (half width, metres) its ink line grows thin with it; pale: the shader pales the last 38 mm before a tip, by
        so much later here (metres)"""
        e = FRONT[name]
        rail = flow.interpolate(e.rail, blade_field, exponent=0.62, count=160, units=1000)
        if meet:
            sg, za, am = meet
            z = rail.line[:, 2]
            g = am * ss(za - 0.001, za + 0.009, z) * (1 - ss(za + 0.013, za + 0.028, z))
            rail = rail.shifted(sg, g, translation=1.0 if sec == "hairline" else 0.5)
        i = flow.sample_indices(len(rail.line), 4)
        h = flow.thickness_ratio(rail.width, e.th / 1000, 0.85, 1e-4, 0.5 if sec == "blade" else 0.8)

        def sampled(values: F64) -> list[Span]:
            return [(float(rail.share[j]), float(values[j])) for j in i]

        style = Style(
            chains=chain, rigid=rigid, tone=tone, under=under, line=line, facing=rail.facing,
            hold=2.857, k=sampled(rail.curvature), tw_root=tw_root, tw_tip=0.05, melt=(0.0, 0.0), bend=0.06,
        )
        step = 0.0018 if name in FINE else 0.0026
        rings = int(np.clip(plen(rail.line[::8]) / step, 24, 110))
        r = b.lock("fringe", rail.line[i], sampled(rail.width), h=sampled(h), sec=sec, n=rings, style=style)
        b.named[name] = r
        bs = b.bags["fringe"]
        vs, hair = bs.points[-1], bs.hair[-1]
        hair[:, 1] = lk + 0.004 * len(bs.hair) % 0.06
        bs.melt[-1] -= 0.35
        if fine:
            q = r.width[:-1]
            bs.ink[-1] *= np.r_[np.repeat(np.clip(q / fine, 0.15, 1), (len(bs.ink[-1]) - 1) // len(q)), 0.0]
        hair[:, 2] += pale
        if e.tz is not None:
            hair[:, 2] = np.clip((vs[:, 2] - e.tz / 1000) / 0.92, 0.0, 0.3)
        for sg, z0, z1, za, am in edges:
            bs.ink[-1] = bs.ink[-1] * (
                1 - ss(z0 - 0.006, z0 + 0.004, vs[:, 2]) * (1 - ss(z1 - 0.004, z1 + 0.004, vs[:, 2]))
            )
            border, normal = rail.border(sg, minimum=1e-4)
            b.rims.append(Rim(
                lock=name, column=int(np.argmax(sg * r.sec.x[: r.sec.upper])), drawn=vs.copy(),
                line=border, share=rail.share, normal=normal, along=rail.tangent * sg,
                z0=z0, top=za, swell=am, chain=chain, rigid=rigid,
            ))

    def rims(b: Build, moved: dict[str, F64], r0: float = 0.00034) -> None:
        """the lines where the front hair ends against the forehead: a thread along the border of a lock, pointed at both
        ends; towards the point of a window it swells away from the lock, so that the two lines run together in a dark
        wedge as they are drawn. moved: the points of the locks as they lie now"""
        vs: list[F64] = []
        fs: Faces = []
        ws: dict[str, list[tuple[Ints, F64]]] = {}
        n = 0
        c = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        for e in b.rims:
            # the border has moved with its lock since the line was drawn
            lock = b.named[e.lock]
            rings, m = lock.rows()
            d: F64 = (moved[e.lock] - e.drawn)[np.arange(rings) * m + e.column]
            line = e.line + read(e.share, lock.share[:-1], d)
            za, high = e.top, line[:, 2]
            # beside the windows of the forehead it begins where the locks leave the skin
            above = -0.0012 if e.lock in ("A1", "A2", "R2", "L2") else 0.017
            i = np.where((high > e.z0 - 0.007) & (high < za + above))[0]
            if len(i) < 6:
                continue
            i = i[flow.sample_indices(len(i), 2)]
            k = len(i)
            g = np.linspace(0, 1, k)
            z: F64 = high[i]
            up: F64 = e.normal[i]
            sw = e.swell * ss(za - 0.0040, za + 0.0005, z) * (1 - ss(za + 0.002, za + 0.008, z))
            r = (r0 + sw) * np.minimum(np.minimum(g, 1 - g) / 0.16, 1) ** 0.8 + 1e-6
            out = np.cross(e.along[i], up)
            p = line[i] + up * 0.0002 + out * (sw - 0.00015)[:, None]
            v = (
                p[:, None]
                + out[:, None] * (np.cos(c)[None] * r[:, None])[..., None]
                + up[:, None] * (np.sin(c)[None] * np.minimum(r, r0)[:, None])[..., None]
            ).reshape(-1, 3)
            f, _ = ring_skin(g, len(c))
            a, b_, c_ = (v[f[len(f) // 2][q]] for q in (0, 1, 2))
            mid = v.reshape(k, 6, 3).mean(1)[len(f) // 2 // 6]
            f = f if np.cross(b_ - a, c_ - a).dot(a - mid) > 0 else [q[::-1] for q in f]
            # held by head and chain in the same shares as its lock
            hw = ss(e.rigid[0], e.rigid[1], p[:, 2]) if e.rigid else np.zeros(k)
            held = [(bn, ix, ww * (1 - hw[ix])) for bn, ix, ww in b.skin(e.chain, b.chain_u(e.chain, p))]
            if e.rigid:
                held.append(("head", np.arange(k), hw))
            for bn, ix, ww in held:
                ws.setdefault(bn, []).append(((ix[:, None] * 6 + np.arange(6)[None]).ravel() + n, np.repeat(ww, 6)))
            vs.append(v)
            fs += [tuple(q + n for q in s) for s in f]
            n += len(v)
        if not n:
            return
        tot = np.zeros(n)
        for q in ws.values():
            for i, w in q:
                np.add.at(tot, i, w)
        o = b.ctx.mesh(
            name="hair_rim",
            v=np.concatenate(vs),
            fs=fs,
            mats=toon.toon("HAIR_INK", "#6E2A18", "#4E1A16", cast=0.0, rim=0.0),
            weights=[(bn, i, w / tot[i]) for bn, i, w in joined(ws)],
            outline=0,
            normals="keep",
        )
        o.vertex_groups.new(name="_shell").add(list(range(n)), 1.0, "REPLACE")

    # Separate coordinate, width and roll tracks. All end in a point; unlisted
    # roll/curvature at a hidden root follows the first visible station.
    fringe_tip = partial(pointed, tz=1563.5)
    temple_tip = partial(pointed, th=1.2, curvature=9)
    FRONT: Final[dict[str, Drawn]] = {
        "FR": pointed(
            x=(-9.5, -17.5, -25.8, -29.2, -30.7, -31.2),
            y=(-52.0, -59, -63.1, -64.7, -65.5, -66.3),
            z=(1679, 1666, 1652, 1640.5, 1632, 1624.5),
            width=(4.2, 4.6, 3.4, 2.6, 1.4),
            turn=0,
            curvature=14,
            th=0.6, root=(-3, -44, 1689, 2.0),
        ),
        "FL": pointed(
            x=(9, 14.5, 19.4, 22.3, 24.2, 25.1),
            y=(-48.3, -58.5, -65.3, -67.7, -67.8, -68.5),
            z=(1676, 1665, 1652.5, 1642, 1634.5, 1628.5),
            width=(2.6, 3.4, 3.2, 2.4, 1.2),
            turn=0,
            curvature=14,
            th=0.6, root=(4, -42, 1686, 2.0),
        ),
        "A1": fringe_tip(
            x=(-1, -12.7, -19.8, -23.9, -24.6, -24.1, -24.7, -24.4, -22, -18.7, -11.3),
            y=(-53.8, -66.4, -71.8, -72.7, -72, -71.4, -69.1, -67.2, -66.6, -66.6, -63.6),
            z=(1687, 1670.5, 1655.8, 1641.8, 1628.3, 1615.5, 1603.6, 1592.2, 1581.1, 1570.9, 1564.2),
            width=(2, 4.8, 6.1, 6.7, 6.9, 5.4, 4.1, 2.1, 1.2, 0.3),
            turn=(-5.2, -11.4, -12.6, -13.7, -17.4, -19.3, -19.6, -20, -23.2, -32.5, -44.1),
            curvature=(20, 21.4, 22.4, 23.2, 24, 23.2, 22.6, 21.9, 21.2, 20.6, 20),
            root=(-2, -42, 1690, 1.6),
        ),
        "A2": fringe_tip(
            x=(2, 10.1, 14.8, 17.7, 19, 20, 20.9, 21.3, 21, 20.6, 20.3, 19.4, 17.9, 15.9, 13.2),
            y=(-53.7, -64.5, -69.5, -72.2, -73.8, -75.2, -75.9, -75.5, -73.5, -70.4, -68.6, -69.6, -70.4, -70.6,
               -70.4),
            z=(1687, 1674.1, 1664.2, 1654.5, 1645.1, 1636.4, 1628, 1620, 1612.6, 1606, 1599.2, 1592.5, 1586, 1579.9,
               1574),
            width=(1, 3.8, 5.5, 6.6, 7.4, 7.5, 7.3, 6.9, 5.9, 4.6, 4, 3.9, 2.7, 0.8),
            turn=(7.2, 24.9, 35.6, 44.1, 51, 52.1, 48.3, 41.8, 33.1, 21.6, 31.2, 49.9, 57.9, 55.3, 55.2),
            curvature=(20, 21.9, 22.8, 23.5, 23.9, 23.4, 22.9, 22.5, 22.1, 21.7, 21.3, 21, 20.6, 20.3, 20),
            root=(2, -42, 1690, 1.0),
        ),
        "B1": fringe_tip(
            x=(0, -9.8, -15.1, -17.2, -17.9, -18.4, -19, -18.1, -14.4, -8.9, -1.2),
            y=(-53, -67.2, -73.8, -76.2, -76.6, -75.8, -74.1, -71.9, -70.1, -68.8, -66.5),
            z=(1687, 1670.3, 1654.8, 1640.1, 1626.2, 1613.1, 1600.9, 1589.6, 1579.3, 1570.1, 1564.1),
            width=(2.1, 5.2, 6.8, 7.9, 8.4, 8.1, 7.2, 5.4, 3.1, 1.2),
            turn=(12.1, -7.1, -15.1, -17.7, -19.4, -23.3, -30.5, -41, -45.9, -45.6, -47.9),
            curvature=(14, 14.7, 15.2, 15.6, 16, 15.6, 15.3, 14.9, 14.6, 14.3, 14),
            root=(-1, -42, 1690, 1.8),
        ),
        "C2": fringe_tip(
            x=(0, -1.2, -2.7, -2.9, -1.8, -0.5, 0.1, 0.1, 2.6, 1.6),
            y=(-52.5, -67.8, -79.3, -86, -88.2, -87.6, -84.2, -78.5, -71.9, -68.3),
            z=(1687.1, 1670.2, 1655.7, 1640.7, 1625.5, 1611.2, 1598.7, 1588.3, 1579.8, 1571.2),
            width=(3, 13.6, 19.8, 21.3, 19.8, 16.4, 12.3, 8.2, 5.6),
            turn=(-6.1, -3.2, -7.6, -10.7, -13, -14.4, -13.6, -0.7, 20.6, 38.9),
            curvature=(20, 24.6, 27.8, 30.5, 30.8, 28, 25.3, 22.8, 20.4, 18),
            root=(0, -42, 1690, 2.6),
        ),
        "C1": fringe_tip(
            x=(1.5, 6.6, 10.2, 13.6, 15.8, 16.7, 16.3, 15.5, 14.5, 13.4, 10.8, 8.7, 6.2, 4.1, 5),
            y=(-53.8, -66.2, -72.8, -77.3, -80.5, -82.7, -83.7, -83.2, -81, -77.4, -74.1, -70.9, -68.9, -69.1,
               -71.2),
            z=(1687, 1673, 1662.1, 1651.6, 1641.7, 1632.1, 1622.8, 1614, 1605.8, 1598.6, 1591.9, 1585.5, 1578.9,
               1572.3, 1566.6),
            width=(1.5, 2.4, 3.2, 5.2, 6.8, 7.5, 7.8, 8.1, 8.2, 7.2, 7.4, 6.7, 5.5, 3.4),
            turn=(5.6, 25.8, 34.2, 38, 40, 41.1, 41.8, 42.3, 41.3, 41.7, 36.7, 28.7, 25.1, 18.6, 23.7),
            curvature=(20, 21.9, 22.8, 23.4, 23.9, 23.1, 22.4, 21.8, 21.1, 20.6, 20, 19.5, 19, 18.5, 18),
            root=(1.5, -42, 1690, 1.4),
        ),
        "B2": fringe_tip(
            x=(0, -11.7, -16.8, -18.8, -19, -18, -16.6, -15.2, -14.2, -13.5, -11.9, -8.7, -4.1, -0.8, 3.3, 8.6),
            y=(-54.1, -64.5, -70.5, -74.7, -78, -80.2, -81.5, -81.8, -81.2, -80.1, -78.3, -76, -74.1, -73.1, -72.2,
               -70),
            z=(1687, 1673.4, 1662.5, 1651.9, 1641.9, 1632.4, 1623.3, 1614.5, 1606.1, 1598, 1590.4, 1583.8, 1578.4,
               1572.3, 1567, 1563.4),
            width=(1.2, 2.2, 3.4, 4.5, 5.1, 5.6, 6, 6.2, 6.3, 6.4, 6.4, 6.6, 6.4, 4.2, 1.9),
            turn=(-9.8, -18.6, -25.5, -31.4, -35.6, -37.8, -37.7, -35.4, -31.4, -27.1, -19, -13.3, -8.6, -2.4, -1.9,
                  -4.4),
            curvature=(12, 12.9, 13.3, 13.7, 13.9, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14),
            root=(-1, -42, 1690, 0.6),
        ),
        "S": pointed(
            x=(-4, -9.7, -13.2, -14.8, -15.8, -16.2, -13.8, -9.7, -6.8, -4.3, -1.7, 1.1, 4.5, 7.8, 10.6),
            y=(-55.2, -63.5, -70.7, -76.3, -80.4, -83.3, -86, -87.8, -87.5, -85.6, -83.4, -81.1, -78.9, -77, -75.6),
            z=(1687, 1680.5, 1671.4, 1661.1, 1650.5, 1639.9, 1629.8, 1620, 1609.5, 1599.5, 1593, 1587, 1581.6, 1577,
               1573.2),
            width=(0.6, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.7, 0.6, 0.4, 0.2, 0.1),
            turn=(0, -1.3, -2.6, -3.9, -5.3, -6.6, -7.7, -8.4, -8.6, -8.2, -7.8, -7.3, -6.6, -5.6, -4.5),
            curvature=10,
            th=0.8,
        ),
        "T1": pointed(
            x=(-4.5, -6, -7.6, -8.9, -11, -13),
            y=(-73.5, -74.2, -74.2, -73.8, -72.4, -70.6),
            z=(1577.5, 1574, 1571.3, 1569, 1566.4, 1564.5),
            width=(0.2, 0.4, 0.5, 0.4, 0.3),
            turn=0,
            curvature=10,
            th=0.45,
        ),
        "R2": pointed(
            x=(-4.5, -21.2, -30.8, -38.3, -43.3, -47.1, -50.2, -52.8, -54.9, -56.2, -56.9, -57.2, -58.4, -59.5),
            y=(-52.5, -59, -60.5, -59.8, -58.3, -56.1, -54.1, -52.3, -49.6, -46.6, -43.6, -41.6, -39.4, -37.2),
            z=(1686.5, 1673.5, 1663.2, 1653, 1642.5, 1632.8, 1623.4, 1614.1, 1605.3, 1597.1, 1589.2, 1581.5, 1574.4,
               1568.2),
            width=(2.6, 8, 12.5, 15.8, 18.6, 20.4, 19.9, 18.1, 16.3, 14, 11.2, 8.4, 4.7),
            turn=(-51.2, -8.3, 1.9, 1.1, -1.3, 0, 2.1, 3.5, 6.4, 10.2, 14.5, 18, 22, 23),
            curvature=(6, 10, 11.8, 13.2, 13.7, 13.6, 13.4, 13.1, 12.9, 12.7, 12.5, 12.3, 12.2, 12),
            root=(-2.5, -42, 1690, 2.4),
        ),
        "R1b": pointed(
            x=(-60.3, -64.3, -64.6, -64.4, -62.1, -58.2, -54.2, -50.1, -44, -36.8),
            y=(-39.6, -36.9, -35.4, -35.9, -36.6, -37.5, -39.3, -42.5, -46.1, -51.2),
            z=(1624, 1602.9, 1587.7, 1574.9, 1563.4, 1553.1, 1543.5, 1534.8, 1528.2, 1525.2),
            width=(3.7, 5.3, 5.9, 5.8, 5.2, 3.9, 1.9, 1.1, 0.2),
            turn=(13.8, 14.2, 16.2, 17.1, 18.4, 19.4, 20.8, 22.3, 23, 23.4),
            curvature=(14, 17.9, 20.5, 22.8, 23.5, 22.3, 21.1, 20.1, 19, 18),
        ),
        "R1a": pointed(
            x=(-8, -33.6, -48.1, -56.3, -61.4, -64.5, -65.3, -64.3, -60.8, -55.8, -48.7, -39.8),
            y=(-51.5, -53.2, -51.3, -48.3, -45.4, -42, -39, -38.6, -39.7, -40.1, -43.6, -52.5),
            z=(1685, 1669.2, 1653.3, 1636.9, 1620.9, 1605.6, 1590.9, 1576.7, 1563.5, 1551.1, 1541.4, 1538.9),
            width=(3.6, 9.2, 12.7, 14.4, 15.2, 13, 11, 8.7, 5.1, 3.2, 0.9),
            turn=(-27.3, -2.9, 2.8, 0.8, -0.2, 3, 11.4, 20.6, 30.2, 29.8, 25.1, 20.9),
            curvature=(8, 12, 14.7, 17.1, 19.2, 19.8, 19.5, 19.1, 18.9, 18.6, 18.3, 18),
            root=(-3, -42, 1690, 3.0),
        ),
        "R1d": pointed(
            x=(-4, -39.4, -57.3, -65.3, -69.3, -71.6, -72.1, -70.4, -67.8, -64.3, -58.9, -50.5, -39.1),
            y=(-36, -32.6, -29.2, -26.4, -24.4, -23.3, -22.7, -22.4, -21.8, -21.5, -21.5, -24.1, -31.1),
            z=(1693, 1685.6, 1667.5, 1645.7, 1624.3, 1604.1, 1584.9, 1566.5, 1549, 1532.6, 1517.8, 1504.8, 1496.8),
            width=(4.6, 4.4, 6.3, 8.6, 9.4, 9.7, 10.5, 11.6, 12.3, 8.7, 2.8, 0.4),
            turn=(-31.6, -7.3, 4, 5.7, 1.2, -5.7, -13.2, -20.7, -23.1, -19.1, -8.3, 2, 10.4),
            curvature=(10, 10.9, 11.6, 12.5, 14.5, 16.4, 18.3, 20, 19.1, 18.3, 17.5, 16.8, 16),
            root=(7, -34.5, 1692, 4.4),
        ),
        "R1c": pointed(
            x=(-1.4, -31.7, -49.2, -59.4, -64, -68.8, -71.7, -72.3, -71.1, -67.7, -64.1, -57.1, -47.7, -36.2),
            y=(-42.5, -47.2, -43.4, -40.8, -40.4, -38.6, -36.1, -33.3, -30.4, -30.8, -31.4, -32.4, -37.3, -44.5),
            z=(1696.8, 1688.6, 1672.2, 1653.3, 1633.6, 1615.3, 1597.8, 1580.8, 1564.5, 1548.8, 1533.9, 1521.5,
               1512.4, 1508.5),
            width=(6.9, 8.7, 8.2, 7.3, 7.9, 9.8, 11.7, 12.6, 12.2, 10.7, 8.9, 6.6, 2.3),
            turn=(-9, 5, 6.6, -3.7, -8.4, -16.3, -16.4, -12.3, -7.2, 4.5, 16.8, 5.8, -9.7, -23.9),
            curvature=(10, 14.4, 17.4, 20, 20, 20, 20, 20, 19.7, 18.9, 18.1, 17.4, 16.7, 16),
            root=(8.5, -40.8, 1690, 5.6),
        ),
        "RT": pointed(
            x=(-27.6, -32, -35.7, -41.5, -45.3, -46.5, -50.7, -61.4),
            y=(-70.2, -68.9, -65.5, -61.2, -54.9, -47.5, -43.5, -42.1),
            z=(1643, 1630.2, 1617.4, 1605.5, 1593.4, 1581.2, 1569.7, 1561.9),
            width=(0.2, 0.3, 0.7, 1, 1.4, 0.8, 0.7),
            turn=(0, 6.8, 10.6, 9.6, 3.5, -6.1, -15.6, -25.1),
            curvature=8,
            th=0.6,
        ),
        "L2": pointed(
            x=(4.5, 21.6, 31.7, 39, 44, 48.7, 53, 56.3, 58.4, 58.5, 57.5),
            y=(-53.5, -60.7, -62.5, -61.6, -59, -56, -52.5, -48.5, -44.6, -42.3, -42.1),
            z=(1686.5, 1671.8, 1660.3, 1649, 1637.5, 1625.9, 1614.9, 1604.7, 1594.9, 1585.7, 1577.7),
            width=(3.8, 7.8, 15.8, 21.2, 22.9, 21.1, 19, 16, 12.4, 7.1),
            turn=(26, 1, -9.9, -9.6, -4.5, -5.3, -5.5, -8.9, -13.1, -19.6, -25.1),
            curvature=(6, 8.8, 10.8, 12.5, 14, 13.6, 13.3, 12.9, 12.6, 12.3, 12),
            root=(2.5, -42, 1690, 3.0), entry_turn=30,
        ),
        "L1d": pointed(
            x=(-2, 27.8, 45.1, 56.1, 63.0, 67.5, 70.2, 72.2, 72.8, 71.3, 68.2, 64, 59.4, 54.5),
            y=(-34, -35, -28.8, -22.4, -19.2, -20.4, -23.2, -23.2, -22.4, -22, -23.1, -25, -26.8, -28.5),
            z=(1691, 1692.4, 1682.1, 1666.2, 1649.6, 1633.4, 1618.1, 1603.2, 1588.9, 1575, 1561.9, 1549.8, 1538.5,
               1527.5),
            width=(4.8, 4.4, 6.5, 8.2, 8.7, 8.8, 9.0, 10.3, 12.2, 12.8, 11.1, 7.9, 3.9),
            turn=(29.1, 12.6, 5.5, 4.3, 5.6, 8, 9.8, 10.1, 10.4, 14.1, 19, 23.6, 27.5, 31.5),
            curvature=(8, 9.8, 10.9, 12, 12.5, 12.9, 13.4, 13.8, 14.2, 14.6, 14.9, 15.3, 15.7, 16),
            root=(-10, -33, 1692, 4.4),
        ),
        "L1b": pointed(
            x=(61.3, 65, 66.2, 65.8, 63.5, 58.9, 53.1, 48.4, 42.7, 34.6),
            y=(-39.8, -38.6, -38.1, -38.5, -39.7, -41.8, -44.9, -49.1, -53.2, -55.7),
            z=(1624, 1604, 1590, 1578, 1567.4, 1558.6, 1551.3, 1544.3, 1538.8, 1537),
            width=(3.5, 4.5, 4.8, 4.5, 3.3, 1.5, 0.9, 1.1, 0.2),
            turn=(-16, -13.7, -15.8, -19, -22.5, -25.5, -27.2, -28.1, -26.6, -23.6),
            curvature=(14, 17.9, 20.5, 22.8, 23.5, 22.3, 21.1, 20.1, 19, 18),
        ),
        "L1c": pointed(
            x=(0.9, 33.3, 51.1, 60.5, 66.2, 70.3, 72.9, 72.7, 69, 62.9, 56, 46.5, 34.6),
            y=(-38.5, -40.6, -37.4, -32.6, -29, -27.4, -28.3, -32.1, -38.4, -43.6, -45.7, -48.3, -54.6),
            z=(1696.6, 1692.7, 1676.7, 1656.8, 1637, 1618.1, 1600, 1583.2, 1568.4, 1554.3, 1540.2, 1529.1, 1526.4),
            width=(5.7, 8.3, 10.8, 12.3, 13.4, 13.8, 13.4, 11.8, 8.6, 5.6, 5.2, 1),
            turn=(16, 2.9, 1.6, 4.1, 7.1, 8.3, 6.6, -0.3, -13.5, -25.7, -26.8, -17.2, -4.3),
            curvature=(10, 15.6, 19.4, 22.2, 23.3, 24.2, 25.1, 26, 24.3, 22.7, 21.1, 19.5, 18),
            root=(-8.5, -36.5, 1692, 4.4),
        ),
        "L1a": pointed(
            x=(1.4, 28.4, 41.5, 50.8, 56.7, 60.9, 63.3, 64, 63, 59.7, 55.4, 49.8, 38.9),
            y=(-43, -48.5, -51.9, -51.6, -49.0, -47.2, -46.2, -44.7, -43.8, -44.2, -46.4, -49.4, -52.1),
            z=(1695.9, 1690.4, 1675.5, 1659.5, 1643.4, 1627.8, 1612.6, 1598, 1584.1, 1571, 1558.7, 1547.7, 1543.5),
            width=(6.2, 7.8, 10.0, 11.5, 11.2, 10.9, 10, 8.9, 7.3, 4.7, 2.2, 1.2),
            turn=(12.4, 1.6, 0.3, 3, -0.6, -2.4, -6.2, -12.9, -19.4, -23.6, -30.1, -39.4, -48.5),
            curvature=(10, 13.7, 16.3, 18.2, 19.3, 20.2, 21.1, 22, 21.1, 20.3, 19.5, 18.8, 18),
            root=(-8.5, -41, 1690, 4.8),
        ),
        "L1e": pointed(
            x=(69.3, 75.4, 78.6, 78.2, 73.1, 69.8, 62.8),
            y=(-29.8, -31.6, -33.2, -36.4, -38.7, -39.9, -36.8),
            z=(1633.5, 1620.5, 1609.3, 1589.1, 1567.5, 1547.4, 1523.7),
            width=(0.1, 0.9, 1.3, 1.4, 1.3, 0.9),
            turn=(0, 0.2, 0.4, 0.6, 0.6, 0.6, 0.4),
            curvature=10,
            th=0.8,
        ),
        "TL1": temple_tip(
            x=(73.4, 73.5, 72.5, 70.3, 67.8, 65.5, 63, 60.3, 57.7, 55),
            y=(-10.6, -10.9, -11.3, -11.7, -12.3, -13.4, -15.2, -17.6, -20.8, -24.8),
            z=(1607, 1596.8, 1588.1, 1580, 1572.4, 1565, 1558, 1551.7, 1546, 1541),
            width=(8.7, 9.1, 9.3, 9.3, 9.1, 8.5, 7.1, 5.1, 2.7),
            turn=(1.6, -0.5, -0.4, 1.5, 2.7, 4.3, 7.3, 9.5, 11.1, 12.7),
        ),
        "TL2": temple_tip(
            x=(75.1, 75.5, 74.4, 71.8, 69.1, 66.7, 63.9, 61, 58.5, 55.9),
            y=(0.2, 0.3, 0.1, -0.2, -0.9, -2, -3.6, -5.7, -7.7, -9.8),
            z=(1607, 1596.3, 1587, 1578.7, 1570.6, 1562.8, 1555.3, 1548.5, 1541.9, 1535.5),
            width=(8.3, 8.3, 8.3, 8.5, 8.6, 8.6, 7.8, 5.9, 3),
            turn=(1.5, 1.6, 1.6, 1.5, 1.4, 3.2, 6.6, 9.3, 12.1, 13.9),
        ),
        "TL3": temple_tip(
            x=(75.1, 75.4, 74.3, 72, 69.8, 67.8, 65.4, 63, 60.7),
            y=(8.8, 9.1, 9, 8.7, 8.4, 8.3, 8.4, 8.2, 7.2),
            z=(1603.5, 1594.2, 1586.1, 1578.8, 1571.7, 1564.8, 1558.2, 1552, 1546),
            width=(6.3, 6.4, 6.4, 6.3, 6.1, 5.5, 4.4, 2.3),
            turn=(5.7, 3.9, 1.4, -1.5, -3, -2.8, -1.8, 1.2, 3.1),
        ),
        "TR1": temple_tip(
            x=(-71.7, -69.8, -67.9, -65.7, -63.1, -60.5, -57.8, -54.8),
            y=(-9.8, -9.9, -9.8, -9.4, -8.4, -6.8, -5.8, -5.8),
            z=(1590, 1579.5, 1570.4, 1561.9, 1553.9, 1546.5, 1539.2, 1532),
            width=(6.4, 6.4, 6.4, 6.3, 5.6, 3.8, 1.9),
            turn=(-1.9, -1.4, -1.8, -3, -3.3, -4.7, -8, -9.6),
        ),
        "TR2": temple_tip(
            x=(-72.8, -71.1, -69.3, -67.1, -64.3, -61.4, -58.7, -55.9, -52.6),
            y=(1, 0.9, 0.9, 1, 1, 0.7, 0.1, -0.4, -1.2),
            z=(1590, 1579.8, 1571.1, 1563, 1555.3, 1548, 1541, 1534.3, 1528),
            width=(8.1, 8.1, 8.1, 7.9, 7.4, 6.4, 4.8, 2.5),
            turn=(0.1, 0.1, -0.2, -1.2, -3.6, -5.8, -7.3, -10.7, -13.3),
        ),
        "TR3": temple_tip(
            x=(-73.1, -71.5, -69.9, -68, -65.7, -63.2, -60.7, -58.2),
            y=(8.9, 8.8, 8.8, 8.9, 9, 9, 8.6, 7.4),
            z=(1590, 1580.9, 1573.1, 1565.8, 1558.9, 1552.3, 1546.1, 1540),
            width=(5.9, 6, 6, 5.7, 4.8, 3.4, 1.6),
            turn=(4, 3.5, 3.1, 2.4, 1.3, 1, -0.8, -2.2),
        ),
    }

    def front(b: Build) -> None:
        for chain, guide in (("hair_fC", "B2"), ("hair_fR", "R2"), ("hair_fL", "L2")):
            b.chain(chain, FRONT[guide].rows[:, :3] / 1000, 4, FRI, "hair_fringe")
        held = (1.625, 1.665)
        for chain, guide in (("hair_cL", "L1c"), ("hair_cR", "R1c")):
            qs = FRONT[guide].rows[:, :3] / 1000
            b.trace(chain, qs, hull_n, held)
            b.chain(chain, qs, 5, FRA, "hair_fringe", 0.30, guide=b.paths[chain].line)
        for nm in ("FR", "FL"):
            # hair behind the seams of the two forehead windows, so that nobody looks through at the scalp
            blade(b, nm, "hair_fC", tone=0.30, under=0.0, line=0.0)
        dark = [(0, 1.0), (0.06, 0.7), (0.16, 0.15), (0.26, 0)]

        # Pair each window border with its own closure. Draw the centre locks
        # between the two pairs: insertion order determines the colour variation.
        def window(name: str, chain: str, border: Border, amount: float, **style) -> None:
            meet = (border.side, border.top, amount)
            blade(b, name, chain, tone=dark, edges=[border], meet=meet, **style)

        window("A1", "hair_fC", Border(1, 1.604, 1.628, 1.6225), 0.0014)
        window("A2", "hair_fC", Border(-1, 1.600, 1.632, 1.6275), 0.0011, fine=0.0016, line=0.75)
        for nm in ("B1", "C2", "C1", "B2"):
            blade(b, nm, "hair_fC", tone=dark)
        window("R2", "hair_fR", Border(-1, 1.630, 1.632, 1.6225), 0.0007, under=-0.5)
        window("L2", "hair_fL", Border(1, 1.580, 1.634, 1.6275), 0.0009, under=-0.5)
        for nm in ("R1b", "R1a", "R1d", "R1c", "L1d", "L1b", "L1c", "L1a"):
            blade(b, nm, "hair_c" + nm[0], tone=[(0, 0.6), (0.12, 0.1), (0.2, 0)], under=-0.5, rigid=held)
        # the temples: from under the braid / the swept sheets to the front of the ear, one mass that ends in points; calm
        # above, drawn lines only where the points part
        for nm, edges in (
            ("TL3", [Border(1, 1.551, 1.6, 1.5555), Border(-1, 1.551, 1.6, 1.5735, 0.0)]),
            ("TL2", [Border(1, 1.5405, 1.6, 1.552), Border(-1, 1.5405, 1.6, 1.5555)]),
            ("TL1", [Border(-1, 1.5515, 1.6, 1.5525)]),
            ("TR3", [Border(-1, 1.545, 1.6, 1.548), Border(1, 1.545, 1.6, 1.559, 0.0)]),
            ("TR2", [Border(-1, 1.533, 1.6, 1.538), Border(1, 1.533, 1.6, 1.548)]),
            ("TR1", [Border(-1, 1.537, 1.6, 1.5435)]),
        ):
            tone = [(0, 0.7), (0.25, 0.2), (0.45, 0)]
            blade(b, nm, "hair_c" + nm[1], edges=edges, tone=tone, rigid=(1.520, 1.600), line=0.0)
        side(b)

    # outer surface of the hair that is swept over her right ear: x (to her right) over y (rows) and z (columns), solved
    # from `prof` and `cover` and moved out over our ear, whose rim reaches x .083 at y .043
    EY: Final[F64] = np.array([-0.045, -0.030, -0.010, 0.010, 0.030, 0.045, 0.060, 0.080])
    EZ: Final[F64] = np.array([1.470, 1.500, 1.525, 1.550, 1.575, 1.600, 1.630])
    EX: Final[F64] = np.array(
        [
            (0.055, 0.055, 0.057, 0.060, 0.063, 0.064, 0.063),
            (0.060, 0.060, 0.063, 0.066, 0.068, 0.069, 0.0675),
            (0.066, 0.067, 0.069, 0.071, 0.0725, 0.0735, 0.0725),
            (0.080, 0.080, 0.0805, 0.0812, 0.0808, 0.0793, 0.0785),
            (0.0920, 0.0918, 0.0918, 0.0913, 0.0898, 0.0868, 0.0850),
            (0.0978, 0.0972, 0.0965, 0.0950, 0.0930, 0.0900, 0.0872),
            (0.1010, 0.1000, 0.0988, 0.0972, 0.0948, 0.0905, 0.0862),
            (0.1010, 0.0998, 0.0985, 0.0958, 0.0922, 0.0875, 0.0808),
        ]
    )

    @cache
    def _swept_form() -> F64:
        y = np.arange(-0.080, 0.1201, 0.002)
        z = np.arange(1.440, 1.7401, 0.002)
        xs = np.stack([PchipInterpolator(EZ, r)(np.clip(z, EZ[0], EZ[-1])) for r in EX])
        xs = np.stack([PchipInterpolator(EY, xs[:, j])(np.clip(y, EY[0], EY[-1])) for j in range(len(z))], 1)
        ys, zs = np.meshgrid(y, z, indexing="ij")
        a, b = np.zeros(ys.shape), np.full(ys.shape, 0.14)
        for _ in range(30):
            m = (a + b) / 2
            i = _gd(np.stack([-m, ys, zs], -1)) < 1
            a, b = np.where(i, m, a), np.where(i, b, m)
        k = ss(1.585, 1.672, zs)
        return (xs - puff_d(np.stack([-xs, ys, zs], -1))[..., 0]) * (1 - k) + (a + 0.0024) * k

    @final
    class Station(NamedTuple):
        """one row of a swept lock: outwards to her right, back, up in metres and half width in millimetres; turn: where
        its face looks below the head form, degrees: 0 straight to her right, + to the back, - to the front, nan: like
        the hair around it"""

        x: float
        y: float
        z: float
        w: float
        turn: float = math.nan

    def ear_pt(y: float, z: float, off: float = 0.0, w: float = 0.0) -> Station:
        """a row on that surface, `off` mm above it"""

        def f(y_: float, z_: float) -> float:
            at = [[(y_ + 0.080) / 0.002], [(z_ - 1.440) / 0.002]]
            return float(map_coordinates(_swept_form(), at, order=1, mode="nearest")[0])

        e = 0.003
        n = unit(np.array([1.0, -(f(y + e, z) - f(y - e, z)) / 2 / e, -(f(y, z + e) - f(y, z - e)) / 2 / e]))
        p = np.array([f(y, z), y, z]) + n * off * 0.001
        return Station(p[0], p[1], p[2], w)

    def moved(x: float, y: float, z: float, w: float, turn: float) -> Station:
        """a row that is written down as it was measured, moved outwards like the hair around it"""
        ps = np.array([-x, y, z])
        ps = ps + puff_d(ps)
        return Station(-ps[0], ps[1], ps[2], w, turn)

    def crown_pt(x: float, y: float, off: float = 0.0, w: float = 0.0) -> Station:
        p = top_pt(-x, y, off * 0.001)
        return Station(-p[0], p[1], p[2], w)

    def right_n(ps: F64) -> F64:
        """outward direction there: on the crown that of the dome, beside the ear away from her cheek"""
        k = ss(1.600, 1.640, ps[:, 2])[:, None]
        return unit(
            dome_n(ps) * k
            + unit(np.stack([-np.ones(len(ps)), -0.42 * ss(0.045, 0.012, ps[:, 1]), np.full(len(ps), 0.05)], 1)) * (1 - k)
        )

    # the strand that stands away behind her right ear as an open loop. It is thin in every view (3 mm from the front, 6
    # mm in profile), so its face looks to the side and a little to the back; its end turns forward again and slips under
    # the long strand
    LOOP: Final[F64] = flow.stations(
        (0.0905, 0.0941, 0.0975, 0.1015, 0.1045, 0.1064, 0.1066, 0.1058, 0.1040),
        (0.0272, 0.0345, 0.0415, 0.0485, 0.0548, 0.0578, 0.0564, 0.0528, 0.0470),
        (1.6185, 1.6040, 1.5905, 1.5780, 1.5655, 1.5535, 1.5420, 1.5315, 1.5225),
        (3.6, 3.2, 3.0, 2.9, 3.0, 2.8, 2.2, 1.3, 0.0),
        (4, 12, 19, 22, 24, 24, 20, 14, 8),
    )

    def loop_start() -> Station:
        """where it leaves the mass"""
        return ear_pt(0.0180, 1.6360, 2.2, 4.4)

    def swept(b: Build) -> None:
        """her right side behind the framing panel, one mass from the parting over the top of the ear that divides into a
        long thin strand and a broad leaf with one point,
        a small leaf between them and one beside the ear, a sheet that ends in a point on top, and one thin open loop
        behind a narrow dark wedge. They pass high over the ear, so that lobe and earring stay free.
        Names in the order they are made: W0 loop, W1 W2 W3 the depth, W4 light strip in the wedge, W5 leaf beside the
        back of the ear, W6 broad leaf, W7 the small one between, W8 long strand, W9 sheet on top, W10 wisp, W11 slim
        strand, W12 dark opening, W13 single hair"""
        # Crown and surface tracks use (u, v, offset, width); free runs use
        # (x, y, z, width, turn). Projection precedes concatenation and arc fitting.
        crown_run = partial(flow.segment, crown_pt)
        surface_run = partial(flow.segment, ear_pt)
        free_run = partial(flow.segment, moved)

        def lay(
            *runs: Sequence[Station], h: Profile, style: Style, sec: str = "leaf",
            n: int = 44, edge: Edge | None = None, quiet: Span | None = None,
        ) -> None:
            rows = np.asarray([station for run in runs for station in run], float)
            ps, t, w, thickness, turn = flow.bent_band(rows, -1, h, right_n, count=25, blend=0.08, stride=4)
            height = flow.thickness_ratio(w, thickness, 0.85, 0.0006, 1.0)
            if turn is not None:
                style = replace(style, facing=turn, hold=2.8)
            r = b.lock("fringe", ps, list(zip(t, w)), h=list(zip(t, height)), sec=sec, n=n,
                       style=replace(style, facing=style.facing or right_n, k=3.0))
            wrap(b, r, 1.605, 1.605 + 0.035, edge=edge)
            b.firm.add(("fringe", r.index))
            ink = b.bags["fringe"].ink[-1]
            if r.line[0, 2] > 1.67:
                rings, columns = r.rows()
                ink[:-1] *= np.repeat(ss(0.012, 0.028, r.share[:rings] * r.length), columns)
            b.named[f"W{sum(name.startswith('W') for name in b.named)}"] = r
            if quiet:
                x = SEC[sec].x
                f = 1 - (np.clip(x, -1, 1) < -0.2)[None] * ss(*quiet, r.line[:-1, 2])[:, None]
                ink[:-1] = (ink[:-1].reshape(-1, len(x)) * f).ravel()

        behind = Style(chains="hair_bR6", rigid=(1.490, 1.580))
        drawn = replace(behind, tw_root=0.05, tw_tip=0.05)
        dark = replace(behind, tone=0.86, line=0.0, under=0.1, span=(0.2, 0.4))

        # rear border over the next sheet
        def tilt(t: F64, x: F64) -> F64:
            return 0.0008 * (1 + x) * ss(0.04, 0.12, t) * (1 - ss(0.45, 0.70, t)) * np.interp(t, [0.16, 0.36], [0.35, 1.0])

        def outwards(ps: F64) -> F64:
            return np.broadcast_to(unit(np.array([-1.0, -0.16, 0.05])), ps.shape)

        lay(
            crown_run((-0.008, 0.014, 0.043), (-0.015, -0.013, -0.005), (-10, -0.2, 1.0), (4.0, 7.0, 7.0)),
            surface_run(0.0090, 1.6560, 1.3, 5.6),
            [loop_start(), *(moved(*q) for q in LOOP)],
            h=[(0, 0.9), (0.35, 1.1), (0.55, 1.2), (0.85, 1.2), (1, 0.8)], n=60,
            edge=lambda t, x: 0.0010 * ss(-0.4, 1, x) * ss(0.04, 0.14, t) * (1 - ss(0.40, 0.54, t)),
            style=Style(chains="hair_x1", rigid=(1.580, 1.630), under=0.55, span=(0.0, 0.5),
                        tone=[(0, 0), (0.70, 0), (0.88, 0.30), (1, 0.50)], tw_root=0.05, tw_tip=0.05),
        )
        # what lies in the depth: a layer over the top of the ear and one on the skin in front of it, the narrow wedge
        # between loop and mass, a light strip in it
        lay(
            surface_run(
                (0.0070, 0.0165, 0.0250, 0.0330, 0.0395, 0.0440),
                (1.6340, 1.6140, 1.5970, 1.5810, 1.5660, 1.5550),
                (-5.0, -5.0, -5.0, -5.0, -4.8, -4.8),
                (2.0, 7.0, 8.2, 8.0, 5.0, 0.0),
            ),
            h=1.0, n=18, style=dark,
        )
        # and the skin in front of the ear, which one would see from behind
        lay(
            surface_run(
                (-0.0020, 0.0050, 0.0105, 0.0160, 0.0215),
                (1.6160, 1.6030, 1.5900, 1.5760, 1.5650),
                (-5.6, -6.2, -6.4, -6.2, -6.0),
                (3.0, 8.5, 10.5, 8.5, 0.0),
            ),
            h=1.0, n=14, style=replace(dark, facing=outwards),
        )
        lay(
            surface_run(
                (0.0150, 0.0200, 0.0245, 0.0282, 0.0315, 0.0345, 0.0372, 0.0392),
                (1.6350, 1.6225, 1.6105, 1.5985, 1.5865, 1.5745, 1.5630, 1.5540),
                (-1.4, -1.0, -0.8, -0.5, -0.5, -0.5, -0.6, -0.7),
                (0.1, 1.5, 2.5, 3.3, 3.1, 2.4, 1.3, 0.0),
            ),
            h=1.0, n=26, style=replace(dark, tone=1.0),
        )
        lay(
            surface_run(
                (0.0290, 0.0318, 0.0344, 0.0367, 0.0387, 0.0402),
                (1.6080, 1.5990, 1.5890, 1.5780, 1.5670, 1.5580),
                (0.0, 0.4, 0.6, 0.6, 0.3, -0.2),
                (0.1, 1.1, 1.5, 1.3, 0.7, 0.0),
            ),
            h=1.1, sec="thin", n=24, style=replace(behind, span=(0.2, 0.4), line=0.7),
        )
        # beside the back of the ear a small leaf, then the broad one, a small one between it and the long strand, the
        # long strand
        lay(
            free_run(
                (0.0880, 0.0893, 0.0902, 0.0903, 0.0896),
                (0.0330, 0.0388, 0.0432, 0.0460, 0.0474),
                (1.5680, 1.5575, 1.5470, 1.5370, 1.5285),
                (1.0, 3.2, 3.0, 1.7, 0.0),
                (-15, -35, -48, -55, -58),
            ),
            h=[(0, 1.0), (0.5, 1.6), (1, 0.8)], n=26, style=replace(drawn, span=(0.25, 0.6)),
        )
        lay(
            crown_run((-0.0005, 0.012, 0.042), (-0.032, -0.031, -0.026), (-9, -1, 0.4), (5.0, 11.0, 14.0)),
            surface_run(
                (-0.0110, -0.0075, -0.0030, 0.0030, 0.0105),
                (1.6560, 1.6370, 1.6190, 1.6020, 1.5868),
                (0.2, 0.4, 0.4, 0.4, 0.5),
                (14.0, 14.0, 13.5, 12.5, 10.8),
            ),
            free_run(
                (0.0862, 0.0895, 0.0926, 0.0952, 0.0970, 0.0978, 0.0974),
                (0.0187, 0.0268, 0.0342, 0.0402, 0.0447, 0.0476, 0.0490),
                (1.5748, 1.5642, 1.5535, 1.5420, 1.5300, 1.5185, 1.5080),
                (9.2, 7.9, 6.7, 5.5, 4.0, 2.2, 0.0),
                (-24, -27, -31, -37, -43, -47, -48),
            ),
            h=[(0, 0.8), (0.40, 1.0), (0.62, 2.0), (0.85, 1.8), (1, 0.9)], n=64, edge=tilt,
            style=replace(drawn, span=(0.0, 0.55)),
        )
        lay(
            free_run(
                (0.0915, 0.0948, 0.0982, 0.1012, 0.1036, 0.1050, 0.1053),
                (0.0290, 0.0353, 0.0413, 0.0463, 0.0502, 0.0525, 0.0532),
                (1.5760, 1.5630, 1.5500, 1.5375, 1.5255, 1.5145, 1.5050),
                (1.0, 3.4, 3.8, 3.4, 2.4, 1.2, 0.0),
                (-15, -22, -32, -40, -44, -45, -45),
            ),
            h=[(0, 1.0), (0.5, 1.7), (1, 0.8)], n=34, style=replace(drawn, span=(0.2, 0.62)),
        )
        lay(
            crown_run((-0.0005, 0.013, 0.044), (-0.023, -0.022, -0.015), (-9, -0.7, 0.6), (5.0, 9.0, 11.5)),
            surface_run((-0.0005, 0.0065, 0.0118), (1.6560, 1.6380, 1.6200), (0.9, 1.6, 2.4), (11.0, 9.8, 8.8)),
            free_run(
                (0.0866, 0.0893, 0.0926, 0.0966, 0.1005, 0.1042, 0.1075, 0.1100, 0.1115, 0.1120, 0.1112),
                (0.0165, 0.0222, 0.0283, 0.0345, 0.0405, 0.0463, 0.0513, 0.0548, 0.0565, 0.0556, 0.0530),
                (1.6040, 1.5890, 1.5740, 1.5600, 1.5460, 1.5320, 1.5190, 1.5065, 1.4945, 1.4835, 1.4745),
                (7.9, 7.0, 5.9, 4.8, 3.9, 3.3, 2.8, 2.4, 1.9, 1.1, 0.0),
                (-10, -12, -16, -22, -29, -36, -40, -40, -38, -33, -28),
            ),
            h=[(0, 0.8), (0.35, 1.0), (0.52, 2.2), (0.80, 1.9), (1, 0.9)], n=76, edge=tilt, quiet=(1.548, 1.566),
            style=replace(drawn, span=(0.0, 0.66)),
        )
        # the sheet on top of them ends in a point above the ear
        lay(
            crown_run((0.0000, 0.012, 0.041), (-0.040, -0.038, -0.033), (-9, -0.4, 1.0), (4.0, 9.0, 11.5)),
            surface_run(
                (-0.0180, -0.0105, -0.0045, 0.0012, 0.0060, 0.0098, 0.0126),
                (1.6560, 1.6370, 1.6200, 1.6050, 1.5930, 1.5830, 1.5750),
                (1.5, 2.4, 3.0, 3.4, 3.6, 3.6, 3.4),
                (11.5, 10.4, 8.4, 6.0, 3.9, 1.9, 0.0),
            ),
            h=[(0, 0.8), (0.45, 0.9), (0.75, 1.7), (1, 1.0)], edge=tilt, quiet=(1.590, 1.612),
            style=replace(drawn, span=(0.0, 0.35), line=0.6),
        )
        # a wisp between the ear and the slim strand in front of it, then that strand
        lay(
            surface_run(
                (-0.0060, -0.0015, 0.0022, 0.0042, 0.0040, 0.0016),
                (1.6000, 1.5860, 1.5735, 1.5615, 1.5510, 1.5405),
                (-2.6, -2.0, -1.4, -0.7, -0.3, -0.2),
                (1.0, 3.6, 4.2, 3.2, 1.7, 0.0),
            ),
            h=[(0, 1.0), (0.5, 1.5), (1, 0.7)], n=26,
            style=Style(chains="hair_cR", rigid=(1.540, 1.620), span=(0.12, 0.5)),
        )
        lay(
            crown_run((0.0005, 0.014, 0.040), (-0.042, -0.041, -0.038), (-9, -1, 0.3), (4.0, 10.0, 12.5)),
            surface_run(
                (-0.0270, -0.0185, -0.0115, -0.0070, -0.0050, -0.0050, -0.0055, -0.0095),
                (1.6530, 1.6300, 1.6080, 1.5860, 1.5660, 1.5480, 1.5320, 1.5170),
                (0.2, 0.5, 0.9, 1.1, 1.0, 0.8, 0.6, 0.4),
                (13.0, 12.0, 10.8, 9.4, 7.0, 3.9, 1.6, 0.0),
            ),
            h=[(0, 0.8), (0.45, 0.9), (0.75, 1.9), (1, 1.1)], edge=tilt,
            style=Style(chains="hair_cR", rigid=(1.560, 1.640), span=(0.0, 0.5)),
        )
        # the narrow dark opening between that strand and the framing panel, and the single hair along it (both frames
        # show them)
        front_ = Style(chains="hair_cR", rigid=(1.560, 1.640), span=(0.1, 0.4))
        lay(
            surface_run(
                (-0.0325, -0.0290, -0.0250, -0.0222, -0.0200, -0.0182, -0.0172),
                (1.6320, 1.6212, 1.6120, 1.6035, 1.5945, 1.5860, 1.5790),
                (1.6, 2.0, 2.2, 2.2, 2.0, 1.8, 1.6),
                (0.1, 0.9, 1.5, 1.6, 1.2, 0.6, 0.0),
            ),
            h=0.8, n=20, style=replace(front_, tone=0.95, under=0.0, line=0.0),
        )
        lay(
            surface_run(
                (-0.0345, -0.0276, -0.0229, -0.0191, -0.0167, -0.0153, -0.0140),
                (1.6350, 1.6190, 1.6060, 1.5930, 1.5800, 1.5680, 1.5560),
                (1.8, 2.8, 3.0, 2.8, 2.6, 2.2, 1.8),
                (0.2, 0.5, 0.6, 0.6, 0.6, 0.5, 0.0),
            ),
            h=0.9, sec="thin", n=22, style=replace(front_, line=0.6),
        )

    def side(b: Build) -> None:
        """long locks in front of the shoulders, tight hair towards the flower, strays"""
        for s, sd in ((1, "L"), (-1, "R")):
            shoulder(b, s, sd)
        tight(b)
        # the open loop behind her right ear, see swept()
        path = np.array([loop_start()[:3], *(q[:3] for q in LOOP)]) * [-1, 1, 1]
        b.chain("hair_x1", dense(path, 7), 7, replace(FRA, stiff=0.12, radius=0.006), "hair_stray")

    # The long locks in front of the shoulders: on each side a wide thin sheet and a slimmer one that lies half under its
    # outer border. FALL, rows root .. tip: outwards, back, up in metres, half width in millimetres, where the face looks:
    # degrees from straight ahead to her side, degrees upwards (on the slope of the shoulder it lies on the cape)
    FALL: Final[dict[str, F64]] = {
        "L": flow.stations(
            (0.0750, 0.0685, 0.0640, 0.0622, 0.0630, 0.0657, 0.0703, 0.0752, 0.0829, 0.0903, 0.0990, 0.1077, 0.1103,
             0.1090, 0.1035, 0.0945, 0.0860, 0.0800),
            (0.0530, 0.0490, 0.0410, 0.0310, 0.0185, 0.0043, -0.0130, -0.0318, -0.0512, -0.0618, -0.0693, -0.0737,
             -0.0748, -0.0765, -0.0775, -0.0770, -0.0805, -0.0880),
            (1.585, 1.556, 1.530, 1.505, 1.482, 1.463, 1.443, 1.420, 1.395, 1.367, 1.339, 1.310, 1.280, 1.250,
             1.220, 1.192, 1.167, 1.146),
            (4.0, 8.0, 10.8, 12.5, 13.3, 14.0, 14.8, 15.6, 16.8, 18.3, 20.2, 22.0, 22.0, 21.5, 20.0, 18.0, 15.0,
             12.0),
            (88, 74, 62, 54, 49, 45, 41, 38, 37, 38, 43, 50, 53, 47, 38, 21, 13, 10),
            (0, 0, 0, 3, 7, 14, 23, 26, 24, 16, 9, 4, 0, -4, -6, -6, -4, 0),
        ),
        "R": flow.stations(
            (0.0740, 0.0675, 0.0632, 0.0620, 0.0635, 0.0673, 0.0723, 0.0771, 0.0853, 0.0937, 0.1035, 0.1128, 0.1140,
             0.1112, 0.1050, 0.0955, 0.0865, 0.0785),
            (0.0525, 0.0485, 0.0405, 0.0295, 0.0160, 0.0019, -0.0161, -0.0360, -0.0546, -0.0647, -0.0721, -0.0768,
             -0.0771, -0.0775, -0.0780, -0.0780, -0.0825, -0.0905),
            (1.584, 1.554, 1.527, 1.502, 1.478, 1.459, 1.438, 1.414, 1.388, 1.359, 1.329, 1.300, 1.268, 1.237,
             1.207, 1.180, 1.157, 1.138),
            (4.0, 8.0, 10.8, 12.4, 13.3, 14.0, 14.9, 15.8, 17.2, 18.9, 21.0, 22.5, 22.5, 21.5, 20.0, 18.0, 15.0,
             12.0),
            (88, 73, 60, 52, 47, 43, 39, 36, 36, 39, 45, 52, 54, 47, 37, 21, 12, 9),
            (0, 0, 0, 3, 8, 16, 24, 26, 23, 14, 7, 2, 0, -4, -6, -6, -4, 0),
        ),
    }

    @final
    class Beside(NamedTuple):
        """a row of a lock that is drawn beside another one"""

        t: float  # share of the length of the other one
        aside: float  # outwards from its middle, millimetres
        off: float  # off its surface
        w: float  # half width

    # The same taper over two different placements beside the supporting sheet.
    SECONDARY_WIDTH = (3.0, 4.5, 6.0, 7.0, 8.0, 9.3, 10.3, 11.0, 10.5, 9.0, 6.5, 4.0)
    BESIDE: Final[dict[str, list[Beside]]] = {
        "L": flow.segment(
            Beside,
            (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.589, 0.679, 0.769, 0.849, 0.92, 0.98),
            (2.0, 4.0, 7.5, 9.5, 11.0, 13.8, 17.8, 21.5, 24.0, 25.0, 23.5, 20.0),
            (-2.0, -3.0, -3.2, -3.4, -3.6, -4.3, -4.0, -2.6, -6.0, -6.0, -5.0, -4.0),
            SECONDARY_WIDTH,
        ),
        "R": flow.segment(
            Beside,
            (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.579, 0.659, 0.739, 0.82, 0.9, 0.96),
            (2.0, 4.0, 7.5, 9.8, 11.5, 14.2, 17.2, 20.5, 23.0, 24.5, 23.5, 21.0),
            (-2.0, -3.0, -3.2, -3.4, -3.6, -4.2, -4.4, -2.6, -6.0, -6.0, -5.0, -4.0),
            SECONDARY_WIDTH,
        ),
    }
    # slim strands of their own beside them: they leave a border, swing clear and come back
    LOOSE: Final[dict[str, list[list[Beside]]]] = {
        "L": [
            flow.segment(
                Beside,
                (0.398, 0.478, 0.558, 0.649, 0.739, 0.819, 0.89, 0.945, 0.98),
                (12.0, 18.5, 26.5, 31.0, 33.5, 33.0, 28.0, 19.0, 9.0),
                (-3.0, -2.0, 2.0, 6.0, 8.5, 9.0, 7.0, 5.0, 4.0),
                (0.4, 1.5, 2.1, 2.4, 2.4, 2.0, 1.4, 0.7, 0.0),
            ),
            flow.segment(
                Beside,
                (0.498, 0.579, 0.669, 0.759, 0.839, 0.91, 0.955),
                (-13.0, -18.5, -23.0, -23.0, -19.0, -20.0, -26.0),
                (-1.0, 0.5, 3.0, 5.0, 5.0, 4.0, 4.0),
                (0.4, 1.4, 2.0, 2.0, 1.5, 0.8, 0.0),
            ),
        ],
        "R": [
            flow.segment(
                Beside,
                (0.459, 0.539, 0.619, 0.709, 0.799, 0.88, 0.94, 0.975, 1.0),
                (12.0, 20.0, 29.0, 36.0, 39.0, 35.0, 26.0, 16.0, 6.0),
                (-3.0, -2.0, 0.0, 1.5, 1.0, 0.0, -1.0, 0.0, 1.0),
                (0.4, 1.6, 2.3, 2.6, 2.5, 2.0, 1.3, 0.6, 0.0),
            ),
        ],
    }

    # Distinct lateral handles, shared peak heights. The outer branch is not
    # mirrored here: the receiving sheet orients the entire tree in one pass.
    MAIN_RISE = [(0, 0), (0.12, 0.001), (0.3, 0.0030), (0.6, 0.0058), (1, 0.004)]
    INNER_RISE = [(0, 0), (0.2, 0.0006), (0.45, 0.0010), (0.7, 0.0024), (1, 0.001)]
    CRESTS: Final[dict[str, list[Ridge]]] = {
        "L1": [
            Ridge([(0, -0.1), (0.3, 0.35), (0.55, 0.1), (0.8, -0.4)], MAIN_RISE, (0.75, 0.6)),
            Ridge([(0, 0.5), (0.35, -0.55), (0.6, -0.65), (0.85, 0.3)],
                  [(0.25, 0), (0.45, 0.0034), (0.8, 0.0040)], (0.4, 0.5)),
        ],
        "L2": [Ridge([(0, 0), (0.5, 0.3), (1, -0.2)], INNER_RISE, (0.8, 0.7))],
        "R1": [
            Ridge([(0, 0.2), (0.28, -0.25), (0.5, -0.45), (0.8, 0.1)], MAIN_RISE, (0.6, 0.8)),
            Ridge([(0.2, 0.7), (0.45, 0.35), (0.7, 0.6)],
                  [(0.22, 0), (0.42, 0.0032), (0.8, 0.0038)], (0.5, 0.35)),
        ],
        "R2": [Ridge([(0, 0.2), (0.5, -0.2), (1, 0.2)], INNER_RISE, (0.8, 0.7))],
    }

    # half width of an end that keeps it longer
    FULL: Final[Table] = [(0, 1), (0.25, 1.10), (0.55, 0.98), (0.78, 0.62), (0.92, 0.25), (1, 0)]
    narrow_end = partial(Branch, bow=0.46)
    broad_end = partial(narrow_end, w=FULL)

    # Each profile starts at zero. The first value is its endpoint, followed
    # by interior (share, value) handles. Keep the two secondary forks independent.
    LEFT_SPLIT = Fork([-0.30], [
        narrow_end(length=0.64, z=flow.ramp(0.006), twist=flow.ramp(20),
                   yaw=flow.ramp(-85, (0.4, 6), (0.75, -25))),
        narrow_end(length=1.0, yaw=flow.ramp(-62, (0.45, 12), (0.75, -8)),
                   pitch=flow.ramp(-10, (0.5, 4)), twist=flow.ramp(-25)),
    ], t=0.34)
    RIGHT_SPLIT = Fork([0.25], [
        narrow_end(length=1.0, z=flow.ramp(0.003), twist=flow.ramp(20),
                   yaw=flow.ramp(-68, (0.4, 10), (0.7, -8))),
        narrow_end(length=0.76, x=flow.ramp(0.004, (0.6, 0.005)), z=flow.ramp(-0.012, (0.4, 0)),
                   yaw=flow.ramp(-25, (0.4, 16)), pitch=flow.ramp(-68, (0.4, 0))),
    ], t=0.42)
    PARTS: Final[dict[str, Fork]] = {
        "L1": Fork([0.32], [
            Branch(length=1.02, fork=LEFT_SPLIT),
            narrow_end(length=0.84, x=flow.ramp(0.004, (0.6, 0.006)), z=flow.ramp(-0.012, (0.4, 0.002)),
                       yaw=flow.ramp(-40, (0.35, 14), (0.7, 0)), twist=flow.ramp(25),
                       pitch=flow.ramp(-70, (0.4, 4), (0.75, -26))),
        ], t=0.6187),
        "L2": Fork([0.1], [
            broad_end(length=0.72, z=flow.ramp(-0.014), yaw=flow.ramp(-12), pitch=flow.ramp(-60, (0.4, 0))),
            broad_end(length=1.0, x=flow.ramp(0.002, (0.5, 0.004)), z=flow.ramp(-0.010, (0.4, 0)),
                      yaw=flow.ramp(-70, (0.4, 14), (0.7, 0)), pitch=flow.ramp(-40, (0.5, 0)), twist=flow.ramp(25)),
        ], t=0.6763),
        "R1": Fork([-0.38], [
            narrow_end(length=0.68, x=flow.ramp(-0.002, (0.6, -0.003)), z=flow.ramp(0.008, (0.6, 0.006)),
                       yaw=flow.ramp(-80, (0.4, 8), (0.75, -20)), twist=flow.ramp(20)),
            Branch(length=1.04, fork=RIGHT_SPLIT),
        ], t=0.599),
        "R2": Fork([-0.15], [
            broad_end(length=1.0, z=flow.ramp(-0.016, (0.4, 0)), yaw=flow.ramp(-35, (0.5, 10)),
                      pitch=flow.ramp(-55, (0.5, -4)), twist=flow.ramp(20)),
            broad_end(length=0.76, x=flow.ramp(0.002, (0.6, 0.004)),
                      yaw=flow.ramp(-75, (0.4, 13), (0.7, -4)), pitch=flow.ramp(0, (0.5, 10))),
        ], t=0.6363),
    }

    SHOULDERS = groom.Suspension("hair_side", SIDE, (1.52, 1.565), 1.57, "nearest", 0.09)

    def shoulder(b: Build, s: int, sd: str) -> None:
        """Register the two guides first: loose offsets follow the main guide, not the sagging sheet."""
        rows = np.array(FALL[sd], float)
        course = rows[:, :3] * [s, 1, 1]
        a, e = np.radians(rows[:, 4]), np.radians(rows[:, 5])
        fs = np.stack([s * np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], 1)
        one, two = f"hair_s{sd}1", f"hair_s{sd}2"

        def look(rs: F64) -> F64:
            return unit(read(-rs[:, 2], -course[:, 2], fs))

        def beside(rows: Sequence[Beside]) -> tuple[F64, F64, F64]:
            """shares of the length of the first lock, points, half widths in metres"""
            t, aside, off, w = np.array(rows, float).T
            p = groom.follow(b, one, t, -s * (aside * 0.001), off * 0.001)
            return t, p, w * 0.001

        b.trace(one, course, look, SHOULDERS.rigid)
        _, beyond, w2 = beside(BESIDE[sd])
        b.trace(two, beyond, look, SHOULDERS.rigid)
        # Secondary sheet before primary: this order also fixes random seeds and UV islands.
        for name, p, widths, columns, rings, bow, curvature, tone in (
            (two, beyond, w2, 13, 96,
             [(0, 0), (0.45, 0), (0.7, 0.0012), (1, 0.0012)],
             [(0, 14), (0.35, 12), (0.6, 8), (1, 5)], [(0, 0.40), (0.3, 0.12), (1, 0.05)]),
            (one, course, rows[:, 3] * 0.001, 21, 120,
             [(0, 0), (0.3, 0.0020), (1, 0.0020)],
             [(0, 14), (0.35, 12), (0.6, 7), (1, 5)], 0.0),
        ):
            guide = b.paths[name]
            SHOULDERS.hang(b, name, p, 9, line=guide.line)
            t = groom.station_shares(guide.line, p)
            key = name[-2:]
            fork, ridges = orient_fork(PARTS[key], CRESTS[key], flip=s > 0)
            sheet(b, "front", name, p, list(zip(t, widths)), fork, ridges, SHOULDERS.rigid,
                  nt=columns, n=rings, bow=bow, k=curvature, tone=tone,
                  under=0.45, valley=0.2, facing=look, melt=0.0)

        for q in LOOSE[sd]:
            t, p, w = beside(q)
            _ = b.lock(
                bag="front",
                p=p,
                w=list(zip((t - t[0]) / (t[-1] - t[0]), w)),
                h=0.60,
                sec="thin",
                n=44,
                style=Style(
                    chains=two if q[2].aside > 0 else one,
                    facing=look,
                    twist=[(0, 0), (1, s * 0.5)],
                    span=(float(t[0]), 1.0),
                    line=0.7,
                    under=0.3,
                    tw_root=0.2,
                ),
            )

    def tight(b: Build) -> None:
        """hair that is swept from the temple under the flower (her left), and the small braid"""

        def on_head(rows: list[tuple[float, float, float, float]]) -> F64:
            """x y z and metres off the hull"""
            q = np.array(rows)
            ps = on_hull(q[:, :3])
            return ps + hull_n(ps) * q[:, 3:]

        tg = on_head(
            [
                (-0.008, -0.034, 1.71, -0.010),
                (0.004, -0.030, 1.71, -0.001),
                (0.032, -0.021, 1.70, 0.001),
                (0.060, -0.004, 1.685, -0.004),
                (0.076, 0.020, 1.664, -0.0135),
                (0.084, 0.046, 1.645, -0.019),
            ]
        )
        b.named["tT0"] = b.lock(
            bag="tight",
            p=tg,
            w=[(0, 0.012), (0.2, 0.0165), (0.6, 0.0186), (1, 0.0135)],
            h=[(0, 0.07), (0.35, 0.08), (0.65, 0.20), (1, 0.22)],
            sec="wide",
            n=30,
            style=Style(facing=hull_n, k=9.0, tone=0.05, under=0.5),
        )
        # closes the hollow between the tight hair and the first big panel
        b.named["tT1"] = b.lock(
            bag="tight",
            p=on_head(
                [
                    (0.024, -0.012, 1.70, -0.006),
                    (0.050, 0.004, 1.69, -0.0065),
                    (0.070, 0.026, 1.674, -0.0115),
                    (0.080, 0.050, 1.655, -0.0165),
                    (0.082, 0.066, 1.640, -0.0200),
                ]
            ),
            w=[(0, 0.006), (0.2, 0.0150), (0.7, 0.0170), (1, 0.010)],
            h=[(0, 0.06), (0.35, 0.08), (0.7, 0.15), (1, 0.16)],
            sec="mid",
            n=24,
            style=Style(facing=hull_n, k=9.0, tone=[(0, 0.55), (0.4, 0.38), (1, 0.50)], under=0.5),
        )
        # Shared end envelope over three independently surveyed temple guides.
        envelope = ((0, 0.6), (0.11, 1.25), (0.27, 1.32), (0.46, 1.12),
                    (0.62, 0.98), (0.78, 0.95), (0.92, 0.75), (1, 0.4))
        for w, tn, x, y, z in (
            (0.0105, 0.16,
             (0.0400, 0.0505, 0.0622, 0.0765, 0.0800, 0.0790, 0.0745),
             (-0.0365, -0.0250, -0.0110, 0.0140, 0.0440, 0.0620, 0.0780),
             (1.6772, 1.6732, 1.6675, 1.6550, 1.6430, 1.6350, 1.6280)),
            (0.0098, 0.26,
             (0.0400, 0.0490, 0.0672, 0.0780, 0.0800, 0.0790, 0.0745),
             (-0.0470, -0.0305, -0.0090, 0.0140, 0.0440, 0.0610, 0.0770),
             (1.6560, 1.6540, 1.6465, 1.6380, 1.6310, 1.6235, 1.6165)),
            (0.0092, 0.34,
             (0.0460, 0.0530, 0.0708, 0.0800, 0.0805, 0.0790, 0.0745),
             (-0.0450, -0.0275, -0.0060, 0.0140, 0.0440, 0.0600, 0.0760),
             (1.6370, 1.6350, 1.6290, 1.6220, 1.6170, 1.6110, 1.6050)),
        ):
            b.lock(
                bag="tight", p=flow.stations(x, y, z), w=scale_profile(envelope, w),
                h=[(0, 0.08), (0.19, 0.13), (0.4, 0.25), (1, 0.30)],
                sec="mid",
                n=30,
                style=Style(facing=hull_n, k=8.0, tone=tn, under=0.5),
            )
        # the small braid: three strands from the temple, over the ear, to the bow
        tones = (0.12, 0.24, 0.18)
        paths = groom.braid(
            path=[
                (0.0570, -0.027, 1.6190),
                (0.0738, -0.006, 1.6125),
                (0.0852, 0.015, 1.6050),
                (0.0870, 0.034, 1.5985),
                (0.0855, 0.054, 1.5925),
            ],
            facing=hull_n, strands=len(tones), turns=2.15, phase=1.1, radii=(0.0066, 0.0032),
            taper=((0, 0.25), (0.14, 1), (0.8, 1), (1, 0.6)), samples=160, stride=5,
        )
        for qs, tn in zip(paths, tones):
            _ = b.lock(
                bag="braid",
                p=qs,
                w=[(0, 0.0010), (0.07, 0.0036), (0.16, 0.0052), (0.5, 0.0056), (1, 0.0036)],
                h=0.72,
                sec="mid",
                n=46,
                style=Style(facing=hull_n, tone=tn, under=0.5, bend=0.02, tw_root=0.01, tw_tip=0.01, hold=1.4),
            )

    # ------------------------------------------------------------------ ornament on her left
    from common import band_mesh, fabric_paint, ribbon_surface

    def ribbon_tex(kind: str) -> str:
        """Left half of the atlas: face. Right half: darker lining. The free end is at V=1."""
        p = f"{TEX}/ribbon_{kind}_{VER}.png"
        if os.path.exists(p):
            return p
        ws, hs = 1024, 1024
        rng = np.random.default_rng(5 if kind == "black" else 6)
        v, u_ = np.meshgrid(1 - (np.arange(hs) + 0.5) / hs, (np.arange(ws) + 0.5) / ws, indexing="ij")
        inn = u_ > 0.5
        u = np.where(inn, u_ - 0.5, u_) * 2
        x = np.abs(2 * u - 1)

        # Match the original floating paint through the final eight-bit conversion.
        pigment = partial(fabric_paint.rgb, dtype=np.float64)

        def over(image: F64, colour: str, mask: F64) -> F64:
            return image * (1 - mask[..., None]) + pigment(colour) * mask[..., None]

        if kind == "black":
            ground, shades, count, alpha = "#2A2322", ("#1E1817", "#3B3330"), 4, 0.8
            stroke = ((0.25, 0.75), (0.03, 0.06), (-0.05, 0.3), (0.3, 0.6))
        else:
            ground, shades, count, alpha = "#F9EEEA", ("#E8D4D0", "#D8BFB9", "#FFFCF9"), 8, 0.9
            stroke = ((0.08, 0.92), (0.02, 0.055), (-0.1, 0.2), (0.5, 0.9))
        cs = np.broadcast_to(pigment(ground), (hs, ws, 3)).copy()
        for j in range(count):
            x0, wd, a, length = (rng.uniform(*bounds) for bounds in stroke)
            b = a + length
            t = np.clip((v - a) / (b - a), 0, 1)
            w = wd * np.sin(np.pi * t**0.8) ** 0.8
            d = np.abs(u - x0 - 0.02 * np.sin(v * 5 + x0 * 9))
            mask = (1 - ss(w * 0.8, w * 1.02 + 0.003, d)) * (v > a) * (v < b) * alpha
            cs = over(cs, shades[j % len(shades)], mask)
        if kind == "black":
            for w, c in ((0.056, "#7E4C30"), (0.040, "#F3BE8E")):
                # one fine gold line along each edge, as on the design sheet
                cs = over(cs, c, 1 - ss(w, w + 0.012, np.abs(x - 0.80)))
            cs = np.where(
                (np.abs(x - 0.80) < 0.052)[..., None],
                np.clip(cs * (0.94 + 0.10 * np.sin(v * 11 + u * 3.0))[..., None], 0, 1),
                cs,
            )
            cs = np.where(inn[..., None], cs * 0.80, cs)
        else:
            cs = over(cs, "#CDB4AF", 1 - ss(0.0, 0.16, v))
            cs = np.where(inn[..., None], cs * np.array([0.90, 0.86, 0.85]), cs)
        return _put(p, (np.clip(cs, 0, 1) * 255 + 0.5).astype(np.uint8))

    INK2: Final[str] = "#1A1011"

    def ornament(b: Build) -> None:
        ctx = b.ctx
        mid = np.array([0.0975, 0.0455, 1.652])
        ahead = np.array([0.55, 0.835, 0.0])
        high = np.array([0, 0, 1.0])
        away = np.array([0.835, -0.55, 0.0])

        def at(a: float, h: float, c: float) -> F64:
            return mid + ahead * a + high * h + away * c

        flower.sunflower(
            ctx=ctx, name="orn_flower", center=mid + np.array([0.0035, -0.0010, 0]),
            normal=(0.87, -0.46, 0.18), radius=0.0405, weights="head", seed=2, back=(5, 6),
        )
        blk = toon.satin(
            m=toon.toon(name="orn_ribbon", base="#2E2625", image=ribbon_tex("black"),
                        mult=(0.52, 0.47, 0.48), threshold=0.05, rim=0.6),
            amount=0.85,
        )
        ivo = toon.toon(name="orn_ivory", base="#F9EEEA", image=ribbon_tex("ivory"),
                        mult=(0.644, 0.533, 0.521), threshold=0.06, rim=0.4, tones=toon.CLOTH)
        gold = flower.gold_mat()
        tasm = flower.tassel_mat()
        pearl = toon.toon(name="orn_pearl", base="#F8E6DF", shade="#CDA79B", threshold=0.0,
                          spec=1.0, spec_col="#FFFFFF", spec_size=0.90, tones=toon.Tones(half=(0.3, 0.6)))

        def chw(nm: str, ring_pts: F64, ring: Ints) -> Weights:
            """Transfer each link only to its own rings, preserving the station order."""
            weights: Weights = []
            for bn, ix, w in ctx.chain_w(nm, b.chain_u(nm, ring_pts)):
                use = np.where(np.isin(ring, ix))[0]
                weights.append((bn, use, np.interp(ring[use], ix, w)))
            return weights

        # Author all attachment paths in the same (back, up, out) basis.
        # Do not normalize it: the old ribbon and its fitted successor have different frames.
        local_path = partial(flow.segment, at)
        c_l = local_path(
            (0.004, 0.006, 0.009, 0.011, 0.012),
            (-0.030, -0.060, -0.090, -0.120, -0.155),
            (0.004, 0.0085, 0.0110, 0.0120, 0.0120),
        )
        c_r = local_path(
            (0.016, 0.026, 0.035, 0.041, 0.044),
            (-0.030, -0.058, -0.086, -0.115, -0.147),
            (0.004, 0.0095, 0.0125, 0.0135, 0.0135),
        )
        c_t = local_path(
            (0.0135, 0.0180, 0.026, 0.036, 0.0405, 0.0410, 0.0410),
            (-0.029, -0.043, -0.064, -0.094, -0.1255, -0.142, -0.186),
            (0.0045, 0.0125, 0.0190, 0.0205, 0.0205, 0.0205, 0.0205),
        )
        for nm, path, stiff, grav, wind, radius in (
            ("orn_ribL", c_l, 0.10, 1.0, 1.1, 0.008),
            ("orn_ribR", c_r, 0.10, 1.0, 1.1, 0.008),
            ("orn_tas", c_t, 0.05, 1.4, 0.6, 0.007),
        ):
            ctx.chain(name=nm, parent="head", pts=dense(path, 6), stiff=stiff, damp=0.05,
                      grav=grav, wind=wind, radius=radius, group="ornament")

        # The sewn bow depends on all four tails, both loops, the knot and the two five-sided cords.
        cloth = partial(band_mesh.strip, thickness=0.0010, hem=(0.55, 1.0), gutter=0.001)

        def tail(
            kind: str, sd: str, points: list[F64], widths: Table, *, notch: float,
            amplitude: float, main: Span, fine: Span,
        ) -> None:
            light = kind == "ivory"
            path = dense(points, 30)
            width = along(np.linspace(0, 1, len(path)), widths)

            def wave(u: F64, t: F64) -> F64:
                a = u * main[0] + main[1]
                if light:
                    relief = amplitude * np.sin(a) * ss(0.12, 0.50, t)
                else:
                    relief = amplitude * np.cos(a) * ss(0.05, 0.40, t) * (1 - 0.35 * t)
                return relief + 0.0010 * np.sin(u * fine[0] + fine[1]) * t

            v, fs, uv, rings = cloth(
                ribbon_surface.hanging_frame(path, away), width, wave, columns=25 if light else 21,
                skew=-0.006 if sd == "L" else 0.007, notch=notch,
            )
            ctx.mesh(f"orn_{kind}{sd}", v, fs, ivo if light else blk, chw("orn_rib" + sd, path, rings), uv,
                     outline=0.0013, line="#6E4A44" if light else INK2, normals="keep")

        tail(
            "ivory", "L",
            local_path(
                (0.0108, 0.0070, 0.0092, 0.0125, 0.0135),
                (-0.026, -0.046, -0.078, -0.110, -0.153),
                (-0.0022, -0.0020, 0.0026, 0.0050, 0.0070),
            ),
            widths=[(0, 0.0042), (0.157, 0.0062), (0.41, 0.0125), (1, 0.0170)],
            notch=0.010, amplitude=0.0030, main=(7.5, 0.6), fine=(13, 0),
        )
        tail(
            "ivory", "R",
            local_path(
                (0.0142, 0.0205, 0.0300, 0.038, 0.0425),
                (-0.026, -0.046, -0.077, -0.110, -0.146),
                (-0.0022, -0.0020, 0.0026, 0.0048, 0.0065),
            ),
            widths=[(0, 0.0042), (0.165, 0.0060), (0.42, 0.0105), (1, 0.0150)],
            notch=0.009, amplitude=0.0028, main=(7.0, 2.1), fine=(12, 0),
        )
        tail(
            "black", "L",
            local_path(
                (0.0115, 0.0108, 0.0112, 0.0130, 0.0145),
                (-0.027, -0.046, -0.064, -0.086, -0.113),
                (0.0012, 0.0052, 0.0080, 0.0102, 0.0128),
            ),
            widths=[(0, 0.0045), (0.10, 0.0055), (0.42, 0.0106), (1, 0.0165)],
            notch=0.0060, amplitude=0.0024, main=(7.4, 0.5), fine=(3.0, 1.0),
        )
        tail(
            "black", "R",
            local_path(
                (0.0140, 0.0200, 0.0280, 0.0375, 0.0490),
                (-0.027, -0.0445, -0.060, -0.080, -0.1025),
                (0.0012, 0.0056, 0.0085, 0.0115, 0.0138),
            ),
            widths=[(0, 0.0045), (0.10, 0.0055), (0.42, 0.0110), (1, 0.0172)],
            notch=0.0055, amplitude=0.0024, main=(7.0, 1.8), fine=(3.2, 2.0),
        )

        # Open loops, front run turned outward and back run nearly flat.
        kn = at(0.0125, -0.0290, -0.0030)
        q = np.linspace(0.012, 0.988, 54)
        opening = np.sin(np.pi * q) ** 0.80
        for sd, origin, direction, length, width, depth, lift, rotation, seed in (
            ("L", kn, (-0.30, -1.0), 0.0500, 0.0185, 0.0068, 0.0195, 0.34, 1),
            ("R", at(0.0150, -0.0290, -0.0035), (0.96, -0.42), 0.0520, 0.0190, 0.0070, 0.0200, -0.36, 3),
        ):
            axis = unit(ahead * direction[0] + high * direction[1])
            bulge = depth * np.sin(2 * np.pi * q) * np.where(q < 0.5, 1.0, 0.55) * (0.30 + 0.70 * opening)
            loop = band_mesh.turned_frame(
                origin, axis, away, high, angle=rotation * (1 - 0.92 * ss(0.46, 0.72, q)),
                reach=length * opening, lift=bulge + 0.0040 + (lift - 0.0040) * ss(0.05, 0.45, opening),
                drop=-0.10 * length * opening**1.6,
            )

            def pleats(u: F64, t: F64, phase: float = 0.6 * seed) -> F64:
                full = np.interp(t, q, opening)
                return (
                    0.0019 * np.cos(5 * np.pi * u * 0.92 + phase) * (1 - full) ** 0.8
                    + 0.0009 * np.sin(3 * u + 5 * t + phase) * full
                ) * np.sign(0.5 - t + 1e-9)

            hw = 0.0062 + (width - 0.0062) * opening**0.85
            v, fs, uv, _ = cloth(loop, hw, pleats, columns=25)
            ctx.mesh("orn_loop" + sd, v, fs, blk, "head", uv, outline=0.0013, line=INK2, normals="keep")

        # A gathered 15 x 20 mm collar under the petals closes around both runs.
        g0, g1 = 32, 13
        a_ = np.arange(g0) * 2 * np.pi / g0
        vv = np.linspace(-1, 1, g1)
        ax = unit(ahead * 0.72 + high * 0.45)
        ay = unit(np.cross(away, ax))  # ax: across the knot, between the two loops
        gs = np.array(
            [
                [
                    kn
                    + ax * (math.sin(t_) * 0.0074 * (1 + 0.07 * math.cos(8 * y + 0.6)))
                    + away * (math.cos(t_) * 0.0064 * (1 + 0.05 * math.cos(9 * y + 1.0)) + 0.0016)
                    + ay * ((y * 0.0116 - 0.0020) * (1 - 0.06 * math.cos(t_)))
                    for y in vv
                ]
                for t_ in a_
            ]
        )
        vs, fs, uv = band_mesh.collar(
            gs, away, 0.0010, u=0.12 + 0.26 * np.arange(g1) / (g1 - 1),
            v=0.30 + 0.02 * np.abs(g0 / 2 - np.arange(g0 + 1)), lining=(0.75, 0.5), seam=(0.20, 0.4),
        )
        _ = ctx.mesh("orn_knot", vs, fs, blk, "head", uv, outline=0.0012, line=INK2, normals="keep")

        def charm(
            name: str, part: flower.Part, center: F64, x_axis: F64, chain: str, u: F64,
            mat: bpy.types.Material, outline: float,
        ) -> None:
            """One rigid item, fitted locally but bound at a shared chain station."""
            points, faces, uv = part
            placed = flower.place(points, center, (0, 0, -1), x_axis)
            weights = [(bn, np.arange(len(points)), np.full(len(points), w[0]))
                       for bn, _ix, w in ctx.chain_w(chain, u)]
            ctx.mesh(name, placed, faces, mat, weights, uv, outline=outline, normals="keep")

        # tassel: twisted cord, two beads, cap, threads
        ds = dense(c_t, 300)
        d = way(ds)

        def pt(q: float) -> F64:
            return read(np.array([q]), d, ds)[0]

        def zq(depth: float) -> float:
            return float(np.interp(-(mid[2] - depth), -ds[:, 2], d))

        def pendant(
            name: str, part: flower.Part, depth: float, binding: float, mat: bpy.types.Material, outline: float,
        ) -> None:
            # Placement follows the cord, binding follows the independently fitted chain.
            u = b.chain_u("orn_tas", np.array([pt(zq(binding))]))
            charm(name, part, pt(zq(depth)), ahead, "orn_tas", u, mat, outline)

        along_cord = np.linspace(0, zq(0.1215), 46)
        axis_points = read(along_cord, d, ds)
        for i in range(2):
            f = along_cord / 0.0062 * 2 * np.pi + i * np.pi
            cs = axis_points + ahead * (np.cos(f) * 0.0010)[:, None] + away * (np.sin(f) * 0.0010)[:, None]
            vs, fs, uv, _u = sweep(cs, ROUND[::2], 0.00125, up=tuple(away))
            r = np.repeat(np.arange(46), 5)
            _ = ctx.mesh(f"orn_cord{i}", vs, fs, gold, chw("orn_tas", cs, r), uv, outline=0.0007)
        for nm, depth, radius, squash in (("a", 0.1262, 0.0052, 0.95), ("b", 0.1365, 0.0042, 0.92)):
            pendant("orn_bead" + nm, flower.bead(radius, squash), depth, depth, gold, 0.0011)
        vs, fs, uv = flower.lathe(
            prof=[
                (0.0002, 0.0022),
                (0.0030, 0.0020),
                (0.0040, 0.0010),
                (0.0036, 0.0002),
                (0.0049, -0.0010),
                (0.0053, -0.0034),
                (0.0048, -0.0046),
                (0.0055, -0.0052),
                (0.0054, -0.0062),
                (0.0002, -0.0064),
            ],
            nu=42,
        )
        a_ = np.arctan2(vs[:, 1], vs[:, 0])
        vs[:, :2] *= (1 - 0.07 * (0.5 - 0.5 * np.cos(14 * a_)) * ((vs[:, 2] < -0.0005) & (vs[:, 2] > -0.0048)))[:, None]
        pendant("orn_tcap", (vs, fs, uv), 0.1405, 0.1430, gold, 0.0008)
        pendant("orn_threads", flower.skirted(0.0050, 0.0122, 0.0410), 0.1440, 0.1600, tasm, 0)
        silk = flower.threads(0.0050, 0.0122, 0.0425, n=48, seed=2)
        pendant("orn_silk", silk, 0.1440, 0.1600, flower.silk_mat(), 0.0006)

        # drop earrings on both ears
        for s, sd in ((1, "L"), (-1, "R")):
            o = np.array([s * 0.0712, 0.0215, 1.5462])
            ps = [o, o - [0, 0, 0.012], o - [0, 0, 0.024], o - [0, 0, 0.044]]
            nm = "orn_ear" + sd
            ctx.chain(name=nm, parent="head", pts=ps, stiff=0.04, damp=0.05, grav=1.4, wind=0.35,
                      radius=0.003, group="ornament", collide=False)

            def put(k: str, part: flower.Part, z: float, mat: bpy.types.Material, ol: float) -> None:
                center = o - [0, 0, z]
                charm(f"{nm}_{k}", part, center, np.array([1, 0, 0]), nm, np.array([z / 0.044]), mat, ol)

            a = np.linspace(0, 2 * np.pi, 13)[:-1]
            ringp = np.stack([0 * a, 0.0030 * np.cos(a), 0.0034 * np.sin(a)], 1)
            vs, fs, uv, _ = sweep(np.concatenate([ringp, ringp[:1]]), ROUND[::2], 0.00075, up=(1, 0, 0))
            _ = ctx.mesh(nm + "_hook", vs + o - [0, 0, 0.0005], fs, gold, "head", uv, outline=0.0006)
            for k, z, r in (("b1", 0.0068, 0.0021), ("b2", 0.0112, 0.0026), ("b3", 0.0158, 0.0020)):
                put(k, flower.bead(r, 0.95, 12, 6), z, gold, 0.0008)
            put(
                "drop",
                flower.lathe(
                    prof=[
                        (0.0002, 0.0062),
                        (0.0016, 0.0056),
                        (0.0036, 0.0028),
                        (0.0046, -0.0008),
                        (0.0040, -0.0042),
                        (0.0020, -0.0064),
                        (0.0002, -0.0072),
                    ],
                    nu=14,
                ),
                0.0238,
                pearl,
                0.0010,
            )
            put(
                "cap",
                flower.lathe([(0.0002, 0.0010), (0.0019, 0.0006), (0.0024, -0.0012), (0.0002, -0.0018)], 10),
                0.0180,
                gold,
                0.0007,
            )
            (petal, faces, tex), _ = flower.petal(0.0, 0.0105, 0.0019, 0.0012, (0, 0.0008, 0), n=6)
            y = petal[:, 2] + 0.0012 + petal[:, 0] * 0.18
            for j in range(4):
                f = j * np.pi / 2 + 0.4
                leaf = np.stack([petal[:, 1] * np.cos(f) - y * np.sin(f),
                                 petal[:, 1] * np.sin(f) + y * np.cos(f), -petal[:, 0]], 1)
                put(f"leaf{j}", flower.outward(leaf, faces, tex), 0.0305, gold if j % 2 else pearl, 0.0007)
