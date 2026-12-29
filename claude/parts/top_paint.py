from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    from collections.abc import Callable
    from dataclasses import replace
    import hashlib
    import math
    from math import radians as rad
    import os
    from typing import Final, NamedTuple

    from common import costume_fx, fabric_paint as fabric, stitch, toon
    from common.fabric_paint import lerp
    from common.stitch import GOLDW, SILK
    from common import top_tex
    from common.top_geo import TAU, Folds, Groove, Torso
    from common.top_tex import BLACK, JET, Gleam, Look, Trim
    from common.kinds import F64, Ints

    import bpy
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator

    IVK: Final[Look] = Look(threshold=0.21, tones=toon.CLOTH)
    BKK: Final[Look] = Look(spec=0.30, spec_col="#4A464D", spec_size=0.90, tones=toon.Tones(contact=0.5))
    # cloth of a single layer
    SINGLE: Final[Look] = replace(IVK, rim_depth=0.26)
    # edge of cape, collar and bib: rolled edge, two rows of stitches, two couched gold cords, the turned-up hem
    TRIM: Final[tuple[Trim, ...]] = (
        Trim("roll", 0.0, 0.0008),
        Trim("sew", 0.0022, 0.00055),
        Trim("sew", 0.0039, 0.00055),
        Trim("cord", 0.0063, 0.0018, GOLDW, 1),
        Trim("cord", 0.0101, 0.0013, GOLDW, 1),
        Trim("step", 0.0124, 0.0030),
    )
    # thread of the seams in black silk
    DIM: Final[str] = "#574E54"

    class Painted(NamedTuple):
        """a painted cloth: its material, and the painting itself, so that the net can follow what is drawn on it"""

        material: bpy.types.Material
        paint: top_tex.Paint

    def cord() -> bpy.types.Material:
        """braided lace of the sleeves"""
        with open(stitch.__file__, encoding="utf8") as f:
            p = f"{top_tex.TEX}/cord_{hashlib.md5(f.read().encode()).hexdigest()[:10]}.png"
        os.makedirs(top_tex.TEX, exist_ok=True)
        relief = p[:-4] + "_h.png"
        if not os.path.exists(relief):
            stitch.braided(p, "#5F4A41", "#C2A595")
        return costume_fx.relief(toon.toon("top_cord", "#A5887A", image=p, mult=(0.62, 0.56, 0.55)), relief, size=0.0013)

    def frill() -> bpy.types.Material:
        """tiling ruffle cloth, four folds wide; crests at k, valleys at k+.5 (units metres: .080 round, .0333 from the
        seam to the hem). Little tucks right under the seam, one crease in every valley, the lower third nearly clean, a
        rolled hem"""
        g = 1.65
        p = top_tex.Paint("frill", 2560, 768, 0.080, 0.0333, wrap=True, seed=6, mx=g, my=0.85)
        r = np.random.default_rng(6)

        p.down(0.62, 0.0040)
        tucks = [(-0.0072, 0.0085), (-0.0040, 0.0125), (0.0046, 0.0110), (0.0076, 0.0070), (0.0100, 0.0048)]
        for k in range(4):
            x = (k + 0.5) * 0.020 + 0.0004 * r.normal()
            ls = 0.0235 + 0.0022 * r.normal()
            sd = 1 if k % 2 else -1
            main = [(x, -0.001), (x + 0.0003 * r.normal(), 0.008), (x + sd * 0.0006, 0.016), (x + sd * 0.0011, ls)]
            echo = [(x - sd * 0.0008, -0.001), (x - sd * 0.0014, 0.008), (x - sd * 0.0020, 0.0165)]
            p.fold(main, 0.0052 * g, sd, 0.98, grow=0.42, die=0.70, crease=1.0, start=0.001)
            p.fold(echo, 0.0036 * g, -sd, 0.72, grow=0.4, die=0.9, crease=0.3, start=0.001)
            fabric.pinches(p, r, x, tucks, head=-0.001, drift=(0.95, 0.92), jitter=(0.0003, 0, 0.0004),
                           stretch=0.12, width=0.0016 * g, amplitude=(0.62, 0.08), grow=0.5, die=0.9, crease=0.8, start=0.001)
            rim = [(x + 0.0088 + 0.0008 * r.normal(), 0.0343), (x + 0.0092, 0.029),
                   (x + 0.0086, 0.0235 + 0.0015 * r.normal())]
            p.fold(rim, 0.0022 * g, -sd, 0.40, grow=1.4, die=1.0, crease=0.5, start=0.001)
        p.gleam([Gleam((k * 0.020 + 0.0006) * g, 0.0036 * g, 0.55, 0.005, 0.030, 0.0005) for k in range(5)])
        p.hem(0.0024)
        return top_tex.mat("top_frill", p, IVK)

    def flute() -> bpy.types.Material:
        """jabot cloth: crests at k, valleys at k+.5; the shade runs as a wedge from the seam down into every valley and
        leaves the hem free"""
        g = 1.55
        p = top_tex.Paint("flute", 2560, 896, 0.080, 0.040, wrap=True, seed=16, mx=g, my=0.75)
        r = np.random.default_rng(16)

        p.down(0.74, 0.0052)
        tucks = [(0.0080, 0.0115), (0.0104, 0.0150), (0.0128, 0.0090)]
        for k in range(4):
            x = (k + 0.5) * 0.020 + 0.0004 * r.normal()
            sd = 1 if k % 2 else -1
            main = [(x - sd * 0.0018, -0.001), (x - sd * 0.0014, 0.012), (x - sd * 0.0006, 0.024),
                    (x + sd * 0.0004, 0.0370 + 0.0015 * r.normal())]
            p.fold(main, 0.0064 * g, sd, 1.0, grow=0.60, die=0.62, crease=1.0, start=0.001)
            for sign, a, b, c, v, length, w, amp, crease in (
                (sd, 0.0030, 0.0036, 0.0050, 0.010, 0.022, 0.0040, 0.72, 0.65),
                (-sd, 0.0052, 0.0056, 0.0068, 0.009, 0.0185, 0.0038, 0.62, 0.50),
            ):
                path = [(x + sign * a, -0.001), (x + sign * b, v), (x + sign * c, length + 0.002 * r.normal())]
                p.fold(path, w * g, sign, amp, grow=0.5, die=0.9, crease=crease, start=0.001)
            fabric.pinches(p, r, x, tucks, head=-0.001, drift=(1, 1), jitter=(0.0003, 0.0002, 0.0005),
                           stretch=0.10, width=0.0017 * g, amplitude=(0.55, 0), grow=0.5, die=0.9, crease=0.75, start=0.001)
        p.gleam([Gleam((k * 0.020 - 0.0004) * g, 0.0040 * g, 0.50, 0.008, 0.032, 0.0005) for k in range(5)])
        p.hem(0.0026)
        return top_tex.mat("top_flute", p, IVK)

    def peplum() -> Painted:
        """black cloth of the hip panels (0..1 across and along, about .06 x .115 m): woven figure, two calm lights,
        tension from the waist"""
        p = top_tex.Paint("peplum", 1280, 2048, 1.0, 1.0, base=JET, mx=0.062, my=0.115, seed=8)
        p.gleam(
            [
                Gleam(0.062 * 0.30, 0.0085, 0.42, -0.02, 0.085, 0.0030),
                Gleam(0.062 * 0.74, 0.0060, 0.30, 0.012, 0.12, 0.0025),
            ]
        )
        fabric.fold_rows(p, [
            (0.22, 0, 0.16, 0.62, 0.0070, 1, 0.85),
            (0.52, 0, 0.50, 0.80, 0.0085, -1, 0.75),
            (0.80, 0, 0.76, 0.55, 0.0060, 1, 0.80),
            (0.38, 0, 0.36, 0.34, 0.0040, -1, 0.6),
            (0.66, 0, 0.63, 0.40, 0.0040, 1, 0.6),
        ], [(0.30, 0.36)], start_y=-0.01, grow=0.35, die=0.9, crease=0.8, lift=1.0, start=0.002)
        p.down(0.62, 0.0060)
        p.diaper(0.17, 0.0098)
        p.twill(0.022, 0.0012)
        return Painted(top_tex.mat("top_peplum_bk", p, BKK), p)

    def blouse(bs: Torso, fs: Folds, tt: F64, ztop: Callable[[float | F64], F64]) -> Painted:
        rs = 0.088
        t0, t1 = float(tt[0]), float(tt[-1])
        hs = (t1 - t0) * bs.length
        p = top_tex.Paint("blouse", 3072, 1920, TAU * rs, hs, wrap=True, seed=9)
        cx = math.pi * rs
        r = np.random.default_rng(9)
        ts = np.linspace(0.35, 1, 300)

        def at(x: float, z: float, back: bool = False) -> tuple[float, float]:
            th, t = bs.find(x, z, back)
            return (th * rs + cx, (t - t0) * bs.length)

        def up(u: float, h: float) -> tuple[float, float]:
            th = u / rs
            zz = bs.point(np.full(300, th), ts)[:, 2]
            return (u + cx, (float(np.interp(-(ztop(th) + h), -zz, ts)) - t0) * bs.length)  # h metres above the corset

        def path(m: int, ls: list[tuple[float, float]], back: bool = False) -> list[tuple[float, float]]:
            """points of the front (or the back) seen from there, m = -1 mirrored"""
            return [at(m * x, z, back) for x, z in ls]

        for m in (-1, 1):
            # under the bust
            shadow = [(0.012, 1.286), (0.034, 1.272), (0.060, 1.270), (0.084, 1.280),
                      (0.080, 1.262), (0.056, 1.250), (0.028, 1.252), (0.012, 1.286)]
            p.shade(top_tex.smooth(path(m, shadow), n=70), 0.34, 0.0060)
            # pull lines: from the armhole towards the bust, from the bust down to the waist
            for item, w, sd, a in (
                ([(0.108, 1.352), (0.090, 1.330), (0.070, 1.316)], 0.0080, -m, 0.62),
                ([(0.110, 1.330), (0.094, 1.312), (0.077, 1.303)], 0.0070, -m, 0.55),
                ([(0.108, 1.304), (0.094, 1.292), (0.080, 1.287)], 0.0060, m, 0.50),
                ([(0.100, 1.284), (0.088, 1.274), (0.078, 1.271)], 0.0050, m, 0.45),
            ):
                p.fold(path(m, item), w, sd, a, grow=0.35, die=1.0, crease=0.75, start=0.004)
            # princess seam: a lapped edge with its row of stitches, puckered a little
            s_ = path(m, [(0.0610, 1.3280), (0.0650, 1.3080), (0.0632, 1.2820), (0.0572, 1.2560), (0.0535, 1.2370)])
            p.fold(s_, 0.0026, m, 0.75, grow=1.0, die=0.05, crease=0.9, lift=0.9, lost=2.0)
            p.sew([(x - m * 0.0022, y) for x, y in s_])
            for item, w, sd, a in (
                ([(0.020, 1.332), (0.046, 1.318), (0.074, 1.290)], 0.0090, m, 0.62),
                ([(0.028, 1.306), (0.052, 1.286), (0.064, 1.262)], 0.0080, -m, 0.55),
                ([(0.086, 1.310), (0.080, 1.284), (0.072, 1.262)], 0.0070, m, 0.45),
            ):
                p.fold(path(m, item, back=True), w, sd, a, grow=0.4, die=0.9, crease=0.7, start=0.01)
        p.fold(
            [(0.0, 0.0), (0.0, hs * 0.5), (0.0, hs)], 0.0024, 1, 0.75, grow=1.0, die=0.05, crease=0.9, lift=0.9, lost=2.0
        )
        fabric.seams(p, (0.0, hs), (-0.0022, 0.0024), vertical=True)  # centre back seam
        # every groove of the shape gets its crease; it rises from the corset, each its own height
        for k, f in enumerate(fs.it):
            sd = 1 if k % 2 else -1
            ls = f.v0 * r.uniform(0.95, 1.55)
            h: list[float] = np.linspace(-0.005, ls, 6).tolist()
            lean = 0.0022 * r.normal()
            way = [up(f.u + f.sl * (a + 0.004), a) for a in h]
            curve = [(x + lean * (a / max(ls, 1e-6)) ** 2, y) for (x, y), a in zip(way, h, strict=True)]
            p.fold(curve, f.w * 1.55, sd, r.uniform(0.78, 1.0), grow=0.42, die=0.80, crease=0.95, start=0.001)
            if k % 2 == 0:
                u = f.u + f.w * 1.9
                ls = r.uniform(0.012, 0.026)
                fabric.tuck(p, r, u, 0, ls, (0.0005, 0.0015), 0.0034, 0.62, head=-0.004,
                            project=up, side=-sd, grow=0.45, die=0.9, crease=0.8, start=0.001)
        for k in range(13):
            u = TAU * rs * (k + 0.5 + 0.3 * r.uniform(-1, 1)) / 13 - math.pi * rs
            a, b = r.uniform(0.012, 0.024), r.uniform(0.055, 0.094)
            fabric.tuck(p, r, u, a, b, (0.002, 0.005), (0.0060, 0.0095), (0.28, 0.46),
                        project=up, side=1 if k % 2 else -1, grow=0.55, die=0.9, crease=0.35, start=0.12)
        return Painted(top_tex.mat("top_blouse_iv", p, SINGLE), p)

    def yoke(uu: F64, r_: F64, d: F64, al: F64, cor: float) -> Painted:
        """shoulder collar: uu round (0..1), rows r_ from the neck to the hem, d true distance from the hem, al arc length
        of the hem per column, cor angle of the front corner"""
        ls = float(al.max() - al.min()) / (uu[-1] - uu[0])
        p = top_tex.Paint("yoke", 6144, 896, 1.0, 1.0, wrap=True, mx=ls, my=0.082, seed=5)
        r = np.random.default_rng(5)
        p.down(0.55, 0.0060)
        for sg in (1, -1):
            rows = (
                (20, 0.42, 0.0060, 1, 0.62),
                (34, 0.70, 0.0085, -1, 0.70),
                (50, 0.52, 0.0070, 1, 0.60),
                (66, 0.78, 0.0090, -1, 0.62),
                (84, 0.58, 0.0075, 1, 0.66),
                (101, 0.80, 0.0085, -1, 0.55),
                (118, 0.56, 0.0070, 1, 0.58),
                (135, 0.74, 0.0080, -1, 0.55),
                (153, 0.50, 0.0060, 1, 0.55),
                (168, 0.64, 0.0060, -1, 0.45),
            )
            long = ((rad(x + 2.5 * r.normal()) * sg / TAU + 0.5, h, w, sd * sg, a) for x, h, w, sd, a in rows)
            fabric.fan(p, r, long, head=-0.01, pivot=(0.4, 0.45), lean=0.006, stretch=0.08,
                       grow=0.30, die=0.95, crease=0.75, start=0.004)
            short = ((rad(x + 3 * r.normal()) * sg / TAU + 0.5, 0.10 + 0.10 * r.random(), 0.0030, None, 0.60)
                     for x in range(8, 176, 9))
            fabric.fan(p, r, short, head=-0.01, pivot=(0, 0.5), lean=0.001,
                       grow=0.5, die=0.9, crease=0.8, start=0.002)
            # hollow behind the shoulder point
            hollow = [(58, 0.36), (76, 0.46), (90, 0.66), (80, 0.68), (66, 0.55), (58, 0.36)]
            p.shade(top_tex.smooth([(rad(x) * sg / TAU + 0.5, t) for x, t in hollow], n=40), 0.30, 0.0045)
        c = (cor - 0.02) / TAU
        p.field(uu, r_, d, al, TRIM, [(0.5 + c, 1.01), (-0.01, 0.5 - c)])
        return Painted(top_tex.mat("top_yoke_iv", p, IVK), p)

    def bib(uu: F64, r_: F64, d: F64, al: F64, k: Ints) -> Painted:
        """front collar: every line runs from the brooch outwards"""
        p = top_tex.Paint("bib", 3584, 1280, 1.0, 1.0, mx=float(al[-1] - al[0]), my=0.088, seed=11)
        r = np.random.default_rng(3)
        outer = (
            (-0.80, 0.82, 0.0085, -1, 0.72),
            (-0.55, 0.66, 0.0110, 1, 0.82),
            (-0.30, 0.90, 0.0125, -1, 0.88),
            (-0.10, 0.62, 0.0090, 1, 0.85),
            (0.14, 0.66, 0.0095, -1, 0.85),
            (0.36, 0.92, 0.0125, 1, 0.88),
            (0.60, 0.70, 0.0110, -1, 0.80),
            (0.84, 0.80, 0.0085, 1, 0.70),
        )
        wide = ((0.5 + 0.5 * a * 0.97, h, w, sd, am) for a, h, w, sd, am in outer)
        fabric.fan(p, r, wide, head=-0.02, pivot=(0.3, 0.40), lean=0.010,
                   grow=0.75, die=0.85, crease=0.85, start=0.004)
        inner = (
            (-0.66, 0.40, 0.0050, 1),
            (-0.42, 0.44, 0.0050, -1),
            (-0.20, 0.36, 0.0045, 1),
            (0.02, 0.40, 0.0045, -1),
            (0.25, 0.42, 0.0050, 1),
            (0.48, 0.46, 0.0050, -1),
            (0.72, 0.38, 0.0050, 1),
        )
        fine = ((0.5 + 0.5 * a, h, w, sd, 0.55) for a, h, w, sd in inner)
        fabric.fan(p, r, fine, head=-0.02, pivot=(0, 0.5), lean=0.004,
                   grow=0.9, die=0.9, crease=0.6, start=0.004)
        for x, item, sd in ((0.16, 0.60, 1), (0.29, 0.52, -1), (0.71, 0.54, 1), (0.86, 0.62, -1)):
            path = [(x, 1.01), (x + 0.004 * sd, 0.86), (x + 0.006 * sd, item + 0.10)]
            p.fold(path, 0.0055, sd, 0.45, grow=1.5, die=1.0, crease=0.45, start=0.002)
        p.down(0.60, 0.0070)
        p.field(uu, r_, d, al, TRIM, [(float(uu[k[0]]), float(uu[k[-1]]))])
        return Painted(top_tex.mat("top_bib_iv", p, IVK), p)

    def corset(rs: float, h: float, bone: tuple[int, ...]) -> Painted:
        """the waist: eleven panels of figured black silk. A bone runs in a stitched channel along every seam, the silk
        between the bones is drawn into small level creases where the waist is narrowest"""
        p = top_tex.Paint("corset", 6144, 1024, TAU * rs, h, wrap=True, base=JET, seed=21)
        c0 = math.pi * rs
        r = np.random.default_rng(21)

        def pt(g: float, v: float) -> tuple[float, float]:
            return (rad(g) * rs + c0, v * h)

        gs: list[Gleam] = []
        zones = (
            (2, 24, 0.52, 0.46),
            (24, 46, 0.40, 0.62),
            (46, 68, 0.34, 0.56),
            (68, 92, 0.42, 0.50),
            (92, 118, 0.36, 0.42),
            (118, 170, 0.50, 0.40),
        )
        for m in (-1, 1):
            for g0, g1, x, d in zones:
                w = g1 - g0
                gs.append(Gleam(rad(m * (g0 + w * x)) * rs + c0, rad(w) * rs * 0.20, d, -0.02, h + 0.02, 0.0012))
                gs.append(Gleam(rad(m * (g0 + w * (x + 0.30))) * rs + c0, rad(w) * rs * 0.055,
                                d * 0.62, h * 0.10, h * 0.86, 0.0010))
        p.gleam(gs)
        p.diaper(0.17, 0.0107)
        p.twill(0.022, 0.0012)
        for m in (-1, 1):
            # creases between the bones; the front stays smooth
            for g0, g1, _, _ in zones[1:]:
                for q in range(3 if g1 - g0 < 30 else 6):
                    v = 0.50 + 0.20 * r.normal()
                    v = min(0.86, max(0.16, v))
                    a, b = sorted(r.uniform(0.12, 0.88, 2))
                    b = max(b, a + 0.30)
                    o = 0.012 * r.normal()
                    arc = [pt(m * lerp(g0, g1, a), v), pt(m * lerp(g0, g1, (a + b) / 2), v + o),
                           pt(m * lerp(g0, g1, b), v + o * 0.4)]
                    p.fold(arc, 0.0030, 1 if r.random() < 0.5 else -1, r.uniform(0.30, 0.52),
                           grow=0.7, die=0.7, crease=0.45, lift=1.0, start=0.12)
            for g in bone:
                for o, sd in ((-0.0036, -1), (0.0036, 1)):
                    ls = [(x + o, y) for x, y in (pt(m * g, -0.02), pt(m * (g - 0.9), 0.5), pt(m * g, 1.02))]
                    p.fold(ls, 0.0016, sd, 0.95, grow=1.0, die=0.02, crease=1.0, lift=0.9, lost=2.0)
                    p.sew([(x - sd * 0.0011, y) for x, y in ls], col=DIM, on=0.0024, off=0.0010, w=0.00050)
        for sd in (-1, 1):
            guide = [pt(sd * 180 - sd * 4.6, v) for v in (-0.02, 1.02)]
            p.fold(guide, 0.0022, -sd, 0.9, grow=1.0, die=0.02, crease=1.0, lift=0.9, lost=2.0)
            p.sew([pt(sd * 180 - sd * 6.6, -0.02), pt(sd * 180 - sd * 6.6, 1.02)], col=DIM)
        fabric.cross_lacing(p, pt, [0.075 + 0.105 * k for k in range(9)], axis=180, half=2.9,
                            rise=0.080, width=0.0017, thread=BLACK, hole=(0.3, 0.00165))
        p.down(0.70, 0.0040)
        p.foot(0.70, 0.0040)
        fabric.seams(p, (-0.004, TAU * rs + 0.004), (0.0058, h - 0.0058), col=DIM)
        return Painted(top_tex.mat("top_corset_bk", p, BKK), p)

    def puff(fs: Folds, seed: int, side: str, h: float) -> Painted:
        """balloon sleeve: held at the shoulder seam and at the band. From the band the cloth rises in full pipes with a
        hook at their end, from the shoulder long folds sweep down and get lost on the balloon"""
        per = TAU * 0.055
        p = top_tex.Paint("puff" + side, 2048, 2048, per, h, wrap=True, seed=seed)
        r = np.random.default_rng(seed + 100)

        def along(f: Groove, stations: list[tuple[float, float]]) -> list[tuple[float, float]]:
            return [(f.at(v) + offset, v * h) for v, offset in stations]

        for k in range(5):
            u = per * (k + 0.5 + 0.25 * r.uniform(-1, 1)) / 5
            v = h * r.uniform(0.50, 0.62)
            ls = r.uniform(0.050, 0.075)
            sg = 1 if k % 2 else -1
            shade = [(u, v - ls * 0.5), (u + sg * 0.010, v - ls * 0.1), (u + sg * 0.013, v + ls * 0.30),
                     (u + sg * 0.004, v + ls * 0.52), (u - sg * 0.003, v + ls * 0.10), (u, v - ls * 0.5)]
            p.shade(top_tex.smooth(shade, n=60), 0.24, 0.0055)
        for k in range(7):  # long folds that sweep down the balloon
            u = per * (k + 0.5 + 0.30 * r.uniform(-1, 1)) / 7
            v0 = h * r.uniform(0.14, 0.30)
            v1 = h * r.uniform(0.58, 0.76)
            b = r.uniform(0.007, 0.015) * (1 if k % 2 else -1)
            sweep = [(u, v0), (u + b * 0.55, lerp(v0, v1, 0.35)), (u + b, lerp(v0, v1, 0.70)), (u + b * 0.75, v1)]
            p.fold(sweep, r.uniform(0.0085, 0.0135), 1 if k % 2 else -1, r.uniform(0.42, 0.68),
                   grow=0.45, die=0.85, crease=0.55, start=0.12)
        for f in fs.it:
            sd = 1 if r.random() < 0.5 else -1
            hook = sd * r.uniform(0.0035, 0.0060)
            if f.big == 2:
                lead = [(0.012, 0), (0.12, 0), (lerp(0.12, f.v0, 0.5), 0), (f.v0, hook * 0.8)]
                p.fold(along(f, lead), f.w * 1.05, sd, 0.80, grow=0.35, die=0.85, crease=0.80, start=0.003)
            elif f.big == 1:
                a, b = 1.005, f.v0 - 0.030
                lead = [(a, 0), (lerp(a, b, 0.35), 0), (lerp(a, b, 0.68), 0),
                        (lerp(a, b, 0.90), hook * 0.45), (b, hook * 1.35)]
                p.fold(along(f, lead), f.w * 1.10, sd, 1.0, grow=0.45, die=0.62, crease=1.0, roll=0.0016, start=0.001)
                echo = [(a, -sd * 0.0042), (lerp(a, b, 0.4), -sd * 0.0052), (lerp(a, b, 0.62), -sd * 0.0070)]
                p.fold(along(f, echo), 0.0050, -sd, 0.62, grow=0.5, die=0.9, crease=0.55, start=0.001)
            else:
                b = f.v0 - 0.012
                lead = [(1.005, 0), (lerp(1.0, b, 0.5), 0), (b, hook * 0.4)]
                p.fold(along(f, lead), f.w * 1.15, sd, 0.80, grow=0.5, die=0.85, crease=0.90, start=0.001)
        for k in range(26):
            u = per * (k + 0.5 + 0.4 * r.uniform(-1, 1)) / 26
            length = r.uniform(0.006, 0.014)
            fabric.tuck(p, r, u, h, h - length, (0.0004, 0.0012), 0.0030, 0.75, head=h + 0.001,
                        middle=h - length * 0.5, grow=0.5, die=0.9, crease=0.9, start=0.001)
            fabric.tuck(p, r, u + per / 52, 0, r.uniform(0.005, 0.012), (0.0004, 0.0010), 0.0026, 0.65,
                        head=-0.001, grow=0.5, die=0.9, crease=0.8, start=0.001)
        p.down(0.45, 0.0060)
        p.foot(0.72, 0.0050)
        return Painted(top_tex.mat("top_puff_iv" + side, p, replace(IVK, rim_depth=0.16)), p)

    def lower(fs: Folds, hw: F64, h: float, lace: float, seed: int, side: str) -> Painted:
        """fitted lower sleeve: open slit under the lacing with bound edges, gold cords above the cuff"""
        per = TAU * 0.030
        p = top_tex.Paint("lower" + side, 2560, 1792, per, h, wrap=True, seed=seed)
        r = np.random.default_rng(seed)
        cx = per * lace / TAU

        for k, f in enumerate(fs.it):
            sd = 1 if k % 2 else -1
            vs = np.linspace(f.v1 - (0.01 if f.v1 < 0.5 else -0.01), f.v0, 5)
            guide = [(f.u + f.sl * (v - f.v1) * 0.6 + (0.004 * sd if i == 4 else 0), v * h) for i, v in enumerate(vs)]
            p.fold(guide, f.w * 1.25, sd, 0.78, grow=0.4, die=0.85, crease=0.8, start=0.002)
        for v, a, b, am in (
            (0.30, -0.052, -0.020, 0.45),
            (0.47, 0.026, 0.058, 0.42),
            (0.60, -0.060, -0.028, 0.40),
            (0.72, 0.022, 0.050, 0.40),
        ):
            # rings where the arm turns
            ring = [(cx + a, v * h), (cx + (a + b) / 2, (v + 0.020) * h), (cx + b, (v + 0.004) * h)]
            p.fold(ring, 0.0052, 1, am, grow=0.6, die=0.9, crease=0.5, start=0.12)
        for contour in (
            [(-0.058, 0.10), (-0.046, 0.30), (-0.050, 0.62), (-0.060, 0.70), (-0.056, 0.40), (-0.058, 0.10)],
            [(0.036, 0.35), (0.044, 0.55), (0.040, 0.80), (0.032, 0.60), (0.036, 0.35)],
        ):
            p.shade(top_tex.smooth([(cx + u, h * t) for u, t in contour], n=50), 0.30, 0.0045)
        v = np.linspace(-0.01, 0.60, 24)
        w = np.interp(v, [0, 0.10, 0.50, 0.60], [hw[0] * 0.62, hw[0] * 0.60, hw[-1] * 0.52, 0.0006])
        e = np.stack([cx - w, v * h], 1)
        g = np.stack([cx + w, v * h], 1)
        p.shade(np.concatenate([e, g[::-1]]), 0.72, 0.0008)
        for q, sg in ((e, -1), (g, 1)):
            edge = np.concatenate([q[::4], q[-1:]])
            p.fold(edge, 0.0034, -sg, 1.0, grow=1.0, die=0.05, crease=1.0, lift=1.0, lost=2.0, start=0.001)
            for beside in (0.0022, 0.0042):
                p.sew(edge + np.array([sg * beside, 0]))
        x = cx + per * 0.5
        p.fold([(x, 0.0), (x + 0.001, h * 0.5), (x, h)], 0.0022, 1, 0.65,
               grow=1.0, die=0.05, crease=0.85, lift=0.8, lost=2.0)
        p.sew([(x - 0.0020, 0), (x - 0.0010, h * 0.5), (x - 0.0020, h)])  # seam along the inside of the arm
        for k in range(22):
            u = per * (k + 0.5 + 0.4 * r.uniform(-1, 1)) / 22
            fabric.tuck(p, r, u, 0, r.uniform(0.006, 0.013), (0.0003, 0.0010), 0.0022, 0.62,
                        head=-0.001, grow=0.5, die=0.9, crease=0.75, start=0.001)
        p.down(0.40, 0.0060)
        p.sew([(-0.004, h - 0.0055), (per + 0.004, h - 0.0055)])
        p.cord([(-0.004, h - 0.0083), (per + 0.004, h - 0.0083)], 0.0022, GOLDW)
        p.cord([(-0.004, h - 0.0126), (per + 0.004, h - 0.0126)], 0.0011, GOLDW)
        return Painted(top_tex.mat("top_lower_iv" + side, p, IVK), p)

    def band() -> Painted:
        """gathered band of collar and sleeve (.20 round, .025 high): pinched above and below, held by two rows of
        stitches"""
        p = top_tex.Paint("band", 3072, 400, 0.20, 0.025, wrap=True, seed=4)
        r = np.random.default_rng(4)

        p.down(0.62, 0.0026)
        p.foot(0.50, 0.0026)
        fabric.gathered_edge(p, r, (0, 0.198), 0.0, 1, (0.011, 0.0195), (0.0044, 0.0078),
                             head=-0.001, midpoint=0.45, jitter=(0.0003, 0.0007), width=(0.0022, 0.0034),
                             amp=(0.68, 0.95), grow=0.6, die=0.7, crease=0.95, start=0.001)
        fabric.gathered_edge(p, r, (0.0025, 0.198), 0.026, -1, (0.007, 0.0135), (0.0050, 0.0085),
                             jitter=(0.0003, 0.0006), width=(0.0020, 0.0030), amp=(0.55, 0.85),
                             grow=0.6, die=0.8, crease=0.85, start=0.001)
        fabric.seams(p, (-0.004, 0.204), (0.0042, 0.0060, 0.0205), on=0.0022, off=0.0012, pull=0.22, cross=0.16)
        return Painted(top_tex.mat("top_band_iv", p, IVK), p)

    def capelet(fd: Folds, gs: F64, q: F64, t: F64, motif: list[tuple[float, float, float]]) -> Painted:
        ux, uy = 0.34, 0.20
        d = np.linalg.norm(gs - gs[-1:], axis=2)
        qs = q[0]
        arc = np.linalg.norm(np.diff(gs, axis=1), axis=2).sum(1)
        p = top_tex.Paint("capelet", 4096, 2048, ux, uy, mx=float(arc[-1]) / ux, seed=12)
        ds = RegularGridInterpolator((t[:, 0], qs), d)

        def at(a: float, b: float) -> tuple[float, float]:
            return (float(np.clip(a, 0, 1)) * ux, uy - float(ds((np.clip(b, 0, 1), np.clip(a, 0, 1)))))

        r = np.random.default_rng(12)

        for k, f in enumerate(fd.it):
            sd = 1 if k % 2 else -1
            v = np.linspace(0.03, min(0.97, f.v0 * r.uniform(0.95, 1.12)), 6)
            b = 0.010 * r.normal()
            path = [at(f.at(a) + b * (a - 0.03) ** 2, a) for a in v]
            p.fold(path, f.w * ux * 1.55, sd, r.uniform(0.62, 0.90), grow=0.28, die=0.85, crease=0.80, start=0.003)
        for k in range(9):
            x = (k + 0.5 + 0.3 * r.uniform(-1, 1)) / 9
            # Net relief addresses these nine flutes by their position after the long folds.
            fabric.tuck(p, r, x, 1.0, r.uniform(0.62, 0.74), (0.006, 0.012), (0.007, 0.011), (0.30, 0.46),
                        project=at, side=1 if k % 2 else -1, grow=1.8, die=1.0, crease=0.35, start=0.001)
        for k in range(34):
            x = (k + 0.5 + 0.4 * r.uniform(-1, 1)) / 34
            fabric.tuck(p, r, x, 0.04, r.uniform(0.17, 0.40), (0.002, 0.005), (0.0030, 0.0050), (0.55, 0.85),
                        project=at, grow=0.5, die=0.9, crease=0.85, start=0.004)
        v = np.linspace(0, 1, 60)
        y = np.array([at(a, 0.16)[1] for a in v])
        p.shade(np.concatenate([np.stack([v * ux, y], 1), [(ux * 1.02, -0.01), (-0.02 * ux, -0.01)]]), 0.50, 0.0050)
        h = np.linspace(0, 0.20, 24)
        p.field(
            uu=np.array([0.0, ux]),
            w=uy - h[::-1],
            ds=np.repeat(h[::-1][:, None], 2, 1),
            al=np.array([0.0, float(arc[-1])]),
            jobs=TRIM,
        )
        pq = RegularGridInterpolator((t[:, 0], qs), gs)
        tv = np.linspace(0.2, 1, 200)
        for k, (a, h, rr) in enumerate(motif):  # sunbursts stay round on the cloth

            def on_sleeve(u: float, v: float) -> F64:
                return pq((float(np.interp(v, ds(np.stack([tv, np.full(200, u / ux)], 1))[::-1], tv[::-1])), u / ux))

            c = np.array([a * ux, h])
            e = 0.012
            ju = (on_sleeve(c[0] + e, c[1]) - on_sleeve(c[0] - e, c[1])) / (2 * e)
            jv = (on_sleeve(c[0], c[1] + e) - on_sleeve(c[0], c[1] - e)) / (2 * e)
            e2 = jv / np.linalg.norm(jv)
            e1 = ju - e2 * (ju @ e2)
            e1 /= np.linalg.norm(e1)
            ms = np.linalg.inv(np.array([[ju @ e1, jv @ e1], [ju @ e2, jv @ e2]]))
            w = 1.10 if k != 1 else 1.0
            p.flower(
                c=(c[0], uy - c[1]),
                r=rr,
                petals=13,
                rot=0.1 + 0.2 * k,
                seed=k,
                mat=np.array([[ms[0, 0] * w, -ms[0, 1]], [-ms[1, 0] * w, ms[1, 1]]]),
            )
        return Painted(top_tex.mat("top_capelet_iv", p, IVK), p)

    def cravat(uu: F64, vr: F64, d: F64, w1: Callable[[float], float], al: F64) -> Painted:
        """black silk neckcloth: a deep pleat in the middle, two crests that take the light, gold cords along the edges,
        an ear of wheat"""
        p = top_tex.Paint("cravat", 1792, 2304, 1.0, 1.0, base=JET, mx=0.090, my=0.118, seed=14)
        gs: list[Gleam] = []
        for m in (-1, 1):
            gs += [
                Gleam(0.090 * (0.5 + m * 0.235), 0.0062, 0.62, -0.01, 0.112, 0.0010),
                Gleam(0.090 * (0.5 + m * 0.135), 0.0026, 0.34, 0.012, 0.085, 0.0008),
                Gleam(0.090 * (0.5 + m * 0.40), 0.0034, 0.30, 0.020, 0.105, 0.0008),
            ]
        p.gleam(gs)
        for m in (-1, 1):
            fabric.fold_rows(p, [
                (0.045, 0, 0.012, 0.72, 0.0085, m, 1.0),
                (0.17, 0, 0.150, 0.66, 0.0052, -m, 0.80),
                (0.315, 0, 0.330, 0.86, 0.0060, m, 0.85),
                (0.43, 0, 0.445, 0.70, 0.0042, -m, 0.70),
                (0.09, 0, 0.078, 0.46, 0.0036, m, 0.7),
                (0.25, 0, 0.262, 0.40, 0.0036, -m, 0.6),
            ], [(0.45, 0.42)], axis=0.5, direction=m, start_y=-0.01,
               grow=0.75, die=0.62, crease=0.95, lift=1.0, start=0.002)
        p.diaper(0.15, 0.0098)
        p.twill(0.022, 0.0012)
        p.down(0.60, 0.0080)
        v = np.linspace(0.03, 0.93, 34)
        wd = np.array([w1(a) for a in v])
        for m in (-1, 1):
            e = np.stack([0.5 + m * 0.5 * (1 - 0.0050 / wd), v], 1)
            p.cord(e, 0.0014, GOLDW)
            p.sew(np.stack([0.5 + m * 0.5 * (1 - 0.0024 / wd), v], 1), col=DIM)
        k = np.where((uu > 0.5 - 0.5 * (1 - 0.0044 / 0.0445)) & (uu < 0.5 + 0.5 * (1 - 0.0044 / 0.0445)))[0]

        def between(q: int) -> tuple[float, float]:
            return (float(uu[k[0] + q]), float(uu[k[-1] - q]))

        p.field(uu, vr, d, al, [Trim("cord", 0.0060, 0.0019, GOLDW, 1)], [between(0)])
        p.field(uu, vr, d, al, [Trim("cord", 0.0100, 0.0012, GOLDW, 1)], [between(2)])
        p.field(uu, vr, d, al, [Trim("sew", 0.0028, 0.00050)], [(0, 1)])
        p.sprig((0.494, 0.862), 0.0285, SILK, -0.06, 6, np.diag([1 / 0.090, 1 / 0.118]))
        return Painted(top_tex.mat("top_cravat_bk", p, BKK), p)
