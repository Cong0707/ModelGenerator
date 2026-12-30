"""Silk work for the crown, temple ties and low nape bow. Draft in head-space mm."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy import cos, exp, pi, sin

if TYPE_CHECKING:
    import bpy
    from common.kinds import F64
    from common.rig import Ctx


class Silk(NamedTuple):
    face: bpy.types.Material
    lining: bpy.types.Material
    pinch: bpy.types.Material
    ink: str


def fabrics() -> tuple[Silk, Silk]:
    from common import bl, toon

    def bolt(name, light, shade, *, fold=None, blue=False, lustre=False):
        # A cool rather than grey half-light in the white returns. A tighter
        # reflection on the little blue bows preserves the pinched dark centre.
        tones = toon.Tones(half=(.16, .48), deep=(.31, (.73, .74, .93)), contact=.23, hug=.15)
        m = toon.toon(name, light, shade, threshold=.06, cast=.78, rim=.58, tones=tones, rim_depth=.008)
        if fold is not None and not m.get("tide_dart"):
            # Mix the warp tint upstream of both the cloth finish and silk
            # lobes. The narrow cold core stays inside the softer half-light.
            nt = bl.tree(m)
            b = toon.Builder(nt)
            value = b.n("ShaderNodeAttribute", attribute_name="tide_dart").outputs["Fac"]
            edge = b.ramp(value, .05, .70, 0., .59)
            core = b.ramp(value, .51, .99, 0., .41)
            amount = b.math("ADD", edge, core)
            for key, base, deep in (("Base", light, fold[0]), ("Shade", shade, fold[1])):
                b.link(b.mix(amount, toon.lin(base), toon.lin(deep)), nt.nodes["TOON"].inputs[key])
            m["tide_dart"] = 1
        finish = toon.Matter(thread=.085, pitch=.00041, grain=.016, grain_size=.00078,
                             form=.18, soft=.032, pen=.032, occ=.23, fuzz=.035, trans=.062)
        toon.finish(m, finish)
        if lustre and not m.get("silk"):
            toon.silk(m, wide="#A4D9F8" if blue else None, peak="#DEF7FF",
                      broad=.32 if blue else .052, narrow=.37 if blue else .075,
                      shade=.34, thread=.15, wave=.028, band=.125 if blue else .045)
            m["silk"] = 1
        return m

    pearl = Silk(bolt("tide_cap_batiste", "#F6F3FA", "#D6CEE4", fold=("#CEC4DD", "#ACA0C5"), lustre=True),
                 bolt("tide_cap_turn", "#EEEAF6", "#D4CDE1", fold=("#D7CFE6", "#B9AECF")),
                 bolt("tide_cap_pressed", "#EAE4F2", "#C2B9D4"), "#2E2944")
    blue = Silk(bolt("tide_knot_lagoon", "#6DB1DA", "#4778A7", fold=("#4475A2", "#334F7B"),
                     blue=True, lustre=True),
                bolt("tide_knot_delft", "#578FBF", "#375783"),
                bolt("tide_knot_pool", "#467CA9", "#334F7B"), "#161A35")
    return pearl, blue


def _charts(net, nc: int, nr: int, steps: int, ring: bool) -> F64:
    """Separate face, lining and rolled edge charts. Keep the knot closed only in 3D."""
    runs = nc if ring else nc - 1
    n = 2 * runs * (nr - 1)
    ids = net.faces[:n]
    u = net.col[ids] / runs
    if ring:
        u += (u.max(axis=1, keepdims=True) - u) > .5
    v = net.row[ids] / (nr - 1)
    inside = net.mat[:n, None] == 1
    charts = [np.stack((.02 + .96 * u, np.where(inside, .49 + .43*v, .45 - .43*v)), -1)]
    # Turnover walks one perimeter, or the two independent edges of a closed sash.
    walks = (nc, nc) if ring else (2 * (nc + nr - 2),)
    for k, size in enumerate(walks):
        along = (np.arange(size)[:, None, None] + np.array([0, 0, 1, 1])) / size
        turn = (np.arange(steps)[None, :, None] + np.array([0, 1, 1, 0])) / steps
        xy = np.broadcast_arrays(.02 + .96*along, .94 + .03*k - .015*turn)
        charts.append(np.stack(xy, -1).reshape(-1, 4, 2))
    return np.concatenate(charts).reshape(-1, 2)


def sew(ctx: Ctx, name: str, silk: Silk, grid: F64, thickness: float | F64, *,
        line: float, reverse: bool = False, ring: bool = False, steps: int = 3,
        pressed: F64 | None = None, under: F64 | None = None, direction: F64 | None = None) -> None:
    """Finish a length × width mid-surface; rows run down a ribbon or around a knot.

    The common cutter takes the outside, not the mid-surface. Keeping paired
    courses is important at a return where the two layers both face the viewer.
    """
    from common.cloth_panels import Turnover, normals

    nc, nr = grid.shape[:2]
    thick = np.broadcast_to(thickness, (nc, nr))
    if reverse:
        grid, thick = grid[:, ::-1], thick[:, ::-1]
    ns = normals(grid, ring) if direction is None else np.broadcast_to(direction, grid.shape)
    outside = grid + ns * (.5 * thick[..., None])
    u, v = np.meshgrid(np.linspace(0., 1., nc, endpoint=not ring), np.linspace(1., 0., nr), indexing="ij")
    net = Turnover(rim=0., feather=0., steps=steps, allowance=0.).close(
        outside, outside, ns, u, v, thick, 1., ring=ring, ends=True,
    )
    uv = _charts(net, nc, nr, steps, ring)
    # Reserve the third slot for the actual selvage, never for isolated
    # quads on the display face. Turnover retains the original grid indices.
    count = 2 * (nc if ring else nc - 1) * (nr - 1)
    net.mat[count:] = 2
    obj = ctx.mesh(name, net.points * .001, net.faces, silk[:3], "head", uv=uv, mat_idx=net.mat,
                   outline=line * .001, line=silk.ink, fine=1, crease=0., normals="keep")
    if pressed is not None and obj is not None:
        from common import bl

        row = nr - 1 - net.row if reverse else net.row
        dye = pressed[net.col, row]
        if under is not None:
            inside = slice(nc*nr, 2*nc*nr)
            dye[inside] = under[net.col[inside], row[inside]]
        layer = bl.layer(bl.mesh(obj), "tide_dart", "FLOAT", "POINT")
        bl.fill(layer.data, "value", np.clip(dye, 0., 1.).astype(np.float32))


class Frame(NamedTuple):
    at: F64
    across: F64
    out: F64

    def point(self, reach: F64, depth: F64, height: F64) -> F64:
        return (self.at + self.across*reach[..., None] + self.out*depth[..., None]
                + np.array([0., 0., 1.])*height[..., None])


def _wrap(ctx: Ctx, name: str, fabric: Silk, frame: Frame, *, nape: bool) -> None:
    """Run a narrow sash all the way around both folded ends; leave its sides open."""
    a, q = np.meshgrid(np.linspace(0., 2*pi, 40, endpoint=False), np.linspace(-1., 1., 19), indexing="ij")
    c, s = cos(a), sin(a)
    width, radius, height = (6.45, 8.25, 6.7) if nape else (2.86, 4.38, 3.91)
    # Under tension the centre flattens and each selvage rears up. Bias the
    # diagonal press line so that it vanishes before reaching the far edge.
    tuck = exp(-((q + .27 - .36*s) / .21)**2) * (.5 + .5*c)
    welt = exp(-((abs(q) - .86) / .15)**2)
    bulk = 1. - .066*tuck + .063*welt - .052*q**4 + .028*cos(3*a + 2*q)
    x = width * (q*(1. + .107*s*s - .032*s) + .115*s - .077*c*s)
    depth = radius * bulk * c * (1. + .34*s*s)
    # The hidden return reaches the hair at the nape or doubles around the
    # foot of the bias band at the fin seat, without inflating the front.
    depth -= (2.2 if nape else 6.62)*np.minimum(c, 0.)**2
    z = height * bulk * s * (1. + .38*c*c) + .24*q
    seam = frame.point(x, depth, z)
    reverse = frame.out[1] * frame.across[0] > 0.
    sew(ctx, name, fabric, seam, .84 if nape else .51, line=.46 if nape else .38,
        reverse=reverse, ring=True, steps=4)


def _loop(ctx: Ctx, name: str, fabric: Silk, frame: Frame, wing: int, *, nape: bool) -> None:
    """One open loop. Travel from the pinch, over the rounded lip and back underneath.

    A teardrop depression belongs to the cloth on both runs, not to a flat
    decal. The returning lower selvage hangs below the near one in profile.
    """
    t, q = np.meshgrid(np.linspace(0., pi, 49), np.linspace(-1., 1., 25), indexing="ij")
    p, face = sin(t), cos(t)
    release = p*(1. - p)
    valley = (q - .068 + .24*release*wing - .12*p) / (.18 + .12*p)
    hollow = exp(-valley**2)
    shoulder = exp(-((q + .42 + .15*p) / .32)**2)
    crease = (1.24*shoulder - 2.34*hollow + .82*(1. - q*q)) * (4.*release)**.83
    pressed = exp(-((p - .31)/.29)**2 - (.92*valley)**2) * (1. + .25*face)
    if nape:
        # The nape loops drop away from the centre, with a diagonal outer
        # cut. The raised bridge leaves space for both tails against the hair.
        w = 4.35 + (8.3 + .44*wing)*p*(1.34 - .34*p)
        slope = .10 + .65*p
        reach = 3.4 + (30.8 + .48*wing - 1.52*q**6)*p + q*w*sin(slope)
        z = -8.2*p - (14.6 - .72*wing)*p*p + q*w*cos(slope) - 1.8*p*(1. - face)
        depth = 5.85*p + face*(2.25 + 6.15*p - .92*q**2*p + 1.16*crease) + 1.38*q*p
        depth += 2.55*(1. - face)*(4.*release)
        reverse = wing < 0
    else:
        # Swept towards the fin on one side; the inner run bends around the
        # temple instead of continuing straight through the cap and crown.
        w = 2.38 + (8.35 - .40*wing)*p*(1.59 - .59*p)
        reach = 1.23 + (19.5 - 2.05*q**6 + .67*q - .72*(1. - q*q)**5)*p
        reach -= (1. - face)*release*(1.6 - .62*q)
        z = q*w + p*(.34 + 1.09*wing) - (.91 - .81*q)*p*(1. - face)
        depth = face*(1.28 + 6.28*p - .75*q*q*p + .86*crease) + .86*q*p
        if wing < 0:
            depth += 6.25*p*p + 14.6*release
        reverse = frame.across[0] * wing > 0.
    leaf = frame.point(wing * reach, depth, z)
    sew(ctx, name, fabric, leaf, .73 if nape else .5, line=.52 if nape else .49,
        reverse=reverse, pressed=pressed)


def _fall(ctx: Ctx, name: str, pearl: Silk, side: int, *, nape: bool, long: bool) -> None:
    """Bias-cut tails. The gathering is concentrated where the tie grips them."""
    t, q = np.meshgrid(np.linspace(0., 1., 47), np.linspace(-1., 1., 19), indexing="ij")
    fan = t*(2. - t)
    bias = t**3 * (1. + .065*(1. - q*q))
    # A narrow descending valley opens into a larger, gently twisting belly.
    v = q + .21 - .30*t
    press = exp(-(v / .29)**2 - (t / .19)**2)
    roll = .68*exp(-((abs(q) - .87) / .14)**2)
    camber = (1. - q*q)*(.91 + .43*sin(2*pi*t + side)) + .25*roll
    # Compress both the wave and the stock inside the knot. The fold radius
    # must stay larger than half a ply even at the very narrow gathered end.
    open_out = 1. - exp(-10.*t)
    relief = camber + (1.14*cos(1.73*pi*v - 3*t) - 1.12*press) * exp(-7.*t)
    relief *= .22 + .78*open_out
    if nape:
        # Back view: screen left is +X. Measure stand-off against the actual
        # cut height, including the diagonal hem, not a single depth per row.
        half = 3.28 + (9.2 if long else 8.18)*(.67*fan + .33*t)
        dx = q*half
        x = 5.2 + (34.8 if long else 29.7)*t + 2.18*sin(pi*t) + dx
        drop = 2.2 + (158.3 if long else 121.7)*t - (10.25 if long else 10.75)*q*bias
        z = 1570. - drop
        y = 115.8 + .118*drop + .000953*drop**2 + relief + 2.6*fan
        y += .136*dx*sin(1.60*pi*t + .63*side) + 1.38*sin(2*pi*t)*fan
        reverse = side < 0
    else:
        # The forward tie is shorter and falls almost straight. The other
        # swings out and clears the fin before turning behind the first one.
        half = 1.98 + (5.06 if long else 4.64)*(.75*fan + .25*t)
        angle = (.98 if long else .84) + .15*t + .17*sin(1.63*pi*t + .23*side)
        dx, dy = q*half*cos(angle), q*half*sin(angle)
        root = 1. - exp(-7.2*t)
        if long:
            # A small outward kick just below the fin keeps the two plies
            # apart as the short tie rolls forward across the long one.
            x = 99.82 + 13.18*t + 1.34*sin(pi*t) + .89*side*t
            x += 2.65*(5.*t)**2 * exp(2. - 10.*t)
            x -= .42*exp(-((t-.014)/.060)**2)
            y = 6.1 - 7.1*root + 4.2*t - 1.9*sin(1.62*pi*t)
            drop = 1.8 + (83.6 - .52*side)*t - 4.35*q*bias
        else:
            x = 97.2 + 4.4*t + 1.08*sin(pi*t) - .67*side*t
            x -= 1.35*(3.4*t)**2 * exp(2. - 6.8*t)
            y = 9.25 - 22.35*(1. - exp(-13.8*t**2.21)) - 3.4*t + 1.14*sin(1.86*pi*t)
            drop = 1.45 + (56.75 + .55*side)*t - 3.52*q*bias
        x += dx + sin(angle)*relief
        y += dy - cos(angle)*relief
        z = 1584. - drop
        reverse = side > 0
    strip = np.stack((side*x, y, z), -1)
    stock = (.84 + .24*roll) * (.46 + .54*open_out)
    sew(ctx, name, pearl, strip, stock, line=.44, reverse=reverse, pressed=press)


def ties(ctx: Ctx, pearl: Silk, blue: Silk) -> None:
    back = Frame(np.array((0., 121., 1570.)), np.array((1., 0., 0.)), np.array((0., 1., 0.)))
    yaw = .61
    for side, end in ((1, "L"), (-1, "R")):
        tag = "tide_knot_temple_" + end
        ear = Frame(np.array((side*101., 7., 1584.)),
                    np.array((side*cos(yaw), sin(yaw), 0.)), np.array((side*sin(yaw), -cos(yaw), 0.)))
        _fall(ctx, tag + "_short", pearl, side, nape=False, long=False)
        _fall(ctx, tag + "_long", pearl, side, nape=False, long=True)
        _loop(ctx, tag + "_inner", blue, ear, -1, nape=False)
        _loop(ctx, tag + "_outer", blue, ear, 1, nape=False)
        _wrap(ctx, tag + "_wrap", blue, ear, nape=False)
        _fall(ctx, "tide_knot_nape_tail_" + end, pearl, side, nape=True, long=side > 0)
        _loop(ctx, "tide_knot_nape_loop_" + end, pearl, back, side, nape=True)
    _wrap(ctx, "tide_knot_nape_wrap", pearl, back, nape=True)
