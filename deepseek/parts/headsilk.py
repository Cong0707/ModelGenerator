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
        tones = toon.Tones(half=(.19, .53), deep=(.26, (.77, .75, .93)), contact=.22, hug=.15)
        m = toon.toon(name, light, shade, threshold=.055, cast=.76 if blue else .66,
                      rim=.58, tones=tones, rim_depth=.008)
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

    pearl = Silk(bolt("tide_cap_batiste", "#FCF9FD", "#E5DDEC", fold=("#DCD0E5", "#B0A1C6"), lustre=True),
                 bolt("tide_cap_turn", "#F4EFF9", "#DED5E8", fold=("#D8CDE6", "#B4A9CC")),
                 bolt("tide_cap_pressed", "#EBE4F2", "#C8BEDA"), "#302942")
    blue = Silk(bolt("tide_knot_lagoon", "#65ABD6", "#4578A9", fold=("#3F6F9C", "#314974"),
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
    width, radius, height = (6.7, 8.75, 6.9) if nape else (3.18, 4.65, 4.13)
    # Under tension the centre flattens and each selvage rears up. Bias the
    # diagonal press line so that it vanishes before reaching the far edge.
    tuck = exp(-((q + .27 - .36*s) / .21)**2) * (.5 + .5*c)
    welt = exp(-((abs(q) - .86) / .15)**2)
    bulk = 1. - .066*tuck + .063*welt - .052*q**4 + .028*cos(3*a + 2*q)
    x = width * (q*(1. + .107*s*s - .032*s) + .115*s - .077*c*s)
    # The hidden return reaches the hair at the nape or doubles around the
    # foot of the bias band at the fin seat, without inflating the front.
    oval = bulk * c * (1. + .34*s*s)
    if nape:
        # Shorten the radius on the hair side and lean away from the crown.
        depth = 2.48 + (radius - 2.48)*oval + 1.15*s
    else:
        depth = radius*oval - 6.35*np.minimum(c, 0.)**2
    z = height * bulk * s * (1. + .38*c*c) + .24*q
    seam = frame.point(x, depth, z)
    reverse = frame.out[1] * frame.across[0] > 0.
    sew(ctx, name, fabric, seam, .84 if nape else .51, line=.46 if nape else .38,
        reverse=reverse, ring=True, steps=4, pressed=.36*tuck + .13*welt)


def _loop(ctx: Ctx, name: str, fabric: Silk, frame: Frame, wing: int, *, nape: bool) -> None:
    """One open loop. Travel from the pinch, over the rounded lip and back underneath.

    A teardrop depression belongs to the cloth on both runs, not to a flat
    decal. The returning lower selvage hangs below the near one in profile.
    """
    t, q = np.meshgrid(np.linspace(0., pi, 49), np.linspace(-1., 1., 25), indexing="ij")
    p, face = sin(t), cos(t)
    release = p*(1. - p)
    valley = (q - .068 + .32*release*wing - .15*p) / (.19 + .16*p)
    hollow = exp(-valley**2)
    shoulder = exp(-((q + .42 + .15*p) / .32)**2)
    crease = (1.24*shoulder - 2.34*hollow + .82*(1. - q*q)) * (4.*release)**.83
    pressed = exp(-((p - .35)/.31)**2 - (.92*valley)**2) * (1. + .25*face)
    pressed += .32*exp(-((q + .62 - .28*p)/.16)**2 - ((p - .24)/.37)**2)
    if nape:
        # The nape loops drop away from the centre, with a diagonal outer
        # cut. The raised bridge leaves space for both tails against the hair.
        w = 4.35 + (9.2 + .37*wing)*p*(1.48 - .48*p)
        slope = .10 + (.66 + .036*wing)*p
        reach = 3.4 + (30.5 + .64*wing - 1.86*q**6)*p + q*w*sin(slope)
        z = -6.2*p - (16.2 - .98*wing)*p*p + q*w*cos(slope) - 2.1*p*(1. - face)
        # Lift a soft roll above the tucked end and twist its outer corner
        # back down. The underside returns towards the back comb, not through it.
        ridge = 6.9*p + 2.58*(4.*release) + (1.36 + .51*wing)*q*p
        ridge += 1.94*(1. - p)**2
        opening = 2.35 + (6.15 - q*q)*p + 1.12*crease - 1.05*(4.*release)
        depth = ridge + face*opening
        reverse = wing < 0
    else:
        # Swept towards the fin on one side; the inner run bends around the
        # temple instead of continuing straight through the cap and crown.
        w = 2.38 + (9.17 - .28*wing)*p*(1.49 - .49*p)
        extent = 21.8 if wing > 0 else 18.9
        reach = 1.23 + (extent - 2.16*q**6 + .84*q - .50*(1. - q*q)**5)*p
        reach -= (1. - face)*release*(1.6 - .62*q)
        z = q*w + p*(.61 + 2.21*wing) - (1.29 - .78*q)*p*(1. - face)
        depth = face*(1.28 + 6.65*p - .82*q*q*p + .86*crease) + 1.24*q*p
        if wing < 0:
            # Bend out around the side locks instead of burying the return
            # inside them. Both plies travel together; the opening is unchanged.
            depth += 14.3*p*p + 22.5*release
        reverse = frame.across[0] * wing > 0.
    leaf = frame.point(wing * reach, depth, z)
    sew(ctx, name, fabric, leaf, .73 if nape else .5, line=.52 if nape else .49,
        reverse=reverse, pressed=pressed)


def _fall(ctx: Ctx, name: str, pearl: Silk, side: int, *, nape: bool, long: bool) -> None:
    """Bias-cut tails. The gathering is concentrated where the tie grips them."""
    t, q = np.meshgrid(np.linspace(0., 1., 47), np.linspace(-1., 1., 19), indexing="ij")
    fan = t*(2. - t)
    bias = t**3 * (1. + .095*(1. - q*q))
    # A tuck travels across the grain before it opens up. Its half-light
    # follows this same fold, not a second painted crease on the cut edge.
    phase = (1. if long else -1.)*1.54*pi*t + .48*side
    v = q + .21 - .34*t + .24*sin(phase)*fan
    press = exp(-(v / (.26 + .35*t))**2 - (t / .23)**2)
    roll = .68*exp(-((abs(q) - .87) / .14)**2)
    camber = (1. - q*q)*(1.28 + .73*sin(phase)) + .24*roll
    belly = exp(-((v - .25)/.57)**2)*sin(pi*t)**2
    # Compress both the wave and the stock inside the knot. The fold radius
    # must stay larger than half a ply even at the very narrow gathered end.
    open_out = 1. - exp(-10.*t)
    relief = camber - 1.32*belly + (1.24*cos(1.73*pi*v - 3*t) - 1.16*press)*exp(-5.6*t)
    relief *= .22 + .78*open_out
    if nape:
        # Back view: screen left is +X. Measure stand-off against the actual
        # cut height, including the diagonal hem, not a single depth per row.
        half = 3.28 + (10.2 if long else 8.85)*(.57*fan + .43*t)
        dx = q*half
        x = 5.2 + (32.8 if long else 26.8)*t + 1.75*sin(pi*t) + dx
        x += 2.2*fan*sin(phase) + 1.65*(1. - q*q)*t**4
        drop = 2.2 + (173.2 if long else 132.7)*t - (11.5 if long else 11.9)*q*bias
        drop += 1.18*(1. - q*q)*t**4
        z = 1570. - drop
        # Past the neck the locks billow out more quickly. Curve away from
        # the half-up section, then float across the low crest of that wave.
        y = 115.8 + 1.62*exp(-drop/18.) + .126*drop + .00052*drop**2
        y += .00195*np.maximum(drop - 86., 0.)**2
        y += 1.44*relief + 3.09*fan + .19*dx*sin(phase) + 1.86*sin(2*pi*t)*fan
        reverse = side < 0
    else:
        # The forward tie is shorter and falls almost straight. The other
        # swings out and clears the fin before turning behind the first one.
        half = 1.98 + (7.12 if long else 6.76)*(.71*fan + .29*t)
        angle = (.98 - .116*t if long else .84 - .03*t) + .16*sin(1.63*pi*t + .23*side)
        dx, dy = q*half*cos(angle), q*half*sin(angle)
        root = 1. - exp(-7.2*t)
        if long:
            # A small outward kick just below the fin keeps the two plies
            # apart as the short tie rolls forward across the long one.
            x = 103. + 17.12*t + 1.38*sin(pi*t) + 1.19*side*t
            swing = (4.*t)**2 * exp(2. - 8.*t)
            x += 4.68*swing
            y = 6.1 - 8.8*root + 7.7*t - 2.1*sin(1.62*pi*t) + 1.2*swing
            drop = 3.45 + (100.95 - .89*side)*t - 4.55*q*bias
        else:
            x = 97.2 + 9.96*t + 1.52*sin(pi*t) - .67*side*t
            y = 9.25 - 22.35*(1. - exp(-13.8*t**2.21)) - 1.3*t + 1.14*sin(1.86*pi*t)
            drop = 1.45 + (68.45 + .81*side)*t - 3.32*q*bias
        x += dx + sin(angle)*relief
        y += dy - cos(angle)*relief
        z = 1584. - drop
        reverse = side > 0
    strip = np.stack((side*x, y, z), -1)
    stock = (.84 + .24*roll) * (.46 + .54*open_out)
    dye = .93*press + .28*belly + .12*roll*open_out
    sew(ctx, name, pearl, strip, stock, line=.44, reverse=reverse, pressed=dye)


def ties(ctx: Ctx, pearl: Silk, blue: Silk) -> None:
    back = Frame(np.array((0., 121., 1570.)), np.array((1., 0., 0.)), np.array((0., 1., 0.)))
    yaw = .61
    for side, end in ((1, "L"), (-1, "R")):
        tag = "tide_knot_temple_" + end
        ear = Frame(np.array((side*103.32, 7., 1584.)),
                    np.array((side*cos(yaw), sin(yaw), 0.)), np.array((side*sin(yaw), -cos(yaw), 0.)))
        _fall(ctx, tag + "_short", pearl, side, nape=False, long=False)
        _fall(ctx, tag + "_long", pearl, side, nape=False, long=True)
        _loop(ctx, tag + "_inner", blue, ear, -1, nape=False)
        _loop(ctx, tag + "_outer", blue, ear, 1, nape=False)
        _wrap(ctx, tag + "_wrap", blue, ear, nape=False)
        _fall(ctx, "tide_knot_nape_tail_" + end, pearl, side, nape=True, long=side > 0)
        _loop(ctx, "tide_knot_nape_loop_" + end, pearl, back, side, nape=True)
    _wrap(ctx, "tide_knot_nape_wrap", pearl, back, nape=True)
