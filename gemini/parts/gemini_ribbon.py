from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Back lacing, turned bow and the skirt trains with their own suspended ornaments."""

    from common import ribbon_surface as ribbon
    from common import toon, top_relief
    from common.bl import tree
    from common.body import CLOTH_CLEARANCE, surface, weights
    from common.cloth_panels import radial_pair
    from common.kinds import F64, Ints
    from common.ornament import Plane
    from common.rig import Ctx
    from common.sweep import ring_grid
    from common.top_geo import ss
    from .gemini_accessories import star
    from .gemini_top import back_anchors

    import bpy
    import numpy as np
    from numpy import pi, sin


    type Fabrics = tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material]

    def _sew(ctx: Ctx, name: str, mats: Fabrics, p: F64, depth: float | F64, dye: Ints, *,
             face: int = 1, line: float = .00044, fitted: bool = False, tuck: bool = False) -> None:
        """Turn the edge and bind on the unstrained pattern before setting the seam."""
        ns = None if fitted else np.broadcast_to(np.array((0., 1., 0.)), p.shape)
        cloth = top_relief.cloth(p, depth, out=face, ns=ns, c=1, ring=(90,) if fitted else ())
        ids = np.zeros(len(cloth.m), int)
        ids[cloth.m == 0] = dye.ravel()
        binding = [(bone, np.flatnonzero(w > 0), w[w > 0]) for bone, w in weights(cloth.v).items() if np.any(w > 0)]
        vertices = cloth.v
        if tuck:
            paper = vertices.astype(np.float32).astype(float) * 1000.
            vertices = ribbon.graded_shift(paper, (1176., 1191.), (4.33, -.24, -.48), mirror=0) * .001
        _ = ctx.mesh(name="gm_ribbon_" + name, v=vertices, fs=cloth.f, mats=mats, weights=binding,
                     uv=cloth.u, mat_idx=ids, outline=line, line="#2A214E", fine=1, crease=0, normals="keep")

    def _lace(ctx: Ctx, mats: Fabrics, upper: F64, lower: F64) -> None:
        # Width is sampled in angular columns, not a straight chord across the back.
        q, t = ribbon.cut(10, 56)
        z = 1.312 + (upper[2] - .019 - 1.312)*t
        outer = CLOTH_CLEARANCE + .0036 + .0051*ss(1.229, 1.206, z)
        dye = ribbon.braid(t, (1, -2), ground=0, thread=2)
        for s, label in ((1, "L"), (-1, "R")):
            # A short bridge at the crossover, not an extra gap over the whole back.
            mid = s*(.75 - 1.11*t - .075*sin(pi*t))
            bridge = .0032*ss(.24, .10, abs(mid)) if s > 0 else 0.
            a = pi - mid - .088*q
            p = surface(a, z, outer + bridge + .00045*(1-q*q))
            _sew(ctx, "cross_" + label, mats, p, .00115, dye, fitted=True, line=.00031)

        q, t = ribbon.cut(12, 24)
        z = upper[2] + (lower[2] - upper[2])*t
        p = surface(pi - .077*q, z, CLOTH_CLEARANCE + .0087 + .0003*(1-q*q))
        dye = ribbon.braid(t, (5, 6), ground=0, thread=2)
        _sew(ctx, "rail", mats, p, .00125, dye, line=.00028, fitted=True)

    def _width(dz: F64) -> F64:
        return .0127 + .0022*(dz/.017)**2

    def _knot(ctx: Ctx, mats: Fabrics, c: F64) -> None:
        # Rolled band over the pinched ends. The gold four-point is woven through
        # the centre, not a single polygon in front of the body.
        q, t = ribbon.cut(36, 44)
        h = 1-2*t
        dz = h*(.018 - .0015*q**6)
        x = q*_width(dz)
        fullness = np.sqrt((1-.93*q**4)*(1-.87*h**4))
        y = .020 + .014*fullness + .0009*sin(2*pi*t + .7*q)
        p = c + np.stack((x, y, dz), -1)
        star = (abs(q)/.68)**.62 + (abs(h)/.74)**.62
        dye = np.where(((abs(q) > .79) & (abs(q) < .91)) | (star < 1.), 2, 0)
        _sew(ctx, "knot", mats, p, .028*fullness, dye[:-1, :-1], line=.00034)

    def _wing(ctx: Ctx, mats: Fabrics, c: F64, s: int, label: str) -> None:
        # A narrow pinched throat, one broad roll and two subsidiary pleats that
        # open into a rounded outer fold. Profile thickness falls to the free edge.
        q, t = ribbon.cut(36, 32)
        height = ribbon.flared_width(t, .009, .020, open_at=.84, taper=(.83, .003))
        dz = q*height + (.011 + .0015*s)*t - .002*sin(pi*t)
        x = _width(dz)*(1-t) + (.079 - .006*q**4)*t + .00095
        depth = .0026 + .019*sin(pi*t)**.84 * (1 - .88*q**4)
        valley = np.exp(-((q - .16 + .25*t)/.22)**2)
        fold = .004*sin(pi*t) * (1. - .52*t) * (sin(2*pi*q + .6*t) - 1.15*valley)
        y = .020 + .5*depth + fold + .0025*sin(pi*t) - .006*t*t + .003*q*t
        p = c + np.stack((s*x, y, dz), -1)
        dye = ribbon.braid(t, (1, -2), ground=1, thread=2)
        dye[-2:, :] = 0
        _sew(ctx, "loop_" + label, mats, p, depth, dye, face=s, line=.00052)

    def _tail(ctx: Ctx, mats: Fabrics, c: F64, s: int, label: str) -> None:
        q, t = ribbon.cut(24, 40)
        width = ribbon.flared_width(t, .004, .009, open_at=.45, taper=(.68, .0025))
        cut = ribbon.mitre(q, width, skew=.005, notch=.011)
        x = .010 + .036*t + .017*sin(pi*t)**2 + cut.across
        y = .0076 - .006*ss(.1, .53, t) + .010*ss(.51, 1., t) + .0025*t*(1-q*q)
        dz = -.008 - (.076 + .003*s)*t + cut.notch*t**5 + cut.bias*t
        p = c + np.stack((s*x, y, dz), -1)
        dye = ribbon.braid(t, (1, -2), ground=0, thread=2)
        dye[-2, :] = 2
        _sew(ctx, "tail_" + label, mats, p, .0018, dye, face=s, line=.00042, tuck=True)

    def build(ctx: Ctx) -> None:
        indigo = toon.toon("gm_ribbon_indigo", "#4C4B99", "#29285E", spec=.10, spec_col="#BFCBFF", rim=.40)
        violet = toon.toon("gm_ribbon_violet", "#A56BE0", "#65429B", spec=.10, spec_col="#E7D8FF", rim=.42)
        gold = toon.gold("gm_ribbon_gold", stops=[(0., "#93614E"), (.35, "#D6A176"), (.52, "#FFF0CC"),
                                                   (.75, "#D89B73"), (1., "#FFF6D8")])
        mats = (indigo, violet, gold)
        upper, lower = back_anchors()
        c = .5*(upper + lower)
        _lace(ctx, mats, upper, lower)
        _knot(ctx, mats, c)
        for s, label in ((1, "L"), (-1, "R")):
            _wing(ctx, mats, c, s, label)
            _tail(ctx, mats, c, s, label)


    # A single hem allowance travels with both layers. At the last row the
    # easing is saturated: fit the setting and its wire to this final edge.
    def _plies(mid: F64, half: F64, stop: float, take: float, depth: float) -> F64:
        pair = (np.stack((mid + half, mid - half)) * .001).astype(np.float32)
        return ribbon.graded_shift(pair.astype(float) * 1000., (939., stop), (-take, -depth, 0.), mirror=0) * .001


    def _sail(side: int, seed: F64, axis_y: float) -> tuple[F64, Ints, F64, F64]:
        """A sewn radial yoke releases into a bias-cut silk panel. Draft in millimetres."""
        join, bail = (14, 32), 28
        if seed.shape != (join[1], 53, 3):
            raise ValueError("the sail needs the fitted waist through the last radial lining row")
        span = seed.shape[1] - 1
        u, v = ribbon.cut(span, span, across=(0., 1.))
        # Winding and radial offset reverse together. Keep the sampled waist
        # at bind precision, including the layer difference up to v=.60.
        face, back = radial_pair(seed, axis_y, -.0024 * side).astype(np.float32).astype(float) * 1000.
        yoke, allowance = (face + back) * .5, (face - back) * (.5 * side)
        if side < 0:
            yoke[..., 1] += 24. * ss(.10, .30, v[:len(seed)]) * (1. - ss(0., .54, u[:len(seed)]))

        t = np.clip((v - .32) / .68, 0., 1.)
        turn = ss(.31, 1., t)
        outer = 252. + 31.*t + 13.*sin(pi*t**1.5)**2
        inner = 85. + 68.*t + 5.*t*t
        x = outer*(1. - u) + inner*u + 5.*sin(pi*u)
        edge = 67. + (43. if side > 0 else -66.)*turn
        fold = 171. + 20.*sin(pi*t) - (72. if side > 0 else 139.)*turn
        y = edge*(1. - u) + fold*u + 21.*sin(pi*u)*(1. - .58*t) + (6. + 5.*t)*sin(pi*(2.85*u + .48*t))
        if side < 0:
            y += 95.*turn*(1. - ss(0., .53, u))
        hem = 765. - 137.*u**1.6 - 3.*side + 4.*sin(2.*pi*u)
        free = np.stack((side*x, y, 1069.*(1. - v) + hem*v), axis=-1)
        mid = ribbon.matched_loft(yoke, free, join, relax=.25*ss(.10, .24, v), passes=12)
        down, across = np.gradient(mid, axis=(0, 1))
        normal = side * np.cross(down, across)
        normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-9)
        half = normal * (1.2 - .42*t)[..., None]
        half[:len(seed)] = allowance + (half[:len(seed)] - allowance) * ss(.29, .60, v[:len(seed)])[..., None]
        layers = _plies(mid, half, stop=785., take=3.5, depth=7.)

        # The return has an iris facing. The stepped braid crosses both
        # plies, including the vertical run directly over the suspension.
        dye = np.zeros((2, span, span), int)
        dye[1, :, bail:] = dye[1, -3:, :] = 1
        dye[:, :, (0, bail - 1, -1)] = 2
        dye[:, -4, :bail] = dye[:, -1, bail:] = 2
        cut = np.cross(mid[-1, bail + 1] - mid[-1, bail - 1], half[-1, bail])
        return layers, dye, layers[:, -1, bail].mean(axis=0), -cut[:2] / cut[2]


    def _comet(side: int) -> tuple[F64, Ints, F64]:
        """Centre, half-width (mm) and opening angle through four joined spans."""
        left = side > 0
        y, h = (129., 566.) if left else (192., 571.)
        rail, width = ribbon.rolled_rail((
            (130.7, -38, 1042.7, 3, 1), (202, -29, 1023, 5.8, 2), (196, 24, 1010, 5.8, 4),
            (215, 37, 974, 6.7, 4), (225.7, 44.3, 953.75, 7.2, 4),
            (225, 25 if left else 24, 904, 9, 12), (241, 22 if left else 18, 856, 14.5, 30 if left else 25),
            (271.3, 16.3 if left else 6.6, 765, 24.9, 64 if left else 51),
            (375, y - 16, 690, 30.5, 75 if left else 60), (373, y, 626, 31.5, 60),
            (372.2, y + 6.4, 600.4, 31.9, 54 if left else 60), (353, y, h + 11, 14, 42), (353, y, h, 2.5, 38),
        ), (12, 13, 22, 9), reference=(0., 1., 0.))
        u = np.linspace(-1., 1., 15)[None, :]
        mid = rail.surface(width*u, -.095*width*u*u, np.zeros_like(u))
        layers = _plies(mid, .9*rail.normal[:, None], stop=601., take=2.2, depth=5.)
        layers[..., 0] *= side
        dye = ribbon.braid(mid, (1, -2), ground=(0, 2), thread=1)
        return layers, dye, layers[:, -1, mid.shape[1] // 2].mean(axis=0)


    def _silks() -> list[bpy.types.Material]:
        """The same two woven materials on both sides; no camera-space colour."""
        fabrics = []
        for name, lit, dark in (
            ("V8_Sail_Indigo", ("#30294E", "#373061", "#46427C", "#524D87"), ("#2B2144", "#302751", "#3D376A", "#474276")),
            ("V8_Sail_Iris", ("#362756", "#483774", "#6353A3", "#A96BDF"), ("#2D204D", "#403264", "#5B489A", "#895BC4")),
        ):
            mat = toon.toon(name, lit[0], dark[0], cast=.55, rim=.25, spec=.026,
                            tones=toon.Tones(half=(.28, .58), contact=.28, deep=(.16, (.60, .52, .72))))
            fabrics.append(mat)
            nt = tree(mat)
            group = nt.nodes["TOON"]
            if group.inputs["Base"].is_linked:
                continue
            b = toon.Builder(nt)
            u, v, _ = b.sep(b.uv())
            hem = b.math("ADD", v, b.math("MULTIPLY", .055, b.math("SINE", b.math("MULTIPLY_ADD", u, 7.1, .43))))
            for channel, colors in (("Base", lit), ("Shade", dark)):
                b.link(toon.color_ramp(nt, hem, list(zip((.08, .45, .78, 1.), colors, strict=True))), group.inputs[channel])
        return fabrics


    def _drop(ctx: Ctx, name: str, pin: F64, side: int, gauge: float, gap: float,
              rx: float, rz: float, yaw: float, slope: F64 | None = None) -> tuple[F64, F64]:
        """Set both pieces from a local jewel blank, with a plumb wire to the seam above."""
        tilt = side * yaw * pi / 180.
        up = np.array((0., 0., 1.))
        top = pin - gap * up
        pivot = top - rz * up
        plane = Plane.rolled(pivot, (sin(tilt), -np.cos(tilt), 0.))

        def mount(rim: F64, gem: F64) -> tuple[F64, F64]:
            # X/Z are the radial axes of the blank, -Y its depth. The first
            # halo course, not the centre of the crystal, is the datum.
            def place(xyz: F64) -> F64:
                x, y, z = xyz.T
                return plane.pt(x * (rx/gauge), z * (rz/gauge), (rim[0, 1] - y) * (rx/gauge))
            return place(rim), place(gem)

        # The blank radius selects its facet count, claw gauge and setting depth.
        star(ctx, name, (0., 0., 0.), gauge, "hips", transform=mount)
        start = pin - (.00044 if slope is not None else .0002) * up
        centers = np.stack((start, top + .0002 * up))
        wire = ring_grid(centers, np.array((0., -1., 0.)), np.array((-1., 0., 0.)), np.arange(6) * (pi/3.), .0011)
        if slope is not None:
            wire[0, :, 2] += (wire[0, :, :2] - pin[:2]) @ slope
        return wire, pivot - rz * up


    def trains(ctx: Ctx, side: int, seed: F64, axis_y: float, m, emit) -> list[F64]:
        """Draft both panels, returning their three wire islands to the shared skirt loom."""
        label = "L" if side > 0 else "R"
        layers, dye, pin, slope = _sail(side, seed, axis_y)
        emit(ctx, "sk_swallow." + label, layers, [*_silks(), m.gold, m.violet, m.blue], dye,
             inward=side < 0, line=.0018)
        first, _ = _drop(ctx, "sk_star_swallow." + label, pin, side, .0285 if side > 0 else .025,
                         .006, .037, .042, 28., slope)
        layers, dye, pin = _comet(side)
        emit(ctx, "sk_comet." + label, layers, [m.space, m.gold, m.navy], dye, inward=side < 0, line=.0013)
        name = "sk_star_comet_" + label
        second, below = _drop(ctx, name + "_tip", pin, side, .013 if side > 0 else .0125, .004, .018, .021, 27.)
        third, _ = _drop(ctx, name + "_drop", below, side, .028 if side > 0 else .0265, .015, .045, .050, 29.)
        return [first, second, third]
