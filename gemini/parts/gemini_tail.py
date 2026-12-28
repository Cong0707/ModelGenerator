from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini V6 tail: one closed, soft-clumped fur coat seated on the live sacrum,
    resolved by a 2K procedural fuzz atlas.  No overlay hairs or tufts are added, so
    the silhouette stays clean and the only surface cannot fold or cross itself.  The
    18-link hips-driven chain, its name and the weights convention are unchanged; all
    geometry is regenerated from the analytic body surface and the spine curve."""

    from math import pi
    from typing import Final

    from common import hairlock, toon
    from common.rig import Ctx, Faces, Weights
    from common import body as gemini_body
    from common.bl import tree
    from common.kinds import F64, Point

    import bpy
    import numpy as np

    # Sacrum, bound vent, back-hair valley, then the screen-left hook of the portrait.
    # Nodes 0..3 are replaced at build time by a seat on the live sacrum plus a flat
    # launch through the skirt funnel (gemini_body.surface); nodes 4..6 are lifted
    # a few millimetres so the axis stays centred in that funnel.  The hook from the
    # back-hair valley to the tip is the original V5 S curve.
    _SPINE: Final[tuple[Point, ...]] = (
        (0., .0556, .984), (0., .079, .975), (0., .104, .965), (0., .129, .957),
        (0., .155, .9535), (-.001, .189, .9545), (-.009, .225, .935),
        (-.024, .263, .890), (-.045, .302, .834), (-.074, .338, .779),
        (-.115, .370, .723), (-.169, .386, .667), (-.228, .380, .610),
        (-.281, .354, .551), (-.307, .321, .492), (-.287, .296, .434),
        (-.247, .275, .381), (-.206, .263, .335), (-.184, .264, .290),
        (-.190, .278, .250), (-.214, .299, .222), (-.246, .316, .213),
    )
    _SEAT_Z: Final[float] = .9535
    _SEAT_OFFSET: Final[float] = .0038
    _LAUNCH_ARC: Final[float] = .020
    _RADIUS: Final[hairlock.Table] = (
        (0., .0158), (.035, .0172), (.070, .0190), (.115, .0222), (.17, .0250),
        (.26, .0330), (.38, .0425), (.52, .0500), (.64, .0550), (.74, .0580),
        (.82, .0580), (.875, .0535), (.915, .0445), (.948, .0315), (.972, .0190),
        (.988, .0090), (1., 0.),
    )
    _LINKS: Final[int] = 18
    _STEPS: Final[int] = 19      # rings per link: 18 * 19 = 342 rings, 19 chain nodes
    _ROWS: Final[int] = _LINKS * _STEPS
    _COLS: Final[int] = 96
    _FUZZ_SIZE: Final[int] = 2048
    _FUZZ_NAME: Final[str] = "GEMINI_TAIL_FUZZ_RGBA"


    def _back_y(x: F64, z: F64, offset: float) -> F64:
        """Back-torso surface height at the given (x, z), evaluated on the live
        gemini_body.surface: a short search in azimuth around a=pi, interpolated in x."""
        x0 = np.asarray(x, float)
        z0 = np.asarray(z, float)
        xr = np.atleast_1d(x0).ravel()
        zr = np.broadcast_to(z0, xr.shape).ravel()
        # azimuth descending from pi+.42 to pi-.42 makes surface x ascend for np.interp
        aa = np.linspace(pi + .42, pi - .42, 65)
        pts = gemini_body.surface(aa[:, None], zr.reshape(1, -1), offset)
        xs = pts[:, :, 0].T
        ys = pts[:, :, 1].T
        out = np.array([float(np.interp(xr[i], xs[i], ys[i])) for i in range(len(xr))])
        return out[0] if x0.ndim == 0 else out.reshape(x0.shape)


    def _spine() -> F64:
        """21 control points: seat on today's sacrum, two launch points, then the free
        curve from old node 4.  The chain still samples 19 nodes = 18 links."""
        seat = float(_back_y(np.array(0.0), np.array(_SEAT_Z), _SEAT_OFFSET))
        # The recessed skirt funnel narrows around z=.953 (the oval port centre) and
        # its ceiling drops to z~.974 near y=.08: seat the ring on the sacrum at that
        # height (top = .9535 + .0158 = .9693), then carry the axis flat through the
        # sleeve before the S-curve descends.  Body clearance at the seat is 3.8 mm
        # plus the analytic launch floor below.
        root = [
            (0.0, seat, _SEAT_Z),
            (0.0, seat + .0170, .9530),
            (0.0, seat + .0400, .9535),
        ]
        # node 3 of the old table (.129, .957) is dropped: with a dynamic seat it sat
        # 2 mm from the launch point and made the cubic spline loop into the skirt.
        return np.asarray(root + list(_SPINE[4:]), float)


    def _periodic_noise(rng: np.random.Generator, n: int, nu: int, nv: int) -> F64:
        """Tileable value noise on an n x n grid: nu random cells across U, nv along V,
        smooth interpolation, exact wraparound on both axes."""
        gu = rng.random((nv, nu)).astype(np.float32)
        gu = np.concatenate([gu, gu[:, :1]], axis=1)
        gv = np.concatenate([gu, gu[:1, :]], axis=0)
        u = (np.arange(n, dtype=np.float32) + .5) / n * nu
        i0 = np.floor(u).astype(int) % nu
        f = u - np.floor(u)
        f = f * f * (3.0 - 2.0 * f)
        a = gv[:, i0] * (1.0 - f) + gv[:, i0 + 1] * f
        v = (np.arange(n, dtype=np.float32) + .5) / n * nv
        j0 = np.floor(v).astype(int) % nv
        g = v - np.floor(v)
        g = g * g * (3.0 - 2.0 * g)
        return a[j0, :] * (1.0 - g)[:, None] + a[j0 + 1, :] * g[:, None]


    def _fuzz_image() -> bpy.types.Image:
        """2048 x 2048 procedural fur atlas, generated in memory and packed into the
        blend: R = combed guard-hair ridges, G = soft clump bodies, B = fine fuzz grain.
        U wraps round the tail and V runs from the sacrum to the tip."""
        old = bpy.data.images.get(_FUZZ_NAME)
        if old is not None:
            return old
        n = _FUZZ_SIZE
        rng = np.random.default_rng(6606)
        f1 = _periodic_noise(rng, n, 168, 5)
        f2 = _periodic_noise(rng, n, 296, 11)
        f3 = _periodic_noise(rng, n, 420, 19)
        ridge = 1.0 - np.abs(2.0 * (0.55 * f1 + 0.45 * f2) - 1.0)
        ridge = ridge * ridge
        clump = _periodic_noise(rng, n, 14, 3)
        mid = _periodic_noise(rng, n, 46, 9)
        grain = _periodic_noise(rng, n, 230, 310)
        micro = _periodic_noise(rng, n, 600, 760)
        px = np.empty((n, n, 4), np.float32)
        px[..., 0] = np.clip(0.56 * ridge + 0.27 * (1.0 - np.abs(2.0 * f3 - 1.0)) + 0.17 * grain, 0.0, 1.0)
        px[..., 1] = np.clip(0.62 * clump + 0.38 * mid, 0.0, 1.0)
        px[..., 2] = np.clip(0.60 * grain + 0.40 * micro, 0.0, 1.0)
        px[..., 3] = 1.0
        img = bpy.data.images.new(_FUZZ_NAME, n, n, alpha=True, float_buffer=False)
        img.colorspace_settings.name = "Non-Color"
        img.pixels.foreach_set(px.ravel())
        img.update()
        img.pack()
        img.use_fake_user = True
        return img


    def _material() -> bpy.types.Material:
        """Toon shading over the fuzz atlas: the pigment ramp is modulated by combed
        strand ridges and clumps, the threshold moves with the clump bodies, and the
        original V5 pigment stops remain as the fallback before relinking."""
        mat = toon.toon("GEMINI_TAIL", "#8C9CE9", "#5658A0", threshold=.16, spec=.18,
                        spec_col="#D8EBFF", spec_size=.62, rim=.74, cast=.70)
        if mat.get("gemini_tail_v6"):
            return mat
        nt = tree(mat)
        dye = nt.nodes["TOON"]
        for name in ("Base", "Shade", "Threshold"):
            for link in list(dye.inputs[name].links):
                nt.links.remove(link)
        b = toon.Builder(nt)
        uv_socket = b.n("ShaderNodeUVMap", uv_map="UV").outputs[0]
        uv = b.sep(uv_socket)
        image = b.n("ShaderNodeTexImage", interpolation="Cubic", extension="REPEAT")
        image.image = _fuzz_image()
        b.link(uv_socket, image.inputs[0])
        fuzz = b.n("ShaderNodeSeparateColor")
        b.link(image.outputs[0], fuzz.inputs[0])
        red, green, _blue = fuzz.outputs[0], fuzz.outputs[1], fuzz.outputs[2]
        # A cylindrical, seam-free low-frequency field drifts the clumps along the coat.
        tau = 2.0 * pi
        wave = b.math("MULTIPLY_ADD", uv[0], tau, b.math("MULTIPLY", uv[1], 3.4))
        fx, fy = b.math("COSINE", wave), b.math("SINE", wave)
        drift = b.xyz(b.math("MULTIPLY", fx, 1.9), b.math("MULTIPLY", fy, 1.9), b.math("MULTIPLY", uv[1], 5.2))
        n1 = b.noise(drift, 2.1, detail=2.0, rough=0.55)
        warp = b.math("ADD", b.math("MULTIPLY_ADD", red, .078, -.039),
                      b.math("ADD", b.math("MULTIPLY_ADD", green, .085, -.0425),
                             b.math("MULTIPLY_ADD", n1, .060, -.030)))
        tv = b.math("ADD", uv[1], warp)
        base = toon.color_ramp(nt, tv, [
            (0.0, "#5456A8"), (.18, "#6E78D4"), (.36, "#8798EA"), (.52, "#98B0F7"),
            (.63, "#A3CFFF"), (.74, "#B7A1F3"), (.86, "#E4A6F1"), (1.0, "#F6A9EA"),
        ])
        shade = toon.color_ramp(nt, tv, [
            (0.0, "#32326E"), (.18, "#5057A4"), (.36, "#606CC2"), (.52, "#6F88DA"),
            (.63, "#7DA9E8"), (.74, "#866FCF"), (.86, "#B478DD"), (1.0, "#D086DF"),
        ])
        lit = b.math("MULTIPLY_ADD", red, .42, b.math("MULTIPLY_ADD", green, .14, .60))
        base = b.mix(1.0, base, b.grey(lit), "MULTIPLY")
        shade = b.mix(1.0, shade, b.grey(b.math("MULTIPLY_ADD", green, .34, .70)), "MULTIPLY")
        # cool sheen on the crest of the combed ridges + a soft clump furrow in the shade
        crest = b.math("MULTIPLY", b.math("POWER", red, 2.4), b.math("MULTIPLY_ADD", green, .55, .28))
        base = b.mix(crest, base, (0.70, 0.85, 1.0, 1.0), "ADD")
        furrow = b.math("MULTIPLY", b.math("POWER", b.math("SUBTRACT", 1.0, green), 2.0), b.math("MULTIPLY_ADD", red, .40, .10))
        shade = b.mix(furrow, shade, (0.14, 0.12, 0.30, 1.0), "ADD")
        th = b.math("ADD", .145, b.math("ADD", b.math("MULTIPLY_ADD", red, .060, -.030),
                                         b.math("MULTIPLY_ADD", green, .060, -.030)))
        b.link(base, dye.inputs["Base"])
        b.link(shade, dye.inputs["Shade"])
        b.link(th, dye.inputs["Threshold"])
        mat["gemini_tail_v6"] = True
        mat["fuzz_map"] = f"{_FUZZ_NAME} {_FUZZ_SIZE}x{_FUZZ_SIZE}"
        return mat


    def _tufts() -> F64:
        """Deterministic, soft overlapping fur clumps: (end t, start angle, length in
        t, fractional lift, angular width, angular drift).  Three broad tiers give a
        billowy silhouette without sharp spikes; the lift stays modest so the coat
        remains a clean, single, non-self-intersecting surface."""
        rng = np.random.default_rng(6606)
        rows: list[tuple[float, ...]] = []
        tiers = (
            (28, .265, .972, .060, .095, .085, .145, .105, .165, .30),
            (32, .275, .984, .070, .110, .130, .215, .090, .150, .40),
            (28, .300, .990, .080, .125, .190, .285, .075, .130, .50),
        )
        for tier, (count, t0, t1, l0, l1, a0, a1, w0, w1, sink) in enumerate(tiers):
            ts = np.sort(rng.uniform(t0, t1, count))
            ang = (np.arange(count) * 2.399963 + tier * .9 + rng.uniform(-.3, .3, count)) % (2.0 * pi)
            for j in range(count):
                rows.append((float(ts[j] + rng.uniform(-.01, .01)), float(ang[j]), float(rng.uniform(l0, l1)),
                             float(rng.uniform(a0, a1)), float(rng.uniform(w0, w1)), float(rng.uniform(-sink, sink))))
        return np.asarray(rows, float)


    _TUFTS: Final[F64] = _tufts()


    def _coat(t: F64, angle: F64) -> F64:
        """Radius of the closed coat: the V5 ring spine plus three tiers of broad,
        swept fur clumps and a soft combed ripple.  The relief is zero from the seated
        root through the skirt port (t < .21) and at the tip, so the socket and hole
        keep their agreed envelope; the amplitudes are bounded (clipped to +.38) so
        every cross-section stays star-shaped and the surface never folds into itself."""
        radius = hairlock.along(t, _RADIUS)
        relief = np.zeros(np.broadcast_shapes(np.shape(t), np.shape(angle)))
        gate = hairlock.ss(.21, .40, t) * (1.0 - hairlock.ss(.955, .996, t))
        deep = hairlock.ss(.30, .64, t)
        flow = angle + .40 * np.sin(4.4 * t + .7) + .28 * t
        relief += .013 * np.cos(6.0 * flow + 2.4 * np.sin(4.8 * t)) + .008 * np.cos(10.0 * flow - 4.2 * t)
        for end, a0, length, lift, width, drift in _TUFTS:
            q = (t - end) / length
            # a soft, forward-leaning scale: zero at both ends, no sharp shoulder
            along = np.sin(pi * np.clip((q + 1.0) / 1.08, 0.0, 1.0)) ** 1.25
            sweep = a0 + drift * q
            bump = np.exp((np.cos(angle - sweep) - 1.0) / (width * width))
            relief += lift * along * bump
        # two gentle combed ripples keep the silhouette downy, never serrated
        relief += (.009 * np.cos(19.0 * flow - 20.0 * t) + .005 * np.cos(27.0 * flow + 15.0 * t + .8)) * (.35 + .65 * deep)
        return radius * (1.0 + np.clip(relief, -.10, .38) * gate)


    def _skin(ctx: Ctx, chain: str, at: F64) -> Weights:
        # Share the exit with the hips. Finish blending before link 03 contributes:
        # hips + at most three cubic weights here, four links everywhere else.
        free = hairlock.ss(.043, 1.5/_LINKS, at)
        pin = np.flatnonzero(free < 1.)
        weights: Weights = [("hips", pin, 1.-free[pin])]
        for name, ids, w in ctx.chain_w(chain, at):
            mobile = free[ids] > 0.
            weights.append((name, ids[mobile], (w*free[ids])[mobile]))
        total = np.zeros_like(at)
        for _, ids, w in weights:
            total[ids] += w
        return [(name, ids, w/total[ids]) for name, ids, w in weights]


    def build(ctx: Ctx) -> None:
        """Transport a seated, fur-bearing closed coat down the hips-driven chain.
        The coat is one connected surface: soft clumps live in its radius profile and
        the fine fur is resolved by the 2K fuzz atlas, so no overlay shell can cross
        itself, the body or the skirt."""
        rows, cols = _ROWS, _COLS
        path = hairlock.dense(_spine(), n=rows + 1)
        total = float(hairlock.way(path)[-1])
        chain = ctx.chain("gm_tail", "hips", path[::_STEPS], stiff=.24, damp=.115, grav=.26,
                          wind=.32, radius=.035, collide=True)
        field = np.zeros_like(path)
        field[:, 0] = 1.
        _, side, normal = hairlock.frame(path, field, hold=0.)
        t = np.arange(rows, dtype=float)[:, None] / rows
        a = np.arange(cols, dtype=float)[None, :] * (2*pi/cols)
        radial = normal[:-1, None] * np.cos(a)[..., None] + side[:-1, None] * np.sin(a)[..., None]
        free = path[:-1, None] + radial * _coat(t, a)[..., None]
        # Seated root ring: same (x, z) contour as ring zero, y on the live sacrum.
        xr = free[0, :, 0]
        zr = free[0, :, 2]
        root = np.stack((xr, _back_y(xr, zr, _SEAT_OFFSET), zr), axis=1)
        centre = np.array([[path[0, 0], float(_back_y(np.array(path[0, 0]), np.array(path[0, 2]), _SEAT_OFFSET)), path[0, 2]]])
        # Launch zone: blend root -> free ring while lifting in +Y so no quad dips
        # into the sacral bulge.  Past _LAUNCH_ARC the free ring already clears it.
        w = hairlock.ss(0.0, _LAUNCH_ARC, t * total)
        lift_v = np.array([0.0, .0042, 0.0])
        launch = ((1.0 - w)[..., None] * root[None, :, :] + w[..., None] * free
                  + np.sin(pi * w)[..., None] * lift_v[None, None, :])
        rings = np.where((w < .999)[..., None], launch, free)
        # Analytic body floor in the launch zone (plus the ink allowance) so neither
        # the base coat nor the outline can dip into the new sacral bulge.
        early = np.flatnonzero(w[:, 0] < .999)
        if len(early):
            rr = rings[early].reshape(-1, 3)
            floor = _back_y(rr[:, 0], rr[:, 2], .0038)
            rr[:, 1] = np.maximum(rr[:, 1], floor)
            rings[early] = rr.reshape(len(early), cols, 3)
        tv = t[:, 0]
        v = np.vstack((rings.reshape(-1, 3), path[-1:], centre))
        at = np.r_[np.repeat(tv, cols), 1., 0.]
        idx = np.arange(rows*cols).reshape(rows, cols)
        nxt = np.roll(idx, -1, axis=1)
        quads = np.stack((idx[:-1], nxt[:-1], nxt[1:], idx[1:]), axis=-1)
        faces: Faces = [tuple(row) for row in quads.reshape(-1, 4).tolist()]
        faces.extend((int(i), int(j), rows*cols) for i, j in zip(idx[-1], nxt[-1], strict=True))
        faces.extend((int(j), int(i), rows*cols+1) for i, j in zip(idx[0], nxt[0], strict=True))
        u, wuv = np.meshgrid(np.arange(cols+1)/cols, tv)
        uv = np.stack((u, wuv), axis=-1)
        corners = np.stack((uv[:-1, :-1], uv[:-1, 1:], uv[1:, 1:], uv[1:, :-1]), axis=2)
        tip = np.stack(((np.arange(cols)+.5)/cols, np.ones(cols)), axis=1)
        tris = np.stack((uv[-1, :-1], uv[-1, 1:], tip), axis=1)
        cap = .035 + .03*np.stack((np.cos(a[0]), np.sin(a[0])), axis=1)
        seat = np.stack((np.roll(cap, -1, axis=0), cap, np.full_like(cap, .035)), axis=1)
        loops = np.vstack((corners.reshape(-1, 2), tris.reshape(-1, 2), seat.reshape(-1, 2)))
        _ = ctx.mesh("gh_tail", v, faces, _material(), _skin(ctx, chain, at), uv=loops,
                     outline=.00125, line="#2F2654", fine=0, crease=0., normals="keep")
