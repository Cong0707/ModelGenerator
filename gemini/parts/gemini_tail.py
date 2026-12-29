from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """One sealed coat. The fitted socket and the free arc share a single set of rest stations."""

    from math import pi

    import bpy
    import numpy as np

    from common import body, hairlock, toon
    from common.bl import packed_rgba, tree
    from common.kinds import F32, F64
    from common.rig import Ctx, Weights
    from common.sweep import ring_grid, ring_skin

    _LINKS, _STEPS, _COLS = 18, 19, 96
    _ROWS = _LINKS * _STEPS
    _FUZZ_SIZE = 2048
    _FUZZ_NAME = "GEMINI_TAIL_FUZZ_RGBA"

    # The socket is cut to one link of a measured arc. The whole tape sets
    # that pitch as the body changes, but only its first span bears rings.
    _TAPE = (
        (0., .155, .9535), (-.001, .189, .9545), (-.009, .225, .935),
        (-.024, .263, .890), (-.045, .302, .834), (-.074, .338, .779),
        (-.115, .370, .723), (-.169, .386, .667), (-.228, .380, .610),
        (-.281, .354, .551), (-.307, .321, .492), (-.287, .296, .434),
        (-.247, .275, .381), (-.206, .263, .335), (-.184, .264, .290),
        (-.190, .278, .250), (-.214, .299, .222), (-.246, .316, .213),
    )

    # Free centreline and radial profile in mm. The collar below joins this
    # arc at its first pivot, not at the average centre of the root ring.
    _SWEEP = (
        (0, 174, 953), (1, 202, 946), (2, 226, 925), (3, 242, 892),
        (4, 254, 849), (7, 267, 803), (14, 284, 757), (31, 306, 714),
        (62, 330, 679), (103, 353, 650), (145, 372, 622), (179, 387, 589),
        (202, 394, 551), (213, 393, 512), (214, 384, 475), (209, 365, 442),
        (199, 337, 414), (186, 304, 393), (171, 272, 380), (155, 250, 369),
        (144, 240, 359), (137, 237, 348),
    )

    # The column of fur fills out immediately past the recessed lining. The
    # broad crest is at the return of the hook, not a ball on a thin stem.
    _RADII = (
        (0., 15.8), (.020, 16.6), (.033, 18.8), (.055, 30.3), (.085, 34.2),
        (.13, 36.2), (.19, 39.4), (.29, 43.2), (.405, 44.7), (.50, 48.7),
        (.62, 52.0), (.73, 56.0), (.81, 58.5), (.855, 56.), (.90, 47.),
        (.934, 35.6), (.96, 23.), (.98, 11.), (1., 0.),
    )

    # One skin: taper each swept lock back into the neighbouring coat. Stations,
    # projected side (1=X, 2=Y), length, crest lift (mm), sweep in radians.
    _LOCKS = (
        (.238, 1, .084, 8, .25), (.275, -1, .102, 10, -.20),
        (.320, 2, .090, 8, .18), (.356, 1, .108, 12, -.25),
        (.411, -1, .108, 10, .22), (.455, -2, .113, 12, -.25),
        (.483, 1, .109, 14, .32), (.537, 2, .116, 10, -.32),
        (.581, -1, .100, 10, .36), (.608, 1, .127, 15, -.35),
        (.650, -2, .115, 13, -.29), (.696, 2, .120, 16, .22),
        (.717, 1, .112, 11, .23), (.779, -1, .107, 10, -.31),
        (.812, -2, .124, 11, .29), (.838, 1, .099, 11, -.19),
        (.870, 2, .112, 12, -.25), (.911, -1, .098, 10, .25),
        (.937, 1, .088, 8, .27), (.966, -2, .078, 6, .15),
    )


    def _back_y(x: F64 | float, z: F64 | float) -> F64:
        """Fit the socket to the live back at constant X and Z, with outline clearance."""
        xs, zs = np.broadcast_arrays(x, z)
        a = np.linspace(pi + .42, pi - .42, 65)
        samples = body.surface(a[:, None], zs.reshape(1, -1), .0038)
        return np.array([np.interp(v, strip[:, 0], strip[:, 1])
                         for v, strip in zip(xs.ravel(), np.moveaxis(samples, 1, 0), strict=True)]).reshape(xs.shape)


    def _socket(t: F64, angles: F64) -> tuple[F32, F64]:
        """Only draft the fitted first link. Keep the launch flat through the skirt vent."""
        z = .9535
        y = float(_back_y(0., z))
        tape = hairlock.dense(((0., y, z), (0., y + .017, .953), (0., y + .040, z), *_TAPE), n=_ROWS + 1)
        # The extra station gives the last collar ring its centred tangent.
        guide = tape[:_STEPS + 1]
        _, side, normal = hairlock.frame(guide, np.broadcast_to((1., 0., 0.), guide.shape), hold=0.)
        radius = hairlock.along(t, ((0., .0158), (.035, .0172), (.070, .0190)))
        rings = ring_grid(guide[:-1], normal[:-1], side[:-1], angles, radius[:, None])
        x, _, z0 = rings[0].T
        base = np.stack((x, _back_y(x, z0), z0), axis=1)
        release = hairlock.ss(0., .020, t * hairlock.way(tape)[-1])
        early = np.flatnonzero(release < .999)
        w = release[early, None, None]
        lip = (1. - w) * base + w * rings[early] + np.sin(pi * w) * np.array((0., .0042, 0.))
        lip[..., 1] = np.maximum(lip[..., 1], _back_y(lip[..., 0], lip[..., 2]))
        rings[early] = lip
        # Take the centre of each actual bind-precision section, including the bulge.
        return rings.astype(np.float32), guide[[0, -1]]


    def _coat(path: F64, stations: F64, angles: F64, collar: F32) -> F64:
        """Sweep the relief with the transported frame and blend out the pinned throat."""
        _, side, normal = hairlock.frame(path, np.broadcast_to((1., 0., 0.), path.shape), hold=0.)
        t, a = stations[:, None], angles[None]
        radius = hairlock.along(stations, _RADII)
        kernel = np.hanning(11)
        smooth = hairlock.soft(radius, kernel / kernel.sum())
        smooth[-5:] = radius[-5:]
        flow = a + .25*np.sin(t*6.) - .48*t
        gate = hairlock.ss(.12, .26, t) * (1. - hairlock.ss(.91, .99, t))
        grain = .019*np.cos(7*flow) + .012*np.sin(11*flow + 7*t) + .006*np.cos(17*flow - 5*t)
        coat = smooth[:, None] * (1. + gate*grain)
        for crest, axis, length, height, drift in _LOCKS:
            i, k = round(crest * len(stations)), abs(axis) - 1
            direction = np.arctan2(side[i, k]*axis, normal[i, k]*axis)
            q = (t - crest) / length
            width = .135 + .25*np.clip(-q, 0., 1.)
            lobe = hairlock.ss(-1., .015, q) * (1. - hairlock.ss(0., .125, q))
            coat += height*lobe*np.exp((np.cos(a - direction - drift*q) - 1.) / width**2)
        fur = ring_grid(path[:-1], normal[:-1], side[:-1], angles, coat * .001)
        w = hairlock.ss(7., 15., np.arange(len(collar), dtype=float))[:, None, None]
        return np.concatenate((collar + w * (fur[:len(collar)] - collar), fur[len(collar):]))


    def _fuzz_plate() -> F32:
        """Periodic guard hairs, clumps and fine grain; keep the three independent channels."""
        n = _FUZZ_SIZE
        rng = np.random.default_rng(6606)
        texels = (np.arange(n, dtype=np.float32) + .5) / n

        def stretch(values: F32) -> F32:
            count = values.shape[1]
            u = texels * count
            i = np.floor(u).astype(int) % count
            t = u - np.floor(u)
            w = t * t * (3. - 2. * t)
            return values[:, i] * (1. - w) + values[:, (i + 1) % count] * w

        def field(cols: int, rows: int) -> F32:
            cells = rng.random((rows, cols)).astype(np.float32)
            return stretch(stretch(cells).T).T

        f1, f2, f3 = field(168, 5), field(296, 11), field(420, 19)
        ridge = 1. - np.abs(2. * (.55 * f1 + .45 * f2) - 1.)
        ridge = ridge * ridge
        clump, mid = field(14, 3), field(46, 9)
        grain, micro = field(230, 310), field(600, 760)
        px = np.empty((n, n, 4), np.float32)
        px[..., 0] = np.clip(0.56 * ridge + 0.27 * (1.0 - np.abs(2.0 * f3 - 1.0)) + 0.17 * grain, 0.0, 1.0)
        px[..., 1] = np.clip(0.62 * clump + 0.38 * mid, 0.0, 1.0)
        px[..., 2] = np.clip(0.60 * grain + 0.40 * micro, 0.0, 1.0)
        px[..., 3] = 1.0
        return px


    def _material() -> bpy.types.Material:
        """Combed ridges modulate both pigments and the local lighting threshold."""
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
        image.image = packed_rgba(_FUZZ_NAME, _fuzz_plate, space="Non-Color", keep=True, update_first=True)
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
        t = np.arange(_ROWS, dtype=float) / _ROWS
        angles = np.arange(_COLS, dtype=float) * (2*pi / _COLS)
        collar, anchors = _socket(t[:_STEPS], angles)
        free = np.vstack((anchors[1], np.asarray(_SWEEP, float) * .001))
        path = np.vstack((collar.mean(axis=1, dtype=float), hairlock.dense(free, n=_ROWS - _STEPS + 1)))
        rings = _coat(path, t, angles, collar)
        # Pin the measured seat and exit; both the skin and solver then use
        # the same free span, including its last pole.
        nodes = np.vstack((anchors, path[2*_STEPS::_STEPS]))
        chain = ctx.chain("gm_tail", "hips", nodes, stiff=.24, damp=.115, grav=.26,
                          wind=.32, radius=.035, collide=True)
        faces, uv = ring_skin(t, _COLS, root_disk=(.035, .035, .03))
        vertices = np.vstack((rings.reshape(-1, 3), path[-1], anchors[0]))
        at = np.r_[np.repeat(t, _COLS), 1., 0.]
        _ = ctx.mesh("gh_tail", vertices, faces, _material(), _skin(ctx, chain, at), uv=uv,
                     outline=.00125, line="#2F2654", fine=0, crease=0., normals="keep")
