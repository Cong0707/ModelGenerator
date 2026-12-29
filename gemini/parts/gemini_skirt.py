from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    from dataclasses import dataclass
    from typing import Final, final

    from common import pleating, toon
    from common.body import CLOTH_CLEARANCE, surface
    from common.cloth_panels import PlyMap, radial_pair
    from common.gathers import AngleTable, Gathers
    from common.kinds import Bools, F64, Ints
    from common.rig import Ctx
    from common.top_geo import ss
    from .gemini_accessories import star as _star
    from .gemini_ribbon import trains
    from common.cloth_dyes import DyePlan, Finish

    import bpy
    import numpy as np
    from numpy import cos, pi, sin


    EASE: Final[float] = CLOTH_CLEARANCE
    PORT_Z: Final[float] = .953
    PORT_X: Final[float] = .043
    PORT_H: Final[float] = .046
    AXIS_Y: Final[float] = -.010
    WAIST_Z: Final[float] = 1.055
    FLARE_SIDE: Final[float] = .42
    FLARE_FRONT: Final[float] = .30
    FLARE_BACK: Final[float] = .42
    HOLE_X: Final[float] = .053
    HOLE_H: Final[float] = .056
    NOTCH_Z: Final[float] = .890
    NOTCH_HALF: Final[float] = .58
    HEM_LINE: Final[str] = "#2b2148"
    type Materials = list[bpy.types.Material]


    def _finish(spec: float, size: float, *, pale: bool = False, gloss: float = .045, **effects) -> Finish:
        settings = dict(Spec=spec, SpecSize=size, RimScale=.27, HalfWidth=.145, HalfMix=.41,
                        HalfSoft=.022, Soft=.014, DeepScale=.11 if pale else .27,
                        Contact=.43 if pale else .48, CastScale=.78 if pale else .86)
        return Finish(settings, .10 if pale else .075, (.25, .06) if pale else (.34, .10), gloss, **effects)


    # Full wardrobe, after the painter has replaced the shared day/night pairs.
    DYE_PLAN = DyePlan(
        maps=("pv6_lit", "pv6_shd", "pv6_style"),
        inks={
            "gm_top_midnight":       ("#2C2142", "#28203E", .64, "indigo"),
            "gm_top_ink":            ("#42375E", "#302748", .48, "indigo"),
            "gm_top_ivory":          ("#FFF8F6", "#E6D5E1", .50, "pearl"),
            "gm_top_orchid":         ("#C485F6", "#9A62C7", .55, "satin"),
            "gm_top_sky":            ("#A4B7FE", "#838BD7", .35, "satin"),
            "gm_sleeve_midnight":    ("#493F75", "#362A54", .52, "indigo"),
            "gm_sleeve_ink":         ("#443664", "#382E59", .48, "indigo"),
            "gm_sleeve_iris":        ("#BB86E5", "#9265C6", .45, "satin"),
            "gm_sleeve_lilac":       ("#E4D0F0", "#BC9FD3", .53, "lining"),
            "gm_sleeve_ivory":       ("#FFF8F6", "#E8D8E5", .59, "pearl"),
            "gm_sleeve_periwinkle":  ("#B8D8FC", "#9598DC", .42, "satin"),
            "GemSk_Midnight":        ("#4B4072", "#302445", .56, "indigo"),
            "GemSk_Binding":         ("#433562", "#382D55", .47, "indigo"),
            "GemSk_Periwinkle":      ("#8EAAFF", "#767CCA", .36, "satin"),
            "GemSk_MoonMilk":        ("#FFF1F3", "#DDCADF", .56, "pearl"),
            "GemSk_Wisteria":        ("#FFF2F1", "#E6D3E4", .56, "pearl"),
            "GemSk_Underfold":       ("#EAD7E3", "#CEB9D5", .68, "lining"),
            "gem_thigh_band":        ("#4B4278", "#3A315B", 1.0, "indigo"),
            "gem_shoe_sock":         ("#FFF5F1", "#FEFBF8", .81, "knit"),
            "gem_shoe_sock_trim":    ("#FFF4EF", "#FFFAF7", .73, "rib"),
            "gem_shoe_lining":       ("#EAD9F0", "#D8C0DE", .60, "lining"),
            "gem_shoe_upper":        ("#534783", "#423569", .67, "leather"),
            "gem_shoe_bow":          ("#453C7C", "#302750", .83, "indigo"),
            "gem_shoe_strap":        ("#B08BEE", "#8864D7", .59, "satin"),
            "gem_shoe_platform":     ("#A9B5F3", "#9998DD", .79, "opal"),
            "gem_shoe_platform_pink": ("#F7C9EF", "#DEB0DF", .54, "satin"),
        },
        finishes={
            "indigo": _finish(.015, .974), "lining": _finish(.015, .974),
            "pearl": _finish(.009, .974, pale=True), "rib": _finish(.009, .974, pale=True),
            "leather": _finish(.14, .988, gloss=.10), "satin": _finish(.035, .969),
            "knit": _finish(.009, .974, pale=True, fold=((-.08, -.245, 0., .82), ("#D8C7DA", "#D4C2D7"))),
            "opal": _finish(.035, .983, warp=(4, .39, (.12, .32), (
                (0., "#8974D9"), (.30, "#A697E9"), (.59, "#8B9FEE"), (.82, "#9ABEF7"), (1., "#C3DEFA"),
            ))),
        },
        cuts={
            "gm_top_halter", "gm_top_lozenge", "gm_top_sash", "gm_top_bias_L", "gm_top_bias_R",
            "gm_bell_cloth.L", "gm_bell_cloth.R", "gm_wrist.L", "gm_wrist.R",
            "sk_front_eclipse", "sk_back_eclipse", "sk_V_band",
            "sk_flounce_petal", "sk_flounce_organza", "sk_flounce_lace", "gem_thigh_ring_R",
            *(stem + side for side in ("L", "R") for stem in (
                "gem_legwarmer_", "gem_platform_lower_", "gem_shoe_vamp_", "gem_shoe_strap_",
            )),
        },
        prefixes=("gem_shoe_bow_",),
        fades={"gm_top_" + kind: (1.365, 1.320) for kind in ("midnight", "ink", "ivory")},
        packed={"gm_top_orchid", "gm_sleeve_iris", "gem_shoe_strap"},
        suffix=".V8", marker="v8_drape",
    )


    @final
    @dataclass(slots=True, frozen=True)
    class _Palette:
        pearl: bpy.types.Material
        shadow: bpy.types.Material
        lining: bpy.types.Material
        navy: bpy.types.Material
        ink: bpy.types.Material
        blue: bpy.types.Material
        gold: bpy.types.Material
        silk: bpy.types.Material
        violet: bpy.types.Material
        space: bpy.types.Material
        gems: Materials


    def _unit(a: F64) -> F64:
        return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


    def _xyz(x: float | F64, y: float | F64, z: float | F64) -> F64:
        return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


    def _wrap(a: F64) -> F64:
        return np.arctan2(np.sin(a), np.cos(a))


    def _palette() -> _Palette:
        # UV length of each streamer drives its dye, independent of pose or lighting.
        def cloth(name: str, light: str, dark: str) -> bpy.types.Material:
            return toon.toon("GemSk_" + name, light, dark, tones=toon.Tones(half=(.27, .6), contact=.5), rim=.45)

        def dip(name: str, colors: tuple[str, str, str, str]) -> bpy.types.Material:
            m = cloth(name, colors[0], colors[1])
            b = toon.Builder(toon.tree(m))
            dye = b.nt.nodes["TOON"]
            if not dye.inputs["Base"].is_linked:
                v = b.sep(b.n("ShaderNodeUVMap", uv_map="UV").outputs[0])[1]
                ramp = toon.color_ramp(b.nt, v, list(zip((0., .46, .77, 1.), colors, strict=True)))
                b.link(ramp, dye.inputs["Base"])
                b.link(b.mix(1., ramp, (.45, .39, .66, 1.), "MULTIPLY"), dye.inputs["Shade"])
            return m

        return _Palette(
            pearl=cloth("MoonMilk", "#FFF9F6", "#E5D9ED"),
            shadow=cloth("Wisteria", "#FBF1FC", "#D9C8E7"),
            lining=cloth("Underfold", "#d4c6e2", "#9689b8"),
            navy=cloth("Midnight", "#3C3C84", "#2A265B"),
            ink=cloth("Binding", "#423D80", "#29224F"),
            blue=cloth("Periwinkle", "#899ff6", "#5257aa"),
            gold=toon.gold("GemSk_Champagne", stops=[(0., "#A26849"), (.31, "#D9A176"),
                           (.48, "#ffe0af"), (.54, "#fff7eb"), (.73, "#E6AD82"), (1., "#fff1c6")]),
            silk=dip("LunarSilk", ("#423D80", "#575da8", "#8189dc", "#a19bde")),
            violet=dip("Orchid", ("#423D80", "#594597", "#9861d5", "#d089ef")),
            space=dip("Twilight", ("#3C3C84", "#49478A", "#47448b", "#747ac9")),
            gems=[toon.toon("GemSk_Facet" + str(i), c, s, cast=.34, glow=.12, rim=.25)
                  for i, (c, s) in enumerate((("#fff7ff", "#e1c5ff"), ("#75edff", "#55acff"),
                      ("#6995ff", "#454ab7"), ("#985cf3", "#542d9b"), ("#ff9aed", "#bc61da")))],
        )


    def _thread(wires: list[F64], tip: F64, tip_radial: float, star_c: F64, star_r: float, normal: F64) -> None:
        """A waist hanger with separate clearances at link and spike."""
        n = _unit(np.asarray(normal, float).reshape(3))
        z = np.array((0., 0., 1.))
        up = z - n * float(n @ z)
        ln = float(np.linalg.norm(up))
        if ln < .2:
            up = np.cross(n, np.array((1., 0., 0.)))
            ln = float(np.linalg.norm(up))
        up = up / max(ln, 1e-9)
        spike = np.asarray(star_c, float) + star_r * up
        d = spike - np.asarray(tip, float)
        ln = float(np.linalg.norm(d))
        if ln < 4e-4:
            return
        d = d / ln
        a = np.asarray(tip, float) + d * (float(tip_radial) + .0006)
        b = spike - d * .00058
        if float((b - a) @ d) > 2e-4:
            t = _unit(b - a)
            ref = (0., 0., 1.) if abs(float(t[2])) < .85 else (1., 0., 0.)
            u = _unit(np.cross(t, ref))
            v = np.cross(t, u)
            ang = np.arange(6) * 2 * pi / 6
            rim = .00052 * (cos(ang)[:, None] * u + sin(ang)[:, None] * v)
            wires.append(np.stack((a + rim, b + rim)))


    def _hanging_wires(ctx: Ctx, m: _Palette, wires: list[F64]) -> None:
        """Independent six-sided links, collected in the same order as the pendants."""
        V = np.stack(wires)
        if V.shape != (9, 2, 6, 3):
            raise ValueError(f"Incomplete pendant wires: {V.shape}")
        V = V.reshape(-1, 3)
        grid = np.arange(len(V)).reshape(-1, 2, 6)
        F = np.concatenate([pleating.panel_quads(q, ring=True)[0] for q in grid])[:, (0, 3, 2, 1)]
        uv = np.zeros((len(F), 4, 2))
        uv[:, :, 0] = np.array((0., 1., 1., 0.))[None, :]
        uv[:, :, 1] = np.array((0., 0., 1., 1.))[None, :]
        _ = ctx.mesh(name="sk_astral_thread", v=V, fs=F, mats=[m.gold], weights="hips",
                     uv=uv.reshape(-1, 2), line="#38244d", outline=.00032, fine=0, smooth=True,
                     crease=0, normals="auto")


    # --------------------------------------------------------------------------- framing shell
    def _flare_rate(a: F64) -> F64:
        cf = np.maximum(cos(a), 0.) ** 2
        cb = np.maximum(-cos(a), 0.) ** 2
        cs = np.maximum(1. - cf - cb, 0.)
        return FLARE_FRONT * cf + FLARE_BACK * cb + FLARE_SIDE * cs


    def _shell_r(a: F64, z: F64, extra: float | F64 = 0.) -> F64:
        """Fit the cone at the actual waist, then release it below the attachment."""
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        ex = np.broadcast_to(np.asarray(extra, float), a.shape)
        o, zw = EASE + .002, WAIST_Z
        drop = np.maximum(zw - z, 0.)
        pw = surface(a, np.full_like(a, zw))
        rw = pw[..., 0] * sin(a) + (pw[..., 1] - AXIS_Y) * (-cos(a)) + o
        r = rw + _flare_rate(a) * drop + ex
        above = z > zw
        if np.any(above):
            pb = surface(a, np.maximum(z, zw))
            rb = pb[..., 0] * sin(a) + (pb[..., 1] - AXIS_Y) * (-cos(a)) + o + ex
            r = np.where(above, rb, r)
        return r


    def _shell(a: F64, z: F64, extra: float | F64 = 0.) -> F64:
        r = _shell_r(a, z, extra)
        return _xyz(r * sin(a), AXIS_Y - r * cos(a), z)


    def _radial(a: F64) -> F64:
        a = np.asarray(a, float)
        return _xyz(sin(a), -cos(a), np.zeros_like(a))


    def _sew(ctx: Ctx, name: str, layers: F64, mats: Materials, dye, *, inward: bool = False,
             line: float, uv: tuple[F64, F64] | None = None, ring: bool = False,
             keep: Bools | None = None, fine: int = 0) -> None:
        """Both bias and radial panels use two registered, unbridged plies."""
        outside, inside = layers
        rows, cols, _ = outside.shape
        cut = PlyMap((rows, cols), ring=ring, keep=keep, inward=inward)
        if uv is None:
            uv = np.meshgrid(np.linspace(0., 1., cols, endpoint=not ring), np.linspace(0., 1., rows))
        _ = ctx.mesh(name=name, v=cut.points(outside, inside), fs=cut.faces, mats=mats, weights="hips",
                     uv=cut.loops(*uv), mat_idx=cut.materials(*dye), outline=line, line=HEM_LINE,
                     fine=fine, crease=0, normals="keep")


    @dataclass(frozen=True, slots=True)
    class _Fall:
        # Length, gravity, ripple; take-in at sides, front, bottom and pleats (mm).
        drop: tuple[float, float, float]
        draw: tuple[float, float, float, float]
        wave: tuple[float, int, float]
        taper: tuple[float, float, float] | None = None
        roll: bool = False


    _APRON = _Fall((17., 16., .70), (8., 19., 4., 1.), (-3., 2, 0.), (-10., 913., 884.))
    _PROFILE = AngleTable(18., 64., 2., 129)


    @dataclass(frozen=True, slots=True)
    class _Tier:
        name: str
        seam: float          # absolute seam z; negative = tucked under the waistband
        drop: float
        hem: float
        waves: int
        sub: int
        om: tuple[float, float]
        amp: float           # half wave height (crest = 2 * amp * jitter)
        dip: float
        extra: float         # radial spacing that keeps the stacked tiers apart
        mat: int
        seed: int
        scallop: tuple[int, float, float]
        fall: _Fall


    _TIERS = (
        _Tier("lace", .922, 0., .872, 9, 32, (34., 60.), .0080, .011, 0., 0, 11, (20, .9, 5.3),
              _Fall((17., 0., 1.), (11., 5., 0., 1.), (4.5, 9, .53), roll=True)),
        _Tier("petal", .965, 0., .910, 11, 28, (36., 62.), .0075, .012, .026, 1, 23, (17, -.7, 6.8),
              _Fall((22., 3., 1.), (10., 6., 0., 1.15), (3., 12, .9), (4., 921., 955.))),
        _Tier("organza", -1., -.014, .952, 13, 26, (34., 64.), .0085, .013, .052, 1, 37, (16, .4, 7.2),
              _Fall((23., 9., 1.), (10., 8., 0., 1.), (2., 15, 0.))),
    )


    def _hanging_cut(p: F64, thickness: float, tier: _Tier | None = None) -> F64:
        """Cut two lips in millimetres, then release their median without changing the gap.

        The fine scallop follows each ply about the pattern origin; free fall
        instead follows the displaced cone. Retain mesh precision at the seam.
        """
        plies = radial_pair(p, AXIS_Y, -thickness).astype(np.float32).astype(float) * 1000.
        if tier is not None:
            count, phase, amplitude = tier.scallop
            z = plies[..., 2]
            a = np.arctan2(plies[..., 0], -plies[..., 1])
            w = ss(tier.hem * 1000. + 35., tier.hem * 1000. - 3., z) * ss(2.79, 2.08, np.abs(a))
            wave = a * count + .71 * sin(a * 5 + phase) + phase
            z += w * (amplitude * sin(wave) + sin(wave * 2 + .33) - 3.8)
            plies = (plies * .001).astype(np.float32).astype(float) * 1000.
        rule = tier.fall if tier else _APRON
        rest = .5 * (plies[0] + plies[1])
        x, y, z = np.moveaxis(rest, -1, 0)
        a = np.arctan2(x, AXIS_Y * 1000. - y)
        side = np.abs(a)
        radius = np.hypot(x, y - AXIS_Y * 1000.)
        opening = ss(2.57, 1.87, side)
        gate = ss(1023., 967., z) * opening
        depth = np.clip(1017. - z, 0., 137.)
        limit = 1. / np.hypot(sin(a) / (125. + .37 * depth), cos(a) / (93. + .24 * depth))
        free = ss(6., 59., radius - limit)
        fall = ss(1030., 906., z)
        angle = a + .045 * sin(4. * a + .014 * z)
        folds = 2.8 * sin(7. * angle + .013 * z) + 1.4 * sin(12. * angle - .012 * z)
        ripple = 4.4 * sin(3. * a + .72) + 3.2 * cos(6. * angle - .26) + 1.9 * sin(10. * angle + .45)
        base, gravity, flutter = rule.drop
        amplitude, frequency, phase = rule.wave
        lip = (cos if rule.roll else sin)((angle if tier else a) * frequency + phase)
        down = base + gravity * fall + flutter * ripple + amplitude * lip
        if tier is None:
            cols = p.shape[1]
            u = np.arange(cols) / (cols - 1)
            down += 18. * _notch(u) * ss(985., 930., z)
        bias, front, bottom, crease = rule.draw
        take = bias + front * ss(1.78, .28, side) + bottom * fall - crease * folds
        if rule.taper:
            delta, start, end = rule.taper
            take += delta * ss(start, end, z)
        dr = gate * free * take * .70
        mid = rest.copy()
        mid[..., 0] -= dr * sin(a)
        mid[..., 1] += dr * cos(a)
        tuck = ss(1015., 948., z) * opening
        mid[..., 2] += 12. * tuck - gate * (.16 + .84 * free) * down * (.24 if tier else .39)
        if rule.roll:
            extra = 10.2 + 9.2 * ss(1.32, .27, side) + 4.5 * ss(.55, 1.49, side)
            mid[..., 2] -= ss(924., 867., z) * extra
        return (plies + (mid - rest)) * .001


    def _ruffle_extra(a: F64, z: F64, margin: float = .007, soft: bool = False) -> F64:
        """How far the tiers stand out at (a, z); outer layers clear it smoothly.
        soft=True widens the angular release of the tail notch so a continuous
        panel (back sheet, swallowtail) crosses it as a gentle ramp, never a cliff."""
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        best = np.zeros(a.shape)
        ztop = _band_edges(a)[1]
        open_ang = np.abs(_wrap(a - pi))
        if soft:
            gate = 1. - ss(NOTCH_Z - .050, NOTCH_Z + .030, z) * (1. - ss(NOTCH_HALF - .160, NOTCH_HALF + .300, open_ang))
        else:
            gate = 1. - ss(NOTCH_Z - .030, NOTCH_Z + .020, z) * (1. - ss(NOTCH_HALF - .060, NOTCH_HALF - .010, open_ang))
        for T in _TIERS:
            seam = (ztop - T.drop) if T.seam < 0. else T.seam
            f = (seam - z) / (seam - T.hem)
            g = .06 + .94 * np.clip(f, 0., 1.) ** 1.20
            e = T.extra + T.amp * 2.6 * g + .0060
            w = ss(1.90, 1.25, f) * gate
            best = np.maximum(best, e * w)
        return best + margin

    def _tier(ctx: Ctx, m: _Palette, T: _Tier) -> None:
        rng = np.random.default_rng(T.seed)
        M, sub = T.waves, T.sub
        C = M * sub
        w = 1. + .28 * (rng.random(M) * 2 - 1)
        b = np.r_[0., np.cumsum(w)]
        b = -pi + 2 * pi * b / b[-1]
        om_k = T.om[0] + (T.om[1] - T.om[0]) * rng.permutation((np.arange(M) + .5) / M) ** .9
        amp_k = T.amp * (1. + .22 * (rng.random(M) * 2 - 1))
        # The first jitter lane reserves the grain skew. Here the grain is radial;
        # retain the independent drop and wobble lanes in the original draw order.
        dip, wobble = rng.random((3, M))[1:]
        dip_k = T.dip * (.35 + .65 * dip)
        wob_k = .0045 * (wobble * 2 - 1)
        run = Gathers(b, sub, om_k, root=24., power=.8, table=_PROFILE)
        k, tau = run.fold, run.phase
        u = np.arange(C) / C
        a_seam = -pi + 2 * pi * u
        ztop = _band_edges(a_seam)[1]
        z_top = (ztop - T.drop) if T.seam < 0. else np.full(C, T.seam)
        _, y_hem = run.profile(om_k)
        z_hem = T.hem - dip_k[k] * y_hem + wob_k[k]
        rows = np.r_[np.linspace(0., .30, 13), np.linspace(.30, .80, 11)[1:], .845, .885, .918, .945, .966, .982, .993, .999, 1.0]

        def section(vv: float, _angle: F64, y: F64) -> tuple[F64, F64]:
            z = z_top + (z_hem - z_top) * vv
            g = .06 + .94 * float(vv) ** 1.20
            flutter = .0032 * sin(2 * pi * (2.0 * tau + .37 * k)) * ss(.35, 1., vv) * float(vv)
            gather = .0014 * cos(2 * pi * 3.0 * tau + .9 * k) * (1. - ss(.02, .5, vv))
            ex = T.extra + 2.0 * amp_k[k] * y * g + flutter + gather
            return z, ex

        frill = run.loft(rows, section, _shell)
        AA = frill.angle
        clear = .0094 + .0061 * max(0, _TIERS.index(T) - 1)
        p = _tuck(AA, frill.height, frill.points, clear=clear)
        vc = .5 * (rows[:-1] + rows[1:])
        zc = z_top[None, :] + (T.hem - z_top[None, :]) * vc[:, None]
        a1 = np.abs(_wrap(AA[:-1] - pi))
        a2 = np.abs(_wrap(AA[1:] - pi))
        near_pi = (np.minimum(a1, a2) < NOTCH_HALF - .010) | ((a1 + a2) * .25 < NOTCH_HALF - .030)
        notch = near_pi & (zc > NOTCH_Z)
        _sew(ctx, "sk_flounce_" + T.name, _hanging_cut(p, .00125, T),
             [m.shadow if T.mat == 0 else m.pearl, m.lining], (0, 1),
             uv=np.meshgrid(u, rows), keep=~notch, ring=True, line=.00072)


    # --------------------------------------------------------------------------- high-waist band
    def _band_edges(a: F64) -> tuple[F64, F64]:
        a = np.asarray(a, float)
        fb = np.exp(-(_wrap(a) / .60) ** 2)
        return 1.087 - .012 * fb, 1.053 - .026 * fb


    def _band_r(a: F64, z: F64, frac: F64) -> F64:
        a, z, frac = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float), np.asarray(frac, float))
        t = np.clip((z - 1.027) / .060, 0., 1.)
        rx = .1310 + (.1215 - .1310) * t
        ryf = .0975 - .0020 * t
        ryb = .0875 - .0075 * t
        ry = np.where(cos(a) >= 0., ryf, ryb)
        r_ell = 1. / np.sqrt((sin(a) / rx) ** 2 + (cos(a) / ry) ** 2 + 1e-18)
        pb = surface(a, z)
        r_body = pb[..., 0] * sin(a) + (pb[..., 1] - AXIS_Y) * (-cos(a)) + .013
        return np.maximum(r_ell, r_body) + .0030 * sin(pi * frac)


    def _band_point(a: F64, frac: F64, lift: float = 0.) -> F64:
        a, frac = np.broadcast_arrays(np.asarray(a, float), np.asarray(frac, float))
        top, bot = _band_edges(a)
        z = top + (bot - top) * frac
        r = _band_r(a, z, frac) + lift
        return _xyz(r * sin(a), AXIS_Y - r * cos(a), z)


    def _band_limit(a: F64, z: F64, clear: float) -> F64:
        top, bot = _band_edges(a)
        frac = np.clip((top - z) / (top - bot), 0., 1.)
        return _band_r(a, np.clip(z, bot, top), frac) - clear + 3. * np.maximum(bot - .004 - z, 0.)


    def _tuck(a: F64, z: F64, P: F64, clear: float = .0094) -> F64:
        """Ease into the band with the same release that supports the chain."""
        rc = _band_limit(a, z, clear)
        x = P[..., 0]
        y = P[..., 1] - AXIS_Y
        rr = np.hypot(x, y)
        # C1 soft clamp: equals q below 0.75, rounds into 1 and never overshoots
        # either q or 1 (Hermite blend over q in [0.75, 1.25]).
        q = rc / np.maximum(rr, 1e-9)
        s_ = np.clip((q - .75) / .5, 0., 1.)
        h00 = 2 * s_ ** 3 - 3 * s_ ** 2 + 1
        h10 = s_ ** 3 - 2 * s_ ** 2 + s_
        h01 = -2 * s_ ** 3 + 3 * s_ ** 2
        fac_t = .75 * h00 + .5 * h10 + h01
        fac = np.where(q <= .75, q, np.where(q >= 1.25, 1., fac_t))
        out = P.copy()
        out[..., 0] = x * fac
        out[..., 1] = AXIS_Y + y * fac
        return out


    BACK_HALF: Final[float] = 1.04


    def _back_hem(a: F64) -> F64:
        t = np.clip(np.abs(_wrap(a - pi)) / BACK_HALF, 0., 1.)
        return .886 + .040 * t ** 1.5


    def _back_extra(a: F64, z: F64) -> F64:
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        drop = _band_edges(a)[1] - z
        base = .004 + .016 * ss(0., .09, drop) + .010 * ss(.08, .17, drop)
        env = _ruffle_extra(a, z, soft=True) + .004
        return np.maximum(base, env)


    def _trim(rows: int, cols: int) -> Ints:
        """Two inset braids and two side bindings, in face coordinates."""
        dye = np.zeros((rows, cols), int)
        dye[-2:] = dye[-8:-6] = 1
        dye[:, :2] = dye[:, -2:] = 1
        return dye


    def _back(ctx: Ctx, m: _Palette) -> None:
        n, above, span, below = 180, 10, 10, 16
        rows = above + span + below
        a = pi + np.linspace(-BACK_HALF, BACK_HALF, n + 1)
        top = _band_edges(a)[1] + .016
        hem = _back_hem(a)
        # Snap only vent columns to the oval. Outside the opening, distribute
        # the entire lower allowance to the hem without crossing the vent rows.
        angle = np.array(pi)
        height = np.array(PORT_Z)
        radius = float(_shell_r(angle, height, _back_extra(angle, height)))
        opening = float(np.arcsin(min(1., HOLE_X / radius)))
        delta = _wrap(a - pi)
        inside = np.abs(delta) < opening
        dz = HOLE_H * np.sqrt(np.maximum(0., 1. - (delta / opening)**2))
        crown = PORT_Z + HOLE_H
        Z = np.empty((rows + 1, n + 1))
        for i in range(above + 1):
            Z[i] = top + (crown - top) * (i / above)
        for i in range(1, span + below + 1):
            outside = crown + (hem - crown) * (i / (span + below))
            if i <= span:
                lip = PORT_Z + dz * (1. - 2. * (i / span))
            else:
                lip = (PORT_Z - dz) + (hem - (PORT_Z - dz)) * ((i - span) / below)
            Z[above + i] = np.where(inside, lip, outside)
        A = np.broadcast_to(a[None], Z.shape)
        p = _tuck(A, Z, _shell(A, Z, _back_extra(A, Z)))
        centres = np.abs(_wrap(.5 * (a[:-1] + a[1:]) - pi))
        vent = np.zeros((rows, n), bool)
        vent[above:above + span] = centres < opening
        dye = _trim(rows, n)
        dye[-2:, centres < opening + .12] = dye[-8:-6, centres < opening + .12] = 0
        uv = np.meshgrid(np.arange(n + 1) / n, np.arange(rows + 1) / rows)
        _sew(ctx, "sk_back_eclipse", radial_pair(p, AXIS_Y, -.0018), [m.navy, m.gold, m.ink],
             (dye, 2), uv=uv, keep=~vent, line=.0013)


    def _torus(ids: Ints) -> Ints:
        """Wrapped on both axes, preserving circuit-major face order."""
        return pleating.panel_quads(np.concatenate((ids, ids[:1])), ring=True).reshape(-1, 4)


    def _tail_guard(ctx: Ctx, m: _Palette) -> None:
        n = 128
        th = -pi + 2 * pi * np.arange(n) / n
        roll = .0052
        rx0 = PORT_X - .0005
        rz0 = PORT_H - .0005

        def ring_center(t: F64) -> F64:
            x = rx0 * cos(t)
            z = PORT_Z + rz0 * sin(t)
            r_est = _shell_r(np.full_like(t, pi), z, _back_extra(pi, z))
            aa = pi - np.arcsin(np.clip(x / r_est, -1., 1.))
            return _shell(aa, z, _back_extra(aa, z))

        pc = ring_center(th)
        a_true = np.arctan2(pc[:, 0], -(pc[:, 1] - AXIS_Y))
        n0 = _radial(a_true)
        tangent = np.gradient(pc, axis=0)
        tangent = tangent / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        bdir = _unit(np.cross(n0, tangent))
        # --- padded binding: a single closed torus (no doubled shell, no micro rims)
        mrows = 20
        ph = -pi + 2 * pi * np.arange(mrows) / mrows
        Pt = pc[None, :, :] + roll * (cos(ph)[:, None, None] * n0[None, :, :] + sin(ph)[:, None, None] * bdir[None, :, :])
        faces = _torus(np.arange(mrows * n).reshape(mrows, n))
        mm = np.repeat(cos(ph + pi / mrows) > .935, n)
        vco = Pt.reshape(-1, 3)
        uvg = np.stack((np.tile(th / (2 * pi) + .5, mrows), np.repeat(ph / (2 * pi) + .5, n)), 1)
        _ = ctx.mesh(name="sk_tail_binding", v=vco, fs=faces, mats=[m.ink, m.gold], weights="hips", uv=uvg,
                     mat_idx=np.asarray(mm, int), line="#2b2148", outline=.0008, fine=1, smooth=True, crease=0, normals="auto")
        # --- recessed dark sleeve hugging the tail core with ~5 mm clearance
        rows = 8
        tps = np.array([0., .06, .16, .30, .48, .68, .85, 1.0])
        rxf = np.array([.0650, .0650, .0640, .0600, .0450, .0320, .0245, .0198])
        rzf = np.array([.0680, .0680, .0670, .0620, .0460, .0320, .0254, .0208])

        def body_y(xb: F64, zb: F64, extra: float) -> F64:
            rb = _shell_r(np.full_like(np.asarray(zb, float), pi), zb, 0.) - EASE + extra
            return AXIS_Y + np.sqrt(np.maximum(rb * rb - np.asarray(xb, float) ** 2, 0.))

        xf = rxf[-1] * cos(th)
        zf = PORT_Z + rzf[-1] * sin(th)
        y_far = body_y(xf, zf, .0085)
        # the funnel mouth is measured against the real panel at the mouth ring
        # itself (not at the smaller roll centre line), then parked 5 mm behind it.
        xt = rxf[0] * cos(th)
        zt = PORT_Z + rzf[0] * sin(th)
        r_est = _shell_r(np.full_like(zt, pi), zt, _back_extra(pi, zt))
        aa_t = pi - np.arcsin(np.clip(xt / r_est, -1., 1.))
        y_top = np.minimum(_shell(aa_t, zt, _back_extra(aa_t, zt))[:, 1] - .0028, pc[:, 1] - roll - .0046)
        y_far = np.minimum(y_far, y_top - .006)
        X = rxf[:, None] * cos(th)[None, :]
        Zp = PORT_Z + rzf[:, None] * sin(th)[None, :]
        Y = y_top[None, :] + (y_far - y_top)[None, :] * (tps[:, None] ** 1.60)
        Pf = _xyz(X, Y, Zp)
        Uf = np.broadcast_to((th / (2 * pi) + .5)[None, :], (rows, n)).copy()
        Vf = np.broadcast_to(tps[:, None], (rows, n)).copy()
        _sew(ctx, "sk_tail_guard_lining", radial_pair(Pf, AXIS_Y, .0009), [m.ink], (0, 0),
             uv=(Uf, Vf), ring=True, line=.00055, fine=1, inward=True)
        # dark back-plate annulus floating 6 mm behind the body: closes the far end
        # of the funnel around the tail root so no skin can show through.
        ns = 64
        ta = -pi + 2 * pi * np.arange(ns) / ns
        ix, iz = .0192 * cos(ta), PORT_Z + .0199 * sin(ta)
        ox, oz = .0450 * cos(ta), PORT_Z + .0470 * sin(ta)
        yf_ta = np.interp(ta, np.r_[th, th[0] + 2 * pi], np.r_[y_far, y_far[0]])

        def body_back(zb: F64) -> F64:
            return surface(np.full_like(np.asarray(zb, float), pi), np.asarray(zb, float))[..., 1]

        # 5 mm behind the funnel end, but never inside the real body skin
        yi = np.maximum(yf_ta - .0050, body_back(iz) + .0030)
        yo = np.maximum(yf_ta - .0050, body_back(oz) + .0030)
        ring_in = _xyz(ix, yi, iz)
        ring_out = _xyz(ox, yo, oz)
        vb = np.vstack((ring_in, ring_out))
        fb = [(i, (i + 1) % ns, ns + (i + 1) % ns, ns + i) for i in range(ns)]
        uvb = np.vstack((np.stack((ta / (2 * pi) + .5, np.zeros(ns)), 1), np.stack((ta / (2 * pi) + .5, np.ones(ns)), 1)))
        _ = ctx.mesh(name="sk_guard_backplate", v=vb, fs=fb, mats=[m.ink], weights="hips", uv=uvb,
                     line="#29224f", outline=0., fine=0, smooth=True, crease=0, normals="auto")

    def _notch(u: F64) -> F64:
        return np.maximum(0., 1. - np.abs(u - .40) / .105)**1.08


    def _front(ctx: Ctx, m: _Palette) -> None:
        n, mr = 120, 72
        u = np.linspace(0., 1., n + 1)
        # The diagonal periwinkle inlay follows an actual row, rather than
        # quantising a sloping line to a staircase of rectangular faces.
        t = np.clip((u - .575) / .41, 0., 1.)
        diagonal = .858 - .251 * t**1.15
        V = np.vstack((np.linspace(np.zeros_like(u), diagonal - .009, 45, endpoint=False),
                       diagonal - .009, diagonal,
                       np.linspace(diagonal + .008, np.full_like(u, .875), 18),
                       np.broadcast_to(np.linspace(.890625, 1., 8)[:, None], (8, n+1))))
        U = np.broadcast_to(u[None, :], V.shape)
        A = -.68 - .19 * V + (1.14 + .32 * V) * U
        ztop = _band_edges(A)[1]
        z_top = ztop + .016
        z_h = .887 + .038 * U - .014 * (1 - U)**3 + .038 * _notch(U) + .0025 * sin(5 * pi * U)
        Z = z_top + (z_h - z_top) * V
        base_ex = .004 + .030 * ss(0., .10, ztop - Z)
        env = _ruffle_extra(A, Z) + .004
        folds = (.0045 * np.exp(-((U - .17) / .13) ** 2) - .0030 * np.exp(-((U - .56) / .105) ** 2)
                 + .0035 * np.exp(-((U - .80) / .11) ** 2)) * ss(.06, .92, V) * sin(pi * np.clip(V, 0., 1.)) ** .55
        z_eff = Z + .22 * np.maximum(1.03 - Z, 0.)
        lag_r = _shell_r(A, z_eff, 0.)
        true_r = _shell_r(A, Z, 0.)
        r = np.maximum(lag_r + base_ex + folds, true_r + env + folds)
        p = _tuck(A, Z, _xyz(r * sin(A), AXIS_Y - r * cos(A), Z))
        dye = _trim(mr, n)
        dye[46:64, 69:-2] = 3
        dye[45:46, 69:-2] = 1
        dye[46:64, 69:70] = 1
        _sew(ctx, "sk_front_eclipse", _hanging_cut(p, .0018), [m.navy, m.gold, m.ink, m.blue],
             (dye, 2), uv=(U, V), line=.0014)


    def _band(ctx: Ctx, m: _Palette) -> None:
        n = 192
        fr = np.array([0., .04, .10, .22, .38, .55, .72, .86, .95, 1.0])
        a, f = np.meshgrid(-pi + 2 * pi * np.arange(n) / n, fr)
        # The lining folds out here, unlike the apron. Each edge finds its own rise.
        p = radial_pair(_band_point(a, f), AXIS_Y, .0022).astype(np.float32).astype(float) * 1000.
        angle = np.arctan2(p[..., 0], AXIS_Y * 1000. - p[..., 1])
        side = np.abs(angle)
        arc = ss(.81, 1.35, side) * ss(2.03, 1.63, side) * ss(1080., 1053., p[..., 2])
        rise = np.exp(-((side - 1.61) / .14)**2)
        flare = arc * (6.5 - 2.4 * rise)
        p[..., 0] += flare * sin(angle)
        p[..., 1] -= flare * cos(angle)
        p[..., 2] -= arc * (8.8 - 6.2 * rise)
        dye = np.zeros((len(fr) - 1, n), int)
        dye[[1, 7]] = 1
        _sew(ctx, "sk_V_band", p * .001, [m.navy, m.gold, m.ink], (dye, 2),
             uv=np.meshgrid(np.arange(n) / n, fr), ring=True, line=.0012)


    def _bias_root(s: int) -> F64:
        """Fitted part of the bias sail. Row 31 still contributes lining thickness."""
        U, V = np.meshgrid(np.linspace(0., 1., 53), np.linspace(0., 1., 53)[:32])
        if s > 0:
            ac0, drift, hw_top, hw_mid, taper = 2.28, .10, .24, .44, .93
            zf, zb, fork = .665, .610, .030
        else:
            ac0, drift, hw_top, hw_mid, taper = 2.22, -.07, .24, .42, .93
            zf, zb, fork = .692, .640, .024
        a_c = s * (ac0 + drift * V ** 1.2)
        # band-width waist strap -> broad bias sail -> pointed tip
        hw = (hw_top + (hw_mid - hw_top) * ss(.0, .35, V)) * (1. - taper * ss(.62, 1.0, V) ** 1.6)
        A = a_c + s * (2 * U - 1) * hw
        z_top = _band_edges(A)[1] + .016
        z_h = zf + (zb - zf) * U ** 1.15 + fork * sin(pi * U) ** 1.3
        Z = z_top + (z_h - z_top) * V
        z_eff = Z + .32 * np.maximum(1.02 - Z, 0.)
        lag_r = _shell_r(A, z_eff, 0.)
        true_r = _shell_r(A, Z, 0.)
        prof = .016 + .020 * ss(.15, .60, V) + .010 * ss(.55, .95, U) * ss(.45, .80, V)
        env = np.maximum(_ruffle_extra(A, Z, soft=True) + .016, _back_extra(A, Z) + .014)
        folds = (.0068 * sin(2 * pi * (1.15 * U + .18 * V + .2)) + .0034 * sin(2 * pi * (2.3 * U - .3 * V)))
        folds = folds * ss(.08, .9, V) * (0.35 + 0.65 * sin(pi * np.clip(V, 0., 1.)) ** .5)
        swing = .026 * ss(.42, 1., V) * U ** 1.5
        r = np.maximum(lag_r + prof, true_r + env) + folds + swing
        return _tuck(A, Z, _xyz(r * sin(A), AXIS_Y - r * cos(A), Z), clear=.0052)


    def _links(points: F64, passes: int, *, rx: float = .0047, ry: float = .0030, wire: float = .00088,
               spacing: float = .0063, nu: int = 24, nv: int = 8) -> F64:
        """Soften junctions at fixed ends and alternate the tilt of adjacent links."""
        for _ in range(passes):
            points[1:-1] = .25 * points[:-2] + .5 * points[1:-1] + .25 * points[2:]
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        distance = distance / distance[-1]

        def along(t: F64) -> F64:
            return np.stack([np.interp(t, distance, points[:, k]) for k in range(3)], -1)

        g = np.linspace(0., 1., 401)
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(along(g), axis=0), axis=1))]
        count = max(2, int(round(float(s[-1]) / spacing)) + 1)
        centres = along(np.interp(np.linspace(0., float(s[-1]), count), s, g))
        tangent = _unit(np.gradient(centres, axis=0))
        links = []
        t = np.arange(nu)[:, None] * (2 * pi / nu)
        q = np.arange(nv)[None, :] * (2 * pi / nv)
        for i, (center, axis) in enumerate(zip(centres, tangent, strict=True)):
            twist = .5 * pi if i % 2 else 0.
            axis = _unit(np.asarray(axis, float).reshape(3))
            up = np.array((0., -1., 0.))
            h = np.cross(axis, up)
            if float(np.linalg.norm(h)) < 1e-5:
                h = np.cross(axis, (1., 0., 0.))
            h = _unit(h)
            w = h * cos(twist) + np.cross(axis, h) * sin(twist)
            normal = np.cross(axis, w)
            orbit = center + rx * cos(t) * axis + ry * sin(t) * w
            outward = _unit(ry * cos(t) * axis + rx * sin(t) * w)
            section = cos(q)[..., None] * outward[:, None, :] + sin(q)[..., None] * normal[None, None, :]
            links.append(orbit[:, None, :] + wire * section)
        return np.stack(links)


    def _chains(ctx: Ctx, m: _Palette, wires: list[F64]) -> None:
        da = .638
        f_hook = 1.10
        lift_hook = .0100
        z_hook = float(_band_point(np.asarray(da), np.asarray(f_hook))[2])
        LIFT = .0155

        def anchor(a: F64) -> F64:
            return _band_point(a, np.full_like(np.asarray(a, float), f_hook), lift_hook)

        def front_pt(a: F64, z: F64, lift: float) -> F64:
            drop = _band_edges(a)[1] - z
            base = .004 + .030 * ss(0., .10, drop)
            r = _shell_r(a, z, np.maximum(base, _ruffle_extra(a, z) + .004)) + lift
            return _xyz(r * sin(a), AXIS_Y - r * cos(a), z)

        def drape(z: F64, p: F64, pe: F64, w: F64, safe_min: F64 | None = None,
                  hard: bool = False) -> F64:
            """Blend a chain from its band anchor (pe) out to the hanging radius (p).
            The result never dips below `safe_min` (the layer it must ride over)."""
            pe_r = np.hypot(pe[:, 0], pe[:, 1] - AXIS_Y)
            p_r = np.hypot(p[:, 0], p[:, 1] - AXIS_Y)
            r = pe_r + (p_r - pe_r) * w
            if safe_min is not None:
                s_ = safe_min if hard else np.minimum(safe_min, p_r)
                k_ = .0025
                r = .5 * (r + s_ + np.sqrt((r - s_) ** 2 + k_ * k_)) - .5 * k_
            f = r / np.maximum(p_r, 1e-9)
            return _xyz(p[:, 0] * f, AXIS_Y + (p[:, 1] - AXIS_Y) * f, z)

        def swag(t: F64) -> F64:
            t = np.atleast_1d(np.asarray(t, float))
            a = -da + 2 * da * t
            z = z_hook - .058 * sin(pi * t) ** 1.12
            p = front_pt(a, z, LIFT)
            w = (sin(pi * np.clip(t, 0., 1.)) ** 2) ** .55
            return drape(z, p, anchor(a), w, _band_limit(a, z, .0094) + .0150)

        a_end = .93

        def hip(t: F64) -> F64:
            t = np.atleast_1d(np.asarray(t, float))
            a = da + (a_end - da) * t ** 1.2 + .025 * sin(pi * t)
            z = z_hook - .048 * t ** 1.04
            p = front_pt(a, z, LIFT + .0030 * sin(pi * t))
            return drape(z, p, anchor(a), ss(0., .12, t))

        a_side = -1.02
        drop_s = .150

        def side(t: F64) -> F64:
            t = np.atleast_1d(np.asarray(t, float))
            a = -da + (a_side + da) * t ** 1.15 - .060 * sin(pi * t)
            z = z_hook - drop_s * t ** 1.04
            p = front_pt(a, z, LIFT + .0040 * sin(pi * t))
            return drape(z, p, anchor(a), ss(0., .12, t))

        tt = np.linspace(0., 1., 321)
        main_pts = np.vstack((side(tt)[::-1], swag(tt)[1:], hip(tt)[1:]))
        front = _links(main_pts, 4500)

        z_end = z_hook - .048
        nh = _unit(_radial(np.asarray(a_end + .03)) * .45 + np.array((0., -1., .02)))
        sc = front_pt(a_end + .030, z_end - .0045 - 1.04 * .034, .0175)
        _star(ctx, "sk_star_hip_L", sc, .034, "hips", tuple(nh.tolist()))
        _thread(wires, hip(np.asarray([1.]))[0], .0066, sc, .034, nh)

        a_mid = -da + (a_side + da) * .5 ** 1.15 - .03
        z_mid = z_hook - drop_s * .5 ** 1.04
        nm = _unit(_radial(np.asarray(a_mid - .01)) * .5 + np.array((0., -1., 0.)))
        bead = front_pt(a_mid - .01, z_mid - .0045 - .0120, .0225)
        _star(ctx, "sk_star_side_R_bead", bead, .0105, "hips", tuple(nm.tolist()), gold_only=True)
        _thread(wires, side(np.asarray([.5]))[0], .0066, bead, .0105, nm)
        z_side_end = z_hook - drop_s
        nr = _unit(_radial(np.asarray(a_side + .04)) * .5 + np.array((0., -1., .02)))
        sr = front_pt(a_side + .04, z_side_end - .0045 - 1.04 * .027, .0175)
        _star(ctx, "sk_star_side_R", sr, .0270, "hips", tuple(nr.tolist()))
        _thread(wires, side(np.asarray([1.]))[0], .0066, sr, .0270, nr)

        db = .56
        z_hb = float(_band_point(np.asarray(pi - db), np.asarray(f_hook))[2])

        def bswag(t: F64) -> F64:
            t = np.atleast_1d(np.asarray(t, float))
            a = pi - db + 2 * db * t
            z = z_hb - .052 * sin(pi * t) ** 1.12
            r = _shell_r(a, z, _back_extra(a, z)) + LIFT
            p = _xyz(r * sin(a), AXIS_Y - r * cos(a), z)
            w = (sin(pi * np.clip(t, 0., 1.)) ** 2) ** .55
            return drape(z, p, anchor(a), w, _band_limit(a, z, .0094) + .0140, hard=True)

        links = np.concatenate((front, _links(bswag(tt), 1200)))
        v = links.reshape(-1, 3)
        ids = np.arange(len(v)).reshape(links.shape[:-1])
        faces = np.concatenate([_torus(q) for q in ids])
        _ = ctx.mesh(name="sk_astral_gold", v=v, fs=faces, mats=[m.gold], weights="hips",
                     uv=v[:, (0, 2)] + (.5, -.25), mat_idx=np.zeros(len(faces), int), line="#38244d",
                     outline=.00087, fine=0, smooth=True, crease=0, normals="auto")


    def _stars(ctx: Ctx) -> None:
        # waistband centre and shoulder stars, high-waist back star
        for name, a, frac, rad, lift in (
            ("sk_star_waist_center", 0., .46, .0235, .0068),
            ("sk_star_waist_L", .638, .40, .0182, .0076),
            ("sk_star_waist_R", -.638, .40, .0182, .0076),
            ("sk_star_back_center", pi, .50, .0158, .0068),
            ("sk_star_back_L", pi - .56, .40, .0132, .0082),
            ("sk_star_back_R", pi + .56, .40, .0132, .0082),
        ):
            n = _radial(np.asarray(a))
            p = _band_point(np.asarray(a), np.asarray(frac)) + lift * n
            nstar = _unit(n + np.array((0., 0., .03)))
            _star(ctx, name, p, rad, "hips", tuple(nstar.tolist()))


    def build(ctx: Ctx) -> None:
        """Build the complete skirt set (every layer rigid to `hips`)."""
        wires: list[F64] = []
        m = _palette()
        for tier in _TIERS:
            _tier(ctx, m, tier)
        _back(ctx, m)
        _tail_guard(ctx, m)
        _front(ctx, m)
        _band(ctx, m)
        for side in (-1, 1):
            wires.extend(trains(ctx, side, _bias_root(side), AXIS_Y, m, _sew))
        _stars(ctx)
        _chains(ctx, m, wires)
        _hanging_wires(ctx, m, wires)
