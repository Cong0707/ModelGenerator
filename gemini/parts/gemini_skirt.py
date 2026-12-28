from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini skirt: high-waist star chain, tiered ruffles, asymmetric swallowtails.

    V6 rebuild.  Every cloth is a solid, turned-hem panel built on the shared
    `gemini_body.surface()` envelope; ornaments use the common
    `gemini_accessories.star()` setting.  All layers stay rigid on `hips`.
    """

    from dataclasses import dataclass
    from typing import Final, final

    from common import toon
    from common.rig import Ctx, Faces
    from .gemini_accessories import star as _star
    from common.body import CLOTH_CLEARANCE, surface
    from common.top_geo import ss
    from common.kinds import Bools, F64, Ints, Point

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


    def _grid(n: int, m: int, tube: bool = False) -> tuple[F64, F64]:
        u, v = np.meshgrid(np.linspace(0, 1, n + (not tube), endpoint=not tube), np.linspace(0, 1, m + 1))
        return u, v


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


    # (start, end) pairs of fine gold hanging threads, filled while pieces are built
    _PENDANTS: list[tuple[F64, F64]] = []
    _GAP_END: Final[float] = .0006
    _GAP_STAR: Final[float] = .00058
    _GAP_MID: Final[float] = .00025


    def _star_up(normal: F64) -> F64:
        n = _unit(np.asarray(normal, float).reshape(3))
        z = np.array((0., 0., 1.))
        up = z - n * float(n @ z)
        ln = float(np.linalg.norm(up))
        if ln < .2:
            up = np.cross(n, np.array((1., 0., 0.)))
            ln = float(np.linalg.norm(up))
        return up / max(ln, 1e-9)


    def _thread(tip: F64, tip_radial: float, star_c: F64, star_r: float, normal: F64) -> None:
        """A hair-thin gold thread between a cloth tip (or link centre) and the
        upper spike of its star, with allowances for the tip and wire gauges."""
        up = _star_up(normal)
        spike = np.asarray(star_c, float) + star_r * up
        d = spike - np.asarray(tip, float)
        ln = float(np.linalg.norm(d))
        if ln < 4e-4:
            return
        d = d / ln
        a = np.asarray(tip, float) + d * (float(tip_radial) + _GAP_END)
        b = spike - d * _GAP_STAR
        if float((b - a) @ d) > 2e-4:
            _PENDANTS.append((a, b))


    def _thread_point(p: F64, star_c: F64, star_r: float, normal: F64) -> None:
        up = _star_up(normal)
        spike = np.asarray(star_c, float) + star_r * up
        d = spike - np.asarray(p, float)
        ln = float(np.linalg.norm(d))
        if ln < 4e-4:
            return
        d = d / ln
        a = np.asarray(p, float) + d * _GAP_MID
        b = spike - d * _GAP_STAR
        if float((b - a) @ d) > 2e-4:
            _PENDANTS.append((a, b))


    def _hanging_wires(ctx: Ctx, m: _Palette) -> None:
        """All pin-chain threads as one slim gold object (never touches cloth/star)."""
        if not _PENDANTS:
            return
        ns = 6
        verts: list[F64] = []
        faces: list[tuple[int, ...]] = []
        uvs: list[F64] = []
        base = 0
        ang = np.arange(ns) * 2 * pi / ns
        for a, b in _PENDANTS:
            a = np.asarray(a, float)
            b = np.asarray(b, float)
            t = _unit(b - a)
            ref = np.array((0., 0., 1.)) if abs(float(t[2])) < .85 else np.array((1., 0., 0.))
            u = _unit(np.cross(t, ref))
            v = np.cross(t, u)
            rad = .00052
            ca = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
            ra = a + rad * ca
            rb = b + rad * ca
            verts.extend((ra, rb))
            for j in range(ns):
                j2 = (j + 1) % ns
                faces.append((base + j, base + j2, base + ns + j2, base + ns + j))
            # tiny rounded end knobs
            for idx, cc, sgn in ((base + 2 * ns, a, -1.), (base + 2 * ns + 1, b, 1.)):
                pass
            base += 2 * ns
        V = np.vstack(verts)
        F = np.asarray(faces, int)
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


    def _shell_r(a: F64, z: F64, extra: float | F64 = 0., off: float | None = None, zw: float = WAIST_Z) -> F64:
        """Horizontal radius of the high-waist fitted cone.  It reads the live
        `gemini_body.surface()` at the waist, so a body refit moves the root ring
        with it while the flare below keeps its designed volume."""
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        ex = np.broadcast_to(np.asarray(extra, float), a.shape)
        o = EASE + .002 if off is None else off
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


    def _shell(a: F64, z: F64, extra: float | F64 = 0., off: float | None = None, zw: float = WAIST_Z) -> F64:
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        r = _shell_r(a, z, extra, off, zw)
        return _xyz(r * sin(a), AXIS_Y - r * cos(a), z)


    def _waist(a: F64) -> F64:
        """Backward-compatible waist profile helper (old private name)."""
        return WAIST_Z + .010 + .004 * abs(sin(a))


    def _bell(a: F64, z: F64, extra: float | F64 = 0.) -> F64:
        """Backward-compatible cone helper (old private name)."""
        return _shell(a, z, extra)


    def _radial(a: F64) -> F64:
        a = np.asarray(a, float)
        return _xyz(sin(a), -cos(a), np.zeros_like(a))


    # --------------------------------------------------------------------------- sewn cloth builder
    def _cloth(ctx: Ctx, name: str, p: F64, u: F64, v: F64, mats: Materials, *, dye: int | Ints = 0,
               keep: Bools | None = None, tube: bool = False, thick: float = .0016, reverse: int = 0,
               line: float = .0015, fine: int = 0, inward: bool = False,
               rim: tuple[int, int] | None = None, line_col: str = HEM_LINE, lining_out: bool = False) -> bpy.types.Object:
        """Sew a two-sided cloth: outer face, lining face and a round turned hem.

        Every free boundary (hem, panel edges, vent and notch) receives the same
        four-strip rolled edge, so no sheet ends as a paper-thin knife edge.
        p/u/v are (rows, cols) grids, rows run top -> hem, columns run across.
        tube=True welds the last column to the first (UVs wrap through the loops).
        """
        p = np.asarray(p, float)
        u = np.asarray(u, float)
        v = np.asarray(v, float)
        R, C0 = p.shape[:2]
        if tube:
            cols = C0 - 1
            p, u, v = p[:, :cols], u[:, :cols], v[:, :cols]
        else:
            cols = C0
        nrf, nfc = R - 1, (cols if tube else cols - 1)
        keep_arr = np.ones((nrf, nfc), bool) if keep is None else np.asarray(keep, bool)
        if keep_arr.shape != (nrf, nfc):
            raise ValueError(f"{name}: keep {keep_arr.shape} != {(nrf, nfc)}")
        dye_arr = np.broadcast_to(np.asarray(dye, int), (nrf, nfc))
        jj = np.arange(nfc)
        j2 = (jj + 1) % cols if tube else jj + 1
        wrap = ((jj + 1) >= cols) if tube else np.zeros(nfc, bool)
        face_rows: list[F64] = []
        uv_rows: list[F64] = []
        dye_rows: list[Ints] = []
        for i in range(nrf):
            sel = keep_arr[i]
            if not sel.any():
                continue
            j = jj[sel]
            k = j2[sel]
            w = wrap[sel].astype(float)
            a = i * cols + j
            b = (i + 1) * cols + j
            c = (i + 1) * cols + k
            d = i * cols + k
            q = np.stack((a, b, c, d), -1)
            uu = np.stack((u[i, j], u[i + 1, j], u[i + 1, k] + w, u[i, k] + w), -1)
            vv = np.stack((v[i, j], v[i + 1, j], v[i + 1, k], v[i, k]), -1)
            if inward:
                q, uu, vv = q[:, ::-1], uu[:, ::-1], vv[:, ::-1]
            face_rows.append(q)
            uv_rows.append(np.stack((uu, vv), -1))
            dye_rows.append(dye_arr[i, sel])
        faces = np.vstack(face_rows)
        outer_uv = np.concatenate(uv_rows, 0)
        dye_flat = np.concatenate(dye_rows, 0)
        used = np.unique(faces)
        remap = np.full(R * cols, -1, int)
        remap[used] = np.arange(len(used))
        fq = remap[faces]
        N = len(used)
        # lining is the outer sheet shifted along the FIXED radial direction of the
        # framing axis (never along a local normal): the two layers are exact
        # radial copies, so they cannot cross at creases or along folds.
        po = p.reshape(-1, 3)[used]
        uv_o = np.stack((u, v), -1).reshape(-1, 2)[used]
        rx_ = po[:, 0]
        ry_ = po[:, 1] - AXIS_Y
        rr_ = np.hypot(rx_, ry_)
        sgn = 1. if (inward or lining_out) else -1.
        sc_ = 1. + sgn * thick / np.maximum(rr_, 1e-6)
        pi_ = np.stack((rx_ * sc_, AXIS_Y + ry_ * sc_, po[:, 2]), -1)
        # boundary: directed edges without a reverse twin
        open_edges: dict[tuple[int, int], tuple[int, int]] = {}
        for fi_, q in enumerate(fq.tolist()):
            for k in range(4):
                e = (q[k], q[(k + 1) % 4])
                if (e[1], e[0]) in open_edges:
                    del open_edges[(e[1], e[0])]
                else:
                    open_edges[e] = (fi_, k)
        verts = [po, pi_]
        faces_all = [fq, fq[:, ::-1] + N]
        mids = [dye_flat, np.full(len(fq), reverse, int)]
        uvs = [outer_uv, outer_uv]
        if open_edges and False:
            E = len(open_edges)
            A = np.empty(E, int); B = np.empty(E, int)
            IA = np.empty(E, int); IB = np.empty(E, int)
            for n_, ((a_, b_), (fi_, k)) in enumerate(open_edges.items()):
                q = fq[fi_]
                A[n_], B[n_] = a_, b_
                IA[n_] = q[(k - 1) % 4]
                IB[n_] = q[(k + 2) % 4]
            # One sewn edge quad per boundary segment: a clean 1-2 mm cloth edge that
            # stays calm under the Fine subdivision (no stacked micro strips).
            faces_all.append(np.stack((A, IA + N, IB + N, B), -1))
            rim_slot = rim[0] if rim is not None else 0
            mids.append(np.full(E, rim_slot, int))
            uva, uvb = uv_o[A], uv_o[B]
            uvs.append(np.stack((uva, uva, uvb, uvb), 1))
        V = np.vstack(verts)
        F = np.vstack(faces_all)
        uvloops = np.concatenate([np.reshape(x, (-1, 2)) for x in uvs], 0)
        mi = np.concatenate(mids)
        if len(uvloops) != len(F) * 4:
            raise RuntimeError(f"{name}: uv loops {len(uvloops)} != {len(F) * 4}")
        return ctx.mesh(name=name, v=V, fs=F, mats=mats, weights="hips", uv=uvloops, mat_idx=mi,
                        outline=line, line=line_col, fine=(fine if name == "sk_tail_guard_lining" else 0), crease=0, normals="keep")


    def _panel(ctx: Ctx, name: str, p: F64, u: F64, v: F64, mats: Materials, dye: int | Ints = 0, *,
               tube: bool = False, flip: bool = False, keep: Bools | None = None, reverse: int = 0,
               thick: float = .0017, line: float = .0018, fine: int = 0,
               rim: tuple[int, int] | None = None) -> bpy.types.Object:
        return _cloth(ctx, name, p, u, v, mats, dye=dye, keep=keep, tube=tube, thick=thick, reverse=reverse,
                      line=line, fine=fine, inward=flip, rim=rim)


    # --------------------------------------------------------------------------- swept cords
    @final
    class _Cords:
        """Accumulate round piping / welt cords into one smooth mesh (hips)."""
        def __init__(self) -> None:
            self.points: list[F64] = []
            self.faces: list[tuple[int, ...]] = []
            self.uvs: list[F64] = []
            self.count = 0

        def add(self, path: F64, radius: float, *, sides: int = 8, closed: bool = False,
                ref: F64 | Point | None = None) -> None:
            path = np.asarray(path, float)
            orig_n = len(path)
            if closed:
                path = np.vstack((path, path[:1]))
            n = len(path)
            t = np.gradient(path, axis=0) if not closed else np.roll(path, -1, 0) - np.roll(path, 1, 0)
            t = _unit(t)
            if ref is None:
                r0 = np.array((0., 0., 1.))
                if abs(float(t[0] @ r0)) > .9:
                    r0 = np.array((1., 0., 0.))
                nrm = np.empty_like(path)
                nrm[0] = _unit(r0 - t[0] * (r0 @ t[0]))
                for i in range(1, n):
                    nrm[i] = _unit(nrm[i - 1] - t[i] * (nrm[i - 1] @ t[i]))
            else:
                r = np.asarray(ref, float)
                if r.ndim == 1:
                    r = np.broadcast_to(r, path.shape)
                elif closed and len(r) == orig_n:
                    r = np.vstack((r, r[:1]))
                nrm = _unit(r - t * (r * t).sum(1, keepdims=True))
            b = _unit(np.cross(t, nrm))
            ang = np.arange(sides) / sides * 2 * pi
            ring = path[:, None, :] + radius * (cos(ang)[None, :, None] * nrm[:, None, :] + sin(ang)[None, :, None] * b[:, None, :])
            base = self.count
            idx = base + np.arange(n * sides).reshape(n, sides)
            quads = np.stack((idx[:-1], np.roll(idx[:-1], -1, 1), np.roll(idx[1:], -1, 1), idx[1:]), -1).reshape(-1, 4)
            self.faces.extend(map(tuple, quads.tolist()))
            acc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            uu = np.stack(np.broadcast_arrays(acc[:, None], np.arange(sides)[None, :] / sides), -1)
            self.points.append(ring.reshape(-1, 3))
            self.uvs.append(uu.reshape(-1, 2))
            self.count += n * sides

        def finish(self, ctx: Ctx, name: str, mats: Materials, *, line: float = .00045, fine: int = 1) -> None:
            if not self.points:
                return
            _ = ctx.mesh(name=name, v=np.vstack(self.points), fs=self.faces, mats=mats, weights="hips",
                         uv=np.vstack(self.uvs), outline=line, line=HEM_LINE, fine=fine, crease=0, normals="auto")


    # --------------------------------------------------------------------------- gathered tiers
    _OM_MIN: Final[float] = 18.
    _OM_MAX: Final[float] = 64.
    _OM_STEP: Final[float] = 2.
    _NOM: Final[int] = 40
    _NTAU: Final[int] = 129
    _TAU: Final[F64] = np.linspace(0., 1., _NTAU)


    def _meander_tables() -> tuple[F64, F64]:
        t = np.linspace(0., 1., 241)
        mx = np.empty((_NOM, _NTAU))
        my = np.empty((_NOM, _NTAU))
        for i in range(_NOM):
            om = np.deg2rad(_OM_MIN + i * _OM_STEP)
            ang = om * sin(2 * pi * t)
            x = np.r_[0., np.cumsum(.5 * (cos(ang[1:]) + cos(ang[:-1])))]
            y = np.r_[0., np.cumsum(.5 * (sin(ang[1:]) + sin(ang[:-1])))]
            x /= x[-1]
            y = (y - y.min()) / (y.max() - y.min())
            mx[i] = np.interp(_TAU, t, x)
            my[i] = np.interp(_TAU, t, y)
        return mx, my


    _MX, _MY = _meander_tables()


    def _meander(om: F64, tau: F64) -> tuple[F64, F64]:
        om = np.clip(np.asarray(om, float), _OM_MIN, _OM_MAX)
        tau = np.clip(np.asarray(tau, float), 0., 1.)
        oi = (om - _OM_MIN) / _OM_STEP
        i0 = np.clip(np.floor(oi).astype(int), 0, _NOM - 2)
        fo = oi - i0
        ti = tau * (_NTAU - 1)
        j0 = np.clip(np.floor(ti).astype(int), 0, _NTAU - 2)
        ft = ti - j0

        def pick(tab: F64) -> F64:
            a = tab[i0, j0] * (1 - ft) + tab[i0, j0 + 1] * ft
            b = tab[i0 + 1, j0] * (1 - ft) + tab[i0 + 1, j0 + 1] * ft
            return a * (1 - fo) + b * fo

        return pick(_MX), pick(_MY)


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


    _TIERS: Final[tuple[_Tier, ...]] = (
        _Tier("lace", .922, .000, .872, 9, 32, (34., 60.), .0080, .011, .000, 0, 11),
        _Tier("petal", .965, .000, .910, 11, 28, (36., 62.), .0075, .012, .026, 1, 23),
        _Tier("organza", -1., -.014, .952, 13, 26, (34., 64.), .0085, .013, .052, 1, 37),
    )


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
        skew_k = .55 * (rng.random(M) * 2 - 1)
        dip_k = T.dip * (.35 + .65 * rng.random(M))
        wob_k = .0045 * (rng.random(M) * 2 - 1)
        q = np.arange(C)
        k = q // sub
        tau = (q % sub) / sub
        u = q / C
        a_seam = -pi + 2 * pi * u
        ztop = _band_edges(a_seam)[1]
        z_top = (ztop - T.drop) if T.seam < 0. else np.full(C, T.seam)
        _, y_hem = _meander(om_k[k], tau)
        z_hem = T.hem - dip_k[k] * y_hem + wob_k[k]
        rows = np.r_[np.linspace(0., .30, 13), np.linspace(.30, .80, 11)[1:], .845, .885, .918, .945, .966, .982, .993, .999, 1.0]
        R = len(rows)
        P = np.empty((R, C, 3))
        AA = np.empty((R, C))
        for i, vv in enumerate(rows):
            om_v = 24. + (om_k[k] - 24.) * float(vv) ** .8
            x, y = _meander(om_v, tau)
            ang = b[k] + (b[k + 1] - b[k]) * x
            z = z_top + (z_hem - z_top) * vv
            g = .06 + .94 * float(vv) ** 1.20
            flutter = .0032 * sin(2 * pi * (2.0 * tau + .37 * k)) * ss(.35, 1., vv) * float(vv)
            gather = .0014 * cos(2 * pi * 3.0 * tau + .9 * k) * (1. - ss(.02, .5, vv))
            ex = T.extra + 2.0 * amp_k[k] * y * g + flutter + gather
            AA[i] = ang
            P[i] = _shell(ang, z, ex)
        P = _tuck(AA, P[..., 2], P, clear=.0094 + .0061 * max(0, _TIERS.index(T) - 1))
        U = np.broadcast_to(np.r_[u, 1.][None, :], (R, C + 1)).copy()
        V = np.broadcast_to(rows[:, None], (R, C + 1)).copy()
        P2 = np.concatenate((P, P[:, :1]), axis=1)
        vc = .5 * (rows[:-1] + rows[1:])
        zc = z_top[None, :] + (T.hem - z_top[None, :]) * vc[:, None]
        a1 = np.abs(_wrap(AA[:-1] - pi))
        a2 = np.abs(_wrap(AA[1:] - pi))
        near_pi = (np.minimum(a1, a2) < NOTCH_HALF - .010) | ((a1 + a2) * .25 < NOTCH_HALF - .030)
        notch = near_pi & (zc > NOTCH_Z)
        _cloth(ctx, "sk_flounce_" + T.name, P2, U, V, [m.shadow if T.mat == 0 else m.pearl, m.lining],
               dye=0, keep=~notch, tube=True, thick=.00125, reverse=1, line=.00072, fine=1, rim=(0, 1))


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


    def _tuck(A: F64, Z: F64, P: F64, clear: float = .0094, slope: float = 3.0, delay: float = .0040) -> F64:
        """Pull cloth near and above the band bottom inside the band, then let it
        blossom back out smoothly so the seam under the band never opens a gap."""
        a = np.asarray(A, float)
        z = np.asarray(Z, float)
        top, bot = _band_edges(a)
        frac = np.clip((top - z) / (top - bot), 0., 1.)
        rc = _band_r(a, np.clip(z, bot, top), frac) - clear + slope * np.maximum(bot - delay - z, 0.)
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

    # --------------------------------------------------------------------------- tail port grids
    def _ported_grid(a: F64, top: float | F64, hem: float | F64, extra_fn, *, tube: bool,
                     above: int = 10, span: int = 10, below: int = 16, off: float | None = None,
                     hole_x: float = HOLE_X, hole_h: float = HOLE_H):
        """Lat-long cloth grid (strict radial graph, never warped) with an oval
        vent cut around PORT_Z.  Only the vertex rows of the vent zone move: in
        every column inside the hole's angular span they are snapped so that the
        hole boundary is an exact smooth oval while rows outside stay untouched.
        Because (angle -> azimuth, row -> z) stays monotone the sheet cannot fold."""
        a = np.asarray(a, float)
        C = a.size
        R = above + span + below + 1
        jc = above + span / 2.
        half = span / 2.
        top_arr = np.broadcast_to(np.asarray(top, float), (C,))
        hem_arr = np.broadcast_to(np.asarray(hem, float), (C,))
        Z = np.empty((R, C))
        for r_ in range(R):
            if r_ <= jc - half + 1e-9:
                t = r_ / (jc - half)
                Z[r_] = top_arr + (PORT_Z + hole_h - top_arr) * t
            elif r_ >= jc + half - 1e-9:
                t = (r_ - (jc + half)) / (R - 1 - (jc + half))
                Z[r_] = (PORT_Z - hole_h) + (hem_arr - (PORT_Z - hole_h)) * t
            else:
                t = (r_ - (jc - half)) / span
                Z[r_] = (PORT_Z + hole_h) + ((PORT_Z - hole_h) - (PORT_Z + hole_h)) * t
        AA = np.broadcast_to(a[None, :], (R, C)).copy()
        q = np.arange(C, dtype=float)
        if tube:
            cpr = C / (2 * pi)
        else:
            cpr = (C - 1) / float(a[-1] - a[0])
        ex_pi = float(np.asarray(extra_fn(np.array(pi), np.array(PORT_Z)), float).reshape(-1)[0])
        r_p = float(_shell_r(np.array(pi), np.array(PORT_Z), ex_pi, off))
        dA = float(np.arcsin(min(1., hole_x / r_p)))
        da_col = _wrap(a - pi)
        inside = np.abs(da_col) < dA
        dz_col = hole_h * np.sqrt(np.maximum(0., 1. - (da_col / dA) ** 2))
        # Columns inside the hole span: rows above..above+span run from the snapped
        # upper oval edge down to the snapped lower edge, then continue to the hem.
        # Columns outside: the same rows simply run from z0+hole_h straight to the
        # hem, so the hem is never crossed by the vent rows (monotone everywhere).
        for r_ in range(above + 1, R):
            t_out = (r_ - above) / float(R - 1 - above)
            z_out = (PORT_Z + hole_h) + (hem_arr - (PORT_Z + hole_h)) * t_out
            if r_ <= above + span:
                fr = (r_ - above) / span
                zl = PORT_Z + dz_col * (1. - 2. * fr)
            else:
                fr = (r_ - (above + span)) / float(R - 1 - (above + span))
                zl = (PORT_Z - dz_col) + (hem_arr - (PORT_Z - dz_col)) * fr
            Z[r_] = np.where(inside, zl, z_out)
        EX = np.broadcast_to(np.asarray(extra_fn(AA, Z), float), Z.shape)
        P = _shell(AA, Z, EX, off)
        U = np.broadcast_to((q / C if tube else q / (C - 1))[None, :], (R, C)).copy()
        V = np.broadcast_to((np.arange(R) / (R - 1))[:, None], (R, C)).copy()
        if tube:
            a_c = -pi + 2 * pi * (q + .5) / C
        else:
            a_c = .5 * (a[:-1] + a[1:])
        da_c = _wrap(a_c - pi)
        hc = (np.arange(R - 1)[:, None] + .5 - jc) / half
        vent = (np.abs(hc) < 1.0) & (np.abs(da_c)[None, :] < dA)
        return P, U, V, vent, AA, Z, dA

    def _wrap_tube(*arrays: F64) -> tuple[F64, ...]:
        return tuple(np.concatenate((x, x[:, :1]), axis=1) for x in arrays)


    def _iso_curve(P: F64, Z: F64, target: F64) -> F64:
        """Point on every grid column at the height target[j] (monotone rows)."""
        C = P.shape[1]
        out = np.empty((C, 3))
        for j in range(C):
            zj = Z[:, j]
            idx = np.argsort(zj)
            zs = zj[idx]
            for c in range(3):
                out[j, c] = np.interp(target[j], zs, P[idx, j, c])
        return out


    # --------------------------------------------------------------------------- pieces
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


    def _back(ctx: Ctx, m: _Palette) -> None:
        n = 180
        a = pi + np.linspace(-BACK_HALF, BACK_HALF, n + 1)
        top = _band_edges(a)[1] + .016
        hem = _back_hem(a)
        P, U, V, vent, TH, Z2, _pw = _ported_grid(a, top, hem, _back_extra, tube=False, above=10, span=10, below=16)
        P = _tuck(TH, Z2, P)
        R = P.shape[0]
        nfr = R - 1

        dye = np.zeros((nfr, n), int)
        dye[nfr - 2:, :] = 1
        dye[nfr - 8:nfr - 6, :] = 1
        dye[:, :2] = 1
        dye[:, -2:] = 1
        acol = .5 * (a[:-1] + a[1:])
        near_port = np.abs(_wrap(acol - pi)) < _pw + .12
        dye[nfr - 2:, near_port] = 0
        dye[nfr - 8:nfr - 6, near_port] = 0
        _cloth(ctx, "sk_back_eclipse", P, U, V, [m.navy, m.gold, m.ink], dye=dye, keep=~vent, thick=.0018,
               reverse=2, line=.0013, fine=1, rim=(1, 2))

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
        faces = []
        mm = []
        for i in range(mrows):
            i2 = (i + 1) % mrows
            for j in range(n):
                j2 = (j + 1) % n
                faces.append((i * n + j, i2 * n + j, i2 * n + j2, i * n + j2))
                mid = ph[i] + (pi / mrows)
                mm.append(1 if float(cos(mid)) > .935 else 0)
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
        Pf, Uf, Vf = _wrap_tube(Pf, Uf, Vf)
        _cloth(ctx, "sk_tail_guard_lining", Pf, Uf, Vf, [m.ink], tube=True, thick=.0009, reverse=0,
               line=.00055, fine=1, inward=True, rim=(0, 0))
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

    def _front_fields(U: F64, V: F64, A: F64):
        ztop = _band_edges(A)[1]
        z_top = ztop + .016
        u0 = .40
        notch = np.maximum(0., 1. - np.abs(U - u0) / .105)
        z_h = .887 + .038 * U - .014 * (1 - U) ** 3 + .038 * notch ** 1.08 + .0025 * sin(5 * pi * U)
        Z = z_top + (z_h - z_top) * V
        base_ex = .004 + .030 * ss(0., .10, ztop - Z)
        env = _ruffle_extra(A, Z) + .004
        folds = (.0045 * np.exp(-((U - .17) / .13) ** 2) - .0030 * np.exp(-((U - .56) / .105) ** 2)
                 + .0035 * np.exp(-((U - .80) / .11) ** 2)) * ss(.06, .92, V) * sin(pi * np.clip(V, 0., 1.)) ** .55
        return A, Z, z_h, base_ex, env, folds


    def _front_point(A: F64, Z: F64, base_ex: F64, env: F64, folds: F64, lift: float = 0.) -> F64:
        z_eff = Z + .22 * np.maximum(1.03 - Z, 0.)
        lag_r = _shell_r(A, z_eff, 0.)
        true_r = _shell_r(A, Z, 0.)
        r = np.maximum(lag_r + base_ex + folds, true_r + env + folds) + lift
        return _xyz(r * sin(A), AXIS_Y - r * cos(A), Z)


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
        A, Z, z_h, base_ex, env, folds = _front_fields(U, V, -.68 - .19 * V + (1.14 + .32 * V) * U)
        P = _tuck(A, Z, _front_point(A, Z, base_ex, env, folds))

        dye = np.zeros((mr, n), int)
        dye[mr - 2:, :] = 1
        dye[mr - 8:mr - 6, :] = 1
        dye[:, :2] = 1
        dye[:, -2:] = 1
        dye[46:64, 69:-2] = 3
        dye[45:46, 69:-2] = 1
        dye[46:64, 69:70] = 1
        _cloth(ctx, "sk_front_eclipse", P, U, V, [m.navy, m.gold, m.ink, m.blue], dye=dye, thick=.0018,
               reverse=2, line=.0014, fine=1, rim=(1, 2))

    def _band(ctx: Ctx, m: _Palette) -> None:
        n = 192
        a = np.r_[-pi + 2 * pi * np.arange(n) / n, pi]
        fr = np.array([0., .04, .10, .22, .38, .55, .72, .86, .95, 1.0])
        R = len(fr)
        A = np.broadcast_to(a[None, :], (R, n + 1)).copy()
        F = np.broadcast_to(fr[:, None], (R, n + 1)).copy()
        top, bot = _band_edges(A)
        Z = top + (bot - top) * F
        r = _band_r(A, Z, F)
        P = _xyz(r * sin(A), AXIS_Y - r * cos(A), Z)
        U = np.broadcast_to((np.arange(n + 1) / n)[None, :], (R, n + 1)).copy()
        V = F.copy()
        dye = np.zeros((R - 1, n), int)
        dye[1] = 1
        dye[7] = 1
        _cloth(ctx, "sk_V_band", P, U, V, [m.navy, m.gold, m.ink], dye=dye, tube=True, thick=.0022,
               reverse=2, line=.0012, fine=1, rim=(0, 2), lining_out=True)



    # --------------------------------------------------------------------------- swallowtails
    def _swallow(ctx: Ctx, m: _Palette, metal: "_Metal", s: int) -> None:
        """Bias-cut side tail.  .L is the long sail, .R is shorter: a true asymmetric pair."""
        n, mr = 52, 52
        u = np.linspace(0., 1., n + 1)
        v = np.linspace(0., 1., mr + 1)
        U, V = np.meshgrid(u, v)
        if s > 0:
            ac0, drift, hw_top, hw_mid, taper = 2.28, .10, .24, .44, .93
            zf, zb, fork = .665, .610, .030
            r_star = .0285
        else:
            ac0, drift, hw_top, hw_mid, taper = 2.22, -.07, .24, .42, .93
            zf, zb, fork = .692, .640, .024
            r_star = .0250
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
        P = _tuck(A, Z, _xyz(r * sin(A), AXIS_Y - r * cos(A), Z), clear=.0052)

        uc = .25 * (U[:-1, :-1] + U[:-1, 1:] + U[1:, :-1] + U[1:, 1:])
        vc = .25 * (V[:-1, :-1] + V[:-1, 1:] + V[1:, :-1] + V[1:, 1:])
        gold = (vc > .966) | (uc < .032) | (uc > .968) | ((vc > .892) & (vc < .906))
        dye = np.where(gold, 2, np.where(vc > .52, 1, 0))
        accent = (uc > .86) & (vc > .70) & (vc < .892)
        dye = np.where(accent, 4, dye)
        name = "sk_swallow." + ("L" if s > 0 else "R")
        _cloth(ctx, name, P, U, V, [m.silk, m.space if s < 0 else m.violet, m.gold, m.violet, m.blue],
               dye=dye, thick=.0024, reverse=3, line=.0018, fine=1, inward=s < 0, rim=(2, 3))
        ae = np.arctan2(P[..., 0], -(P[..., 1] - AXIS_Y))
        # faceted star hanging from the trailing tip
        tip = P[-1, -1]
        out = _radial(ae[-1, -1])
        nstar = _unit(out * .38 + np.array((0., -1., .06)))
        sc = tip + out * .0040 + np.array((0., 0., -(.0068 + 1.03 * r_star)))
        _spark(ctx, "sk_star_swallow." + ("L" if s > 0 else "R"), sc, r_star, tuple(nstar.tolist()))
        _thread(tip + out * .0040, 0., sc, r_star, nstar)


    # --------------------------------------------------------------------------- comet streamers
    def _comet(ctx: Ctx, m: _Palette, metal: "_Metal", s: int) -> None:
        n, mr = 14, 56
        u = np.linspace(0., 1., n + 1)
        v = np.linspace(0., 1., mr + 1)
        U, V = np.meshgrid(u, v)
        if s > 0:
            drop, wmax, r_tip, r_drop = .505, .0205, .0130, .0280
        else:
            drop, wmax, r_tip, r_drop = .478, .0195, .0125, .0265
        ac = s * (1.36 + .26 * V ** 1.05)
        zc = 1.044 - drop * V - .010 * sin(pi * V)
        z_eff = zc + .32 * np.maximum(1.02 - zc, 0.)
        lag_r = _shell_r(ac, z_eff, 0.)
        true_r = _shell_r(ac, zc, 0.)
        env = _ruffle_extra(ac, zc) + .010
        prof = .018 + .034 * ss(.18, .60, V) - .006 * ss(.84, 1., V)
        rc = np.maximum(lag_r + prof, true_r + env)
        Pc = _xyz(rc * sin(ac), AXIS_Y - rc * cos(ac), zc)
        e_theta = _xyz(cos(ac), sin(ac), np.zeros_like(ac))
        e_out = _radial(ac)
        # width across the ray, bow along the ray: the azimuth shift stays strictly
        # proportional to (2U-1), so even the pinched tip remains a radial graph.
        dwidth = e_theta
        bow_dir = e_out
        w = (.0042 + wmax * sin(pi * V) ** 1.1) * (1. - .52 * ss(.80, 1., V))
        d = 2 * U - 1
        P = Pc + (d * w)[..., None] * dwidth + (.0030 * (1 - d * d))[..., None] * bow_dir
        P = _tuck(ac, zc, P, clear=.0052)
        uc = .5 * (U[:-1, :-1] + U[:-1, 1:])
        braid = (uc <= .095) | (uc >= .905)
        dye = np.where(braid, 1, 0)
        name = "sk_comet." + ("L" if s > 0 else "R")
        _cloth(ctx, name, P, U, V, [m.space, m.gold, m.navy], dye=dye, thick=.0018, reverse=2,
               line=.0013, fine=1, inward=s < 0, rim=(1, 2))
        tip = P[-1, n // 2]
        nstar = _unit(_radial(ac[-1, n // 2]) * .35 + np.array((0., -1., .04)))
        z1 = float(tip[2]) - .0045 - 1.03 * r_tip
        sc1 = np.array((tip[0], tip[1] - .0030, z1))
        _spark(ctx, "sk_star_comet_" + ("L" if s > 0 else "R") + "_tip", sc1, r_tip, tuple(nstar.tolist()))
        z2 = z1 - 1.03 * r_tip - .0075 - 1.03 * r_drop
        sc2 = np.array((tip[0], tip[1] - .0040, z2))
        _spark(ctx, "sk_star_comet_" + ("L" if s > 0 else "R") + "_drop", sc2, r_drop, tuple(nstar.tolist()))
        up_n = _star_up(nstar)
        _thread_point(tip, sc1, r_tip, nstar)
        bot1 = sc1 - (r_tip + .0012) * up_n + np.array((0., -.0008, 0.))
        _thread_point(bot1, sc2, r_drop, nstar)

    # --------------------------------------------------------------------------- metal fittings and chains
    def _spark(ctx: Ctx, name: str, center: F64, radius: float, normal: tuple[float, float, float],
               gold_only: bool = False) -> None:
        _star(ctx=ctx, name=name, center=np.asarray(center, float).reshape(3), radius=float(radius),
              bone="hips", normal=normal, gold_only=gold_only)


    @final
    class _Metal:
        """Smooth hollow chain links and jump rings; stars come from gemini_accessories."""
        def __init__(self) -> None:
            self.points: list[F64] = []
            self.faces: Faces = []
            self.ids: list[int] = []
            self.count = 0

        def add(self, coords: F64) -> Ints:
            start = self.count
            arr = np.asarray(coords, float).reshape(-1, 3)
            self.points.append(arr)
            self.count += len(arr)
            return np.arange(start, self.count)

        def face(self, ids: tuple[int, ...], mat: int = 0) -> None:
            self.faces.append(ids)
            self.ids.append(mat)

        def _sweep(self, orbit: F64, outward: F64, normal: F64, wire: float, nv: int) -> None:
            nu = len(orbit)
            q = np.arange(nv)[None, :] * (2 * pi / nv)
            p = orbit[:, None, :] + wire * (cos(q)[..., None] * outward[:, None, :] + sin(q)[..., None] * normal[None, None, :])
            rows = self.add(p.reshape(-1, 3)).reshape(nu, nv)
            for i in range(nu):
                a, b = rows[i], rows[(i + 1) % nu]
                for j in range(nv):
                    self.face((int(a[j]), int(b[j]), int(b[(j + 1) % nv]), int(a[(j + 1) % nv])))

        def eye(self, center: F64, axis: F64 = (0., 0., 1.), twist: float = 0., rx: float = .0054,
                ry: float = .0034, wire: float = .00095, nu: int = 24, nv: int = 8) -> None:
            axis = _unit(np.asarray(axis, float).reshape(3))
            up = np.array((0., -1., 0.))
            h = np.cross(axis, up)
            if float(np.linalg.norm(h)) < 1e-5:
                h = np.cross(axis, (1., 0., 0.))
            h = _unit(h)
            w = h * cos(twist) + np.cross(axis, h) * sin(twist)
            normal = np.cross(axis, w)
            t = np.arange(nu)[:, None] * (2 * pi / nu)
            orbit = center + rx * cos(t) * axis + ry * sin(t) * w
            outward = _unit(ry * cos(t) * axis + rx * sin(t) * w)
            self._sweep(orbit, outward, normal, wire, nv)

        def ring(self, center: F64, normal: F64, radius: float, wire: float, nu: int = 20, nv: int = 6) -> None:
            n = _unit(np.asarray(normal, float).reshape(3))
            u = np.cross(n, np.array((0., 0., 1.)))
            if float(np.linalg.norm(u)) < 1e-5:
                u = np.cross(n, (1., 0., 0.))
            u = _unit(u)
            v = np.cross(n, u)
            t = np.arange(nu)[:, None] * (2 * pi / nu)
            orbit = center + radius * (cos(t) * u + sin(t) * v)
            outward = cos(t) * u + sin(t) * v
            self._sweep(orbit, outward, n, wire, nv)

        def chain(self, curve, *, rx: float = .0047, ry: float = .0030, wire: float = .00088,
                  spacing: float = .0063) -> None:
            """Lay oval links at equal ARC LENGTH along the curve (exact interlock:
            rx=5.2mm, ry=3.2mm, wire=0.94mm, pitch=6.9mm leaves 1.6mm play)."""
            g = np.linspace(0., 1., 401)
            p = curve(g)
            s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            L = float(s[-1])
            count = max(2, int(round(L / spacing)) + 1)
            gg = np.interp(np.linspace(0., L, count), s, g)
            pts = curve(gg)
            tang = _unit(np.gradient(pts, axis=0))
            for i, (c, t) in enumerate(zip(pts, tang, strict=True)):
                self.eye(c, t, ((.5 * pi) if i % 2 else 0.), rx, ry, wire)
        def finish(self, ctx: Ctx, m: _Palette) -> None:
            v = np.vstack(self.points)
            _ = ctx.mesh(name="sk_astral_gold", v=v, fs=self.faces, mats=[m.gold], weights="hips",
                         uv=v[:, (0, 2)] + (.5, -.25), mat_idx=np.asarray(self.ids, int), line="#38244d",
                         outline=.00087, fine=0, smooth=True, crease=0, normals="auto")


    def _front_cover_r(a: F64, z: F64) -> F64:
        drop = _band_edges(a)[1] - z
        base = .004 + .030 * ss(0., .10, drop)
        env = _ruffle_extra(a, z) + .004
        return _shell_r(a, z, np.maximum(base, env))


    def _back_cover_r(a: F64, z: F64) -> F64:
        return _shell_r(a, z, _back_extra(a, z))


    def _star_radial(a: float, frac: float, lift: float = 0., extra: float = .006) -> tuple[F64, F64]:
        p = _band_point(np.asarray(a), np.asarray(frac), lift)
        n = _radial(np.asarray(a))
        return p + extra * n, n


    def _chains(ctx: Ctx, m: _Palette, metal: _Metal) -> None:
        da = .638
        f_hook = 1.10
        lift_hook = .0100
        z_hook = float(_band_point(np.asarray(da), np.asarray(f_hook))[2])
        LIFT = .0155

        def anchor(a: F64) -> F64:
            return _band_point(a, np.full_like(np.asarray(a, float), f_hook), lift_hook)

        def front_pt(a: F64, z: F64, lift: float) -> F64:
            r = _front_cover_r(np.asarray(a, float), np.asarray(z, float)) + lift
            return _xyz(r * sin(a), AXIS_Y - r * cos(a), z)

        def end_pt(a: F64, z: F64, lift: float) -> F64:
            r = _back_cover_r(np.asarray(a, float), np.asarray(z, float)) + lift
            return _xyz(r * sin(a), AXIS_Y - r * cos(a), z)

        def panel_cap(a: F64, z: F64, clear: float) -> F64:
            top, bot = _band_edges(a)
            frac = np.clip((top - z) / (top - bot), 0., 1.)
            return _band_r(a, np.clip(z, bot, top), frac) - clear + 3. * np.maximum(bot - .004 - z, 0.)

        def drape(a: F64, z: F64, p: F64, pe: F64, w: F64, safe_min: F64 | None = None,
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
            return drape(a, z, p, anchor(a), w, panel_cap(a, z, .0094) + .0150)

        a_end = .93

        def hip(t: F64) -> F64:
            t = np.atleast_1d(np.asarray(t, float))
            a = da + (a_end - da) * t ** 1.2 + .025 * sin(pi * t)
            z = z_hook - .048 * t ** 1.04
            p = front_pt(a, z, LIFT + .0030 * sin(pi * t))
            return drape(a, z, p, anchor(a), ss(0., .12, t))

        a_side = -1.02
        drop_s = .150

        def side(t: F64) -> F64:
            t = np.atleast_1d(np.asarray(t, float))
            a = -da + (a_side + da) * t ** 1.15 - .060 * sin(pi * t)
            z = z_hook - drop_s * t ** 1.04
            p = front_pt(a, z, LIFT + .0040 * sin(pi * t))
            return drape(a, z, p, anchor(a), ss(0., .12, t))

        def poly_curve(pts: F64):
            pts = np.asarray(pts, float)
            s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            s = s / s[-1]

            def f(g: F64) -> F64:
                g = np.atleast_1d(np.asarray(g, float))
                return np.stack([np.interp(g, s, pts[:, k]) for k in range(3)], -1)

            return f

        tt = np.linspace(0., 1., 321)
        main_pts = np.vstack((side(tt)[::-1], swag(tt)[1:], hip(tt)[1:]))
        # gently round the two waist junctions (side->swag, swag->hip) with a
        # diffusion smoother; fixed end links keep the anchors untouched.
        for _ in range(4500):
            main_pts[1:-1] = .25 * main_pts[:-2] + .5 * main_pts[1:-1] + .25 * main_pts[2:]
        metal.chain(poly_curve(main_pts))

        z_end = z_hook - .048
        nh = _unit(_radial(np.asarray(a_end + .03)) * .45 + np.array((0., -1., .02)))
        sc = front_pt(a_end + .030, z_end - .0045 - 1.04 * .034, .0175)
        _spark(ctx, "sk_star_hip_L", sc, .034, tuple(nh.tolist()))
        _thread(hip(np.asarray([1.]))[0], .0066, sc, .034, nh)

        a_mid = -da + (a_side + da) * .5 ** 1.15 - .03
        z_mid = z_hook - drop_s * .5 ** 1.04
        nm = _unit(_radial(np.asarray(a_mid - .01)) * .5 + np.array((0., -1., 0.)))
        bead = front_pt(a_mid - .01, z_mid - .0045 - .0120, .0225)
        _spark(ctx, "sk_star_side_R_bead", bead, .0105, tuple(nm.tolist()), gold_only=True)
        _thread(side(np.asarray([.5]))[0], .0066, bead, .0105, nm)
        z_side_end = z_hook - drop_s
        nr = _unit(_radial(np.asarray(a_side + .04)) * .5 + np.array((0., -1., .02)))
        sr = front_pt(a_side + .04, z_side_end - .0045 - 1.04 * .027, .0175)
        _spark(ctx, "sk_star_side_R", sr, .0270, tuple(nr.tolist()))
        _thread(side(np.asarray([1.]))[0], .0066, sr, .0270, nr)

        db = .56
        z_hb = float(_band_point(np.asarray(pi - db), np.asarray(f_hook))[2])

        def bswag(t: F64) -> F64:
            t = np.atleast_1d(np.asarray(t, float))
            a = pi - db + 2 * db * t
            z = z_hb - .052 * sin(pi * t) ** 1.12
            p = end_pt(a, z, LIFT)
            w = (sin(pi * np.clip(t, 0., 1.)) ** 2) ** .55
            return drape(a, z, p, anchor(a), w, panel_cap(a, z, .0094) + .0140, hard=True)

        bpts = bswag(tt)
        for _ in range(1200):
            bpts[1:-1] = .25 * bpts[:-2] + .5 * bpts[1:-1] + .25 * bpts[2:]
        metal.chain(poly_curve(bpts))

    def _eval_curve(f, t: F64) -> F64:
        return f(np.asarray(t, float))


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
            p, n = _star_radial(a, frac, 0., lift)
            nstar = _unit(n + np.array((0., 0., .03)))
            _spark(ctx, name, p, rad, tuple(nstar.tolist()))


    def build(ctx: Ctx) -> None:
        """Build the complete skirt set (every layer rigid to `hips`)."""
        _PENDANTS.clear()
        m = _palette()
        metal = _Metal()
        for T in _TIERS:
            _tier(ctx, m, T)
        _back(ctx, m)
        _tail_guard(ctx, m)
        _front(ctx, m)
        _band(ctx, m)
        for side in (-1, 1):
            _swallow(ctx, m, metal, side)
            _comet(ctx, m, metal, side)
        _stars(ctx)
        _chains(ctx, m, metal)
        metal.finish(ctx, m)
        _hanging_wires(ctx, m)
