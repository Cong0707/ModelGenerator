"""同一鞋楦上的饰带、后跟花结、堆袜、腿环和缀饰。"""
from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    from collections.abc import Sequence
    from dataclasses import dataclass
    from math import pi
    from typing import Final, final

    from common import shoes, shoelast_v8, toon
    from common.rig import Ctx, Faces, sweep
    from common.shoes import (
        _Skin, _TAU, _band, _blend, _columns_of_angles, _dashes, _grid_at,
        _grid_normal, _pipe, _ss, _stitches, _unit,
    )
    from common.bl import tree
    from common.kinds import F64
    from .gemini_accessories import star

    import bpy
    import numpy as np

    _COLS_LACE: Final[int] = 360
    _COLS_TULLE: Final[int] = 192
    _DOWN: Final[F64] = np.array([0., 0., -1.])


    def _round_rect(hu: float, hv: float, cr: float, ns: int = 5, na: int = 8) -> F64:
        """Counter-clockwise rounded rectangle outline in a local (x, y) plane."""
        corners = ((hu - cr, hv - cr, 0., pi/2.), (-hu + cr, hv - cr, pi/2., pi),
                   (-hu + cr, -hv + cr, pi, 1.5*pi), (hu - cr, -hv + cr, 1.5*pi, _TAU))
        arcs = [np.column_stack((cx + cr*np.cos(np.linspace(a0, a1, na)), cy + cr*np.sin(np.linspace(a0, a1, na))))
                for cx, cy, a0, a1 in corners]
        out: list[list[float]] = []
        for k in range(4):
            arc, nxt = arcs[k], arcs[(k + 1) % 4]
            out.extend(arc.tolist())
            p0, p1 = arc[-1], nxt[0]
            for tt in np.linspace(0., 1., ns + 2)[1:-1]:
                out.append((p0*(1. - tt) + p1*tt).tolist())
        return np.asarray(out)


    def _planar_loop(ctx: Ctx, name: str, centre: F64, e1: F64, e2: F64, r1: float, r2: float, tube: float,
                     bind: str, mats: Sequence[bpy.types.Material], *, n: int = 28, sides: int = 8,
                     power: float = 1., ink: float = .00035, fine: int = 0, layered: bool = False,
                     line: str = "#3A2545", outline: F64 | None = None) -> None:
        """Closed oval/superelliptic (or explicit rounded) cord loop in a plane; optionally lit by three golds."""
        c = np.asarray(centre, float)
        e1, e2 = _unit(np.asarray(e1, float)), _unit(np.asarray(e2, float))
        nrm = _unit(np.cross(e1, e2))
        if outline is not None:
            xy = np.asarray(outline, float)
            n = len(xy)
            pts = c + e1*xy[:, 0, None] + e2*xy[:, 1, None]
            tang = _unit(np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0))
        else:
            th = np.arange(n, dtype=float)*(_TAU/n)
            ct, st = np.cos(th), np.sin(th)
            sc, ss_ = np.sign(ct), np.sign(st)
            ac, asn = np.maximum(np.abs(ct), 1.e-7), np.maximum(np.abs(st), 1.e-7)
            pts = c + e1*(r1*sc*ac**power)[:, None] + e2*(r2*ss_*asn**power)[:, None]
            d1 = -r1*power*ac**(power - 1.)*st
            d2 = r2*power*asn**(power - 1.)*ct
            tang = _unit(e1*d1[:, None] + e2*d2[:, None])
        radial = _unit(np.cross(tang, nrm))
        phi = np.arange(sides, dtype=float)*(_TAU/sides)
        rings = pts[:, None] + tube*(radial[:, None]*np.cos(phi)[None, :, None] + nrm[None, None, :]*np.sin(phi)[None, :, None])
        faces: Faces = []
        ids: list[int] = []
        for i in range(n):
            i2 = (i + 1) % n
            for j in range(sides):
                j2 = (j + 1) % sides
                faces.append((i*sides + j, i*sides + j2, i2*sides + j2, i2*sides + j))
                if layered:
                    fm = .5*(phi[j] + phi[j2])
                    out = _unit(nrm*np.sin(fm) + radial[i]*np.cos(fm))
                    s = float(out @ nrm)
                    ids.append(1 if s > .55 else 2 if s < -.20 else 0)
                else:
                    ids.append(0)
        uv = np.empty((n, sides, 4, 2))
        for i in range(n):
            for j in range(sides):
                k = (i*sides + j)*4
                uv[i, j] = ((i/n, j/sides), (i/n, (j + 1)/sides), ((i + 1)/n, (j + 1)/sides), ((i + 1)/n, j/sides))
        _ = ctx.mesh(name=name, v=rings.reshape(-1, 3), fs=faces, mats=list(mats), weights=bind, mat_idx=ids,
                     uv=uv.reshape(-1, 2), outline=ink, fine=fine, crease=0., smooth=True, normals="auto", line=line)


    def _pillow(ctx: Ctx, name: str, centre: F64, e1: F64, e2: F64, e3: F64, rx: float, ry: float, rz: float,
                mat: bpy.types.Material, bind: str, *, nv: int = 9, nu: int = 18, ink: float = .0008,
                fine: int = 1, line: str = "#211638") -> None:
        """Rounded capsule with gently flattened ends, swept along a local axis."""
        c = np.asarray(centre, float)
        e1, e2, e3 = _unit(np.asarray(e1, float)), _unit(np.asarray(e2, float)), _unit(np.asarray(e3, float))
        s = np.cos(np.linspace(.13, pi - .13, nv))
        path = c[None, :] + e3[None, :]*(rz*s[:, None])
        prof = np.sqrt(np.maximum(0., 1. - s*s))
        sec = [(float(np.cos(t)), float(np.sin(t))) for t in np.linspace(0., _TAU, nu, endpoint=False)]
        v, fs, uv, _u = sweep(path, sec, rx*prof, ry*prof, up=tuple(e2), cap=True)
        _ = ctx.mesh(name=name, v=v, fs=fs, mats=mat, weights=bind, uv=uv, outline=ink, fine=fine,
                     crease=0., smooth=True, normals="auto", line=line)


    def _rgba_lace() -> F64:
        """A 2K guilt-free floral lace: eight pierced petals, braided header, picot hem."""
        w, h = 2048, 1024
        px = (np.arange(w, dtype=np.float32) + .5)[None, :]
        py = (np.arange(h, dtype=np.float32) + .5)[:, None]
        dx = ((px - 256.) % 512.) - 256.
        dy = py - 452.
        alpha = np.zeros((h, w), np.float32)
        height = np.zeros((h, w), np.float32)
        def smooth(edge: object, width: float, x: object) -> object:
            return np.clip((edge - x)/width + .5, 0., 1.)
        for j in range(8):
            th = j*pi/4.
            a = dx*np.cos(th) + dy*np.sin(th)
            b = -dx*np.sin(th) + dy*np.cos(th)
            t = np.clip((a - 26.)/156., 0., 1.)
            half = 8. + 43.*np.sin(pi*t)**.62
            body = smooth(half, 3., np.abs(b))*smooth(a, 2., 22.)*(1. - smooth(a, 2., 190.))
            eye = smooth(16., 2.5, np.abs(b))*smooth(46., 2.5, np.abs(a - 101.))
            tip = smooth(11., 2., np.hypot(a - 154., b))
            petal = np.clip(body - np.maximum(eye, tip), 0., 1.)
            alpha = np.maximum(alpha, petal)
            height = np.maximum(height, petal*(.72 + .28*np.cos(np.clip(np.abs(b)/(half + 1.e-3), 0., 1.)*pi/2.)))
        r = np.hypot(dx, dy)
        ring = smooth(4., 2., np.abs(r - 30.) - 8.)
        alpha = np.maximum(alpha, ring)
        height = np.maximum(height, ring*.95)
        for j in range(8):
            th = (j + .5)*pi/4.
            bead = smooth(5.2, 2., np.hypot(dx - 46.*np.cos(th), dy - 46.*np.sin(th)))
            alpha = np.maximum(alpha, bead)
            height = np.maximum(height, bead)
        for sgn in (-1., 1.):
            bx = dx - sgn*256.
            for off, rad in ((0., 17.), (48., 10.), (-48., 10.)):
                rb = np.hypot(bx, dy - off)
                bud = smooth(rad, 3., rb) - smooth(rad*.48, 2.5, rb)
                alpha = np.maximum(alpha, bud)
                height = np.maximum(height, bud*.9)
            stem = smooth(4., 2., np.abs(np.hypot(bx, dy*.9) - 86.))
            arc_mask = (np.abs(bx) < 30. + 22.*np.cos(dy*.03)) | ((dy > -236.) & (dy < 236.) & (np.abs(bx) < 92.))
            stem = stem*arc_mask
            alpha = np.maximum(alpha, stem)
            height = np.maximum(height, stem*.72)
        X = px/w*4.
        cord1 = smooth(11.5, 2.2, np.abs(py - (922. + 14.*np.sin(_TAU*X*8.))))
        cord2 = smooth(9.5, 2.2, np.abs(py - (886. + 14.*np.sin(_TAU*X*8. + pi))))
        ribbon = ((py > 944.) & (py < 982.)) + np.zeros_like(alpha)
        eyelets = np.zeros_like(alpha)
        for k in range(16):
            ex = (k + .5)*w/16.
            eyelets = np.maximum(eyelets, smooth(8.5, 2., np.hypot(((px - ex + w/2.) % w) - w/2., py - 963.)))
        ribbon = ribbon*(1. - eyelets)
        neck = (py > 1004.).astype(np.float32) + np.zeros_like(alpha)
        header = np.maximum(np.maximum(cord1, cord2), np.maximum(ribbon, neck))
        alpha = np.maximum(alpha, header)
        height = np.maximum(height, np.maximum(cord1, cord2)*.96)
        height = np.maximum(height, ribbon*.8)
        wave = 54. + 22.*np.cos(_TAU*dx/512.)
        hem = smooth(9., 2.2, np.abs(py - wave))
        alpha = np.maximum(alpha, hem)
        height = np.maximum(height, hem*.95)
        for k in range(8):
            ex = (k + .5)*w/8.
            ddx = ((px - ex + w/2.) % w) - w/2.
            dot = smooth(7., 2., np.hypot(ddx, py - 104.))
            alpha = np.maximum(alpha, dot)
            height = np.maximum(height, dot)
        # The fields between flowers are real cut-outs: the separate bobbinet below
        # shows through them, so no semi-transparent pixels are needed here.
        alpha = (alpha > .42).astype(np.float32)*np.clip(.5 + np.abs(alpha - .42)*8., .0, 1.)
        shade = .5 + .5*np.sin((px*.9 + py*1.15)*(_TAU/5.6))
        fine = .66 + .34*shade
        dark = np.array([.040, .022, .070], np.float32)
        mid = np.array([.240, .120, .390], np.float32)
        hi = np.array([.660, .500, .930], np.float32)
        k = np.clip(height*fine, 0., 1.)
        glint = np.clip((k - .72)*3.2, 0., 1.)[..., None]
        rgb = dark + (mid - dark)*k[..., None] + (hi - dark)*(glint*.72)
        return np.concatenate((np.clip(rgb, 0., 1.), np.clip(alpha, 0., 1.)[..., None]), axis=-1).astype(np.float32)


    def _rgba_tulle() -> F64:
        """Smoky violet bobbinet with larger dotted florets and a corded picot edge."""
        w, h = 2048, 1024
        # Drawn in the same 1024x512 design units at twice the pixel resolution.
        px = ((np.arange(w, dtype=np.float32) + .5)*.5)[None, :]
        py = ((np.arange(h, dtype=np.float32) + .5)*.5)[:, None]
        def smooth(edge: object, width: float, x: object) -> object:
            return np.clip((edge - x)/width + .5, 0., 1.)
        cell = 42.6667
        a1 = np.abs(((px + py) % cell)/cell - .5)*2.
        a2 = np.abs(((px - py) % cell)/cell - .5)*2.
        net = np.maximum(smooth(.10, .06, 1. - a1), smooth(.10, .06, 1. - a2))
        net = (net > .45).astype(np.float32)
        cross = (np.hypot(((px + py) % cell) - cell/2., 0.) < 5.) & (np.abs(((px - py) % cell) - cell/2.) < 5.)
        alpha = np.maximum(net, cross.astype(np.float32))
        DX = ((px - 256.) % 512.) - 256.
        DY = py - 256.
        for ox, oy in ((0., 0.), (256., 0.)):
            for sx in (-1., 1.):
                for sy in (-1., 1.):
                    alpha = np.maximum(alpha, smooth(14., 2.5, np.hypot(DX - ox - sx*32., DY - oy - sy*32.)))
        alpha = np.maximum(alpha, ((py < 30. + 8.*np.sin(px*_TAU/32.))).astype(np.float32))
        alpha = np.maximum(alpha, (py > 512. - 20.).astype(np.float32))
        col = np.array([.315, .205, .525], np.float32)[None, None, :]*(.80 + .20*(alpha[..., None] > .6))
        return np.concatenate((col + np.zeros((h, w, 3), np.float32), alpha[..., None]), axis=-1).astype(np.float32)


    def _packed_image(name: str, rgba: F64) -> bpy.types.Image:
        img = bpy.data.images.get(name)
        if img is not None:
            return img
        h, w = rgba.shape[:2]
        img = bpy.data.images.new(name, width=w, height=h, alpha=True)
        img.colorspace_settings.name = "sRGB"
        img.pixels.foreach_set(np.ascontiguousarray(rgba, dtype=np.float32).ravel())
        img.pack()
        img.update()
        return img


    def _pattern_material(name: str, image: bpy.types.Image, *, tint: tuple[float, float, float], spec: float,
                          rim: float, bump: float, gloss: float = 0.) -> bpy.types.Material:
        """Toon cloth cut by a packed RGBA pattern; the luminance drives a small thread relief."""
        mat = toon.toon(name, "#241536", "#120A20", spec=spec, spec_col="#E6D8FF", spec_size=.88, rim=rim)
        nt = tree(mat)
        g = nt.nodes["TOON"]
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = "PATTERN"
        tex.image = image
        tex.interpolation = "Cubic"
        tex.extension = "REPEAT"
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "UV"
        nt.links.new(uv.outputs[0], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], g.inputs["Base"])
        b = toon.Builder(nt)
        nt.links.new(b.mix(1., tex.outputs["Color"], (*tint, 1.), "MULTIPLY"), g.inputs["Shade"])
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(tex.outputs["Color"], bw.inputs[0])
        nb = nt.nodes.new("ShaderNodeBump")
        nb.inputs["Strength"].default_value = bump
        nb.inputs["Distance"].default_value = .0008
        nt.links.new(bw.outputs[0], nb.inputs["Height"])
        nt.links.new(nb.outputs["Normal"], g.inputs["Normal"])
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(tex.outputs["Alpha"], mix.inputs[0])
        nt.links.new(trans.outputs[0], mix.inputs[1])
        nt.links.new(g.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        if hasattr(mat, "surface_render_method"):
            # Alpha here is a pierced cut-out, not a soft haze: blended keeps the
            # petal and net edges clean without stochastic dither speckle.
            mat.surface_render_method = "BLENDED"
        if hasattr(mat, "use_transparent_shadow"):
            mat.use_transparent_shadow = True
        if gloss > 0.:
            _ = toon.gloss(mat, amount=gloss, color="#E6D8FF", rough=.34)
        return mat


    @final
    @dataclass(frozen=True, slots=True)
    class _Palette:
        sock: bpy.types.Material
        hem: bpy.types.Material
        lining: bpy.types.Material
        shoe: shoes.Palette
        strap: bpy.types.Material
        gold: bpy.types.Material
        gold_hi: bpy.types.Material
        gold_dk: bpy.types.Material
        bow: bpy.types.Material
        stitch: bpy.types.Material
        thigh_band: bpy.types.Material
        lace: bpy.types.Material
        tulle: bpy.types.Material


    def _palette() -> _Palette:
        sock = toon.toon("gem_shoe_sock", "#FBF3F2", "#CDBEDF", threshold=.20, rim=.36, tones=toon.CLOTH)
        hem = toon.toon("gem_shoe_sock_trim", "#F7EFF7", "#C6B8DB", threshold=.18, rim=.32, tones=toon.CLOTH)
        lining = toon.toon("gem_shoe_lining", "#CFC1E8", "#9683BA", rim=.26)
        shoe = shoes.palette()
        strap = toon.toon("gem_shoe_strap", "#7B53D8", "#382474", spec=.30, spec_col="#F6D8FF", spec_size=.76, rim=.42)
        gold = shoe.piping
        gold_hi = toon.gold("gem_shoe_gold_bright", rim=.94, stops=[(0., "#B3774E"), (.24, "#E8B584"),
                           (.44, "#FFF0D0"), (.58, "#FFFDF4"), (.72, "#FFE3B4"), (.86, "#D99C69"), (1., "#FFF9E6")])
        gold_dk = toon.gold("gem_shoe_gold_deep", rim=.52, stops=[(0., "#4E2B20"), (.30, "#805038"),
                            (.55, "#B67C53"), (.78, "#68402D"), (1., "#C99463")])
        bow = toon.toon("gem_shoe_bow", "#443A8F", "#211A4C", spec=.42, spec_col="#D8CFFF", spec_size=.74, rim=.52)
        _ = toon.silk(bow, wide="#6858B4", peak="#CDBFFF", broad=.42, narrow=.36, thread=.16, wave=.05, flat=.58)
        stitch = shoe.stitch
        thigh_band = toon.toon("gem_thigh_band", "#24183B", "#0D081C", spec=.36, spec_col="#CDB5FF", spec_size=.80, rim=.58)
        lace = _pattern_material("gem_thigh_lace_net", _packed_image("gem_thigh_lace_2048", _rgba_lace()),
                                 tint=(.70, .62, .88), spec=.25, rim=.45, bump=.32, gloss=.05)
        tulle = _pattern_material("gem_thigh_lace_tulle", _packed_image("gem_thigh_tulle_2048", _rgba_tulle()),
                                  tint=(.68, .62, .85), spec=.12, rim=.36, bump=.18)
        return _Palette(sock, hem, lining, shoe, strap, gold, gold_hi, gold_dk, bow, stitch, thigh_band, lace, tulle)


    @final
    @dataclass(frozen=True, slots=True)
    class _Strap:
        pts: F64
        nrm: F64
        v: F64
        a: F64


    def _strap_at(st: _Strap, j: float, v: float) -> tuple[F64, F64]:
        nv, nc = st.pts.shape[:2]
        vf = float(np.interp(v, st.v, np.arange(nv, dtype=float)))
        jf = float(np.clip(j, 0., nc - 1.))
        r0 = int(np.clip(np.floor(vf), 0, nv - 2))
        fr = vf - r0
        c0 = int(np.clip(np.floor(jf), 0, nc - 2))
        fc = jf - c0
        p = ((st.pts[r0, c0]*(1. - fc) + st.pts[r0, c0 + 1]*fc)*(1. - fr)
             + (st.pts[r0 + 1, c0]*(1. - fc) + st.pts[r0 + 1, c0 + 1]*fc)*fr)
        n = ((st.nrm[r0, c0]*(1. - fc) + st.nrm[r0, c0 + 1]*fc)*(1. - fr)
             + (st.nrm[r0 + 1, c0]*(1. - fc) + st.nrm[r0 + 1, c0 + 1]*fc)*fr)
        return p, _unit(n)


    def _strap(ctx: Ctx, m: _Palette, upper: F64, side: str, sd: float) -> _Strap:
        height, cols = upper.shape[:2]
        amax = 1.46
        nc = 85
        arc = np.linspace(-amax, amax, nc)
        cc = _columns_of_angles(arc, cols)
        v = np.array([-1., -.972, -.945, -.918, -.86, -.72, -.38, 0., .38, .72, .86, .918, .945, .972, 1.])
        nv = len(v)
        # Centre-line in (row, column) surface space: throat at the front centre,
        # sweeping down both quarters to the welt.  Band width follows the local
        # meridian metric, so every part of the strap has the same physical width.
        tt = np.abs(arc)/amax
        # Target plan curve: slightly bowed across the instep (higher at the sides).
        y_target = -.045 + .007*tt*tt
        i10, irim = 10, height - 1
        y10 = upper[i10, :, 1]
        yrim = upper[irim, :, 1]
        ci0 = np.floor(cc).astype(int) % cols
        ci1 = (ci0 + 1) % cols
        fc = cc - np.floor(cc)
        ya = y10[ci0]*(1. - fc) + y10[ci1]*fc
        yb = yrim[ci0]*(1. - fc) + yrim[ci1]*fc
        frac = np.clip((y_target - ya)/(yb - ya + 1.e-9), .02, .96)
        rc = np.clip(i10 + frac*(irim - i10), 11.5, 19.0)
        pr1 = _grid_at(upper, np.clip(rc + .35, 0., height - 1.), cc)
        pr0 = _grid_at(upper, np.clip(rc - .35, 0., height - 1.), cc)
        metric = np.linalg.norm(pr1 - pr0, axis=1)/.7
        dr = np.clip(.0082/(metric + 1.e-9), .25, 1.8)
        r_idx = np.clip(rc[None, :] + v[:, None]*dr[None, :], 0., height - 1.001)
        cols3 = np.broadcast_to(cc[None, :], (nv, nc))
        pp = _grid_at(upper, r_idx, cols3)
        nn = _grid_normal(upper, r_idx, cols3)
        lift = .0028 + .0017*(1. - v*v)[:, None] + .0011*np.exp(-((np.abs(v) - .93)/.055)**2)[:, None]
        pts = pp + nn*lift[:, :, None]
        dye = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1], int)
        _band(ctx, "gem_shoe_strap_" + side, pts, [m.strap, m.gold], dye, "foot." + side,
              us=np.linspace(0., 1., nc), vs=(v + 1.)*.5, wrap=False, ink=.0010, fine=1, normals="keep", line="#2B1B47")
        st = _Strap(pts, nn, v, arc)
        # twin rows of raised topstitching on the violet field, spaced by arc length
        js = np.linspace(2., nc - 3., 360)
        for row_i, vt in ((1, -.70), (2, .70)):
            samples = np.asarray([_strap_at(st, float(j), vt)[0] for j in js])
            pos, tang = _dashes(samples, .00265, skip=.003)
            nor = np.empty_like(pos)
            for k, cpt in enumerate(pos):
                idx = int(np.argmin(np.sum((samples - cpt)**2, axis=1)))
                _, n0 = _strap_at(st, float(js[idx]), vt)
                pos[k] = pos[k] + n0*.00072
                nor[k] = n0
            _stitches(ctx, f"gem_shoe_stitch_strap_{row_i}_{side}", pos, tang, nor, .00180, .00029, m.stitch, "foot." + side)
        return st


    def _buckle(ctx: Ctx, m: _Palette, st: _Strap, side: str, sd: float) -> None:
        bind = "foot." + side
        ab = sd*1.36
        jb = float(np.interp(ab, st.a, np.arange(len(st.a), dtype=float)))
        p, n = _strap_at(st, jb, 0.)
        eu = _unit(_strap_at(st, jb + .9, 0.)[0] - _strap_at(st, jb - .9, 0.)[0])
        ev = _unit(_strap_at(st, jb, .22)[0] - _strap_at(st, jb, -.22)[0])
        nrm = _unit(np.cross(eu, ev))
        if float(nrm @ n) < 0.:
            ev = -ev
            nrm = -nrm
        tr = .00165
        c = p + nrm*(tr + .00075)
        _planar_loop(ctx, "gem_shoe_buckle_" + side, c, eu, ev, .0102, .0088, tr, bind,
                     [m.gold, m.gold_hi, m.gold_dk], n=52, sides=8, ink=.00042, fine=0, layered=True, line="#3E2638",
                     outline=_round_rect(.0102, .0088, .0042, 5, 8))
        p_bar0, p_bar1 = p - ev*.0060, p + ev*.0060
        bar = np.array([p_bar0 + ev*(.0060*i/4.) for i in range(5)]) + nrm*(.00105 + .00078)
        _pipe(ctx, "gem_shoe_buckle_bar_" + side, bar, .00105, [m.gold], bind, ink=.00032, up=tuple(nrm), line="#3A2545")
        pin = np.array([p + nrm*.00405 + eu*(.0009 + (.0062 - .0009)*i/4.) for i in range(5)])
        _pipe(ctx, "gem_shoe_buckle_pin_" + side, pin, .00068, [m.gold_hi], bind, ink=.00026, up=tuple(nrm), line="#3A2545")
        a_s = sd*.36
        js = float(np.interp(a_s, st.a, np.arange(len(st.a), dtype=float)))
        ps, ns = _strap_at(st, js, 0.)
        r = .0132
        th = max(.0022, .14*r)
        star(ctx, "gem_shoe_buckle_gem_" + side, ps + ns*(.5*th + .00155), r, bind, normal=tuple(ns))


    def _bow(ctx: Ctx, m: _Palette, upper: F64, base: F64, edge: F64, side: str, sd: float) -> None:
        """Satin bow seated on the heel counter: puffed folded loops, split tails, knot and star."""
        bind = "foot." + side
        z_bow = float(edge[0] + .041)
        out = np.column_stack((base[:, 0] - sd*.050, base[:, 1] + .046, np.zeros(len(base))))*.010
        lip = base + out
        lip[:, 2] = edge
        allp = np.vstack((upper.reshape(-1, 3), lip))
        # Only the heel counter below the collar pushes the bow back; the ankle
        # opening above must not make the bow float off the heel.
        near = (np.abs(allp[:, 0] - sd*.048) <= .060) & (allp[:, 2] >= z_bow - .046) & (allp[:, 2] <= z_bow + .018)
        y_clear = float(allp[near, 1].max())
        anchor = np.array([sd*.048, y_clear + .0010, z_bow])
        sec_n = 12
        ang = np.linspace(0., _TAU, sec_n, endpoint=False)
        ribbon = [(float(np.sign(np.cos(t))*abs(np.cos(t))**.78), float(np.sign(np.sin(t))*abs(np.sin(t))**.78)) for t in ang]
        phi0 = .16
        for k in (-1., 1.):
            # A folded ribbon loop: two close strands nearly meet at the centre line,
            # leaving only a slim satin slit rather than an open ring.
            phi = np.linspace(phi0, _TAU - phi0, 44)
            u = k*(.0034 + .0305*(1. - np.cos(phi))*.5)
            w = .0094*np.sin(phi) + .0021*np.sin(2.*phi)
            # Bring the loop roots back to the knot face so the wings emerge from it.
            vv = .0040 + .0013*np.sin(phi*.5)
            path = anchor + np.column_stack((u, vv, w))
            hw = .0022 + .0050*np.sin(phi*.5)**.8
            # Keep the two strands of the folded loop from crossing in the middle:
            # the in-plane ribbon half-width is capped by the local strand gap.
            du = .0305*.5*np.sin(phi)
            dw = .0094*np.cos(phi) + .0042*np.cos(2.*phi)
            nz = np.abs(du)/(np.hypot(du, dw) + 1.e-12)
            cap = (np.abs(w) - .00085)/np.maximum(nz, .16)
            hw = np.clip(hw, .0017, np.maximum(cap, .0017))
            hh = .0010 + .0007*np.sin(phi*.5)
            tw = np.zeros_like(phi)
            v, fs, uv, _u = sweep(path, ribbon, hw, hh, up=(0., 1., 0.), twist=tw)
            _ = ctx.mesh(f"gem_shoe_bow_{side}_loop_{int(k + 1)}", v, fs, m.bow, bind, uv=uv, fine=1, crease=0.,
                         outline=.0008, line="#1E1538", normals="auto")
            s = np.linspace(0., 1., 28)
            # Tail roots sit under/behind the knot and a little wider, clear of the
            # now rear-shifted loop wings (positive y gap throughout).
            u = k*(.0056 + .0180*s + .0012*np.sin(pi*s))
            w = -.0090 - .0403*s + .0010*np.sin(_TAU*s)
            vv = .0085 + .0052*s + .0013*np.sin(pi*s)
            path = anchor + np.column_stack((u, vv, w))
            hw = .0026 + .0053*s
            hh = .0010 + .00035*s
            tw = k*.28*s
            v, fs, uv, _u = sweep(path, ribbon, hw, hh, up=(0., 1., 0.), twist=tw)
            _ = ctx.mesh(f"gem_shoe_bow_{side}_tail_{int(k + 1)}", v, fs, m.bow, bind, uv=uv, fine=1, crease=0.,
                         outline=.0008, line="#1E1538", normals="auto")
        _pillow(ctx, "gem_shoe_bow_" + side + "_knot", anchor + np.array([0., .0108, 0.]), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.),
                .0062, .0054, .0092, m.bow, bind, nv=9, nu=18, ink=.0008, fine=1)
        r = .0162
        th = max(.0022, .14*r)
        # Gold mounting hardware: a small rosette on the heel, a bridge shank and
        # the star riveted to the knot's back face, tilted slightly outward so it
        # also reads from the side instead of collapsing to an edge-on line.
        zb_col = upper[:, 0, 2]
        yb_col = upper[:, 0, 1]
        y_heel = float(np.interp(z_bow, np.maximum.accumulate(zb_col), yb_col))
        boss_y = y_heel + .00045 + .00099
        _pillow(ctx, "gem_shoe_bow_" + side + "_boss", np.array([anchor[0], boss_y, z_bow]),
                (1., 0., 0.), (0., 0., 1.), (0., 1., 0.), .0030, .0030, .0010, m.gold_hi, bind,
                nv=7, nu=16, ink=.00030, fine=1, line="#3E2638")
        knot_front = float(anchor[1] + .0108 - .0054)
        ys = np.linspace(boss_y + .00099 + .00038, knot_front - .00055, 6)
        shank = np.column_stack((np.full(len(ys), anchor[0]), ys, np.full(len(ys), z_bow)))
        _pipe(ctx, "gem_shoe_bow_" + side + "_shank", shank, .00155, [m.gold], bind, ink=.00030, fine=0,
              sides=10, up=(1., 0., 0.), line="#3E2638")
        ns = _unit(np.array([sd*.565, .825, 0.]))
        star(ctx, "gem_shoe_bow_star_" + side,
             anchor + np.array([0., .0108 + .0054 + .0011 + .27*th, 0.]), r, bind, normal=tuple(ns))


    # ---------------------------------------------------------------------------
    # Slouchy leg warmers.
    _WARM_CUFF_BOT: Final[float] = .350
    _WARM_TOP: Final[float] = .402


    def _body_ease(a: F64, z: F64, sd: float) -> F64:
        # A long, slightly slack knit tube.  Each roll bulges on one azimuth only and
        # tilts around the calf, so the silhouette gets rounded, hanging lobes instead
        # of a symmetric zigzag tube.
        base = .0114 + .0020*_ss(.24, .35, z) + .0082*_ss(.212, .112, z)
        base = base + .0014*np.sin(2.*a + 1.3 + 4.*z) + .0008*np.sin(3.*a - 5.*z + .4)
        out = np.zeros_like(z + a, dtype=float)
        rolls = ((.154, .026, .0135, .0115, .35), (.199, .032, .0165, .0145, 2.25),
                 (.247, .030, .0155, -.0125, 4.15), (.296, .034, .0135, .0130, 5.55))
        for zk, wk, ak, tk, ph in rolls:
            crest = zk + tk*np.sin(a - ph + sd*.45)
            dz = z - crest
            w = np.where(dz < 0., wk*.50, wk*1.02)
            side = .50 + .50*np.cos(a - ph + sd*.45 - .35)
            out = out + ak*np.exp(-(dz/w)**2)*side
        for zc, tc, ac, ph in ((.176, .012, -.0034, 1.15), (.223, -.014, -.0040, 3.35),
                               (.272, .013, -.0032, 5.15), (.318, -.011, -.0028, .85)):
            crest = zc + tc*np.sin(a - ph + sd*.35)
            width = .0068 if ac > -.0035 else .0078
            out = out + ac*np.exp(-((z - crest)/width)**2)
        return np.maximum(base + out, .0108)


    def _warmer(ctx: Ctx, m: _Palette, skin: _Skin, a: F64, side: str, sd: float) -> F64:
        cols = len(a)
        z_c = _WARM_TOP - .0040
        z_hem = .1080 + .0025*np.cos(2.*a - .45) + .0018*np.sin(a + .7)
        g_hem = .0198 + .0018*np.cos(a - sd*.6) + .0008*np.sin(3.*a + sd*.5)
        rows: list[F64] = [skin.profile_ring(a, z_hem + .0022, g_hem - .0018),
                           skin.profile_ring(a, z_hem, g_hem)]
        vs: list[float] = [1.0, .988]
        nb, nc = 44, 8
        for t in np.linspace(0., 1., nb + 1)[1:]:
            z = z_hem*(1. - t) + _WARM_CUFF_BOT*t
            rows.append(skin.profile_ring(a, z, _body_ease(a, z, sd)))
            vs.append(.988 - (.988 - .180)*t)
        def g_out(t: float) -> float:
            return .0138 + .0008*t
        for t in np.linspace(0., 1., nc + 1)[1:]:
            z = _WARM_CUFF_BOT + (z_c - _WARM_CUFF_BOT)*t
            mask = _ss(.02, .16, t)*(1. - _ss(.84, .98, t))
            rib = .00080*np.cos(32.*a)*mask + .00016*np.cos(64.*a)*mask
            rows.append(skin.profile_ring(a, z, g_out(t) + rib))
            vs.append(.180 - .120*t)
        g_top, g_in = g_out(1.), .0066
        g_c, roll_r = .5*(g_top + g_in), .5*(g_top - g_in)
        for k, psi in enumerate(np.linspace(pi/4., pi, 4)):
            rows.append(skin.profile_ring(a, z_c + roll_r*np.sin(psi), g_c + roll_r*np.cos(psi)))
            vs.append(.060 - .038*(k + 1)/4.)
        for k, tau in enumerate(np.linspace(0., 1., 6)[1:]):
            rows.append(skin.profile_ring(a, z_c - .030*tau, g_in + .00015*tau))
            vs.append(.022*(1. - tau))
        coat = np.asarray(rows)
        dye = np.r_[1, np.zeros(nb, int), np.ones(nc + 4, int), np.full(5, 2, int)]
        _band(ctx, "gem_legwarmer_" + side, coat, [m.sock, m.hem, m.lining], dye, _blend(coat.reshape(-1, 3), side),
              us=np.linspace(0., 1., cols + 1), vs=np.asarray(vs), ink=.0015, fine=1, line="#302248")
        return coat


    def _drop(ctx: Ctx, name: str, m: _Palette, centre: F64, normal: F64, r_star: float, bind: str,
              *, links: int, rx: float, rz: float, wire: float, r_pend: float, chain_xy: F64 | None = None,
              pend_xy: F64 | None = None, gap: float = .00065) -> None:
        """Shared star + true interlocking oval links + pendant; consecutive links never intersect."""
        n = _unit(np.asarray(normal, float))
        c = np.asarray(centre, float)
        star(ctx, name, c, r_star, bind, normal=tuple(n))
        axis = _DOWN
        e1 = _unit(np.cross(axis, n))
        xy = c[:2] if chain_xy is None else np.asarray(chain_xy, float).reshape(2)
        pxy = xy if pend_xy is None else np.asarray(pend_xy, float).reshape(2)
        pitch = rz + wire + .00025
        z_top = float(c[2] - r_star - gap - (rz + wire))
        for i in range(links):
            ci = np.array([xy[0], xy[1], z_top - i*pitch])
            lat = e1 if i % 2 == 0 else n
            _planar_loop(ctx, f"{name}_chain_{i}", ci, lat, axis, rx, rz, wire, bind, [m.gold],
                         n=28, sides=8, ink=.00032, fine=0)
        z_last = z_top - (links - 1)*pitch
        z_pend = z_last - (rz + wire) - gap - r_pend
        star(ctx, name + "_pendant", np.array([pxy[0], pxy[1], z_pend]), r_pend, bind, normal=tuple(n))


    def _leg_ornament(ctx: Ctx, m: _Palette, coat: F64, a: F64, skin: _Skin, side: str, sd: float) -> None:
        bind = "shin." + side
        out = _unit(np.array([sd*.66, -.751, 0.]))
        af = float(np.arctan2(out[0], -out[1]))
        diff = np.arctan2(np.sin(a - af), np.cos(a - af))
        jj = np.flatnonzero(np.abs(diff) <= .44)
        z_star = .3745
        zz = coat[:, jj, 2]
        rr = np.flatnonzero((zz.min(axis=1) < z_star + .022) & (zz.max(axis=1) > z_star - .022))
        pts = coat[np.ix_(rr, jj)].reshape(-1, 3)
        cx = float(np.interp(z_star, skin.height, skin.centre[:, 0]))
        cy = float(np.interp(z_star, skin.height, skin.centre[:, 1]))
        anchor = np.array([cx, cy, z_star])
        r_star = .0195
        thick = max(.0022, .14*r_star)
        s_max = float(np.max((pts[:, :2] - anchor[:2]) @ out[:2]))
        centre = anchor + out*(s_max + .0008 + .5*thick)
        rx, rz, wire, r_pend, links = .0034, .0047, .00085, .0112, 4
        gap = .00065
        pitch = rz + wire + .00025
        z_top = z_star - r_star - gap - (rz + wire)
        z_last = z_top - (links - 1)*pitch
        z_pend = z_last - (rz + wire) - gap - r_pend
        z_end = z_pend - r_pend
        sel = (zz.min(axis=1) >= z_end - .003) & (zz.max(axis=1) <= z_star + .001)
        pts2 = coat[np.ix_(np.flatnonzero(sel), jj)].reshape(-1, 3)
        s_all = float(np.max((pts2[:, :2] - anchor[:2]) @ out[:2])) if len(pts2) else s_max
        delta = s_all + rx + wire + .0010
        chain_xy = anchor[:2] + out[:2]*delta
        _drop(ctx, "gem_ankle_" + side, m, centre, out, r_star, bind, links=links, rx=rx, rz=rz, wire=wire,
              r_pend=r_pend, chain_xy=chain_xy)


    # ---------------------------------------------------------------------------
    # Right thigh: black-violet satin band, pierced 2K lace flounce and smoky tulle.
    _BAND_Z0: Final[float] = .795
    _BAND_Z1: Final[float] = .811
    _BAND_GAP: Final[float] = .0052


    def _thigh_ring(ctx: Ctx, m: _Palette, skin: _Skin, a: F64) -> None:
        bind = "thigh.R"
        cols = len(a)
        zb, zt, g0 = _BAND_Z0, _BAND_Z1, _BAND_GAP
        s = np.array([0., .055, .15, .5, .85, .945, 1.])
        gap = g0 + .00055*np.sin(pi*s)**.7 + .00036*(np.exp(-((s - .10)/.06)**2) + np.exp(-((s - .90)/.06)**2))
        gap2 = gap[:, None] + .00018*np.sin(2.*a[None, :] + 1.1)
        band = skin.profile_ring(a[None, :], zb + (zt - zb)*s[:, None], gap2)
        _band(ctx, "gem_thigh_ring_R", band, [m.thigh_band], np.zeros((len(s) - 1, 1), int), bind,
              us=np.linspace(0., 1., cols + 1), vs=s, ink=.0010, fine=1, line="#1A112C")
        for tag, zz, off in (("lower", zb + .0014, 0.), ("upper", zt - .0014, 0.)):
            path = skin.profile_ring(a, zz, g0 + .00108 + .00082 + .00048)
            _pipe(ctx, "gem_thigh_ring_R_gold_" + tag, path, .00082, [m.gold], bind, closed=True, ink=.00030, fine=0,
                  line="#3A2338")
        # 2K pierced floral lace: physically toothed lower silhouette, UV v=0 at the hem.
        z_top, z_high, depth, teeth, g_top, g_bot, ruffle = zb-.0005, zb-.021, .0105, .0018, .0061, .0078, .00065
        repeats = 5.
        u = np.arange(_COLS_LACE, dtype=float)/_COLS_LACE*repeats
        scallop = (.5 - .5*np.cos(_TAU*((u*4.) % 1.)))**.85
        tooth = 1. - np.abs(2.*(((u*4.*9.) % 1.)) - 1.)
        z_bot = z_high - depth*scallop - teeth*tooth
        s_l = np.linspace(0., 1., 7)
        z_l = z_bot[None, :] + (z_top - z_bot[None, :])*s_l[:, None]
        a_l = np.linspace(-pi, pi, _COLS_LACE, endpoint=False)
        gap_l = g_top + (g_bot - g_top)*(1. - s_l[:, None]) + ruffle*np.sin(3.*a_l[None, :] + 2.*s_l[:, None] + .6)*(1. - s_l[:, None])**1.5
        lace = skin.profile_ring(a_l[None, :], z_l, gap_l)
        _band(ctx, "gem_thigh_lace_R", lace, [m.lace], np.zeros((len(s_l) - 1, 1), int), bind,
              us=np.linspace(0., repeats, _COLS_LACE + 1), vs=s_l, ink=.00042, fine=0, normals="keep", line="#160D25")
        z_top2, z_high2, depth2, teeth2, g_top2, g_bot2, ruffle2 = zb-.001, zb-.022, .0095, .0009, .0040, .0050, .00035
        repeats2 = 6.
        u2 = np.arange(_COLS_TULLE, dtype=float)/_COLS_TULLE*repeats2
        scallop2 = (.5 - .5*np.cos(_TAU*((u2*2.) % 1.)))**.9
        tooth2 = 1. - np.abs(2.*(((u2*2.*8.) % 1.)) - 1.)
        z_bot2 = z_high2 - depth2*scallop2 - teeth2*tooth2
        s_t = np.linspace(0., 1., 5)
        z_t = z_bot2[None, :] + (z_top2 - z_bot2[None, :])*s_t[:, None]
        a_t = np.linspace(-pi, pi, _COLS_TULLE, endpoint=False)
        gap_t = g_top2 + (g_bot2 - g_top2)*(1. - s_t[:, None]) + ruffle2*np.sin(4.*a_t[None, :] - 1.4 + 1.6*s_t[:, None])*(1. - s_t[:, None])**1.5
        tulle = skin.profile_ring(a_t[None, :], z_t, gap_t)
        _band(ctx, "gem_thigh_tulle_R", tulle, [m.tulle], np.zeros((len(s_t) - 1, 1), int), bind,
              us=np.linspace(0., repeats2, _COLS_TULLE + 1), vs=s_t, ink=.0000, fine=0, normals="keep", line="#1D1330")
        # Star sewn to the satin band, turned 28 degrees outward so the ornament
        # reads from the side as well as the front.  Every drop component is fitted
        # to the measured local envelope of band / lace / tulle instead of one
        # conservative global gap.
        normal = _unit(np.array([-.47, -.8829, 0.]))
        z_star = .5*(zb + zt)
        af = float(np.arctan2(normal[0], -normal[1]))
        def adiff(arr: F64) -> F64:
            return np.arctan2(np.sin(arr - af), np.cos(arr - af))
        cxy = np.array([float(np.interp(z_star, skin.height, skin.centre[:, 0])),
                        float(np.interp(z_star, skin.height, skin.centre[:, 1]))])
        anchor = np.array([cxy[0], cxy[1], z_star])
        r_star = .0178
        thick = max(.0022, .14*r_star)
        aw = .42
        zgrid = np.linspace(z_star - r_star, z_star + r_star, 41)[:, None]
        am = np.linspace(af - aw, af + aw, 41)[None, :]
        sk_pts = skin.profile_ring(np.broadcast_to(am, (41, 41)), np.broadcast_to(zgrid, (41, 41)), 0.).reshape(-1, 3)
        s_skin_star = float(np.max((sk_pts[:, :2] - anchor[:2]) @ normal[:2]))
        bsel = np.abs(adiff(a)) <= aw
        bpts = band[:, bsel].reshape(-1, 3)
        bmask = (bpts[:, 2] >= z_star - r_star) & (bpts[:, 2] <= z_star + r_star)
        s_band = float(np.max((bpts[bmask, :2] - anchor[:2]) @ normal[:2]))
        s_gold = s_skin_star + g0 + .00108 + .00082 + .00048 + .00082 + .00045
        centre = anchor + normal*(max(s_band, s_gold) + .0006 + .27*thick)
        rx, rz, wire, r_pend, links = .0027, .0049, .00080, .0108, 3
        gap = .00065
        pitch = rz + wire + .00025
        z_top_l = z_star - r_star - gap - (rz + wire)
        z_last = z_top_l - (links - 1)*pitch
        z_pend = z_last - (rz + wire) - gap - r_pend
        z_end = z_pend - r_pend
        def skin_env(zlo: float, zhi: float, half: float) -> float:
            zg = np.linspace(zlo, zhi, 25)[:, None]
            ag = np.linspace(af - half, af + half, 25)[None, :]
            p = skin.profile_ring(np.broadcast_to(ag, (25, 25)), np.broadcast_to(zg, (25, 25)), 0.).reshape(-1, 3)
            return float(np.max((p[:, :2] - anchor[:2]) @ normal[:2]))
        def env(zlo: float, zhi: float, half: float) -> float:
            best = -1.e9
            for grid, ang in ((band, a), (lace, a_l), (tulle, a_t)):
                cols = np.flatnonzero(np.abs(adiff(ang)) <= half)
                if not len(cols):
                    continue
                q = grid[:, cols].reshape(-1, 3)
                m = (q[:, 2] >= zlo) & (q[:, 2] <= zhi)
                if np.any(m):
                    best = max(best, float(np.max((q[m, :2] - anchor[:2]) @ normal[:2])))
            return best
        # chain: hug the actual lace/tulle/leg envelope over the whole link span
        zc_lo, zc_hi = z_last - rz - wire, z_top_l + rz + wire
        chain_env = max(skin_env(zc_lo, zc_hi, .46), env(zc_lo, zc_hi, .46))
        delta = chain_env + rx + wire + gap
        chain_xy = anchor[:2] + normal[:2]*delta
        # pendant: its own local envelope lower down (usually just the thigh/lace hem)
        zp_lo, zp_hi = z_pend - r_pend, z_pend + r_pend
        pend_env = max(skin_env(zp_lo, zp_hi, .40), env(zp_lo, zp_hi, .40))
        t_pend = max(.0022, .14*r_pend)
        pend_xy = anchor[:2] + normal[:2]*(pend_env + .00055 + .27*t_pend)
        # Small gold clasp / rivet seated on the lace front, between link 1 and the
        # star; it visibly anchors the drop to the lace fringe (no overlap with either).
        z_cl = z_star - r_star - .0021 - .0005
        surf_cl = max(skin_env(z_cl - .0025, z_cl + .0025, .07), env(z_cl - .0025, z_cl + .0025, .07))
        disc_r, disc_t = .0021, .00060
        disc_off = surf_cl + .00045 + .27*disc_t
        e_tan = _unit(np.cross(_DOWN, normal))
        _pillow(ctx, "gem_thigh_ring_R_star_clasp",
                np.array([anchor[0] + normal[0]*disc_off, anchor[1] + normal[1]*disc_off, z_cl]), e_tan, _DOWN, normal,
                disc_r, disc_r, disc_t, m.gold_hi, bind, nv=7, nu=16, ink=.00028, fine=1, line="#3A2338")
        _drop(ctx, "gem_thigh_ring_R_star", m, centre, normal, r_star, bind, links=links, rx=rx, rz=rz, wire=wire,
              r_pend=r_pend, chain_xy=chain_xy, pend_xy=pend_xy, gap=gap)


    def build(ctx: Ctx) -> None:
        m = _palette()

        def decorate(draft: shoes.Shoe) -> None:
            side, sd, skin, a = draft.side, draft.sign, draft.skin, draft.angles
            upper, base, edge = draft.upper, draft.base, draft.edge
            st = _strap(ctx, m, upper, side, sd)
            _buckle(ctx, m, st, side, sd)
            coat = _warmer(ctx, m, skin, a, side, sd)
            _bow(ctx, m, upper, base, edge, side, sd)
            _leg_ornament(ctx, m, coat, a, skin, side, sd)
            if side == "R":
                _thigh_ring(ctx, m, skin, a)

        shoes.build(ctx, materials=m.shoe, decorate=decorate)


    # Refit the folded ribbon only after the first shaping pass has written the mesh.
    _ease = shoelast_v8._ease


    def _counter(u, z):
        # Back of the last at each height, then its gentle transverse curve.
        y = np.interp(z, (.043, .058, .070, .081, .091, .099, .104),
                      (.068, .067, .0665, .0658, .065, .0642, .063))
        return y - 19.0 * np.minimum(u * u, .00022)


    def _seat(p, side):
        # Reuse the former 6 x 10 wire loft as a wide, closed saddle-shaped
        # backing under the bow; dark fabric instead of a projecting gold rod.
        a = np.arange(10)[None, :] * (.2 * np.pi)
        ring = p.reshape(6, 10, 3)
        edge = np.array([.84, .95, 1., 1., .95, .84])[:, None]
        u = .0118 * np.cos(a) * edge
        z = .080 - .0078 * np.sin(a) * edge
        ring[:, :, 0] = .048 * side + u
        ring[:, :, 2] = z
        ring[:, :, 1] = _counter(u, z) + np.linspace(.00034, .00132, 6)[:, None]


    def _fit_bow(p, side, part):
        x, y, z = p.T
        if part == "shank":
            _seat(p, side)
            return
        if part == "boss":
            u = (x - side * .048) * .71
            h = (z - .095) * 1.25
            x[:] = side * .048 + u
            z[:] = .080 + h
            y[:] = _counter(u, z) + .00253 + (y - .066825) * .778
            return
        # Invert the R35 fan so the knot and the roots use the actual folded
        # ribbon coordinates. The frame and gemstone share a single affine map.
        jewel = part == "star"
        X, Y = x - side * .048, y - .07105
        d = Y / 1.58
        for _ in range(7):
            u = (X - side * .30 * d) / 1.49
            wing = 0. if jewel else _ease(abs(u), .004, .034)
            d = (Y - .008 * wing + side * .31 * u) / 1.58
        h = (z - .095) / 1.39
        for _ in range(6):
            h = (z - .095 - .008 * wing * _ease(h, -.019, -.002)) / 1.39
        if jewel:
            x[:] = side * .048 + 1.39 * u + side * .47 * (d - .022)
            y[:] = .07952 + .93 * (d - .022) + side * .33 * u
            z[:] = .080 + 1.27 * h
            return
        lateral = 1.42 * u
        if part == "loop":
            lateral += np.sign(u) * .0034 * _ease(abs(u), .016, .002)
        x[:] = side * .048 + lateral
        z[:] = .080 + 1.18 * h + .0028 * wing * _ease(h, -.018, -.002)
        y[:] = _counter(lateral, z) + .0026 + .87 * (d - .0075) + .0065 * wing
        if part == "knot":
            y -= .00086
        elif part == "loop":
            y -= .00119 * _ease(abs(u), .015, .002)
        elif part == "tail":
            root = _ease(h, -.031, -.010)
            x -= np.sign(u) * .0023 * root
            y -= .00242 * root
            z += .0017 * root


    def fit_bows(objects):
        parts = {o.name: o for o in objects if o.type == "MESH" and o.name.startswith("gem_shoe_bow_")}
        closed = []
        for name, ob in parts.items():
            mesh = ob.data
            if mesh.shape_keys or mesh.users != 1:
                raise ValueError(f"Expected independent bow rest mesh: {name}")
            p = np.empty((len(mesh.vertices), 3), dtype=np.float64)
            mesh.vertices.foreach_get("co", p.ravel())
            side = 1 if p[:, 0].mean() > 0 else -1
            part = name.split("_")[4] if "_bow_star_" not in name else "star"
            _fit_bow(p, side, part)
            mesh.vertices.foreach_set("co", p.ravel())
            if part == "shank":
                mesh.materials[0] = parts[name[:-5] + "knot"].data.materials[0]
                shoelast_v8.close(mesh, (range(10), range(50, 60)), 0)
                closed.append(name)
            mesh.update()
        return sorted(closed)
