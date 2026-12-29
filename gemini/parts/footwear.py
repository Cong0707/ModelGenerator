"""同一鞋楦上的饰带、后跟花结、堆袜、腿环和缀饰。"""
from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    from dataclasses import dataclass
    from math import pi
    from typing import Final, final

    from common import shoes, shoelast_v8, toon, upper_surface as surf
    from common.rig import Ctx, sweep
    from common.shoes import _Skin, _TAU, _band, _blend, _pipe, _ss
    from common.upper_surface import unit as _unit
    from common.bl import packed_rgba, tree
    from common.kinds import F64
    from .gemini_accessories import star

    import bpy
    import numpy as np

    _COLS_LACE: Final[int] = 360
    _COLS_TULLE: Final[int] = 192
    _DOWN: Final[F64] = np.array([0., 0., -1.])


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
        lace = _pattern_material("gem_thigh_lace_net", packed_rgba("gem_thigh_lace_2048", _rgba_lace, space="sRGB"),
                                 tint=(.70, .62, .88), spec=.25, rim=.45, bump=.32, gloss=.05)
        tulle = _pattern_material("gem_thigh_lace_tulle", packed_rgba("gem_thigh_tulle_2048", _rgba_tulle, space="sRGB"),
                                  tint=(.68, .62, .85), spec=.12, rim=.36, bump=.18)
        return _Palette(sock, hem, lining, shoe, strap, gold, gold_hi, gold_dk, bow, stitch, thigh_band, lace, tulle)


    def _strap(ctx: Ctx, m: _Palette, draft: shoes.Shoe) -> None:
        side, sd, bind = draft.side, draft.sign, "foot." + draft.side
        # 沿趾盒末站与鞋口之间的目标弓线排带。宽度按子午线度量，金边和针脚沿同一裁片。
        arc = np.linspace(-1.46, 1.46, 85)
        v = np.array([-1., -.972, -.945, -.918, -.86, -.72, -.38, 0., .38, .72, .86, .918, .945, .972, 1.])
        lift = .0028 + .0017*(1. - v*v) + .0011*np.exp(-((np.abs(v) - .93)/.055)**2)
        t = np.abs(arc)/arc[-1]
        st = surf.strap(draft.surface, arc, draft.columns(arc), 10, len(draft.upper) - 1,
                        -.045 + .007*t*t, 1, v, .0082, lift, fraction=(.02, .96),
                        bounds=(11.5, 19.), steps=(.25, 1.8), stride=.35)
        cuts = shoes.Fittings()
        dye = np.r_[np.ones(5), np.zeros(5), np.ones(4)]
        _band(cuts, "gem_shoe_strap_" + side, st.points, [m.strap, m.gold], dye, bind,
              vs=(v + 1.)*.5, wrap=False, ink=.0010, fine=1, normals="keep", line="#2B1B47")
        js = np.linspace(2., len(arc) - 3., 360)
        for i, across in enumerate((-.70, .70), 1):
            shoes.stitching(cuts, f"gem_shoe_stitch_strap_{i}_{side}", *st.at(js, across), m.stitch, bind,
                            pitch=.00265, skip=.003, length=.00180, radius=.00029, lift=.00072)

        p, eu, ev, nrm = st.frame(sd*1.36, .9, .22)
        tr = .00165
        outline = surf.round_rect(.0102, .0088, .0042, 5, 8)
        shoes.ring(cuts, "gem_shoe_buckle_" + side, p + nrm*(tr + .00075), (eu, ev), None, tr,
                   bind, [m.gold, m.gold_hi, m.gold_dk], count=len(outline), sides=8, ink=.00042,
                   line="#3E2638", contour=outline, facets=(.55, -.20))
        p_bar0 = p - ev*.0060
        bar = np.array([p_bar0 + ev*(.0060*i/4.) for i in range(5)]) + nrm*(.00105 + .00078)
        _pipe(cuts, "gem_shoe_buckle_bar_" + side, bar, .00105, [m.gold], bind, ink=.00032, up=tuple(nrm), line="#3A2545")
        pin = np.array([p + nrm*.00405 + eu*(.0009 + (.0062 - .0009)*i/4.) for i in range(5)])
        _pipe(cuts, "gem_shoe_buckle_pin_" + side, pin, .00068, [m.gold_hi], bind, ink=.00026, up=tuple(nrm), line="#3A2545")
        ps, ns = st.at(np.interp(sd*.36, arc, np.arange(len(arc))), 0.)
        r = .0132
        th = max(.0022, .14*r)
        star(cuts, "gem_shoe_buckle_gem_" + side, ps + ns*(.5*th + .00155), r, bind, normal=tuple(ns))
        cuts.place(ctx, shoelast_v8.prepare)


    def _bow(ctx: Ctx, m: _Palette, draft: shoes.Shoe) -> None:
        """皮面、跟结、鞍座及宝石都以同一跟杯的背脊为基准，坐标仅在裁片空间求值。"""
        side, sd, upper = draft.side, draft.sign, draft.upper
        bind = "foot." + side
        # 取后跟的实际高度和接缝；鞋领不能把花结推出跟杯。
        x0, y0, floor = upper[0, 0]
        z_bow = floor + .041
        back = np.vstack((upper.reshape(-1, 3), draft.lip))
        near = (np.abs(back[:, 0] - x0) <= .060) & (back[:, 2] >= z_bow - .046) & (back[:, 2] <= z_bow + .018)
        anchor = np.array((x0, back[near, 1].max() + .001, z_bow))
        centre = np.array((x0, y0 - .00244, z_bow))
        z0 = z_bow - .004

        def counter(u, z):
            y = np.interp(z - floor, (0., .015, .027, .038, .048, .056, .061),
                          (0., -.001, -.0015, -.0022, -.003, -.0038, -.005))
            return y0 + y - 19.*np.minimum(u*u, .00022)

        def drape(p, part, hand=0.):
            # 在根部由贴杯向扇开过渡。直接解横向压量与进深的耦合，不先构造另一副跟结。
            u0, d0, h0 = (p - centre).T
            opening = _ss(.0025, .008, d0)
            free = _ss(.004, .034, abs(u0))
            bias = (opening - 1.)*.0065 + opening*(.008*free - sd*.31*u0)
            d = d0 + bias / 1.58
            for _ in range(7):
                u = u0 + sd*(.30/1.49)*(opening*d0 - d)
                wing = _ss(.004, .034, abs(u))
                d = d0 + (bias - .008*wing + sd*.31*u)/1.58
            span = h0 + (.008/1.39)*free*_ss(-.019, -.002, h0)
            h = span
            for _ in range(6):
                h = span - (.008/1.39)*wing*_ss(-.019, -.002, h)
            x = 1.42*u
            if part == "loop":
                # 方向由纸样决定；不能让中心线上不足一微米的数值误差切换蝶翼。
                x += hand*.0034*_ss(.016, .002, abs(u))
            z = z0 + 1.18*h + .0028*wing*_ss(-.018, -.002, h)
            y = counter(x, z) + .0026 + .87*(d - .0075) + .0065*wing
            if part == "knot":
                y -= .00086
            elif part == "loop":
                y -= .00119*_ss(.015, .002, abs(u))
            else:
                root = _ss(-.031, -.010, h)
                x -= hand*.0023*root
                y -= .00242*root
                z += .0017*root
            p[:] = np.column_stack((x0 + x, y, z))

        a = np.linspace(0., _TAU, 12, endpoint=False)
        ribbon = list(zip(surf.signed(np.cos(a), .78), surf.signed(np.sin(a), .78)))
        name = "gem_shoe_bow_" + side

        def fold(kind, hand, path, width, depth, twist):
            p, faces, uv, _ = sweep(path, ribbon, width, depth, up=(0., 1., 0.), twist=twist)
            drape(p, kind, hand)
            ctx.mesh(f"{name}_{kind}_{int(hand + 1)}", p, faces, m.bow, bind, uv=uv, fine=1,
                     crease=0., outline=.0008, line="#1E1538", normals="auto")

        phi0 = .16
        for k in (-1., 1.):
            phi = np.linspace(phi0, _TAU - phi0, 44)
            u = k*(.0034 + .0305*(1. - np.cos(phi))*.5)
            w = .0094*np.sin(phi) + .0021*np.sin(2.*phi)
            vv = .0040 + .0013*np.sin(phi*.5)
            path = anchor + np.column_stack((u, vv, w))
            hw = .0022 + .0050*np.sin(phi*.5)**.8
            # 蝶翼在窄缝处按相对两股的实际余量限宽。
            du = .0305*.5*np.sin(phi)
            dw = .0094*np.cos(phi) + .0042*np.cos(2.*phi)
            nz = np.abs(du)/(np.hypot(du, dw) + 1.e-12)
            cap = (np.abs(w) - .00085)/np.maximum(nz, .16)
            hw = np.clip(hw, .0017, np.maximum(cap, .0017))
            fold("loop", k, path, hw, .0010 + .0007*np.sin(phi*.5), None)
            s = np.linspace(0., 1., 28)
            u = k*(.0056 + .0180*s + .0012*np.sin(pi*s))
            w = -.0090 - .0403*s + .0010*np.sin(_TAU*s)
            vv = .0085 + .0052*s + .0013*np.sin(pi*s)
            path = anchor + np.column_stack((u, vv, w))
            fold("tail", k, path, .0026 + .0053*s, .0010 + .00035*s, k*.28*s)

        cut = shoes.Fittings()
        shoes.cushion(cut, name + "_knot", anchor + (0., .0108, 0.), (0., 1., 0.), (0., 0., 1.),
                      (.0062, .0054, .0092), m.bow, bind, nv=9, nu=18, ink=.0008, line="#211638", cutoff=.13)
        cut.place(ctx, lambda p: drape(p, "knot"))

        def rivet(p):
            u, d, h = (p - centre).T
            spread = _ss(.0025, .008, d)
            x = (1.49*u + sd*.30*d*spread)*.71
            z = z0 + 1.39*1.25*h
            y = counter(x, z) + .00253 + (1.58*d + spread*(.0065 - sd*.31*u) - .002275)*.778
            p[:] = np.column_stack((x0 + x, y, z))

        boss = np.interp(z_bow, np.maximum.accumulate(upper[:, 0, 2]), upper[:, 0, 1]) + .00144
        shoes.cushion(cut, name + "_boss", np.array([x0, boss, z_bow]), (0., 0., 1.), (0., 1., 0.),
                      (.003, .003, .001), m.gold_hi, bind, nv=7, nu=16, ink=.00030, line="#3E2638", cutoff=.13)
        cut.place(ctx, rivet)

        # 直接放样六圈贴面软鞍，封口仍复用首末两圈；不生成再压扁金属杆。
        scale = np.array([.84, .95, 1., 1., .95, .84])[:, None]
        phase = np.arange(10)*(.2*pi)
        x, z = .0118*np.cos(phase)*scale, z0 - .0078*np.sin(phase)*scale
        y = counter(x, z) + np.linspace(.00034, .00132, len(scale))[:, None]
        seat = _band(ctx, name + "_shank", np.stack((x0 + x, y, z), -1), [m.bow], np.zeros(len(scale) - 1),
                     bind, ink=.00030, fine=0, normals="auto", line="#3E2638")
        n = len(phase)
        shoelast_v8.close(seat.data, (range(n), range((len(scale) - 1)*n, len(scale)*n)), 0)

        def facet(p):
            u, d, h = (p - centre).T
            p[:] = np.column_stack((x0 + 1.39*u + sd*.47*(d - .022),
                                    y0 + .01152 + .93*(d - .022) + sd*.33*u, z0 + 1.27*h))

        r = .0162
        th = max(.0022, .14*r)
        ns = _unit(np.array([sd*.565, .825, 0.]))
        star(cut, "gem_shoe_bow_star_" + side,
             anchor + np.array([0., .0108 + .0054 + .0011 + .27*th, 0.]), r, bind, normal=tuple(ns))
        cut.place(ctx, facet)


    # 松量纸样以足骨为局部原点：胫高、横偏、后偏、净半径（毫米）。不写回身体。
    _TUBE = np.array([
        (117, -0.9, 7.5, 29.3), (124.6, -1.2, 10.1, 29), (132.2, -1.5, 12.2, 28.7),
        (139.9, -1.7, 14.3, 28.35), (147.5, -2, 16.4, 28), (155.1, -2.2, 18.5, 27.65),
        (162.8, -2.5, 20.5, 27.3), (170.4, -2.7, 22.5, 27), (178, -2.8, 23.2, 27.35),
        (185.6, -2.8, 23.9, 27.65), (193.3, -2.9, 24.5, 28), (200.9, -3, 25.2, 28.3),
        (208.5, -3.1, 25.8, 28.65), (216.1, -3.2, 26.5, 29), (223.8, -3.2, 27.1, 29.3),
        (231.4, -3.3, 27.8, 29.65), (239, -3.4, 28.4, 29.95), (246.6, -3.4, 28.5, 30.05),
        (254.3, -3.4, 28.5, 30.1), (269.5, -3.4, 28.5, 30.1), (284.8, -3.4, 28.5, 30.2),
        (300, -3.4, 28.5, 30.3), (315.1, -3.3, 28.2, 31.9), (330.2, -3.2, 27.5, 33),
        (345.3, -2.9, 26.6, 33.7), (360.5, -2.3, 24.8, 34), (375.6, -1.5, 22.2, 34.1),
        (390.7, -0.4, 19.2, 34.2), (405.8, 1.2, 15.9, 34.4), (420.9, 3.1, 12.8, 34.6),
    ]).T / 1000.
    _EASE = np.array([
        (103.5, 17.2), (112, 17.5), (122, 21.5), (130, 24), (142, 23.6),
        (152, 22.8), (165, 21), (180, 19.4), (200, 17.2), (218, 15.6),
        (235, 14.4), (252, 13.4), (270, 12.5), (290, 11.6), (310, 11),
        (330, 10.1), (342, 10.3), (349, 10.9), (350, 11.2),
    ]).T / 1000.
    # 高度、放量、斜率、峰位、方位、衰减幂、前后宽度。后幅悬垂，前幅交叉，谷线独立。
    _SWAGS = (
        (.3130, .0064, .0160, .30, .22, 1.05, .0150, .0250),
        (.2470, .0128, .0170, .55, .43, 1.35, .0190, .0300),
        (.1720, .0142, .0140, .18, .17, 1.20, .0210, .0320),
        (.1280, .0058, .0060, .10, .24, .90, .0100, .0160),
        (.2900, .0084, .0220, -.25, -1.25, 1.60, .0125, .0180),
        (.2350, .0112, .0240, -2.30, -1.55, 1.45, .0135, .0200),
        (.1580, .0118, .0220, -.55, -1.20, 1.35, .0140, .0220),
        (.1900, .0052, .0260, -1.30, -1.50, 2.00, .0060, .0085),
        (.2650, .0048, .0180, -1.35, -1.45, 1.80, .0080, .0115),
    )
    _PLEATS = (
        (.2810, -.0038, .0150, .30, .22, 1.00, .0100),
        (.2070, -.0050, .0160, .55, .43, 1.35, .0110),
        (.1470, -.0044, .0130, .18, .17, 1.15, .0110),
        (.2620, -.0076, .0240, -.25, -1.25, 1.60, .0072),
        (.2040, -.0082, .0240, -2.30, -1.55, 1.45, .0076),
        (.1320, -.0062, .0200, -.55, -1.20, 1.35, .0070),
        (.1860, -.0055, .0220, -1.30, -1.40, 1.70, .0066),
    )
    _INNER = (
        (.2920, .0028, .0100, 2.90, -2.10, 2.00, .0120, .0180),
        (.2220, .0034, .0100, 2.60, -2.35, 2.10, .0120, .0160),
        (.1560, .0028, .0080, 2.70, -2.20, 2.00, .0110, .0160),
    )


    def _warmer(ctx: Ctx, m: _Palette, draft: shoes.Shoe):
        side, sd, a = draft.side, draft.sign, draft.angles
        zt, dx, dy, radius = _TUBE
        ox, oy = draft.skin.centre[0]

        def axis(z):
            below = np.minimum(z - zt[0], 0.)
            return (sd*ox + np.interp(z, zt, dx) - .0395*below,
                    oy + np.interp(z, zt, dy) + .3421*below)

        def bare(z):
            return np.interp(z, zt, radius)

        def wall(q, z):
            e = surf.swags(q, z, np.interp(z, *_EASE), _SWAGS, phase=sd*.10, focus=sd*.08, sharpen=.20, core=.56)
            e = surf.swags(q, z, e, _PLEATS, phase=sd*.10, focus=sd*.08)
            e = surf.swags(q, z, e, _INNER, phase=-sd*.12, focus=sd*.06)
            e += .00055*np.cos(3*q + sd*.8 + 7*(z - .2)) + .00035*np.cos(5*q - sd*.4 - 11*z)
            back = q - pi/2 - sd*.10
            e -= .0056*np.exp(-(np.arctan2(np.sin(back), np.cos(back))/.40)**2)*_ss(.205, .112, z)
            return bare(z) + np.maximum(e, .0088)

        def trim(q, z):
            e = .0118 + (.0095 - .0118)*_ss(.350, .405, z)
            return bare(z) + e + .00035*np.cos(q - .50) + .00025*np.cos(2*q + 1. + sd*.30)

        q = pi/2 + np.arange(len(a))*(_TAU/len(a))
        front = np.arctan2(np.sin(q + .55), np.cos(q + .55))
        hem = (.10827 + .00115*np.cos(q) - .001*np.sin(q) - .00222*np.cos(2*q)
               + .00155*np.sin(4*q + .70) + .001*np.cos(3*q - 1.35) + .00075*np.sin(5*q + 1.60)
               + .00330*np.exp(-(front/.42)**2))
        top = .401 + .003*np.cos(q - 1.95 + sd*.12) + .0012*np.cos(2*q + .55 - sd*.10)
        cloth = surf.folded_tube(q, hem, top, axis=axis, side=sd, wall=wall, trim=trim,
                                 length=(.3488, 44), border=(.350, 11), turn=(.0022, .0022),
                                 roll=(.42, .00050, .00045),
                                 inner=(lambda z: bare(z) + .0046, .3665, (0., .2, .4, .6, .8, 1.), .00045))
        # 先按平铺织物定经纬和骨权：上口所有回折均在纯胫骨段，不用褶后高度重新分权。
        start = .108 + .0025*np.cos(2*a - .45) + .0018*np.sin(a + .7)
        t = np.linspace(0., 1., 45)[:, None]
        bind_z = np.full(cloth.shape[:2], .350)
        bind_z[0], bind_z[1:46] = start + .0022, start*(1. - t) + .350*t
        v = np.r_[1., .988 - (.988 - .180)*t[:, 0], .180 - .120*np.linspace(0., 1., 9)[1:],
                  .060 - .038*np.arange(1, 5)/4., .022*(1. - np.linspace(0., 1., 6)[1:])]
        dye = np.r_[1, np.zeros(44, int), np.ones(12, int), np.full(5, 2, int)]
        if cloth.shape != (len(v), len(a), 3) or len(dye) + 1 != len(v):
            raise ValueError("筒身环数与织物版线不一致")
        _band(ctx, "gem_legwarmer_" + side, cloth, [m.sock, m.hem, m.lining], dye, _blend(bind_z, side),
              vs=v, ink=.0015, fine=1, line="#302248")
        return cloth[1:56], q


    def _drop(ctx: Ctx, name: str, m: _Palette, centre: F64, normal: F64, r_star: float, bind: str,
              *, links: int, rx: float, rz: float, wire: float, r_pend: float, chain_xy: F64 | None = None,
              pend_xy: F64 | None = None, gap: float = .00065, seat=None) -> None:
        """星座、整串交锁环与坠子各自刚性落位，同一组只量一次净距。"""
        n = _unit(np.asarray(normal, float))
        c = np.asarray(centre, float)
        cuts = shoes.Fittings() if seat is not None else ctx
        star(cuts, name, c, r_star, bind, normal=tuple(n))
        if seat is not None:
            cuts.seat(ctx, n, seat, .00075)
        axis = _DOWN
        e1 = _unit(np.cross(axis, n))
        xy = c[:2] if chain_xy is None else np.asarray(chain_xy, float).reshape(2)
        pxy = xy if pend_xy is None else np.asarray(pend_xy, float).reshape(2)
        pitch = rz + wire + .00025
        z_top = float(c[2] - r_star - gap - (rz + wire))
        for i in range(links):
            ci = np.array([xy[0], xy[1], z_top - i*pitch])
            lat = e1 if i % 2 == 0 else n
            shoes.ring(cuts, f"{name}_chain_{i}", ci, (lat, axis), (rx, rz), wire, bind, [m.gold],
                       count=28, sides=8, ink=.00032, line="#3A2545")
        if seat is not None:
            cuts.seat(ctx, n, seat, .00075)
        z_last = z_top - (links - 1)*pitch
        z_pend = z_last - (rz + wire) - gap - r_pend
        star(cuts, name + "_pendant", np.array([pxy[0], pxy[1], z_pend]), r_pend, bind, normal=tuple(n))
        if seat is not None:
            cuts.seat(ctx, n, seat, .00075)


    def _leg_ornament(ctx: Ctx, m: _Palette, draft: shoes.Shoe, sleeve) -> None:
        sd, skin = draft.sign, draft.skin
        out = _unit(np.array([sd*.66, -.751, 0.]))
        angle = np.arctan2(out[1], sd*out[0])
        z = .3745
        anchor = np.array([np.interp(z, skin.height, x) for x in skin.centre.T] + [z])

        def seat(lo, hi):
            return surf.support((sleeve,), out, angle, .47, lo - .0015, hi + .0015)

        _drop(ctx, "gem_ankle_" + draft.side, m, anchor, out, .0195, "shin." + draft.side,
              links=4, rx=.0034, rz=.0047, wire=.00085, r_pend=.0112, seat=seat)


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
        for tag, zz in (("lower", zb + .0014), ("upper", zt - .0014)):
            path = skin.profile_ring(a, zz, g0 + .00108 + .00082 + .00048)
            _pipe(ctx, "gem_thigh_ring_R_gold_" + tag, path, .00082, [m.gold], bind, closed=True, ink=.00030, fine=0,
                  line="#3A2338")
        # 两片各自保留齿数、摆量、波相、颜色和独立的透明纹样；挂坠用这两张实面定位。
        layers = [(band, a)]
        for name, mat, count, rows, repeats, offset, low, depth, tooth, petals, teeth, power, ease, wave, ink, line in (
            ("gem_thigh_lace_R", m.lace, _COLS_LACE, 7, 5., .0005, .021, .0105, .0018, 4, 9, .85,
             (.0061, .0078), (.00065, 3., 2., .6, 1.5), .00042, "#160D25"),
            ("gem_thigh_tulle_R", m.tulle, _COLS_TULLE, 5, 6., .001, .022, .0095, .0009, 2, 8, .9,
             (.0040, .0050), (.00035, 4., 1.6, -1.4, 1.5), .0, "#1D1330"),
        ):
            net, turns = surf.scalloped(skin.profile_ring, count, rows, repeats, top=zb - offset, valley=zb - low,
                                        depth=depth, tooth=tooth, scallops=petals, teeth=teeth, power=power,
                                        ease=ease, wave=wave)
            _band(ctx, name, net, [mat], np.zeros(rows - 1), bind, us=np.linspace(0., repeats, count + 1),
                  ink=ink, fine=0, normals="keep", line=line)
            layers.append((net, turns))
        normal = _unit(np.array([-.47, -.8829, 0.]))
        z_star = .5*(zb + zt)
        af = float(np.arctan2(normal[0], -normal[1]))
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
        s_band = surf.support(layers[:1], normal, af, aw, z_star - r_star, z_star + r_star) - anchor @ normal
        s_gold = s_skin_star + g0 + .00108 + .00082 + .00048 + .00082 + .00045
        centre = anchor + normal*(max(s_band, s_gold) + .0006 + .27*thick)
        rx, rz, wire, r_pend, links = .0027, .0049, .00080, .0108, 3
        gap = .00065
        pitch = rz + wire + .00025
        z_top_l = z_star - r_star - gap - (rz + wire)
        z_last = z_top_l - (links - 1)*pitch
        z_pend = z_last - (rz + wire) - gap - r_pend

        def skin_env(zlo: float, zhi: float, half: float) -> float:
            zg = np.linspace(zlo, zhi, 25)[:, None]
            ag = np.linspace(af - half, af + half, 25)[None, :]
            p = skin.profile_ring(np.broadcast_to(ag, (25, 25)), np.broadcast_to(zg, (25, 25)), 0.).reshape(-1, 3)
            return float(np.max((p[:, :2] - anchor[:2]) @ normal[:2]))

        def env(zlo: float, zhi: float, half: float) -> float:
            return surf.support(layers, normal, af, half, zlo, zhi) - anchor @ normal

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
        centre_cl = np.array([*(anchor[:2] + normal[:2]*disc_off), z_cl])
        shoes.cushion(ctx, "gem_thigh_ring_R_star_clasp", centre_cl, _DOWN, normal, (disc_r, disc_r, disc_t),
                      m.gold_hi, bind, nv=7, nu=16, ink=.00028, line="#3A2338", cutoff=.13)
        _drop(ctx, "gem_thigh_ring_R_star", m, centre, normal, r_star, bind, links=links, rx=rx, rz=rz, wire=wire,
              r_pend=r_pend, chain_xy=chain_xy, pend_xy=pend_xy, gap=gap)


    def build(ctx: Ctx) -> None:
        m = _palette()

        def decorate(draft: shoes.Shoe) -> None:
            _strap(ctx, m, draft)
            sleeve = _warmer(ctx, m, draft)
            _bow(ctx, m, draft)
            _leg_ornament(ctx, m, draft, sleeve)
            if draft.side == "R":
                _thigh_ring(ctx, m, draft.skin, draft.angles)

        shoes.build(ctx, materials=m.shoe, decorate=decorate)
