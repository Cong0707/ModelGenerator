"""DeepSeek · 肩荷叶、抽褶胸衣与四扣腰封。制版坐标均为未缩放的绑定空间米。"""
from __future__ import annotations

import numpy as np
from numpy import cos, exp, pi, sin
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from common.upper_surface import grid_sample, unit


def front(ctx, x, z):
    """结带落在完工面上；开衩和方领之间由锁骨原网承托。返回最前面的 y。"""
    from common import design, mesh_io
    if not hasattr(ctx, "_bls_front"):
        torso = design.value("body", "names")["torso"]
        points, faces, start = [], [], 0
        for o in ctx.objs:
            if o.name == torso or o.name.startswith("bls_"):
                p = mesh_io.positions(o.data)
                points.append(p)
                faces.append(mesh_io.triangles(o.data) + start)
                start += len(p)
        ctx._bls_front = mesh_io.surface_tree(np.vstack(points), np.vstack(faces))
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    y = np.empty(x.size)
    for i, (u, h) in enumerate(zip(x.ravel(), z.ravel(), strict=True)):
        p = ctx._bls_front.ray_cast((float(u), -.32, float(h)), (0., 1., 0.), .5)[0]
        if p is None:
            raise ValueError(f"结带超出上胸裁片：{u:.4f}, {h:.4f}")
        y[i] = p[1]
    return y.reshape(x.shape)


def _fade(a, b, x):
    t = np.clip((x - a)/(b - a), 0., 1.)
    return t*t*(3. - 2.*t)


def _cut(a, b, n):
    return np.linspace(a, b, n, endpoint=False)


def _fair(a, b, k=.003):
    """两条轮廓取外包络，在同高处留一条软转面而不是折棱。"""
    return .5*(a + b + np.hypot(a - b, k))


def _waist(a):
    c = cos(a)
    return 1.187 + .013*c*c + .004*np.minimum(c, 0.)**2


def _square(a):
    # 露肩袖的 V 口留给袖片；侧墙包住无肩带内衬的整圈上缘。
    u = abs((a + pi) % (2.*pi) - pi)
    front = 1.296 + .005*sin(2.35*u)**2
    return front + (1.253 - front)*_fade(1.04, 1.45, u) + .065*_fade(1.64, 2.16, u)


class _Last:
    """量锥形胸廓而非套椭圆柱。以每个高度的前后中点为轴，把 192 经线
    重新采成等角极径；衣料的斜向余量按实际腰窝斜率与肩胛转面加宽。
    """

    def __init__(self, rings):
        z = np.arange(1080, 1466)*.001
        xy = np.stack([[np.interp(z, p[:, 2], axis) for axis in p[:, :2].T]
                       for p in rings.transpose(1, 0, 2)]).transpose(2, 0, 1)
        self.heights = z
        self.axis = .5*(xy[:, 0, 1] + xy[:, 96, 1])
        x, f = xy[..., 0], self.axis[:, None] - xy[..., 1]
        a = _cut(0., 2.*pi, 384)
        r = np.stack([np.interp(a, k, d, period=2.*pi)
                      for k, d in zip(np.arctan2(x, f), np.hypot(x, f), strict=True)])
        self.skin = r
        # 胸上省、腰省分别在两条压力线消失。肩胛处的褶量不能复制到前胸。
        rails = np.array([
            # 高度  半宽  前中  后中  横向指数
            [1.085, .0990, -.1030, .066, 2.04],
            [1.106, .0945, -.0980, .055, 2.08],
            [1.138, .0908, -.0945, .046, 2.10],
            [1.172, .0940, -.0960, .044, 2.11],
            [1.200, .0980, -.0985, .046, 2.14],
            [1.222, .1040, -.1080, .051, 2.20],
            [1.249, .1080, -.1155, .060, 2.23],
            [1.266, .1080, -.1148, .070, 2.24],
            [1.286, .1075, -.1077, .081, 2.21],
            [1.301, .1060, -.0975, .086, 2.15],
            [1.325, .1050, -.0875, .091, 2.08],
        ])
        w, front, back, n = PchipInterpolator(rails[:, 0], rails[:, 1:])(z.clip(1.085, 1.325)).T[:, :, None]
        cy = self.axis[:, None]
        side = np.where(cos(a) >= 0., cy - front, back - cy)
        rr = (abs(sin(a)/w)**n + abs(cos(a)/side)**n)**(-1./n)
        cup = exp(-((abs(sin(a)*rr) - .046)/.032)**2 - ((z[:, None] - 1.261)/.043)**2)
        rr += .0048*cup*_fade(.12, .71, cos(a))
        soft = gaussian_filter(r, (2.4, 2.), mode=("nearest", "wrap"))
        dz = np.gradient(soft, .001, axis=0) + np.gradient(self.axis, .001)[:, None]*-cos(a)
        da = np.gradient(soft, 2.*pi/len(a), axis=1)/np.maximum(r, .02)
        ease = .0071*np.sqrt(1. + np.minimum(1.65, dz*dz + da*da))
        shell = _fair(rr, _fair(soft, r, .001) + ease)
        self.radius = gaussian_filter(shell, (1.6, 1.35), mode=("nearest", "wrap"))

    def at(self, a, z, *, skin=False, lift=0.):
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        field = self.skin if skin else self.radius
        r = grid_sample(field[..., None], 1000.*(z - self.heights[0]),
                        a*(field.shape[1]/(2.*pi)), wrap=True)[..., 0] + lift
        return np.stack((r*sin(a), np.interp(z, self.heights, self.axis) - r*cos(a), z), -1)

    def chest(self, x, z, seat=0.):
        """前中 60 mm 的门襟、钉扣共用这一张母版，可微分求扣轴。"""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        lo, hi = np.zeros_like(z), np.full_like(z, 1.06)
        for _ in range(15):
            mid = (lo + hi)*.5
            small = self.at(mid, z)[..., 0] < abs(x)
            lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
        y = self.at(np.sign(x)*.5*(lo + hi), z)[..., 1]
        return np.stack((x, y - seat, z), -1)


def _fabric():
    from common import bl, toon

    def weave(name, light, shade, pale=False):
        m = toon.toon(name, light, shade, tones=toon.CLOTH, cast=.78, rim=.44, rim_depth=.007)
        # 与实褶同源的闭塞色；不依赖场景 AO，远看能保留门襟和褶谷。
        nt = m.node_tree
        b = toon.Builder(nt)
        depth = b.n("ShaderNodeAttribute", attribute_name="dk").outputs[2]
        for socket, tint in (("Base", (.44, .37, .56)), ("Shade", (.54, .48, .68))):
            target = nt.nodes["TOON"].inputs[socket]
            b.link(b.mix(depth, bl.vector(target), (*tint, 1.), "MULTIPLY"), target)
        return toon.silk(m, wide=None if pale else "#636596", peak="#FEF7FF" if pale else "#AEA5CF",
                         broad=.075 if pale else .21, narrow=.043 if pale else .075, shade=.33,
                         thread=.19, wave=.038, flat=.53, band=.072 if pale else .19)
    return {
        "pearl": weave("bls_pearl", "#FFF9FB", "#D8D0E3", True),
        "hem": weave("bls_turn", "#F5ECFA", "#C9BEDA", True),
        "ink": weave("bls_twill", "#303154", "#191D3D"),
        "rib": weave("corset_rib", "#37375E", "#1F2144"),
        "welt": weave("corset_welt", "#232442", "#141630"),
        "button": toon.toon("bls_lacquer", "#3E4479", "#1C2043", spec=.66, spec_size=.967, rim=.49),
        "gold": toon.gold("corset_gilt", stops=[(0., "#9D634C"), (.28, "#BC8264"), (.47, "#EDBD93"),
                                 (.58, "#FFEDD2"), (.67, "#E7AF87"), (.85, "#E5B88E"), (1., "#FFF5EB")]),
    }


def _chart(p, ring):
    # 经向、纬向按平均实长排版；闭合只在 UV 解缝，不复制网格经线。
    def ticks(q, axis):
        arc = np.linalg.norm(np.diff(q, axis=axis), axis=2).mean(axis=1 - axis)
        return np.r_[0., np.cumsum(arc)]/arc.sum()
    across = np.concatenate((p, p[:, :1]), axis=1) if ring else p
    return np.stack(np.meshgrid(ticks(across, 1), ticks(p, 0)), -1)


def _unwrap(shell, count):
    """每片正反面分岛；翻边的弧长方向单独展开，避免塌成一维 UV。"""
    uv = shell.uvs.reshape(-1, 4, 2).copy()
    uv[:2*count] = uv[:2*count]*(.985, .461) + (.0075, .0075)
    uv[count:2*count, :, 1] += .523
    rim = uv[2*count:]
    stops = np.linspace(.0075, .9925, len(rim) + 1)
    rim[:, :, 0] = np.column_stack((stops[:-1], stops[1:], stops[1:], stops[:-1]))
    rim[:, :, 1] = [.483, .483, .517, .517]
    return uv.reshape(-1, 2)


def _bind(p, neck=False):
    from common import body
    ws = body.weights(p)
    if neck:
        # 领脚压在结带下，立领向上逐步交给颈骨。
        share = _fade(1.391, 1.451, p[..., 2].ravel())
        ws = {bone: w*(1. - share) for bone, w in ws.items()}
        ws["neck"] = share
    ws = {key: np.where(w > .002, w, 0.) for key, w in ws.items()}
    total = sum(ws.values())
    return {key: w/total for key, w in ws.items() if w.any()}


_BLUE = (1.217, 1.251, 1.283)


class _Blouse:
    def __init__(self, ctx, last, mats, shoulders):
        self.ctx, self.last, self.mats, self.shoulders = ctx, last, mats, shoulders

    def cut(self, name, p, cloth, thickness, line, *, ring=False, out=1, shade=0.,
            dye=0, inside=1, edge=None, ns=None, anchors=None, neck=False, fine=1):
        from common import top_cloth, top_geo
        shell = top_cloth.Sheet(p, thickness, closed=ring, out=out, ns=ns,
                                r=2, fat=.90, uv=_chart(p, ring))
        rows, cols = p.shape[:2]
        size = (rows - 1, cols - 1 + ring)
        count = size[0]*size[1]
        ids = np.empty(len(shell.faces), int)
        ids[:count] = np.broadcast_to(dye, size).ravel()
        ids[count:2*count] = inside
        ids[2*count:] = inside if edge is None else edge
        ws = shell.carried(_bind(p if anchors is None else anchors, neck))
        shade = shell.rep(np.broadcast_to(shade, (rows, cols)).clip(0., 1.))
        piece = top_geo.Mesh().add(shell.verts, shell.faces, ws, _unwrap(shell, count), ids, dk=shade)
        ink = "#675875" if cloth[0] in ("pearl", "hem") else "#19182E"
        piece.out(self.ctx, name, [self.mats[k] for k in cloth], outline=line, line=ink, fine=fine, sharp=74)

    def corset(self):
        # 两条金线不是漂浮圆管：两圈金纱和暗嵌槽与收腰布片共边、共 UV。
        from common.top_cloth import cord
        line = .615
        half = np.r_[_cut(0., line - .04, 27), line + np.array([-.040, -.028, -.018, -.011,
                     -.006, 0., .006, .011, .017, .022, .026, .030, .034, .040]),
                     _cut(line + .05, pi, 68), pi]
        a = np.r_[half, 2.*pi - half[-2:0:-1]][None, :]
        q = np.r_[_cut(0., .075, 4), _cut(.075, .934, 27), np.linspace(.934, 1., 7)][:, None]
        z = 1.085 + (_waist(a) - 1.085)*q
        # 两根鱼骨在腰窝略收，沿胸下缘回展。
        a = a + np.sin(a*2.)*(.017 - .035*sin(pi*q) + .028*q)
        course = abs((a + pi) % (2.*pi) - pi)
        d = (course - line - np.sin(line*2.)*(.017 - .035*sin(pi*q) + .028*q))*.099
        hem = _waist(a) - z
        gold = cord(d, .0024, .00052) + cord(d - .00257, .00082, .00029)
        fillet = .00046*exp(-((abs(d) - .0043)/.0014)**2) + .00055*exp(-(hem/.0019)**2)
        turn = .0018*_fade(.87, .997, q) + .00036*_fade(.09, 0., q)
        # 暗缎的小横拉痕止于腰省，不穿过金线。
        side = _fade(.70, 1.13, course)*_fade(2.9, 1.87, course)
        wrinkle = .0013*side*exp(-((q - .29)/.19)**2)*sin(35.*q - 7.*course + 1.6*sin(course*4.))
        p = self.last.at(a, z, lift=gold + fillet + turn + wrinkle)
        seam = abs(d - .00055)
        shadow = .43*exp(-((seam - .0038)/.0011)**2) + .29*exp(-((hem - .0033)/.0009)**2)
        shadow += .44*exp(-((course - 2.45 - .104*sin(pi*q))/.03)**2)
        def cells(v):
            return .25*(v[1:] + v[:-1] + np.roll(v[1:] + v[:-1], -1, 1))
        m = cells(d)
        dye = np.where((abs(m) < .00125) | (abs(m - .00257) < .00037), 3,
                       np.where((abs(m - .00065) < .0031) | (cells(hem) < .0017), 2,
                                np.where(m < 0., 1, 0)))
        self.cut("corset_basque", p, ("ink", "rib", "welt", "gold"), .00145, .0017,
                 ring=True, shade=shadow, dye=dye, inside=2)

    def bust(self):
        # 抽褶到侧片减密；前胸下缘先反包进腰封，再向外释放。
        half = np.r_[_cut(0., .30, 15), _cut(.30, .86, 54), _cut(.86, 1.41, 24),
                     _cut(1.41, 1.70, 9), np.linspace(1.70, pi, 40)]
        a = np.r_[half, 2.*pi - half[-2:0:-1]][None, :]
        q = np.r_[_cut(0., .1, 6), _cut(.1, .90, 28), np.linspace(.9, 1., 7)][:, None]
        z = (_waist(a) - .002)*(1. - q) + _square(a)*q
        p = self.last.at(a, z)
        x = abs(p[..., 0])
        c = abs((a + pi) % (2.*pi) - pi)
        bow = sin(pi*q)
        # 细褶有短长两种省道，折回的布脊和折谷不共中线。
        relief = .0014*bow*_fade(1.22, .74, c) - .0018*_fade(.050, .002, q)
        shade = .33*exp(-((q - .050)/.048)**2) + .20*exp(-((q - .959)/.036)**2)
        for centre, lift, drift, depth in ((.033, .003, -.003, .62), (.045, .006, -.001, 1.),
                                          (.055, .008, .001, .88), (.069, .006, .001, .66),
                                          (.078, .003, -.001, .48)):
            depth *= _fade(.91, .75, c)
            gap = x - (centre + lift*bow + drift*q)
            width = .0020 + .00075*bow
            pinch = exp(-(gap/width)**2)
            roll = exp(-((gap - width*1.56)/(width*1.09))**2)
            strength = depth*(.73 + .39*(1. - bow))*_fade(.010, .087, q)
            relief += strength*(.00145*roll - .00131*pinch)
            shade = shade + strength*(.42*pinch + .10*exp(-((gap + .0028)/.003)**2))
        grain = (69.*c + 1.2*sin(16.*c) + 2.*bow)
        tension = (exp(-((q - .92)/.118)**2) + .66*exp(-((q - .073)/.097)**2))
        tension = tension*_fade(.21, .38, c)*_fade(.94, .72, c)
        relief += .00117*tension*sin(grain)
        relief += .00088*exp(-((c - .869)/.020)**2)
        shade += .43*exp(-((c - .85)/.012)**2) + .24*tension*(1. - sin(grain))*.5
        p = self.last.at(a, z, lift=relief)
        c = .5*(c + np.roll(c, -1, axis=1))
        dye = np.where(c < .86, 0, np.where(c < .895, 3, 2))
        self.cut("bls_smocks", p, ("pearl", "hem", "ink", "welt"), .00122, .0015,
                 ring=True, shade=shade, dye=dye, edge=1)

    def ruching(self, name, frill, out, line, gauge, *, anchor=None):
        from common import top_cloth
        p, n = top_cloth.hemmed(frill, out, h=.27*gauge)
        q = frill.rows[:, None]
        depth = .5 - .5*cos(2.*pi*frill.phase)
        smudge = (.20 + .17*q)*depth**2 + .18*_fade(.18, 0., q)
        smudge += .125*exp(-((q - .877)/.022)**2)
        self.cut(name, p, ("pearl", "hem"), gauge*(.68 + .32*q + .21*_fade(.86, .95, q)),
                 line, ns=n, shade=smudge, out=out, anchors=anchor, fine=0)

    def placket(self):
        from common import top_cloth
        # 花边从门襟压脚下起，不将胸衣的圆弧近似成一张平板。
        z = np.linspace(1.202, 1.2896, 68)
        for sign, side in ((1, "L"), (-1, "R")):
            seam = self.last.chest(np.full_like(z, sign*.0126), z, .00265)
            def ground(x, h):
                p = self.last.chest(x, h, .0021)
                return p, np.broadcast_to((0., -1., 0.), p.shape)
            ruche = top_cloth.flounce(
                seam, np.tile([sign, 0., 0.], (len(z), 1)), np.tile([0., -1., 0.], (len(z), 1)),
                .0147 + .0014*sin(pi*(z - 1.202)/.096), .0128, 53 if sign == 1 else 57,
                floor=ground, om=(66., 83.), om0=27., depth=.0047, base=.00076,
                rise=(.09, .77), drop=.16, sway=.025, lay=.060, spw=16, nq=7,
                vary=.14, jit=.19, lvar=.04, ends=.66)
            self.ruching("bls_jabot_" + side, ruche, -sign, .00062, .0007)
        # 立边和两道回针压线。扣眼处略陷，接触暗缝随针脚同源。
        x = np.linspace(-.0119, .0119, 25)[None, :]
        z = np.linspace(1.201, 1.2891, 67)[:, None]
        distance = .0119 - abs(x)
        thread = exp(-((distance - .00194)/.00064)**2)
        pick = .5 + .5*cos(z*2.*pi/.0037)
        dent = sum(exp(-((z - h)/.0057)**2) for h in _BLUE)*exp(-(x/.0063)**2)
        seat = .0052 + .00042*exp(-(distance/.0013)**2) - .00038*thread - .00054*dent
        p = self.last.chest(x, z, seat + .00018*pick*thread)
        self.cut("bls_placket", p, ("pearl", "hem"), .00134, .00079, shade=.35*dent + (.23 + .13*pick)*thread)

    def binding(self):
        # 方领收褶：沿真实弧长压小齿，最高点略往胸壁卷回。
        from common.top_geo import lengths
        a = np.linspace(-.89, .89, 225)[None, :]
        q = np.linspace(0., 1., 12)[:, None]
        rail = self.last.at(a[0], _square(a[0]))
        arc = lengths(rail)
        f = 2.*pi*(12.*arc/arc[-1] + .052*sin(5.*a) + .026*sin(12.*a))
        tip = (.5 - .5*cos(f))**.49
        z = _square(a) - .0057 + q*(.0101 + .0039*tip)
        gather = .00275 + (.00039 + q*.0021)*tip + .00114*sin(pi*q)
        gather += .00054*exp(-((q - .17)/.10)**2) - .00036*exp(-((q - .31)/.08)**2)
        gather += .0027*exp(-(a/.27)**4)
        p = self.last.at(a, np.minimum(z, _square(a)), lift=gather)
        p[..., 2] = z
        shade = .32*(1. - tip)**2 + .24*exp(-((q - .30)/.077)**2)
        self.cut("bls_scallop", p, ("pearl", "hem"), .00084, .00068, shade=shade)

    def collar(self):
        # 前衩逐渐并拢。颈前、肩根与背中取不同起坡，领顶绕后颈升高。
        s = np.linspace(0., 1., 241)[None, :]
        v = np.r_[_cut(0., .14, 4), _cut(.14, .86, 17), np.linspace(.86, 1., 7)][:, None]
        gap = .012 + .132*(1. - v)**1.7
        a = gap + (2.*pi - 2.*gap)*s
        c = cos(a)
        bottom = 1.419 - .046*np.maximum(c, 0.)**2.15 - .023*np.minimum(c, 0.)**2
        valley = .5 + .5*cos(2.*pi*15*s)
        petals = np.maximum(0., 1. - valley)**.425
        top = 1.4317 + .0065*petals + .0045*(1. - c) - .0072*_fade(.76, 1., c)
        z = bottom + v*(top - bottom)
        face = self.last.at(a, z, skin=True)
        # 斜坡处留出垂向翻领空间，领尖微向外翘。
        welt = .00061*exp(-((v - .076)/.039)**2) + .00044*exp(-((v - .952)/.038)**2)
        lift = .00585 + .0023*petals*v*v + .0014*(1. - v) + welt
        lift += .0019*_fade(1.398, 1.420, z)*_fade(1.436, 1.419, z)
        p = face + np.stack((sin(a)*lift, -c*lift, np.zeros_like(a)), -1)
        seam = .31*exp(-((v - .116)/.027)**2) + .18*valley**3*v**3
        self.cut("bls_petal_collar", p, ("pearl", "hem"), .00129, .00106, shade=seam, neck=True)

    def buttons(self):
        from common import top_geo
        # 以量体母面的两条切线安扣，浅浮雕外圈、反光斜面及圆顶分开压色。
        for gold, centres in ((False, [(0., h) for h in _BLUE]),
                              (True, [(sign*x, z) for sign in (-1, 1)
                                      for x, z in ((.0369, 1.174), (.0351, 1.128))])):
            buttons = top_geo.Mesh()
            for no, (x, z) in enumerate(centres):
                at, step = self.last.chest, .0015
                axis = unit(np.cross(at(x + step, z) - at(x - step, z), at(x, z + step) - at(x, z - step)))
                seat = at(x, z, .00023 if gold else .0048)
                p, f, uv = top_geo.dome(seat, axis, .00815 if gold else .0061, .0043 if gold else .0038,
                    nu=28, prof=((.68, -.32), (.91, -.15), (1., .16), (.98, .38), (.90, .54),
                                 (.80, .57), (.76, .522), (.70, .69), (.53, .85), (.30, .966)))
                # 封底也有独立 UV 岛；扣面不跨越不同的骨权。
                uv[:, 1] *= .78
                a = np.arange(28)[::-1]*2.*pi/28
                uv[-28:] = np.column_stack((.50 + .094*cos(a), .89 + .094*sin(a)))
                uv[:, 0] = (no + uv[:, 0])/len(centres)
                ws = {b: np.full(len(p), w[0]) for b, w in _bind(seat[None, :]).items()}
                dk = np.r_[np.repeat([.35, .49, .23, 0., 0., .28, .65, .14, 0., 0.], 28), 0.]
                dye = np.zeros(len(f), int)
                dye[:56] = 1
                buttons.add(p, f, ws, uv, dye, dk=dk)
            palette = [self.mats["gold" if gold else "button"], self.mats["welt"]]
            buttons.out(self.ctx, "corset_buttons" if gold else "bls_buttons", palette,
                        line="#673E42" if gold else "#1F1B39", outline=.00072, fine=1)

    def shoulder(self, sign, side):
        from common import top_cloth
        # 里边收进颈根，外边绕过肩峰。前后端和胸片共用同一条领口曲线。
        u = np.linspace(0., 1., 21)[None, :]
        t = np.linspace(0., 1., 111)[:, None]
        fa = sign*(.844 + .211*u)
        ba = sign*(pi - .705 - .275*u)
        start = self.last.at(fa, _square(fa), lift=.00155)
        stop = self.last.at(ba, _square(ba), lift=.00155)
        mid = np.array((0., .013, 1.342))
        left, right = start - mid, stop - mid
        begin = np.arctan2(left[..., 2], -left[..., 1])
        end = pi - np.arctan2(right[..., 2], right[..., 1])
        arc = begin + t*(end - begin)
        crown = sin(pi*t)**1.38
        x = (1. - t)*start[..., 0] + t*stop[..., 0]
        x += crown*(sign*(.0435 + .0475*u) - .5*(start[..., 0] + stop[..., 0]))
        n = np.stack((np.zeros_like(arc), -cos(arc), sin(arc)), -1)
        centre = np.broadcast_to(mid, n.shape).copy()
        centre[..., 0] = x
        # 从肩的外面投向扇心，取锁骨和肱骨二者较外的一层。不能简单地取 z 最大值。
        span = np.linalg.norm(left[..., 1:], axis=-1)*(1. - t) + np.linalg.norm(right[..., 1:], axis=-1)*t
        radius = span.copy()
        for j, k in np.ndindex(radius.shape):
            hit = self.shoulders.ray_cast((centre[j, k] + .18*n[j, k]).tolist(), (-n[j, k]).tolist(), .18)[3]
            if hit is not None:
                radius[j, k] = .18 - hit + .0054
        fair = gaussian_filter(radius, (2.15, 1.4), mode="nearest")
        fit = _fair(fair, radius - .0022, .002)
        span += (fit - span)*_fade(0., .22, t)*_fade(1., .82, t)
        span += .00072*(exp(-((u - .081)/.054)**2) + exp(-((u - .9)/.072)**2))
        p = centre + span[..., None]*n
        score = exp(-((u - .136)/.041)**2) + exp(-((u - .83)/.047)**2)
        self.cut("bls_brace_" + side, p, ("ink", "welt"), .00155, .00145,
                 out=sign, shade=score*.38, ns=n)
        # 由腰省经肩头一直回到后腰；斜开口下方的褶量向内收，留出袖山。
        fore, rear = p[0, -1], p[-1, -1]
        v = np.linspace(0., 1., 40, endpoint=False)
        a = sign*(1.106 - .051*v)
        b = sign*(pi - 1.037 + .057*v)
        low = self.last.at(a, 1.193 + (fore[2] - 1.193)*v, lift=.00114)
        high = self.last.at(b, 1.196 + (rear[2] - 1.196)*v, lift=.00114)
        trail = np.vstack((low, p[:, -1], high[::-1]))
        # 消除换版处非均匀采样造成的窄尖，翻边和根边仍共用一条连续母线。
        trail = gaussian_filter(trail, (1.22, 0.), mode="nearest")
        trail[:,0] += sign*.00165
        z = trail[:, 2]
        cap = _fade(1.275, 1.414, z)
        crown = _fade(1.198, 1.256, z)*(.40 + .60*cap)
        w = .0141 + .014*crown + .019*cap
        roll = np.clip(arc[:, -1], 0., pi)
        angles = np.r_[np.zeros(len(low)), roll, np.full(len(high), pi)]
        normals = np.column_stack((np.zeros_like(z), -cos(angles), sin(angles)))
        along = np.array([sign, 0., 0.])
        release = (.46 - .27*cap)[:, None]
        spread, up = unit(along + release*normals), unit(normals - release*along)
        frill = top_cloth.flounce(trail, spread, up, w, .0265, 317 if sign == 1 else 325,
                                 om=(77., 97.), om0=27., depth=.0064 + .0077*crown,
                                 base=.00063, rise=(.09, .88), drop=.22, nq=10, spw=19,
                                 lay=.064, sway=.042, puff=.13, jit=.20, lvar=.056, vary=.145, ends=.54)
        self.ruching("bls_epaulet_" + side, frill, -sign, .00102, .00091,
                     anchor=np.broadcast_to(frill.grid[:1], frill.grid.shape))


def build(ctx):
    """修形、腋圈和颈根锁定后裁制，须先于胸结与运动打底。"""
    from common import design, mesh_io
    names = design.value("body", "names")
    parts = {o.name: o.data for o in ctx.objs if o.name in (
        names["lower_torso"], names["torso"], *names["upperarm"].values())}
    bust = parts[names["torso"]]
    upper = mesh_io.positions(bust)
    lower = mesh_io.positions(parts[names["lower_torso"]])
    rings = np.vstack((lower.reshape(-1, 192, 3)[:-1], upper.reshape(-1, 192, 3)))
    points, f = [upper], [mesh_io.triangles(bust)]
    for side in ("L", "R"):
        arm = parts[names["upperarm"][side]]
        f.append(mesh_io.triangles(arm) + sum(map(len, points)))
        points.append(mesh_io.positions(arm))
    surface = mesh_io.surface_tree(np.vstack(points), np.vstack(f))
    shirt = _Blouse(ctx, _Last(rings), _fabric(), surface)
    shirt.corset()
    shirt.bust()
    shirt.binding()
    shirt.placket()
    shirt.buttons()
    shirt.collar()
    for sign, side in ((1, "L"), (-1, "R")):
        shirt.shoulder(sign, side)
