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
    # 前片拱起，侧缝压低，避免承托线把白胸衣截成平底。
    return 1.1845 + .0145*c*c + .005*np.minimum(c, 0.)**2


_BIB = .942  # 方领与肩带相接的角位；下摆和袖窿由同一条公主线展开。


def _square(a):
    # 前中略起伏，向肩带下落；开袖区仍包住无肩带内衬。
    u = abs((a + pi) % (2.*pi) - pi)
    front = 1.305 + .0016*sin(3.8*u)**2 - .006*_fade(.40, 1.08, u)
    return front + (1.254 - front)*_fade(1.085, 1.48, u) + .064*_fade(1.64, 2.16, u)


def _princess(q):
    """腰省收圆，中段向臂侧放出弧量，领端收回到肩带内侧。"""
    return .817 + (_BIB - .817)*q + .145*sin(pi*q)**1.12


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
            [1.216, .1045, -.1087, .050, 2.22],
            [1.238, .1110, -.1169, .057, 2.29],
            [1.254, .1125, -.1192, .063, 2.33],
            [1.269, .1120, -.1180, .071, 2.32],
            [1.289, .1095, -.1092, .082, 2.27],
            [1.305, .1060, -.0970, .087, 2.16],
            [1.325, .1050, -.0875, .091, 2.08],
        ])
        w, front, back, n = PchipInterpolator(rails[:, 0], rails[:, 1:])(z.clip(1.085, 1.325)).T[:, :, None]
        cy = self.axis[:, None]
        side = np.where(cos(a) >= 0., cy - front, back - cy)
        rr = (abs(sin(a)/w)**n + abs(cos(a)/side)**n)**(-1./n)
        # 弧量主要放向侧前，不在前中堆出两座独立鼓包。
        ease_x = (abs(sin(a)*rr) - .054)/.040
        rr += .0041*exp(-ease_x**2 - ((z[:, None] - 1.261)/.041)**2)*_fade(.12, .71, cos(a))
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
        # 棉纱高半调、蓝斜纹低绒光。翻面保留带紫的冷影，浅色不被 AO 压灰。
        tones = toon.Tones(half=(.38, .67) if pale else (.34, .61), contact=.61 if pale else .74,
                           deep=(.57, (.75, .69, .84)) if pale else (.69, (.60, .60, .81)))
        m = toon.toon(name, light, shade, tones=tones, cast=.66 if pale else .77, rim=.36, rim_depth=.007)
        # 与实褶同源的闭塞色；不依赖场景 AO，远看能保留门襟和褶谷。
        nt = m.node_tree
        b = toon.Builder(nt)
        depth = b.n("ShaderNodeAttribute", attribute_name="dk").outputs[2]
        for socket, tint in (("Base", (.52, .45, .66)), ("Shade", (.61, .53, .72))):
            target = nt.nodes["TOON"].inputs[socket]
            b.link(b.mix(depth, bl.vector(target), (*tint, 1.), "MULTIPLY"), target)
        return toon.silk(m, wide=None if pale else "#747AB2", peak="#FEFAFF" if pale else "#ABAADC",
                         broad=.063 if pale else .24, narrow=.032 if pale else .058, shade=.38,
                         thread=.14 if pale else .23, wave=.032, flat=.50, band=.055 if pale else .138)
    return {
        "pearl": weave("bls_pearl", "#FFF9FB", "#D7CDDF", True),
        "hem": weave("bls_turn", "#F2EBF7", "#C8BCD5", True),
        "ink": weave("bls_twill", "#3C406A", "#25294F"),
        "rib": weave("corset_rib", "#414470", "#27294C"),
        "welt": weave("corset_welt", "#282944", "#191B34"),
        "button": toon.toon("bls_lacquer", "#404578", "#242646", spec=.69, spec_size=.975, rim=.38),
        "gold": toon.gold("corset_gilt", stops=[(0., "#925849"), (.26, "#BE7F61"), (.45, "#F0BF96"),
                                 (.56, "#FFF4DA"), (.64, "#E7AC84"), (.86, "#E6BB96"), (1., "#FFF1D8")]),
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


_BLUE = (1.214, 1.251, 1.289)
_GILT = ((.040, 1.175), (.037, 1.130))
_PLACKET = .0116


def _roll(z):
    """门襟与两侧窄褶底布随胸衣正中的经向弓量贴合。"""
    q = np.clip((z - (_waist(0.) - .002))/(_square(0.) - (_waist(0.) - .002)), 0., 1.)
    return .00155*sin(pi*q)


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
        line = .680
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
        fillet = .00051*exp(-((abs(d) - .0043)/.0014)**2) + .00062*exp(-(hem/.0019)**2)
        turn = .0020*_fade(.87, .997, q) + .00036*_fade(.09, 0., q)
        # 从鱼骨收进侧缝的两条斜牵褶，上短下长，谷线止于后腰省。
        flank = _fade(.73, 1.06, course)*_fade(2.64, 1.70, course)
        lower = q - (.24 + .16*sin(2.7*course - 1.05))
        upper = q - (.68 - .13*sin(3.3*course - 1.67))
        tuck = exp(-(lower/.078)**2) + .61*exp(-(upper/.057)**2)
        ridge = exp(-((lower - .092)/.10)**2) + .48*exp(-((upper + .073)/.08)**2)
        lift = gold + fillet + turn + flank*(.0017*ridge - .00105*tuck)
        # 按扣座位置在布面做浅凹，不把金线给扣眼让路。
        x = abs(self.last.at(a, z)[..., 0])
        seat = sum(exp(-((x - u)**2 + (z - h)**2)/.0092**2) for u, h in _GILT)*_fade(.87, .5, course)
        p = self.last.at(a, z, lift=lift - .00042*seat)
        seam = abs(d - .00055)
        shadow = .43*exp(-((seam - .0038)/.0011)**2) + .29*exp(-((hem - .0033)/.0009)**2)
        shadow += .32*exp(-((course - 2.45 - .104*sin(pi*q))/.035)**2)
        shadow += .53*seat + .26*flank*tuck + .15*exp(-(hem/.013)**2)

        def cells(v):
            return .25*(v[1:] + v[:-1] + np.roll(v[1:] + v[:-1], -1, 1))
        m = cells(d)
        dye = np.where((abs(m) < .00125) | (abs(m - .00257) < .00037), 3,
                       np.where((abs(m - .00065) < .0031) | (cells(hem) < .0017), 2,
                                np.where(m < 0., 1, 0)))
        # 将厚度压回量体径向，不使背衬在密排的双金线下反折。
        radial = np.stack((sin(a), -cos(a), np.zeros_like(a)), -1)
        self.cut("corset_basque", p, ("ink", "rib", "welt", "gold"), .00145, .0017,
                 ring=True, shade=shadow, dye=dye, inside=2, ns=radial)

    def bust(self):
        # 经纬网跟着公主线走，白片与两侧深蓝嵌条不是两张相交的壳。
        half = np.r_[_cut(0., .252, 13), _cut(.252, _BIB, 69), _cut(_BIB, _BIB + .032, 5),
                     _cut(_BIB + .032, 1.45, 25), _cut(1.45, 1.73, 8), np.linspace(1.73, pi, 39)]
        pattern = np.r_[half, -half[-2:0:-1]][None, :]
        q = np.r_[_cut(0., .11, 7), _cut(.11, .89, 30), np.linspace(.89, 1., 8)][:, None]
        course = abs(pattern)
        spread = _fade(.25, .90, course)*_fade(1.45, _BIB + .032, course)
        a = pattern + np.sign(pattern)*(_princess(q) - _BIB)*spread
        z = (_waist(a) - .002)*(1. - q) + _square(a)*q
        x = abs(self.last.at(a, z)[..., 0])
        bow = sin(pi*q)
        edge = exp(-((q - .918)/.121)**2) + .73*exp(-((q - .084)/.097)**2)
        front = _fade(_BIB, _BIB - .075, course)
        relief = .00155*bow*_fade(1.25, .76, course) - .00165*_fade(.060, .0, q)
        shade = .37*exp(-((q - .047)/.058)**2) + .21*exp(-((q - .963)/.038)**2)
        shade = shade + .17*exp(-((x - .025)/.0041)**2)*front
        # 腰口、领口、横向弓量、褶深。长省越往外越斜，中身由窄谷转为宽而轻的布脊。
        darts = ((.030, .030, .006, .47), (.038, .044, .015, 1.),
                 (.049, .061, .020, .87), (.058, .072, .020, .60))
        tension = front*_fade(.019, .095, q)*_fade(1., .93, q)
        for start, stop, sweep, depth in darts:
            gap = x - (start + (stop - start)*q + sweep*bow)
            width = .00175 + .00108*bow
            pinch = exp(-(gap/width)**2)
            ridge = exp(-((gap - width*1.63)/(width*1.56))**2)
            pull = tension*depth*(.93 - .39*bow + .27*edge)
            relief += pull*(.00138*ridge - .00148*pinch)
            shade += pull*(.49*pinch + .08*exp(-((gap + width)/.0046)**2))
            # 两头细短抽褶在横向张力最强的中段消失。
            tuck = exp(-((gap - .0045 - .004*bow)/.00175)**2)
            relief -= .00115*edge*pull*tuck
            shade += .24*edge*pull*tuck
        # 承托线下翻的软阴影和压褶共材质，褶谷、胁缝吃色略深。
        seam = course - _BIB
        relief += .00108*exp(-((seam - .013)/.021)**2)
        shade += .36*exp(-((seam + .010)/.016)**2)
        shade += .35*front*_fade(.53, .30, q + 8.*relief)
        p = self.last.at(a, z, lift=relief)
        c = .5*(course + np.roll(course, -1, axis=1))
        dye = np.where(c < _BIB, 0, np.where(c < _BIB + .032, 3, 2))
        self.cut("bls_smocks", p, ("pearl", "hem", "ink", "welt"), .00122, .0015,
                 ring=True, shade=shade, dye=dye, edge=1)

    def ruching(self, name, frill, out, line, gauge, *, anchor=None, pressed=False):
        from common import top_cloth
        p, n = top_cloth.hemmed(frill, out, h=.27*gauge)
        if pressed:
            # 窄蕾丝的底布比外瓣平缓，避免内侧抢褶。
            n = unit(gaussian_filter(n, (.65, 1., 0.), mode="nearest"))
        q = frill.rows[:, None]
        depth = .5 - .5*cos(2.*pi*frill.phase)
        smudge = (.16 + .24*q)*depth**2 + .24*_fade(.22, 0., q)
        smudge += .115*exp(-((q - .877)/.028)**2) + .09*depth*_fade(.93, .28, q)
        self.cut(name, p, ("pearl", "hem"), gauge*(.68 + .32*q + .21*_fade(.86, .95, q)),
                 line, ns=n, shade=smudge, out=out, anchors=anchor, fine=0)

    def placket(self):
        from common import top_cloth
        # 根边缝在门襟两侧之下，领端避开横向花边，下角束回腰封。
        z = np.linspace(_waist(0.) + .0006, _square(0.) - .0019, 75)
        t = (z - z[0])/(z[-1] - z[0])
        length = .0145 + .0024*sin(pi*t)**.72 - .0024*(_fade(.13, 0., t) + _fade(.86, 1., t))
        def ground(x, h):
            p = self.last.chest(x, h, _roll(h) + .00124)
            return p, np.broadcast_to((0., -1., 0.), p.shape)
        for sign, side in ((1, "L"), (-1, "R")):
            seam = self.last.chest(sign*(_PLACKET - .00125), z, _roll(z) + .00124)
            ruche = top_cloth.flounce(
                seam, np.tile([sign, 0., 0.], (len(z), 1)), np.tile([0., -1., 0.], (len(z), 1)),
                length, .0117, 53 if sign == 1 else 57, floor=ground, om=(49., 68.), om0=17.,
                depth=.0043 + .0006*sin(3.*pi*t), base=.00058, rise=(.047, .85), drop=.19,
                sway=.049, lay=.11, spw=18, nq=8, vary=.17, jit=.19, lvar=.066, ends=.51)
            self.ruching("bls_jabot_" + side, ruche, -sign, .00062, .00056, pressed=True)
        # 各扣眼下的门襟略陷；两行回针沿收口弧线走。
        x = np.linspace(-_PLACKET, _PLACKET, 25)[None, :]
        z = np.linspace(_waist(0.) + .0002, _square(0.) + .0010, 81)[:, None]
        distance = _PLACKET - abs(x)
        thread = exp(-((distance - .0021)/.00074)**2)
        pick = .5 + .5*cos(z*2.*pi/.0039)
        dent = sum(exp(-((z - h)/.007)**2) for h in _BLUE)*exp(-(x/.0069)**2)
        seat = _roll(z) + .00365 + .0004*exp(-(distance/.0015)**2) - .00031*thread - .00053*dent
        p = self.last.chest(x, z, seat + .00016*pick*thread)
        shade = .49*dent + (.22 + .13*pick)*thread + .26*_fade(1.249, 1.227, z)
        self.cut("bls_placket", p, ("pearl", "hem"), .00121, .00079, shade=shade)

    def binding(self):
        # 方领收褶：沿真实弧长压小齿，最高点略往胸壁卷回。
        from common.top_geo import lengths
        a = np.linspace(-_BIB, _BIB, 257)[None, :]
        q = np.linspace(0., 1., 15)[:, None]
        rail = self.last.at(a[0], _square(a[0]))
        arc = lengths(rail)
        f = 2.*pi*(16.*arc/arc[-1] + .097*sin(6.*a) + .029*sin(15.*a))
        tip = (.5 - .5*cos(f + .48*(q - 1.)*sin(7.*a)))**.53
        # 中间两瓣缝到门襟下，向左右逐渐脱出，内褶谷从外瓣错半针。
        free = _fade(.12, .33, abs(a))
        z = _square(a) - .0074 + q*(.0078 + free*(.0025 + .0044*tip))
        gather = .00164 + free*(.00044 + (.0005 + q*.0023)*tip + .00143*sin(pi*q))
        gather += .00053*exp(-((q - .15)/.11)**2) - .00031*exp(-((q - .29)/.09)**2)
        gather -= .00174*free*_fade(.75, 1., q)
        p = self.last.at(a, np.minimum(z, _square(a)), lift=gather)
        p[..., 2] = z
        shade = .34*(1. - tip)**2*_fade(.14, .56, q) + .29*exp(-((q - .29)/.09)**2)
        self.cut("bls_scallop", p, ("pearl", "hem"), .00083, .00068, shade=shade)

    def collar(self):
        # 前领避开颏下，花瓣经向开张；底口的倒 V 真裂缝留给胸结，侧缘接肩带。
        s = np.linspace(0., 1., 261)[None, :]
        v = np.r_[_cut(0., .16, 5), _cut(.16, .84, 16), np.linspace(.84, 1., 8)][:, None]
        gap = .014 + .145*(1. - v)**1.32
        a = gap + (2.*pi - 2.*gap)*s
        c = cos(a)
        bottom = 1.418 - .047*np.maximum(c, 0.)**2.08 - .022*np.minimum(c, 0.)**2
        # 阔瓣、窄瓣交替，褶谷不在领身刻一圈等宽竖槽。
        phase = 2.*pi*13*s + .46*sin(8.*pi*s) + .21*(1. - v)*sin(10.*pi*s)
        valley = .5 + .5*cos(phase)
        petals = np.maximum(0., 1. - valley)**.445
        top = 1.429 - .006*c - .0077*_fade(.62, 1., c) + (.0065 + .0008*cos(3.*a))*petals
        z = bottom + v*(top - bottom)
        face = self.last.at(a, z, skin=True)
        fold = .5 + .5*cos(phase + .68*sin(pi*v))
        welt = .00068*exp(-((v - .083)/.046)**2) + .00049*exp(-((v - .952)/.045)**2)
        lift = .0063 + .0025*petals*v*v + .00165*(1. - v) + welt
        lift += .0015*(_fade(.30, .93, v) - .26)*(.63 - fold) + .0013*sin(pi*v)
        radial = np.stack((sin(a), -c, np.zeros_like(a)), -1)
        p = face + radial*lift[..., None]
        seam = .26*exp(-((v - .137)/.036)**2) + .24*fold**2*v**1.62
        seam += .23*exp(-(np.minimum(s, 1. - s)/.009)**2) + .13*_fade(.52, .05, v)
        self.cut("bls_petal_collar", p, ("pearl", "hem"), .00094, .00106, shade=seam, neck=True, ns=radial)

    def buttons(self):
        from common import top_geo
        # 由背面扣脚向前依次放样：半径比、高度比、槽内遮蔽。金扣滚双边，釉扣圆肩。
        gilded = ((.56, -.29, .44), (.83, -.13, .38), (.966, .04, .20), (1., .23, .06),
                  (.982, .40, .0), (.928, .52, .0), (.870, .53, .10), (.837, .47, .42),
                  (.805, .48, .33), (.765, .61, .07), (.611, .797, .0), (.375, .935, .0), (.17, .985, .0))
        glazed = ((.57, -.27, .35), (.84, -.10, .29), (.98, .09, .11), (1., .28, .0),
                  (.95, .51, .0), (.85, .665, .0), (.67, .815, .0), (.45, .925, .0), (.22, .983, .0))
        for gold, centres in ((False, [(0., h) for h in _BLUE]),
                              (True, [(sign*x, z) for sign in (-1, 1) for x, z in _GILT])):
            buttons = top_geo.Mesh()
            profile = gilded if gold else glazed
            segments = 40 if gold else 32
            angles = np.arange(segments)[::-1]*2.*pi/segments
            dk = np.r_[np.repeat([d for _, _, d in profile], segments), 0.]
            for no, (x, z) in enumerate(centres):
                at, step = self.last.chest, .0015
                axis = unit(np.cross(at(x + step, z) - at(x - step, z), at(x, z + step) - at(x, z - step)))
                seat = at(x, z, -.00014 if gold else _roll(z) + .00323)
                p, f, uv = top_geo.dome(seat, axis, .00855 if gold else .00652, .00465 if gold else .00395,
                                        nu=segments, prof=[(r, h) for r, h, _ in profile])
                # 独立底岛和整扣等权，避免腰部转动把圆扣扯成长椭圆。
                uv[:, 1] *= .78
                uv[-segments:] = np.column_stack((.50 + .094*cos(angles), .89 + .094*sin(angles)))
                uv[:, 0] = (no + uv[:, 0])/len(centres)
                ws = {b: np.full(len(p), w[0]) for b, w in _bind(seat[None, :]).items()}
                dye = np.zeros(len(f), int)
                dye[:2*segments] = dye[-1] = 1
                buttons.add(p, f, ws, uv, dye, dk=dk)
            palette = [self.mats["gold" if gold else "button"], self.mats["welt"]]
            buttons.out(self.ctx, "corset_buttons" if gold else "bls_buttons", palette,
                        line="#673E42" if gold else "#1F1B39", outline=.00072, fine=1)

    def shoulder(self, sign, side):
        from common import top_cloth
        # 里边收进颈根，外边绕过肩峰。前后端和胸片共用同一条领口曲线。
        u = np.linspace(0., 1., 21)[None, :]
        t = np.linspace(0., 1., 111)[:, None]
        fa = sign*(_BIB - .014 + .234*u)
        ba = sign*(pi - .726 - .298*u)
        start = self.last.at(fa, _square(fa), lift=.00155)
        stop = self.last.at(ba, _square(ba), lift=.00155)
        mid = np.array((0., .013, 1.342))
        left, right = start - mid, stop - mid
        begin = np.arctan2(left[..., 2], -left[..., 1])
        end = pi - np.arctan2(right[..., 2], right[..., 1])
        arc = begin + t*(end - begin)
        # 肩峰宽，锁骨前的两条墨带稍窄，向上前段外弧让出真实的方窗。
        crown = sin(pi*t)**1.68
        x = (1. - t)*start[..., 0] + t*stop[..., 0]
        x += crown*(sign*(.047 + .050*u) - .5*(start[..., 0] + stop[..., 0]))
        x += sign*.010*(1. - u)*sin(2.*pi*t)**2*sin(pi*t)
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
        span += .00079*(exp(-((u - .081)/.054)**2) + exp(-((u - .9)/.072)**2))
        span += .00165*sin(pi*u)*sin(pi*t) + .00142*_fade(.55, .22, t)*sin(pi*t)
        p = centre + span[..., None]*n
        # 肩带前外角接窿口处留圆角，容纳两层包边。
        p[0, -1] = .38*p[0, -1] + .31*(p[0, -2] + p[1, -1])
        score = exp(-((u - .136)/.041)**2) + exp(-((u - .83)/.047)**2)
        self.cut("bls_brace_" + side, p, ("ink", "welt"), .00155, .00145,
                 out=sign, shade=score*.38, ns=n)
        # 沿腰省、肩带外缘和后侧缝放一整条白荷叶。前片随公主线外放，避开泡袖内腋。
        fore, rear = p[0, -1], p[-1, -1]
        v = np.linspace(0., 1., 44, endpoint=False)
        a = sign*(_princess(v) + .290 - .070*v)
        b = sign*(pi - 1.087 + .063*v)
        low = self.last.at(a, 1.189 + (fore[2] - 1.189)*v, lift=.00147)
        high = self.last.at(b, 1.194 + (rear[2] - 1.194)*v, lift=.00132)
        trail = np.vstack((low, p[:, -1], high[::-1]))
        trail = gaussian_filter(trail, (1.4, 0.), mode="nearest")
        trail[:, 0] += sign*.00145
        z = trail[:, 2]
        cap = _fade(1.259, 1.396, z)
        fan = _fade(1.19, 1.269, z)
        width = .0205 + .0120*fan + .0225*cap + .0036*_fade(1.38, 1.42, z)
        angles = np.r_[np.zeros(len(low)), np.clip(arc[:, -1], 0., pi), np.full(len(high), pi)]
        normals = np.column_stack((np.zeros_like(z), -cos(angles), sin(angles)))
        along = np.array([sign, 0., 0.])
        # 朝前翻开以露出褶谷，绕到肩峰时折回，不能把顶部拉成两根竖尖。
        release = (.70 - .31*cap - .30*sin(angles)**2)[:, None]
        spread, up = unit(along + release*normals), unit(normals - release*along)
        frill = top_cloth.flounce(trail, spread, up, width, .0350, 317 if sign == 1 else 325,
                                 om=(71., 95.), om0=23., depth=.0072 + .0051*fan + .0058*cap,
                                 base=.00076, rise=(.067, .86), drop=.235, nq=12, spw=22,
                                 lay=.102, sway=.055, puff=.14, jit=.21, lvar=.071, vary=.17, ends=.47)
        # 布片在肩根先拱起，再向臂外侧垂下；翻面和里布共用这条折弧。
        q = frill.rows[:, None]
        crest = _fade(1.362, 1.420, frill.grid[0, :, 2])
        frill.grid[..., 2] += crest*(.0042*sin(pi*q) - .0116*q**2)
        self.ruching("bls_epaulet_" + side, frill, -sign, .00102, .00095,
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
