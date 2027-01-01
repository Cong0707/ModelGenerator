"""DeepSeek · 袖山的落肩剪口、抽袢和星藤翻袖。所有纸样在未缩放的人台上量取，单位米。"""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import numpy as np
    from scipy.interpolate import PchipInterpolator, RectBivariateSpline

    from common import cloth_pattern, design, mesh_io, sleeve_cut, textiles, toon, top_cloth, top_relief
    from common.top_geo import Mesh, TAU, dome, gnorm, ss, unit


    def _fabrics():
        # 靛蓝正面留出大块中间调。折返用偏紫的冷影，腕口的金线和扣座分开调光。
        make = textiles.material
        return {
            "dress": make("slv_midnight", "twill", "#3C406A", "#25294F", reflection="#929BD5"),
            "back": make("slv_selvage", "twill", "#292C50", "#191B39", rim=.21),
            "bind": make("slv_braid", "satin", "#414470", "#27294C", reflection="#A7ADD7"),
            "white": make("slv_batiste", "cotton", "#FFFBFD", "#E0D8EA", reflection="#FBF5FF"),
            "inside": make("slv_iris", "cotton", "#ECE6F3", "#C8BDD8", rim=.30),
            "band": make("cuff_grosgrain", "twill", "#42446D", "#25264B", reflection="#A8AED7"),
            "floss": make("cuff_couching", "gilt", "#EFC6A1", "#AF775B", reflection="#FFEDD1"),
            "pearl": toon.gold("cuff_peach", stops=[
                (0., "#A3654F"), (.18, "#865041"), (.43, "#D29B6E"), (.62, "#F5CEAC"),
                (.74, "#AD7057"), (.85, "#FFF6E4"), (1., "#FCDABB")]),
        }


    def _roll_uv(shell, rows, cols, closed, out):
        """把厚边从正反布的 UV 中剪开，沿翻边的四道环线摊平。"""
        uv = shell.u.reshape(-1, 4, 2)
        face, back = shell.m == 0, shell.m == 1
        uv[face] = (.01, .025) + uv[face] * (.98, .47)
        uv[back] = (.99, .515) + uv[back] * (-.98, .47)
        n = cols if closed else 2 * (cols + rows - 2)
        j, i = np.divmod(np.arange(np.count_nonzero(shell.m == 2)), n)
        # 每圈的四个面角次序与 cloth 的回折方向相同。
        u = .01 + .98 * (i[:, None] + (1., 0., 0., 1.)) / n
        v = .001 + .0022 * (j[:, None] + (0., 0., 1., 1.))
        uv[shell.m == 2] = np.stack((u, v), -1)[:, ::out]


    def _turn(mesh, points, facing, weights, *, thickness, closed=False, shades=(0, 1, 1),
              rise=0., tint=None, taper=None, panel=None, lining=None, shade=None):
        """同一张裁片产生面、里、三道圆翻边，以及逐面染色；镜像侧单独判定布面。"""
        if panel is None:
            panel = cloth_pattern.Panel(points, closed, equal_turn=True, epsilon=1.e-9)
        out = 1 if np.mean(np.sum(gnorm(points, closed) * facing, axis=-1)) > 0. else -1
        shell = top_relief.cloth(points, thickness, out, cu=closed, uv=panel.uv, up=rise, c=1, ns=lining)
        _roll_uv(shell, *points.shape[:2], closed, out)
        dyes = np.asarray(shades)[shell.m]
        if tint is not None:
            dyes[shell.m == 0] = tint.ravel()
        ts = None if taper is None else shell.rep(taper)
        dk = None if shade is None else shell.rep(shade)
        mesh.add(shell.v, shell.f, weights(shell.v) if callable(weights) else weights, shell.u, dyes, ts=ts, dk=dk)
        return shell


    class _Arm:
        """肘二分面为量尺零站，朝手为正。沿原皮的 36 条纵线量取每一处布底。"""

        def __init__(self, ctx, side, sign):
            self.side, self.sign = side, sign
            self.upper, self.lower = "upperarm." + side, "forearm." + side
            bones = {b.name: b for b in ctx.bones}
            self.elbow = np.asarray(bones[self.lower].head, float)
            upper = self.elbow - np.asarray(bones[self.upper].head, float)
            wrist = np.asarray(bones[self.lower].tail, float)
            fore = wrist - self.elbow
            self.axis = unit(unit(upper) + unit(fore))
            self.wrist = sleeve_cut.Section.straight(wrist, fore, sign)
            self.end = float(fore @ self.axis)
            self.seed = 153 if sign > 0 else 217
            names = design.value("body", "names")
            parts = {obj.name: obj for obj in ctx.objs}
            up, low = (mesh_io.positions(parts[names[p][side]].data) for p in ("upperarm", "forearm"))
            # 肩根的扇区不参与露肩袖；去掉肱骨封口点、重复的肘环和藏入掌内的两圈。
            rings = np.concatenate((up[:-1].reshape(-1, 36, 3)[22:], low.reshape(-1, 36, 3)[1:-2]))
            centre = rings.mean(axis=1)
            stations = (centre - self.elbow) @ self.axis
            self.spine = PchipInterpolator(stations, centre)
            # 腋缝的圆周两端各延四列，跨过零角时保留一阶切线。
            columns = np.arange(-4, 41)
            self.rays = [RectBivariateSpline(stations, columns * (TAU / 36.), rings[:, columns % 36, k])
                         for k in range(3)]

        def skin(self, a, s):
            angle, s = np.broadcast_arrays((a - TAU / 4) % TAU, s)
            skin = np.stack([r.ev(s, angle) for r in self.rays], axis=-1)
            return skin, unit(skin - self.spine(s))

        def weights(self, p):
            # 与 figure 的肘面共享伸、屈侧不同的工作长度；两侧不足 0.2% 的余量归回主骨。
            d = p - self.elbow
            span = .066 + .008 * np.clip(d[:, 1] / .033, -1., 1.)
            f = ss(-span, span, d @ self.axis)
            f = np.where(f <= .002, 0., np.where(f >= .998, 1., f))
            return {self.upper: 1. - f, self.lower: f}


    # 从臂前向外量角。缺口是绸结、短肩花和袖山共享的缝合标记。
    _NOTCH = .745


    def _opening(a):
        # 抬起腋前的内尖，让它收进胸侧荷叶后；外侧下挖出露肩的 V，不缩小肱骨。
        nodes = (-1.57, -1.25, -.98, -.67, -.40, -.11, .11, .32, .55, _NOTCH, 1.05,
                 1.63, 2.32, 2.92, 3.37, 3.79, 4.19, TAU - 1.57)
        runs = (-.111, -.124, -.143, -.162, -.174, -.178, -.175, -.164, -.150, -.139, -.143,
                -.155, -.175, -.180, -.170, -.149, -.129, -.111)
        return PchipInterpolator(nodes, runs)((a + 1.57) % TAU - 1.57)


    def _gather_seam(a, press=1.):
        # 同一圈束袢：袖山与下袖以相同周长相接，腋下不堆褶。
        return .0066 - .0025 * ss(.04, -.92, np.sin(a)) + press * .00048 * np.cos(14 * a + .4)


    def _bell(arm, a, t):
        """袖缘受到的拉力从两个肩尖和缺口向下散开，在肘上抽带处再次收束。"""
        root = _opening(a)
        s = root + (-.077 - root) * t
        flesh, ray = arm.skin(a, s)
        # 松量集中在抽带上方。外肩兜出圆弧，腋前布幅铺开，胸侧仅留浅褶。
        inner = ss(-.15, -.99, np.sin(a))
        fullness = PchipInterpolator((0., .10, .28, .47, .64, .74, .85, .94, 1.),
                                     (0., .083, .34, .73, .99, .93, .59, .21, 0.))(t)
        width = .033 + .006 * np.sin(a) + .0018 * np.cos(2 * a - .4) + .0017 * np.cos(a)
        # V 口的两条省缝先把布底撑起来，给搭扣一个缓坡，避免突出的袖腹盖住结心。
        yoke = np.exp(2.3 * (np.cos(a - _NOTCH) - 1.))
        ledge = .0125 * yoke * ss(.58, .03, t)
        puff = (width * fullness + ledge) * (1. - .83 * inner)
        # 收口处宽褶先走，短而浅的夹褶只落在褶脚，V 口两边的牵引线独立。
        gather = sleeve_cut.GatherDraft(arm.seed, TAU * .045)
        gather.row(gather.spaced(8, .16), (.0064, .0098), (.0058, .0095), (.21, .53), .86,
                   .025, crest=.36, end=1.)
        gather.row(gather.spaced(12, .16), (.0034, .0052), (.0024, .0043), (.66, .83), .94,
                   .016, crest=.32, end=1.)
        gather.row((-.013, .017, .036, .058, .111, .148), (.005, .010), (.0012, .0025),
                   (.32, .63), .143, .017, crest=.28, end=0.)
        cloth = gather.folds.disp(a * .045, t)
        draw = sleeve_cut.puckers(a * .045, t, [f.u for f in gather.folds.it[:8]], TAU * .045,
                                  seed=arm.seed + 1, separation=.009, pitch=.012, jitter=.20,
                                  tip=(.74, .89), stop=.974, power=1.75)
        ripples = cloth + .0022 * draw * ss(1., .958, t)
        ease = _gather_seam(a, ss(.79, 1., t)) + puff + (1. - .90 * inner) * ripples
        return flesh + ray * np.maximum(.0038, ease)[..., None], ray, s


    def _lower(arm, a, s):
        a, s = np.broadcast_arrays(a, s)
        flesh, ray = arm.skin(a, s)
        # 斜向肘窝的三道折返；最深的谷不在骨尖，布压向肘内，背侧只受一条牵拉。
        def tuck(at, width, centre, arc, strength):
            u = (s - at) / width
            pressure = np.exp((np.cos(a - centre) - 1.) / arc**2)
            return strength * pressure * (np.exp(-((u + .91) / 1.15)**2) - .72 * np.exp(-(u / .50)**2))

        pleat = tuck(-.036 + .024 * np.sin(a - .17), .010, .48, .74, .0047)
        pleat += tuck(-.012 - .018 * np.sin(a + .34), .009, -.19, .94, .0068)
        pleat += tuck(.012 + .015 * np.sin(a + .09), .008, .37, .83, .0042)
        pleat += tuck(-.022 + .027 * np.sin(a + .15), .012, 2.87, .89, .0032)
        crease = sleeve_cut.GatherDraft(arm.seed + 5, TAU * .035)
        crease.row(crease.spaced(9, .18), (.004, .008), (.002, .004), (-.052, -.020), -.061, .39,
                   crest=.38, end=-.071)
        crease.row(crease.spaced(8, .21), (.005, .009), (.002, .004), (.069, .124), arm.end - .071,
                   .20, crest=.29, end=arm.end - .058)
        pleat += crease.folds.disp(a * .035, s)
        # 束袢缝的两道抽紧线和后侧包缝，沿同一组纵线顺接到腕带。
        rise = ss(-.067, -.050, s)
        fore = .0086 - .0039 * ss(.003, .117, s)
        ease = (1. - rise) * _gather_seam(a) + rise * fore
        ease += .00075 * np.cos(3 * a + 13 * s) * ss(.006, .083, s) * ss(.16, .128, s)
        ease += .00075 * np.sin(8 * a - .1) * ss(-.076, -.070, s) * ss(-.052, -.067, s)
        ease += pleat * ss(-.070, -.061, s)
        return flesh + ray * np.maximum(.0038, ease)[..., None], ray


    def _coat(ctx, arm, mats):
        a = sleeve_cut.turns(96, arm.sign)
        t = cloth_pattern.stations((0., .019, .040, .080, .28, .58, .82, .945, .98, 1.),
                                   {3: 4, 4: 7, 5: 7, 6: 5, 7: 2})[:, None]
        bell, radial, s = _bell(arm, a, t)
        runs = cloth_pattern.stations((-.077, -.0757, -.0744, -.0732, -.070, -.0688, -.0675, -.066,
                                       -.060, -.042, -.019, .017, .046, .10, arm.end - .067, arm.end - .056),
                                      {7: 3, 8: 5, 9: 8, 10: 14, 11: 8, 12: 8, 13: 9, 14: 3})[:, None]
        sleeve, rays = _lower(arm, a, runs[1:])
        sleeve = _Cuff(arm).seat(sleeve)
        points = np.vstack((bell, sleeve))
        direction = np.vstack((radial, rays))
        station = np.vstack((s, np.broadcast_to(runs[1:], sleeve.shape[:2])))
        panel = cloth_pattern.Panel(points, True, equal_turn=True, epsilon=1.e-9)
        seam = np.abs(station + .07165)
        roll = top_cloth.Couched
        pressure = panel.hem((.0031, .00019), (roll(.0019, .0023, .00032),),
                             stitches=(42, .00013, .0037, .0017))
        pressure += top_cloth.bands(seam, (roll(.0028, .0028, .00062), roll(.0008, .0019, .00031)))
        # 袖底的法式包边绕去背部；接近抽袢时藏到褶里。
        grain = 2. * .034 * np.sin((a + 2.46 + .17 * ss(-.040, .13, station)) / 2.)
        pressure += top_cloth.cord(grain, .0058, .00061) * ss(-.068, -.046, station)
        dye = np.where(panel.cells(seam) < .00185, 1, 0)
        dye[panel.cells(panel.edge) < .0017] = 2
        taper = (.94 - .62 * ss(.012, .0, panel.edge)) * (1. - .45 * ss(.01, .001, seam))
        # 从褶谷的实际周向凹度取接触色；肘外的长弧和鼓出的亮面不涂死阴影。
        across = .5 * (np.roll(points, 3, axis=1) + np.roll(points, -3, axis=1)) - points
        valley = ss(.0001, .0048, np.sum(across * direction, axis=-1))
        shade = .28 * valley + .23 * ss(.008, .001, seam)
        fabric = Mesh()
        _turn(fabric, points, direction, arm.weights, thickness=.00114, closed=True, panel=panel,
              rise=pressure, tint=dye, taper=taper, lining=direction, shade=shade)
        fabric.out(ctx, "slv_dolman_" + arm.side, [mats["dress"], mats["back"], mats["bind"]],
                   outline=.00183, line="#19172F", fine=1, taper=True)
        # 用实裁袖山作小结的底，一起转过臂外侧。
        cols = np.argsort(a[0] % TAU)
        return top_relief.Net(bell[:, cols], radial[:, cols], a[0, cols] % TAU, -s[:, cols])


    def _shoulder_lace(ctx, arm, mats):
        # 绸结两侧是各自挺起的短扇面，中间缩成窄镶边，向内尖和腋下消失。
        a = sleeve_cut.turns(168, arm.sign)
        q = cloth_pattern.stations((0., .036, .063, .106, .18, .61, .90, 1.), {4: 6, 5: 4})[:, None]
        spread = ss(-.59, .19, np.sin(a))
        cutout = ss(.075, .44, np.abs(2. * np.sin(.5 * (a - _NOTCH))))
        wing = spread * (.34 + .66 * cutout)
        phase = 12 * a + .74 * np.sin(3 * a) + .56 * np.cos(4 * a) + .64 * q
        crest = (.5 + .5 * np.cos(phase))**.68
        length = (.006 + .025 * wing) * (.89 + .25 * crest)
        seam = _opening(a) + .005
        # 后尖止在量得的最上圈之内，避免衬边被样条边界压成重合环。
        s = seam - (1. - q) * np.minimum(length, seam - arm.spine.x[0] - .001)
        skin, ray = arm.skin(a, s)
        free = ss(.84, .0, q)
        # 短花边沿斜口滚出，前侧的扇褶向肩外打开而非紧贴皮肤。
        yoke = np.exp(2.3 * (np.cos(a - _NOTCH) - 1.))
        ease = .0025 + .011 * yoke + free * (.0014 + wing * (.0057 + .011 * crest))
        points = skin + ray * ease[..., None]
        panel = cloth_pattern.Panel(points, True, equal_turn=True, epsilon=1.e-9)
        piping = panel.hem((.0014, .0002), (top_cloth.Couched(.0019, .00145, .00023),),
                           distance=panel.length, stitches=(58, .00012, .00242, .00175))
        lace = Mesh()
        shade = .18 * (1. - crest) * wing + .12 * ss(.62, 1., q)
        _turn(lace, points, ray, arm.upper, closed=True, thickness=.00068, panel=panel, rise=piping,
              shades=(0, 1, 0), lining=ray, shade=shade, taper=.34 + .66 * free * spread)
        lace.out(ctx, "slv_peek_" + arm.side, [mats["white"], mats["inside"]], outline=.00088,
                 line="#665773", fine=1, taper=True)


    def _bow(ctx, arm, mats, seat):
        """绸带由结心向外折返，再压于结心下。两枚尾片沿实测袖面下垂。"""
        silk, clasp = Mesh(), Mesh()
        anchor = _opening(_NOTCH)
        # 沿袖轴量结耳，不能把整个绸结压到袖腹的斜坡上。
        def chart(x, y):
            a = _NOTCH + x / .063
            s = anchor + .005 + .97 * y - .0023 * (x / .019)**2
            return a, s

        along, across = np.linspace(-.020, .034, 19), np.linspace(-.025, .025, 21)
        x0, y0 = np.meshgrid(across, along)
        a0, s0 = chart(x0, y0)
        q, _ = seat.at(a0, -s0)
        skin, ray = arm.skin(a0, s0)
        h = np.sum((q.reshape(skin.shape) - skin) * ray, axis=-1)
        # 以缝合处向外撑开的布高为基准，让折耳竖起、向臂前扭转；垂尾才逐渐贴回袖山。
        fabric = RectBivariateSpline(along, across, h)
        support = fabric.ev(0., 0.) + .0064 + .145 * x0 + .16 * y0
        turn = .5 * (support - h + np.hypot(support - h, .0016))
        saddle = RectBivariateSpline(along, across, h + turn)

        def mount(x, y, lift):
            x, y, lift = np.broadcast_arrays(x, y, lift)
            p, n = arm.skin(*chart(x, y))
            return p + (saddle.ev(y, x) + lift)[..., None] * n, n

        for hand in (-1, 1):
            v = np.linspace(0., 1., 15)[:, None]
            w = np.linspace(-1., 1., 11)[None, :]
            x = hand * (.0031 + .0097 * v + .003 * np.sin(v * np.pi) + w * (.0023 + .0027 * v))
            y = .001 + v * (.0205 - hand * .002 + .004 * (np.abs(w) - .33 * w))
            lift = .0016 + .00075 * v + .00072 * np.cos(3.22 * w - 1.4 * v)
            p, n = mount(x, y, lift)
            tint = np.zeros((v.size - 1, w.size - 1), int)
            tint[2:-1, 1] = 2
            _turn(silk, p, n, arm.upper, thickness=.00066, tint=tint, lining=n)
            # 回折绸圈留出内空。绣在正面的一小片金色水滴随束心收尖。
            t = np.linspace(0., np.pi, 25)[:, None]
            out = np.sin(t) * (1. + .28 * np.cos(t)**2)
            crease = (.5 - .5 * np.cos(np.pi * w)) * (.00072 + .0011 * (1. - out))
            x = hand * (.0021 + out * (.0186 - .0022 * w**4) - .0012 * w)
            y = w * (.0038 + .0084 * out) - out * (.0034 - .001 * hand)
            lift = .0078 + np.cos(t) * (.0021 + .0029 * out) + crease
            p, n = mount(x, y, lift)
            tint = np.zeros((t.size - 1, w.size - 1), int)
            tint[3:9, 4:6] = tint[6:9, 3:7] = 2
            _turn(silk, p, n * np.cos(t)[..., None], arm.upper, thickness=.00034, tint=tint)

        # 金色交叉绊盖在束心上，两道绊按先后压叠。
        u, v = np.meshgrid(np.linspace(-1., 1., 9), np.linspace(-1., 1., 11))
        crown = .011 + .0028 * (1. - u**2) - .00074 * v**2
        x, y = .0055 * u, .0062 * v
        p, n = mount(x, y, crown)
        # 只有束心穿过四片绸根接触袖面，垂尾与回折绸圈分层，金绊扣住最外弧。
        depth = crown + saddle.ev(y, x) - fabric.ev(y, x)
        wrap = .0012 + (depth - .0004) * (1. - u**2)**2 * (1. - v**2)**2
        _turn(silk, p, n, arm.upper, thickness=wrap, lining=n)
        for hand in (-1, 1):
            x = hand * .0051 * v + .0012 * u
            y = .00625 * v - hand * .00072 * u
            z = .01439 - .0032 * v**2 + .0004 * hand + .00024 * (1. - u**2)
            p, n = mount(x, y, z)
            _turn(clasp, p, n, arm.upper, thickness=.00050, shades=(0, 0, 0))
        silk.out(ctx, "slv_love_knot_" + arm.side, [mats["bind"], mats["back"], mats["floss"]],
                 line="#15132B", outline=.00089, fine=1)
        clasp.out(ctx, "slv_cross_" + arm.side, [mats["pearl"]], line="#764438", outline=.00041, fine=0)


    class _Cuff:
        """零站取自实际腕点；上口的双拱线和下沿各自定形，金丝与扣座复用此表面。"""

        def __init__(self, arm):
            self.arm = arm
            self.chart = arm.wrist

        @staticmethod
        def edges(a):
            high = -.068 - .0105 * np.cos(a - .13)**2 - .0015 * np.sin(2. * a)
            low = -.0356 + .0013 * np.cos(a + .42)
            return high, low

        def surface(self, a, s, lift=0.):
            high, low = self.edges(a)
            f = (s - high) / (low - high)
            r = .0368 + f * .0065 + .00062 * np.cos(a * 2. + .21) - .00084 * np.sin(f * np.pi)
            normal = self.chart.radial(a)
            return self.chart.point(a, r + lift, run=s), normal

        @staticmethod
        def depth(dist, lower):
            return .00226 + .00128 * ss(.006, 0., dist) + .00064 * ss(.012, 0., lower)

        def seat(self, sleeve):
            # 斜裁的腕带有不同深浅的拱顶。每根经线走到自己的拱顶时才折入衬边。
            p = sleeve - self.chart.centre
            d = p @ self.chart.axis
            a = np.arctan2(p @ self.chart.side, p @ self.chart.front)
            high, low = self.edges(a)
            stop = np.maximum(d, high)
            lining = self.depth(stop - high, low - stop)
            under, n = self.surface(a, stop, lift=.00034 - lining)
            move = np.sum((under - sleeve) * n, axis=-1) * ss(-.021, .001, d - high)
            return sleeve + move[..., None] * n

        def band(self, ctx, mats):
            a = sleeve_cut.turns(80, self.arm.sign)[0]
            high, low = self.edges(a)
            # 金线内外各设一对支撑列；双拱起伏不同，仍保留相同的线宽与距边尺寸。
            q = (0., .0011, .0022, .0030, .00328, .00392, .00436, .00481, .00544, .00579, .0065, .008)
            s = cloth_pattern.stations([*(high + v for v in q), *(low - v for v in q[::-1])], {len(q)-1: 7})
            dist = np.minimum(s - high, low - s)
            p, n = self.surface(a, s)
            cut = cloth_pattern.Panel(p, True, equal_turn=True, epsilon=1.e-9)
            rise = cut.hem((.0025, .00031), (top_cloth.Couched(.00436, .00236, .00066),),
                           distance=dist, stitches=(38, .00019, .0064, .0022))
            gold = np.abs(cut.cells(dist) - .00436) < .00109
            thickness = self.depth(dist, low - s)
            taper = (.99 - .73 * ss(.0023, .0008, abs(dist - .00436))) * (.14 + .86 * ss(.0005, .0041, low - s))
            band = Mesh()
            _turn(band, p, n, self.arm.lower, closed=True, thickness=thickness, panel=cut,
                  rise=rise, tint=gold.astype(int) * 2, taper=taper, shade=.21 * ss(.0035, 0., dist))
            band.out(ctx, "cuff_arch_" + self.arm.side, [mats["band"], mats["back"], mats["floss"]],
                     line="#17152F", outline=.00156, fine=1, taper=True)

        def embroidery(self, ctx, mats):
            """将一对海星和分叶水花缝在拱线之间；展平图以毫米计，正背纹样留出扣座。"""
            floss = Mesh()

            def foil(a, y, lift):
                high, low = self.edges(a)
                p, n = self.surface(a, .5 * (high + low) + y, lift)
                _turn(floss, p, n, self.arm.lower, thickness=.00036, shades=(0, 0, 0), lining=n)

            def leaf(origin, x, y, dx, dy, bend, width, *, star=False):
                t, u = np.meshgrid(np.linspace(0., 1., 17 if star else 9), np.linspace(-1., 1., 5), indexing="ij")
                turn = np.sin(t * np.pi)
                spread = (1. - np.abs(2. * t - 1.))**2.5 if star else turn**.79 * (1.2 - .45 * t)
                w = (bend * turn + (.17 + width * spread) * u) / np.hypot(dx, dy)
                a = origin + (x + t * dx - dy * w) / 40.
                z = (y + t * dy + dx * w) * .001
                foil(a, z, .00028 + .00023 * (1. - u**2) * turn)

            for origin, scale in ((.10, 1.), (3.31, .79)):
                # 大小不同的四芒星不串成一条线。两组向外弯的三瓣嫩叶收住两端。
                for x, y, r in ((-11., 1.3, 7.5), (11., -.9, 6.2)):
                    height = scale * r
                    leaf(origin, x, y - height, 0., 2. * height, 0., height * .91, star=True)
                for hand in (-1, 1):
                    # 三瓣同向生长但分针落脚，避免三片金线从同一点穿出。
                    for x, y, length, rise, bow, width in (
                        (26.3, 1.4, 6.6, -5.1, -.81, 1.62), (27., 3.8, 7.2, .8, .62, 1.45),
                        (24.2, 2.3, -1.9, -6.5, 1.05, 1.32), (35.7, 4.3, 3.5, 3.5, 0., 1.02),
                    ):
                        leaf(origin, hand * x, y, hand * length, scale * rise, hand * bow, scale * width)
            floss.out(ctx, "cuff_aster_" + self.arm.side, [mats["floss"]], outline=.00040,
                      line="#875543", fine=0)

        def buttons(self, ctx, mats):
            gold = Mesh()
            # 镜背、束腰、亮圈和桃金弧顶用同一组车削截面，暗圈归扣座。
            profile = ((.84, -.21), (1., -.06), (1., .13), (.94, .26), (.85, .28),
                       (.81, .38), (.81, .55), (.68, .79), (.47, .93), (.26, .982))
            for a, levels, radius in ((1.33, (.311, .689), .00485), (-1.49, (.5,), .00325)):
                h, l = self.edges(np.asarray(a))
                for f in levels:
                    p, n = self.surface(np.asarray(a), h + f * (l - h))
                    axis = unit(n - .13 * self.chart.axis)
                    v, faces, uv = dome(p, axis, radius, .69 * radius, up=self.chart.axis, nu=24, prof=profile)
                    ms = np.zeros(len(faces), int)
                    ms[:48] = ms[-1] = 1
                    # 背盖单独摊开，避免沿周长压成一个 UV 点。
                    phase = np.arange(23, -1, -1) * (TAU / 24.)
                    uv[-24:] = (.5, .045) + (.38, .043) * np.column_stack((np.cos(phase), np.sin(phase)))
                    uv[:-24, 1] = .1 + .9 * uv[:-24, 1]
                    gold.add(v, faces, self.arm.lower, uv, ms)
            gold.out(ctx, "cuff_studs_" + self.arm.side, [mats["pearl"], mats["back"]], outline=.00063,
                     line="#67413B", fine=1)

        def lace(self, ctx, mats):
            """同一只袖口里两道独立折份：托层向内收，外层以少而大的弧褶张开。"""
            lace = Mesh()
            a = -self.arm.sign * np.linspace(0., TAU, 145)
            _, edge = self.edges(a)
            # 前臂截面随骨运动。掌侧裁短，不用手骨牵扯翻袖。
            overhang = .0054 * np.cos(a - .26) + .0011 * np.sin(2. * a)
            for under in (True, False):
                inset = .009 if under else .0034
                length = (.052 if under else .0465) + overhang
                root, n = self.surface(a, edge - inset, .00018 - self.depth(inset, inset))
                down = np.broadcast_to(self.chart.axis, root.shape)
                hem = sleeve_cut.TurnedEdge(float(length.mean()), .0016, .0043, 12, 1., heights=(.00032, .00022))

                def sweep(t):
                    # 从翻袖内壁起步，先走一小段折返再散开；托层离开外层的根缝。
                    turn = .091 * ss(0., .15, t) if under else .032 * ss(0., .093, t)
                    return t - .046 * t**3, (.26 if under else .463) * t**1.78 - turn

                p, phase = top_relief.gathers(
                    root, down, n, length, 12 if under else 8, self.arm.seed + (23 if under else 17),
                    .0061 if under else .0109, hem.rows, prof=sweep, om=(66., 86.), om0=25.,
                    spw=14 if under else 20, closed=True, jit=.16, vary=.15, lvar=.044, drop=.13,
                    skew=.075, sway=.059, nip=.00035, seat=.024, bow=1.31)
                q = hem.rows[:, None]
                # 托层细扇齿与外层宽弧错拍；压脚线沿同一条弧缝走，折谷才着冷色。
                if under:
                    scallop = .0017 * (.5 + .5 * np.cos(phase * TAU * 2))
                    p += (ss(.77, 1., q) * scallop)[..., None] * self.chart.axis
                stitch = .00016 * (.5 + .5 * np.cos(phase * TAU * 5))**2
                relief = hem.rise + np.exp(-((q - .91) / .017)**2) * stitch
                shade = .16 * (.5 - .5 * np.cos(phase * TAU)) + .15 * ss(.36, .02, q)
                taper = np.broadcast_to(ss(.096, .36, q), p.shape[:2])
                _turn(lace, p, p - self.chart.centre, self.arm.lower, thickness=.00064, closed=True,
                      shades=(1, 1, 1) if under else (0, 1, 0), rise=relief, shade=shade, taper=taper)
            lace.out(ctx, "cuff_falls_" + self.arm.side, [mats["white"], mats["inside"]],
                     outline=.00105, line="#564766", fine=1, taper=True)


def build(ctx) -> None:
    """在人台锁定两臂与肘权后、运动打底前缝制，不改变皮肤、骨架或公共色卡。"""
    if not NATIVE:
        raise RuntimeError("袖装需要原生量体上下文")
    mats = _fabrics()
    for side, sign in (("L", 1), ("R", -1)):
        arm = _Arm(ctx, side, sign)
        seat = _coat(ctx, arm, mats)
        _shoulder_lace(ctx, arm, mats)
        _bow(ctx, arm, mats, seat)
        cuff = _Cuff(arm)
        cuff.band(ctx, mats)
        cuff.embroidery(ctx, mats)
        cuff.buttons(ctx, mats)
        cuff.lace(ctx, mats)
