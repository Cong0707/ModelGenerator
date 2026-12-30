"""DeepSeek · 袖山的落肩剪口、抽袢和星藤翻袖。所有纸样在未缩放的人台上量取，单位米。"""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import numpy as np
    from scipy.interpolate import PchipInterpolator, RectBivariateSpline

    from common import cloth_pattern, design, mesh_io, sleeve_cut, textiles, toon, top_cloth, top_relief
    from common.top_geo import Mesh, TAU, dome, gnorm, ss, unit


    def _fabrics():
        # 大面为深靛斜纹，纬向反光只留给折回的绸结与翻袖，不把金属反射染给绣线。
        make = textiles.material
        return {
            "dress": make("slv_midnight", "twill", "#303154", "#191D3D", reflection="#8890C7"),
            "back": make("slv_selvage", "twill", "#222444", "#13162F", rim=.21),
            "bind": make("slv_braid", "satin", "#363862", "#1C1E3D", reflection="#A7ADD7"),
            "white": make("slv_batiste", "cotton", "#FFF9FB", "#D8D0E3", reflection="#F4F0FC"),
            "inside": make("slv_iris", "cotton", "#E5DFEF", "#BFB6D4", rim=.30),
            "band": make("cuff_grosgrain", "twill", "#353559", "#212345", reflection="#A8AED7"),
            "floss": make("cuff_couching", "gilt", "#E5B88E", "#9D634C", reflection="#FFE4C8"),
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
              rise=0., tint=None, taper=None, panel=None, lining=None):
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
        mesh.add(shell.v, shell.f, weights(shell.v) if callable(weights) else weights, shell.u, dyes, ts=ts)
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


    def _opening(a):
        # 前后两尖夹一处外侧缺口安放绸结，腋底向下收成短梢，不把肩褶或胸衣卷进袖山。
        nodes = (-1.57, -1.16, -.72, -.38, -.11, .12, .46, .89, 1.07, 1.24, 1.56, 2.28,
                 2.91, 3.35, 3.72, 4.23, TAU - 1.57)
        runs = (-.103, -.108, -.121, -.145, -.169, -.178, -.167, -.143, -.132, -.139, -.150,
                -.171, -.175, -.155, -.129, -.109, -.103)
        return PchipInterpolator(nodes, runs)((a + 1.57) % TAU - 1.57)


    def _bell(arm, a, t):
        """袖缘受到的拉力从两个肩尖和缺口向下散开，在肘上抽带处再次收束。"""
        root = _opening(a)
        s = root + (-.077 - root) * t
        flesh, ray = arm.skin(a, s)
        near = ss(.04, -.92, np.sin(a))
        # 外侧约三厘米放量。内腋只保留薄的底布和少量抽褶。
        fullness = PchipInterpolator((0., .12, .29, .54, .64, .77, .89, .97, 1.),
                                     (0., .115, .42, .93, 1., .80, .37, .075, 0.))(t)
        puff = (.0236 + .0071 * np.sin(a) + .003 * np.cos(2 * a - .4)) * fullness
        gather = sleeve_cut.GatherDraft(arm.seed, TAU * .045)
        gather.row(gather.spaced(9, .15), (.0054, .0087), (.0042, .0078), (.15, .56), .876,
                   .023, crest=.33, end=1.)
        gather.row(gather.spaced(13, .19), (.0029, .0052), (.0021, .0041), (.65, .83), .94,
                   .018, crest=.38, end=1.)
        gather.row((.003, .029, .051, .102, .132, .158), (.004, .009), (.0017, .0035),
                   (.30, .70), .047, .018, crest=.29, end=0.)
        cloth = gather.folds.disp(a * .045, t)
        draw = sleeve_cut.puckers(a * .045, t, [f.u for f in gather.folds.it[:9]], TAU * .045,
                                  seed=arm.seed + 1, separation=.009, pitch=.012, jitter=.20,
                                  tip=(.74, .89), stop=.974, power=1.75)
        ease = .0066 - .0025 * near + (1. - .93 * near) * (puff + cloth + .0021 * draw * ss(1., .958, t))
        ease += .00048 * np.cos(14 * a + .4) * ss(.8, 1., t)
        return flesh + ray * np.maximum(.0038, ease)[..., None], ray, s


    def _lower(arm, a, s):
        a, s = np.broadcast_arrays(a, s)
        flesh, ray = arm.skin(a, s)
        # 斜向肘窝的三道折返；最深的谷不在骨尖，布压向肘内，背侧只受一条牵拉。
        def tuck(at, width, centre, arc, strength):
            u = (s - at) / width
            pressure = np.exp((np.cos(a - centre) - 1.) / arc**2)
            return strength * pressure * (np.exp(-((u + .91) / 1.15)**2) - .72 * np.exp(-(u / .50)**2))

        pleat = tuck(-.040 + .021 * np.sin(a - .22), .009, .48, .81, .0042)
        pleat += tuck(-.013 - .014 * np.sin(a + .38), .008, -.19, .97, .0063)
        pleat += tuck(.006 + .016 * np.sin(a + .09), .007, .48, .80, .0048)
        pleat += tuck(.028 - .012 * np.sin(a), .013, -.81, .67, .0031)
        pleat += tuck(-.022 + .027 * np.sin(a + .15), .012, 2.87, .89, .0032)
        crease = sleeve_cut.GatherDraft(arm.seed + 5, TAU * .035)
        crease.row(crease.spaced(9, .18), (.004, .008), (.002, .004), (-.052, -.020), -.061, .39,
                   crest=.38, end=-.071)
        crease.row(crease.spaced(8, .21), (.005, .009), (.002, .004), (.069, .124), arm.end - .071,
                   .20, crest=.29, end=arm.end - .058)
        pleat += crease.folds.disp(a * .035, s)
        # 束袢缝的两道抽紧线和后侧包缝，沿同一组纵线顺接到腕带。
        rise = ss(-.067, -.050, s)
        ease = .0066 + rise * (.0029 - .0027 * ss(.018, .127, s))
        ease -= (.0025 * ss(.04, -.92, np.sin(a)) - .00048 * np.cos(14 * a + .4)) * (1. - rise)
        ease += .0011 * np.cos(3 * a + 13 * s) * ss(.006, .083, s) * ss(.16, .128, s)
        ease += .00075 * np.sin(8 * a - .1) * ss(-.076, -.070, s) * ss(-.052, -.067, s)
        ease += pleat * ss(-.070, -.061, s)
        ease -= .0012 * ss(.126, arm.end - .055, s)
        return flesh + ray * np.maximum(.00365, ease)[..., None], ray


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
        pressure = panel.hem((.0043, .00028), (roll(.0023, .0027, .00049),),
                             stitches=(42, .00017, .0045, .0017))
        pressure += top_cloth.bands(seam, (roll(.0028, .0028, .00062), roll(.0008, .0019, .00031)))
        # 袖底的法式包边绕去背部；接近抽袢时藏到褶里。
        grain = 2. * .034 * np.sin((a + 2.46 + .17 * ss(-.040, .13, station)) / 2.)
        pressure += top_cloth.cord(grain, .0058, .00061) * ss(-.068, -.046, station)
        dye = np.where(panel.cells(seam) < .00185, 1, 0)
        dye[panel.cells(panel.edge) < .00285] = 2
        taper = (.94 - .44 * ss(.012, .0, panel.edge)) * (1. - .45 * ss(.01, .001, seam))
        fabric = Mesh()
        _turn(fabric, points, direction, arm.weights, thickness=.00114, closed=True, panel=panel,
              rise=pressure, tint=dye, taper=taper, lining=direction)
        fabric.out(ctx, "slv_dolman_" + arm.side, [mats["dress"], mats["back"], mats["bind"]],
                   outline=.00183, line="#19172F", fine=1, taper=True)
        # 用实裁袖山作小结的底，一起转过臂外侧。
        cols = np.argsort(a[0] % TAU)
        return top_relief.Net(bell[:, cols], radial[:, cols], a[0, cols] % TAU, -s[:, cols])


    def _shoulder_lace(ctx, arm, mats):
        a = sleeve_cut.turns(144, arm.sign)
        # 缺口背后的白衬窄而高，贴近两尖与腋窝渐短。以自身收褶量控制波节间距。
        q = cloth_pattern.stations((0., .05, .105, .16, .24, .65, .9, 1.), {4: 5, 5: 3})[:, None]
        phase = 14 * a + .60 * np.sin(4 * a) + .37 * np.cos(3 * a) + .53 * q
        wavelength = (.5 + .5 * np.cos(phase))**.71
        land = ss(-.44, .59, np.sin(a))
        length = (.0045 + land * (.0158 + .0015 * np.sin(3 * a))) * (.90 + .19 * wavelength)
        s = _opening(a) + .0043 - (1. - q) * length
        skin, ray = arm.skin(a, s)
        free = ss(.77, .0, q)
        ease = .00245 + free * (.0013 + land * (.0035 + .0077 * wavelength))
        points = skin + ray * ease[..., None]
        panel = cloth_pattern.Panel(points, True, equal_turn=True, epsilon=1.e-9)
        piping = panel.hem((.0014, .0002), (top_cloth.Couched(.0019, .00145, .00023),),
                           distance=panel.length, stitches=(58, .00012, .00242, .00175))
        lace = Mesh()
        _turn(lace, points, ray, arm.upper, closed=True, thickness=.00062, panel=panel, rise=piping,
              shades=(0, 1, 0), lining=ray)
        lace.out(ctx, "slv_peek_" + arm.side, [mats["white"], mats["inside"]], outline=.00088,
                 line="#665773", fine=1)


    def _bow(ctx, arm, mats, seat):
        """绸带由结心向外折返，再压于结心下。两枚尾片沿实测袖面下垂。"""
        silk, clasp = Mesh(), Mesh()
        centre = .838
        anchor = _opening(centre) + .0025
        # 结耳跨过 V 底，不照搬每条抽褶的凹凸；以临近的承托点拟合一张平顺的缎面鞍座。
        along, across = np.linspace(-.015, .027, 8), np.linspace(-.019, .019, 9)
        x0, y0 = np.meshgrid(across, along)
        a0 = centre + x0 / .045
        s0 = anchor + .86 * y0 - .0038 * ss(.001, .015, abs(x0))
        q, _ = seat.at(a0, -s0)
        support = q.reshape((*s0.shape, 3)) + np.minimum(0., s0 - _opening(a0))[..., None] * arm.axis
        support[:, 1:-1] = .63 * support[:, 1:-1] + .185 * (support[:, :-2] + support[:, 2:])
        saddle = [RectBivariateSpline(along, across, support[..., k]) for k in range(3)]

        def mount(x, y, lift):
            x, y, lift = np.broadcast_arrays(x, y, lift)
            p = np.stack([field.ev(y, x) for field in saddle], axis=-1)
            n = unit(p - arm.spine((p - arm.elbow) @ arm.axis))
            return p + lift[..., None] * n, n

        for hand in (-1, 1):
            v = np.linspace(0., 1., 13)[:, None]
            w = np.linspace(-1., 1., 9)[None, :]
            x = hand * (.0018 + .0087 * v + .002 * np.sin(v * np.pi) + w * (.0023 + .0021 * v))
            y = .001 + v * (.0183 - hand * .0015 + .0026 * (np.abs(w) - .55 * w))
            lift = .0013 + .0011 * v + .00073 * np.cos(3.22 * w - 1.4 * v)
            p, n = mount(x, y, lift)
            tint = np.zeros((12, 8), int)
            tint[2:11, 1] = 2
            _turn(silk, p, n, arm.upper, thickness=.00066, tint=tint, lining=n)
            # 经线在回弯处翻面。收紧根部的对褶，留出两层绸之间的真实负空间。
            t = np.linspace(0., np.pi, 21)[:, None]
            # 放平回折处的经向曲率，里侧弯曲半径仍大于布厚。
            out = np.sin(t) * (1. + .30 * np.cos(t)**2)
            crease = (.5 - .5 * np.cos(np.pi * w)) * (.0005 + .0013 * (1. - out))
            x = hand * (.0016 + out * (.0149 - .0017 * w**4) - .0013 * w)
            y = w * (.0031 + .0059 * out) - out * (.0028 - .0012 * hand)
            lift = .0048 + np.cos(t) * (.0015 + .0024 * out) + crease
            p, n = mount(x, y, lift)
            _turn(silk, p, n * np.cos(t)[..., None], arm.upper, thickness=.00046, shades=(0, 1, 1))

        # 金色交叉绊盖在束心上，两道绊按先后压叠。
        u, v = np.meshgrid(np.linspace(-1., 1., 9), np.linspace(-1., 1., 11))
        crown = .0075 + .002 * (1. - u**2) - .0006 * v**2
        p, n = mount(.0042 * u, .0052 * v, crown)
        # 厚实的束心从后面压住两条垂尾，外圈收成薄绸边。
        wrap = .0012 + (crown - .0013) * (1. - u**2)**2 * (1. - v**2)**2
        _turn(silk, p, n, arm.upper, thickness=wrap, lining=n)
        for hand in (-1, 1):
            x = hand * .0042 * v + .00086 * u
            y = .0053 * v - hand * .00061 * u
            z = .0102 - .0024 * v**2 + .00058 * hand + .00024 * (1. - u**2)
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
            high = -.0645 - .0116 * np.cos(a - .13)**2 - .0015 * np.sin(2. * a)
            low = -.0324 + .0016 * np.cos(a + .42)
            return high, low

        def surface(self, a, s, lift=0.):
            high, low = self.edges(a)
            f = (s - high) / (low - high)
            r = .0359 + f * .0049 + .00052 * np.cos(a * 2. + .21) - .00065 * np.sin(f * np.pi)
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
            q = (0., .0011, .0022, .0032, .00352, .00392, .00436, .00481, .00522, .00554, .0065, .008)
            s = cloth_pattern.stations([*(high + v for v in q), *(low - v for v in q[::-1])], {len(q)-1: 7})
            dist = np.minimum(s - high, low - s)
            p, n = self.surface(a, s)
            cut = cloth_pattern.Panel(p, True, equal_turn=True, epsilon=1.e-9)
            rise = cut.hem((.0025, .00028), (top_cloth.Couched(.00436, .00198, .00054),),
                           distance=dist, stitches=(38, .00019, .0064, .0022))
            gold = np.abs(cut.cells(dist) - .00436) < .00087
            thickness = self.depth(dist, low - s)
            band = Mesh()
            _turn(band, p, n, self.arm.lower, closed=True, thickness=thickness, panel=cut,
                  rise=rise, tint=gold.astype(int)*2, taper=(.99 - .73 * ss(.002, .0008, abs(dist - .00436))) * (.14+.86*ss(.0005,.0041,low-s)))
            band.out(ctx, "cuff_arch_" + self.arm.side, [mats["band"], mats["back"], mats["floss"]],
                     line="#17152F", outline=.00156, fine=1, taper=True)

        def embroidery(self, ctx, mats):
            """以翻袖中线为横轴，枝茎、尖叶、四角星各从窄缎线的正背两面裁出。"""
            floss = Mesh()

            def foil(a, y, lift):
                high, low = self.edges(a)
                p, n = self.surface(a, .5 * (high + low) + y, lift)
                _turn(floss, p, n, self.arm.lower, thickness=.00027, shades=(0, 0, 0), lining=n)

            def leaf(origin, x, y, dx, dy, bend, width, *, star=False):
                t, u = np.meshgrid(np.linspace(0., 1., 13 if star else 8), np.linspace(-1., 1., 5), indexing="ij")
                turn = np.sin(t * np.pi)
                spread = (1. - np.abs(2. * t - 1.))**4 if star else turn**.79 * (1.2 - .45 * t)
                w = (bend * turn + (.14 + width * spread) * u) / np.hypot(dx, dy)
                a = origin + (x + t * dx - dy * w) / 38.
                z = (y + t * dy + dx * w) * .001
                foil(a, z, .00035 + .00018 * (1. - u**2) * turn)

            for origin in (.12, 3.45):
                # 下垂的枝梢从星结引出，嫩叶按梢端方向而非全局竖直方向生长。
                x, w = np.meshgrid(np.linspace(-48., 34., 49), np.linspace(-1., 1., 3), indexing="ij")
                def stem(t):
                    return 2.15 * np.sin(t * .120 - .4) + .37 * np.cos(t * .235)
                y = stem(x) + w * (.50 + .13 * np.cos(x / 9.))
                foil(origin + x / 38., y * .001, .000245 + .000085 * (1. - w**2))
                for x, length, rise, bow, width in (
                    (-42., -4., -5., -.83, 1.18), (-40., 6., 4., .85, 1.33),
                    (-32., 4., -5., .91, 1.04), (-19., -6., 5.8, .62, 1.30),
                    (-3., -5., -4., .65, 1.13), (3., 5., 4.4, -.86, 1.11),
                    (20., 5., -5.8, -.55, 1.34), (26., 5., 3.8, .85, 1.08),
                    (30., 6., -4., .75, 1.14)):
                    leaf(origin, x, stem(x), length, rise, bow, width)
                for x, r in ((-11., 6.4), (12., 5.45)):
                    leaf(origin, x, stem(x) - r, 0., 2. * r, 0., r * .85, star=True)
            floss.out(ctx, "cuff_aster_" + self.arm.side, [mats["floss"]], outline=.00040,
                      line="#875543", fine=0)

        def buttons(self, ctx, mats):
            gold = Mesh()
            # 镜背、束腰、亮圈和桃金弧顶用同一组车削截面，暗圈归扣座。
            profile = ((.84, -.21), (1., -.06), (1., .13), (.94, .26), (.85, .28),
                       (.81, .38), (.81, .55), (.68, .79), (.47, .93), (.26, .982))
            for a, levels, radius in ((1.33, (.324, .676), .00440), (-1.49, (.5,), .00265)):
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
            # 缩口藏在腕带反面的折份中。先沿臂轴落布再向外翻，谷止于腕，峰向掌根偏移。
            a = -self.arm.sign * np.linspace(0., TAU, 145)
            _, edge = self.edges(a)
            n = self.chart.radial(a)
            root = self.chart.point(a, .03425 + .00046 * np.cos(2. * a + .21), run=edge - .0032)
            down = np.broadcast_to(self.chart.axis, root.shape)
            length = .0367 + .00155 * np.sin(a) - .0013 * np.cos(a - .55)
            hem = sleeve_cut.TurnedEdge(.037, .00155, .0037, 12, 1., heights=(.00031, .00022))

            def sweep(t):
                return t - .057 * t**3, .085 * t + .387 * t**1.76

            p, phase = top_relief.gathers(root, down, n, length, 10, self.arm.seed + 17, .0118, hem.rows,
                                         prof=sweep, om=(72., 99.), om0=29., spw=20, closed=True, jit=.19,
                                         vary=.19, lvar=.064, drop=.19, skew=.09, sway=.08, nip=.00055,
                                         seat=.10, bow=1.15)
            lace = Mesh()
            # 同一折的里外共享相位，压脚线只作用在临近翻边的一列。
            stitch = .00016 * (.5 + .5 * np.cos(phase * TAU * 5))**2
            relief = hem.rise + np.exp(-((hem.rows[:, None] - .900) / .017)**2) * stitch
            _turn(lace, p, p - self.chart.centre, self.arm.lower, thickness=.00063, closed=True,
                  shades=(0, 1, 0), rise=relief,
                  taper=np.broadcast_to(ss(.09,.36,hem.rows[:,None]),p.shape[:2]))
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
