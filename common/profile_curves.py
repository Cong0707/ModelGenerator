"""将头脸画稿的骨相差量、眼轴和笔触展开到既有制作分区。无宿主依赖。"""


def _head(art, everyday):
    art = dict(art)
    if "cheek_mm" in art:
        relief, centre, spread = art.pop("cheek_mm")
        art["cheek"] = (1.045, relief / 1000, centre / 1000,
                        spread / 1000, (1.500, 1.504))
    extension = art.pop("jaw_extension_mm", 0.) / 1000
    neck = {"to_head": (1.434, 1.520), **art.pop("neck", {})}
    return {
        "chin_lift": (.008, 1.572),
        "jaw_extension": extension,
        "terminal_fraction": .5 if everyday else 1.,
        "inline": ((.024, .018), (1.530, 1.535), (1.568, 1.564), -.05),
        "outline": .00125, "neck": neck,
        **art,
    }


def _face(art):
    art = dict(art)
    # 口部上界跟随嘴中心，睫毛上界仍在画布坐标里。
    mouth = art.pop("mouth_fade_mm", (5., 10.5))
    lash = art.pop("lash_fade_mm", (20.5, 24.5))
    return {
        "shadow_hug": .79, "fringe": (.0185, .007, .105), "ear_shade": .42,
        "ear_zone": (55., 68., -42., -26.), "forehead_zone": (-12., 14.),
        "shadow_soft": .0006,
        "planes": (
            ([(1.6, -11.6), (-.3, -17.6), (1.5, -25.4), (8.6, -19.3)], 64.),
            ([(14., -16.2), (23.2, -25.), (28.6, -19.)], 0.),
        ),
        "plane_light": .75,
        "lean_mouth": (9.6, (-64., -57., *mouth), (20., 34.)),
        "lean_nose": (-.48, (-33., -30., -23., -20.), (4., 10.)),
        "lean_lash": (-27., -19., *lash),
        **art,
    }


def _edges(stations):
    """以中线 ± 半开度恢复同站的两条边，保留百分之一毫米的画稿精度。"""
    t, centre, opening = zip(*stations, strict=True)

    def side(sign):
        return tuple(round(z + sign * span / 2, 2) for z, span in zip(centre, opening))

    return t, side(1), side(-1)


def _lids(stations):
    # 非均匀样条控制站。首尾开度为零，使两眦严合。
    # 从鼻侧到颞侧：(位置，中线高，睑裂开度，笔宽)，长度单位毫米。
    inner = ((-1., 3.70, 0., .08), (-.96, 2.345, 6.25, 1.64),
             (-.86, .85, 12.40, 3.08), (-.71, .155, 16.91, 4.22))
    arch = ((-.54, -.18, 19.94, 4.83), (-.34, -.22, 22.16, 5.37),
            (-.12, -.17, 23.42, 5.97), (.12, -.185, 23.71, 5.83),
            (.36, -.235, 23.05, 6.37))
    outer = ((.54, -.30, 21.22, 6.48), (.70, .15, 17.32, 6.98),
             (.86, .655, 10.97, 9.10), (1., 1.68, 0., 9.51))
    strokes = inner + arch + outer if stations is None else stations
    t, upper, lower = _edges(row[:3] for row in strokes)
    if (len(t) < 3 or t[0] != -1 or t[-1] != 1 or any(a >= b for a, b in zip(t, t[1:]))
            or upper[0] != lower[0] or upper[-1] != lower[-1]
            or any(a <= b for a, b in zip(upper[1:-1], lower[1:-1])) or any(s[3] <= 0 for s in strokes)):
        raise ValueError("睑缘须从 -1 到 1 递增，两眦共点，内部开度与笔宽为正")
    return dict(knots=t, upper=upper, lower=lower, brush=tuple(row[3] for row in strokes))


def _fan_mm(half, roots, tips, lengths, height, rise, width):
    """两根贝塞尔线各控一排根与梢，齿长朝离面方向量，沿睑扇开量按眼宽缩放。"""
    def sample(row, t):
        while len(row) > 1:
            row = [a + (b-a)*t for a, b in zip(row, row[1:])]
        return row[0]

    for i, length in enumerate(lengths):
        t = i / max(1, len(lengths)-1)
        u = sample(roots, t)
        yield (2*u-1, 2*half*(sample(tips, t)-u), rise, width, length, height)


def _lashes(art, half):
    # 外眦折返保留两端的细边，中段先展宽再收锋。
    art = dict(art)
    t, upper, lower = _edges(art.pop("hook_mm", (
        (0., 2.37, .04), (.10, 2.35, 1.92), (.20, 2.12, 3.66),
        (.36, 1.395, 5.93), (.50, .355, 6.65), (.61, -.81, 6.42),
        (.72, -3.005, 4.19), (.86, -5.585, 1.71), (1., -7.515, .05),
    )))
    # 下睫根部向外，跨度等差、长短交替；笔宽依次中、粗、细。
    lower_tufts = tuple((pos, .00095 + i * .00021, .00062 + (1 - i % 2) * .00023,
                         .00064 + weight * .00013)
                        for i, (pos, weight) in enumerate(((.56, 1), (.73, 2), (.865, 0))))
    if ticks := art.pop("lower_tufts_mm", None):
        lower_tufts = tuple((t0, dx/1000, dz/1000, w/1000) for t0, dx, dz, w in ticks)
    upper_tufts = tuple(art.pop("upper_tufts_mm", ((.256, 5.46, 4.14, 4.14), (.741, 8.37, 2.22, 6.48))))
    if fan := art.pop("comb_mm", None):
        upper_tufts += tuple(_fan_mm(half, **fan))
    overlap, base, slope = .00019, .00115, .00054
    return {
        "upper_overlap": (overlap, 2 * overlap), "tuft_height": .825,
        "wing": (.00866, .00318, .00128),
        "sweep_depth": (base, .00105, slope, base + slope, .00067),
        # 正反带的离面量与笔腹弧量分开控制，不移动下睑背片或改变睫束根站。
        "liner_mm": {"eyeline": (.22, .27), "lowerline": (.13, .07),
                     "outer_return": (.12, .09)},
        "lower_standoff_mm": .90, "return_standoff_mm": 1.44,
        "fan": .000055, "feather": (.00898, .00542, .000025),
        "lower_width": (.000065, overlap, .00512),
        "hook_x_mm": (5.38, 8.84), "hook_knots": t,
        "hook_lower_mm": lower, "hook_upper_mm": upper, "crease_offset": (.00254, .0006),
        "upper_tufts_mm": upper_tufts, "lower_tufts": lower_tufts,
        "crease_span": (-.91, .64), "crease_half": .00054,
        **art,
    }


def _iris(paint):
    paint = dict(paint)
    if "axis_x" not in paint:
        return paint
    centre, radius, pupil = paint.pop("axis_x")
    return {"centre": (centre, -.036), "radii": (radius, .988),
            "pupil_centre": (pupil, -.092), **paint}


def _ink(colors):
    colors = dict(colors)
    for side, knots in (("upper", (0., .18, .39, .62, .91, 1.)),
                        ("lower", (0., .30, .72, .88, 1.))):
        key = side + "_ink"
        if key in colors:
            colors[side + "_stops"] = list(zip(knots, colors.pop(key), strict=True))
    return colors


def _oral_layers(inks):
    # 口袋、牙带、舌头每层再内退 0.2 mm。其余四项是半宽、中心、半高与弧量。
    profiles = (("oral", 10., -.30, 3.20, 4.),
                ("teeth", 8.1, .82, .68, .15),
                ("tongue", 7.4, -1.30, .74, .20))
    return tuple((name, ink, width / 1000, z / 1000, half / 1000,
                  (55 + 2 * i) / 10000, arc / 1000)
                 for i, ((name, width, z, half, arc), ink) in enumerate(zip(profiles, inks, strict=True)))


def _optics(art):
    """原位尺寸。以瞳轴为支点限制眦弦斜率，保留鼻颞两侧原有的曲率比例。"""
    origin, seat, slope, tilt, bend = art["orbit"]
    across = min(slope, .00965 / (2 * art["eye_half"]))
    # 直线段与眦侧二次延伸在虹膜边缘同切线。头壳和表情位移读取同一配方。
    if isinstance(bend, (tuple, list)):
        bend = tuple(k / 3 for k in bend)
    else:
        bend /= 3
    seat += (across - slope) * art["iris_inset"]
    art["orbit"] = (origin, seat, across, tilt, bend)

    # 盘沿与角膜沿保留独立层距，余下的中心深度按原画的凹凸比拆分。
    rim, cap = .00045, .00094
    gap = art.pop("optic_gap_mm", 2.) / 1000
    bowl, dome = art["iris_depth"], art["cornea_depth"]
    if min(bowl, dome, gap - (cap - rim)) <= 0.:
        raise ValueError("虹膜与角膜需保留正的中心曲深和层距")
    scale = (gap - (cap - rim)) / (bowl + dome)
    art.update(iris_depth=bowl * scale, cornea_depth=dome * scale, iris_rim=rim, cornea_rim=cap)


def _volume(art):
    # 由入口提供与闭壳、眼睑及形态键共用的原位锚点。
    _optics(art)
    profiles = art.pop("iris_profiles", {})
    colors = _ink(art.pop("colors", {}))
    lids = _lids(art.pop("lid_stations_mm", None))
    lashes = _lashes(art.pop("lashes", {}), art["eye_half"]*1000)
    return {
        "shadow_strip": (.417, .583),
        "lid_roll_mm": 2.38, "hood_contact": (.62, .98, .18),
        "lids_mm": lids, "lashes": lashes,
        "iris_stops": (-1., -.64, -.35, -.18, -.05, .10, .24, .49, .73, 1.),
        "iris_profiles": {name: _iris(paint) for name, paint in profiles.items()},
        "cornea_opacity": .052, "refraction": .075,
        "cornea_arc": (-.28, .38, .175, .034, .29, 1.35),
        "shine": (.50, .42, .36, 4.2, .32), "colors": colors,
        "oral_rise": .00125, "oral_width": 1.32,
        "revision": "R38", **art,
    }


def expand(layers, *, everyday):
    """头部、睑缘、睫束和眼口关键帧共用同一套量体；入口仅指定设计差量。"""
    layers["head"] = _head(layers.get("head", {}), everyday)
    layers["face"] = _face(layers.get("face", {}))
    art = dict(layers["face_v8"])
    if motion := art.pop("eye_motion", None):
        layers["eyemotion_v8"] = {**motion, **layers.get("eyemotion_v8", {})}
    # The drawing and the physical lids share one world-space ruler.
    brush = layers["facedraw"]
    x, z, dy, scale = brush["placement"]
    rx, rz = brush["iris"]
    centres = dict(eye_x=x/1000, eye_z=round(z+dy/1000, 8), iris_x=rx*scale/1000, iris_z=rz*scale/1000,
                   mouth_z=round(z + (brush["mouth_y"]+brush["feature_dy"])/1000, 8))
    art = {**centres, **art}
    ink = art.pop("oral_ink", None)
    if ink:
        art["oral_layers"] = _oral_layers(ink["layers"])
        *outer, centre = ink["seam"]
        left = list(zip((0., .06, .25), outer, strict=True))
        layers["oralmotion_v8"] = {
            "seam_colors": left + [(.5, centre)] + [(1. - t, c) for t, c in reversed(left)],
            "depth_colors": list(zip((0., .40, .78, 1.), ink["depth"], strict=True)),
            "tint": ink["tint"],
            **layers.get("oralmotion_v8", {}),
        }
    layers["face_v8"] = _volume(art)
