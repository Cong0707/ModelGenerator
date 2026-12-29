"""鞋楦制版：按原足前距、胫高和鞋面环位放样，不依赖建模宿主。

一根轨道写作 (初值, (终站, [控制柄一, 控制柄二,] 终值), ...)；
柄数为 0、1、2 时分别为直线、二次、三次 Bézier。终站之后保持不变。
足垫与筒身按实际毫米位置取样，不把非等距的缝合站当作等距环号。
"""


def _rail(stations, curve, *, step=1, unit=1):
    """先按纸样刻度定尺寸，再一次换成米或比例；手柄不受刻度限制。"""
    if step <= 0 or unit <= 0 or not len(stations) or any(a >= b for a, b in zip(stations, stations[1:])):
        raise ValueError("鞋楦需要递增站位及正数刻度")
    value, *spans = curve
    start = stations[0]
    i = 0
    result = []
    for stop, *controls in spans:
        if stop <= start or not 1 <= len(controls) <= 3:
            raise ValueError("鞋楦曲线须按站位递增，每段最多两个控制柄")
        while i < len(stations) and stations[i] <= stop:
            t = (stations[i] - start) / (stop - start)
            points = [value, *controls]
            while len(points) > 1:
                points = [(1 - t) * a + t * b for a, b in zip(points, points[1:])]
            result.append(points[0])
            i += 1
        start, value = stop, controls[-1]
    result.extend([value] * (len(stations) - i))
    return tuple(round(v / step) / (unit / step) for v in result)


def _upper(pattern):
    # 0 圈为鞋底围，5 圈起滚边，10 圈接鞋口；鞋头、跟杯和收腰各有自己的曲率。
    rings = range(11)
    heights = (_rail(rings, pattern[k], step=.5, unit=1000) for k in ("rise", "heel_lift"))
    widths = (_rail(rings, pattern[k], step=.1, unit=1000)
              for k in ("front", "back", "toe_radius", "heel_radius", "waist"))
    return tuple(zip(*heights, *widths, strict=True))


def _shaft(pattern):
    z = pattern["levels"]
    return tuple(zip(z, _rail(z, pattern["lift"]),
                     _rail(z, pattern.get("outward", (0,)), step=.1),
                     _rail(z, pattern["backward"], step=.1),
                     _rail(z, pattern["width_pct"], unit=100),
                     _rail(z, pattern["depth_pct"], unit=100), strict=True))


def _bed(pattern):
    d = pattern["forward"]
    return tuple(zip(d, _rail(d, pattern["axis_x"]), _rail(d, pattern["axis_y"]),
                     _rail(d, pattern["height"], step=pattern.get("height_step", 1)),
                     _rail(d, pattern["width_pct"], unit=100),
                     _rail(d, pattern["lean_pct"], unit=100),
                     _rail(d, pattern["depth_pct"], unit=100), strict=True))


def expand(layers, *, everyday):
    """按鞋履工艺而非头脸分派；只替换这次装配的分区，不改入口字典。"""
    if everyday:
        return
    fit = layers.get("last_fit", {})
    if "insole_mm" in fit:
        fit = dict(fit)
        fit["shaft"] = _shaft(fit.pop("shin_mm"))
        fit["bed"] = _bed(fit.pop("insole_mm"))
        if "core_yz" in fit:
            # 直筒导线的横坐标由跟心决定，非直筒仍用独立三维地标。
            heel_x = fit["bed"][0][1]
            fit["core"] = tuple((heel_x, y, z) for y, z in fit.pop("core_yz"))
        layers["last_fit"] = fit

    draft = layers.get("shoes", {})
    if "vamp_mm" not in draft:
        return
    draft = dict(draft)
    axis = draft.pop("axis_mm")
    draft["axis"] = tuple(v / 1000 for v in axis)
    draft["upper_rings"] = _upper(draft.pop("vamp_mm"))
    layers["shoes"] = draft

    finish = layers.get("shoelast_v8", {})
    if "toe_spring" in finish:
        finish = dict(finish)
        # 漆光与趾盒同轴，翘尖在底围前缘达到全量。围边围绕自身中心内收。
        finish["centre"] = (axis[0] + axis[1]) / 1000
        lift, start, low, high = finish.pop("toe_spring")
        finish["toe_lift"] = (lift, start, draft["upper_rings"][0][2], low, high)
        x, y, forward = finish.pop("tuck_pct_mm")
        finish["bed_taper"] = ((100 - x) / 100, x / 100, (100 - y) / 100, forward / 1000)
        layers["shoelast_v8"] = finish
