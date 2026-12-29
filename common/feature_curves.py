"""面绘配方：把角色入口提供的颜料、量体和手绘锚点展开为连续笔迹。"""


def _wash(stations, pigments, opacity=None):
    """画师给颜料，笔刷给各色在笔迹上的位置和通透度。"""
    if opacity is None:
        return list(zip(stations, pigments, strict=True))
    return list(zip(stations, pigments, opacity, strict=True))


def _brows(brush):
    """眉峰、压眉、笔宽和着色可分别替换；显式控制站不再套一遍默认笔形。"""
    brush.setdefault("arch", [(-18.8, 18.35), (-13.8, 19.85), (-8., 21.1), (-1.5, 21.95),
                              (5., 22.2), (11.6, 21.45), (18.9, 19.)])
    brush.setdefault("pressed", [(-18., 9.1), (-13., 10.7), (-8., 12.9), (-1.5, 15.5),
                                 (5., 17.8), (12., 19.3), (19., 19.9)])
    if len(brush["arch"]) != len(brush["pressed"]):
        raise ValueError("眉弓与压眉笔形应有相同数量的控制站")
    brush.setdefault("widths", [(0., 0.), (.12, .78), (.30, 1.84), (.51, 2.16), (.78, .96), (1., 0.)])
    if isinstance(brush["shadow"], str):
        brush["shadow"] = (1., brush["shadow"], .15, .48)
    if "gradient" in brush and isinstance(brush["gradient"][0], str):
        brush["gradient"] = _wash((0., .27, .63, 1.), brush["gradient"], (.46, .84, .92, .54))


def _nose(brush):
    """鼻底、转折面和高光允许给颜色或完整笔触。"""
    brush.setdefault("mirror", False)
    brush.setdefault("facet", [(-.54, 2.82), (.82, 3.5), (.46, 2.13)])
    if isinstance(brush["base"], str):
        brush["base"] = (.65, 6.4, 3.55, 2.18, brush["base"], .19, 1.45)
    if "shadow_ink" in brush:
        brush.setdefault("shadow", [(-.83, 4.8), (1.31, 4.95), (.22, 3.2)])
    lights = brush.get("lights")
    if lights and isinstance(lights[0], str):
        brush["lights"] = [(.18, 10.12, 3.55, 3.72, lights[0], .78, .89),
                           (.18, 10.45, 2.32, 2.16, lights[1], 1.24, .25)]


def _cheeks(brush):
    """色带、淡妆笔触或等距排线均作用于同一片双颊。"""
    if "colors" in brush:
        brush["stops"] = _wash((0, .32, .66, .86, 1), brush.pop("colors"), brush.pop("opacity"))
        for key, value in dict(centre=(39.8, -24.1), radius=36.2, aspect=.57, power=1.,
                               transform=(.91, 7.25), swell=(3.4, -3.2, 3., .12), squint=2.).items():
            brush.setdefault(key, value)
    if isinstance(brush.get("bridge"), str):
        brush["bridge"] = (0, -21.8, 52., 7.6, brush["bridge"])
    if isinstance(brush["hatch"], str):
        brush["hatch"] = (.60, .40, .52, brush["hatch"], .40, .12)
    if "hatching" in brush:
        count, step = brush.pop("hatching")
        brush["marks"] = [((i - (count - 1) / 2) * step, 0.) for i in range(count)]
    brush.setdefault("marks", [(-7.1, 1.7), (-3.8, 2.45), (-.7, 2.8), (2.9, 2.28), (6.9, 1.5)])


def _brushes(paint):
    # 各笔触独立展开，既可以只给颜色，也能替换其中一笔的完整形状。
    style = {k: dict(v) if isinstance(v, dict) else v for k, v in paint.items()}
    _brows(style["brow"])
    _nose(style["nose"])
    _cheeks(style["blush"])
    if isinstance(style["forehead"][0], str):
        style["forehead"] = _wash((0, .45, 1), style["forehead"], (.62, .40, 0))
    if "lid_light" in style:
        style["lid_light"].setdefault("arc", (19.5, 1.45, 1.05, 12.4, 14.2))
    sun = style["sun"]
    if isinstance(sun["halo"][0], str):
        sun["halo"] = _wash((0, .35, 1), sun["halo"])
    return style


def expand(layers, *, everyday):
    """只展开皮肤与妆容；眼睑、睫束、虹膜和口腔的唯一数据在三维层。"""
    source = layers.get("facedraw")
    if source:
        layers["facedraw"] = {"FULL": (-90., -95., 90., 85.), **source, "style": _brushes(source["style"])}
