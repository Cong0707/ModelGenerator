"""Single-recipe production process. Bind before importing any evaluated material or geometry data."""
from __future__ import annotations

_design: dict | None = None
_unbound = object()


def bind(settings: dict) -> None:
    global _design
    if _design is not None and _design is not settings:
        raise RuntimeError("每次冷建只能绑定一套制作参数；请为下一套配方使用新进程")
    if settings.get("portrait") not in ("volumetric", "painted"):
        raise ValueError("需要声明三维或贴绘面部工艺")
    _design = settings


def bound() -> bool:
    return _design is not None


def current() -> dict:
    if _design is None:
        raise RuntimeError("加载制作模块前须先绑定参数")
    return _design


def section(domain: str) -> dict:
    return current().get("parameters",{}).get(domain,{})


def value(domain: str, key: str, default=_unbound):
    row = section(domain)
    if key in row:
        return row[key]
    if default is not _unbound:
        return default
    raise KeyError(f"制作参数缺失：{domain}.{key}")


def volumetric() -> bool:
    return current()["portrait"]=="volumetric"


def swatch(r, g, b):
    return f"#{r:02X}{g:02X}{b:02X}"


# 中性白光下的基础色卡（sRGB 字节），先亮部、后背光。角色可用同名层替换。
SKIN_SWATCHES = {
    "porcelain": (swatch(253, 239, 242), swatch(216, 177, 189)),
    "warm":      (swatch(252, 230, 217), swatch(223, 161, 144)),
    "natural":   (swatch(240, 202, 162), swatch(197, 134, 103)),
    "tan":       (swatch(199, 143, 105), swatch(143, 82, 60)),
}

CLOTH_SWATCHES = {
    "top": swatch(66, 131, 137), "top_shadow": swatch(34, 80, 98),
    "bottom": swatch(48, 67, 89), "bottom_shadow": swatch(27, 39, 61),
    "piping": swatch(180, 227, 215), "piping_shadow": swatch(111, 163, 161),
    "line": swatch(22, 41, 53), "line_light": swatch(53, 92, 103),
}
