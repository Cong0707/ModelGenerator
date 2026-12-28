"""V6 服装绘制器：离线的 2K/4K 原创织物/工艺贴图合成（paint_v6 的贴图端）。

设计边界
--------
- 默认输出目录 cache/textile/tex/（可由 paint_v6.install(out_dir=...) 改到局部目录）；不读外部图片，不联网，
  只用 Blender 5.3.1 自带 numpy 与独立运行目录 里的 Pillow/scipy，及 common.stitch 画笔。
- 分辨率：主布料/蕾丝/鞋带/里布/厚底/腿环统一 2K；hero 两件（gm_top_midnight / GemSk_Midnight）默认 4K。
- 输入是各衣物模块已有的材质色系（TOON 节点 Base/Shade 的 sRGB 十六进制）与主 UV 语义：
  u = 横向/环向 0..1，v = 沿布长 0..1。上装 v 由下摆->领口，钟袖 v 由肩->袖口，裙 v 由腰->下摆，
  袜套/鞋面按 v6-shoes 约定。画布恒为方图（UV 1:1），所以 u 方向的重复花纹自带闭合周期。
- 每一件材质输出：lit 颜色图（RGB + 长绞绳的金属 alpha 掩码）、shade 颜色图（同族暗部）、需要浮雕的画法
  再输出 16bit 高度图。颜色与对比先在 sRGB 中按输入 base 校准（布料像素均值，白布留 3.5% 高光余量），
  避免整体压暗或过曝。

工艺（自上而下的上游 top_paint/top_tex/top_relief/stitch 同级语言）
------------------------------------------------------------
- 细斜纹：2/2 斜纹的经纬双频 + 纱节 + 云斑；丝缎/羊毛/针织/皮革各有不同基布。
- 星空提花：以像素空间盖章的八芒星/四芒星 + 菱形纱网，同色系双色纬浮花（rim 亮边、凹处淡紫阴影），
  暗缎上再撒少量金/银亮丝小星。星芒/菱片/珠点一律是“不透明亮丝”（alpha=1）——它们若写金属掩码，
  costume_fx.relief 的相机空间金属法线 ramp 会把平视小星压成深棕/黑点；只有长绞绳(alpha<1)走金属浮雕。
- 金线滚边/缝迹：香槟金 couched cord（绞股浮雕）+ 两行短针 + 珠点，全部由 stitch.Sheet 的
  twist/sew/knot 画笔在约 0.24 m 的“布面米制”上完成；针脚带针孔压痕、拉皱与浮雕。
- 蕾丝镂空花边：荷叶裙下摆的扇形花边带——同色绣线网眼、淡紫灰阴影的镂空孔、珍珠钉线与银白小星；
  袜口 24 罗纹、袜身 V 形针织线圈、皮革细粒与涂蜡高光、鞋带缎面斜纹、厚底虹彩柱纹。
- 白布用更浅的 PEARL_LIGHT/SILVER 线色；避免暖灰褐暗边在象牙/荷叶布上读成褐色污点。
- 缓存键 = 配方 JSON + TEX_VERSION + stitch.py 字节；改画法时递增该族的 STYLE_REV（写进 Recipe.extra），
  只让该族旧缓存失效，其余族继续命中。
- 柔和褶皱 AO：每类布料有各自的垂坠/聚褶/张力场，写入 Sheet.tone/light（同 top_tex.Fold/Gleam 语言）。

数值依据
--------
- CANVAS = 0.24 “UV 米”：把 0..1 的 UV 视为约 24 cm 见方的布面，2K 时 1 px ≈ 0.117 mm、
  4K 时 ≈ 0.059 mm；针脚/绞绳宽度 0.5–2.4 mm，与上游 top_paint 的缝线尺度一致。
- 斜纹密度 nu≈96–130 条/UV、针织 72 纵行×96 横列、袜口 24 罗纹直接对齐 gemini_shoes 的 cos(24a) 压褶。
- 褶皱场：3–6 个不可公度频率的波叠加（k_u 3..11，k_v 0.3..2.2，幅值 1/k），避免机械重复。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Final, Literal

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from common import stitch
from common.stitch import BEAD, GOLD, GOLDW, WHITE, Thread
from common.paths import ROOT

TAU: Final[float] = 2.0 * math.pi
# 1 UV 视为约 24 cm 的布面（见模块 docstring 的依据）；所有缝线宽度都用这个米制换算。
CANVAS: Final[float] = 0.24
PAINT_ROOT: Final[Path] = Path(ROOT) / "textile"
TEX_DIR: Final[Path] = PAINT_ROOT / "tex"

# 三色香槟金线 / 银紫浮花线 / 珍珠线（dark, body, light），与 stitch 的 Thread 约定一致。
CHAMPAGNE: Final[Thread] = ("#7B573F", "#D8AA79", "#FFF1D8")
GOLD_SOFT: Final[Thread] = ("#8A6048", "#E1B58C", "#FFEFD6")
SILVER: Final[Thread] = ("#716E92", "#BDB7E8", "#F6F2FF")
PEARL: Final[Thread] = ("#A8949A", "#E9DDE6", "#FFFDFE")
# 白布上的钉珠/绣星：用淡紫灰的阴影而不是暖灰褐，避免象牙布上出现像褐色污点的“金点”。
PEARL_LIGHT: Final[Thread] = ("#D6C9DF", "#F7F0F8", "#FFFFFF")

class RecipeError(ValueError):
    """绘制配方缺失/非法。"""


def rgb(h: str) -> np.ndarray:
    h = h.strip().lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def tohex(c: Any) -> str:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return "#" + "".join(f"{int(round(float(v) * 255.0)):02X}" for v in c[:3])


def mix_hex(a: str, b: str, t: float) -> str:
    return tohex(rgb(a) * (1.0 - t) + rgb(b) * t)


def scale_hex(a: str, k: float) -> str:
    return tohex(rgb(a) * k)


def hex_luma(h: str) -> float:
    c = rgb(h)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def _smooth(a: float, b: float, x: Any) -> Any:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _pixel_noise(rng: np.random.Generator, h: int, w: int, sigma: float) -> np.ndarray:
    """零均值、单位方差的平滑噪声（sigma 像素）的 float32 数组。"""
    q = rng.standard_normal((h, w), dtype=np.float32)
    if sigma > 0.05:
        q = gaussian_filter(q, sigma, mode=("reflect", "wrap"))
    q -= q.mean()
    sd = float(q.std())
    return (q / max(sd, 1e-6)).astype(np.float32)


# ---------------------------------------------------------------------------------------- 配方
@dataclass(frozen=True, slots=True)
class Recipe:
    """一件主材质布面的绘制配方。base/shade/highlight/ink 全部是 sRGB 十六进制。"""

    name: str                       # 主材质名（保持原样）
    style: str                      # 画法族
    part: str                       # top / sleeve / skirt / shoe / sock / band / platform / other
    base: str
    shade: str
    size: int = 2048
    seed: int = 0
    relief: bool = False
    dip: tuple[str, str, str, str] | None = None
    source: str = "toon"            # toon = 读自现有 TOON Base/Shade；table = 名字表回退
    extra: tuple[tuple[str, Any], ...] = ()

    def param(self, key: str, default: Any = None) -> Any:
        for k, v in self.extra:
            if k == key:
                return v
        return default

    @property
    def highlight(self) -> str:
        return mix_hex(self.base, "#FFFFFF", 0.58 if hex_luma(self.base) < 0.55 else 0.72)

    @property
    def ink(self) -> str:
        return mix_hex(self.shade, "#130E2B", 0.32)


# 名字表：TOON 节点 Base/Shade 已链接（渐变/虹彩）或材质缺席时的回退色。全部取自 V5 源文件的输入色。
KNOWN: Final[dict[str, tuple[str, str]]] = {
    "gm_top_midnight": ("#333069", "#201C49"), "gm_top_ink": ("#393265", "#241D43"),
    "gm_top_ivory": ("#FFF8F2", "#D6C6E4"), "gm_top_orchid": ("#A465DA", "#603C97"),
    "gm_top_sky": ("#99B5FC", "#7468BE"), "gm_sleeve_midnight": ("#3C3C84", "#292653"),
    "gm_sleeve_ivory": ("#FFF9F4", "#E2D5ED"), "gm_sleeve_lilac": ("#CFADEB", "#9576BA"),
    "gm_sleeve_iris": ("#9967D8", "#6640A5"), "gm_sleeve_periwinkle": ("#96C5FF", "#666EBF"),
    "gm_sleeve_ink": ("#423D80", "#2E285C"),
    "gm_ribbon_indigo": ("#4C4B99", "#29285E"), "gm_ribbon_violet": ("#A56BE0", "#65429B"),
    "gemsk_moonmilk": ("#FFF9F6", "#E5D9ED"), "gemsk_wisteria": ("#FBF1FC", "#D9C8E7"),
    "gemsk_underfold": ("#D4C6E2", "#9689B8"), "gemsk_midnight": ("#3C3C84", "#2A265B"),
    "gemsk_binding": ("#423D80", "#29224F"), "gemsk_periwinkle": ("#899FF6", "#5257AA"),
    "gem_shoe_sock": ("#FBF3F2", "#CDBEDF"), "gem_shoe_sock_trim": ("#F7EFF7", "#C6B8DB"),
    "gem_shoe_lining": ("#CFC1E8", "#9683BA"), "gem_shoe_upper": ("#2E2863", "#151035"),
    "gem_shoe_strap": ("#8058DE", "#3B2679"), "gem_shoe_platform_pink": ("#F1AEE5", "#A265B4"),
    "gem_shoe_platform": ("#A7A2FF", "#5C58B5"), "gem_shoe_bow": ("#342C76", "#18133E"),
    "gem_thigh_band": ("#24183B", "#0D081C"), "gem_shoe_sole": ("#584A8E", "#2D285A"),
}
# 渐变材质（V5 gemini_skirt._palette().dip）的四个色标，对应 UV v = 0, .46, .77, 1。
DIPS: Final[dict[str, tuple[str, str, str, str]]] = {
    "gemsk_lunarsilk": ("#423D80", "#575DA8", "#8189DC", "#A19BDE"),
    "gemsk_orchid": ("#423D80", "#594597", "#9861D5", "#D089EF"),
    "gemsk_twilight": ("#3C3C84", "#49478A", "#47448B", "#747AC9"),
}
# V6 gemini_shoes._opal 的八段色标（虹彩厚底侧壁）。若材质节点仍带自定义图，名字表回退即为该色系。
OPAL_STOPS: Final[tuple[str, ...]] = ("#776FE0", "#9B8AF0", "#C4B8FF", "#F5BFF4", "#FFE7FA", "#BDEAFF", "#8ED7FB", "#8A9CF4")

# 绝不允许被本绘制器接管的名字（纯金属、宝石、珠宝、皮革缝线、v6-shoes 私有材质等由各自模块负责）。
# 对 gm_top_/gm_sleeve_/GemSk_ 按完整下划线词元判定（避免 periwinkle 误命中 ink、platform_pink 误命中 pin）；
# 对 gem_shoe_* 用明确的珠宝/缝线片段排除；v6-shoes 2026-12-27 最终接口确认其私有材质为
# gem_thigh_band、gem_shoe_bow、gem_shoe_stitch、gem_shoe_gold_bright/deep、gem_shoe_gloss、gem_thigh_lace_net/tulle，
# 这些一律不接管（保留 v6-shoes 自己的 toon/silk/纹样），本绘制器只覆盖其公开主布料/鞋面/带/厚底。
JEWEL_TOKENS: Final[frozenset[str]] = frozenset({
    "gem", "gems", "gold", "champagne", "facet", "solid", "jewel", "cut", "pin", "pins", "brooch",
    "eyelets", "bail", "crystal", "button", "buttons", "star", "stars", "stone", "stones", "metal",
})


def _skip_name(name: str) -> bool:
    k = name.lower()
    if k.startswith(("gm_upper_pin", "gm_wrist_star")):
        return True
    if k.startswith("gem_thigh_"):
        # gem_thigh_band / gem_thigh_lace_net / gem_thigh_lace_tulle 均为 v6-shoes 私有材质。
        return True
    if k.startswith(("gm_top_", "gm_sleeve_", "gemsk_", "gm_ribbon_")):
        toks = k.replace("-", "_").split("_")
        return any(t in JEWEL_TOKENS for t in toks)
    if k.startswith("gem_shoe_"):
        rest = k[len("gem_shoe_"):]
        if rest in ("sole", "gold", "bow"):
            return True
        return any(t in rest for t in ("gold", "gem", "gloss", "stitch", "lace"))
    return True


def _hsv(h: str) -> tuple[float, float, float]:
    c = rgb(h)
    r, g, b = (float(v) for v in c)
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d < 1e-6:
        hue = 0.0
    elif mx == r:
        hue = ((g - b) / d) % 6.0
    elif mx == g:
        hue = (b - r) / d + 2.0
    else:
        hue = (r - g) / d + 4.0
    return hue / 6.0, (d / mx if mx > 1e-6 else 0.0), mx


def infer_style(name: str, base: str, shade: str, part: str) -> str:
    """名字/颜色 -> 画法族。V6 新增名只要沿用 gm_top_/gm_sleeve_/GemSk_ 前缀也能自动归类。"""
    k = name.lower()
    if k.startswith("gem_shoe_"):
        return {
            "gem_shoe_sock": "knit", "gem_shoe_sock_trim": "cuff", "gem_shoe_lining": "lining_light",
            "gem_shoe_upper": "leather", "gem_shoe_strap": "strap", "gem_shoe_platform": "opal",
            "gem_shoe_platform_pink": "welt", "gem_shoe_bow": "satin_plain", "gem_shoe_sole": "skip",
        }.get(k, "skip")
    if k.startswith("gem_thigh_"):
        return "satin_plain"
    suffix = k.split("_", 2)[-1] if k.startswith(("gm_top_", "gm_sleeve_")) else (k[len("gm_ribbon_"):] if k.startswith("gm_ribbon_") else k.split("_", 1)[-1])
    suf = suffix.lower()
    if "twilight" in suf:
        return "night_gradient"
    if "lunarsilk" in suf:
        return "night_gradient"
    if suf == "orchid" and k.startswith("gemsk_"):
        return "orchid_gradient"
    if any(t in suf for t in ("underfold", "under_", "drawer")):
        return "lilac_lining"
    if (suf == "ink" or "lining" in suf) and part in ("top", "sleeve"):
        return "lining_dark"
    if any(t in suf for t in ("lace", "frill", "flounce")):
        return "flounce_under" if ("wisteria" in suf or "under" in suf) else "flounce"
    if any(t in suf for t in ("moonmilk", "wisteria")):
        return "flounce_under" if "wisteria" in suf else "flounce"
    if any(t in suf for t in ("orchid", "iris", "purple")):
        return "orchid"
    if any(t in suf for t in ("lilac",)):
        return "lilac"
    if any(t in suf for t in ("sky", "periwinkle", "blue")):
        return "sky"
    if any(t in suf for t in ("ivory", "white", "pearl", "blouse", "sock", "cream", "organza")):
        return "ivory"
    if any(t in suf for t in ("midnight", "navy", "binding", "night", "dark", "indigo")):
        return "midnight"
    # 颜色兜底（给 lead 重做后的新增 gm_top_*/gm_sleeve_* 名）
    hue, sat, val = _hsv(base)
    if val < 0.34:
        return "midnight"
    if sat < 0.24:
        return "ivory"
    if 0.66 <= hue <= 0.86:
        return "orchid" if sat >= 0.42 else "lilac"
    if 0.50 <= hue < 0.66:
        return "sky"
    if 0.86 < hue <= 0.98:
        return "orchid"
    return "ivory"


# 默认分辨率档：主视觉布料 2K；次要/小件 1K；hero 由 extra=("hero", True) 提到 4K（实际由 paint_v6 决定）。
MAIN_STYLES: Final[frozenset[str]] = frozenset({
    "midnight", "ivory", "orchid", "sky", "flounce", "flounce_under", "night_gradient", "orchid_gradient",
    "knit", "cuff", "leather", "strap",
})
DEFAULT_SIZES: Final[dict[str, int]] = {
    "midnight": 2048, "ivory": 2048, "orchid": 2048, "sky": 2048, "flounce": 2048, "flounce_under": 2048,
    "night_gradient": 2048, "orchid_gradient": 2048, "knit": 2048, "cuff": 2048, "leather": 2048,
    "strap": 2048, "satin_plain": 2048, "lilac": 2048, "lilac_lining": 2048, "lining_dark": 2048,
    "lining_light": 2048, "opal": 2048, "welt": 2048,
}
# 画法修订号：只在某画法族的贴图内容改变时递增；写进 Recipe.extra → 只有该族旧缓存失效，其余族继续命中。
STYLE_REV: Final[dict[str, int]] = {
    "leather": 1, "knit": 1, "cuff": 1, "flounce": 1, "flounce_under": 1, "ivory": 1, "sky": 1,
}


def recipe_for(name: str, colors: dict[str, tuple[str, str]], *, size: int | None = None, hero: bool = False) -> Recipe | None:
    """按主材质名生成配方；None = 不接管（金属/珠宝/未知）。colors 是运行时从 TOON 节点读到的 (base, shade)。"""
    if _skip_name(name):
        return None
    k = name.lower()
    if not k.startswith(("gm_top_", "gm_sleeve_", "gemsk_", "gem_shoe_", "gem_thigh_", "gm_ribbon_")):
        return None
    if k.startswith("gm_top_"):
        part = "top"
    elif k.startswith("gm_sleeve_"):
        part = "sleeve"
    elif k.startswith("gemsk_"):
        part = "skirt"
    elif k.startswith("gem_shoe_"):
        part = "platform" if "platform" in k else ("sock" if "sock" in k or "lining" in k else ("band" if "strap" in k else "shoe"))
    elif k.startswith("gem_thigh_"):
        part = "band"
    elif k.startswith("gm_ribbon_"):
        part = "ribbon"
    else:
        part = "other"
    dip = DIPS.get(k)
    colors = {str(key).lower(): val for key, val in colors.items()}
    if dip is not None:
        # 渐变材质的 TOON 输入是节点链，不含静态色；用 dip 的中间两色作为基准。
        colors.setdefault(k, (dip[1], dip[2]))
    base, shade = colors.get(k, KNOWN.get(k, ("", "")))
    if not base:
        return None
    style = infer_style(name, base, shade, part)
    if style == "skip":
        return None
    extra: list[tuple[str, Any]] = []
    if k == "gm_sleeve_ivory":
        extra.append(("hem_lace", True))
    if k == "gem_shoe_sock_trim":
        extra.append(("cuff_ribs", 24))
    if k == "gem_shoe_platform":
        extra.append(("opal", True))
    auto = k not in KNOWN and dip is None
    if auto:
        extra.append(("auto", True))
    if STYLE_REV.get(style, 0):
        extra.append(("rev", STYLE_REV[style]))
    if size is None:
        size = 4096 if hero else DEFAULT_SIZES.get(style, 2048)
    seed = int(hashlib.md5(f"pv6|{k}".encode()).hexdigest()[:8], 16) % 100000
    return Recipe(name=name, style=style, part=part, base=base, shade=shade, size=int(size), seed=seed,
                  relief=False, dip=dip, source="toon" if k in colors else "table", extra=tuple(extra))


# ---------------------------------------------------------------------------------------- 画布与针线
class Canvas:
    """一块 wrap 的画布：uv 在像素中心取值，米制 y 朝上（v=1 在贴图顶部，Blender 图像行序）。"""

    def __init__(self, w: int, h: int, seed: int = 1, wrap: bool = True, canvas: float = CANVAS) -> None:
        self.w: int = int(w)
        self.h: int = int(h)
        self.canvas: float = float(canvas)
        self.wrap: bool = bool(wrap)
        self.dx: float = self.canvas / self.w
        self.dy: float = self.canvas / self.h
        ys = -(np.arange(self.h, dtype=np.float64) + 0.5) / self.h * self.canvas
        self.s: stitch.Sheet = stitch.Sheet(self.w, self.h, 0.0, self.dx, ys, wrap=self.wrap, seed=seed)
        self.seed: int = seed
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.u1: np.ndarray = ((np.arange(self.w, dtype=np.float32) + 0.5) / self.w).reshape(1, -1)
        self.v1: np.ndarray = (1.0 - (np.arange(self.h, dtype=np.float32) + 0.5) / self.h).reshape(-1, 1)

    # --- 坐标（米制，x 右 +，y 上 +）
    def X(self, u: Any) -> np.ndarray:
        return np.asarray(u, dtype=np.float64) * self.canvas

    def Y(self, v: Any) -> np.ndarray:
        return (np.asarray(v, dtype=np.float64) - 1.0) * self.canvas

    def hline(self, v: float, u0: float = 0.0, u1: float = 1.0, waves: float = 0.0, count: float = 1.0, phase: float = 0.0, n: int = 2) -> np.ndarray:
        """水平线（沿 u），可选正弦游丝 waves~0.01（UV 幅度）count 个周期。"""
        uu = np.linspace(u0, u1, max(2, n))
        vv = v + waves * np.sin(TAU * (count * uu) + phase)
        return np.stack([uu * self.canvas, (vv - 1.0) * self.canvas], axis=1)

    def vline(self, u: float, v0: float = 0.0, v1: float = 1.0, waves: float = 0.0, count: float = 1.0, phase: float = 0.0, n: int = 2) -> np.ndarray:
        vv = np.linspace(v0, v1, max(2, n))
        uu = u + waves * np.sin(TAU * (count * vv) + phase)
        return np.stack([uu * self.canvas, (vv - 1.0) * self.canvas], axis=1)

    # --- 针线（全部走 stitch.Sheet 的 twist/stitches 画笔）
    def sew_h(self, v: float, col: str = "#F3D8AF", on: float = 0.0023, off: float = 0.00105, w: float = 0.00058,
              u0: float = 0.0, u1: float = 1.0, waves: float = 0.0, count: float = 1.0, phase: float = 0.0) -> None:
        n = 160 if waves > 0 else 0
        self.s.sew(self.hline(v, u0, u1, waves, count, phase, 2 if n == 0 else n), col=col, on=on, off=off, w=w,
                    n=0 if waves > 0 else 2, pull=0.05, cross=0.07)

    def sew_v(self, u: float, col: str = "#F3D8AF", on: float = 0.0023, off: float = 0.00105, w: float = 0.00058,
              v0: float = 0.0, v1: float = 1.0, waves: float = 0.0, count: float = 1.0, phase: float = 0.0) -> None:
        n = 160 if waves > 0 else 0
        self.s.sew(self.vline(u, v0, v1, waves, count, phase, 2 if n == 0 else n), col=col, on=on, off=off, w=w,
                    n=120 if waves > 0 else 2, pull=0.05, cross=0.07)

    def cord_h(self, v: float, w: float = 0.0022, pal: Thread = CHAMPAGNE, u0: float = 0.0, u1: float = 1.0,
               waves: float = 0.0, count: float = 1.0, phase: float = 0.0) -> None:
        n = 180 if waves > 0 else 0
        self.s.cord(self.hline(v, u0, u1, waves, count, phase, 2 if n == 0 else n), w=w, pal=pal, n=0 if waves > 0 else 2,
                     metal=1.0, pitch=w * 1.25)

    def cord_v(self, u: float, w: float = 0.0022, pal: Thread = CHAMPAGNE, v0: float = 0.0, v1: float = 1.0,
               waves: float = 0.0, count: float = 1.0, phase: float = 0.0) -> None:
        n = 180 if waves > 0 else 0
        self.s.cord(self.vline(u, v0, v1, waves, count, phase, 2 if n == 0 else n), w=w, pal=pal, n=140 if waves > 0 else 2,
                     metal=1.0, pitch=w * 1.25)

    def bead_h(self, v: float, step: float, r: float = 0.0019, pal: Thread = BEAD, metal: float = 1.0,
               phase: float = 0.0, waves: float = 0.0, count: float = 1.0) -> None:
        count_ = max(1, int(round(1.0 / step)))
        for i in range(count_):
            uu = ((i + 0.5 + phase) / count_) % 1.0
            vv = v + waves * float(np.sin(TAU * (count * uu)))
            self.s.knot(uu * self.canvas, (vv - 1.0) * self.canvas, r, pal=pal, metal=0.0)

    def bead_v(self, u: float, step: float, r: float = 0.0019, pal: Thread = BEAD, metal: float = 1.0, phase: float = 0.0) -> None:
        count_ = max(1, int(round(1.0 / step)))
        for i in range(count_):
            vv = (i + 0.5 + phase) / count_
            self.s.knot(u * self.canvas, (vv - 1.0) * self.canvas, r, pal=pal, metal=0.0)

    # --- 星芒/菱形金属线（直接在像素窗口里盖章，走 Sheet.put 的金属 alpha 与浮雕高度）
    def _pix_window(self, u: float, v: float, reach_m: float) -> tuple[slice, slice] | None:
        cx = float(np.mod(u, 1.0)) * self.w
        cy = (1.0 - float(v)) * self.h
        rx = int(math.ceil(reach_m / self.dx)) + 2
        ry = int(math.ceil(reach_m / self.dy)) + 2
        c0, c1 = max(0, int(math.floor(cx - rx))), min(self.w, int(math.ceil(cx + rx)) + 1)
        r0, r1 = max(0, int(math.floor(cy - ry))), min(self.h, int(math.ceil(cy + ry)) + 1)
        if c1 <= c0 or r1 <= r0:
            return None
        return slice(r0, r1), slice(c0, c1)

    def _local(self, win: tuple[slice, slice], u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        r0, c0 = win[0].start or 0, win[1].start or 0
        hh = win[0].stop - r0  # type: ignore[operator]
        ww = win[1].stop - c0  # type: ignore[operator]
        xs = (((np.arange(c0, c0 + ww) + 0.5) / self.w - float(u)) * self.canvas).astype(np.float32)[None, :]
        ys = (((1.0 - (np.arange(r0, r0 + hh) + 0.5) / self.h) - float(v)) * self.canvas).astype(np.float32)[:, None]
        return np.broadcast_to(xs, (hh, ww)), np.broadcast_to(ys, (hh, ww))

    @staticmethod
    def _rot(x: np.ndarray, y: np.ndarray, ang: float) -> tuple[np.ndarray, np.ndarray]:
        c, s = math.cos(ang), math.sin(ang)
        return x * c + y * s, -x * s + y * c

    @staticmethod
    def _astroid(x: np.ndarray, y: np.ndarray, a: float, b: float, p: float = 0.58) -> np.ndarray:
        return (np.abs(x) / max(a, 1e-9)) ** p + (np.abs(y) / max(b, 1e-9)) ** p

    @staticmethod
    def _thread_colour(f: np.ndarray, x: np.ndarray, y: np.ndarray, r: float, pal: Thread, core: bool = True) -> np.ndarray:
        d, m, l = (rgb(c) for c in pal)
        light = np.clip(0.42 + 0.38 * (-0.55 * x + 0.82 * y) / max(r, 1e-9) + 0.30 * (1.0 - np.clip(f, 0, 2)) - 0.18 * np.clip(f, 0, 2), 0.0, 1.0)
        if core:
            light = np.clip(light + 0.55 * np.exp(-((x * x + y * y) / max(0.28 * r, 1e-9) ** 2)), 0.0, 1.0)
        lo = d[None, None, :] + (m - d)[None, None, :] * np.clip(light * 2.0, 0, 1)[..., None]
        hi = m[None, None, :] + (l - m)[None, None, :] * np.clip(light * 2.0 - 1.0, 0, 1)[..., None]
        return np.where((light < 0.5)[..., None], lo, hi).astype(np.float32)

    def star(self, u: float, v: float, r_m: float, rays: int = 8, pal: Thread = GOLD_SOFT, metal: float = 1.0,
             rot: float = 0.0, lift: float = 0.0007, long: float = 1.22, thin: float = 1.0) -> None:
        """一颗八芒/四芒星（astroid 凹边星形）：主星 + 45° 副星 + 高光核。r_m：米制半径。"""
        win = self._pix_window(u, v, r_m * 2.1)
        if win is None:
            return
        x, y = self._local(win, float(u), float(v))
        xr, yr = self._rot(x, y, -rot)
        r = r_m
        f = self._astroid(xr, yr, r * thin, r * long, 0.60)
        if rays >= 8:
            x2, y2 = self._rot(xr, yr, math.radians(45.0))
            f = np.minimum(f, self._astroid(x2, y2, r * 0.58 * thin, r * 0.74, 0.62))
        cov = np.clip((1.0 - f) * (r / self.dx) * 0.85, 0.0, 1.0).astype(np.float32)
        if not np.any(cov > 0):
            return
        col = self._thread_colour(f, xr, yr, r, pal)
        h = (lift * (0.30 + 0.70 * np.sqrt(np.clip(1.0 - f, 0.0, 1.0)))).astype(np.float32)
        # 星芒/菱片是“亮丝绣线”而不是金属绞绳：不写金属 alpha。否则 relief 的金色法线渐变会把平视的小星压成
        # 深棕/黑点（相机-facing 的法线在 toon.GOLD ramp 上落在暗端），在腰封与袜口上像脏点。金属感只留给长绞绳。
        self.s.put(win, cov, col, h, 0.0)

    def lozenge(self, u: float, v: float, a_m: float, b_m: float, pal: Thread = GOLD_SOFT, metal: float = 1.0,
                rot: float = 0.0, lift: float = 0.0006) -> None:
        """菱形绣片（四角星芒的短轴版）：|x|/a + |y|/b <= 1，带切面明暗。"""
        win = self._pix_window(u, v, max(a_m, b_m) * 1.8)
        if win is None:
            return
        x, y = self._local(win, float(u), float(v))
        xr, yr = self._rot(x, y, -rot)
        f = np.abs(xr) / max(a_m, 1e-9) + np.abs(yr) / max(b_m, 1e-9)
        cov = np.clip((1.0 - f) * (min(a_m, b_m) / self.dx) * 0.85, 0.0, 1.0).astype(np.float32)
        if not np.any(cov > 0):
            return
        d, m, l = (rgb(c) for c in pal)
        side = (np.sign(xr) * 0.5 + 0.5) * 0.35 + np.clip(1.0 - f, 0, 1) * 0.5 + 0.12
        light = np.clip(side, 0.0, 1.0)
        lo = d[None, None, :] + (m - d)[None, None, :] * np.clip(light * 2.0, 0, 1)[..., None]
        hi = m[None, None, :] + (l - m)[None, None, :] * np.clip(light * 2.0 - 1.0, 0, 1)[..., None]
        col = np.where((light < 0.5)[..., None], lo, hi).astype(np.float32)
        h = (lift * (0.35 + 0.65 * np.clip(1.0 - f, 0, 1))).astype(np.float32)
        self.s.put(win, cov, col, h, 0.0)

    # --- 向量化花形掩码（只做叠加层，不写针线）
    def star_mask(self, u: float, v: float, r_px: float, rays: int = 8, rot: float = 0.0, long: float = 1.2,
                  out: np.ndarray | None = None) -> np.ndarray | None:
        """在像素空间盖一颗星到 float32 掩码数组（0..1），供同色提花/金线叠加层使用。"""
        if out is None:
            out = np.zeros((self.h, self.w), dtype=np.float32)
        cx = float(np.mod(u, 1.0)) * self.w
        cy = (1.0 - float(v)) * self.h
        rx = int(math.ceil(r_px * 2.2)) + 2
        c0, c1 = max(0, int(math.floor(cx - rx))), min(self.w, int(math.ceil(cx + rx)) + 1)
        r0, r1 = max(0, int(math.floor(cy - rx))), min(self.h, int(math.ceil(cy + rx)) + 1)
        if c1 <= c0 or r1 <= r0:
            return out
        xs = ((np.arange(c0, c1) + 0.5) - cx).astype(np.float32)[None, :]
        ys = ((cy - (np.arange(r0, r1) + 0.5))).astype(np.float32)[:, None]
        x, y = np.broadcast_arrays(xs, ys)
        xr, yr = self._rot(x, y, -rot)
        f = self._astroid(xr, yr, r_px / long, r_px * long, 0.60)
        if rays >= 8:
            x2, y2 = self._rot(xr, yr, math.radians(45.0))
            f = np.minimum(f, self._astroid(x2, y2, r_px * 0.56, r_px * 0.72, 0.62))
        cov = np.clip((1.0 - f) * r_px * 0.9, 0.0, 1.0).astype(np.float32)
        out[r0:r1, c0:c1] = np.maximum(out[r0:r1, c0:c1], cov)
        return out


# ---------------------------------------------------------------------------------------- 叠加层（基布织纹/提花/蕾丝）
def twill_field(u1: np.ndarray, v1: np.ndarray, nu: int, nv: int, slant: float = 1.0, seed: float = 0.0) -> np.ndarray:
    """2/2 斜纹的平行斜向浮线 + 细经纱/纬纱颤动，约 [-1, 1]。u1 (1,W), v1 (H,1)。

    主项是沿布面斜走的平行浮线（不是菱形网格）；第二项是同一斜纹的两倍频细棱；
    第三项沿经纱方向缓慢起伏，给每根纱一点无规则的手织感。"""
    p = nu * u1 + slant * nv * v1
    rib = np.sin(TAU * p + seed)
    fine = np.sin(TAU * (2.0 * p + 0.18) + seed * 0.7 + 0.35 * np.sin(TAU * 0.5 * p))
    warp = np.sin(TAU * (2.0 * nu * u1 - slant * 0.11 * nv * v1) + 0.7)
    return (0.64 * rib + 0.21 * fine + 0.15 * warp).astype(np.float32)


def plain_field(u1: np.ndarray, v1: np.ndarray, nu: int, nv: int, seed: float = 0.0) -> np.ndarray:
    """平纹/细纱：经纬交叉点的小方粒，约 [-1, 1]。"""
    a = np.cos(TAU * nu * u1 + seed) * np.cos(TAU * nv * v1 + 0.4 + seed * 0.3)
    b = np.sin(TAU * (nu * u1 + 0.5) + seed * 1.3) * 0.35
    return (0.8 * a + b).astype(np.float32)


def diamond_net(w: int, h: int, cells: int, width_px: float, offset: float = 0.0) -> np.ndarray:
    """菱形纱网线（同色提花底）：两个 ±45° 的周期线族，u 向严格闭合。"""
    x = (np.arange(w, dtype=np.float32) + 0.5)[None, :]
    y = (np.arange(h, dtype=np.float32) + 0.5)[:, None]
    s = w / cells
    q1 = np.mod((x + y + offset * s) / s + 0.5, 1.0) - 0.5
    q2 = np.mod((x - y + offset * s) / s + 0.5, 1.0) - 0.5
    wd = width_px / s
    l1 = np.exp(-((q1 / wd) ** 2)).astype(np.float32)
    l2 = np.exp(-((q2 / wd) ** 2)).astype(np.float32)
    return np.maximum(l1, l2)


def scallop_band(cv: Canvas, y0: float, y1: float, k: int, depth: float = 0.045, phase: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """荷叶下摆的扇形花边带：返回 (band 0..1, edge 0..1)。
    y0 = 花边带顶部（较小的 v），y1 = 扇底基线；扇尖在 v=y1+depth*... 方向（v 向下摆增大）。"""
    u = cv.u1
    v = cv.v1
    fr = np.mod(u * k + phase, 1.0)
    lobe = 1.0 - (2.0 * fr - 1.0) ** 2  # 0..1, 扇弧高度
    edge_v = y1 + depth * (lobe ** 0.72).astype(np.float32)
    band = ((v >= y0) & (v <= edge_v)).astype(np.float32)
    edge = np.exp(-(((v - edge_v) / 0.0045) ** 2)).astype(np.float32)
    return band, edge


# ---------------------------------------------------------------------------------------- 叠加层容器与公共布面
@dataclass(slots=True)
class Overlay:
    """基布织纹/提花的后叠加参数（只作用于布料像素；针线区域不动）。颜色为 sRGB 十六进制。"""

    hi: str | None = None
    lo: str | None = None
    weave: np.ndarray | None = None
    weave_hi: float = 0.0
    weave_lo: float = 0.0
    motif: np.ndarray | None = None
    motif_hi: str | None = None
    motif_amp: float = 0.0
    recolor: np.ndarray | None = None        # (H,1,3) 或 (H,W,3)：虹彩/渐变，直接替换布料基色
    dark: np.ndarray | None = None           # 0..1 同色加深（镂空孔/褶皱凹处）
    dark_amt: float = 0.0
    shadow: np.ndarray | None = None         # 0..1 透底/镂空孔：向 shadow_col 混色（不变成灰黑）
    shadow_col: str = "#B7A9CE"
    shadow_amt: float = 0.0
    glow: np.ndarray | None = None           # 0..1 加亮（蕾丝高光/虹彩柱闪）
    glow_col: str = "#FFFFFF"
    glow_amt: float = 0.0
    contrast: float = 1.0


def _folds(cv: Canvas, waves: list[tuple[float, float, float]], seed: float = 0.0) -> np.ndarray:
    """不可公度波叠加的垂坠场，约 [-1, 1]；(ku, kv, amp)。"""
    rng = np.random.default_rng(cv.seed + int(seed * 977))
    f = np.zeros((cv.h, cv.w), dtype=np.float32)
    norm = 0.0
    for ku, kv, amp in waves:
        f += np.float32(amp) * np.sin(TAU * (ku * cv.u1 + kv * cv.v1) + rng.uniform(0.0, TAU)).astype(np.float32)
        norm += abs(amp)
    return f / max(norm * 0.62, 1e-6)


def _folds_apply(cv: Canvas, f: np.ndarray, depth: float = 0.11, light: float = 0.075, weight: np.ndarray | None = None) -> None:
    w = 1.0 if weight is None else weight
    neg = np.clip(-f, 0.0, 1.6)
    pos = np.clip(f, 0.0, 1.6)
    cv.s.tone[:] = np.clip(cv.s.tone + depth * neg * w, 0.0, 1.35)
    cv.s.light[:] = np.maximum(cv.s.light, light * pos * w)


def _speck_mask(cv: Canvas, rng: np.random.Generator, count: int, r_min: float, r_max: float, rays: int = 4) -> np.ndarray:
    out = np.zeros((cv.h, cv.w), dtype=np.float32)
    for _ in range(count):
        u = float(rng.uniform(0.0, 1.0))
        v = float(rng.uniform(0.02, 0.98))
        r_px = float(rng.uniform(r_min, r_max)) * cv.w
        cv.star_mask(u, v, r_px, rays=rays, rot=float(rng.uniform(-0.3, 0.3)), out=out)
    return out


def _lace_hem(cv: Canvas, y_top: float, y_base: float, depth: float, scallops: int, eye_v: float, eye_r: float,
              mesh: int = 44) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """扇形蕾丝花边带叠加层 -> (motif, dark, glow)。镂空孔用同色系加深模拟透底（不依赖透明排序）。"""
    band, edge = scallop_band(cv, y_top, y_base, scallops, depth)
    u, v = cv.u1, cv.v1
    x = (np.arange(cv.w, dtype=np.float32) + 0.5)[None, :]
    y = (np.arange(cv.h, dtype=np.float32) + 0.5)[:, None]
    s = cv.w / mesh
    q1 = np.mod((x + y) / s + 0.5, 1.0) - 0.5
    q2 = np.mod((x - y) / s + 0.5, 1.0) - 0.5
    net = np.maximum(np.exp(-((q1 / 0.085) ** 2)), np.exp(-((q2 / 0.085) ** 2))).astype(np.float32)
    fu = np.mod(u * scallops, 1.0) - 0.5
    du = fu / scallops
    dv = v - eye_v
    rr = np.sqrt(du * du + dv * dv)
    hole = (1.0 - _smooth(eye_r * 0.50, eye_r * 0.74, rr)).astype(np.float32)
    ring = np.exp(-(((rr - eye_r * 0.88) / (eye_r * 0.15)) ** 2)).astype(np.float32)
    ring2 = (0.62 * np.exp(-(((rr - eye_r * 1.24) / (eye_r * 0.085)) ** 2))).astype(np.float32)
    ang = np.arctan2(dv, du)
    petal = ((0.5 + 0.5 * np.cos(6.0 * ang + math.pi)) ** 2 * np.exp(-(((rr - eye_r * 1.52) / (eye_r * 0.22)) ** 2))).astype(np.float32)
    motif = np.clip(0.52 * band + 0.58 * net * band + 0.98 * ring * band + ring2 * band + 0.55 * petal * band + 0.9 * edge, 0.0, 1.0)
    dark = np.clip(0.92 * hole + 0.20 * band * (1.0 - net), 0.0, 1.0).astype(np.float32)
    glow = np.clip(0.55 * ring + 0.8 * edge, 0.0, 1.0).astype(np.float32)
    return motif.astype(np.float32), dark, glow


def _star_jacquard(cv: Canvas, nx: int, ny: int, r_big: float, r_small: float, seed: int = 0, rays: int = 8,
                   sparkle: int = 0) -> np.ndarray:
    """交错点阵上的八芒星 + 角上小星 + 随机微尘。r_big/r_small 为像素半径。"""
    rng = np.random.default_rng(cv.seed + seed * 131 + 7)
    out = np.zeros((cv.h, cv.w), dtype=np.float32)
    for i in range(nx):
        for j in range(ny):
            su = (i + 0.5) / nx
            sv = (j + 0.5 + (0.5 if i % 2 else 0.0)) / ny
            big = (i * 3 + j * 5) % 4 == 0
            cv.star_mask(su, sv % 1.0, r_big if big else r_small, rays=rays if big else 4,
                         rot=0.0 if big else 0.35, long=1.18 if big else 1.3, out=out)
            cv.star_mask((i + 1.0) / nx, (j + 0.5) / ny, r_small * 0.62, rays=4, rot=0.0, out=out)
    if sparkle > 0:
        sp = _speck_mask(cv, rng, sparkle, 0.0009, 0.0022, rays=4)
        np.maximum(out, sp, out=out)
    return out


# ---------------------------------------------------------------------------------------- 各画法族
def _dress_midnight(cv: Canvas, rec: Recipe) -> Overlay:
    """深靛蓝缎：垂坠柔褶、宽缎光、满幅斜纹星空暗提花、稀疏真金属星屑、香槟金双行缝迹/珠点。"""
    rng = np.random.default_rng(cv.seed + 11)
    u, v = cv.u1, cv.v1
    part = rec.part
    if part == "sleeve":
        f = _folds(cv, [(5.4, 0.35, 1.0), (8.2, -0.24, 0.58), (2.8, 0.82, 0.52), (11.3, 0.5, 0.26)])
        f = f * (0.36 + 0.64 * v)
    elif part == "top":
        f = _folds(cv, [(4.1, 0.42, 1.0), (6.7, -0.3, 0.52), (2.5, 0.9, 0.5), (9.4, 0.25, 0.24)])
    else:
        f = _folds(cv, [(6.4, 0.22, 1.0), (9.3, -0.16, 0.58), (3.6, 0.5, 0.55), (12.2, 0.34, 0.25)])
        f = f * (0.42 + 0.58 * v)
    _folds_apply(cv, f, depth=0.125, light=0.080)
    band = (0.5 + 0.5 * np.cos(TAU * (2.3 * u + 0.16 * v + 0.05 * np.sin(TAU * 1.7 * v)))) ** 3
    cv.s.light[:] = np.maximum(cv.s.light, (0.085 * band).astype(np.float32))
    if part == "skirt":
        cv.s.light[:] = np.maximum(cv.s.light, (0.070 * _smooth(0.925, 1.0, v)).astype(np.float32))
    elif part == "sleeve":
        cv.s.tone[:] = np.clip(cv.s.tone + 0.10 * _smooth(0.85, 1.0, v), 0.0, 1.35)
        cv.s.light[:] = np.maximum(cv.s.light, (0.06 * _smooth(0.94, 1.0, v)).astype(np.float32))
    # 金线缝迹：上下边各两行 + 珠点
    col = "#F5D9AD"
    if part == "top":
        for vv in (0.034, 0.052, 0.948, 0.966):
            cv.sew_h(vv, col=col, on=0.0023, off=0.00105, w=0.00062)
        cv.bead_h(0.043, 1.0 / 40.0, r=0.0018, pal=CHAMPAGNE)
        cv.bead_h(0.957, 1.0 / 40.0, r=0.0018, pal=CHAMPAGNE)
        for uu in (0.010, 0.990):
            cv.sew_v(uu, col=col, on=0.0023, off=0.00105, w=0.00058)
    elif part == "sleeve":
        for vv in (0.045, 0.933, 0.953):
            cv.sew_h(vv, col=col, on=0.0023, off=0.00105, w=0.00062)
        cv.bead_h(0.943, 1.0 / 48.0, r=0.0018, pal=CHAMPAGNE)
        for uu in (0.012, 0.988):
            cv.sew_v(uu, col=col, on=0.0023, off=0.00105, w=0.00058)
    else:
        for vv in (0.040, 0.058, 0.940, 0.962):
            cv.sew_h(vv, col=col, on=0.0023, off=0.00105, w=0.00062)
        cv.bead_h(0.049, 1.0 / 44.0, r=0.0018, pal=CHAMPAGNE)
        for uu in (0.012, 0.988):
            cv.sew_v(uu, col=col, on=0.0023, off=0.00105, w=0.00062)
    # 真金属星屑：手放主星 + 固定种子微星
    hero = [(0.30, 0.36, 0.0030), (0.70, 0.64, 0.0024), (0.52, 0.30, 0.0018)] if part != "top" else [(0.28, 0.40, 0.0028), (0.72, 0.62, 0.0022)]
    for su, sv, sr in hero:
        cv.star(su, sv, sr, rays=8, pal=GOLD_SOFT, metal=1.0, rot=0.05)
    spots = 26 if part != "skirt" else 20
    for _ in range(spots):
        su, sv = float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.08, 0.92))
        sr = float(rng.choice([0.0010, 0.0013, 0.0017, 0.0023], p=[0.44, 0.30, 0.19, 0.07]))
        cv.star(su, sv, sr, rays=8 if sr > 0.00135 else 4, pal=GOLD_SOFT if rng.random() < 0.62 else SILVER,
                metal=1.0, rot=float(rng.uniform(-0.35, 0.35)))
    # 叠加层：斜纹 + 菱形纱网 + 星空提花 + 微尘
    weave = twill_field(u, v, 112, 136, 1.0, 0.4)
    net = diamond_net(cv.w, cv.h, 12, 1.15)
    stars = _star_jacquard(cv, 4, 5, 0.040 * cv.w, 0.024 * cv.w, seed=2, sparkle=90)
    motif = np.clip(0.58 * net + 0.86 * stars, 0.0, 1.0).astype(np.float32)
    return Overlay(
        hi=mix_hex(rec.base, "#C9C3FF", 0.62), lo=mix_hex(rec.base, rec.shade, 0.78),
        weave=weave, weave_hi=0.56, weave_lo=0.36,
        motif=motif, motif_hi=mix_hex(rec.base, "#BDB6FF", 0.56), motif_amp=0.34,
    )


def _dress_ivory(cv: Canvas, rec: Recipe) -> Overlay:
    """白衬：暖象牙细斜纹 + 同色白星提花 + 柔和垂坠 AO；钟袖下摆扇形蕾丝与金线针迹。"""
    u, v = cv.u1, cv.v1
    part = rec.part
    lace_hem = bool(rec.param("hem_lace", False))
    if part == "sleeve":
        f = _folds(cv, [(4.8, 0.3, 1.0), (7.1, -0.22, 0.58), (2.4, 0.7, 0.55), (10.4, 0.45, 0.3)])
        f = f * (0.30 + 0.70 * v)
        _folds_apply(cv, f, depth=0.23, light=0.13)
        sheen = (0.5 + 0.5 * np.cos(TAU * (2.6 * u + 0.3 * v + 0.06 * np.sin(TAU * 1.3 * v)))) ** 3
        cv.s.light[:] = np.maximum(cv.s.light, (0.06 * sheen).astype(np.float32))
        cv.s.tone[:] = np.clip(cv.s.tone + 0.12 * _smooth(0.90, 1.0, v), 0.0, 1.35)
    else:
        f = _folds(cv, [(4.0, 0.5, 1.0), (6.3, -0.35, 0.55), (2.3, 0.85, 0.5)])
        _folds_apply(cv, f, depth=0.15, light=0.10)
    motif_scatter = np.zeros((cv.h, cv.w), dtype=np.float32)
    dark = np.zeros((cv.h, cv.w), dtype=np.float32)
    glow = np.zeros((cv.h, cv.w), dtype=np.float32)
    if lace_hem:
        # 金线针迹双行 + 珍珠钉线
        for vv in (0.872, 0.889):
            cv.sew_h(vv, col="#EFD3A9", on=0.0022, off=0.0011, w=0.00056)
        cv.bead_h(0.905, 1.0 / 40.0, r=0.0017, pal=PEARL_LIGHT, metal=0.0)
        lm, ld, lg = _lace_hem(cv, 0.928, 0.948, 0.048, 9, 0.962, 0.0145, mesh=46)
        motif_scatter = lm
        dark = ld
        glow = lg
        # 扇尖小金星
        for i in range(9):
            cv.star((i + 0.5) / 9.0, 0.986, 0.0015, rays=4, pal=SILVER, metal=1.0)
    elif part == "top":
        # 白衬菱形片：四边内缩 0.04 的香槟针迹 + 四角珠
        for q in (0.040, 0.058):
            cv.sew_h(q, col="#F0D5AE", on=0.0022, off=0.0011, w=0.00056, u0=0.02, u1=0.98)
            cv.sew_h(1.0 - q, col="#F0D5AE", on=0.0022, off=0.0011, w=0.00056, u0=0.02, u1=0.98)
            cv.sew_v(q, col="#F0D5AE", on=0.0022, off=0.0011, w=0.00056, v0=0.02, v1=0.98)
            cv.sew_v(1.0 - q, col="#F0D5AE", on=0.0022, off=0.0011, w=0.00056, v0=0.02, v1=0.98)
        for (su, sv) in ((0.075, 0.075), (0.925, 0.075), (0.075, 0.925), (0.925, 0.925)):
            cv.star(su, sv, 0.0016, rays=4, pal=PEARL_LIGHT, metal=1.0)
    # 色层：细斜纹 + 白星提花 + 隐约的纵丝光
    weave = twill_field(u, v, 98, 124, -1.0, 0.2)
    stars = _star_jacquard(cv, 5, 6, 0.034 * cv.w, 0.019 * cv.w, seed=5, sparkle=70)
    motif = np.clip(stars * 0.90 + motif_scatter, 0.0, 1.0).astype(np.float32)
    return Overlay(
        hi="#FFFFFF", lo=mix_hex(rec.base, rec.shade, 0.82),
        weave=weave, weave_hi=0.30, weave_lo=0.26,
        motif=motif, motif_hi="#FFFFFF", motif_amp=0.34,
        shadow=dark, shadow_col=mix_hex(rec.shade, "#8579A6", 0.38), shadow_amt=0.64,
        glow=glow, glow_col="#FFFFFF", glow_amt=0.42,
    )


def _dress_orchid(cv: Canvas, rec: Recipe) -> Overlay:
    """紫兰腰封/缎带：横向缎光、腰中张力褶、人字暗提花、双行金线滚边与横向星链。"""
    rng = np.random.default_rng(cv.seed + 23)
    u, v = cv.u1, cv.v1
    f = _folds(cv, [(2.2, 1.7, 0.85), (4.1, 0.62, 0.5), (7.3, -0.42, 0.3)])
    pinch = np.exp(-((u - 0.5) / 0.23) ** 2)
    f = f + 0.55 * pinch * np.sin(TAU * (2.3 * v + 0.35 * np.sin(TAU * u)))
    _folds_apply(cv, f, depth=0.115, light=0.085)
    sheen = (0.5 + 0.5 * np.cos(TAU * (1.85 * v + 0.20 * np.sin(TAU * u) + 0.06 * np.sin(TAU * 2.0 * u)))) ** 4
    cv.s.light[:] = np.maximum(cv.s.light, (0.105 * sheen).astype(np.float32))
    for vv in (0.112, 0.142, 0.858, 0.888):
        cv.sew_h(vv, col="#F8DFB6", on=0.0024, off=0.0011, w=0.00062)
    cv.cord_h(0.065, w=0.0020, pal=CHAMPAGNE)
    cv.cord_h(0.935, w=0.0020, pal=CHAMPAGNE)
    # 腰封中线星链：大八芒星与小菱形交替，间隔珠点
    for i in range(9):
        su = (i + 0.5) / 9.0
        if i % 2 == 0:
            cv.star(su, 0.5, 0.0028, rays=8, pal=CHAMPAGNE, metal=1.0)
        else:
            cv.lozenge(su, 0.5, 0.0034, 0.0019, pal=CHAMPAGNE, metal=1.0)
    cv.bead_h(0.5, 1.0 / 36.0, r=0.0012, pal=BEAD, phase=0.5)
    # 端头另有小星点缀（避开中线带）
    for _ in range(10):
        su, sv = float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.19, 0.81))
        if abs(sv - 0.5) < 0.05:
            sv += 0.09
        cv.star(su, sv, float(rng.uniform(0.0010, 0.0016)), rays=4, pal=GOLD_SOFT, metal=1.0)
    weave = twill_field(u, v, 86, 98, -1.0, 0.7)
    # 人字暗提花：v 向锯齿线族
    tri = np.abs(np.mod(u * 8.0, 1.0) - 0.5) * 2.0
    chev = np.exp(-((((v * 7.0 + tri * 1.8) + 0.35) % 1.0 - 0.5) / 0.085) ** 2)
    chev += np.exp(-((((v * 7.0 - tri * 1.8 + 0.35) % 1.0) - 0.5) / 0.11) ** 2)
    chev = np.clip(chev * 0.55, 0.0, 1.0).astype(np.float32)
    stars = _star_jacquard(cv, 4, 4, 0.030 * cv.w, 0.018 * cv.w, seed=8, sparkle=50)
    motif = np.clip(chev * 0.75 + stars * 0.55, 0.0, 1.0).astype(np.float32)
    return Overlay(
        hi=mix_hex(rec.base, "#FFD5FF", 0.62), lo=mix_hex(rec.base, rec.shade, 0.78),
        weave=weave, weave_hi=0.52, weave_lo=0.34,
        motif=motif, motif_hi=mix_hex(rec.base, "#FFD0FF", 0.52), motif_amp=0.34,
    )


def _dress_sky(cv: Canvas, rec: Recipe) -> Overlay:
    """晴空蓝缎：清透斜纹、冰白星提花、斜向柔光与少量银金星屑。"""
    rng = np.random.default_rng(cv.seed + 37)
    u, v = cv.u1, cv.v1
    part = rec.part
    f = _folds(cv, [(4.6, 0.36, 1.0), (7.2, -0.25, 0.56), (2.7, 0.7, 0.5)])
    if part == "sleeve":
        f = f * (0.36 + 0.64 * v)
    _folds_apply(cv, f, depth=0.12, light=0.085)
    sheen = (0.5 + 0.5 * np.cos(TAU * (2.1 * u + 0.9 * v + 0.06 * np.sin(TAU * 1.6 * v)))) ** 3
    cv.s.light[:] = np.maximum(cv.s.light, (0.095 * sheen).astype(np.float32))
    if part in ("top", "sleeve"):
        for vv in (0.038, 0.056, 0.944, 0.962) if part == "top" else (0.045, 0.94, 0.958):
            cv.sew_h(vv, col="#F7F2FF", on=0.0022, off=0.0011, w=0.00056)
        cv.bead_h(0.047 if part == "top" else 0.95, 1.0 / 44.0, r=0.0016, pal=PEARL_LIGHT, metal=0.0)
    else:
        for vv in (0.042, 0.952):
            cv.sew_h(vv, col="#F7F2FF", on=0.0022, off=0.0011, w=0.00056)
    for su, sv, sr in ((0.30, 0.42, 0.0026), (0.70, 0.66, 0.0021), (0.50, 0.24, 0.0016)):
        cv.star(su, sv, sr, rays=8, pal=SILVER if sr < 0.0022 else GOLD_SOFT, metal=1.0)
    for _ in range(16):
        cv.star(float(rng.uniform(0.06, 0.94)), float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.0010, 0.0017)),
                rays=4, pal=SILVER, metal=1.0)
    weave = twill_field(u, v, 104, 128, 1.0, 1.1)
    net = diamond_net(cv.w, cv.h, 13, 1.1)
    stars = _star_jacquard(cv, 4, 5, 0.036 * cv.w, 0.020 * cv.w, seed=12, sparkle=80)
    motif = np.clip(0.50 * net + 0.82 * stars, 0.0, 1.0).astype(np.float32)
    return Overlay(
        hi=mix_hex(rec.base, "#F4FAFF", 0.70), lo=mix_hex(rec.base, rec.shade, 0.75),
        weave=weave, weave_hi=0.50, weave_lo=0.34,
        motif=motif, motif_hi=mix_hex(rec.base, "#F0F7FF", 0.62), motif_amp=0.36,
    )


def _dress_lilac(cv: Canvas, rec: Recipe) -> Overlay:
    """淡紫翻边/里布：细坑条与柔和反光；gm_sleeve_lilac 带细金针迹。"""
    u, v = cv.u1, cv.v1
    f = _folds(cv, [(4.2, 0.42, 1.0), (6.6, -0.3, 0.56), (2.5, 0.8, 0.5)])
    _folds_apply(cv, f, depth=0.115, light=0.08)
    rib = np.cos(TAU * 58.0 * u)
    cv.s.tone[:] = np.clip(cv.s.tone + 0.07 * np.clip(-rib, 0.0, 1.0), 0.0, 1.35)
    cv.s.light[:] = np.maximum(cv.s.light, (0.06 * np.clip(rib, 0.0, 1.0)).astype(np.float32))
    if rec.name.lower() == "gm_sleeve_lilac":
        cv.sew_h(0.035, col="#F5DAB3", on=0.0022, off=0.0011, w=0.00056)
        cv.sew_h(0.965, col="#F5DAB3", on=0.0022, off=0.0011, w=0.00056)
    weave = (0.80 * rib + 0.22 * twill_field(u, v, 60, 74, 1.0, 0.3)).astype(np.float32)
    stars = _star_jacquard(cv, 4, 5, 0.030 * cv.w, 0.017 * cv.w, seed=15, sparkle=40)
    return Overlay(
        hi=mix_hex(rec.base, "#FFF4FF", 0.66), lo=mix_hex(rec.base, rec.shade, 0.80),
        weave=weave, weave_hi=0.42, weave_lo=0.30,
        motif=stars, motif_hi=mix_hex(rec.base, "#FFF0FF", 0.60), motif_amp=0.26,
    )


def _dress_lining(cv: Canvas, rec: Recipe, light: bool = False) -> Overlay:
    """里布：低对比平纹 + 柔褶，不抢主布。"""
    u, v = cv.u1, cv.v1
    f = _folds(cv, [(4.4, 0.4, 1.0), (6.9, -0.28, 0.55), (2.6, 0.78, 0.5)])
    _folds_apply(cv, f, depth=0.11, light=0.06)
    weave = plain_field(u, v, 84, 98, 0.4)
    return Overlay(
        hi=mix_hex(rec.base, "#FFFFFF", 0.42 if light else 0.30), lo=mix_hex(rec.base, rec.shade, 0.78),
        weave=weave, weave_hi=0.36, weave_lo=0.28,
    )


def _gather_field(cv: Canvas, rng: np.random.Generator, rings: list[tuple[int, float, float, float]]) -> np.ndarray:
    """环向聚褶场（u 周期闭合）：rings = [(lobes, width 均值, width 抖动, 幅值)]。"""
    u = cv.u1
    out = np.zeros((cv.h, cv.w), dtype=np.float32)
    for lobes, width, jitter, amp in rings:
        for i in range(lobes):
            c = (i + 0.5 + rng.uniform(-0.35, 0.35)) / lobes
            w = max(0.004, width * (1.0 + rng.uniform(-jitter, jitter)))
            a = amp * rng.uniform(0.55, 1.0) * (1.0 if rng.random() < 0.6 else -0.7)
            du = np.mod(u - c + 0.5, 1.0) - 0.5
            out += np.float32(a) * np.exp(-0.5 * (du / w) ** 2).astype(np.float32)
    return out


def _dress_flounce(cv: Canvas, rec: Recipe) -> Overlay:
    """象牙荷叶裙：环向聚褶柔影、纱面细腻平纹、同色星尘提花；下摆扇形蕾丝花边 + 金线针迹 + 珍珠钉线。"""
    rng = np.random.default_rng(cv.seed + 51)
    u, v = cv.u1, cv.v1
    under = rec.style == "flounce_under"
    primary = _gather_field(cv, rng, [(9, 0.048, 0.28, 1.0)])
    secondary = _gather_field(cv, rng, [(19, 0.019, 0.30, 0.52)])
    tertiary = _gather_field(cv, rng, [(33, 0.0075, 0.3, 0.22)])
    f = np.tanh(1.15 * (primary + 0.72 * secondary + 0.42 * tertiary)).astype(np.float32)
    fade = (0.28 + 0.72 * _smooth(0.04, 0.85, v)).astype(np.float32)
    _folds_apply(cv, f, depth=0.34 if not under else 0.27, light=0.15 if not under else 0.12, weight=fade)
    cv.s.tone[:] = np.clip(cv.s.tone + 0.10 * _smooth(0.90, 1.0, v), 0.0, 1.35)
    cv.s.light[:] = np.maximum(cv.s.light, (0.055 * _smooth(0.955, 1.0, v)).astype(np.float32))
    if under:
        for vv in (0.872, 0.889):
            cv.sew_h(vv, col="#F3DAB4", on=0.0022, off=0.0011, w=0.00054)
        cv.bead_h(0.905, 1.0 / 44.0, r=0.0016, pal=PEARL_LIGHT, metal=0.0)
        lm, ld, lg = _lace_hem(cv, 0.920, 0.946, 0.040, 12, 0.967, 0.0105, mesh=54)
    else:
        for vv in (0.842, 0.860):
            cv.sew_h(vv, col="#F3DAB4", on=0.0023, off=0.0011, w=0.00056)
        cv.bead_h(0.881, 1.0 / 44.0, r=0.0017, pal=PEARL_LIGHT, metal=0.0)
        lm, ld, lg = _lace_hem(cv, 0.904, 0.936, 0.050, 9, 0.959, 0.0145, mesh=48)
        for i in range(9):
            cv.star((i + 0.5) / 9.0, 0.983, 0.0015, rays=4, pal=SILVER, metal=1.0)
    weave = plain_field(u, v, 148, 172, 0.6)
    rng2 = np.random.default_rng(cv.seed + 57)
    fuzz = _pixel_noise(rng2, cv.h, cv.w, max(0.8, cv.w / 1400.0))
    weave = (weave + 0.22 * fuzz).astype(np.float32)
    stars = _star_jacquard(cv, 5, 6, 0.030 * cv.w, 0.016 * cv.w, seed=21 if not under else 22, sparkle=60)
    motif = np.clip(stars * 0.75 + lm, 0.0, 1.0).astype(np.float32)
    return Overlay(
        hi="#FFFFFF", lo=mix_hex(rec.base, rec.shade, 0.82),
        weave=weave, weave_hi=0.28, weave_lo=0.22,
        motif=motif, motif_hi="#FFFFFF", motif_amp=0.32,
        shadow=ld, shadow_col=mix_hex(rec.shade, "#8377A4", 0.34), shadow_amt=0.60 if not under else 0.50,
        glow=lg, glow_col="#FFFFFF", glow_amt=0.40,
    )


def _dress_night_gradient(cv: Canvas, rec: Recipe) -> Overlay:
    """星夜渐变燕尾/飘带：v 向四段色标（腰深→尾浅），斜纹、星网提花、撒金星、金线双行边与珠线。"""
    rng = np.random.default_rng(cv.seed + 67)
    assert rec.dip is not None
    u, v = cv.u1, cv.v1
    stops = np.array([rgb(c) for c in rec.dip], dtype=np.float32)
    tpos = np.array([0.0, 0.46, 0.77, 1.0], dtype=np.float32)
    vv = cv.v1[:, 0]
    grad = np.stack([np.interp(vv, tpos, stops[:, i]) for i in range(3)], axis=1).astype(np.float32)  # (H,3)
    recolor = grad[:, None, :]
    f = _folds(cv, [(5.6, 0.25, 1.0), (8.7, -0.18, 0.55), (3.2, 0.52, 0.5), (11.8, 0.36, 0.24)])
    _folds_apply(cv, f, depth=0.12, light=0.09)
    band = (0.5 + 0.5 * np.cos(TAU * (2.1 * u + 0.2 * v + 0.05 * np.sin(TAU * 1.9 * v)))) ** 3
    cv.s.light[:] = np.maximum(cv.s.light, (0.10 * band).astype(np.float32))
    cv.s.light[:] = np.maximum(cv.s.light, (0.085 * _smooth(0.92, 1.0, v)).astype(np.float32))
    for vv_ in (0.040, 0.058, 0.940, 0.962):
        cv.sew_h(vv_, col="#F5D9AD", on=0.0023, off=0.00105, w=0.00062)
    cv.bead_h(0.049, 1.0 / 44.0, r=0.0018, pal=CHAMPAGNE)
    for uu in (0.012, 0.988):
        cv.sew_v(uu, col="#F5D9AD", on=0.0023, off=0.00105, w=0.00062)
    for su, sv, sr in ((0.32, 0.38, 0.0032), (0.68, 0.60, 0.0026), (0.50, 0.28, 0.0019), (0.42, 0.78, 0.0022)):
        cv.star(su, sv, sr, rays=8, pal=GOLD_SOFT, metal=1.0, rot=0.04)
    for _ in range(26):
        su, sv = float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.08, 0.92))
        sr = float(rng.choice([0.0010, 0.0014, 0.0019, 0.0025], p=[0.42, 0.30, 0.20, 0.08]))
        cv.star(su, sv, sr, rays=8 if sr > 0.0014 else 4, pal=GOLD_SOFT if rng.random() < 0.55 else SILVER,
                metal=1.0, rot=float(rng.uniform(-0.3, 0.3)))
    weave = twill_field(u, v, 110, 134, 1.0, 0.9)
    net = diamond_net(cv.w, cv.h, 12, 1.15)
    stars = _star_jacquard(cv, 4, 5, 0.042 * cv.w, 0.024 * cv.w, seed=31, sparkle=100)
    motif = np.clip(0.55 * net + 0.88 * stars, 0.0, 1.0).astype(np.float32)
    return Overlay(
        hi="#DDD8FF", lo="#1C1848",
        weave=weave, weave_hi=0.46, weave_lo=0.36,
        motif=motif, motif_hi="#D6D0FF", motif_amp=0.40,
        recolor=recolor,
    )


def _dress_orchid_gradient(cv: Canvas, rec: Recipe) -> Overlay:
    """紫兰渐变缎：腰深→摆浅的紫藕渐变，缎光、人字暗花、金线星链与珠点。"""
    rng = np.random.default_rng(cv.seed + 71)
    assert rec.dip is not None
    u, v = cv.u1, cv.v1
    stops = np.array([rgb(c) for c in rec.dip], dtype=np.float32)
    tpos = np.array([0.0, 0.46, 0.77, 1.0], dtype=np.float32)
    vv = cv.v1[:, 0]
    grad = np.stack([np.interp(vv, tpos, stops[:, i]) for i in range(3)], axis=1).astype(np.float32)
    recolor = grad[:, None, :]
    f = _folds(cv, [(3.2, 0.8, 1.0), (5.4, -0.4, 0.55), (8.1, 0.3, 0.34)])
    _folds_apply(cv, f, depth=0.12, light=0.09)
    sheen = (0.5 + 0.5 * np.cos(TAU * (1.9 * v + 0.25 * np.sin(TAU * u * 1.2)))) ** 4
    cv.s.light[:] = np.maximum(cv.s.light, (0.11 * sheen).astype(np.float32))
    for vv_ in (0.045, 0.063, 0.937, 0.955):
        cv.sew_h(vv_, col="#F8DFB6", on=0.0023, off=0.00105, w=0.00060)
    cv.sew_h(0.50, col="#F3D3A6", on=0.0018, off=0.0050, w=0.00052)
    for i in range(8):
        su = (i + 0.5) / 8.0
        if i % 2 == 0:
            cv.star(su, 0.5, 0.0026, rays=8, pal=CHAMPAGNE, metal=1.0)
        else:
            cv.lozenge(su, 0.5, 0.0032, 0.0018, pal=CHAMPAGNE, metal=1.0)
    for _ in range(22):
        cv.star(float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.0010, 0.0022)),
                rays=4 if rng.random() < 0.6 else 8, pal=GOLD_SOFT, metal=1.0)
    weave = twill_field(u, v, 88, 100, -1.0, 0.2)
    tri = np.abs(np.mod(u * 8.0, 1.0) - 0.5) * 2.0
    chev = np.exp(-((((v * 7.0 + tri * 1.8) + 0.35) % 1.0 - 0.5) / 0.085) ** 2)
    chev = np.clip(chev * 0.42, 0.0, 1.0).astype(np.float32)
    stars = _star_jacquard(cv, 4, 5, 0.032 * cv.w, 0.018 * cv.w, seed=33, sparkle=60)
    motif = np.clip(chev * 0.55 + stars * 0.70, 0.0, 1.0).astype(np.float32)
    return Overlay(
        hi="#FFE0FF", lo="#2A1A52",
        weave=weave, weave_hi=0.36, weave_lo=0.30,
        motif=motif, motif_hi="#F2D2FF", motif_amp=0.30,
        recolor=recolor,
    )


def _dress_knit(cv: Canvas, rec: Recipe) -> Overlay:
    """象牙针织袜身：V 形线圈列、纵行沟、松垂横褶 AO、羊绒微绒；稀疏白珠星绣。"""
    rng = np.random.default_rng(cv.seed + 81)
    u, v = cv.u1, cv.v1
    nw, nv = 76, 92
    x = u * nw
    fx = np.mod(x, 1.0)
    chev = np.abs(2.0 * fx - 1.0)
    ph = v * nv + 0.62 * (1.0 - chev)
    loop = np.cos(TAU * ph)
    wale = np.cos(TAU * (x - 0.5))
    leg = np.sign(fx - 0.5) * np.sin(TAU * ph)
    fuzz = _pixel_noise(rng, cv.h, cv.w, max(0.7, cv.w / 2200.0))
    weave = (0.50 * loop + 0.27 * wale + 0.21 * leg + 0.16 * fuzz).astype(np.float32)
    # 松垂横褶：4 条不规则弧线，振幅在袜身中段最强
    hang = np.zeros((cv.h, cv.w), dtype=np.float32)
    for c, wd, amp in ((0.20, 0.036, 0.85), (0.37, 0.026, 0.60), (0.55, 0.040, 0.92), (0.70, 0.024, 0.52), (0.84, 0.030, 0.70)):
        ctr = c + 0.030 * np.sin(TAU * (1.4 * u + c * 2.3)) + 0.012 * np.sin(TAU * (3.1 * u + 1.3))
        hang += np.float32(amp) * np.exp(-(((v - ctr) / wd) ** 2)).astype(np.float32)
    hang = np.clip(hang, 0.0, 1.2)
    cv.s.tone[:] = np.clip(cv.s.tone + 0.13 * hang + 0.11 * _smooth(0.90, 1.0, v), 0.0, 1.35)
    cv.s.light[:] = np.maximum(cv.s.light, (0.065 * np.roll(hang, -int(0.022 * cv.h), axis=0)).astype(np.float32))
    cv.s.light[:] = np.maximum(cv.s.light, (0.070 * np.clip(loop, 0.0, 1.0)).astype(np.float32))
    for su, sv, sr in ((0.50, 0.43, 0.0026), (0.26, 0.60, 0.0017), (0.74, 0.30, 0.0018)):
        cv.star(su, sv, sr, rays=8 if sr > 0.002 else 4, pal=PEARL_LIGHT, metal=0.0)
    cv.bead_h(0.128, 1.0 / 36.0, r=0.0015, pal=PEARL_LIGHT, metal=0.0)
    return Overlay(
        hi="#FFFFFF", lo=mix_hex(rec.base, rec.shade, 0.88),
        weave=weave, weave_hi=0.82, weave_lo=0.66,
    )


def _dress_cuff(cv: Canvas, rec: Recipe) -> Overlay:
    """袜口翻边：24 道竖罗纹（对齐 gemini_shoes 的 cos(24a)）、卷边高光、横向折痕、金线双行与四星链。"""
    rng = np.random.default_rng(cv.seed + 91)
    u, v = cv.u1, cv.v1
    ribs = int(rec.param("cuff_ribs", 24))
    rib = np.cos(TAU * ribs * u)
    ridge = np.clip(rib, 0.0, 1.0) ** 1.2
    groove = np.clip(-rib, 0.0, 1.0) ** 1.1
    crev = np.cos(TAU * (v * 5.0 + 0.07 * np.sin(TAU * u * 2.0)))
    fuzz = _pixel_noise(rng, cv.h, cv.w, max(0.7, cv.w / 2000.0))
    weave = (0.80 * rib + 0.20 * crev + 0.12 * fuzz).astype(np.float32)
    cv.s.tone[:] = np.clip(cv.s.tone + 0.095 * groove + 0.085 * _smooth(0.62, 0.70, v) * (1.0 - _smooth(0.70, 0.78, v)), 0.0, 1.35)
    roll = np.exp(-(((v - 0.14) / 0.045) ** 2)) + 0.55 * np.exp(-(((v - 0.84) / 0.035) ** 2))
    cv.s.light[:] = np.maximum(cv.s.light, (0.085 * ridge + 0.065 * roll).astype(np.float32))
    for vv in (0.255, 0.290, 0.710, 0.745):
        cv.sew_h(vv, col="#F6DBB0", on=0.0023, off=0.00105, w=0.00058)
    for i in range(4):
        cv.star((i + 0.5) / 4.0, 0.5, 0.0030, rays=8, pal=CHAMPAGNE, metal=1.0)
        cv.lozenge((i + 1.0) / 4.0, 0.5, 0.0030, 0.0017, pal=CHAMPAGNE, metal=1.0)
    cv.bead_h(0.5, 1.0 / 32.0, r=0.0013, pal=BEAD, phase=0.25)
    return Overlay(
        hi="#FFFFFF", lo=mix_hex(rec.base, rec.shade, 0.86),
        weave=weave, weave_hi=0.5, weave_lo=0.36,
    )


def _dress_leather(cv: Canvas, rec: Recipe) -> Overlay:
    """深靛抛光小牛皮：细粒/毛孔噪声、宽弧柔光、顶边香槟针迹与小星烫印。"""
    rng = np.random.default_rng(cv.seed + 101)
    u, v = cv.u1, cv.v1
    fine = _pixel_noise(rng, cv.h, cv.w, max(0.9, cv.w / 1700.0))
    mid = _pixel_noise(rng, cv.h, cv.w, max(1.2, cv.w / 230.0))
    broad = _pixel_noise(rng, cv.h, cv.w, max(2.0, cv.w / 40.0))
    weave = (0.30 * fine + 0.08 * mid + 0.05 * broad + 0.20 * twill_field(u, v, 72, 86, 1.0, 0.4)).astype(np.float32)
    # 皮革容光：沿 v=0.62 的宽椭圆高光 + 侧向起伏
    lus = np.exp(-(((v - 0.62) / 0.25) ** 2)) * (0.65 + 0.35 * np.cos(TAU * (1.5 * u + 0.2)))
    cv.s.light[:] = np.maximum(cv.s.light, (0.065 * lus).astype(np.float32))
    cv.s.tone[:] = np.clip(cv.s.tone + 0.11 * _smooth(0.10, 0.0, v) + 0.05 * _smooth(0.94, 1.0, v), 0.0, 1.35)
    for vv in (0.946, 0.964):
        cv.sew_h(vv, col="#E8C79B", on=0.0022, off=0.00105, w=0.00056)
    cv.bead_h(0.955, 1.0 / 40.0, r=0.0014, pal=CHAMPAGNE, metal=1.0)
    cv.star(0.5, 0.50, 0.0020, rays=8, pal=SILVER, metal=1.0)
    cv.star(0.28, 0.34, 0.0015, rays=4, pal=GOLD_SOFT, metal=1.0)
    cv.star(0.72, 0.72, 0.0015, rays=4, pal=GOLD_SOFT, metal=1.0)
    net = diamond_net(cv.w, cv.h, 16, 0.9)
    stars = _star_jacquard(cv, 4, 5, 0.026 * cv.w, 0.015 * cv.w, seed=41, sparkle=40)
    motif = np.clip(0.38 * net + 0.62 * stars, 0.0, 1.0).astype(np.float32)
    return Overlay(
        hi=mix_hex(rec.base, "#B6AEFF", 0.64), lo=mix_hex(rec.base, rec.shade, 0.85),
        weave=weave, weave_hi=0.36, weave_lo=0.34,
        motif=motif, motif_hi=mix_hex(rec.base, "#A39AF2", 0.52), motif_amp=0.18,
    )


def _dress_strap(cv: Canvas, rec: Recipe) -> Overlay:
    """鞋带紫缎：环向缎光、细斜纹、双金线边、中线八芒星与菱片交替链、珠点。"""
    rng = np.random.default_rng(cv.seed + 111)
    u, v = cv.u1, cv.v1
    f = _folds(cv, [(2.4, 0.9, 0.8), (5.0, -0.35, 0.45)])
    _folds_apply(cv, f, depth=0.10, light=0.075)
    sheen = (0.5 + 0.5 * np.cos(TAU * (2.9 * u + 0.35 * np.sin(TAU * (v + 0.15)))) ) ** 3
    cv.s.light[:] = np.maximum(cv.s.light, (0.10 * sheen).astype(np.float32))
    cv.s.tone[:] = np.clip(cv.s.tone + 0.09 * _smooth(0.13, 0.0, v) + 0.09 * _smooth(0.87, 1.0, v), 0.0, 1.35)
    cv.cord_h(0.055, w=0.0020, pal=CHAMPAGNE)
    cv.cord_h(0.945, w=0.0020, pal=CHAMPAGNE)
    for vv in (0.125, 0.155, 0.845, 0.875):
        cv.sew_h(vv, col="#F8DFB6", on=0.0023, off=0.00105, w=0.00058)
    for i in range(11):
        su = (i + 0.5) / 11.0
        if i % 2 == 0:
            cv.star(su, 0.5, 0.0026, rays=8, pal=CHAMPAGNE, metal=1.0)
        else:
            cv.lozenge(su, 0.5, 0.0030, 0.0017, pal=GOLD_SOFT, metal=1.0)
    cv.bead_h(0.5, 1.0 / 44.0, r=0.0012, pal=BEAD, phase=0.5)
    for _ in range(10):
        su, sv = float(rng.uniform(0.04, 0.96)), float(rng.uniform(0.2, 0.8))
        if abs(sv - 0.5) < 0.07:
            sv += 0.12
        cv.star(su, sv, float(rng.uniform(0.0010, 0.0015)), rays=4, pal=SILVER, metal=1.0)
    weave = twill_field(u, v, 72, 84, -1.0, 0.6)
    stars = _star_jacquard(cv, 4, 4, 0.028 * cv.w, 0.016 * cv.w, seed=14, sparkle=40)
    return Overlay(
        hi=mix_hex(rec.base, "#FFE0FF", 0.68), lo=mix_hex(rec.base, rec.shade, 0.80),
        weave=weave, weave_hi=0.52, weave_lo=0.34,
        motif=stars, motif_hi=mix_hex(rec.base, "#FFD8FF", 0.62), motif_amp=0.26,
    )


def _dress_opal(cv: Canvas, rec: Recipe) -> Overlay:
    """虹彩厚底侧壁：烘入 V6 gemini_shoes._opal 的七彩波形（u*10π+v*2.6 与高光细波）+ 竖向欧泊柱/闪丝。"""
    rng = np.random.default_rng(cv.seed + 121)
    u, v = cv.u1, cv.v1
    wave = u * 10.0 * np.pi + v * 2.6
    glint = u * 36.0 * np.pi - v * 5.2
    t = np.clip(0.52 + 0.40 * np.sin(wave) + 0.15 * np.sin(glint), 0.0, 1.0).astype(np.float32)
    stops = np.array([rgb(s) for s in OPAL_STOPS], dtype=np.float32)
    x = t * (len(OPAL_STOPS) - 1)
    i0 = np.clip(np.floor(x), 0, len(OPAL_STOPS) - 2).astype(np.int32)
    fr = (x - i0)[..., None].astype(np.float32)
    grad = stops[i0] * (1.0 - fr) + stops[i0 + 1] * fr  # (H,W,3)
    cols = 30
    col = np.mod(u * cols + 0.22 * np.sin(TAU * (v * 1.2 + u * 1.8)), 1.0)
    col_gain = 0.90 + 0.18 * (0.5 + 0.5 * np.cos(TAU * col))
    streak = np.exp(-(((col - 0.5) / 0.085) ** 2))
    jit = (rng.random(cols).astype(np.float32) - 0.5) * 0.11
    cid = np.floor(np.mod(u * cols, cols)).astype(np.int32)
    colg = (col_gain + jit[cid]).astype(np.float32)
    vert = (0.86 + 0.14 * _smooth(0.0, 0.28, v)).astype(np.float32)
    recolor = np.clip(grad * (colg * vert)[..., None] + streak[..., None] * np.float32(0.17), 0.0, 1.0).astype(np.float32)
    # 微闪尘与上下沿高光
    cv.s.light[:] = np.maximum(cv.s.light, (0.07 * _smooth(0.90, 1.0, v)).astype(np.float32))
    cv.s.tone[:] = np.clip(cv.s.tone + 0.10 * _smooth(0.10, 0.0, v), 0.0, 1.35)
    spe = _speck_mask(cv, rng, 120, 0.0006, 0.0015, rays=4)
    glow = np.clip(0.55 * streak + 0.9 * spe, 0.0, 1.0).astype(np.float32)
    fine = _pixel_noise(rng, cv.h, cv.w, max(0.8, cv.w / 1500.0))
    return Overlay(recolor=recolor, glow=glow, glow_col="#FFFFFF", glow_amt=0.30,
                   weave=fine, weave_hi=0.0, weave_lo=0.0, motif=None)


def _dress_satin_plain(cv: Canvas, rec: Recipe) -> Overlay:
    """无滚边的暗缎（鞋后结缎带、腿环缎带）：垂坠柔褶、宽缎光、斜纹、同色星网提花与少量金/银星屑。"""
    rng = np.random.default_rng(cv.seed + 141)
    u, v = cv.u1, cv.v1
    f = _folds(cv, [(3.6, 0.5, 1.0), (6.4, -0.3, 0.55), (2.7, 0.9, 0.5), (9.7, 0.3, 0.24)])
    _folds_apply(cv, f, depth=0.12, light=0.08)
    sheen = (0.5 + 0.5 * np.cos(TAU * (2.4 * v + 0.3 * np.sin(TAU * (u * 1.3 + 0.2))))) ** 3
    cv.s.light[:] = np.maximum(cv.s.light, (0.10 * sheen).astype(np.float32))
    for su, sv, sr in ((0.28, 0.40, 0.0024), (0.72, 0.62, 0.0019), (0.50, 0.26, 0.0015)):
        cv.star(su, sv, sr, rays=8, pal=GOLD_SOFT if sr > 0.002 else SILVER, metal=1.0,
                rot=float(rng.uniform(-0.25, 0.25)))
    for _ in range(12):
        cv.star(float(rng.uniform(0.06, 0.94)), float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.0010, 0.0016)),
                rays=4, pal=SILVER if rng.random() < 0.6 else GOLD_SOFT, metal=1.0)
    weave = twill_field(u, v, 96, 118, 1.0, 0.5)
    net = diamond_net(cv.w, cv.h, 13, 1.05)
    stars = _star_jacquard(cv, 4, 5, 0.036 * cv.w, 0.020 * cv.w, seed=45, sparkle=70)
    motif = np.clip(0.50 * net + 0.82 * stars, 0.0, 1.0).astype(np.float32)
    return Overlay(
        hi=mix_hex(rec.base, "#C7C0FF", 0.60), lo=mix_hex(rec.base, rec.shade, 0.78),
        weave=weave, weave_hi=0.52, weave_lo=0.36,
        motif=motif, motif_hi=mix_hex(rec.base, "#BBB4FF", 0.54), motif_amp=0.32,
    )


def _dress_welt(cv: Canvas, rec: Recipe) -> Overlay:
    """玫粉沿条：横向缎光、细斜纹、星尘微闪。"""
    rng = np.random.default_rng(cv.seed + 131)
    u, v = cv.u1, cv.v1
    sheen = (0.5 + 0.5 * np.cos(TAU * (2.4 * v + 0.3 * np.sin(TAU * u * 1.5)))) ** 3
    cv.s.light[:] = np.maximum(cv.s.light, (0.11 * sheen).astype(np.float32))
    weave = twill_field(u, v, 68, 78, 1.0, 0.4)
    spe = _speck_mask(cv, rng, 60, 0.0007, 0.0014, rays=4)
    return Overlay(
        hi="#FFF2FB", lo=mix_hex(rec.base, rec.shade, 0.8),
        weave=weave, weave_hi=0.45, weave_lo=0.32,
        glow=spe, glow_col="#FFFFFF", glow_amt=0.55,
    )


def _dress_lilac_lining(cv: Canvas, rec: Recipe) -> Overlay:
    """裙里/衬裙里布：淡紫平纹 + 柔褶。"""
    return _dress_lining(cv, rec, light=True)


DRESSERS: Final[dict[str, Any]] = {
    "midnight": _dress_midnight, "ivory": _dress_ivory, "orchid": _dress_orchid, "sky": _dress_sky,
    "lilac": _dress_lilac, "lining_dark": lambda cv, rec: _dress_lining(cv, rec, light=False),
    "lilac_lining": _dress_lilac_lining, "lining_light": lambda cv, rec: _dress_lining(cv, rec, light=True),
    "flounce": _dress_flounce, "flounce_under": _dress_flounce,
    "night_gradient": _dress_night_gradient, "orchid_gradient": _dress_orchid_gradient,
    "knit": _dress_knit, "cuff": _dress_cuff, "leather": _dress_leather, "strap": _dress_strap,
    "opal": _dress_opal, "welt": _dress_welt, "satin_plain": _dress_satin_plain,
}


# ---------------------------------------------------------------------------------------- 着色合成与落盘
def _ramps(rec: Recipe) -> tuple[list[tuple[float, str]], list[tuple[float, str]]]:
    if rec.dip is not None:
        b0, s0 = rec.dip[1], rec.dip[2]
    else:
        b0, s0 = rec.base, rec.shade
    lit = [
        (0.00, b0),
        (0.30, mix_hex(b0, s0, 0.30)),
        (0.68, mix_hex(b0, s0, 0.62)),
        (1.15, mix_hex(b0, s0, 0.92)),
        (1.60, mix_hex(s0, "#0E0A22", 0.18)),
    ]
    shd = [
        (0.00, mix_hex(b0, s0, 0.24)),
        (0.40, mix_hex(b0, s0, 0.60)),
        (0.90, s0),
        (1.45, mix_hex(s0, "#0E0A22", 0.28)),
        (1.95, mix_hex(s0, "#0E0A22", 0.55)),
    ]
    return lit, shd


def _apply_overlay(cs: np.ndarray, cv: Canvas, ov: Overlay, rec: Recipe, strength: float = 1.0) -> np.ndarray:
    """把基布织纹/提花/渐变叠加到 Sheet.paint 的颜色图上（只动布料像素）。"""
    s = cv.s
    cs = np.asarray(cs, dtype=np.float32).copy()
    cm = np.clip(1.0 - s.a, 0.0, 1.0).astype(np.float32)
    cm3 = cm[..., None]
    basis: np.ndarray = rgb(rec.base).reshape(1, 1, 3)
    if ov.recolor is not None:
        rc = np.asarray(ov.recolor, dtype=np.float32)
        if rc.ndim == 2:
            rc = rc[:, None, :]
        ref = rgb(rec.base if rec.dip is None else rec.dip[1]).reshape(1, 1, 3)
        ratio = np.clip(cs / np.maximum(ref, 0.05), 0.25, 1.50).astype(np.float32)
        new = np.clip(rc * ratio, 0.0, 1.0).astype(np.float32)
        cs = cs * (1.0 - cm3) + new * cm3
        basis = rc if (rc.shape[0] == cs.shape[0] and rc.shape[1] == cs.shape[1]) else np.broadcast_to(rc, cs.shape).astype(np.float32)
        del new, ratio
    rel = np.clip(cs / np.maximum(basis, 0.05), 0.30, 1.35).astype(np.float32)
    if ov.weave is not None:
        w = ov.weave
        if ov.hi is not None and ov.weave_hi > 0:
            coef = (np.clip(w, 0.0, 1.0) * np.float32(ov.weave_hi * strength)).astype(np.float32)[..., None] * rel * cm3
            cs += (rgb(ov.hi).reshape(1, 1, 3) - basis) * coef
            del coef
        if ov.lo is not None and ov.weave_lo > 0:
            coef = (np.clip(-w, 0.0, 1.0) * np.float32(ov.weave_lo * strength)).astype(np.float32)[..., None] * rel * cm3
            cs += (rgb(ov.lo).reshape(1, 1, 3) - basis) * coef
            del coef
    if ov.motif is not None and ov.motif_amp > 0:
        col = rgb(ov.motif_hi or ov.hi or rec.highlight).reshape(1, 1, 3)
        coef = (ov.motif * np.float32(ov.motif_amp * strength)).astype(np.float32)[..., None] * rel * cm3
        cs += (col - basis) * coef
        del coef
    if ov.dark is not None and ov.dark_amt > 0:
        factor = 1.0 - np.clip(ov.dark_amt * strength * ov.dark * cm, 0.0, 0.7)
        cs *= factor[..., None].astype(np.float32)
    if ov.shadow is not None and ov.shadow_amt > 0:
        k = np.clip(ov.shadow * np.float32(ov.shadow_amt * strength) * cm, 0.0, 0.9)
        cs += (rgb(ov.shadow_col).reshape(1, 1, 3) - cs) * k[..., None].astype(np.float32)
    if ov.glow is not None and ov.glow_amt > 0:
        cs += rgb(ov.glow_col).reshape(1, 1, 3) * (ov.glow * np.float32(ov.glow_amt * strength) * cm).astype(np.float32)[..., None]
    np.clip(cs, 0.0, 1.0, out=cs)
    return cs


def _calibrate(cs: np.ndarray, mask: np.ndarray, target_hex: str, tol: float = 0.075) -> tuple[np.ndarray, tuple[float, float, float]]:
    target = rgb(target_hex)
    # 给最亮处留 3.5% 余量：白布的亮部一旦贴顶 1.0，褶皱与织纹就被裁平了。
    headroom = min(1.0, 0.965 / max(float(target.max()), 1e-6))
    tgt = target * headroom
    w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    luma = cs @ w
    m = mask if bool(mask.any()) else np.ones_like(mask, dtype=bool)
    tl = float(tgt @ w)
    lo, hi = 1.0 - tol, 1.0 + tol
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        val = float(np.clip(luma[m] * mid, 0.0, 1.0).mean())
        if val < tl:
            lo = mid
        else:
            hi = mid
    gain = np.float32(0.5 * (lo + hi))
    mean_before = cs[m].mean(0)
    cs *= gain
    np.clip(cs, 0.0, 1.0, out=cs)
    return np.array([gain, gain, gain], dtype=np.float32), (float(mean_before[0]), float(mean_before[1]), float(mean_before[2]))


# 贴图缓存版本：只在改动画法/配方语义时手动递增；不把整个源文件字节加进缓存键，
# 否则文档/无关编辑会让预热的缓存全部失效（集成构建会现场重画）。
TEX_VERSION: Final[str] = "pv6-tex-08"


def engine_hash() -> str:
    h = hashlib.md5()
    h.update(TEX_VERSION.encode("ascii"))
    h.update(Path(stitch.__file__).read_bytes())
    return h.hexdigest()[:10]


def _safe(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "_-") else "_" for c in name).lower()


def _mean_of(cs: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    m = cs[mask].mean(0) if bool(mask.any()) else cs.reshape(-1, 3).mean(0)
    return float(m[0]), float(m[1]), float(m[2])


def paint_recipe(rec: Recipe, out_dir: str | Path | None = None, force: bool = False) -> dict[str, Any]:
    """生成（或复用缓存）一件配方的三张图并返回元数据。缓存键含配方与引擎源码哈希。"""
    out = Path(out_dir) if out_dir is not None else TEX_DIR
    out.mkdir(parents=True, exist_ok=True)
    import dataclasses
    meta = dataclasses.asdict(rec)
    meta["extra"] = [[k, v] for k, v in rec.extra]
    key = hashlib.md5((json.dumps(meta, sort_keys=True, ensure_ascii=False, default=str) + engine_hash()).encode("utf-8")).hexdigest()[:12]
    stem = f"pv6_{_safe(rec.name)}_{key}"
    lit_p = out / f"{stem}_l.png"
    shd_p = out / f"{stem}_s.png"
    h_p = out / f"{stem}_h.png"
    meta_p = out / f"{stem}.json"
    need = [lit_p, shd_p] + ([h_p] if rec.relief else [])
    if not force and all(p.exists() for p in need) and meta_p.exists():
        info = json.loads(meta_p.read_text(encoding="utf-8"))
        info["cached"] = True
        return info
    t0 = time.time()
    dresser = DRESSERS.get(rec.style)
    if dresser is None:
        raise RecipeError(f"no dresser for style {rec.style!r}")
    cv = Canvas(rec.size, rec.size, seed=rec.seed + 1, wrap=True)
    ov = dresser(cv, rec)
    s = cv.s
    lit_ramp, shd_ramp = _ramps(rec)
    light_lit = mix_hex(rec.base if rec.dip is None else rec.dip[1], "#FFFFFF", 0.62)
    light_shd = mix_hex(rec.base if rec.dip is None else rec.dip[1], "#FFFFFF", 0.34)
    ink = rec.ink if rec.dip is None else mix_hex(rec.dip[0], "#0C0A1E", 0.4)
    sew_shd = (0.70, 0.60, 0.70) if hex_luma(rec.base) < 0.5 else (0.82, 0.76, 0.84)
    cs_lit = s.paint(lit_ramp, light_lit, ink, ao=0.58, cast=0.42, sewn=0.78)
    cs_lit = _apply_overlay(cs_lit, cv, ov, rec, 1.0)
    cs_shd = s.paint(shd_ramp, light_shd, ink, shade=sew_shd, ao=0.50, cast=0.22, sewn=0.78)
    cs_shd = _apply_overlay(cs_shd, cv, ov, rec, 0.72)
    cloth_mask = (s.a < 0.35) & (s.me < 0.35)
    gains = {"lit": [1.0, 1.0, 1.0], "shd": [1.0, 1.0, 1.0]}
    if ov.recolor is None:
        g, _ = _calibrate(cs_lit, cloth_mask, rec.base)
        gains["lit"] = [float(v) for v in g]
        g2, _ = _calibrate(cs_shd, cloth_mask, mix_hex(rec.base, rec.shade, 0.86), tol=0.10)
        gains["shd"] = [float(v) for v in g2]
    alpha = np.clip(1.0 - s.me * s.a, 0.0, 1.0).astype(np.float32)
    stitch.save_rgb(str(lit_p), cs_lit, alpha)
    stitch.save_rgb(str(shd_p), cs_shd, alpha)
    relief_range = None
    if rec.relief:
        hh = s.height()
        relief_range = [float(hh.min()), float(hh.max())]
        stitch.save_h(str(h_p), hh)
        del hh
    lit_mean = _mean_of(cs_lit, cloth_mask)
    shd_mean = _mean_of(cs_shd, cloth_mask)
    info: dict[str, Any] = {
        "name": rec.name, "style": rec.style, "part": rec.part, "base": rec.base, "shade": rec.shade,
        "size": rec.size, "seed": rec.seed, "relief": bool(rec.relief), "dip": list(rec.dip) if rec.dip else None,
        "lit": str(lit_p), "shd": str(shd_p), "height": str(h_p) if rec.relief else None,
        "lit_mean": list(lit_mean), "shd_mean": list(shd_mean), "gains": gains,
        "thread_cover": float((s.a > 0.5).mean()), "metal_cover": float((s.me > 0.5).mean()),
        "cloth_cover": float(cloth_mask.mean()), "relief_range": relief_range,
        "seconds": round(time.time() - t0, 2), "cached": False, "key": key,
    }
    meta_p.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def contact_sheet(infos: list[dict[str, Any]], path: str | Path, tile: int = 512, cols: int = 4, suffix: str = "lit") -> str:
    """把若干 lit/shd 颜色图拼成审阅 sheet（只用于本地冷测预览）。"""
    from PIL import ImageDraw
    key = "lit" if suffix == "lit" else "shd"
    rows = (len(infos) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 22)), (24, 22, 34))
    dr = ImageDraw.Draw(sheet)
    for k, info in enumerate(infos):
        im = Image.open(info[key]).convert("RGB")
        if suffix == "height" and info.get("height"):
            im = Image.open(info["height"]).convert("RGB")
        im = im.resize((tile, tile), Image.Resampling.LANCZOS)
        x, y = (k % cols) * tile, (k // cols) * (tile + 22)
        sheet.paste(im, (x, y))
        label = f"{info['name']} [{info['style']}] {info['size']}"
        dr.text((x + 6, y + tile + 4), label[:70], fill=(236, 230, 250))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(p, compress_level=4)
    return str(p)


def _cli() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Gemini V6 cloth texture painter")
    ap.add_argument("--names", required=True, help="comma separated material names")
    ap.add_argument("--out", default=str(TEX_DIR))
    ap.add_argument("--sheet", default="")
    ap.add_argument("--size", type=int, default=0)
    ap.add_argument("--hero", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--tile", type=int, default=512)
    args = ap.parse_args()
    names = [n for n in args.names.split(",") if n]
    infos = []
    for nm in names:
        rec = recipe_for(nm, {}, size=args.size or None, hero=args.hero)
        if rec is None:
            print(f"SKIP {nm}")
            continue
        info = paint_recipe(rec, args.out, args.force)
        print(json.dumps({k: info[k] for k in ("name", "style", "part", "size", "seconds", "cached", "lit_mean", "shd_mean", "thread_cover", "metal_cover")}, ensure_ascii=False))
        infos.append(info)
    if args.sheet and infos:
        print("SHEET", contact_sheet(infos, args.sheet, args.tile, args.cols))


if __name__ == "__main__":
    _cli()

__all__ = [
    "CANVAS", "TEX_DIR", "PAINT_ROOT", "KNOWN", "DIPS", "Recipe", "Overlay", "Canvas", "recipe_for",
    "paint_recipe", "contact_sheet", "engine_hash", "infer_style", "DRESSERS",
]
