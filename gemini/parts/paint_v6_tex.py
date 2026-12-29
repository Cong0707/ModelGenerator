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
- 缓存键含配方、版本、针线笔刷、通用画师与本文件内容；调画稿后自动重画，不靠手动改版。
- 柔和褶皱 AO：每类布料有各自的垂坠/聚褶/张力场，写入 Sheet.tone/light（同 top_tex.Fold/Gleam 语言）。

数值依据
--------
- CANVAS = 0.24 “UV 米”：把 0..1 的 UV 视为约 24 cm 见方的布面，2K 时 1 px ≈ 0.117 mm、
  4K 时 ≈ 0.059 mm；针脚/绞绳宽度 0.5–2.4 mm，与上游 top_paint 的缝线尺度一致。
- 斜纹密度 nu≈96–130 条/UV、针织 72 纵行×96 横列、袜口 24 罗纹直接对齐 gemini_shoes 的 cos(24a) 压褶。
- 褶皱场：3–6 个不可公度频率的波叠加（k_u 3..11，k_v 0.3..2.2，幅值 1/k），避免机械重复。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Final

import numpy as np
from PIL import Image

from common import fabric_paint as fabric, stitch
from common.fabric_paint import (
    diamond_net, folds as _folds, gather_field as _gather_field, hex_luma, hsv as _hsv,
    light_folds as _folds_apply, mix_hex, pixel_noise as _pixel_noise, plain_field, rgb,
    scallop_band, scale_hex, tohex, twill_field,
)
from common.stitch import BEAD, Thread, ss as _smooth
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


def cloth_part(name: str, *, explicit: bool = False) -> str:
    """Resolve the UV convention. A forced material may fall outside the auto-painted list."""
    k = name.lower()
    for prefix, part in (("gm_top_", "top"), ("gm_sleeve_", "sleeve"), ("gemsk_", "skirt")):
        if k.startswith(prefix):
            return part
    if not explicit and k.startswith("gm_ribbon_"):
        return "ribbon"
    if "platform" in k:
        return "platform"
    if "sock" in k or "lining" in k or (explicit and "legwarmer" in k):
        return "sock"
    if "strap" in k or (explicit and ("band" in k or "garter" in k or k.startswith("gem_thigh_"))):
        return "band"
    return "shoe"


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
    if "twilight" in suf or "lunarsilk" in suf:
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
    if "lilac" in suf:
        return "lilac"
    if any(t in suf for t in ("sky", "periwinkle", "blue")):
        return "sky"
    if any(t in suf for t in ("ivory", "white", "pearl", "blouse", "sock", "cream", "organza")):
        return "ivory"
    if any(t in suf for t in ("midnight", "navy", "binding", "night", "dark", "indigo")):
        return "midnight"
    # 新布料名没有已知词元时按色相、饱和度和亮度归类。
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


# 主布面族和额外画法均为 2K；保留旧画稿对主布面集合的查询。
MAIN_STYLES: Final[frozenset[str]] = frozenset({
    "midnight", "ivory", "orchid", "sky", "flounce", "flounce_under", "night_gradient", "orchid_gradient",
    "knit", "cuff", "leather", "strap",
})
# 画法修订作为配方的一部分，和画师源码一起参与缓存键。
STYLE_REV: Final[dict[str, int]] = {
    "leather": 1, "knit": 1, "cuff": 1, "flounce": 1, "flounce_under": 1, "ivory": 1, "sky": 1,
}


def recipe_for(name: str, colors: dict[str, tuple[str, str]], *, size: int | None = None, hero: bool = False) -> Recipe | None:
    """按主材质名生成配方；None = 不接管（金属/珠宝/未知）。colors 是运行时从 TOON 节点读到的 (base, shade)。"""
    if _skip_name(name):
        return None
    k = name.lower()
    part = cloth_part(k)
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


# 布面尺寸与针线选色属于画稿；珠点和星菱是亮丝，只有绞绳写金属掩码。
class Canvas(fabric.WovenUV):
    span = CANVAS
    seam = "#F3D8AF"
    piping = CHAMPAGNE
    beads = BEAD
    inset = GOLD_SOFT
    reflective = False

    def night_border(self, part: str) -> None:
        if part == "top":
            runs, studs, n, sides, w = (0.034, 0.052, 0.948, 0.966), (0.043, 0.957), 40, (0.010, 0.990), 0.00058
        elif part == "sleeve":
            runs, studs, n, sides, w = (0.045, 0.933, 0.953), (0.943,), 48, (0.012, 0.988), 0.00058
        else:
            runs, studs, n, sides, w = (0.040, 0.058, 0.940, 0.962), (0.049,), 44, (0.012, 0.988), 0.00062
        self.border(runs, "#F5D9AD", (0.0023, 0.00105, 0.00062), beads=studs,
                    bead_size=(n, 0.0018), pal=CHAMPAGNE, sides=sides, side_width=w)

    def bright_dust(self, rng, count, sizes, weights, cutoff, gold, turn) -> None:
        for _ in range(count):
            u, v = float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.08, 0.92))
            r = float(rng.choice(sizes, p=weights))
            self.star(u, v, r, rays=8 if r > cutoff else 4, pal=GOLD_SOFT if rng.random() < gold else SILVER,
                      rot=float(rng.uniform(-turn, turn)))

    def night_jacquard(self, mesh, radii, seed, sparkle, blend):
        net = diamond_net(self.w, self.h, *mesh)
        stars = _star_jacquard(self, 4, 5, radii[0] * self.w, radii[1] * self.w, seed=seed, sparkle=sparkle)
        return np.clip(blend[0] * net + blend[1] * stars, 0.0, 1.0).astype(np.float32)


@dataclass(slots=True)
class Overlay(fabric.Layers):
    shadow_col: str = "#B7A9CE"
    glow_col: str = "#FFFFFF"
    contrast: float = 1.0


def _lace_hem(cv: Canvas, y_top: float, y_base: float, depth: float, scallops: int, eye_v: float, eye_r: float,
              mesh: int = 44) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """扇形蕾丝花边带叠加层 -> (motif, dark, glow)。镂空孔用同色系加深模拟透底（不依赖透明排序）。"""
    band, edge = scallop_band(cv, y_top, y_base, scallops, depth)
    net = diamond_net(cv.w, cv.h, mesh, 0.085, relative=True)
    hole, ring, ring2, petal = fabric.eyelets(
        cv, scallops, eye_v, eye_r, opening=(0.50, 0.74), inner=(0.88, 0.15),
        outer=(1.24, 0.085, 0.62), petals=6, fringe=(1.52, 0.22),
    )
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
        sp = cv.dust(rng, sparkle, (0.0009, 0.0022), rays=4, v_bounds=(0.02, 0.98), rotation=(-0.3, 0.3))
        np.maximum(out, sp, out=out)
    return out


# ---------------------------------------------------------------------------------------- 各画法族
def _dress_midnight(cv: Canvas, rec: Recipe) -> Overlay:
    """深靛蓝缎：垂坠柔褶、宽缎光、满幅斜纹星空暗提花、稀疏亮丝星屑、香槟金双行缝迹/珠点。"""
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
    fabric.cosine_sheen(cv.s, 2.3 * u + 0.16 * v + 0.05 * np.sin(TAU * 1.7 * v), 3, 0.085)
    if part == "skirt":
        cv.s.light[:] = np.maximum(cv.s.light, (0.070 * _smooth(0.925, 1.0, v)).astype(np.float32))
    elif part == "sleeve":
        cv.s.tone[:] = np.clip(cv.s.tone + 0.10 * _smooth(0.85, 1.0, v), 0.0, 1.35)
        cv.s.light[:] = np.maximum(cv.s.light, (0.06 * _smooth(0.94, 1.0, v)).astype(np.float32))
    # 金线缝迹：上下边各两行 + 珠点
    cv.night_border(part)
    # 手放主星 + 固定种子亮丝微星
    hero = [(0.30, 0.36, 0.0030), (0.70, 0.64, 0.0024), (0.52, 0.30, 0.0018)] if part != "top" else [(0.28, 0.40, 0.0028), (0.72, 0.62, 0.0022)]
    for su, sv, sr in hero:
        cv.star(su, sv, sr, rays=8, pal=GOLD_SOFT, metal=1.0, rot=0.05)
    spots = 26 if part != "skirt" else 20
    cv.bright_dust(rng, spots, [0.0010, 0.0013, 0.0017, 0.0023], [0.44, 0.30, 0.19, 0.07], 0.00135, 0.62, 0.35)
    # 叠加层：斜纹 + 菱形纱网 + 星空提花 + 微尘
    weave = twill_field(u, v, 112, 136, 1.0, 0.4)
    motif = cv.night_jacquard((12, 1.15), (0.040, 0.024), 2, 90, (0.58, 0.86))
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
        fabric.cosine_sheen(cv.s, 2.6 * u + 0.3 * v + 0.06 * np.sin(TAU * 1.3 * v), 3, 0.06)
        cv.s.tone[:] = np.clip(cv.s.tone + 0.12 * _smooth(0.90, 1.0, v), 0.0, 1.35)
    else:
        f = _folds(cv, [(4.0, 0.5, 1.0), (6.3, -0.35, 0.55), (2.3, 0.85, 0.5)])
        _folds_apply(cv, f, depth=0.15, light=0.10)
    motif_scatter = np.zeros((cv.h, cv.w), dtype=np.float32)
    dark = np.zeros((cv.h, cv.w), dtype=np.float32)
    glow = np.zeros((cv.h, cv.w), dtype=np.float32)
    if lace_hem:
        # 金线针迹双行 + 珍珠钉线
        cv.border((0.872, 0.889), "#EFD3A9", (0.0022, 0.0011, 0.00056),
                  beads=(0.905,), bead_size=(40, 0.0017), pal=PEARL_LIGHT)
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
    fabric.cosine_sheen(cv.s, 1.85 * v + 0.20 * np.sin(TAU * u) + 0.06 * np.sin(TAU * 2.0 * u), 4, 0.105)
    cv.border((0.112, 0.142, 0.858, 0.888), "#F8DFB6", (0.0024, 0.0011, 0.00062))
    cv.cord_h(0.065, w=0.0020, pal=CHAMPAGNE)
    cv.cord_h(0.935, w=0.0020, pal=CHAMPAGNE)
    # 腰封中线星链：大八芒星与小菱形交替，间隔珠点
    cv.chain(9, 0.5, (0.0028, CHAMPAGNE), (0.0034, 0.0019, CHAMPAGNE))
    cv.bead_h(0.5, 1.0 / 36.0, r=0.0012, pal=BEAD, phase=0.5)
    # 端头另有小星点缀（避开中线带）
    cv.scatter(rng, 10, (0.05, 0.95), (0.19, 0.81), (0.0010, 0.0016), GOLD_SOFT, avoid=(0.5, 0.05, 0.09))
    weave = twill_field(u, v, 86, 98, -1.0, 0.7)
    # 人字暗提花：v 向锯齿线族
    chev = fabric.chevron(u, v, (8.0, 7.0), 1.8, 0.35, 0.085, 0.55, reverse=0.11)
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
    fabric.cosine_sheen(cv.s, 2.1 * u + 0.9 * v + 0.06 * np.sin(TAU * 1.6 * v), 3, 0.095)
    runs = {"top": (0.038, 0.056, 0.944, 0.962), "sleeve": (0.045, 0.94, 0.958)}
    bead_rows = {"top": (0.047,), "sleeve": (0.95,)}
    cv.border(runs.get(part, (0.042, 0.952)), "#F7F2FF", (0.0022, 0.0011, 0.00056),
              beads=bead_rows.get(part, ()), bead_size=(44, 0.0016), pal=PEARL_LIGHT)
    for su, sv, sr in ((0.30, 0.42, 0.0026), (0.70, 0.66, 0.0021), (0.50, 0.24, 0.0016)):
        cv.star(su, sv, sr, rays=8, pal=SILVER if sr < 0.0022 else GOLD_SOFT, metal=1.0)
    cv.scatter(rng, 16, (0.06, 0.94), (0.1, 0.9), (0.0010, 0.0017), SILVER)
    weave = twill_field(u, v, 104, 128, 1.0, 1.1)
    motif = cv.night_jacquard((13, 1.1), (0.036, 0.020), 12, 80, (0.50, 0.82))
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
        cv.border((0.035, 0.965), "#F5DAB3", (0.0022, 0.0011, 0.00056))
    weave = (0.80 * rib + 0.22 * twill_field(u, v, 60, 74, 1.0, 0.3)).astype(np.float32)
    stars = _star_jacquard(cv, 4, 5, 0.030 * cv.w, 0.017 * cv.w, seed=15, sparkle=40)
    return Overlay(
        hi=mix_hex(rec.base, "#FFF4FF", 0.66), lo=mix_hex(rec.base, rec.shade, 0.80),
        weave=weave, weave_hi=0.42, weave_lo=0.30,
        motif=stars, motif_hi=mix_hex(rec.base, "#FFF0FF", 0.60), motif_amp=0.26,
    )


def _dress_lining(cv: Canvas, rec: Recipe) -> Overlay:
    """里布：低对比平纹 + 柔褶，不抢主布。"""
    light = rec.style in {"lilac_lining", "lining_light"}
    u, v = cv.u1, cv.v1
    f = _folds(cv, [(4.4, 0.4, 1.0), (6.9, -0.28, 0.55), (2.6, 0.78, 0.5)])
    _folds_apply(cv, f, depth=0.11, light=0.06)
    weave = plain_field(u, v, 84, 98, 0.4)
    return Overlay(
        hi=mix_hex(rec.base, "#FFFFFF", 0.42 if light else 0.30), lo=mix_hex(rec.base, rec.shade, 0.78),
        weave=weave, weave_hi=0.36, weave_lo=0.28,
    )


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
        cv.border((0.872, 0.889), "#F3DAB4", (0.0022, 0.0011, 0.00054),
                  beads=(0.905,), bead_size=(44, 0.0016), pal=PEARL_LIGHT)
        lm, ld, lg = _lace_hem(cv, 0.920, 0.946, 0.040, 12, 0.967, 0.0105, mesh=54)
    else:
        cv.border((0.842, 0.860), "#F3DAB4", (0.0023, 0.0011, 0.00056),
                  beads=(0.881,), bead_size=(44, 0.0017), pal=PEARL_LIGHT)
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
    recolor = fabric.gradient(cv.v1[:, 0], (0.0, 0.46, 0.77, 1.0), rec.dip)[:, None, :]
    f = _folds(cv, [(5.6, 0.25, 1.0), (8.7, -0.18, 0.55), (3.2, 0.52, 0.5), (11.8, 0.36, 0.24)])
    _folds_apply(cv, f, depth=0.12, light=0.09)
    fabric.cosine_sheen(cv.s, 2.1 * u + 0.2 * v + 0.05 * np.sin(TAU * 1.9 * v), 3, 0.10)
    cv.s.light[:] = np.maximum(cv.s.light, (0.085 * _smooth(0.92, 1.0, v)).astype(np.float32))
    cv.night_border("skirt")
    for su, sv, sr in ((0.32, 0.38, 0.0032), (0.68, 0.60, 0.0026), (0.50, 0.28, 0.0019), (0.42, 0.78, 0.0022)):
        cv.star(su, sv, sr, rays=8, pal=GOLD_SOFT, metal=1.0, rot=0.04)
    cv.bright_dust(rng, 26, [0.0010, 0.0014, 0.0019, 0.0025], [0.42, 0.30, 0.20, 0.08], 0.0014, 0.55, 0.3)
    weave = twill_field(u, v, 110, 134, 1.0, 0.9)
    motif = cv.night_jacquard((12, 1.15), (0.042, 0.024), 31, 100, (0.55, 0.88))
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
    recolor = fabric.gradient(cv.v1[:, 0], (0.0, 0.46, 0.77, 1.0), rec.dip)[:, None, :]
    f = _folds(cv, [(3.2, 0.8, 1.0), (5.4, -0.4, 0.55), (8.1, 0.3, 0.34)])
    _folds_apply(cv, f, depth=0.12, light=0.09)
    fabric.cosine_sheen(cv.s, 1.9 * v + 0.25 * np.sin(TAU * u * 1.2), 4, 0.11)
    cv.border((0.045, 0.063, 0.937, 0.955), "#F8DFB6", (0.0023, 0.00105, 0.00060))
    cv.sew_h(0.50, col="#F3D3A6", on=0.0018, off=0.0050, w=0.00052)
    cv.chain(8, 0.5, (0.0026, CHAMPAGNE), (0.0032, 0.0018, CHAMPAGNE))
    cv.scatter(rng, 22, (0.05, 0.95), (0.1, 0.9), (0.0010, 0.0022), GOLD_SOFT, ray_chance=0.6)
    weave = twill_field(u, v, 88, 100, -1.0, 0.2)
    chev = fabric.chevron(u, v, (8.0, 7.0), 1.8, 0.35, 0.085, 0.42)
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
    cv.border((0.255, 0.290, 0.710, 0.745), "#F6DBB0", (0.0023, 0.00105, 0.00058))
    cv.chain(4, 0.5, (0.0030, CHAMPAGNE), (0.0030, 0.0017, CHAMPAGNE), interleave=True)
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
    cv.border((0.946, 0.964), "#E8C79B", (0.0022, 0.00105, 0.00056),
              beads=(0.955,), bead_size=(40, 0.0014), pal=CHAMPAGNE)
    cv.star(0.5, 0.50, 0.0020, rays=8, pal=SILVER, metal=1.0)
    cv.star(0.28, 0.34, 0.0015, rays=4, pal=GOLD_SOFT, metal=1.0)
    cv.star(0.72, 0.72, 0.0015, rays=4, pal=GOLD_SOFT, metal=1.0)
    motif = cv.night_jacquard((16, 0.9), (0.026, 0.015), 41, 40, (0.38, 0.62))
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
    fabric.cosine_sheen(cv.s, 2.9 * u + 0.35 * np.sin(TAU * (v + 0.15)), 3, 0.10)
    cv.s.tone[:] = np.clip(cv.s.tone + 0.09 * _smooth(0.13, 0.0, v) + 0.09 * _smooth(0.87, 1.0, v), 0.0, 1.35)
    cv.cord_h(0.055, w=0.0020, pal=CHAMPAGNE)
    cv.cord_h(0.945, w=0.0020, pal=CHAMPAGNE)
    cv.border((0.125, 0.155, 0.845, 0.875), "#F8DFB6", (0.0023, 0.00105, 0.00058))
    cv.chain(11, 0.5, (0.0026, CHAMPAGNE), (0.0030, 0.0017, GOLD_SOFT))
    cv.bead_h(0.5, 1.0 / 44.0, r=0.0012, pal=BEAD, phase=0.5)
    cv.scatter(rng, 10, (0.04, 0.96), (0.2, 0.8), (0.0010, 0.0015), SILVER, avoid=(0.5, 0.07, 0.12))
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
    spe = cv.dust(rng, 120, (0.0006, 0.0015), rays=4, v_bounds=(0.02, 0.98), rotation=(-0.3, 0.3))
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
    fabric.cosine_sheen(cv.s, 2.4 * v + 0.3 * np.sin(TAU * (u * 1.3 + 0.2)), 3, 0.10)
    for su, sv, sr in ((0.28, 0.40, 0.0024), (0.72, 0.62, 0.0019), (0.50, 0.26, 0.0015)):
        cv.star(su, sv, sr, rays=8, pal=GOLD_SOFT if sr > 0.002 else SILVER, metal=1.0,
                rot=float(rng.uniform(-0.25, 0.25)))
    cv.scatter(rng, 12, (0.06, 0.94), (0.1, 0.9), (0.0010, 0.0016), SILVER, second=(0.6, GOLD_SOFT))
    weave = twill_field(u, v, 96, 118, 1.0, 0.5)
    motif = cv.night_jacquard((13, 1.05), (0.036, 0.020), 45, 70, (0.50, 0.82))
    return Overlay(
        hi=mix_hex(rec.base, "#C7C0FF", 0.60), lo=mix_hex(rec.base, rec.shade, 0.78),
        weave=weave, weave_hi=0.52, weave_lo=0.36,
        motif=motif, motif_hi=mix_hex(rec.base, "#BBB4FF", 0.54), motif_amp=0.32,
    )


def _dress_welt(cv: Canvas, rec: Recipe) -> Overlay:
    """玫粉沿条：横向缎光、细斜纹、星尘微闪。"""
    rng = np.random.default_rng(cv.seed + 131)
    u, v = cv.u1, cv.v1
    fabric.cosine_sheen(cv.s, 2.4 * v + 0.3 * np.sin(TAU * u * 1.5), 3, 0.11)
    weave = twill_field(u, v, 68, 78, 1.0, 0.4)
    spe = cv.dust(rng, 60, (0.0007, 0.0014), rays=4, v_bounds=(0.02, 0.98), rotation=(-0.3, 0.3))
    return Overlay(
        hi="#FFF2FB", lo=mix_hex(rec.base, rec.shade, 0.8),
        weave=weave, weave_hi=0.45, weave_lo=0.32,
        glow=spe, glow_col="#FFFFFF", glow_amt=0.55,
    )


DRESSERS: Final[dict[str, Any]] = {
    "midnight": _dress_midnight, "ivory": _dress_ivory, "orchid": _dress_orchid, "sky": _dress_sky,
    "lilac": _dress_lilac, "lining_dark": _dress_lining,
    "lilac_lining": _dress_lining, "lining_light": _dress_lining,
    "flounce": _dress_flounce, "flounce_under": _dress_flounce,
    "night_gradient": _dress_night_gradient, "orchid_gradient": _dress_orchid_gradient,
    "knit": _dress_knit, "cuff": _dress_cuff, "leather": _dress_leather, "strap": _dress_strap,
    "opal": _dress_opal, "welt": _dress_welt, "satin_plain": _dress_satin_plain,
}
DEFAULT_SIZES: Final[dict[str, int]] = dict.fromkeys(DRESSERS, 2048)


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


# 配方、引擎以及本文件中的布局/色板都决定输出，不借上一次构建的旧图。
TEX_VERSION: Final[str] = "pv6-tex-08"


def engine_hash() -> str:
    h = hashlib.md5()
    h.update(TEX_VERSION.encode("ascii"))
    h.update(stitch.sources(__file__, fabric.__file__, stitch.__file__).encode("utf-8"))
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
    meta = asdict(rec)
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
    reference = rec.base if rec.dip is None else rec.dip[1]
    cs_lit = ov.apply(cs_lit, s.a, rec.base, reference, rec.highlight, 1.0)
    cs_shd = s.paint(shd_ramp, light_shd, ink, shade=sew_shd, ao=0.50, cast=0.22, sewn=0.78)
    cs_shd = ov.apply(cs_shd, s.a, rec.base, reference, rec.highlight, 0.72)
    cloth_mask = (s.a < 0.35) & (s.me < 0.35)
    gains = {"lit": [1.0, 1.0, 1.0], "shd": [1.0, 1.0, 1.0]}
    if ov.recolor is None:
        gains["lit"] = fabric.balance(cs_lit, cloth_mask, rec.base, ceiling=0.965, tolerance=0.075, steps=14)
        gains["shd"] = fabric.balance(cs_shd, cloth_mask, mix_hex(rec.base, rec.shade, 0.86),
                                      ceiling=0.965, tolerance=0.10, steps=14)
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
