"""站立全身参考的多视图投影测量。独立运行，只需 NumPy、OpenCV 和 Pillow。

--sheet 的三幅图从左至右为正、侧、背；也可分别给 --front-img、--side-img、--back-img。
--front-mask 等为原图同尺寸的可见体表二值图；--front-exclude 等为须屏蔽的区域。
--anchors JSON 示例结构：{视图名: {top_y: 顶行, bottom_y: 底行, axis_x: 中轴, knee: 膝行}}。
可选键见 STATIONS，坐标均在输入图上。A/B 仅表示各图内种子处从左到右的轨迹顺序。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


VIEWS = ("front", "side", "back")
LABEL = {"front": "正", "side": "侧", "back": "背"}
# 自顶向下的搜索先验，不是解剖定值，不生成任何长度。可在原图逐项覆写。
STATIONS = {
    "neck_mid": ("颈", .205), "shoulder_top": ("肩", .235), "bust": ("胸", .28),
    "waist": ("腰", .35), "hip": ("髋", .455), "thigh_upper": ("大腿", .555),
    "knee": ("膝", .65), "calf": ("小腿", .73), "ankle": ("踝", .905),
}
LEGS = ("thigh_upper", "knee", "calf", "ankle")
Interval = tuple[int, int]  # 两端均包含
Trace = dict[int, Interval]


def width(span: Interval) -> int:
    return span[1] - span[0] + 1


def mid(span: Interval) -> float:
    return sum(span) / 2


def runs(row: np.ndarray) -> list[Interval]:
    # 零间隙才算相连；不可用闭运算把相邻两条腿接起来。
    ends = np.flatnonzero(np.diff(np.r_[False, row, False])).tolist()
    return [(a, b - 1) for a, b in zip(ends[::2], ends[1::2])]


def load(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def binary(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as im:
        if im.size != shape[::-1]:
            raise ValueError(f"{path.name} 掩码尺寸必须匹配原始输入 {shape[1]}×{shape[0]}，不自动缩放")
        alpha = im.convert("RGBA").getchannel("A")
        channel = alpha if alpha.getextrema()[0] != alpha.getextrema()[1] else im.convert("L")
        return np.asarray(channel) >= 128


def foreground(rgba: np.ndarray) -> tuple[np.ndarray, str]:
    if min(rgba.shape[:2]) < 16:
        raise ValueError("输入分辨率不足")
    border = np.vstack((rgba[0], rgba[-1], rgba[:, 0], rgba[:, -1]))
    if np.median(border[:, 3]) < 128:
        return rgba[:, :, 3] >= 128, "alpha"
    bg = np.median(border[:, :3], axis=0).astype(np.int16)
    noise = np.median(np.max(abs(border[:, :3] - bg), axis=1))
    delta = np.max(abs(rgba[:, :, :3].astype(np.int16) - bg), axis=2)
    return delta > max(18, 4 * noise), "border_contrast"


def panels(rgba: np.ndarray, names: tuple[str, ...]):
    """按连通域分幅；排除文案、空框和小碎片，重叠或缺视图时拒绝猜三等分。"""
    mask, method = foreground(rgba)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    h, w = mask.shape
    found = []
    for i in range(1, n):
        x, y, bw, bh, area = map(int, stats[i])
        if bh >= max(64, h * .27) and bw >= 6 and area > .055 * bw * bh:
            found.append((area, x, y, bw, bh, i))
    found.sort(reverse=True)
    if not found:
        raise ValueError("无法分离全身主体；请使用透明或均匀背景的完整全身图")
    found = [s for s in found if s[0] >= .20 * found[0][0]]
    found.sort(key=lambda s: s[1])
    if len(found) != len(names) or any(a[1] + a[3] > b[1] for a, b in zip(found, found[1:])):
        raise ValueError(f"需 {len(names)} 个独立主体，检出 {len(found)} 个或存在重叠；请分图输入")
    for name, (_, x, y, bw, bh, i) in zip(names, found):
        crop = np.s_[y:y + bh, x:x + bw]
        yield name, (x, y, x + bw, y + bh), labels[crop] == i, method


class View:
    """裁切只用于运算；下游扫描线和所有导出点始终是原图像素。"""

    def __init__(self, name, rgba, box, fg, method, pins, height_m, visible=None, exclude=None):
        self.name, self.box, self.fg, self.pins = name, box, fg, pins
        x, y, xr, yb = box
        self.x, self.y = x, y
        self.rgb = rgba[y:yb, x:xr, :3]
        self.top, self.bottom = pins.get("top_y", y), pins.get("bottom_y", yb - 1)
        self.h = self.bottom - self.top + 1
        if self.h < 64 or self.top < y or self.bottom >= yb:
            raise ValueError(f"{name} 顶底标定必须在主体内，相距至少 64 行")
        self.manual = visible is not None
        self.visible = visible[y:yb, x:xr].copy() if self.manual else None
        self.exclude = exclude[y:yb, x:xr] if exclude is not None else np.zeros_like(fg)
        self.outer = fg & ~self.exclude
        # 暗线包围的高光或内部空白并非外部背景，不能让一截露肤变成双缘完整。
        space = np.pad(~(fg | self.exclude), 1, constant_values=True)
        _, components, _, _ = cv2.connectedComponentsWithStats(space.astype(np.uint8), connectivity=8)
        self.exterior = components[1:-1, 1:-1] == components[0, 0]
        self.mm = height_m * 1000 / self.h if height_m is not None else None
        feet = self.outer[self.row(.89) - y:self.bottom + 1 - y]
        xs = np.nonzero(feet)[1]
        if not len(xs) and "axis_x" not in pins:
            raise ValueError(f"{name} 无足部中轴依据，请提供 axis_x")
        self.axis = pins["axis_x"] if "axis_x" in pins else x + int(np.median(xs))
        if not x <= self.axis < xr:
            raise ValueError(f"{name} 的 axis_x 应位于主体内")
        self.rows = {k: pins.get(k, self.row(f)) for k, (_, f) in STATIONS.items()}
        if any(not self.top <= v <= self.bottom for v in self.rows.values()):
            raise ValueError(f"{name} 标记行不在身高标定范围中")
        self.radius = max(2, round(.008 * self.h))
        self.clipped = (y == 0 and "top_y" not in pins) or (yb == rgba.shape[0] and "bottom_y" not in pins)
        if self.clipped:
            self.mm = None
        self.meta = {
            "image_size_px": [rgba.shape[1], rgba.shape[0]], "bbox_xyxy_exclusive": box,
            "foreground": method, "axis_x": self.axis, "axis_source": "manual" if "axis_x" in pins else "foot_median",
            "top_y": self.top, "bottom_y": self.bottom, "extent_px": self.h, "edge_clipped": self.clipped,
            "extent_source": ["manual" if k in pins else "silhouette" for k in ("top_y", "bottom_y")],
            "mm_per_px": self.mm, "exclude_mask": exclude is not None,
        }

    def row(self, t):
        return self.top + round((self.h - 1) * t)

    def intervals(self, mask, y):
        return [(a + self.x, b + self.x) for a, b in runs(mask[y - self.y])]

    def window(self, y):
        return range(max(self.top, y - self.radius), min(self.bottom, y + self.radius) + 1)

    def to_mm(self, pixels):
        return round(pixels * self.mm, 2) if self.mm is not None and pixels is not None else None

    def open_edges(self, y, span):
        """只有两侧都能接到背景，才具备完整外缘证据。排除区不能充当背景。"""
        row = self.exterior[y - self.y]
        pad = max(2, round(.004 * self.h))
        a, b = span[0] - self.x, span[1] - self.x
        return (a < pad or row[a - pad:a].any(),
                b + pad >= len(row) or row[b + 1:b + 1 + pad].any())


def opponent(rgb):
    a, b, c = (rgb[..., k].astype(np.int16) for k in range(3))
    return a - b, b - c


def learn_visible(view: View):
    """在上部和腿部求共同的非中性主峰，抑制同样出现在头顶的簇。无证据不设预置肤色。"""
    step = 8
    def sample(lo, hi, half):
        cx, radius = view.axis - view.x, round(view.h * half)
        region = np.s_[view.row(lo) - view.y:view.row(hi) - view.y, max(0, cx - radius):cx + radius]
        pixels = view.rgb[region][view.outer[region]]
        u, v = opponent(pixels)
        code = (u // step + 32) * 64 + (v // step + 32)
        counts = np.bincount(code, minlength=4096)
        return counts / max(1, len(code)), pixels, code

    crown, _, _ = sample(0, .075, .10)
    upper, _, _ = sample(.085, .195, .075)
    lower, pixels, code = sample(.54, .79, .13)
    joint = np.minimum(upper, lower) / (1 + 20 * crown)
    # 整体同一材质或头发占主导时，不能只因跨区出现就认作露肤。
    joint[crown >= .5 * np.minimum(upper, lower)] = 0
    for peak in np.argsort(-joint):
        if joint[peak] < .018:
            break
        members = pixels[code == peak]
        if len(members) < 8:
            continue
        u, v = (float(np.median(z)) for z in opponent(members))
        if math.hypot(u, v) >= step:
            return (u, v, float(np.median(members.mean(axis=1))), float(joint[peak]), view.name)
    return None


def segment(view: View, model):
    if view.manual:
        source = "manual"
    elif model is None:
        source = "no_shared_signal"
        view.visible = np.zeros_like(view.fg)
    else:
        u, v, brightness, support, source_view = model
        p, q = opponent(view.rgb)
        dot = p * u + q * v
        norm = u * u + v * v
        mask = (dot > .54 * norm) & (dot < 2.85 * norm) & (abs(p * v - q * u) < .48 * dot)
        light = view.rgb.mean(axis=2)
        mask &= view.outer & (light >= .60 * brightness)
        # 只补被同色包围且仍有同向色差的浅高光。深分界线、透明缝、手工掩码均不得闭合。
        kernel = np.ones((1, 2 * max(1, round(.005 * view.h)) + 1), np.uint8)
        bridge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel, borderValue=0) > 0
        bridge &= (light >= .84 * brightness) & (dot > .18 * norm) & (abs(p * v - q * u) < .90 * dot)
        if view.meta["foreground"] == "alpha":
            bridge &= view.fg
        mask |= bridge & ~view.exclude
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        keep = (stats[:, cv2.CC_STAT_HEIGHT] >= .012 * view.h) & (stats[:, cv2.CC_STAT_AREA] >= .00004 * view.h ** 2)
        keep[0] = False
        view.visible = keep[labels]
        source = "shared_chroma_candidate"
        view.meta.update(tone_source=source_view, tone_joint_support=round(support, 4))
    view.visible &= ~view.exclude
    view.meta["surface_source"] = source
    # 头顶主色带若在外沿或内部重复出现，只从低置信代理剔除，不改写手工体表。
    crown = np.s_[view.top - view.y:view.row(.08) - view.y]
    values = view.rgb[crown][view.outer[crown]]
    if len(values) >= 16:
        u, v = opponent(values)
        a, b = float(np.median(u)), float(np.median(v))
        if math.hypot(a, b) > 8:
            p, q = opponent(view.rgb)
            similar = np.hypot(p - a, q - b) <= .5 * math.hypot(a, b)
            view.outer &= ~(similar & ~view.visible)
    view.outer |= view.visible


def leg_runs(view: View, mask):
    out = {}
    start = min(view.row(.47), min(view.rows[k] for k in LEGS) - 2 * view.radius)
    for y in range(max(view.top, start), view.bottom + 1):
        out[y] = [s for s in view.intervals(mask, y)
                  if max(2, .005 * view.h) <= width(s) <= .14 * view.h
                  and abs(mid(s) - view.axis) <= .155 * view.h]
    return out


def pair_candidates(spans, view):
    for i, a in enumerate(spans):
        for b in spans[i + 1:]:
            # 侧面两腿可投在中轴的同一侧，不能按画面中线硬切。
            if view.name != "side" and not mid(a) < view.axis < mid(b):
                continue
            if min(width(a), width(b)) < .12 * max(width(a), width(b)):
                continue
            yield a, b


def association(prev, nxt, age, h):
    ratio = width(nxt) / width(prev)
    shift = abs(mid(nxt) - mid(prev))
    gate = .40 * width(prev) + max(2, min(age, .028 * h))
    if not .48 <= ratio <= 1.85 or shift > gate:
        return None
    return shift / gate + .7 * abs(math.log(ratio))


def trace_legs(view: View, mask) -> tuple[dict[str, Trace], int | None]:
    """在膝周找多行持续双段，双向一对一匹配。合并、断裂保留为空，决不跨空洞算曲率。"""
    rows = leg_runs(view, mask)
    knee, h = view.rows["knee"], view.h
    options = {1: [], 2: []}
    step = max(1, view.radius // 2)
    for y, spans in rows.items():
        if abs(y - knee) > .105 * h or not spans:
            continue
        candidates = [(s,) for s in spans] + list(pair_candidates(spans, view))
        for candidate in candidates:
            # 多点验证防止把一行的孤立噪声当成第二条腿。
            support = 0
            for dy in (-2 * step, -step, step, 2 * step):
                nearby = rows.get(y + dy, [])
                hits = [{i for i, t in enumerate(nearby) if association(s, t, abs(dy), h) is not None}
                        for s in candidate]
                support += all(hits) and len(set.union(*hits)) >= len(candidate)
            if support < 3:
                continue
            center_error = abs(sum(map(mid, candidate)) / len(candidate) - view.axis)
            score = sum(map(width, candidate)) - center_error - 1.7 * abs(y - knee) + support * step
            options[len(candidate)].append((score, y, candidate))
    tracks = {"A": {}, "B": {}}
    choices = options[2] or options[1]
    if not choices:
        return tracks, None
    _, seed, spans = max(choices)
    initial = dict(zip(tracks, spans))
    for name, s in initial.items():
        tracks[name][seed] = s
    for direction in (-1, 1):
        last = {name: (seed, s) for name, s in initial.items()}
        for y in range(seed + direction, (min(rows) - 1 if direction < 0 else max(rows) + 1), direction):
            edges = []
            for s in rows[y]:
                if sum(s[0] <= mid(t) <= s[1] for _, t in last.values()) > 1:
                    continue
                for name, (py, prev) in last.items():
                    cost = association(prev, s, abs(y - py), h)
                    if cost is None:
                        continue
                    other = last.get("A" if name == "B" else "B")
                    if other and ((mid(s) >= mid(other[1])) if name == "A" else (mid(s) <= mid(other[1]))):
                        continue
                    edges.append((cost, name, s))
            taken = set()
            for _, name, s in sorted(edges):
                if s not in taken and y not in tracks[name]:
                    tracks[name][y] = s
                    last[name] = y, s
                    taken.add(s)
    return tracks, seed


def estimate_knee(view: View, tracks):
    """在邻接的上下段都起伏时用宽度谷定位，否则只保留标明为先验的搜索带。"""
    y0 = view.rows["knee"]
    if "knee" in view.pins:
        return y0, "manual"
    candidates = []
    span = max(4, round(.048 * view.h))
    for name, trace in tracks.items():
        for y in sorted(trace):
            reach = span + view.radius
            if abs(y - y0) > span or any(i not in trace for i in range(y - reach, y + reach + 1)):
                continue
            before, at, after = [median(width(trace[i]) for i in view.window(j)) for j in (y - span, y, y + span)]
            prominence = min(before, after) - at
            if prominence >= max(1, at * .025):
                candidates.append((prominence - .08 * abs(y - y0), y, name))
    if candidates:
        _, y, name = max(candidates)
        return y, "inferred_valley_" + name
    return y0, "inferred_search_band"


def center_line(view: View, y: int, mask):
    # 有发束/上肢挡住中轴时不跨段拼接肩宽。过宽的相连段连外轮廓代理也不用。
    valid = [s for s in view.intervals(mask, y) if s[0] <= view.axis <= s[1]
             and max(2, .009 * view.h) <= width(s) <= .32 * view.h]
    return valid[0] if valid else None


def band(view: View, trace: Trace, center: int, surface: bool) -> dict:
    window = view.window(center)
    hits = [(i, trace[i]) for i in window if i in trace]
    if len(hits) < 3:
        return {"status": "missing", "n": len(hits), "px": None, "mm": None, "confidence": 0.0}
    value = median(width(s) for _, s in hits)
    mad = median(abs(width(s) - value) for _, s in hits)
    y, (a, b) = min(hits, key=lambda t: (abs(width(t[1]) - value), abs(t[0] - center)))
    coverage = len(hits) / len(window)
    support = coverage * max(0, 1 - 3 * mad / value)
    reliable = support * ((1. if view.manual else .88) if surface else .32)
    edges = sum(all(view.open_edges(i, s)) for i, s in hits) / len(hits)
    complete = surface and edges >= .75 and reliable >= .70 and center in trace
    return {
        "status": ("outline_only" if not surface else "boundary_supported" if complete else "visible_fragment"),
        "n": len(hits), "px": value, "mm": view.to_mm(value), "mad_px": mad,
        "range_px": [min(width(s) for _, s in hits), max(width(s) for _, s in hits)],
        "extent_fraction": None if view.clipped else round(value / view.h, 6),
        "confidence": round(reliable, 3), "both_edges_fraction": round(edges, 3),
        "sample_y_x0_x1": [y, a, b], "source_rows": [i for i, _ in hits],
    }


def station(view: View, key, tracks, outlines, knee_source):
    y = view.rows[key]
    if key in LEGS:
        skin = {k: band(view, t, y, True) for k, t in tracks.items()}
        outer = {k: band(view, t, y, False) for k, t in outlines.items()}
    else:
        def trunk(mask):
            return {i: s for i in view.window(y) if (s := center_line(view, i, mask)) is not None}
        skin = {"core": band(view, trunk(view.visible), y, True)}
        outer = {"core": band(view, trunk(view.outer), y, False)}
    origin = ("manual" if key in view.pins else knee_source if key == "knee" else "inferred_search_band")
    # 外轮廓轨独立编号，绝不与体表轨拼接成一个尺寸。
    supported = {k: v["px"] for k, v in skin.items() if v["status"] == "boundary_supported"}
    if view.clipped:
        supported.clear()
    status = ("supported" if supported else "fragment" if any(s["px"] for s in skin.values())
              else "occluded" if any(s["px"] for s in outer.values()) else "missing")
    return {
        "y_px": y, "z_mm": view.to_mm(view.bottom - y + .5), "anchor": origin, "status": status,
        "scan_rows": [view.window(y).start, view.window(y).stop - 1],
        "exposed": skin, "outline_proxies": outer, "supported_px": supported,
    }


def orientation(view: View, facing: str):
    if facing != "auto":
        return {"direction": facing, "source": "manual"}

    # 朝向需要足端外轮廓；相同材质可能同时出现在头顶和足端。
    outline = view.fg & ~view.exclude

    def foot_center(start, end):
        centers = []
        for y in range(view.row(start), view.row(end) + 1):
            spans = [s for s in view.intervals(outline, y) if abs(mid(s) - view.axis) < .12 * view.h]
            if spans:
                centers.append(mid(max(spans, key=width)))
        return median(centers) if len(centers) >= 3 else None

    ankle, foot = foot_center(.865, .91), foot_center(.947, .993)
    dx = foot - ankle if ankle is not None and foot is not None else None
    direction = "unknown" if dx is None or abs(dx) < .012 * view.h else "left" if dx < 0 else "right"
    return {"direction": direction, "source": "inferred_foot_shift", "foot_shift_px": dx}


def knee_audit(view: View, trace: Trace, facing: str, limit: float):
    """前后缘分别审核；以等间距的稳健切线夹角代替依赖图幅的像素二阶差。"""
    y0, h = view.rows["knee"], view.h
    step, radius = max(4, round(.014 * h)), max(1, round(.002 * h))
    reach = 3 * step
    lo, hi = y0 - reach, y0 + reach
    count = sum(i in trace for i in range(lo, hi + 1))
    result = {"scan_rows": [lo, hi], "n": count, "step_px": step, "median_radius_px": radius,
              "status": "missing", "confidence": 0., "edges": {}, "thickness": None, "alerts": []}
    if not count:
        return result
    # 中心、上、下三段属于同一连通轨迹才计算整弧；缺行不插值。
    contiguous = count == hi - lo + 1
    points = {}
    for y in range(lo, hi + 1):
        nearby = [trace[i] for i in range(y - radius, y + radius + 1) if i in trace]
        if len(nearby) == 2 * radius + 1:
            points[y] = tuple(median(values) for values in zip(*nearby))
    if not points:
        return result
    result["status"] = "continuous" if contiguous and lo in points and hi in points else "partial"
    result["confidence"] = round(len(points) / (hi - lo + 1) * (1 if view.manual else .88), 3)
    names = {"left": ("anterior", "posterior"), "right": ("posterior", "anterior"),
             "unknown": ("image_left", "image_right")}[facing]
    anchors = (lo, y0, hi)
    if result["status"] == "continuous":
        values = [width(points[i]) for i in anchors]
        smallest = min(points, key=lambda y: width(points[y]))
        ratio = round(2 * values[1] / (values[0] + values[2]), 4)
        result["thickness"] = {"rows": anchors, "visible_px": values, "visible_mm": [view.to_mm(v) for v in values],
                               "knee_to_flanks": ratio, "min_y": smallest, "min_px": width(points[smallest])}
    for edge, name in enumerate(names):
        turns = []
        for y in points:
            if not all(i in points for i in range(y - step, y + step + 1)):
                continue
            a, b, c = (points[i][edge] for i in (y - step, y, y + step))
            angle = math.degrees(math.atan2(c - b, step) - math.atan2(b - a, step))
            turns.append((abs(angle), y, angle, [a, b, c]))
        if not turns:
            result["edges"][name] = None
            continue
        peak, y, angle, xs = max(turns)
        bow = None
        if result["status"] == "continuous":
            a, b, c = (points[i][edge] for i in anchors)
            bow = (b - (a + c) / 2) * (1 if edge else -1) or 0.
        local_hits = sum(v >= limit and abs(yy - y) <= radius for v, yy, _, _ in turns)
        hot = peak >= limit and local_hits >= 2
        result["edges"][name] = {
            "turn_deg": round(angle, 2), "peak_abs_deg": round(peak, 2), "n_turns": len(turns),
            "peak_rows": [y - step, y, y + step], "peak_x": xs, "outward_bow_px": bow,
            "outward_bow_mm": view.to_mm(bow), "over_limit_rows_near_peak": local_hits, "review": hot,
        }
        if hot:
            result["alerts"].append(name)
    return result


def proportions(stations):
    """只在同一幅、同一轨均有完整的双边界时计算比值。没有跨图身份先验。"""
    ratios = {}
    for a, b in (("shoulder_top", "neck_mid"), ("waist", "hip"), ("thigh_upper", "knee"), ("calf", "knee")):
        sa, sb = stations[a], stations[b]
        for key in sa["exposed"]:
            tag = f"{a}/{b}:{key}"
            if key not in sa["supported_px"] or key not in sb["supported_px"]:
                ratios[tag] = None
                continue
            ratios[tag] = {"value": round(sa["supported_px"][key] / sb["supported_px"][key], 4),
                           "rows": [sa["y_px"], sb["y_px"]],
                           "confidence": min(s["exposed"][key]["confidence"] for s in (sa, sb))}
    return ratios


def measure(view: View, facing, limit):
    tracks, seed = trace_legs(view, view.visible)
    outlines, outer_seed = trace_legs(view, view.outer)
    # 有真实可见轨时，外层若既不承载任何一条、又或同时包住两条，不报作单肢。
    for trace in outlines.values():
        for y, (a, b) in list(trace.items()):
            centers = [mid(t[y]) for t in tracks.values() if y in t]
            if centers and sum(a <= x <= b for x in centers) != 1:
                del trace[y]
    view.rows["knee"], knee_source = estimate_knee(view, tracks)
    stations = {k: station(view, k, tracks, outlines, knee_source) for k in STATIONS}
    view.meta["projection_ratios"] = proportions(stations)
    side = view.name == "side"
    if side:
        view.meta["facing"] = orientation(view, facing)
    view.meta.update(leg_seed_y=seed, outline_seed_y=outer_seed, leg_tracks={})
    for name, trace in tracks.items():
        track = {"n": len(trace), "points_y_x0_x1": [[y, *trace[y]] for y in sorted(trace)]}
        if side:
            audit = knee_audit(view, trace, view.meta["facing"]["direction"], limit)
            audit["extent"] = stations["knee"]["exposed"][name]["status"]
            if audit["extent"] != "boundary_supported" or view.clipped:
                audit["confidence"] = min(audit["confidence"], .45)
            track["knee_audit"] = audit
        view.meta["leg_tracks"][name] = track
    return stations


EDGE_NAME = {"anterior": "膝前", "posterior": "膝后", "image_left": "画左", "image_right": "画右"}


def diagnostic(report):
    jobs, flags = [], []
    limit = report["max_kink_deg"]
    for name in VIEWS:
        if name not in report["views"]:
            jobs.append(f"P2 缺{LABEL[name]}视图：补独立全身图；不得用别的方向替代。")
            continue
        meta = report["views"][name]
        if meta["edge_clipped"]:
            jobs.append(f"P1 {LABEL[name]}图触碰上下画边，请先确认全身范围，不按截断图估算比例。")
        missing = [f"{STATIONS[k][0]}@{s['y_px']}" for k, s in report[name + "_landmarks"].items() if not s["supported_px"]]
        if missing:
            jobs.append(f"P2 {LABEL[name]}图 " + "、".join(missing)
                        + f" 无完整边界。复核行位或补 --{name}-mask / --{name}-exclude；不按外轮廓定身体尺寸。")
        for k, row in report[name + "_landmarks"].items():
            if not row["supported_px"]:
                continue
            targets = []
            for track, length in row["supported_px"].items():
                bounds = row["exposed"][track]["range_px"]
                targets.append(f"{track} 中位 {length:g}px（实测 {bounds[0]}–{bounds[1]}）")
            lo, hi = row["scan_rows"]
            jobs.append(f"P3 {LABEL[name]}图{STATIONS[k][0]} y={lo}–{hi}，按同轨复核回投：" + "、".join(targets) + "。")
        if name != "side":
            continue
        if meta["facing"]["direction"] == "unknown":
            jobs.append("P1 侧图无法辨认朝向，暂按图像左/右边缘标注；指定 --facing left 或 right 后复算。")
        for tid, track in meta["leg_tracks"].items():
            audit = track["knee_audit"]
            if audit["status"] != "continuous":
                a, b = audit["scan_rows"]
                jobs.append(f"P1 侧图轨 {tid} 膝 y={a}–{b} 只有 {audit['n']}/{b-a+1} 行，整弧不可核验；补可见侧图或修订掩码。")
            for edge in audit["alerts"]:
                m = audit["edges"][edge]
                y, x = m["peak_rows"][1], m["peak_x"][1]
                text = (f"侧图轨 {tid} {EDGE_NAME[edge]} ({x},{y}) 局部转折 {m['peak_abs_deg']}°，"
                        f"在 y={m['peak_rows'][0]}–{m['peak_rows'][2]} 先查遮挡，再沿同轨平顺至 <{limit:g}° 并复测厚度。")
                flags.append("SIDE_KNEE_KINK: " + text)
                jobs.insert(0, "P1 " + text)
    return sorted(jobs, key=lambda task: task[:2]), flags


def analyze(views, height_m, facing, limit):
    model = next((m for v in views if v.name != "back" and (m := learn_visible(v)) is not None), None)
    report = {
        "schema": "body-projection/2", "height_m": height_m, "max_kink_deg": limit, "views": {},
        "coordinates": "各输入原图左上为原点，x 向右、y 向下。线段和行号含两端；图框右、下开区间。",
        "semantics": "exposed 为可见段；outline_proxies 是独立外层低置信代理。A/B 只在本图本层有效，不做跨视图同腿假定。",
        "scale": "未定标" if height_m is None else "按输入身高与本视图参考高度换算，非原画绝对实长",
        "confidence": "行覆盖率×(1−3×宽度MAD/中位宽，最低0)×来源系数（手工1/自动0.88/外层0.32）；非解剖识别概率。",
        "knee_confidence": "连续采样比例×来源系数；双缘不全或触画边时不高于0.45。",
    }
    for v in views:
        segment(v, model)
        report[v.name + "_landmarks"] = measure(v, facing, limit)
        report["views"][v.name] = v.meta
    report["mm_per_px"] = views[0].mm
    report["missing_views"] = [k for k in VIEWS if k not in report["views"]]
    report["jobs"], report["posture_flags"] = diagnostic(report)
    return report


def describe(values, unit=False):
    labels = []
    for tag, b in values.items():
        if b["px"] is None:
            labels.append(tag + " 缺测")
            continue
        y, a, c = b["sample_y_x0_x1"]
        length = f"{b['px']:g}px"
        if unit and b["mm"] is not None:
            length += f"/{b['mm']:g}mm"
        labels.append(f"{tag} {length}；{b['n']}行 C{b['confidence']:.2f}；y{y} x{a}–{c}")
    return "<br>".join(labels)


def report_md(report):
    lines = [
        "# 身体投影测量与修形工单", "", report["coordinates"], report["semantics"],
        report["scale"] + "。自动高度含头顶、足底外轮廓；可用 --anchors 指定顶底和部位行。",
        "C 为区段可信度：" + report["confidence"],
        "膝弧 C：" + report["knee_confidence"],
        "自动露肤只依据跨区域共现，近色遮挡须用原图等大掩码校正。仅完整边界列可作为投影约束；不以面积估计体脂。",
        "", "## 待办（优先检查遮挡与行位，再修改几何）", "",
        *["- " + job for job in report["jobs"]],
    ]
    for name, meta in report["views"].items():
        scale = "只报像素" if meta["mm_per_px"] is None else f"{meta['mm_per_px']:.4f} mm/px（推算）"
        source = {"manual": "手工露肤", "no_shared_signal": "无共同信号", "shared_chroma_candidate": "自动候选"}
        lines += ["", f"## {LABEL[name]}面 · {source[meta['surface_source']]} · {scale}", "",
                  f"主体框 {meta['bbox_xyxy_exclusive']}，中轴 x={meta['axis_x']}，标定 y={meta['top_y']}–{meta['bottom_y']}。", "",
                  "| 部位 / 搜索行 y | 露肤中位段；代表行坐标 | 外层代理（低置信，禁作身体） | 完整边界 px |",
                  "|---|---|---|---|"]
        for k, s in report[name + "_landmarks"].items():
            reliable = "、".join(f"{t}:{v:g}" for t, v in s["supported_px"].items()) or "缺测"
            loc = "手工" if s["anchor"] == "manual" else "谷值推断" if "valley" in s["anchor"] else "先验搜索"
            lo, hi = s["scan_rows"]
            lines.append(f"| {STATIONS[k][0]} {lo}–{hi} ({loc}) | {describe(s['exposed'], True)} | "
                         f"{describe(s['outline_proxies'])} | {reliable} |")
        ratios = []
        for tag, item in meta["projection_ratios"].items():
            if item is not None:
                pair, track = tag.split(":")
                label = "/".join(STATIONS[k][0] for k in pair.split("/"))
                ratios.append(f"{track} {label}={item['value']:g}（C{item['confidence']:.2f}）")
        lines += ["", "同图同轨投影比：" + ("；".join(ratios) if ratios else "缺少成对完整边界，不推算。")]
        if name != "side":
            continue
        face = meta["facing"]
        method = "手工" if face["source"] == "manual" else "足部偏移推断"
        lines += ["", f"### 膝侧缘 · 朝向 {face['direction']}（{method}）", "",
                  f"只量同轨，弧高向外为正；转角 ≥{report['max_kink_deg']:g}° 且近峰至少两行时复核。缺段不等于平滑。", ""]
        for name_id, track in meta["leg_tracks"].items():
            q = track["knee_audit"]
            label = {"boundary_supported": "双缘可见", "missing": "膝位缺测",
                     "visible_fragment": "仅露出段，不代表完整膝厚"}[q["extent"]]
            lines.append(f"- 轨 {name_id}（{label}）：{q['n']} 行，C{q['confidence']:.2f}，切线步长 {q['step_px']} px。")
            if q["thickness"]:
                t = q["thickness"]
                lines.append(f"  - 上/中/下 y={list(t['rows'])}，可见厚 {t['visible_px']} px；中/两端均值={t['knee_to_flanks']}。")
            else:
                lines.append("  - 缺连续三段厚度和整弧，不跨遮挡补点。")
            for edge, e in q["edges"].items():
                if e:
                    bow = f"{e['outward_bow_px']:g} px" if e["outward_bow_px"] is not None else "缺测"
                    lines.append(f"  - {EDGE_NAME[edge]}：弧高 {bow}，局部峰值 {e['peak_abs_deg']}° @ "
                                 f"({e['peak_x'][1]},{e['peak_rows'][1]})。")
    return "\n".join(lines) + "\n"


def overlay(rgba, views, report):
    background = Image.new("RGBA", (rgba.shape[1], rgba.shape[0]), "white")
    image = Image.alpha_composite(background, Image.fromarray(rgba)).convert("RGB")
    d = ImageDraw.Draw(image, "RGBA")
    palette = {"A": "#008981", "B": "#2056d4", "core": "#008981"}
    for index, v in enumerate(views):
        x, _, xr, _ = v.box
        left = (views[index - 1].box[2] + x) // 2 if index else 0
        right = (xr + views[index + 1].box[0]) // 2 if index + 1 < len(views) else image.width
        x, xr = max(left + 6, min(x, left + 28)), min(right - 6, max(xr, right - 28))
        size = max(10, min(round(.012 * v.h), (xr - x) // 24))
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            font = ImageFont.load_default()
        stroke = max(1, round(.0018 * v.h))

        def tag(px, py, text, fill="#182439"):
            a, b, c, bottom = d.textbbox((0, 0), text, font=font)
            w, h = c - a + 8, bottom - b + 8
            px = max(0, min(image.width - w, px))
            py = max(0, min(image.height - h, py - h // 2))
            d.rounded_rectangle((px, py, px + w, py + h), radius=3, fill=fill)
            d.text((px + 4 - a, py + 4 - b), text, font=font, fill="white")
            return px + w

        p = tag(x, v.top + size, v.name.upper())
        for tid in ("A", "B"):
            p = tag(p + 3, v.top + size, tid + " visible", palette[tid])
        tag(p + 3, v.top + size, "- - proxy", "#995800")
        for tid, trace in v.meta["leg_tracks"].items():
            prev = None
            for y, a, b in trace["points_y_x0_x1"]:
                if prev and prev[0] == y - 1:
                    for x1, x2 in zip(prev[1:], (a, b)):
                        d.line((x1, y - 1, x2, y), fill=palette[tid], width=stroke)
                prev = (y, a, b)
        for i, (k, row) in enumerate(report[v.name + "_landmarks"].items()):
            y = row["y_px"]
            info = []
            for s in row["outline_proxies"].values():
                if s["px"] is None:
                    continue
                yy, a, b = s["sample_y_x0_x1"]
                for xx in range(a, b + 1, stroke * 5):
                    d.line((xx, yy, min(b, xx + stroke * 3), yy), fill="#df8500", width=stroke)
            for tid, s in row["exposed"].items():
                if s["px"] is None:
                    continue
                yy, a, b = s["sample_y_x0_x1"]
                d.line((a, yy, b, yy), width=stroke + 1, fill=palette[tid])
                for xx in (a, b):
                    r = stroke + 1
                    d.ellipse((xx - r, yy - r, xx + r, yy + r), fill="white", outline=palette[tid], width=2)
                suffix = "" if tid in row["supported_px"] else "*"
                info.append(f"{tid}:{s['px']:g}{suffix}")
            text = f"{k} y{y}  " + (" ".join(info) if info else "n/a")
            text_width = int(d.textlength(text, font=font)) + 10
            if text_width > .43 * (xr - x):
                text = f"{i + 1}. y{y}"
                text_width = int(d.textlength(text, font=font)) + 10
            pos = x if i % 2 == 0 else max(x, xr - text_width)
            tag(pos, y, text)
        for trace in v.meta["leg_tracks"].values():
            for edge in trace.get("knee_audit", {}).get("edges", {}).values():
                if edge:
                    pts = list(zip(edge["peak_x"], edge["peak_rows"]))
                    color = "#de204b" if edge["review"] else "#243247"
                    d.line(pts, fill=color, width=stroke)
                    a, b = pts[1]
                    d.ellipse((a - stroke * 2, b - stroke * 2, a + stroke * 2, b + stroke * 2), outline=color, width=stroke)
        tag(x, v.bottom - size, "px | * partial | n/a missing | dot: peak")
    return image


def load_pins(path, names):
    if path is None:
        return {}
    pins = json.loads(path.read_text(encoding="utf-8-sig"))
    keys = {*STATIONS, "top_y", "bottom_y", "axis_x"}
    if not isinstance(pins, dict) or not set(pins) <= set(names):
        raise ValueError("标记文件应是以已输入视图名为键的对象")
    for name, group in pins.items():
        if not isinstance(group, dict) or not set(group) <= keys or any(type(n) is not int for n in group.values()):
            raise ValueError(f"{name} 只接受整像素标记：{sorted(keys)}")
    return pins


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--sheet", type=Path, help="从左至右的正侧背全身三视图")
    source.add_argument("--front-img", type=Path)
    ap.add_argument("--side-img", type=Path)
    ap.add_argument("--back-img", type=Path)
    for name in VIEWS:
        ap.add_argument(f"--{name}-mask", type=Path, help="全幅可见体表掩码，灰度或非恒定 alpha ≥128")
        ap.add_argument(f"--{name}-exclude", type=Path, help="全幅排除掩码，优先于体表掩码")
    ap.add_argument("--height", type=float, help="参考身高（米），未提供则不换算毫米")
    ap.add_argument("--anchors", type=Path, help="可选原画标定与行位 JSON，部位键：" + ", ".join(STATIONS))
    ap.add_argument("--facing", choices=("auto", "left", "right"), default="auto", help="侧图面向画面哪侧")
    ap.add_argument("--max-kink-deg", type=float, default=28, help="同轨转角复核阈值（度），非测量常数")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.height is not None and (not math.isfinite(args.height) or args.height <= 0):
        ap.error("--height 必须为有限正数")
    if not 0 < args.max_kink_deg < 180:
        ap.error("--max-kink-deg 必须在 0 和 180 之间")
    if args.sheet and (args.side_img or args.back_img):
        ap.error("--sheet 与分图输入不能混用")
    names = [v for v in VIEWS if args.sheet or getattr(args, v + "_img")]
    if any(v not in names and (getattr(args, v + "_mask") or getattr(args, v + "_exclude")) for v in VIEWS):
        ap.error("掩码必须对应输入视图")
    cv2.setNumThreads(1)
    try:
        pins = load_pins(args.anchors, names)
        sources = [(args.sheet, VIEWS)] if args.sheet else [(getattr(args, v + "_img"), (v,)) for v in names]
        views, groups = [], []
        for path, requested in sources:
            rgba = load(path)
            group = []
            for name, box, fg, method in panels(rgba, requested):
                mask, excl = getattr(args, name + "_mask"), getattr(args, name + "_exclude")
                v = View(name, rgba, box, fg, method, pins.get(name, {}), args.height,
                         binary(mask, rgba.shape[:2]) if mask else None,
                         binary(excl, rgba.shape[:2]) if excl else None)
                views.append(v)
                group.append(v)
            groups.append((rgba, group))
        result = analyze(views, args.height, args.facing, args.max_kink_deg)
        args.out.mkdir(parents=True, exist_ok=True)
        for rgba, group in groups:
            name = group[0].name
            file = "body_landmarks.png" if name == "front" else f"body_{name}.png"
            overlay(rgba, group, result).save(args.out / file)
            for view in group:
                view.meta["overlay"] = file
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        (args.out / "body_spec.json").write_text(payload + "\n", encoding="utf-8")
        (args.out / "body_report.md").write_text(report_md(result), encoding="utf-8")
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    print(json.dumps({"status": "ok", "report": "body_report.md", "flags": len(result["posture_flags"]),
                      "views": names, "missing_views": result["missing_views"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
