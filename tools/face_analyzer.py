"""从正面头像、可选纯侧原画提取可复核的二维约束。

独立命令行；只需要 numpy、opencv-python 与 Pillow。所有坐标均为原图像素，
左上角为原点。半开窗只限制搜索，不对图像缩放或重置坐标。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_rgb_on_white(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"))


class Region(NamedTuple):
    y0: int
    left: np.ndarray
    right: np.ndarray
    pixels: np.ndarray

    @property
    def y1(self):
        return self.y0 + len(self.left) - 1

    @property
    def width(self):
        return int(self.right.max() - self.left.min() + 1)


def regions(rgb, crop, front=False):
    """以线稿隔开的低纹理岛为种子；回收种子周围与本岛相似的边缘像素。"""
    x0, y0, x1, y1 = crop
    tile = rgb[y0:y1, x0:x1]
    k = np.ones((3, 3), np.uint8)
    spread = (cv2.dilate(tile, k) - cv2.erode(tile, k)).max(axis=2)
    flat = (spread <= 22).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=8)
    for label, row in enumerate(stats[1:], 1):
        x, y, w, h, area = map(int, row)
        if min(w, h) < 24 or not .38 < w / h < 2.2 or area < .2 * w * h:
            continue
        if front and (w < .18 * tile.shape[1] or not x < tile.shape[1] / 2 < x + w):
            continue
        # 若下颌碰到裁窗边缘，无法证实收颏，不能把图像边框当成轮廓。
        if x < 1 or x + w >= tile.shape[1] or y + h >= tile.shape[0]:
            continue
        xa, ya = max(0, x - 3), max(0, y - 3)
        sl = np.s_[ya:y+h+3, xa:x+w+3]
        seed = labels[sl] == label
        pixels = tile[sl][seed]
        med = np.median(pixels, axis=0)
        delta = np.abs(tile[sl] - med).max(axis=2)
        tolerance = max(22, np.percentile(delta[seed], 90) + 6)
        near = cv2.dilate(seed.astype(np.uint8), np.ones((7, 7), np.uint8))
        mask = seed | ((near > 0) & (delta < tolerance))
        # 只保留连通纵段；不跨越缺行拟合。
        a, b = y - ya, y - ya + h
        while a > 0 and mask[a - 1].any():
            a -= 1
        while b < len(mask) and mask[b].any():
            b += 1
        mask = mask[a:b]
        left = xa + mask.argmax(axis=1)
        right = xa + mask.shape[1] - 1 - mask[:, ::-1].argmax(axis=1)
        if left.min() == 0 or right.max() == tile.shape[1] - 1 or ya + b == tile.shape[0]:
            continue
        yield Region(y0 + ya + a, x0 + left, x0 + right, pixels)


def runs(active):
    """连续真值行的半开区间。"""
    changes = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return zip(changes[::2].tolist(), changes[1::2].tolist())


def strokes(gray, radius):
    """上下均比中心亮的线段；不引入绕回到另一图边的像素。"""
    k = max(2, round(radius))
    result = np.zeros_like(gray, dtype=np.int16)
    result[k:-k] = np.minimum(gray[:-2*k], gray[2*k:]).astype(np.int16) - gray[k:-k]
    return result


def mouth_line(gray, cx, bottom, width):
    radius = round(.23 * width)
    x0, x1 = max(0, cx - radius), min(gray.shape[1], cx + radius + 1)
    y0, y1 = max(0, bottom - round(.49 * width)), bottom - round(.10 * width)
    if y1 <= y0:
        return None
    contrast = strokes(gray[y0:y1, x0:x1], .024 * width)
    ink = contrast > 10
    choices = []
    for a, b in runs(ink.any(axis=1)):
        yy, xx = np.where(ink[a:b])
        xl, xr = x0 + int(xx.min()), x0 + int(xx.max())
        span = xr - xl + 1
        support = len(np.unique(xx)) / span
        if not .06 * width <= span <= .44 * width or not xl < cx < xr:
            continue
        if support < .4 or span < 2 * (b - a) or abs((xl + xr) / 2 - cx) > .08 * width:
            continue
        choices.append((support * span, {"x_range_px": [xl, xr], "y_px": y0 + a + float(np.median(yy)),
                                         "width_px": span, "confidence": round(support, 3)}))
    return max(choices, key=lambda item: item[0])[1] if choices else None


def brow_mark(gray, cx, bottom, width):
    """上方双侧水平暗纹，需要下方另有更强成对眼线才接纳。"""
    xa, xb = round(.09 * width), round(.46 * width)
    if cx - xb < 0 or cx + xb >= gray.shape[1]:
        return None
    ink = strokes(gray, .037 * width) > 17
    lines = cv2.dilate(ink.astype(np.uint8), np.ones((2 * round(.01 * width) + 1, 1), np.uint8))
    left = lines[:, cx-xb:cx-xa].sum(axis=1)
    right = lines[:, cx+xa:cx+xb].sum(axis=1)
    paired = np.minimum(left, right) / (xb - xa)
    band = np.arange(len(gray))
    valid = (band > bottom - 1.12 * width) & (band < bottom - .40 * width)
    groups = list(runs((paired > .18) & valid))
    for i, (a, b) in enumerate(groups):
        score = paired[a:b].max()
        if b - a > .11 * width or score < .26:
            continue
        if any(.08 * width < c - a < .38 * width and paired[c:d].max() > score
               for c, d in groups[i+1:]):
            y = int(round(np.average(band[a:b], weights=paired[a:b])))
            return y, round(float(score), 3)
    return None


def nose_mark(gray, cx, mouth_y, width):
    """鼻部独立小笔画的下端，仅作鼻底代理，不是按比例补位。"""
    k = max(2, round(width * .037))
    y0, y1 = max(0, int(mouth_y - width * .35)), int(mouth_y - width * .06)
    if y0 >= y1 or cx - 2*k < 0 or cx + 2*k >= gray.shape[1]:
        return None
    patch = gray[y0:y1, cx-2*k:cx+2*k+1].astype(np.int16)
    signal = np.minimum(patch[:, :-2*k], patch[:, 2*k:]) - patch[:, k:-k]
    picks = []
    for a, b in runs((signal > 14).any(axis=1)):
        yy, xx = np.where(signal[a:b] > 14)
        if a == 0 or b == len(signal) or b - a > .11 * width or len(xx) < 2:
            continue
        strength = float(np.median(signal[a:b][yy, xx]))
        picks.append((strength, y0 + b - 1, cx - k + int(np.median(xx))))
    if not picks:
        return None
    strength, y, x = max(picks)
    return y, round(strength / (strength + 14), 3), x


def thirds(chin, brow, nose, manual):
    marks = {}
    for name, mark, source in (("hairline", None, "missing"), ("brow", brow, "paired_strokes"),
                               ("nose_base", nose, "central_stroke_proxy"), ("chin", chin, "boundary")):
        if manual.get(name) is not None:
            marks[name] = {"y_px": manual[name], "source": "user", "confidence": None}
        elif mark is None:
            marks[name] = {"y_px": None, "source": "missing", "confidence": 0.0}
        else:
            marks[name] = {"y_px": mark[0], "source": source, "confidence": mark[1]}
            if len(mark) == 3:
                marks[name]["x_px"] = mark[2]
    levels = [p["y_px"] for p in marks.values()]
    known = [y for y in levels if y is not None]
    ordered = all(a < b for a, b in zip(known, known[1:]))
    spans = [b-a if ordered and a is not None and b is not None else None
             for a, b in zip(levels, levels[1:])]
    ratios = [round(v / sum(spans), 4) for v in spans] if all(spans) else None
    return {"landmarks": marks, "ordered": ordered, "upper_px": spans[0], "middle_px": spans[1],
            "lower_px": spans[2], "fractions": ratios, "uses_proxy": any(
                p["source"] in ("central_stroke_proxy", "paired_strokes") for p in marks.values())}


def analyze_face(avatar_rgb, manual=None):
    h, w = avatar_rgb.shape[:2]
    manual = manual or {}
    if any(v is not None and not 0 <= v < h for v in manual.values()):
        raise ValueError("正面人工标注行超出原图")
    data = dict(image_size=[w, h], center_x_px=None, chin_y_px=None, cheek_max_width_px=None,
                cheek_max_y_px=None, chin_roundness_ratio=None, mouth_y_px=None, mouth_width_px=None,
                mouth_to_cheek_ratio=None, skin_lit_hex=None, skin_shadow_hex=None, mouth=None,
                jaw_rows=[], jaw_confidence=0.0, mean_asym_px=None, flags=[],
                thirds=thirds(None, None, None, manual))
    gray = cv2.cvtColor(avatar_rgb, cv2.COLOR_RGB2GRAY)
    best = None
    for region in regions(avatar_rgb, (0, 0, w, h), front=True):
        widths = region.right - region.left + 1
        # 只从下半段找脸颊最大跨径，避免将眉上方的零散缝隙作为颊宽。
        start = len(widths) // 3
        cheek = int(np.argmax(widths[start:])) + start
        width, height = int(widths[cheek]), len(widths) - 1 - cheek
        if width < .18 * w or height < .22 * width or widths[-1] > .24 * width:
            continue
        mids = (region.left[cheek:] + region.right[cheek:]) / 2
        cx = int(round(np.median(mids)))
        if abs(mids[-1] - cx) > .12 * width:
            continue
        symmetry = max(0., 1 - float(np.mean(abs(mids - cx))) / (.1 * width))
        taper = float(np.mean(np.diff(widths[cheek:]) <= 1))
        if symmetry < .48 or taper < .65:
            continue
        mouth = mouth_line(gray, cx, region.y1, width)
        brow = brow_mark(gray, cx, region.y1, width)
        if not mouth and not brow:
            continue
        score = symmetry * taper * width * (1 + bool(mouth) + bool(brow))
        if best is None or score > best[0]:
            best = score, region, cheek, cx, mouth, brow, round(symmetry * taper, 3)
    if best is None:
        data["flags"].append("FRONT_UNRESOLVED")
        return data
    _, region, cheek, cx, mouth, brow, confidence = best
    left, right = region.left[cheek:], region.right[cheek:]
    width, height = int(right[0] - left[0] + 1), len(left) - 1
    # 从颏底逆行至首次明显反折。再向上可能是遮挡物边界，仍记录原始跨度，
    # 但不能把这些锯齿当作下颌造型目标。
    reversals = np.flatnonzero((np.diff(left) < -2) | (np.diff(right) > 2))
    first = int(reversals[-1]) + 1 if len(reversals) else 0
    data["jaw_continuous_y_px"] = [region.y0 + cheek + first, region.y1]
    rows = []
    for i in range(height, -1, -1):
        xl, xr = int(left[i]), int(right[i])
        rows.append(dict(y_px=region.y0 + cheek + i, frac_from_chin=round(1-i/height, 4),
                         role="jaw" if i >= first else "visible_span_only",
                         x_left_px=xl, x_right_px=xr, width_px=xr-xl+1, asym_px=(xl+xr)/2-cx))
    asym = round(float(np.mean([abs(row["asym_px"]) for row in rows])), 2)
    ratio = round(rows[max(1, round(height * .05))]["width_px"] / width, 4)
    if ratio < .14:
        data["flags"].append("SHARP_CHIN")
    if asym > width * .05:
        data["flags"].append("ASYM_FACE")
    def palette(q):
        return "#{:02X}{:02X}{:02X}".format(*np.percentile(region.pixels, q, axis=0).astype(int))
    nose = None
    if mouth:
        data.update(mouth=mouth, mouth_y_px=mouth["y_px"], mouth_width_px=mouth["width_px"],
                    mouth_to_cheek_ratio=round(mouth["width_px"] / width, 4))
        nose = nose_mark(gray, cx, mouth["y_px"], width)
    else:
        data["flags"].append("MOUTH_UNRESOLVED")
    data.update(center_x_px=cx, chin_y_px=region.y1, cheek_max_width_px=width,
                cheek_max_y_px=region.y0 + cheek, chin_roundness_ratio=ratio, jaw_rows=rows,
                jaw_confidence=confidence, mean_asym_px=asym, skin_lit_hex=palette(75),
                skin_shadow_hex=palette(20), skin_median_rgb=np.median(region.pixels, axis=0).tolist(),
                thirds=thirds((region.y1, confidence, int(round((left[-1] + right[-1]) / 2))),
                              brow, nose, manual))
    return data


def pchip(y, x, samples):
    """保形分段三次 Hermite：同向割线用加权调和均值，极值处导数为零。"""
    y, x, z = (np.asarray(a, dtype=float) for a in (y, x, samples))
    if y.ndim != 1 or x.shape != y.shape or len(y) < 2 or not np.all(np.diff(y) > 0):
        raise ValueError("PCHIP 需要至少两个纵坐标严格递增的节点")
    if not all(np.isfinite(a).all() for a in (y, x, z)) or np.any((z < y[0]) | (z > y[-1])):
        raise ValueError("PCHIP 不允许非有限值或外推")
    h = np.diff(y)
    d = np.diff(x) / h
    if len(d) == 1:
        return x[0] + d[0] * (z - y[0])

    def endpoint(h0, h1, d0, d1):
        g = ((2*h0 + h1)*d0 - h0*d1) / (h0 + h1)
        if g * d0 <= 0:
            return 0.
        return 3*d0 if d0*d1 <= 0 and abs(g) > 3*abs(d0) else g

    m = np.zeros_like(x)
    m[0] = endpoint(h[0], h[1], d[0], d[1])
    m[-1] = endpoint(h[-1], h[-2], d[-1], d[-2])
    i = np.flatnonzero(d[:-1] * d[1:] > 0) + 1
    a, b = 2*h[i] + h[i-1], h[i] + 2*h[i-1]
    m[i] = (a + b) / (a/d[i-1] + b/d[i])
    j = np.clip(np.searchsorted(y, z) - 1, 0, len(h) - 1)
    t = (z - y[j]) / h[j]
    return ((1+2*t)*(1-t)**2*x[j] + t*(1-t)**2*h[j]*m[j]
            + (3-2*t)*t**2*x[j+1] + t**2*(t-1)*h[j]*m[j+1])


def fit_profile(ys, xs, lip_index):
    """鼻、唇投影和颏必须保留；按最大残差细分，既不补缺口也不外推。"""
    if not np.all(np.diff(ys) == 1) or not 0 < lip_index < len(ys)-1:
        raise ValueError("鼻唇颏需要连续实测行且唇位必须在鼻颏之间")
    ids = [0, lip_index, len(ys)-1]
    while True:
        estimate = pchip(ys[ids], xs[ids], ys)
        error = abs(xs - estimate)
        peak = int(error.argmax())
        if error[peak] <= .8:
            break
        ids.append(peak)
        ids.sort()
    return dict(method="PCHIP x(y)", knots_xy_px=np.column_stack((xs[ids], ys[ids])).tolist(),
                raw_xy_px=np.column_stack((xs, ys)).tolist(),
                samples_xy_px=[[round(float(x), 3), int(y)] for x, y in zip(estimate, ys)],
                rms_px=round(float(np.sqrt(np.mean(error**2))), 4),
                max_error_px=round(float(error.max()), 4))


def profile_risk(recession, lip_index, bridge):
    """x 相对鼻尖后收为正。只审二维可见轮廓，不将画风差异视作建模错误。"""
    height = len(recession) - 1
    line = np.linspace(0, recession[-1], height + 1)
    residual = line - recession
    slope = math.degrees(math.atan2(recession[-1], height))
    rms = float(np.sqrt(np.mean(residual**2)))
    advance = float(residual[lip_index])
    # 鼻尖两侧夹角：上臂指向可见鼻梁点，下臂指向唇线投影。
    dx, dy = bridge
    angle = math.degrees(math.atan2(dy, dx) + math.atan2(lip_index, recession[lip_index]))
    nose_offset = (dx * lip_index + dy * recession[lip_index]) / (dy + lip_index)
    slope_review = slope >= 15 and rms / height <= .035
    beak_review = (angle < 75 and nose_offset / height > .12) or advance / height > .065
    # 单像素描边差足以跨阈值时，报告临界而非给出确定的阴性结论。
    slope_near = (not slope_review and recession[-1] + 1 >= height * math.tan(math.radians(15))
                  and rms <= .035 * height + 1)
    beak_near = not beak_review and (advance + 1 > .065 * height or
                                     (angle < 75 and nose_offset + 1 > .12 * height))
    return {"slope": {"review": bool(slope_review), "recession_deg": round(slope, 2),
                      "near_limit": bool(slope_near),
                      "chord_rms_px": round(rms, 3), "chord_rms_ratio": round(rms / height, 4),
                      "rule": "后收角≥15° 且鼻颏弦水平 RMS/高度≤0.035"},
            "beak": {"review": bool(beak_review), "tip_angle_deg": round(angle, 2),
                     "near_limit": bool(beak_near),
                     "nose_advance_px": round(float(nose_offset), 3),
                     "lip_advance_px": round(advance, 3),
                     "rule": "鼻尖夹角<75°且鼻凸/高度>0.12，或唇超鼻颏弦/高度>0.065"}}


def lip_stroke(gray, edge, y0, direction, left, right):
    """轮廓内侧寻找独立唇缝，避免把边界斜率或固定比例当作唇高。"""
    height = len(edge) - 1
    reach = max(5, round(height * .45))
    k = max(2, round(height * .06))
    lo = max(0, int(min(edge)) - reach)
    hi = min(gray.shape[1], int(max(edge)) + reach + 1)
    patch = gray[y0:y0+height+1, lo:hi]
    signal = strokes(patch, k)
    dist = (np.arange(lo, hi) - edge[:, None]) * direction
    inside = (np.arange(lo, hi) >= left[:, None]) & (np.arange(lo, hi) <= right[:, None])
    selected = inside & (dist >= 2) & (dist <= reach) & (signal > 6)
    selected[:max(k, round(.15 * height))] = False
    selected[round(.8 * height):] = False
    choices = []
    for a, b in runs(selected.any(axis=1)):
        yy, xx = np.where(selected[a:b])
        span = int(xx.max() - xx.min() + 1)
        coverage = len(np.unique(xx)) / span
        if span < max(4, height * .085, 1.4*(b-a)) or coverage < .55:
            continue
        distances = dist[yy+a, xx]
        if distances.min() > max(4, .12 * height):
            continue
        near = distances <= np.percentile(distances, 40)
        y = a + int(round(np.median(yy[near])))
        strength = float(np.median(signal[yy+a, xx]))
        quality = coverage * strength / (strength + 6)
        choices.append((quality * span, dict(y_px=y+y0, x_range_px=[lo+int(xx.min()), lo+int(xx.max())],
                                             contrast=round(strength, 2), confidence=round(quality, 3))))
    return max(choices, key=lambda item: item[0])[1] if choices else None


def side_candidate(gray, region, facing, front_color, crop):
    direction = 1 if facing == "left" else -1
    edge = region.left if direction == 1 else region.right
    depth = edge * direction
    h, w = len(edge), region.width
    # 鼻前可见上升段 + 鼻尖局部极值。平台取中点，拒绝单侧裁切或孤立跳点。
    margin = max(4, h // 10)
    stop = h - max(18, h // 4)
    if stop <= margin:
        return None
    nose = margin + int(np.argmin(depth[margin:stop]))
    last = nose
    while last + 1 < stop and depth[last+1] == depth[nose]:
        last += 1
    nose = (nose + last) // 2
    bridge = nose - margin
    rise = int(depth[bridge] - depth[nose])
    if rise < max(2, w * .045) or np.max(abs(np.diff(depth[bridge:nose+1]))) > .16 * w:
        return None
    # 颏下突然退回常接入颈部；仅允许在下端截断，绝不跨跳变连线。
    jumps = np.flatnonzero(abs(np.diff(depth[nose:])) > max(3, .07*w))
    chin = nose + int(jumps[0]) if len(jumps) else h - 1
    height = chin - nose
    if height < max(18, h * .29, w * .29) or chin < .70 * (h-1):
        return None
    x = edge[nose:chin+1]
    rec = (x - x[0]) * direction
    if rec.min() < -1 or not .045 * w < rec[-1] < .61 * w:
        return None
    if np.sum(np.maximum(-np.diff(rec), 0)) > .18 * height:
        return None
    # 对侧边界应退向颏，不能是近镜像的正面下颌。
    l, r = region.left[nose:chin+1], region.right[nose:chin+1]
    skew = abs(float(np.median((l + r) * .5)) - x[-1]) / w
    if skew < .055 or (r[-1] - l[-1] > .42 * w and chin == h - 1):
        return None
    y0 = region.y0 + nose
    # 侧脸上方应有独立的眼区横向暗纹；只有轮廓和唇样细线时易误认衣纹。
    xx = int(x[0])
    xa, xb = sorted((xx + direction*round(.15*height), xx + direction*round(1.15*height)))
    x0, top, x1, _ = crop
    patch = gray[max(top, y0-round(1.2*height)):y0-round(.05*height), max(x0, xa):min(x1, xb)]
    if not patch.size:
        return None
    dark = strokes(patch, height * .1) > 35
    eye_support = float(dark.sum(axis=1).max()) / height
    if eye_support < .15:
        return None
    lip = lip_stroke(gray, x, y0, direction, l, r)
    if not lip:
        return None
    ys = np.arange(y0, y0+height+1)
    # 局部内外明度差的有效行比例，而非预填置信度。
    outside = np.clip(x - 2*direction, 0, gray.shape[1]-1)
    inside = np.clip(x + 2*direction, 0, gray.shape[1]-1)
    support = float(np.mean(abs(gray[ys, inside].astype(float) - gray[ys, outside]) > 12))
    if support < .65:
        return None
    match = 1.
    if front_color is not None:
        distance = np.linalg.norm(np.median(region.pixels, axis=0) - front_color)
        match = 1 / (1 + distance / 48)
    confidence = math.sqrt(lip["confidence"] * support) * math.sqrt(match)
    j = lip["y_px"] - y0
    point = lambda index: [int(x[index]), int(ys[index])]
    return dict(facing=facing, confidence=round(confidence, 3), edge_support=round(support, 3),
                eye_stroke_span_ratio=round(eye_support, 3), color_agreement=round(float(match), 3),
                nose_tip_xy_px=point(0), lip_xy_px=point(j), chin_xy_px=point(-1),
                bridge_xy_px=[int(edge[bridge]), region.y0 + bridge], lip_stroke=lip,
                height_px=height, lip_recession_px=int(rec[j]), chin_recession_px=int(rec[-1]),
                fit=fit_profile(ys, x, j), risk=profile_risk(rec, j, (rise, margin)))


def analyze_profile(rgb=None, crop=None, facing="auto", front_color=None):
    result = dict(status="missing", confidence=0., reason="未提供纯侧图", fit=None, risk=None)
    if rgb is None:
        return result
    h, w = rgb.shape[:2]
    crop = crop or (0, 0, w, h)
    x0, y0, x1, y1 = crop
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("侧头裁窗超出原图；请给左、上、右、下四个半开边界")
    result.update(image_size=[w, h], crop_xyxy=list(crop),
                  reason="未能同时验证眼区暗纹、可见鼻梁、连续侧缘、独立唇缝与收颏；请核对方向与裁窗")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    choices = []
    for region in regions(rgb, crop):
        for view in (("left", "right") if facing == "auto" else (facing,)):
            candidate = side_candidate(gray, region, view, front_color, crop)
            if candidate:
                choices.append(candidate)
    choices.sort(key=lambda c: c["confidence"], reverse=True)
    result["candidate_count"] = len(choices)
    if choices:
        if len(choices) > 1 and choices[1]["confidence"] >= .9 * choices[0]["confidence"]:
            result["reason"] = "多条相近候选；请用 --side-crop 指定唯一侧头"
        elif choices[0]["confidence"] < .45:
            result["reason"] = "侧缘或唇线支持度不足；需更清晰的纯侧参考"
        else:
            result.update(choices[0], status="measured", reason=None)
    return result


def assess_gate(data):
    missing = []
    review = list(data["flags"])
    if not data["jaw_rows"]:
        missing.append("正面下颌")
    elif data["jaw_continuous_y_px"][1] - data["jaw_continuous_y_px"][0] < 5:
        missing.append("连续下颌段过短")
    if data["mouth"] is None:
        missing.append("正面唇线")
    thirds_data = data["thirds"]
    for key, label in (("hairline", "发际线"), ("brow", "眉线"), ("nose_base", "鼻底"), ("chin", "颏底")):
        if thirds_data["landmarks"][key]["y_px"] is None:
            missing.append(label)
    if not thirds_data["ordered"]:
        missing.append("三庭端点顺序无效")
    if thirds_data["uses_proxy"]:
        review.append("眉线或鼻底使用笔画代理，需按原画确认")
    profile = data["profile"]
    if profile["status"] != "measured":
        missing.append("纯侧鼻唇颏")
    else:
        for key, label in (("slope", "斜坡"), ("beak", "鸟嘴")):
            if profile["risk"][key]["review"]:
                review.append(label + "形态复核")
            elif profile["risk"][key]["near_limit"]:
                review.append(label + "接近筛查线，检查 1 px 描边影响")
        if profile["confidence"] < .7:
            review.append("侧面证据弱，优先复核唇缝和背景交界")
    return {"status": "incomplete" if missing else "review" if review else "pass",
            "missing": missing, "review": review, "profile_ready": profile["status"] == "measured"}


def write_report(data, out_dir: Path) -> Path:
    gate, profile, thirds_data = data["gate"], data["profile"], data["thirds"]
    missing = "、".join(gate["missing"]) or "无"
    review = "；".join(gate["review"]) or "无"
    lines = ["# 脸型测量工单 | 原画二维约束", "",
             f"- **门禁：{gate['status']}**。缺测：{missing}。复核：{review}。",
             "- 原图左上为 (0,0)，x 向右，y 向下，单位 px。正侧独立量尺；禁止直接拼接或补造深度。",
             "- 支持度均为图像启发式分数，不是概率。轮廓取可见内缘，头发遮挡处不代表完整骨面。",
             "", "## 01 正面：先对齐中轴，再对齐下颌左右边", "",
             f"输入 `{data['avatar_name']}`，尺寸 {data['image_size']}。"]
    rows = data["jaw_rows"]
    if rows:
        lines += [f"- 中轴 x={data['center_x_px']}，颏底 y={data['chin_y_px']}，最宽颊线 y={data['cheek_max_y_px']}、宽 {data['cheek_max_width_px']}。",
                  f"- 各行中点距轴平均 {data['mean_asym_px']}；从颏向上 5% 颊颏高处宽/颊宽 {data['chin_roundness_ratio']}。",
                  f"- 下颌支持度 {data['jaw_confidence']}（收束行比例 × 中线稳定度）。亮/暗采样 P75/P20：`{data['skin_lit_hex']}` / `{data['skin_shadow_hex']}`。",
                  f"- 连续收颏区间 y={data['jaw_continuous_y_px']}。更高处若有反折，仅作可见跨度（`visible_span_only`），不要按遮挡边界雕刻。",
                  "- 把正视投影等比对齐可见颊宽和中轴，在连续区间逐行核对左右边界，记录最大横向偏差；下列为抽行，完整实测见 JSON `jaw_rows`。",
                  "", "| 原图 y | 左 x | 右 x | 含端点宽 | 中点偏移 |", "|---:|---:|---:|---:|---:|"]
        for i in sorted(set(np.linspace(0, len(rows) - 1, 9, dtype=int)), reverse=True):
            lines.append("| {y_px} | {x_left_px} | {x_right_px} | {width_px} | {asym_px:+.1f} |".format(**rows[i]))
    else:
        lines.append("- 下颌未定位：补充正面单人头像，完整保留两侧脸颊与颏底；禁止用画框中心或下边界代替。")
    mouth = data["mouth"]
    if mouth:
        lines += ["", f"- 唇缝暗线：x={mouth['x_range_px']}、y={mouth['y_px']}，宽 {mouth['width_px']}，宽/颊宽 {data['mouth_to_cheek_ratio']}；横向覆盖率 {mouth['confidence']}。"]
    else:
        lines.append("- 唇缝缺测：补清晰嘴部局部，不能按脸高固定比例回填。")
    lines += ["", "## 02 三庭：只使用有据端点", "",
              "| 端点 | y | 来源 | 支持度 |", "|---|---:|---|---:|"]
    sources = {"user": "人工指定", "missing": "缺测", "boundary": "可见下缘",
               "paired_strokes": "双侧眉样暗纹（推断）", "central_stroke_proxy": "鼻部笔画下端（推断）"}
    for key, label in (("hairline", "发际线"), ("brow", "眉线"), ("nose_base", "鼻底"), ("chin", "颏底")):
        mark = thirds_data["landmarks"][key]
        y = mark["y_px"] if mark["y_px"] is not None else "—"
        score = mark["confidence"] if mark["confidence"] is not None else "—"
        lines.append(f"| {label} | {y} | {sources[mark['source']]} | {score} |")
    spans = [str(thirds_data[k]) if thirds_data[k] is not None else "缺测" for k in ("upper_px", "middle_px", "lower_px")]
    lines += ["", "- 上/中/下庭（px）：" + " / ".join(spans) + "。",
              "- 占比：" + (str(thirds_data["fractions"]) if thirds_data["fractions"] else "端点不足或乱序，禁止归一化。"),
              "- 不以刘海边缘代发际线。按同一正面原图补证后用 `--hairline-y`、`--brow-y`、`--nose-base-y` 指定确认行。",
              "", "## 03 纯侧：从鼻尖沿唇投影至颏底", ""]
    if "image_size" in profile:
        lines.append(f"- 输入 `{profile['image_name']}`，尺寸 {profile['image_size']}，原图半开窗 {profile['crop_xyxy']}。")
    if profile["status"] != "measured":
        lines += [f"- 缺测：{profile['reason']}。不生成 PCHIP，斜坡与鸟嘴均不可判。",
                  "- 请补充纯侧头像或用 `--side-crop 左,上,右,下` 隔离单个侧头，保留眼线、鼻梁、唇缝和颏底。"]
    else:
        fit = profile["fit"]
        slope, beak = profile["risk"]["slope"], profile["risk"]["beak"]
        seam = profile["lip_stroke"]
        lines += [f"- 朝向 {profile['facing']}；鼻尖 {profile['nose_tip_xy_px']} → 唇投影 {profile['lip_xy_px']} → 颏底 {profile['chin_xy_px']}。",
                  f"- 唇缝实测 x={seam['x_range_px']}、y={seam['y_px']}，对比度 {seam['contrast']}，支持度 {seam['confidence']}；投影点取同一行侧缘，不等同唇峰。",
                  f"- 鼻颏高度 {profile['height_px']}；以鼻尖为零、向面内为正，唇/颏后收 {profile['lip_recession_px']} / {profile['chin_recession_px']}。",
                  f"- 侧缘支持行比例 {profile['edge_support']}；综合支持度 {profile['confidence']}（侧缘、唇线与正侧取色一致性的乘积开方）。",
                  f"- PCHIP x(y) 节点 {len(fit['knots_xy_px'])} 个，实测 {len(fit['raw_xy_px'])} 行；原位横向残差 RMS {fit['rms_px']}、最大 {fit['max_error_px']}。这不是成品误差。",
                  "- 对齐鼻尖与鼻颏高度，在下列原画 (x,y) 节点保持回收量；按 `profile.fit.raw_xy_px` 逐行比对，报告最大偏差的 y，禁止直接连直线或外推。",
                  "", "`" + " → ".join(f"({x},{y})" for x, y in fit["knots_xy_px"]) + "`", "",
                  f"- 斜坡：后收角 {slope['recession_deg']}°，鼻颏弦 RMS {slope['chord_rms_px']}、相对高度 {slope['chord_rms_ratio']}。",
                  f"- 鸟嘴：以可见鼻梁样点 {profile['bridge_xy_px']} 和唇投影构角 {beak['tip_angle_deg']}°；鼻相对梁唇弦前凸 {beak['nose_advance_px']}、唇相对鼻颏弦前凸 {beak['lip_advance_px']}。"]
        for name, check in (("斜坡", slope), ("鸟嘴", beak)):
            verdict = "触发复看" if check["review"] else "临界（1 px 内）" if check["near_limit"] else "未触发"
            lines.append(f"- {name}{verdict}，经验条件：{check['rule']}。")
        lines.append("- 仅为原画二维形态筛查，不证明机位正交或模型合格；临界值附近先复核像素取点，不自动改形。")
    path = out_dir / "face_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def inspection_pair(rgb, rect, title, details):
    """同一裁窗双栏，右图的坐标映射使用源像素中心。"""
    canvas = Image.new("RGB", (1080, 688), "black")
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 12), title, font=font(23), fill="white")
    x0, y0, x1, y1 = rect
    x0, y0 = max(0, math.floor(x0)), max(0, math.floor(y0))
    x1, y1 = min(rgb.shape[1], math.ceil(x1)), min(rgb.shape[0], math.ceil(y1))
    scale = 512 / max(x1-x0, y1-y0)
    w, h = max(1, round((x1-x0)*scale)), max(1, round((y1-y0)*scale))
    view = Image.fromarray(rgb[y0:y1, x0:x1]).resize((w, h), Image.Resampling.BICUBIC)
    top = 74 + (512-h)//2
    for left, caption in ((18, f"SOURCE   x [{x0}, {x1})   y [{y0}, {y1})"), (550, "MEASUREMENTS   /   source px")):
        draw.text((left+4, 45), caption, font=font(16), fill="lightgray")
        canvas.paste(view, (left + (512-w)//2, top))
    for i, line in enumerate(details):
        draw.text((22, 602 + 25*i), line, fill="white", font=font(17))

    def project(x, y):
        return (550 + (512-w)//2 + (x-x0+.5)*w/(x1-x0)-.5, top + (y-y0+.5)*h/(y1-y0)-.5)
    return canvas, draw, project


def marker(draw, pos, label, sign=1):
    x, y = pos
    draw.ellipse((x-5, y-5, x+5, y+5), fill="gold", outline="black", width=2)
    draw.text((x+sign*12-(18 if sign < 0 else 0), y-11), label, fill="white",
              font=font(18), stroke_width=2, stroke_fill="black")


def draw_overlay(rgb, data, out_path: Path):
    rows, marks = data["jaw_rows"], data["thirds"]["landmarks"]
    if not rows:
        rect = (0, 0, rgb.shape[1], rgb.shape[0])
        board, _, _ = inspection_pair(rgb, rect, "FRONT   /   UNRESOLVED", ["No supported jaw. No estimated contours drawn."])
        board.save(out_path)
        return
    cx, cy, w = data["center_x_px"], data["chin_y_px"], data["cheek_max_width_px"]
    top = min([cy-w] + [p["y_px"] for p in marks.values() if p["y_px"] is not None])
    rect = (cx-.76*w, top-.12*w, cx+.76*w, cy+.12*w)
    legend = "     ".join(f"{k}: {v['y_px'] if v['y_px'] is not None else 'missing'}" for k, v in marks.items())
    details = [f"Axis x={cx}     Cheek span={w}     Chin y={cy}     Jaw support={data['jaw_confidence']}     Lip y={data['mouth_y_px']}",
               legend, "Cyan: continuous jaw     Gray: span only     Gold: landmark (dashed = proxy)     Pink: lip seam"]
    board, draw, pt = inspection_pair(rgb, rect, "FRONT   /   JAW & LEVELS", details)
    draw.line((pt(cx, max(0, top)), pt(cx, cy)), fill="black", width=1)
    for key in ("x_left_px", "x_right_px"):
        pts = [pt(r[key], r["y_px"]) for r in rows]
        valid = sum(r["role"] == "jaw" for r in rows)
        draw.line(pts[valid-1:], fill="dimgray", width=2)
        draw.line(pts[:valid], fill="black", width=5)
        draw.line(pts[:valid], fill="cyan", width=3)
    for key, mark in marks.items():
        y = mark["y_px"]
        if y is None:
            continue
        a, height = pt(cx - w*.49, y)
        b, _ = pt(cx + w*.49, y)
        if mark["source"] in ("paired_strokes", "central_stroke_proxy"):
            for x in range(round(a), round(b), 14):
                draw.line((x, height, x+8, height), fill="gold", width=2)
        else:
            draw.line((a, height, b, height), fill="gold", width=2)
        marker(draw, (a, height), key[0].upper(), -1)
        if "x_px" in mark:
            marker(draw, pt(mark["x_px"], y), "")
    if data["mouth"]:
        xl, xr = data["mouth"]["x_range_px"]
        draw.line((pt(xl, data["mouth_y_px"]), pt(xr, data["mouth_y_px"])), fill="deeppink", width=3)
    board.save(out_path)


def draw_profile(rgb, profile, out_path: Path):
    if rgb is None:
        board = Image.new("RGB", (1080, 120), "black")
        ImageDraw.Draw(board).text((24, 38), "PROFILE   /   SOURCE MISSING   -   no fit or risk score", fill="white", font=font(22))
    elif profile["status"] != "measured":
        board, _, _ = inspection_pair(rgb, profile["crop_xyxy"], "PROFILE   /   UNRESOLVED",
                                      ["No supported nose, lip and chin sequence. No curve drawn."])
    else:
        fit, seam = profile["fit"], profile["lip_stroke"]
        nose, lip, chin = (profile[k+"_xy_px"] for k in ("nose_tip", "lip", "chin"))
        side = 1 if profile["facing"] == "left" else -1
        height = profile["height_px"]
        x, y = nose[0] + side*.55*height, nose[1] + .08*height
        pad = height * 1.28
        details = [f"N nose {nose}      L lip projection {lip}      C chin {chin}      support={profile['confidence']}",
                   f"PCHIP: {len(fit['knots_xy_px'])} knots / {len(fit['raw_xy_px'])} rows      RMS={fit['rms_px']} px      max={fit['max_error_px']} px",
                   "White: raw edge      Cyan: PCHIP      Gold: knots      Pink: lip stroke      B: bridge sample"]
        board, draw, pt = inspection_pair(rgb, (x-pad, y-pad, x+pad, y+pad),
                                          "PROFILE   /   " + profile["facing"].upper(), details)
        draw.line((pt(*nose), pt(*chin)), fill="gray", width=1)
        draw.line([pt(*p) for p in fit["samples_xy_px"]], fill="black", width=5)
        draw.line([pt(*p) for p in fit["samples_xy_px"]], fill="cyan", width=3)
        for key, radius, color in (("raw_xy_px", 1, "white"), ("knots_xy_px", 3, "gold")):
            for row in fit[key]:
                px, py = pt(*row)
                draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill=color)
        draw.line([pt(x, seam["y_px"]) for x in seam["x_range_px"]], fill="deeppink", width=3)
        for label, point in zip("BNLC", (profile["bridge_xy_px"], nose, lip, chin)):
            marker(draw, pt(*point), label, -side)
    board.save(out_path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="正面下颌与三庭、纯侧鼻唇颏轮廓测量。输出不代表三维验收。")
    parser.add_argument("--avatar", type=Path, required=True, help="正面单人头像，完整保留双颊与下巴")
    parser.add_argument("--out", type=Path, required=True, help="输出目录")
    parser.add_argument("--side-img", type=Path, help="纯侧头像或含纯侧面的原三视图")
    parser.add_argument("--side-crop", nargs="+", metavar="PX", help="原图半开窗：左,上,右,下；也可空格分隔")
    parser.add_argument("--facing", choices=("auto", "left", "right"), default="auto", help="鼻尖朝向")
    for key, name in (("hairline", "发际线"), ("brow", "眉线"), ("nose-base", "鼻底")):
        parser.add_argument(f"--{key}-y", type=int, help=f"原始正面图确认的{name}行号（从零开始）")
    parser.add_argument("--strict", action="store_true", help="缺测或有待审项时先写报告，再返回 2")
    args = parser.parse_args(argv)
    crop = None
    if args.side_crop:
        if not args.side_img:
            parser.error("--side-crop 需要 --side-img")
        tokens = " ".join(args.side_crop).replace(",", " ").split()
        if len(tokens) != 4 or not all(t.isdecimal() for t in tokens):
            parser.error("--side-crop 需要四个非负整数：左,上,右,下")
        crop = tuple(map(int, tokens))
    manual = {"hairline": args.hairline_y, "brow": args.brow_y, "nose_base": args.nose_base_y}
    cv2.setNumThreads(1)
    try:
        avatar = load_rgb_on_white(args.avatar)
        side = load_rgb_on_white(args.side_img) if args.side_img else None
        data = analyze_face(avatar, manual)
        profile = analyze_profile(side, crop, args.facing, data.get("skin_median_rgb"))
        if args.side_img:
            profile["image_name"] = args.side_img.name
        data.update(profile=profile, avatar_name=args.avatar.name, coordinates="source pixels, origin top-left, x right, y down")
        data["gate"] = assess_gate(data)
        args.out.mkdir(parents=True, exist_ok=True)
        spec = args.out / "face_spec.json"
        spec.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        draw_overlay(avatar, data, args.out / "face_contour_overlay.png")
        draw_profile(side, profile, args.out / "side_profile_overlay.png")
        report = write_report(data, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    status = data["gate"]["status"]
    print(json.dumps({"status": status, "report": str(report), "cheek_px": data["cheek_max_width_px"],
                      "mouth_px": data["mouth_width_px"], "profile": profile["status"],
                      "missing": data["gate"]["missing"]}, ensure_ascii=False))
    return 2 if args.strict and status != "pass" else 0


if __name__ == "__main__":
    raise SystemExit(main())
