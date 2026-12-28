"""单张正面立绘的原像素眼裂、虹膜与亮白审计。仅需 NumPy、OpenCV、Pillow。

从横向暗线下方的亮-暗-亮横截面寻找虹膜，两侧实测弧段决定圆拟合。
眼裂沿纵向色差与巩膜边界寻路，标明没有图像支持的插值列。完全遮挡、
低对比或缺失双侧边缘时宁缺勿补；既不从对眼镜像，也不从比例生成圆。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

WHITE_MIN = 220
WHITE_SPAN = 15
HUE_GAP = 28.0
SIDES = ("viewer_left", "viewer_right")
Box = tuple[int, int, int, int]


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    # 读取原编码 RGB，不对透明区垫底后再做阈值统计。
    with Image.open(path) as source:
        rgba = np.asarray(source.convert("RGBA"))
    return rgba[:, :, :3].copy(), rgba[:, :, 3] > 0


def bright_white(rgb: np.ndarray) -> np.ndarray:
    lo, hi = rgb.min(axis=-1), rgb.max(axis=-1)
    return (lo >= WHITE_MIN) & ((hi - lo) <= WHITE_SPAN)


def reference_windows(white: np.ndarray, valid: np.ndarray, boxes: dict[str, Box]) -> dict:
    """原画独立标尺；不参与定位，也不把整窗亮白当作眼神光。"""
    h, w = valid.shape
    result = {}
    for side, box in boxes.items():
        x0, y0, x1, y1 = box
        if side not in SIDES or not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f"{side}: 原画半开窗 {box} 越界或为空，原图为 {w}×{h}；不自动裁剪或缩放")
        region = np.s_[y0:y1, x0:x1]
        count = int(valid[region].sum())
        hits = int(white[region].sum())
        result[side] = {
            "box_xyxy_half_open": list(box), "area_px": (x1 - x0) * (y1 - y0),
            "valid_px": count, "bright_white_px": hits,
            "fraction_valid": round(hits / count, 7) if count else None,
        }
    return result


class Band(NamedTuple):
    x: int
    y: int
    width: int
    box: Box


class Ring(NamedTuple):
    x: float
    y: float
    radius: float
    support: np.ndarray
    rms: float
    coverage: float


def lash_bands(gray: np.ndarray, valid: np.ndarray) -> list[Band]:
    """全图横向开闭：切断细长竖向遮挡，保留不同明度的上睑候选。"""
    h, w = gray.shape
    unit = max(1, round(min(w, h) / 240))
    bands = []
    for threshold in (96, 64, 128):
        mask = ((gray < threshold) & valid).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, unit * 2 + 1), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((unit, unit * 4 + 1), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for row in stats[1:]:
            x, y, width, height, area = map(int, row)
            if not (max(12, 7 * unit) <= width <= w * 0.56 and height <= width and area >= width * 1.25):
                continue
            margin = max(2, width // 8)
            box = max(0, x - margin), max(0, y - margin), min(w, x + width + margin), min(h, y + width)
            bands.append((width * min(1, area / (width * width * 0.12)), Band(x, y, width, box)))
    unique = []
    for _, band in sorted(bands, reverse=True):
        if any(abs(band.x - b.x) + abs(band.y - b.y) + abs(band.width - b.width) <= 0.08 * band.width
               for b in unique):
            continue
        unique.append(band)
        if len(unique) == 64:
            break
    return unique


def runs(mask: np.ndarray) -> np.ndarray:
    """一维布尔数组的所有连续真区间 [start, end)。"""
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)


def iris_chords(band: Band, neutral: np.ndarray, gray: np.ndarray, chroma: np.ndarray) -> np.ndarray:
    """同一扫描行中两个浅色区夹持的深色或高彩区；允许中央亮点切断虹膜。"""
    x0, _, x1, y1 = band.box
    width = band.width
    anchor = band.x + 0.5 * width
    rows = []
    for y in range(band.y, y1):
        spans = runs(neutral[y, x0:x1]) + x0
        if len(spans) < 2:
            continue
        # 只保留最宽几段，限制细密纹理的组合开销。
        if len(spans) > 8:
            indices = np.argsort(spans[:, 1] - spans[:, 0])[-8:]
            spans = spans[np.sort(indices)]
        best = None
        for i, (a, b) in enumerate(spans[:-1]):
            for c, d in spans[i + 1:]:
                gap = c - b
                offset = abs((b + c - 1) / 2 - anchor) / width
                if not (0.19 * width <= gap <= 0.87 * width and offset < 0.24):
                    continue
                middle = gray[y, b:c]
                flank = (gray[y, a:b].mean() + gray[y, c:d].mean()) / 2
                contrast = max(flank - middle.mean(), chroma[y, b:c].mean() - 18)
                if contrast < 22 or neutral[y, b:c].mean() > 0.42:
                    continue
                score = min(1, contrast / 80) + min(1, (d - c + b - a) / (0.22 * width)) - 2 * offset
                if best is None or score > best[0]:
                    best = (score, [y, a, b, c, d])
        if best is not None:
            rows.append(best[1])
    if len(rows) < 4:
        return np.empty((0, 5), dtype=int)
    rows = np.array(rows)
    centers = 0.5 * (rows[:, 2] + rows[:, 3])
    spans = rows[:, 3] - rows[:, 2]
    size = np.percentile(spans, 75)
    keep = (np.abs(centers - np.median(centers)) <= 0.14 * size) & (np.abs(spans - size) <= size * 0.32)
    rows = rows[keep]
    groups = np.split(rows, np.flatnonzero(np.diff(rows[:, 0]) > max(3, size * 0.16)) + 1)
    return max(groups, key=len)


def fit_ring(chords: np.ndarray) -> Ring | None:
    """以相邻像素的分界为样点；迭代剔除高光打断的弧段，不拿眼裂高度补圆。"""
    if len(chords) < 4:
        return None
    points = np.vstack([np.column_stack((chords[:, i] - 0.5, chords[:, 0])) for i in (2, 3)])
    origin = points.mean(axis=0)
    dx, dy = (points - origin).T
    matrix = np.column_stack((2 * dx, 2 * dy, np.ones_like(dx)))
    keep = np.ones(len(points), dtype=bool)
    for _ in range(5):
        if min(keep[:len(chords)].sum(), keep[len(chords):].sum()) < 4:
            return None
        params, _, rank, _ = np.linalg.lstsq(matrix[keep], (dx**2 + dy**2)[keep], rcond=None)
        a, b, k = params
        if rank != 3 or k + a*a + b*b <= 0:
            return None
        r = math.sqrt(k + a*a + b*b)
        residual = np.abs(np.hypot(dx - a, dy - b) - r)
        inliers = residual <= max(1.0, r * 0.07)
        if np.array_equal(inliers, keep):
            break
        keep = inliers
    else:
        return None
    x, y = map(float, origin + [a, b])
    rms = float(np.sqrt(np.mean(residual[keep] ** 2)))
    if r < 3 or len(points[keep]) < max(len(chords), 0.75 * r):
        return None
    # 仅统计两侧实测角度并集；上下遮挡区不报告为已观测弧。
    angles = np.degrees(np.arctan2(dy - b, np.abs(dx - a)))
    coverage = sum(float(np.ptp(angles[keep & mask])) for mask in (dx < a, dx >= a) if (keep & mask).any())
    if coverage < 35 or abs(y - origin[1]) > r * 0.78 or rms > r * 0.12:
        return None
    return Ring(x, y, r, points[keep], rms, coverage)


class Lids(NamedTuple):
    xs: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    upper_seen: np.ndarray
    lower_seen: np.ndarray


def seam(scores: np.ndarray) -> np.ndarray:
    """找贯穿所有列的最大响应路径；惩罚跨列跳点，避免追随碎高光。"""
    h, w = scores.shape
    offsets = np.arange(-3, 4)[:, None]
    neighbors = np.clip(np.arange(h) + offsets, 0, h - 1)
    jump = 0.11 * np.abs(offsets) + 0.035 * offsets**2
    previous = np.empty((w, h), dtype=int)
    strength = scores[:, 0]
    for i in range(1, w):
        options = strength[neighbors] - jump
        previous[i] = neighbors[options.argmax(axis=0), np.arange(h)]
        strength = scores[:, i] + options.max(axis=0)
    path = np.empty(w, dtype=int)
    path[-1] = strength.argmax()
    for i in range(w - 1, 0, -1):
        path[i - 1] = previous[i, path[i]]
    return path


def trace_lids(rgb: np.ndarray, gray: np.ndarray, neutral: np.ndarray, valid: np.ndarray,
               band: Band, chords: np.ndarray, ring: Ring) -> Lids | None:
    """端部取相邻巩膜的可见边界，中部沿上睑内缘、下睑色差峰寻路。"""
    r = ring.radius
    x0, x1 = int(chords[:, 1].min()), int(chords[:, 4].max())
    y0 = max(1, band.y - 1, math.floor(ring.y - 1.6 * r))
    y1 = min(gray.shape[0] - 1, math.ceil(ring.y + 1.6 * r))
    if y1 - y0 < 6 or not 2 * r < x1 - x0 <= 6 * r:
        return None
    xs, ys = np.arange(x0, x1), np.arange(y0, y1)[:, None]
    _, labels = cv2.connectedComponents(neutral[y0:y1, x0:x1].astype(np.uint8))
    use = (chords[:, 0] >= y0) & (chords[:, 0] < y1)
    if not use.any():
        return None
    # 由两侧实际触点投票，不把整个搜索框内的浅色区域当成巩膜。
    flank = np.zeros(labels.shape, dtype=bool)
    for edge in (chords[use, 2] - 1, chords[use, 3]):
        votes = labels[chords[use, 0] - y0, edge - x0]
        label = int(np.bincount(votes).argmax())
        if label == 0:
            return None
        flank |= labels == label
    upper = y0 + flank.argmax(axis=0)
    lower = y1 - 1 - flank[::-1].argmax(axis=0)
    known = (flank.sum(axis=0) >= 2) & (np.abs(xs - ring.x) >= 0.91 * r)
    if not (known[xs < ring.x].any() and known[xs > ring.x].any()):
        return None
    # 可见巩膜的最上、最下端只是搜索先验；最终落点由像素跃迁和连续性决定。
    top = np.percentile(upper[known], 8)
    bottom = np.percentile(lower[known], 92)
    if bottom - top < max(3, 0.27 * r):
        return None
    luma = gray[y0 - 1:y1 + 1, x0:x1].astype(np.float32)
    rgb_band = rgb[y0 - 1:y1 + 1, x0:x1].astype(np.float32)
    delta = np.diff(luma, axis=0)
    edge = np.abs(np.diff(rgb_band, axis=0)).max(axis=2)
    up = np.clip(delta[:-1] / 50, 0, 1) * np.clip((165 - luma[:-2]) / 90, 0, 1)
    down = np.clip(edge[1:] / 60, 0, 1) * np.clip((luma[2:] - 96) / 96, 0, 1)
    down += np.clip(delta[1:] / 90, 0, 0.35)
    # 轮廓有深色描线时优先取进入描线的一边，而非描线外侧的肤色边缘。
    into_ink = (luma[2:] < 55) & (delta[1:] < -18)
    down[into_ink] = 1.55
    observed = valid[y0:y1, x0:x1]
    # 避免在中央亮点上方折入，或追到虹膜下弧而把下方巩膜裁掉。
    halo = cv2.dilate((luma[1:-1] >= WHITE_MIN).astype(np.uint8), np.ones((3, 3), np.uint8))
    up[(np.abs(xs - ring.x) < 0.82 * r) & (halo > 0)] = 0
    anchored_top = known | ((upper < ring.y - r) & flank.any(axis=0))
    anchored_bottom = known | ((lower >= bottom - 0.18 * r) & flank.any(axis=0))

    def follow(response, endpoints, guide, is_upper):
        anchored = anchored_top if is_upper else anchored_bottom
        target = np.where(anchored, endpoints, guide)
        diff = (ys - target) / r
        lo, hi = (-0.40, 0.18) if is_upper else (-0.22, 0.52)
        inside = np.where(anchored, np.abs(ys - target) <= 2, (lo <= diff) & (diff <= hi))
        penalty = np.where(anchored, 0.68 * np.abs(ys - target), 1.6 * diff**2)
        score = response - penalty - 3 * (~inside | ~observed)
        if not is_upper:
            score -= 3 * (anchored & (ys < endpoints))
        indices = seam(score)
        coords = indices + y0
        strong = response[indices, np.arange(len(xs))] >= 0.28
        seen = (strong | (anchored & (np.abs(coords - target) <= 1))) & valid[coords, xs]
        # 孤立尖刺按相邻列插值，但不能裁掉已观测的下方巩膜。
        smooth = np.median(np.stack([coords[:-2], coords[1:-1], coords[2:]]), axis=0).astype(int)
        replace = (np.abs(coords[1:-1] - smooth) > 1) & ~anchored[1:-1]
        coords[1:-1][replace] = smooth[replace]
        seen[1:-1][replace] = False
        return coords, seen

    upper, upper_seen = follow(up, upper, top, True)
    lower, lower_seen = follow(down, lower, bottom, False)
    if (lower < upper).any() or min(upper_seen.mean(), lower_seen.mean()) < 0.22:
        return None
    middle = np.argmin(np.abs(xs - ring.x))
    if not (upper[middle] <= ring.y <= lower[middle]):
        return None
    return Lids(xs, upper, lower, upper_seen, lower_seen)


class Candidate(NamedTuple):
    band: Band
    ring: Ring
    lids: Lids
    score: float


def candidates(rgb: np.ndarray, valid: np.ndarray, white: np.ndarray) -> list[Candidate]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    chroma = np.ptp(rgb, axis=2)
    # 阴影候选仅用于定位，绝不参与亮白计数。
    neutral = white | ((gray >= 120) & (gray < WHITE_MIN) & (chroma <= 30) & valid)
    neutral = cv2.morphologyEx(neutral.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    neutral = (neutral > 0) & valid
    found = []
    for band in lash_bands(gray, valid):
        chords = iris_chords(band, neutral, gray, chroma)
        ring = fit_ring(chords)
        if ring is None or not 0.10 <= ring.radius / band.width <= 0.49:
            continue
        lids = trace_lids(rgb, gray, neutral, valid, band, chords, ring)
        if lids is None:
            continue
        if valid[chords[:, 0], round(ring.x)].mean() < 0.75:
            continue
        darkness = gray[lids.upper - 1, lids.xs].astype(float)
        above = np.median(darkness)
        if above >= 140 or (darkness < 120).mean() < 0.38:
            continue
        # 质量分数是可观测支持度，不是识别正确率或统计概率。
        score = np.mean([min(ring.coverage / 160, 1), 1 - ring.rms / ring.radius,
                         lids.upper_seen.mean(), lids.lower_seen.mean(), (darkness < 120).mean()])
        if score >= 0.52:
            found.append(Candidate(band, ring, lids, float(score)))
    unique = []
    for candidate in sorted(found, key=lambda c: -c.score):
        ring = candidate.ring
        if not any(math.hypot(ring.x - c.ring.x, ring.y - c.ring.y) < ring.radius for c in unique):
            unique.append(candidate)
    return unique


def pair_eyes(found: list[Candidate]) -> tuple[Candidate, Candidate] | None:
    best = None
    best_score = -math.inf
    for i, first in enumerate(found):
        for second in found[i + 1:]:
            left, right = sorted((first, second), key=lambda c: c.ring.x)
            a, b = left.ring, right.ring
            dx, dy = b.x - a.x, abs(a.y - b.y)
            ratio = min(a.radius, b.radius) / max(a.radius, b.radius)
            if left.lids.xs[-1] >= right.lids.xs[0] or ratio < 0.55 or dy > 0.32 * dx:
                continue
            if not 1.1 <= dx / (a.radius + b.radius) <= 7:
                continue
            score = first.score + second.score + ratio - dy / dx
            if score > best_score:
                best, best_score = (left, right), score
    return best


def hex_median(pixels: np.ndarray) -> str | None:
    if not len(pixels):
        return None
    return "#{:02X}{:02X}{:02X}".format(*np.rint(np.median(pixels, axis=0)).astype(int))


def iris_color(patch: np.ndarray, sample: np.ndarray, radius_map: np.ndarray, ys: np.ndarray, cy: float) -> dict:
    """压低外圈、极端亮暗和瞳心影响；用色度加权圆均值避免跨 0° 的误判。"""
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    interior = sample & (radius_map <= 0.88)
    if interior.sum() < 8:
        return {"status": "missing", "sample_px": 0, "hex": None, "hue_deg": None, "hue_confidence": 0.0}
    center = interior & (radius_map <= 0.42)
    if center.any():
        center &= gray <= np.percentile(gray[center], 25)
    low, high = np.percentile(gray[interior], [10, 90])
    mid = interior & (gray >= low) & (gray <= high)
    chroma = np.ptp(patch, axis=2)
    vivid = mid & (chroma >= 24)
    colorful = vivid.sum() >= max(6, 0.20 * mid.sum())
    mask = vivid if colorful else mid
    hue, concentration = None, 0.0
    if colorful:
        hsv = cv2.cvtColor(patch.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
        radians = np.radians(hsv[:, :, 0][mask].astype(float))
        vector = np.average(np.exp(1j * radians), weights=chroma[mask].astype(float))
        concentration = float(abs(vector))
        if concentration >= 0.55:
            hue = round(math.degrees(np.angle(vector)) % 360, 2) % 360
    return {
        "status": "measured" if hue is not None else "hue_uncertain",
        "sample_px": int(mask.sum()), "hex": hex_median(patch[mask]), "hue_deg": hue,
        "hue_confidence": round(concentration, 4),
        "upper_hex": hex_median(patch[interior & (ys < cy)]),
        "lower_hex": hex_median(patch[interior & (ys >= cy)]),
        "central_dark_quartile_hex": hex_median(patch[center]),
    }


def mask_runs(mask: np.ndarray, x0: int, y0: int) -> list[list[int]]:
    return [[y0 + int(y), x0 + int(a), x0 + int(b)]
            for y in np.flatnonzero(mask.any(axis=1)) for a, b in runs(mask[y])]


def partition_white(patch: np.ndarray, aperture: np.ndarray, white: np.ndarray, radius_map: np.ndarray,
                    ring: Ring, x0: int, y0: int) -> dict:
    """只认完全位于可靠虹膜内的局部亮点；跨越外圈的亮白不整块归类。"""
    margin = max(0.75, 2 * ring.rms) / ring.radius
    light = np.zeros_like(white)
    sclera = white & (radius_map > 1 + margin)
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(white.astype(np.uint8))
    details = []
    for idx, (x, y, w, h, area) in enumerate(stats[1:].tolist(), start=1):
        if area > math.pi * ring.radius**2 * 0.15:
            continue
        component = labels == idx
        if radius_map[component].max() > 1 - margin:
            continue
        rim = cv2.dilate(component.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~white
        rim &= aperture
        if not rim.any():
            continue
        contrast = float(gray[component].mean() - gray[rim].mean())
        if contrast < 18:
            continue
        light |= component
        cx, cy = centers[idx] + [x0, y0]
        details.append({
            "area_px": area, "centroid_px": [round(float(cx), 3), round(float(cy), 3)],
            "box_xyxy_half_open": [x0 + x, y0 + y, x0 + x + w, y0 + y + h],
            "offset_in_radii": [round(float(cx - ring.x) / ring.radius, 4),
                                round(float(cy - ring.y) / ring.radius, 4)],
            "contrast_luma": round(contrast, 2),
        })
    unresolved = white & ~(sclera | light)
    return {
        "bright_white_px": int(white.sum()), "catchlight_px": int(light.sum()),
        "sclera_white_px": int(sclera.sum()), "unresolved_white_px": int(unresolved.sum()),
        "catchlights": details,
        "white_runs_y_x0_x1": {
            "catchlight": mask_runs(light, x0, y0), "sclera": mask_runs(sclera, x0, y0),
            "unresolved": mask_runs(unresolved, x0, y0),
        },
    }


def measure_eye(candidate: Candidate, side: str, rgb: np.ndarray, valid: np.ndarray, white: np.ndarray) -> dict:
    band, ring, lids, quality = candidate
    xs, upper, lower, upper_seen, lower_seen = lids
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    y0, y1 = int(upper.min()), int(lower.max()) + 1
    ys = np.arange(y0, y1)[:, None]
    crop = np.s_[y0:y1, x0:x1]
    aperture = (ys >= upper) & (ys <= lower) & valid[crop]
    radius_map = np.hypot(xs - ring.x, ys - ring.y) / ring.radius
    visible_white = aperture & white[crop]
    color = iris_color(rgb[crop], aperture & ~white[crop], radius_map, ys, ring.y)
    partitions = partition_white(rgb[crop], aperture, visible_white, radius_map, ring, x0, y0)
    radius = round(ring.radius, 4)
    return {
        "side": side, "detected": True, "status": "measured", "confidence": round(quality, 4),
        "search_box": list(band.box), "fissure_box": [x0, y0, x1 - 1, y1 - 1],
        "fissure_width_px": x1 - x0, "fissure_height_px": y1 - y0,
        "fissure_area_px": int(aperture.sum()), "max_opening_px": int((lower - upper + 1).max()),
        "upper_lid_px": np.column_stack((xs, upper)).tolist(),
        "lower_lid_px": np.column_stack((xs, lower)).tolist(),
        "upper_observed_fraction": round(float(upper_seen.mean()), 4),
        "lower_observed_fraction": round(float(lower_seen.mean()), 4),
        "upper_inferred_x_half_open": (runs(~upper_seen) + x0).tolist(),
        "lower_inferred_x_half_open": (runs(~lower_seen) + x0).tolist(),
        "iris_center_px": [round(ring.x, 4), round(ring.y, 4)],
        "iris_radius_xy_px": [radius, radius],
        "iris_circle": {
            "status": "fitted", "radius_px": radius, "rms_px": round(ring.rms, 4),
            "support_points_px": ring.support.tolist(), "side_arc_span_deg": round(ring.coverage, 2),
            "visible_px": int((aperture & (radius_map <= 1)).sum()),
            "unobserved_arcs": "inferred",
        },
        "iris_color_hex": color["hex"], "iris_hue_deg": color["hue_deg"], "color": color,
        **partitions,
    }


def compare_hues(left: float | None, right: float | None) -> tuple[float | None, bool | None]:
    if left is None or right is None:
        return None, None
    diff = round(abs((left - right + 180) % 360 - 180), 2)
    return diff, diff >= HUE_GAP


def analyze_eyes(rgb: np.ndarray, valid: np.ndarray | None = None,
                 boxes: dict[str, Box] | None = None) -> dict[str, Any]:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("需要非空的 8 位 RGB 原图")
    h, w = rgb.shape[:2]
    if valid is None:
        valid = np.ones((h, w), dtype=bool)
    if valid.shape != (h, w) or valid.dtype != bool:
        raise ValueError("有效像素必须与原图同宽高且为布尔类型")
    white = bright_white(rgb) & valid
    windows = reference_windows(white, valid, boxes or {})
    found = candidates(rgb, valid, white)
    pair = pair_eyes(found)
    chosen = {}
    flags = []
    center = distance = tilt = None
    if pair:
        chosen = dict(zip(SIDES, pair))
        a, b = (c.ring for c in pair)
        center = round((a.x + b.x) / 2, 4)
        distance = round(math.hypot(b.x - a.x, b.y - a.y), 4)
        tilt = round(math.degrees(math.atan2(b.y - a.y, b.x - a.x)), 3)
    elif len(found) == 1 and found[0].score >= 0.70:
        chosen[SIDES[int(found[0].ring.x >= w / 2)]] = found[0]
        flags.append("只有一眼可定位，眼侧仅按画幅中线推断；不镜像补全对眼。")
    else:
        flags.append("未得到可信眼对。检查遮挡、对比度和裁切，补充正面眼部原图再测。")
    eyes = {}
    for side in SIDES:
        if side not in chosen:
            eyes[side] = {"side": side, "detected": False, "confidence": 0.0, "status": "missing"}
            continue
        eye = measure_eye(chosen[side], side, rgb, valid, white)
        eyes[side] = eye
        if not eye["catchlight_px"]:
            flags.append(f"{side} 无满足严格条件的独立眼神光；不代表原画没有有色反光。")
        if eye["iris_circle"]["side_arc_span_deg"] < 100:
            flags.append(f"{side} 可见弧较短，核对遮挡处拟合圆，尤其是纵向圆心。")
    diff, hetero = compare_hues(*(eyes[side].get("iris_hue_deg") for side in SIDES))
    if hetero is None:
        flags.append("缺眼、色度低或色相分散：异色判定缺测，不按同色处理。")
    return {
        "status": "ok" if hetero is not None else ("partial" if chosen else "missing"),
        "image_size": [w, h], "face_center_x_px": center,
        "reference_scale": {
            "unit": "source_px", "analysis_px_per_source_px": 1,
            "origin": "原图左上像素中心为 (0,0)，x 向右、y 向下，左右按观看者；未旋转或重采样。",
            "intervals": "fissure_box 两端含；search_box、标尺窗、插值区间与逐行白区段均左闭右开。",
            "face_center_x_basis": "由双虹膜圆心水平中点估计，不是实测脸轴。",
            "center_distance_px": distance, "center_line_tilt_deg": tilt,
        },
        "white_rule": {"min_rgb_gte": WHITE_MIN, "max_minus_min_lte": WHITE_SPAN, "alpha_gt": 0},
        "reference_windows": windows, "heterochromia": hetero, "iris_hue_diff_deg": diff,
        "heterochromia_threshold_deg": HUE_GAP,
        "confidence_basis": "质量支持度，非概率：弧跨度、相对拟合残差、上下缘实测列比例及暗睑覆盖率等权。",
        **eyes, "flags": flags,
    }


# 绘图色只用于审图图例，不参与源图检测或材质估计。
INK = {"upper": "deepskyblue", "lower": "darkorange", "inferred": "yellow",
       "fit": "springgreen", "evidence": "white", "reference": "violet",
       "catchlight": "deeppink", "sclera": "cyan", "unresolved": "gold"}


def mark_geometry(canvas: Image.Image, eye: dict, origin=(0, 0), scale=1.0) -> None:
    draw = ImageDraw.Draw(canvas)

    def at(x, y):
        return tuple(round((v - d + 0.5) * scale - 0.5) for v, d in zip((x, y), origin))

    width = 2 if scale > 2 else 1
    cx, cy = eye["iris_center_px"]
    r = eye["iris_circle"]["radius_px"]
    box = [at(cx - r, cy - r), at(cx + r, cy + r)]
    for angle in range(0, 360, 16):
        draw.arc(box, angle, angle + 10, fill=INK["fit"], width=width)
    if scale > 1:
        for sample in eye["iris_circle"]["support_points_px"]:
            x, y = at(*sample)
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=INK["evidence"], outline="black")
    x, y = at(cx, cy)
    tick = 5 if scale > 1 else 2
    draw.line((x - tick, y, x + tick, y), fill=INK["fit"], width=width)
    draw.line((x, y - tick, x, y + tick), fill=INK["fit"], width=width)
    for tag in ("upper", "lower"):
        curve = eye[tag + "_lid_px"]
        inferred = eye[tag + "_inferred_x_half_open"]
        if scale > 1:
            draw.line([at(*p) for p in curve], fill="black", width=width + 2)
        for a, b in zip(curve, curve[1:]):
            key = "inferred" if any(lo <= a[0] < hi for lo, hi in inferred) else tag
            draw.line([at(*a), at(*b)], fill=INK[key], width=width)


def draw_overlay(rgb: np.ndarray, data: dict, out_path: Path) -> None:
    image = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(image)
    for side in SIDES:
        if side in data["reference_windows"]:
            a, b, c, d = data["reference_windows"][side]["box_xyxy_half_open"]
            draw.rectangle((a, b, c - 1, d - 1), outline=INK["reference"])
        if data[side]["detected"]:
            mark_geometry(image, data[side])
    image.save(out_path)


def draw_detail(rgb: np.ndarray, data: dict, out_path: Path) -> None:
    """并排展示原像素、几何证据和白点归类；只在显示时做最近邻缩放。"""
    source = Image.fromarray(rgb)
    panel_w, panel_h = 390, 252
    stride = panel_h + 76
    board = Image.new("RGB", (3 * panel_w + 56, stride * 2 + 82), "midnightblue")
    draw = ImageDraw.Draw(board)
    draw.text((16, 12), "EYE AUDIT   /   VIEWER COORDINATES   /   SOURCE   |   LIDS + IRIS   |   WHITE PARTITION", fill="white")
    for i, key in enumerate(("upper", "lower", "inferred", "fit", "evidence", "catchlight", "sclera", "unresolved")):
        x = 16 + i * 151
        draw.rectangle((x, 40, x + 11, 49), fill=INK[key])
        draw.text((x + 17, 38), key.upper(), fill="white")
    for index, side in enumerate(SIDES):
        eye = data[side]
        y = 62 + index * stride
        if not eye["detected"]:
            draw.text((16, y), side.upper() + "   /   MISSING - NO MIRRORED FILL", fill="white")
            continue
        x0, y0, x1, y1 = eye["fissure_box"]
        cx, cy = eye["iris_center_px"]
        ring = eye["iris_circle"]
        r = ring["radius_px"]
        pad = max(2, round(r * 0.38))
        left, top = max(0, x0 - pad), max(0, min(y0, math.floor(cy - r)) - pad)
        right = min(source.width, x1 + 1 + pad)
        bottom = min(source.height, max(y1 + 1, math.ceil(cy + r)) + pad)
        scale = min(panel_w / (right - left), panel_h / (bottom - top))
        size = (round((right - left) * scale), round((bottom - top) * scale))
        raw = source.crop((left, top, right, bottom)).resize(size, Image.Resampling.NEAREST)
        traced = raw.copy()
        mark_geometry(traced, eye, (left, top), scale)
        partition = Image.blend(Image.new("RGB", size, "black"), raw, 0.46)
        pixels = ImageDraw.Draw(partition)
        for key, spans in eye["white_runs_y_x0_x1"].items():
            for row, start, end in spans:
                a, b = round((start - left) * scale), round((row - top) * scale)
                c, d = round((end - left) * scale), round((row + 1 - top) * scale)
                pixels.rectangle((a, b, max(a, c - 1), max(b, d - 1)), fill=INK[key])
        draw.text((16, y), f"{side.upper()}   /   SOURCE [{left},{right}) x [{top},{bottom})   /   {scale:.2f}x", fill="white")
        for i, tile in enumerate((raw, traced, partition)):
            x = 16 + i * (panel_w + 12)
            board.paste(tile, (x + (panel_w - size[0]) // 2, y + 24 + (panel_h - size[1]) // 2))
        row = y + panel_h + 32
        draw.text((16, row), f"iris {eye['iris_color_hex']}    center ({cx:.2f}, {cy:.2f}) px", fill="white")
        draw.text((panel_w + 28, row), f"r {r:.2f} px    fit RMS {ring['rms_px']:.2f} px    support {len(ring['support_points_px'])}", fill="white")
        draw.text((panel_w * 2 + 40, row),
                  f"white {eye['bright_white_px']} = light {eye['catchlight_px']} + sclera {eye['sclera_white_px']} + ? {eye['unresolved_white_px']}", fill="white")
    board.save(out_path)


def write_report(data: dict, out_dir: Path) -> Path:
    width, height = data["image_size"]
    scale = data["reference_scale"]
    verdict = {True: "异色", False: "未达异色阈值", None: "缺测"}[data["heterochromia"]]
    lines = [
        "# 眼部原画量测与回投工单", "",
        f"原画 {width}×{height} px，按 1:1 分析。{scale['origin']} {scale['intervals']}", "",
        "[原图叠加](eye_overlay.png) · [逐眼对照](eye_detail.png) · [全列坐标、弧点和亮白像素段](eye_spec.json)", "",
        "图例：上缘蓝、下缘橙，黄线为弱证据插值；绿虚线是拟合整圆，白点是实测侧弧。紫框只表示显式标尺。",
        "右栏仅着色严格亮白：粉为独立眼神光，青为巩膜亮白，金为边界或性质未决。", "",
        "眼裂只量有侧向图像证据的可见跨度，端点不外推至被遮挡的眼角，框内不包含外扩的睫毛。", "",
        "## 1. 先对齐双眼，再逐眼复刻", "",
    ]
    if scale["center_distance_px"] is not None:
        lines.append(f"- 虹膜中心距 {scale['center_distance_px']} px，图左到图右连线角 {scale['center_line_tilt_deg']}°（向下为正）。")
        lines.append(f"- 估计中线 x={data['face_center_x_px']}。{scale['face_center_x_basis']} 不从单图换算真实三维尺寸。")
    else:
        lines.append("- 双眼基线缺测，不得从另一眼或画幅比例反推圆心。")
    if data["iris_hue_diff_deg"] is not None:
        lines.append(f"- 两眼色相最短角差 {data['iris_hue_diff_deg']}°，判定：{verdict}（≥{HUE_GAP}° 为异色）。")
    else:
        lines.append("- 异色缺测。不得把缺失值当作 0°。")
    lines += ["", data["confidence_basis"], ""]
    for side, name in zip(SIDES, ("图左", "图右")):
        eye = data[side]
        lines += [f"### {name} / {side}", ""]
        if not eye["detected"]:
            lines += ["缺测：没有可采用的曲线、虹膜、颜色或亮白分区。", ""]
            continue
        color, ring = eye["color"], eye["iris_circle"]
        hue = f"{color['hue_deg']}°" if color["hue_deg"] is not None else "缺测"
        lines += [
            f"- 可见眼裂：框 {eye['fissure_box']}，{eye['fissure_width_px']}×{eye['fissure_height_px']} px，"
            f"最大竖向开度 {eye['max_opening_px']} px，有效面积 {eye['fissure_area_px']} px。支持度 {eye['confidence']}。",
            f"- 按下列列坐标落点（x / 上缘 y / 下缘 y）；用 JSON 全列曲线回投，逐列核对误差，先修最大偏差。",
        ]
        cuts = np.linspace(0, eye["fissure_width_px"] - 1, 7).round().astype(int)
        samples = []
        for i in np.unique(cuts):
            x, u = eye["upper_lid_px"][i]
            samples.append(f"`{x}/{u}/{eye['lower_lid_px'][i][1]}`")
        lines.append("  " + " · ".join(samples))
        for key, label in (("upper", "上"), ("lower", "下")):
            spans = eye[key + "_inferred_x_half_open"]
            reason = "、".join(f"[{a},{b})" for a, b in spans) or "无"
            fraction = eye[key + "_observed_fraction"]
            lines.append(f"- {label}缘有图像证据的列占 {fraction:.1%}，推断区 x：{reason}。")
        lines += [
            f"- 虹膜拟合圆：心 {eye['iris_center_px']}，半径 {ring['radius_px']} px，侧弧 {len(ring['support_points_px'])} 点，"
            f"左右角跨度合计 {ring['side_arc_span_deg']}°，径向残差 RMS {ring['rms_px']} px；遮挡部分为推断。",
            f"- 瞳色中位数 `{color['hex'] or '缺测'}`（{color['sample_px']} px），色相 {hue}，圆集中度 {color['hue_confidence']}。"
            f"上/下半部 `{color.get('upper_hex') or '缺测'}` / `{color.get('lower_hex') or '缺测'}`，"
            f"中央暗样 `{color.get('central_dark_quartile_hex') or '缺测'}`，不等同于瞳孔轮廓。",
            f"- 眼裂内亮白 {eye['bright_white_px']} px = 独立眼神光 {eye['catchlight_px']} + 巩膜亮白 {eye['sclera_white_px']}"
            f" + 未决 {eye['unresolved_white_px']}。仅按独立眼神光的质心和面积落点，不用总白量替代。",
        ]
        for light in eye["catchlights"]:
            lines.append(f"  - 质心 {light['centroid_px']}，面积 {light['area_px']} px；相对圆心偏移 {light['offset_in_radii']} 个半径。")
        lines.append("")
    lines += [
        "## 2. 独立标尺与复算口径", "",
        f"只对原图 alpha>0 的 RGB 统计：minRGB>={WHITE_MIN} 且 span<={WHITE_SPAN}（最大通道减最小通道）。"
        "显式标尺含整窗全部亮白，既不改变自动搜索，也不能代替眼裂内亮白。", "",
    ]
    if not data["reference_windows"]:
        lines.append("- 未指定原图标尺窗；不自动套用其他图片的坐标。")
    for side, ref in data["reference_windows"].items():
        a, b, c, d = ref["box_xyxy_half_open"]
        lines.append(f"- {side}：x=[{a},{c})，y=[{b},{d})，面积 {ref['area_px']} px，有效 {ref['valid_px']} px，亮白 {ref['bright_white_px']} px。")
    lines += ["",
        "主色取眼裂内 0.88R 以内、去亮白及亮度两端各 10% 的像素，优先高色度样本；色相为色度加权圆均值。",
        "眼神光只计可靠圈内有暗邻域的小亮斑。与巩膜相连、落在拟合误差带或性质不明的白点留待人工核对。",
        "", "## 3. 回投复查", "",
        "按相同构图、分辨率和标尺窗重测。分别记录两眼的圆心和半径差（px）、上下缘列偏差（px）、色相差（°）、"
        "独立亮点质心与面积差；推断列、短弧和未决区不当作实测硬约束。", "",
    ]
    lines.extend("- " + flag for flag in data["flags"])
    report = out_dir / "eye_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在原画坐标测量眼裂、虹膜、瞳色和严格亮白分区。")
    parser.add_argument("--avatar", type=Path, required=True, help="单张正面原图")
    parser.add_argument("--out", type=Path, required=True, help="独立结果目录")
    for label in ("left", "right"):
        parser.add_argument("--reference-" + label, nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"),
                            help="可选：按观看者侧别对原图半开窗另计亮白，不改变自动定位")
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    boxes = {side: tuple(box) for side, box in zip(SIDES, (args.reference_left, args.reference_right)) if box}
    try:
        rgb, valid = load_image(args.avatar)
        data = analyze_eyes(rgb, valid, boxes)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    (args.out / "eye_spec.json").write_text(payload + "\n", encoding="utf-8")
    display = rgb.copy()
    display[~valid] = 255
    draw_overlay(display, data, args.out / "eye_overlay.png")
    draw_detail(display, data, args.out / "eye_detail.png")
    report = write_report(data, args.out)
    location = report.name if report.is_absolute() else report.as_posix()
    print(json.dumps({"status": data["status"], "report": location, "heterochromia": data["heterochromia"],
                      "hue_diff": data["iris_hue_diff_deg"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
