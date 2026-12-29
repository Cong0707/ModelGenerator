"""Standalone, reference-locked pixel inspection. Requires only Pillow and NumPy.

--crop and --zones always use original reference coordinates, even after a crop.
An optional UTF-8 JSON file maps names to {"box": [x0,y0,x1,y1]},
{"polygon": [[x,y], ...]}, {"polygons": [ring, ...]} or null (not visible).
Boxes are half-open. Polygon vertices are pixel indices, edges inclusive,
multiple rings form a union. A top-level {"zones": {...}} wrapper is allowed.
Inputs must already be registered. No fitting, masking or resizing by default.
Use --swatches N instead of --render for a standalone foreground palette.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


# Composite in integer units of 1/255 so d == 30 never rounds across the threshold.
DEN = 3 * 255
LEVELS = {"HIGH": (28, 0.35, 0.20), "MEDIUM": (16, 0.15, 0.08)}


def _box(coords, bounds):
    if not isinstance(coords, (tuple, list)) or len(coords) != 4 or not all(type(x) is int for x in coords):
        raise ValueError("box/crop 需要四个整数 [x0,y0,x1,y1)")
    x0, y0, x1, y1 = coords
    if not (bounds[0] <= x0 < x1 <= bounds[2] and bounds[1] <= y0 < y1 <= bounds[3]):
        raise ValueError(f"空框或超出原画测量范围：{coords} 不在 {bounds} 内")
    return list(coords)


def _load_pair(ref_path, ren_path, crop, resize_render):
    with Image.open(ref_path) as ref, Image.open(ren_path) as ren:
        bounds = [0, 0, *ref.size]
        crop = _box(crop, bounds) if crop is not None else bounds
        target = (crop[2] - crop[0], crop[3] - crop[1])
        same_canvas = ren.size == ref.size
        resized = not same_canvas and ren.size != target
        if resized and not resize_render:
            raise ValueError(f"渲染尺寸 {ren.size} 与原画 {ref.size} 或裁区 {target} 不符；"
                             "请先配准，或显式指定 --resize-render（非原生对比）")
        info = {"reference_size": list(ref.size), "render_size": list(ren.size), "crop": crop,
                "render_crop": crop if same_canvas else [0, 0, *ren.size],
                "reference_alpha": "A" in ref.getbands() or "transparency" in ref.info,
                "render_alpha": "A" in ren.getbands() or "transparency" in ren.info,
                "resampling": "LANCZOS" if resized else None, "native": not resized,
                "registration": "配准未验证；仅按输入像素索引配对，不估计位姿"}
        a = ref.crop(crop).convert("RGBA")
        b = (ren.crop(crop) if same_canvas else ren).convert("RGBA")
        if resized:
            b = b.resize(target, Image.Resampling.LANCZOS)
        return np.asarray(a), np.asarray(b), info


def _composite(rgba):
    return 255 * 255 - (255 - rgba[:, :, :3].astype(np.int32)) * rgba[:, :, 3:4]


def _bbox(mask, x0, y0):
    box = Image.fromarray(mask).getbbox()
    if box:
        return [box[0]+x0, box[1]+y0, box[2]+x0, box[3]+y0]
    return None


def _paper(distance, tolerance):
    """Grow plausible paper from border and flat cores, not isolated highlights."""
    near = distance <= tolerance
    flat = distance <= min(tolerance, 1)
    seed = flat.copy()
    for k in (1, 2):
        seed[k:] &= flat[:-k]
        seed[:-k] &= flat[k:]
        seed[:, k:] &= flat[:, :-k]
        seed[:, :-k] &= flat[:, k:]
    seed[[0, -1]] = near[[0, -1]]
    seed[:, [0, -1]] = near[:, [0, -1]]
    # Four-connected frontier. Padding prevents row wrapping; visit a pixel once.
    free = np.pad(near & ~seed, 1)
    stride = free.shape[1]
    pending = free.ravel()
    frontier = np.flatnonzero(np.pad(seed, 1))
    while frontier.size:
        following = []
        for step in (-stride, stride, -1, 1):
            other = frontier + step
            reached = other[pending[other]]
            pending[reached] = False
            following.append(reached)
        frontier = np.concatenate(following)
    return near & ~free[1:-1, 1:-1]


def _silhouette(rgba, has_alpha, crop, alpha_min, tolerance):
    """Use actual coverage where available; never treat inferred paper as alpha."""
    alpha = rgba[:, :, 3]
    if has_alpha:
        fg = alpha >= alpha_min
        meta = {"source": "alpha", "alpha_min": alpha_min, "confidence": "实测阈值",
                "partial_alpha_px": int(((alpha > 0) & (alpha < 255)).sum())}
        if alpha.min() == 255:
            meta["confidence"] = "Alpha 全满，仅能实测画幅覆盖"
    else:
        rgb = rgba[:, :, :3].astype(np.int16)
        edge = np.concatenate([rgb[0], rgb[-1], rgb[1:-1, 0], rgb[1:-1, -1]])
        paper = np.median(edge, axis=0)
        support = (np.abs(edge - paper).max(axis=1) <= tolerance).mean()
        fg = ~_paper(np.abs(rgb - paper).max(axis=2), tolerance)
        meta = {"source": "border_estimate", "border_rgb": paper.tolist(),
                "growth": "边缘近色 + 背景中位色差≤1的平坦十字核心，容差内四连通扩展",
                "tolerance": tolerance, "border_support": float(support),
                "confidence": "推断，边界不稳定" if support < 0.7 else "推断，非真实 Alpha"}
    meta.update(foreground_px=int(fg.sum()), box=_bbox(fg, *crop[:2]),
                edge_px_ltrb=[int(v.sum()) for v in (fg[:, 0], fg[0], fg[:, -1], fg[-1])])
    return fg, meta


def _manual_zones(path, crop):
    if path is None:
        return []
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and "zones" in raw:
        raw = raw["zones"]
    if not isinstance(raw, dict) or not raw:
        raise ValueError("--zones 需要非空的名称→区域 JSON 对象")
    zones = []
    for name, shape in raw.items():
        if not name.strip() or not name.isprintable():
            raise ValueError("分区名称须为可显示的单行文字")
        zone = {"zone": name, "source": "manual", "confidence": "手工指定，未核验语义"}
        if shape is None:
            zone.update(box=None, confidence="缺失：手工标为不可见")
        elif isinstance(shape, dict) and set(shape) == {"box"}:
            zone["box"] = _box(shape["box"], crop)
        else:
            if isinstance(shape, dict) and set(shape) == {"polygon"}:
                rings = [shape["polygon"]]
            elif isinstance(shape, dict) and set(shape) == {"polygons"}:
                rings = shape["polygons"]
            else:
                raise ValueError(f"{name}: 仅接受 box、polygon、polygons 或 null")
            if not isinstance(rings, list) or not rings:
                raise ValueError(f"{name}: 多边形并集为空")
            for ring in rings:
                if not isinstance(ring, list) or len(ring) < 3:
                    raise ValueError(f"{name}: 每个多边形需要至少三个顶点")
                for p in ring:
                    if not isinstance(p, list) or len(p) != 2 or not all(type(v) is int for v in p):
                        raise ValueError(f"{name}: 顶点需要整数 [x,y]")
                    if not (crop[0] <= p[0] < crop[2] and crop[1] <= p[1] < crop[3]):
                        raise ValueError(f"{name}: 顶点 {p} 不在原画测量范围内")
                if not sum(x*v-y*u for (x, y), (u, v) in zip(ring, ring[1:]+ring[:1])):
                    raise ValueError(f"{name}: 多边形退化或有相消的自交")
            xs, ys = zip(*(p for ring in rings for p in ring))
            zone.update(box=[min(xs), min(ys), max(xs)+1, max(ys)+1], polygons=rings)
        zones.append(zone)
    return zones


def _roi(zone):
    """Rasterize on the original grid; translating before filling can flip edge pixels."""
    x0, y0, x1, y1 = zone["box"]
    if "polygons" not in zone:
        return None
    raster = Image.new("L", (x1, y1))
    draw = ImageDraw.Draw(raster)
    for ring in zone["polygons"]:
        draw.polygon([tuple(p) for p in ring], fill=1)
    return np.asarray(raster.crop((x0, y0, x1, y1)), dtype=bool)


def _avg(a, rx, ry):
    """Local mean via an integral image (no filtering of measured pixels)."""
    p = np.pad(a, ((ry, ry), (rx, rx)), mode="edge")
    s = np.pad(p, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.float64).cumsum(axis=1)
    h, w = 2*ry+1, 2*rx+1
    return (s[h:, w:] + s[:-h, :-w] - s[:-h, w:] - s[h:, :-w]) / (h*w)


def _eye_candidates(rgb, fg, crop):
    """Paired local contrast peaks, never ground-truth anatomical landmarks."""
    bounds = _bbox(fg, 0, 0)
    if not bounds or min(bounds[2]-bounds[0], bounds[3]-bounds[1]) < 32:
        return [], {"status": "缺失：前景为空或解析度不足"}
    x0, y0, x1, y1 = bounds
    gray = rgb[y0:y1, x0:x1].mean(axis=2)
    h, w = gray.shape
    r = max(2, min(h, w)//16)
    local = _avg(gray, r, r)
    response = _avg(np.maximum(local-gray, 0) * (local/255)**2, r, r//2)
    response[_avg(fg[y0:y1, x0:x1], r, r) < 0.9] = 0
    mid = w//2
    a, b = response[:, :mid][:, ::-1], response[:, w-mid:]
    pairs = np.minimum(a, b)[:, r:w//3]
    y, dx = (int(v) for v in np.unravel_index(pairs.argmax(), pairs.shape))
    peak, p90 = float(pairs[y, dx]), float(np.percentile(pairs, 90))
    info = {"contrast_peak": peak, "contrast_p90": p90, "radius_px": r}
    if peak < max(2, p90*1.3):
        return [], dict(info, status="缺失：无突出的双侧局部对比峰")
    dx += r
    zones = []
    for side, x in (("left", mid-dx-1), ("right", w-mid+dx)):
        x, cy = x+crop[0]+x0, y+crop[1]+y0
        rx = r + r//2
        box = [max(crop[0], x-rx), max(crop[1], cy-r),
               min(crop[2], x+rx+1), min(crop[3], cy+r+1)]
        zones.append({"zone": f"{side}_eye_candidate", "box": box, "source": "paired_peak",
                      "confidence": "推断：对称对比峰，非眼界；需人工核对", "center_xy": [x, cy]})
    return zones, dict(info, status="推断：假设正脸近似对称，可能命中其他结构")


def _cuts(projection, parts):
    # Positive baseline keeps background differences, even on an empty silhouette.
    cumulative = (projection + max(1.0, float(projection.mean()))).cumsum()
    levels = np.arange(1, parts) * cumulative[-1] / parts
    return sorted({0, len(projection), *(np.searchsorted(cumulative, levels)+1).tolist()})


def _auto_zones(rgb, fg, crop, mode):
    rows = _cuts(fg.sum(axis=1), 4 if mode == "face" else 6)
    zones = []
    for row, (top, bottom) in enumerate(zip(rows, rows[1:]), start=1):
        cols = _cuts(fg[top:bottom].sum(axis=0), 2)
        for col, (left, right) in enumerate(zip(cols, cols[1:]), start=1):
            box = [crop[0]+left, crop[1]+top, crop[0]+right, crop[1]+bottom]
            zones.append({"zone": f"band_{row}_{col}", "source": "projection", "box": box,
                          "confidence": "原画投影分块，非解剖识别"})
    eyes = {"status": "不适用：全身模式"}
    if mode == "face":
        extra, eyes = _eye_candidates(rgb, fg, crop)
        zones.extend(extra)
    return zones, eyes


def _grade(mae, gt30, iou):
    for level, (mae_limit, gt_limit, shape_limit) in LEVELS.items():
        reasons = []
        if mae >= mae_limit:
            reasons.append("MAE")
        if gt30 >= gt_limit:
            reasons.append("gt30")
        if iou is not None and iou <= 1-shape_limit:
            reasons.append("剪影")
        if reasons:
            return level, reasons
    return "LOW", []


def _measure(zone, crop, delta, error, ref_fg, ren_fg):
    if zone["box"] is None:
        return dict(zone, pixels=0, mae=None, gt30=None, gt30_pct=None, gt30_px=None,
                    silhouette_iou=None, severity="N/A", reasons=["缺失"])
    x0, y0, x1, y1 = zone["box"]
    region = np.s_[y0-crop[1]:y1-crop[1], x0-crop[0]:x1-crop[0]]
    roi = _roi(zone)
    d, channels = error[region], delta[region]
    a, b = ref_fg[region], ren_fg[region]
    above = d > 30*DEN
    if roi is None:
        values, peak = d, d
    else:
        values, channels = d[roi], channels[roi]
        peak = np.where(roi, d, -1)
        above &= roi
        a, b = a & roi, b & roi
    count = int(values.size)
    mae = float(values.mean()/DEN)
    gt_px = int(above.sum())
    gt30 = gt_px/count
    py, px = np.unravel_index(peak.argmax(), d.shape)
    signed = channels.reshape(-1, 3).mean(axis=0)/255
    mae_rgb = np.abs(channels).reshape(-1, 3).mean(axis=0)/255
    union = a | b
    total, shared = int(union.sum()), int((a & b).sum())
    iou = shared/total if total else None
    severity, reasons = _grade(mae, gt30, iou)
    return dict(
        zone, pixels=count, mae=mae, mae_rgb=mae_rgb.tolist(), delta_rgb=signed.tolist(),
        luma_delta=float(signed @ [0.2126, 0.7152, 0.0722]),
        gt30=gt30, gt30_px=gt_px, gt30_pct=100*gt30, gt30_box=_bbox(above, x0, y0),
        peak_error=float(d[py, px]/DEN), peak_xy=[x0+int(px), y0+int(py)] if d[py, px] else None,
        silhouette_iou=iou, union_px=total, intersection_px=shared,
        missing_px=int(a.sum())-shared, excess_px=int(b.sum())-shared,
        union_mae=float(d[union].mean()/DEN) if total else None,
        union_gt30_pct=100*int((above & union).sum())/total if total else None,
        severity=severity, reasons=reasons,
    )


def _heatmap(path, ref, ren, error):
    """No labels/padding in the diagnostic strip: every panel is exactly 3W x 3H."""
    h, w = error.shape
    d = error / DEN
    heat = np.stack([4.5*d, 4*(d-25), 4*(d-60)], axis=2).clip(0, 255).astype(np.uint8)
    strip = Image.new("RGB", (9*w, 3*h))
    for i, pixels in enumerate((ref, ren, heat)):
        tile = Image.fromarray(pixels).resize((3*w, 3*h), Image.Resampling.NEAREST)
        strip.paste(tile, (3*w*i, 0))
        tile.close()
    strip.save(path)
    strip.close()


def _value(number, places=3):
    return "N/A" if number is None else f"{number:.{places}f}"


def _overlay(path, crop, ref, ren, a, b, zones):
    """Separate review image. Never modifies the diagnostic strip or measured pixels."""
    h, w = a.shape
    scale = min(2, 720/w, 1050/h)
    pw, ph = max(1, round(w*scale)), max(1, round(h*scale))
    pad, top, row = 16, 36, 21
    width = max(800, 2*pw+3*pad)
    x_a, x_b = pad, width//2+pad//2
    canvas = Image.new("RGB", (width, top+ph+row*(len(zones)+2)+pad), "#151922")
    draw = ImageDraw.Draw(canvas)
    blend = (ref.astype(np.uint16)+ren)//2
    blend[a & ~b] = (255, 76, 102)
    blend[b & ~a] = (23, 213, 242)
    for x, pixels in ((x_a, ref), (x_b, blend.astype(np.uint8))):
        canvas.paste(Image.fromarray(pixels).resize((pw, ph), Image.Resampling.NEAREST), (x, top))
    draw.text((x_a, 10), "REF  /  AUTO  +  PEAK CANDIDATES", fill="white")
    draw.text((x_b, 10), "50:50  /  MANUAL", fill="white")
    draw.text((x_b+122, 10), "- missing", fill="#ff4c66")
    draw.text((x_b+201, 10), "+ excess", fill="#17d5f2")
    styles = {"HIGH": "#ff9065", "MEDIUM": "#ffda69", "LOW": "#8be6bb", "N/A": "#a4a8b0"}
    columns = [0, .065, .16, .42, .52, .63, .74, .86]
    legend = top+ph+pad
    labels = ["ID", "LEVEL", "ZONE / SEE REPORT", "MAE", "gt30 %", "IoU", "MISSING", "EXCESS"]
    for column, text in zip(columns, labels):
        draw.text((pad+column*(width-2*pad), legend), text, fill="#a8bada")
    anchors = []
    for i, zone in enumerate(zones, 1):
        color = styles[zone["severity"]]
        label = zone["zone"] if zone["zone"].isascii() else "see report #"+zone["id"]
        fields = [zone["id"], zone["severity"], label[:28], _value(zone["mae"]),
                  _value(zone["gt30_pct"], 2), _value(zone["silhouette_iou"], 4),
                  str(zone.get("missing_px", "-")), str(zone.get("excess_px", "-"))]
        for column, text in zip(columns, fields):
            draw.text((pad+column*(width-2*pad), legend+row*i), text, fill=color)
        if zone["box"] is None:
            continue
        offset = x_b if zone["source"] == "manual" else x_a

        def point(x, y):
            return offset+int((x-crop[0])*pw/w), top+int((y-crop[1])*ph/h)

        x0, y0, x1, y1 = zone["box"]
        rings = zone.get("polygons", [[(x0, y0), (x1-1, y0), (x1-1, y1-1), (x0, y1-1)]])
        for ring in rings:
            line = [point(x, y) for x, y in ring]
            draw.line(line+[line[0]], fill="black", width=3)
            draw.line(line+[line[0]], fill=color, width=1)
            anchors.append((zone["id"], color, offset, *line[0]))
    occupied = []
    for tag, color, offset, x, y in sorted(anchors):
        positions = [(2, 2), (2, -18), (-32, 2), (-32, -18), (34, 2), (2, 20)]
        for dx, dy in positions:
            tx, ty = x+dx, y+dy
            if not (offset <= tx <= offset+pw-30 and top <= ty <= top+ph-16):
                continue
            if any(abs(tx-u) < 31 and abs(ty-v) < 17 for u, v in occupied):
                continue
            occupied.append((tx, ty))
            draw.line([(x, y), (tx+14, ty+7)], fill=color)
            draw.rectangle((tx, ty, tx+29, ty+15), fill=color)
            draw.text((tx+3, ty+1), tag, fill="black")
            break
    canvas.save(path)


def _action(zone, inferred):
    if zone["severity"] == "N/A":
        return "不可见：补同视角原画及区域，不插值补分。"
    if zone["severity"] == "LOW":
        return "保留基线，复核局部极值。"
    hints = []
    if "剪影" in zone["reasons"]:
        if inferred:
            hints.append("先核验估算背景")
        hints.append("检查缺口/遮挡" if zone["missing_px"] > zone["excess_px"] else "检查外溢/错位")
    if abs(zone["luma_delta"]) >= 8:
        hints.append("检查局部偏亮" if zone["luma_delta"] > 0 else "检查局部偏暗")
    if not hints:
        hints.append("核对峰值处边线位置及通道偏色")
    mae, gt, shape = LEVELS[zone["severity"]]
    if "MAE" in zone["reasons"]:
        hints.append(f"复测 MAE < {mae}")
    if "gt30" in zone["reasons"]:
        limit = (round(100*gt)*zone["pixels"]-1)//100
        hints.append(f"超差至少减少 {zone['gt30_px']-limit} px 至 ≤{limit} px")
    if "剪影" in zone["reasons"]:
        hints.append(f"确认剪影有效后复查 IoU > {1-shape:.2f}")
    return "；".join(hints)+"。"


def _workorder(result):
    full, meta = result["full"], result["comparison"]
    eyes = result["eye_candidates"]
    lines = [
        f"# 逐像素整改工单 · {result['mode']}", "",
        f"- 原画测量框 {meta['crop']}，尺寸 {result['size']}。坐标左上为原点，x 向右 y 向下，框右下界不含。",
        f"- {'原生像素实测，未缩放' if meta['native'] else '非原生：渲染已显式缩放至原画网格'}；{meta['registration']}。",
        f"- 全幅 {full['pixels']} px，MAE {full['mae']:.4f}，gt30 {full['gt30_px']} px ({full['gt30_pct']:.3f}%)。"
        f"剪影 IoU {_value(full['silhouette_iou'], 5)}，缺 {full['missing_px']} px、多 {full['excess_px']} px。",
        "- RGB 按透明度合成至白底。误差 d 为三通道绝对差均值；MAE 和 d>30 占比含分区内所有像素，不扣背景。",
    ]
    for name, mask in zip(("原画", "渲染"), result["silhouettes"].values()):
        detail = (f"Alpha ≥ {mask['alpha_min']}" if mask["source"] == "alpha" else
                  f"边缘中位背景 ±{mask['tolerance']}，边缘符合率 {mask['border_support']:.1%}")
        lines.append(f"- {name}剪影：{mask['confidence']}（{detail}）；前景 {mask['foreground_px']} px，"
                     f"触边量〔左上右下〕{mask['edge_px_ltrb']}。框外未知。")
    lines.extend([
        "- 剪影任一方为估算时，所有 IoU 与缺多量均为代理值；前景并集为空时记 N/A。",
        f"- 眼区候选：{eyes['status']}。自动块来自原画前景投影并覆盖全幅，非部位真值。手工区、候选区可重叠，不相加。",
        f"- [原画 / 渲染 / 热图，最近邻 3×]({result['heatmap_png']}) · [编号及 50% 叠图]({result['overlay_png']})。",
        "", "## 同视角修订顺序", "",
        "先核对配准和分区。HIGH / MEDIUM 任一项达线即触发（只用于排序，不代表验收）：",
    ])
    for level, (mae, gt, shape) in LEVELS.items():
        lines.append(f"- {level}：MAE ≥ {mae} 或 gt30 ≥ {gt:.0%} 或剪影 IoU ≤ {1-shape:.2f}。")
    lines.extend([
        "", "下轮固定同一输入口径，优先令触发项退到阈值内，复查其他分区有无回退。ΔY′ 为渲染减原画，建议并非原因诊断。", "",
        "|编号 / 等级|区域 / 来源|原画框 / 峰值点|MAE / ΔY′|gt30 px / 总数 / 占比|IoU / 缺 / 多|触发项与建议|",
        "|---|---|---|---:|---:|---:|---|",
    ])
    for z in result["zones"]:
        label = z["zone"].replace("|", "\\|")
        prefix = f"|{z['id']} / {z['severity']}|{label} · {z['confidence']}|"
        if z["box"] is None:
            lines.append(prefix+f"—|—|—|—|{z['action']}|")
            continue
        lines.append(prefix+f"{z['box']} / {z['peak_xy'] or '无'}|{z['mae']:.4f} / {z['luma_delta']:+.2f}|"
                     f"{z['gt30_px']} / {z['pixels']} / {z['gt30_pct']:.2f}%|"
                     f"{_value(z['silhouette_iou'], 4)} / {z['missing_px']} / {z['excess_px']}|"
                     f"{'、'.join(z['reasons'])} {z['action']}|")
    return "\n".join(lines)+"\n"


def run_diff(ref_path: Path, ren_path: Path, out_dir: Path, mode: str = "face", *,
             zones: Path | None = None, crop=None, resize_render: bool = False,
             alpha_min: int = 128, border_tolerance: int = 12) -> dict[str, Any]:
    """Return the same structure saved to disk. Artifact names are relative to out_dir."""
    if mode not in ("face", "body"):
        raise ValueError("mode 必须为 face 或 body")
    if not 1 <= alpha_min <= 255 or not 0 <= border_tolerance <= 255:
        raise ValueError("alpha-min 应在 1..255，border-tolerance 应在 0..255")
    ref, ren, comparison = _load_pair(ref_path, ren_path, crop, resize_render)
    crop = comparison["crop"]
    manual = _manual_zones(zones, crop)
    ref_fg, ref_meta = _silhouette(ref, comparison["reference_alpha"], crop, alpha_min, border_tolerance)
    ren_fg, ren_meta = _silhouette(ren, comparison["render_alpha"], crop, alpha_min, border_tolerance)
    inferred = ref_meta["source"] != "alpha" or ren_meta["source"] != "alpha"
    ref_scaled, ren_scaled = _composite(ref), _composite(ren)
    delta = ren_scaled-ref_scaled
    error = np.abs(delta).sum(axis=2, dtype=np.int32)
    ref_rgb, ren_rgb = (ref_scaled//255).astype(np.uint8), (ren_scaled//255).astype(np.uint8)
    del ref_scaled, ren_scaled, ref, ren
    auto, eyes = _auto_zones(ref_rgb, ref_fg, crop, mode)
    full = _measure({"box": crop}, crop, delta, error, ref_fg, ren_fg)
    reports = []
    for group, items in (("A", auto), ("M", manual)):
        for i, zone in enumerate(items, 1):
            item = _measure(zone, crop, delta, error, ref_fg, ren_fg)
            item.update(id=f"{group}{i:02}", action=_action(item, inferred))
            reports.append(item)
    priority = ("HIGH", "MEDIUM", "LOW", "N/A")
    reports.sort(key=lambda z: (priority.index(z["severity"]), -(z["mae"] or 0)))
    h, w = error.shape
    result = {
        "mode": mode, "size": [w, h], "comparison": comparison,
        "method": {
            "coordinates": "原画左上原点，x 向右、y 向下；框右下不含；多边形含边、环取并集",
            "rgb": "8-bit encoded RGB over white; integer numerator / 255, no pre-rounding",
            "error": "d=mean(abs(render-reference), RGB); MAE=mean(d); gt30=fraction(d>30)",
            "scope": "full and each ROI include background. union_* uses silhouette union only.",
            "luma_delta": "0.2126*dR + 0.7152*dG + 0.0722*dB, render minus reference",
            "heatmap": "ref | render | clip(4.5*d, 4*(d-25), 4*(d-60)); uint8 floor; 3x nearest",
            "projection": "按原画前景行列投影加均值底重分块，覆盖测量框；手工区与双眼候选独立统计",
            "severity_mae_gt30_one_minus_iou": {k: list(v) for k, v in LEVELS.items()},
        },
        "silhouettes": {"reference": ref_meta, "render": ren_meta},
        "silhouette_inferred": inferred, "silhouette_iou": full["silhouette_iou"],
        "alpha_iou": None if inferred else full["silhouette_iou"],
        "global_fg_mae": full["union_mae"], "global_gt30_pct": full["union_gt30_pct"],
        "full": full, "zones": reports, "eye_candidates": eyes,
        "heatmap_png": "visual_diff_heatmap.png", "overlay_png": "visual_diff_overlay.png",
        "workorder_md": "visual_diff_workorder.md",
    }
    out = Path(out_dir)
    inputs = {Path(p).resolve() for p in (ref_path, ren_path, zones) if p is not None}
    for name in (result["heatmap_png"], result["overlay_png"], result["workorder_md"], "visual_diff.json"):
        if (out/name).resolve() in inputs:
            raise ValueError("输出将覆盖输入，请指定独立 --out")
    out.mkdir(parents=True, exist_ok=True)
    _heatmap(out/result["heatmap_png"], ref_rgb, ren_rgb, error)
    _overlay(out/result["overlay_png"], crop, ref_rgb, ren_rgb, ref_fg, ren_fg, reports)
    (out/result["workorder_md"]).write_text(_workorder(result), encoding="utf-8")
    (out/"visual_diff.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                                   allow_nan=False)+"\n", encoding="utf-8")
    return result


def _pigments(samples, count):
    """Deterministic weighted clustering of occupied sRGB cells, not the white composite."""
    if not len(samples):
        return []
    # Fold repeated pixels into a 5-bit index, but compute the means from all eight bits.
    r, g, b = (samples.astype(np.int32) >> 3).T
    code = (r << 10) | (g << 5) | b
    mass = np.bincount(code)
    present = mass > 0
    weights = mass[present]
    colors = np.column_stack([np.bincount(code, channel)[present] for channel in samples.T]) / weights[:, None]
    size = min(count, len(colors))
    # Start from the dominant colour. Add distinct well-supported highlights and shadows.
    centres = [colors[weights.argmax()]]
    distance = np.full(len(colors), np.inf)
    for _ in range(1, size):
        distance = np.minimum(distance, ((colors-centres[-1])**2).sum(1))
        centres.append(colors[np.argmax(weights*distance)])
    centres = np.array(centres)
    previous = None
    for _ in range(24):
        assignments = np.argmin(((colors[:, None]-centres)**2).sum(2), axis=1)
        if previous is not None and np.array_equal(assignments, previous):
            break
        previous = assignments
        for i in range(size):
            take = assignments == i
            if take.any():
                centres[i] = np.average(colors[take], axis=0, weights=weights[take])

    def hex8(point):
        return "#" + "".join(f"{round(float(v)):02X}" for v in point)

    result = []
    for i in range(size):
        take = assignments == i
        if not take.any():
            continue
        group, pixels = colors[take], weights[take]
        order = np.argsort(group @ [.2126, .7152, .0722])
        total = int(pixels.sum())
        # These are apparent image tones and can include different materials.
        a, b = np.searchsorted(pixels[order].cumsum(), (.12*total, .88*total))
        result.append(dict(shadow=hex8(group[order[a]]), base=hex8(centres[i]),
                           light=hex8(group[order[b]]), pixels=total, share=total/len(samples)))
    return sorted(result, key=lambda x: -x["pixels"])


def swatches(ref_path, out, count, *, crop=None, zones=None, alpha_min=128, border_tolerance=12):
    """A single drawing can seed a palette; no dummy comparison render is needed."""
    if not 1 <= count <= 16 or not 1 <= alpha_min <= 255 or not 0 <= border_tolerance <= 255:
        raise ValueError("颜色数应为 1..16，alpha-min 为 1..255，border-tolerance 为 0..255")
    with Image.open(ref_path) as image:
        bounds = [0, 0, *image.size]
        crop = _box(crop, bounds) if crop is not None else bounds
        alpha = "A" in image.getbands() or "transparency" in image.info
        rgba = np.asarray(image.crop(crop).convert("RGBA"))
    fg, info = _silhouette(rgba, alpha, crop, alpha_min, border_tolerance)
    areas = _manual_zones(zones, crop) or [{"zone": "选区", "box": crop}]
    lines = ["# 参考图前景色卡", "", f"取样框 {crop}，前景：{info['confidence']}。",
             "明暗为同组像素的亮度 12% / 88% 分位色，中色为加权均色。色卡描述成片，不是线性材质反照率。",
             "建议用裁框或单独分区避开遮挡、高光与相邻衣料；分区可重叠，比例仅在各自前景内有效。", ""]
    records = []
    for area in areas:
        colors = []
        if area["box"] is not None:
            left, top, right, bottom = area["box"]
            rect = np.s_[top-crop[1]:bottom-crop[1], left-crop[0]:right-crop[0]]
            allowed = fg[rect].copy()
            mask = _roi(area)
            if mask is not None:
                allowed &= mask
            colors = _pigments(rgba[rect][allowed, :3], count)
        records.append(dict(area, swatches=colors))
        lines.extend(["## " + area["zone"], ""])
        if not colors:
            lines.extend(["未测得可见前景。", ""])
            continue
        lines.extend(["|阴影|主色|受光|前景像素|占比|", "|---|---|---|---:|---:|"])
        for row in colors:
            lines.append("|`{shadow}`|`{base}`|`{light}`|{pixels}|{share:.2%}|".format(**row))
        lines.append("")
    target = Path(out) / "swatches.md"
    if target.resolve() in {Path(p).resolve() for p in (ref_path, zones) if p is not None}:
        raise ValueError("色卡输出不能覆盖输入")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, required=True, help="原画（可为整张多视图）")
    task = ap.add_mutually_exclusive_group(required=True)
    task.add_argument("--render", type=Path, help="已配准的整图或对应裁区")
    task.add_argument("--swatches", type=int, metavar="N", help="仅取色，每个可见区最多 N 组，1 至 16")
    ap.add_argument("--out", type=Path, required=True, help="每组对比使用独立目录")
    ap.add_argument("--mode", choices=["face", "body"], default="face")
    ap.add_argument("--zones", type=Path, help="可选手工区域 JSON；与自动区域共存")
    ap.add_argument("--crop", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"), help="原画半开框")
    ap.add_argument("--resize-render", action="store_true", help="尺寸不符时允许重采样，仅供非原生诊断")
    ap.add_argument("--alpha-min", type=int, default=128, help="前景最小 Alpha，默认 128")
    ap.add_argument("--border-tolerance", type=int, default=12, help="无 Alpha 时边缘背景容差，默认 12")
    args = ap.parse_args()
    try:
        if args.swatches is not None:
            if args.resize_render:
                raise ValueError("单图取色不使用渲染重采样")
            cards = swatches(args.ref, args.out, args.swatches, crop=args.crop, zones=args.zones,
                             alpha_min=args.alpha_min, border_tolerance=args.border_tolerance)
            print(json.dumps({"status": "ok", "areas": len(cards), "palette": "swatches.md",
                              "groups": sum(len(r["swatches"]) for r in cards)}))
            return 0
        result = run_diff(args.ref, args.render, args.out, args.mode, zones=args.zones, crop=args.crop,
                          resize_render=args.resize_render, alpha_min=args.alpha_min,
                          border_tolerance=args.border_tolerance)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    print(json.dumps({"status": "ok", "native": result["comparison"]["native"],
                      "iou": result["silhouette_iou"], "inferred": result["silhouette_inferred"],
                      "mae": result["full"]["mae"], "gt30": result["full"]["gt30"],
                      "workorder": result["workorder_md"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
