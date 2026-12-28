"""从横排正交原画估测体量，回读 OBJ 后校验。仅作几何约束，不是可绑定拓扑。

python voxel_hull.py --sheet sheet.png --out result --res 120 --height 1.7
方向依赖排版声明，不做文字识别。--order front,side 允许明确缺少背面。
可选 --boxes JSON 文件按排版顺序给出 [x0,y0,x1,y1] 裁窗列表。
可选 --constraints JSON 文件是 {z_mm,width_mm,depth_mm[,cx_mm,cy_mm]} 数组，
只在给定高度范围内插值限宽和限深；单行限定最近一层。长度单位见字段后缀。
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes


@dataclass
class View:
    name: str
    mask: np.ndarray
    box: tuple[int, int, int, int]
    center: float
    sign: int
    mpp: float
    quality: dict

    @property
    def axis(self):
        return int(self.name == "side")

    def u(self, coordinate):
        return self.center + self.sign * coordinate / self.mpp

    def v(self, z):
        return self.box[3] - z / self.mpp

    def metadata(self):
        affine = np.zeros((2, 4))
        affine[0, self.axis] = self.sign / self.mpp
        affine[0, 3] = self.center
        affine[1, 2:] = (-1 / self.mpp, self.box[3])
        return {"bbox_xyxy_px": list(self.box), "mask": self.name + "_mask.png",
                "area_px": int(self.mask.sum()), "origin_uv_px": [self.center, self.box[3]],
                "mm_per_pixel": self.mpp * 1000, "world_xyz1_m_to_sheet_uv_px": affine.tolist(),
                "horizontal_axis": ("+" if self.sign > 0 else "-") + "XY"[self.axis],
                **self.quality}


def _rim(image):
    return np.concatenate((image[0], image[-1], image[1:-1, 0], image[1:-1, -1]))


def _contrast(image, threshold=None):
    """透明底取不透明度；否则估计边界的稳健背景，不匹配任何固定调色板。"""
    alpha = image[:, :, 3] if image.shape[2] == 4 else None
    if alpha is not None and np.median(_rim(alpha)) < np.max(alpha) / 2:
        score = alpha
        auto = int((float(np.median(_rim(alpha))) + int(alpha.max())) / 2)
        method = "opacity"
    else:
        rgb = image[:, :, :3].astype(np.int16)
        background = np.median(_rim(rgb), axis=0).astype(np.int16)
        score = np.max(np.abs(rgb - background), axis=2).astype(np.uint8)
        noise = float(np.percentile(_rim(score), 90))
        auto = int(min(254, noise + max(2, np.percentile(score, 99) * 0.055)))
        method = "border_contrast"
    threshold = auto if threshold is None else threshold
    if not 0 <= threshold < 255:
        raise ValueError("--threshold 必须为 0..254 的整数")
    return score, threshold, method


def _mask(score, threshold):
    radius = round(min(score.shape) / 900)
    mask = (score > threshold).astype(np.uint8)
    if radius:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def _components(binary):
    """去掉稀薄框线，以有实心支撑的长连通域定位各栏。"""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    rects = stats[1:].astype(np.int64)
    x, y, w, h, area = rects.T
    valid = (area >= w * h * 0.035) & (w >= 2) & (h >= 2)
    return labels, [(int(i + 1), *map(int, rects[i])) for i in np.flatnonzero(valid)]


def _windows(binary, count):
    _, rects = _components(binary)
    height, width = binary.shape
    biggest = max((r[-1] for r in rects), default=0)
    spans = sorted((x, x + w) for _, x, _, w, h, a in rects
                   if h >= height * 0.18 and a >= biggest * 0.055)
    groups = []
    for left, right in spans:
        if groups and left < groups[-1][1]:
            groups[-1][1] = max(right, groups[-1][1])
        else:
            groups.append([left, right])
    if len(groups) != count:
        raise ValueError(f"实测 {len(groups)} 栏，--order 要求 {count} 栏。请核对 --order、--threshold 或提供 --boxes，拒绝等分猜测")
    cuts = [0] + [(a[1] + b[0]) // 2 for a, b in zip(groups, groups[1:])] + [width]
    return [[x0, 0, x1, height] for x0, x1 in zip(cuts, cuts[1:])]


def _subject(binary, window):
    x0, y0, x1, y1 = window
    labels, regions = _components(binary[y0:y1, x0:x1])
    if not regions:
        raise ValueError(f"原画裁窗 {window} 内缺少可测主体")
    main = max(regions, key=lambda r: r[-1])
    top, bottom = main[2], main[2] + main[4]
    # 同一高度带的离散块保留；不将上下方排版标签及整栏外框并入轮廓。
    keep = [idx for idx, _, y, _, h, area in regions
            if area >= main[-1] * 0.0004 and h <= 1.05 * main[4] and top <= y + h / 2 <= bottom]
    fg = np.isin(labels, keep)
    yy, xx = np.where(fg)
    l, t, r, b = int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)
    clipped = l == 0 or t == 0 or r == x1 - x0 or b == y1 - y0
    return fg[t:b, l:r].copy(), (x0 + l, y0 + t, x0 + r, y0 + b), len(keep), clipped


def _iou(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def segment_sheet(image, height_m, order=("front", "side", "back"), side_facing="left",
                  threshold=None, boxes=None, centers=None):
    if sorted(order) not in (["back", "front", "side"], ["front", "side"]):
        raise ValueError("--order 需且仅需 front、side 以及可选 back，各一次")
    if side_facing not in ("left", "right"):
        raise ValueError("--side-facing 必须是 left 或 right")
    if centers is not None and len(centers) != len(order):
        raise ValueError("--centers 必须按排版顺序逐栏给出原画水平中心")
    score, cut, method = _contrast(image, threshold)
    binary = _mask(score, cut)
    windows = _windows(binary, len(order)) if boxes is None else boxes
    if not isinstance(windows, list) or len(windows) != len(order):
        raise ValueError("--boxes 的裁窗数必须与 --order 一致")
    h, w = score.shape
    for box in windows:
        if not (isinstance(box, list) and len(box) == 4 and all(type(i) is int for i in box)
                and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
            raise ValueError("裁窗应为图内有效整数 [x0,y0,x1,y1]，右下不含")
    step = max(1, round(cut * 0.2))
    cuts = [max(0, cut - step), min(254, cut + step)]
    variants = [_mask(score, c) for c in cuts]
    views = {}
    for i, (name, window) in enumerate(zip(order, windows)):
        mask, box, kept, clipped = _subject(binary, window)
        x0, y0, x1, y1 = box
        # 行中点中位数比全框中心对少量横向伸出的像素更稳健。
        mids = (mask.argmax(1) + mask.shape[1] - mask[:, ::-1].argmax(1)) / 2
        center = float(x0 + np.median(mids[mask.any(1)])) if centers is None else centers[i]
        if not x0 <= center <= x1:
            raise ValueError(f"{name} 的 --centers 不在主体坐标范围内")
        # 扰动后重新选主体，以原图坐标对齐计算，不截掉向外扩大的区域。
        scores = []
        for variant in variants:
            try:
                other, (l, t, r, b), _, _ = _subject(variant, window)
            except ValueError:
                scores.append(0.0)
                continue
            x, y, end_x, end_y = max(l, x0), max(t, y0), min(r, x1), min(b, y1)
            common = 0
            if x < end_x and y < end_y:
                common = np.count_nonzero(mask[y-y0:end_y-y0, x-x0:end_x-x0] & other[y-t:end_y-t, x-l:end_x-l])
            scores.append(float(common / (mask.sum() + other.sum() - common)))
        quality = {"window_xyxy_px": window, "components": kept, "touches_window": clipped,
                   "threshold_iou": scores, "confidence": min(scores),
                   "center_source": "median_of_row_extents" if centers is None else "provided"}
        sign = -1 if name == "back" or (name == "side" and side_facing == "right") else 1
        views[name] = View(name, mask, box, center, sign, height_m / (y1 - y0), quality)
    info = {"method": method, "threshold": cut, "perturbations": cuts,
            "windows": "manual" if boxes is not None else "connected_components",
            "confidence_definition": "阈值上下扰动并重新分割后，与当前掩膜的最低原画 IoU。仅衡量分割稳定性，不是方向、身份或深度正确率。"}
    return views, info


def split_three_views(rgb):
    views, _ = segment_sheet(rgb, 1.0)
    return {k: v.mask for k, v in views.items()}


def constraints_from(rows, height_mm):
    keys = ("z_mm", "width_mm", "depth_mm", "cx_mm", "cy_mm")
    if not isinstance(rows, list) or not rows:
        raise ValueError("--constraints 需非空截面数组")
    out = []
    for row in rows:
        if not isinstance(row, dict) or not set(keys[:3]) <= row.keys() <= set(keys):
            raise ValueError("截面必填 z_mm、width_mm、depth_mm，可选 cx_mm、cy_mm")
        if not all(type(v) in (int, float) and math.isfinite(v) for v in row.values()):
            raise ValueError("截面值必须为有限数值")
        if not 0 <= row["z_mm"] <= height_mm or min(row["width_mm"], row["depth_mm"]) <= 0:
            raise ValueError("截面高度超出指定范围，或截面尺寸非正")
        out.append([row.get(k, 0.0) for k in keys])
    profile = np.array(sorted(out), dtype=float)
    if np.any(np.diff(profile[:, 0]) == 0):
        raise ValueError("不接受重复截面高度")
    return profile


def _limit(profile, z_mm, pitch_mm):
    # 控制点经米 / 格 / 毫米往返后，层边界可能相差数个浮点尾数。
    tolerance = pitch_mm/2 + max(1, abs(z_mm))*1e-12
    if profile is None or not profile[0, 0] - tolerance <= z_mm <= profile[-1, 0] + tolerance:
        return None
    return [float(np.interp(z_mm, profile[:, 0], col)) for col in profile[:, 1:].T]


def _sample(view, positions, z):
    # 每个体素投影中心落在原画的哪个像素内；边界外绝不复制边缘数据。
    u = np.floor(view.u(positions)).astype(int) - view.box[0]
    v = np.floor(view.v(z)).astype(int) - view.box[1]
    h, w = view.mask.shape
    good = (0 <= u) & (u < w)
    grid = np.zeros((len(z), len(u)), dtype=bool)
    grid[:, good] = view.mask[v.clip(0, h-1)[:, None], u[good]]
    grid[(v < 0) | (v >= h)] = False
    return grid


def _face_graph(faces, n):
    """面按共边连通；同一个点上的两片独立扇区不算连通。"""
    start = faces.ravel().astype(np.int64)
    end = np.roll(faces, -1, axis=1).ravel()
    keys = np.minimum(start, end) * n + np.maximum(start, end)
    order = keys.argsort()
    adjacent = keys[order[:-1]] == keys[order[1:]]
    a, b = order[:-1][adjacent], order[1:][adjacent]
    size = (len(faces),) * 2
    graph = csr_matrix((np.ones(len(a), np.uint8), (a // 3, b // 3)), shape=size)
    count, components = connected_components(graph, directed=False)
    degrees = np.diff(np.r_[0, np.flatnonzero(~adjacent) + 1, len(order)])
    return count, components, degrees, start, a, b


def _signed_parts(vertices, faces):
    p, q, r = (vertices - vertices.mean(0))[faces].transpose(1, 0, 2)
    return np.einsum("ij,ij->i", p, np.cross(q, r)) / 6


def mesh_audit(vertices, faces):
    """索引拓扑、顶点扇区、绕序、面积和体量；不把边闭合等同于无自交。"""
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("OBJ 为空或含非有限数值")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("OBJ 面索引越界")
    count, groups, deg, start, a, b = _face_graph(faces, len(vertices))
    bad_winding = int(np.count_nonzero(start[a] == start[b]))
    # 对每条共边，在两个端点分别连接相邻面的角。每顶点应恰有一个角连通域。
    next_corner = np.arange(len(start)).reshape(-1, 3)[:, [1, 2, 0]].ravel()
    same = start[a] == start[b]
    left = np.r_[a, next_corner[a]]
    right = np.r_[np.where(same, b, next_corner[b]), np.where(same, next_corner[b], b)]
    links = csr_matrix((np.ones(len(left), np.uint8), (left, right)), shape=(len(start),) * 2)
    _, fans = connected_components(links, directed=False)
    per_vertex = np.bincount(start[np.unique(fans, return_index=True)[1]], minlength=len(vertices))
    multi_fans = int((per_vertex > 1).sum())
    unused = int((per_vertex == 0).sum())
    p, q, r = vertices[faces].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(q - p, r - p), axis=1) * 0.5
    degenerate = int((areas <= 0).sum())
    duplicates = int(len(faces) - len(np.unique(np.sort(faces, axis=1), axis=0)))
    closed = bool(np.all(deg == 2) and not (multi_fans or unused or degenerate or duplicates))
    signed = np.bincount(groups, weights=_signed_parts(vertices, faces)) * 1000
    oriented = closed and not bad_winding and bool(np.all(signed > 0))
    return {"connected": count == 1, "components": int(count), "watertight": closed,
            "consistent_outward": oriented, "edges": len(deg),
            "boundary_edges": int((deg == 1).sum()), "nonmanifold_edges": int((deg > 2).sum()),
            "winding_conflicts": bad_winding, "split_vertex_fans": multi_fans,
            "unused_vertices": unused, "degenerate_faces": degenerate, "duplicate_faces": duplicates,
            "surface_m2": float(areas.sum()), "bbox_m": [vertices.min(0).tolist(), vertices.max(0).tolist()],
            "extent_mm": (np.ptp(vertices, axis=0) * 1000).tolist(),
            "signed_component_liters": signed.tolist(),
            "volume_liters": float(signed.sum()) if oriented else None, "self_intersections": "untested"}


def carve(views, nz, height_m, sigma=0.65, profile=None, components="largest", constraint_shape="box"):
    if not 16 <= nz <= 512 or not 0 <= sigma <= 3 or not 0 < height_m < math.inf:
        raise ValueError("--res 取 16..512，--sigma 取 0..3，--height 必须为正的有限米数")
    if constraint_shape not in ("box", "ellipse") or (constraint_shape != "box" and profile is None):
        raise ValueError("椭圆约束必须显式给出 --constraints，不从轮廓猜测内部形状")
    pitch = height_m / nz
    pad = 2 + math.ceil(4 * sigma)
    half = [0, 0]
    for v in views.values():
        reach = max(v.center - v.box[0], v.box[2] - v.center) * v.mpp
        half[v.axis] = max(half[v.axis], math.ceil(reach / pitch) + 1)
    nx, ny = [2 * h for h in half]
    if (nz + 2*pad) * (ny + 2*pad) * (nx + 2*pad) > 16_000_000:
        raise ValueError(f"含边界网格过大（内部 {nx}×{ny}×{nz}），请降低 --res 或核对原画裁窗")
    x, y = [(np.arange(2*h) + 0.5 - h) * pitch for h in half]
    z = (np.arange(nz) + 0.5) * pitch
    sampled = {k: _sample(v, (x, y)[v.axis], z) for k, v in views.items()}
    silhouette = sampled["front"].copy()
    overlap = None
    if "back" in sampled:
        overlap = _iou(silhouette, sampled["back"])
        silhouette &= sampled["back"]
    occ = silhouette[:, None, :] & sampled["side"][:, :, None]
    raw_count = int(occ.sum())
    if not raw_count:
        raise ValueError("各视图严格交集为空，请检查朝向、中心线和分辨率")
    if profile is not None:
        # 只减不补。按所在层的中心裁切；单控制点落在边界时归入上层。
        layer_ids = profile[[0, -1], 0] / (pitch*1000)
        first, last = np.floor(layer_ids + 1e-12).astype(int).clip(0, nz - 1)
        for k in range(first, last + 1):
            w, d, cx, cy = _limit(profile, z[k]*1000, pitch*1000)
            dx = np.abs(x*1000 - cx)[None, :]
            dy = np.abs(y*1000 - cy)[:, None]
            if constraint_shape == "ellipse":
                occ[k] &= np.hypot(dx / w, dy / d) <= 0.5
            else:
                occ[k] &= (dx <= w/2) & (dy <= d/2)
    capped_count = int(occ.sum())
    if not capped_count:
        raise ValueError("截面约束移除了全部体素，请检查毫米单位及中心偏移")
    labels, n = label(occ)
    sizes = np.bincount(labels.ravel())[1:]
    if n > 1 and components == "largest":
        occ = labels == sizes.argmax() + 1
    del labels
    padded = np.pad(occ, pad)
    sdf = distance_transform_edt(~padded).astype(np.float32)
    sdf -= distance_transform_edt(padded).astype(np.float32)
    if sigma:
        sdf = gaussian_filter(sdf, sigma=sigma)
    if sdf.min() >= 0:
        raise ValueError("平滑后无内部体素，请减小 --sigma 或提高 --res")
    pts, faces, _, _ = marching_cubes(sdf, level=0.0)
    del sdf, padded
    # 采样点在体素中心而不是格点边缘；数组顺序 ZYX → 世界 XYZ。
    verts = (pts[:, ::-1].astype(float) + 0.5 - pad - np.array([nx/2, ny/2, 0])) * pitch
    n_shells, groups = _face_graph(faces, len(verts))[:2]
    discarded_liters = 0.0
    if n_shells > 1 and components == "largest":
        volumes = np.bincount(groups, weights=_signed_parts(verts, faces))
        chosen = faces[groups == np.abs(volumes).argmax()]
        discarded_liters = float((np.abs(volumes).sum() - np.abs(volumes).max()) * 1000)
        used, inv = np.unique(chosen.ravel(), return_inverse=True)
        verts, faces = verts[used], inv.reshape(-1, 3)
    if _signed_parts(verts, faces).sum() < 0:
        faces = faces[:, ::-1]
    info = {"shape_zyx": list(occ.shape), "pitch_mm": pitch * 1000, "sigma_cells": sigma,
            "front_back_iou": overlap, "raw_intersection_voxels": raw_count,
            "constraint_removed_voxels": raw_count - capped_count,
            "components_6": int(n), "components_policy": components,
            "island_removed_voxels": capped_count - int(occ.sum()),
            "discarded_shells_liters": discarded_liters,
            "shells_before_selection": int(n_shells), "raw_intersection_liters": raw_count*pitch**3*1000}
    return verts, faces, occ, info


def export_and_read(path, vertices, faces):
    """只接受本工具实际输出的三角 OBJ 子集。后续审计、截线和回投均来自落盘文本。"""
    with path.open("w", encoding="ascii") as out:
        out.write("# Visual hull; metres; +Z up; front camera at -Y\n")
        for x, y, z in vertices:
            out.write(f"v {x:.15g} {y:.15g} {z:.15g}\n")
        for a, b, c in faces:
            out.write(f"f {a+1} {b+1} {c+1}\n")
    pts, tris = [], []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if line.startswith("v "):
                pts.append(tuple(map(float, line.split()[1:])))
            elif line.startswith("f "):
                tris.append(tuple(map(int, line.split()[1:])))
    return np.asarray(pts), np.asarray(tris, dtype=np.int32) - 1


class Cuts:
    """精确求三角形与水平面的交线；半开高度区间避免共面边重复计数。"""

    def __init__(self, vertices, faces):
        triangles = vertices[faces]
        order = np.argsort(triangles[:, :, 2], axis=1)
        self.sorted = np.take_along_axis(triangles, order[:, :, None], axis=1)
        self.low = self.sorted[:, 0, 2].copy()
        self.high = self.sorted[:, 2, 2].copy()
        a, b, c = triangles.transpose(1, 0, 2)
        self.normal = np.cross(b - a, c - a)
        self.bounds = np.array([vertices.min(0), vertices.max(0)])

    def at(self, z):
        ids = np.flatnonzero((self.low <= z) & (self.high > z))
        p, q, r = self.sorted[ids].transpose(1, 0, 2)
        other = np.where((q[:, 2] > z)[:, None], p, r)

        def intersect(a, b):
            t = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
            return a[:, :2] + (b[:, :2] - a[:, :2]) * t[:, None]

        return intersect(p, r), intersect(q, other), ids

    def section(self, z):
        a, b, ids = self.at(z)
        if not len(ids):
            return {"width_mm": None, "depth_mm": None, "area_cm2": None, "bounds_xy_mm": None}, None
        # 按朝外法向恢复有向截线，以格林公式求净面积。多岛求和，内环扣除。
        n = self.normal[ids]
        d = b - a
        orientation = np.sign(n[:, 0] * d[:, 1] - n[:, 1] * d[:, 0])
        area = np.sum(orientation * (a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])) * 0.5
        points = np.vstack((a, b)) * 1000
        width, depth = np.ptp(points, axis=0)
        return {"width_mm": float(width), "depth_mm": float(depth), "area_cm2": float(area * 10000),
                "bounds_xy_mm": [points.min(0).tolist(), points.max(0).tolist()]}, np.stack((a, b), axis=1)

    def raster(self, shape, origin, mpp, axis=0, sign=1, depth=False):
        """每一原画像素中心射线与真实截线求交：轮廓用区间并集，预览取最近深度。"""
        h, w = shape
        cx, bottom = origin
        out = np.full((h, w), -np.inf) if depth else np.zeros((h, w), bool)
        for row in range(h):
            a, b, ids = self.at((bottom - row - 0.5) * mpp)
            if not len(ids):
                continue
            u, v = cx + sign*a[:, axis]/mpp, cx + sign*b[:, axis]/mpp
            start = np.ceil(np.minimum(u, v) - 0.5).astype(int).clip(0, w)
            stop = np.ceil(np.maximum(u, v) - 0.5).astype(int).clip(0, w)
            if not depth:
                counts = np.bincount(start, minlength=w+1) - np.bincount(stop, minlength=w+1)
                out[row] = np.cumsum(counts[:-1]) > 0
                continue
            lengths = stop - start
            tri = np.repeat(np.arange(len(a)), lengths)
            cols = np.arange(len(tri)) + (stop - lengths.cumsum())[tri]
            t = (cols + 0.5 - u[tri]) / (v[tri] - u[tri])
            near = sign * (2*axis - 1) * ((1-t)*a[tri, 1-axis] + t*b[tri, 1-axis])
            np.maximum.at(out[row], cols, near)
        return out


def _runs(row, left):
    edges = np.flatnonzero(np.diff(np.pad(row, 1))) + left
    return edges.reshape(-1, 2).tolist()


def _row_info(view, frame, y):
    x0, y0, ref, predicted = frame
    source_row, mesh_row = ref[y-y0], predicted[y-y0]
    source_runs, mesh_runs = _runs(source_row, x0), _runs(mesh_row, x0)
    target = [source_runs[0][0], source_runs[-1][1]] if source_runs else None
    projected = [mesh_runs[0][0], mesh_runs[-1][1]] if mesh_runs else None
    move = None
    bounds = None
    if target:
        bounds = sorted((u - view.center) * view.sign * view.mpp * 1000 for u in target)
        if projected:
            move = [a - b for a, b in zip(target, projected)]
    return {"row_px": y, "target_u_px": target, "mesh_u_px": projected, "move_lr_px": move,
            "target_runs_px": source_runs, "mesh_runs_px": mesh_runs,
            "missed_runs_px": _runs(source_row & ~mesh_row, x0),
            "extra_runs_px": _runs(mesh_row & ~source_row, x0),
            "target_axis_mm": bounds, "z_mm": (view.box[3]-y-0.5)*view.mpp*1000,
            "xor_px": int(np.count_nonzero(ref[y-y0] ^ predicted[y-y0]))}


def _edge(mask):
    return mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def compare(view, cuts):
    # 在原画像素尺度上取原轮廓与投影并框，绝不把越出原框的误差裁掉。
    l, t, r, b = view.box
    u = view.u(cuts.bounds[:, view.axis])
    v = view.v(cuts.bounds[:, 2])
    x0, y0 = min(l, math.floor(min(u))) - 2, min(t, math.floor(min(v))) - 2
    x1, y1 = max(r, math.ceil(max(u))) + 2, max(b, math.ceil(max(v))) + 2
    ref = np.zeros((y1-y0, x1-x0), bool)
    ref[t-y0:b-y0, l-x0:r-x0] = view.mask
    projected = cuts.raster(ref.shape, (view.center-x0, b-y0), view.mpp, view.axis, view.sign)
    frame = (x0, y0, ref, projected)
    common = int(np.count_nonzero(ref & projected))
    actual, given = int(projected.sum()), int(ref.sum())
    row = int((ref ^ projected).sum(1).argmax()) if given + actual != 2*common else None
    distances = None
    if actual:
        edge_a, edge_b = _edge(ref), _edge(projected)
        def dist(a, b):
            return cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[b]
        dist_px = np.r_[dist(edge_a, edge_b), dist(edge_b, edge_a)]
        distances = float(np.percentile(dist_px, 95))
    return {"reference": view.name, "frame_xyxy_px": [x0, y0, x1, y1], "iou": _iou(ref, projected),
            "target_px": given, "mesh_px": actual, "missed_px": given - common, "extra_px": actual - common,
            "edge_p95_px": distances, "edge_p95_mm": distances * view.mpp * 1000 if distances is not None else None,
            "worst_row": _row_info(view, frame, row + y0) if row is not None else None}, frame


def sections_at(fractions, height, cuts, occ, views, frames, profile):
    pitch = height / len(occ)
    rows, slices = [], []
    for i, fraction in enumerate(fractions, 1):
        z = height * fraction
        k = min(len(occ) - 1, int(fraction * len(occ)))
        measured, segments = cuts.section(z)
        sources = {}
        for name, view in views.items():
            y = min(view.box[3] - 1, math.floor(view.v(z)))
            sources[name] = _row_info(view, frames[name], y)
        row = {"id": f"S{i:02}", "z_mm": z * 1000, **measured, "source": sources,
               "voxel_z_mm": (k+0.5)*pitch*1000, "voxel_area_cm2": float(occ[k].sum())*(pitch*100)**2,
               "limit_w_d_cx_cy_mm": _limit(profile, z*1000, 0)}
        limits = row["limit_w_d_cx_cy_mm"]
        row["bbox_overrun_xy_mm"] = None
        if limits and segments is not None:
            w, d, cx, cy = limits
            radii = np.abs(np.array(measured["bounds_xy_mm"]) - [cx, cy]).max(0)
            row["bbox_overrun_xy_mm"] = np.maximum(0, radii - np.array([w, d])/2).tolist()
        rows.append(row)
        slices.append((occ[k], segments))
    return rows, slices


# 图例仅用于审图，和输入分割完全独立。
def _swatch(index):
    return tuple(map(int, cv2.applyColorMap(np.array([[index]], np.uint8), cv2.COLORMAP_TURBO)[0, 0, ::-1]))


TARGET, MESH, LEVEL = _swatch(42), _swatch(220), _swatch(102)


def _caption(canvas, text, xy, scale=0.48, ink=(37,)*3):
    cv2.putText(canvas, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, 1, cv2.LINE_AA)


def _png(path, image):
    pixels = image[:, :, ::-1] if image.ndim == 3 else image
    ok, data = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError("PNG 编码失败")
    path.write_bytes(data.tobytes())


def overlay(image, views, frames, rows):
    """画布不缩放，原画 xy 保持不变，新增底栏解释图例。"""
    h, w = image.shape[:2]
    out = np.full((h + 58, max(w, 810), 3), 252, np.uint8)
    alpha = image[:, :, 3:4].astype(np.float32) / 255
    out[:h, :w] = image[:, :, :3] * alpha + (1 - alpha)*245
    thick = max(1, round(h/1000))
    for name, view in views.items():
        x0, y0, ref, predicted = frames[name]
        x1, y1 = x0 + ref.shape[1], y0 + ref.shape[0]
        for mask, other, ink in ((ref, predicted, TARGET), (predicted, ref, MESH)):
            region = out[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
            diff = (mask & ~other)[max(0, -y0):h-y0, max(0, -x0):w-x0]
            region[diff] = region[diff]*0.55 + np.array(ink)*0.45
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, ink, thick, cv2.LINE_AA, offset=(x0, y0))
        l, t, r, b = view.box
        cv2.line(out, (round(view.center), t), (round(view.center), b-1), LEVEL, 1)
        for row in rows:
            src_row = row["source"][name]
            y = src_row["row_px"]
            a, c = src_row["target_u_px"] or (l, r)
            cv2.line(out, (a, y), (c-1, y), LEVEL, 1, cv2.LINE_AA)
            cx = max(0, a - 48)
            cv2.rectangle(out, (cx, y-12), (cx+37, y+5), (247,)*3, -1)
            _caption(out, row["id"], (cx+1, y+1), 0.46)
        at = max(t-12, 20)
        cv2.rectangle(out, (l, at-20), (l+300, at+5), (247,)*3, -1)
        _caption(out, f"{name.upper()}  xy=({l},{t})  IoU {_iou(ref, predicted):.3f}", (l+2, at), 0.52)
    for i, (ink, text) in enumerate(((TARGET, "SOURCE / missing"), (MESH, "OBJ / excess"), (LEVEL, "Sxx / z cut"))):
        x = 16 + i*260
        cv2.line(out, (x, h+28), (x+35, h+28), ink, 5)
        _caption(out, text, (x+47, h+34), 0.58)
    return out


def section_board(rows, slices, pitch_mm, constraint_shape):
    tile, columns = 306, min(4, len(rows))
    out = np.full((math.ceil(len(rows) / columns)*tile + 46, tile*columns, 3), 249, np.uint8)
    ny, nx = slices[0][0].shape
    side = max(nx, ny)
    scale = 216 / (side*pitch_mm)
    _caption(out, "XY / +Y up   OBJ cut vs voxel fill", (10, 26), 0.47)
    if constraint_shape and columns > 1:
        _caption(out, constraint_shape + " = external limit", (306, 26), 0.47, TARGET)
    for index, (row, (cells, segments)) in enumerate(zip(rows, slices)):
        y, x = divmod(index, columns)
        y, x = 46 + y*tile, x*tile
        card = out[y:y+tile, x:x+tile]
        cv2.rectangle(card, (4, 4), (tile-4, tile-4), (215,)*3)
        _caption(card, "{id}   z {z_mm:.1f} mm".format(**row), (16, 26), 0.55)
        origin = np.array([tile//2, tile//2 - 3])
        raster = np.zeros((side, side), np.uint8)
        dy, dx = (side-ny)//2, (side-nx)//2
        raster[dy:dy+ny, dx:dx+nx] = cells[::-1]
        inside = cv2.resize(raster, (216, 216), interpolation=cv2.INTER_NEAREST).astype(bool)
        ox, oy = origin
        card[oy-108:oy+108, ox-108:ox+108][inside] = 188
        cv2.line(card, (ox, oy-108), (ox, oy+108), (219,)*3)
        cv2.line(card, (ox-108, oy), (ox+108, oy), (219,)*3)
        limits = row["limit_w_d_cx_cy_mm"]
        if limits:
            w, d, cx, cy = limits
            if constraint_shape == "ellipse":
                angles = np.linspace(0, math.tau, 129)
                frame = np.column_stack((np.cos(angles), np.sin(angles)))
            else:
                frame = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
            bound = origin + (frame * [w/2, d/2] + [cx, -cy]) * scale
            cv2.polylines(card, [np.rint(bound).clip(-1e6, 1e6).astype(np.int32)], True, TARGET, 1)
        if segments is not None:
            xy = np.rint(origin + segments * (1000 * scale) * [1, -1]).astype(np.int32)
            cv2.polylines(card, list(xy), False, MESH, 1, cv2.LINE_AA)
            label_text = "{width_mm:.1f} x {depth_mm:.1f} mm | {area_cm2:.1f} cm2".format(**row)
        else:
            label_text = "no intersection"
        _caption(card, label_text, (14, tile-18), 0.47)
    return out


def view_board(vertices, faces, cuts, projections):
    """四正交方向共用相同标尺；斜视与顶视暴露纯剪影难发现的纵深问题。"""
    w, h = 440, 530
    out = np.full((2*h, 3*w, 3), 249, np.uint8)
    x, y, z = vertices.T
    oblique = np.column_stack(((x+y)/math.sqrt(2), (y-x)/math.sqrt(2), z))
    plan = np.column_stack((x, -z, y))
    extent = np.ptp(vertices, axis=0)
    pitch = max(extent[2]/(h-94), np.linalg.norm(extent[:2])/(w-56))
    cameras = [("front", 0, 1), ("left", 1, 1), ("back", 0, -1),
               ("right", 1, -1), ("oblique", 0, 1), ("top", 0, 1)]
    for i, (name, axis, sign) in enumerate(cameras):
        engine = Cuts(oblique if name == "oblique" else plan, faces) if i >= 4 else cuts
        cx, cz = engine.bounds[:, [axis, 2]].mean(0)
        origin = (w/2 - sign*cx/pitch, (h-52)/2 + cz/pitch)
        depth = engine.raster((h-52, w), origin, pitch, axis, sign, depth=True)
        inside = np.isfinite(depth)
        depth[~inside] = 0
        gy, gx = np.gradient(depth/pitch)
        lit = (0.73 + 0.48*gx + 0.49*gy) / np.sqrt(1 + gx*gx + gy*gy)
        panel = out[i//3*h:(i//3+1)*h, i%3*w:(i%3+1)*w]
        panel[45:-7][inside] = (103 + 126*lit[inside].clip(-0.45, 1))[:, None]
        panel[45:-7][_edge(inside)] = 51
        cv2.rectangle(panel, (5, 5), (w-6, h-6), (211,)*3)
        info = projections.get(name, {})
        if name in projections:
            info["preview"] = {"xywh_px": [i%3*w, i//3*h, w, h], "mm_per_pixel": float(pitch*1000),
                               "silhouette_px": int(inside.sum()), "depth_range_mm": None}
            if inside.any():
                visible = depth[inside] * 1000
                info["preview"]["depth_range_mm"] = [float(visible.min()), float(visible.max())]
        caption = "INFERRED" if info.get("iou") is None else "IoU {:.3f}".format(info["iou"])
        _caption(panel, f"{name.upper()}   {caption}", (18, 32), 0.64)
    return out


def _order_text(report):
    mesh, grid = report["mesh_audit"], report["grid"]
    lines = ["# 体量复核工单", "",
             "只校验正交视线下的外壳。外壳包含被遮挡的空隙，不能当作实体净体积或可绑定网格。",
             "按原画像素定位，左上为原点，右、下为正，框的右下不含；世界 +Z 向上、+Y 向后。",
             "排版 {}，侧面轮廓朝 {}；顺序和朝向分别是 {}、{}，不由剪影自动识别。".format(
                 ", ".join(report["order"]), report["side_facing"], report["order_source"], report["side_source"]),
             "高度 {:.1f} mm 是输入标尺；每格 {:.3f} mm。分割置信度仅为阈值扰动后的最低 IoU。".format(
                 report["height_m"]*1000, grid["pitch_mm"]), "", "## 1. 在叠图复核下列行", ""]
    for name, item in report["projections"].items():
        if item["reference"] is None:
            lines.append(f"- {name}：缺原画，仅由外壳推断，不评分。补对应正交原画后才能独立核对。")
            continue
        src = report["views"][item["reference"]]
        lines.append(("- {}：原框 {}，标尺 {:.3f} mm/px，稳定性 {:.3f}；"
                      "回投 IoU {:.4f}，漏 {} px²、多 {} px²，边界 P95 {} px。").format(
                          name, src["bbox_xyxy_px"], src["mm_per_pixel"], src["confidence"], item["iou"],
                          item["missed_px"], item["extra_px"], _fmt(item["edge_p95_px"])))
        row = item["worst_row"]
        if row:
            lines.append(("  - 首查原画 y={row_px}（z≈{z_mm:.1f} mm）：不符 {xor_px} px。"
                          "目标包络 {target_u_px}，当前 {mesh_u_px}，左右端差 {move_lr_px} px。"
                          "分段缺口 {missed_runs_px}，多出 {extra_runs_px}。"
                          "正值向画面右；缺失时不推算。先对照另一视向，不能用单行平移代替整体修形。").format(**row))
    lines += ["", "## 2. 按编号校截面", "",
              "先检查差异最大的投影行，再沿相邻截线连续调整。下表为 OBJ 平面交线的总跨距与净面积，非原画真值。",
              "原画行包络按画面从左到右列出；整体跨距可能跨越多个独立区间，不能据此填平空隙。", "",
              "| 编号 | 高度 mm | 宽 × 深 mm | 面积 cm² | 原画 y / 水平区间 px |",
              "|---|---:|---:|---:|---|"]
    for row in report["sections"]:
        spans = "; ".join("{} {} / {}".format(name, src["row_px"], src["target_u_px"] or "缺")
                          for name, src in row["source"].items())
        lines.append("| {} | {:.1f} | {} × {} | {} | {} |".format(
            row["id"], row["z_mm"], _fmt(row["width_mm"]), _fmt(row["depth_mm"]), _fmt(row["area_cm2"]), spans))
    lines += ["", "## 3. 回读与复验", "",
              "- OBJ 外廓宽 {:.2f}、深 {:.2f}、高 {:.2f} mm；相对输入标尺高差 {:+.2f} mm。".format(
                  *mesh["extent_mm"], mesh["height_delta_mm"]),
              "- 严格交集 {:.3f} L；截面裁去 {} 格，去岛 {} 格，保留 {:.3f} L；回读 OBJ {} L。".format(
                  grid["raw_intersection_liters"], grid["constraint_removed_voxels"], grid["island_removed_voxels"],
                  report["volume_liters"], _fmt(mesh["volume_liters"])),
              "- 连通壳 {components}，开边 {boundary_edges}，多邻边 {nonmanifold_edges}，绕序冲突 {winding_conflicts}，扇区分裂 {split_vertex_fans}。".format(**mesh),
              "- 复验要求：对照上表同一原画行，减少不符像素且不扩大其他视向漏差。重新核验单壳、闭合、朝外和体积差。",
              "- 未测自交、遮挡内部和真实深度；斜视、俯视仅供审形。"]
    if report["constraint_shape"]:
        lines.append("- {} 是外部几何约束，不属于原画实测；按相交层的体素中心裁切。".format(report["constraint_shape"]))
        for row in report["sections"]:
            if row["bbox_overrun_xy_mm"] is not None:
                lines.append("  - {}：平滑后超出约束外接框 X {:.2f}、Y {:.2f} mm。".format(
                    row["id"], *row["bbox_overrun_xy_mm"]))
    lines += ["- 需复核：" + warning for warning in report["warnings"]]
    return "\n".join(lines).replace("None", "缺") + "\n"


def _fmt(value):
    return "缺" if value is None else f"{value:.2f}"


def _fractions(text, profile, height):
    if text.isdigit():
        n = int(text)
        if not 1 <= n <= 64:
            raise ValueError("--sections 数量必须为 1..64")
        values = [i / (n + 1) for i in range(1, n + 1)]
    else:
        values = [float(x) for x in text.split(",")]
    if any(not 0 < x < 1 for x in values):
        raise ValueError("--sections 用逗号分隔从底向上的高度比例（0 到 1 开区间）")
    if profile is not None:
        values.extend(float(z) / (height * 1000) for z in profile[:, 0] if 0 < z < height*1000)
    result = []
    for value in sorted(values):
        # 同一截面经毫米导出再读入时可能只相差一个浮点尾数。
        if not result or value - result[-1] > 1e-12:
            result.append(value)
    if len(result) > 64:
        raise ValueError("合计截线不得超过 64 条")
    return result


def build(args):
    if not (0 < args.height < math.inf and 0 <= args.min_iou <= 1):
        raise ValueError("高度须为有限正数，IoU 下限须在 [0,1] 内")
    order = tuple(s.strip() for s in (args.order or "front,side,back").split(","))
    facing = args.side_facing or "left"
    centers = [float(x) for x in args.centers.split(",")] if args.centers else None
    boxes = json.loads(args.boxes.read_text(encoding="utf-8-sig")) if args.boxes else None
    if args.boxes and not isinstance(boxes, list):
        raise ValueError("--boxes 必须提供裁窗数组")
    constraints = json.loads(args.constraints.read_text(encoding="utf-8-sig")) if args.constraints else None
    profile = constraints_from(constraints, args.height*1000) if args.constraints else None
    fractions = _fractions(args.sections, profile, args.height)
    with Image.open(args.sheet) as image:
        rgba = np.asarray(image.convert("RGBA"))
    views, segmentation = segment_sheet(rgba, args.height, order, facing, args.threshold, boxes, centers)
    verts, faces, occ, grid = carve(views, args.res, args.height, args.sigma, profile,
                                  args.components, args.constraint_shape)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    obj = out / "voxel_blockout.obj"
    vertices, triangles = export_and_read(obj, verts, faces)
    audit = mesh_audit(vertices, triangles)
    volume = int(occ.sum()) * (args.height/args.res)**3 * 1000
    mesh_volume = audit["volume_liters"]
    audit["mesh_minus_voxel_pct"] = None if mesh_volume is None else 100*(mesh_volume / volume - 1)
    audit["height_delta_mm"] = audit["extent_mm"][2] - args.height*1000
    cuts = Cuts(vertices, triangles)
    frames, projections = {}, {}
    warnings = []
    for name in ("front", "left", "back", "right"):
        key = "side" if name == facing else name
        if key in views:
            measurement, frames[key] = compare(views[key], cuts)
            projections[name] = {"status": "measured", **measurement}
            if views[key].quality["touches_window"]:
                warnings.append(f"{name} 触及裁窗，可能已截断")
            if measurement["mesh_px"] == 0:
                warnings.append(f"{name} 回投无覆盖像素，请检查网格尺度")
            if measurement["iou"] < args.min_iou:
                warnings.append(f"{name} IoU 低于指定的 {args.min_iou:.4f}")
        else:
            projections[name] = {"status": "inferred", "reference": None, "iou": None}
    if not audit["connected"] or not audit["consistent_outward"]:
        warnings.append("OBJ 未同时满足单壳、闭合、朝外条件")
    if "back" not in views:
        warnings.append("背面缺失，未参与雕刻，背向回投无独立评分")
    rows, slices = sections_at(fractions, args.height, cuts, occ, views, frames, profile)
    if any(row["area_cm2"] is None for row in rows):
        warnings.append("存在空截面，请核对轮廓、平滑与去岛策略")
    board = view_board(vertices, triangles, cuts, projections)
    report = {
        "status": "review" if warnings else "ok", "warnings": warnings, "obj": obj.name,
        "vertices": len(vertices), "triangles": len(triangles), "voxel_count": int(occ.sum()),
        "volume_liters": volume, "height_m": args.height, "sheet_size_px": list(rgba.shape[1::-1]),
        "order": list(order), "order_source": "指定" if args.order else "默认假设",
        "side_facing": facing, "side_source": "指定" if args.side_facing else "默认假设",
        "coordinates": "原画左上为零，右下递增，像素中心为整数加 0.5，区间左闭右开。"
                       "每视图按完整高度等比定标，底边 Z=0；X 向正视图右，Y 向后，Z 向上。"
                       "相机 front=-Y、left=+X、back=+Y、right=-X；侧面朝向指正前方在图上的方向。",
        "segmentation": segmentation, "views": {k: v.metadata() for k, v in views.items()},
        "grid": grid, "constraints": constraints, "mesh_audit": audit, "projections": projections,
        "constraint_shape": args.constraint_shape if profile is not None else None,
        "sections": rows, "min_iou": args.min_iou,
        "measurement": "体素体积在平滑前按格计，截面宽深与净面积取回读 OBJ 的实际交线；"
                       "原画行按像素中心取整，move_lr_px = 目标左右端 - 回投左右端。约束限制体素中心，网格会有量化和平滑偏差。",
        "limitations": ["外壳不能还原遮挡与凹陷；高度和方向是输入假设，不是由画面恢复的真值。",
                        "未提供的方向无独立评分，轮廓不证明内部深度；水密仅指索引拓扑，未检自交。"],
        "overlay": "voxel_overlay.png", "view_board": "voxel_views.png",
        "section_board": "voxel_sections.png", "work_order": "voxel_work_order.md",
    }
    for name, view in views.items():
        _png(out / (name + "_mask.png"), view.mask.astype(np.uint8) * 255)
    _png(out / report["overlay"], overlay(rgba, views, frames, rows))
    _png(out / report["section_board"], section_board(rows, slices, grid["pitch_mm"], report["constraint_shape"]))
    _png(out / report["view_board"], board)
    (out / report["work_order"]).write_text(_order_text(report), encoding="utf-8")
    (out / "voxel_hull.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, required=True, help="横排正交原画")
    ap.add_argument("--out", type=Path, required=True, help="本次独立输出目录")
    ap.add_argument("--res", type=int, default=120, help="高度体素数，横向按同一格距自适应")
    ap.add_argument("--height", type=float, default=1.70, help="轮廓总高度，米（外部假设）")
    ap.add_argument("--order", help="从左到右，默认 front,side,back；缺背须明确 front,side")
    ap.add_argument("--side-facing", choices=["left", "right"], help="侧面朝图中哪边，默认 left")
    ap.add_argument("--boxes", type=Path, help="按排版顺序给定原画裁窗 JSON 文件")
    ap.add_argument("--centers", help="按排版顺序给定中心横坐标，原画像素，逗号分隔")
    ap.add_argument("--threshold", type=int, help="覆盖自动背景差阈值 0..254")
    ap.add_argument("--sigma", type=float, default=0.65, help="SDF 平滑标准差（格），0 关闭")
    ap.add_argument("--components", choices=["all", "largest"], default="largest", help="保留全部或只留最大连通体")
    ap.add_argument("--sections", default="19", help="截面数，或从底向上的高度比例列表，逗号分隔")
    ap.add_argument("--constraints", type=Path, help="截面上限 JSON 文件，毫米")
    ap.add_argument("--constraint-shape", choices=["box", "ellipse"], default="box", help="仅用于外部截面上限，矩形或椭圆")
    ap.add_argument("--min-iou", type=float, default=0, help="指定实测方向 IoU 复核下限")
    ap.add_argument("--strict", action="store_true", help="有待复核项时仍落盘证据，但返回 3")
    args = ap.parse_args(argv)
    cv2.setNumThreads(1)
    try:
        report = build(args)
    except (ValueError, OSError, OverflowError, cv2.error) as error:
        ap.error(str(error))
    summary = {k: report[k] for k in ("status", "obj", "vertices", "triangles", "volume_liters", "warnings")}
    print(json.dumps(summary, ensure_ascii=False))
    return 3 if args.strict and report["warnings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
