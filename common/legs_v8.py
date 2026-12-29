"""Refine both 44 x 36 leg lofts and their optional dependents in bind-space mm."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from common.catmull import smoothstep
from common.design import value
from common.leg_line import thigh
from common.top_geo import apply_mm, read_mm

_LEGS = value("body", "names")["leg"]
_HIP, _KNEE = next((a, b) for name, _, a, b in value("rig", "BASE") if name == "thigh.L")
_SECTION = value("body", "femoral")
_FOLLOWERS = value("legs_v8", "followers", ())


# 局部截面：以踝关节为零高，沿静息胫骨轴记录外半宽、内半宽、胫前和后缘，毫米。
# 轴后只有一个肌腹峰；前缘不随腓肠肌向后漂移。膝上各列平滑交还大腿。
# 只给踝、跟腱腰、肌腹宽段、膝窝与膝头设站。两个肌腹错峰使外侧先收。
_SHIN = PchipInterpolator(
    (-20., 0., 55., 125., 205., 272., 313., 380., 425., 485.),
    ((24.8, 25., 36., 36.), (23.6, 23.8, 28.6, 32.5), (21.8, 22.2, 24.1, 28.4),
     (24.4, 25., 25.6, 34.3), (31.5, 32.4, 27.9, 45.), (36., 37., 30., 50.2),
     (36., 35.5, 31., 48.), (33.3, 32.3, 34.5, 37.), (34.4, 34.8, 37., 35.2),
     (40., 41., 40., 39.)))


def shin_section(z, columns, sign):
    """同一截面供膝下腿网与足网采样；用骨轴而非原鞋口处两圈的切线。"""
    bones = {name: (a, b) for name, _, a, b in value("rig", "BASE")}
    knee, ankle = np.asarray(bones["shin.L"]) * 1000.
    t = (z - ankle[2]) / (knee[2] - ankle[2])
    axis = ankle + t[:, None] * (knee - ankle)
    outer, inner, front, back = _SHIN(t * 425.).T[:, :, None]
    a = np.arange(columns) * (2 * np.pi / columns)
    x = axis[:, :1] + .5 * (outer - inner + (outer + inner) * np.cos(a))
    y = axis[:, 1:2] + .5 * (back - front + (front + back) * np.sin(a))
    # Two heads of the gastrocnemius and a tapered anterior tibial ridge.
    h = (z - knee[2])[:, None]
    rear = np.maximum(np.sin(a), 0.)**2
    dome = np.exp(-((h+138.-17.*np.cos(a))/63.)**2)
    y += 1.5*rear*dome*(np.cos(a)**2*3. - .62)
    y -= .63*np.exp(-((h+159.)/100.)**2)*np.maximum(-np.sin(a+.12), 0.)**12
    return np.stack((sign * x, y, np.broadcast_to(z[:, None], x.shape)), axis=-1)


def _knee(rings, right):
    """浅髌骨、内外髁和膝后两条肌腱。只在膝中心上下几圈分配转折。"""
    bones = {key: tail for key, _, head, tail in value("rig", "BASE")}
    # Preserve the authored shin profile, changing the cross section, not its axis.
    d = rings[:, :1, 2] - 1000. * bones["thigh.L"][2]
    angle = np.arange(rings.shape[1]) * (2.*np.pi / rings.shape[1])
    lateral, front = np.cos(angle), -np.sin(angle)
    sign = -1 if right else 1
    patella = np.maximum(front, 0.)**5 * np.exp(-((d-5.) / 28.)**2)
    tendon = np.maximum(front, 0.)**9 * np.exp(-((d+32.) / 23.)**2)
    hollow = np.maximum(-front, 0.)**5 * np.exp(-((d+3.) / 25.)**2)
    folds = np.exp(-((np.abs(lateral)-.55) / .20)**2) * np.maximum(-front, 0.)
    condyle = np.exp(-((d+3.*lateral) / 30.)**2) * lateral**3
    rings[..., 1] += -2.25*patella - .66*tendon - 1.9*hollow + 1.1*folds*np.exp(-(d/40.)**2)
    rings[..., 0] += sign * (1.06*condyle - .47*lateral*np.exp(-((d+37.)/31.)**2))


def _draft(p: np.ndarray, right: bool) -> np.ndarray:
    rings = p.reshape(44, 36, 3)
    heights = rings[:, 0, 2].copy()
    if not np.all(np.diff(heights) > 0.) or not np.allclose(rings[:, :, 2], heights[:, None]):
        raise ValueError("Legs require ordered, level bind-space rings")
    z = rings[:, 0, 2].copy()
    sign = -1 if right else 1
    rings[:] = 1000.*thigh(z*.001, rings.shape[1], sign, _HIP, _KNEE, _SECTION)
    # Start the volume transfer within the knee, never extrapolate a shin to mid-thigh.
    below = z < 1000.*_KNEE[2] + 58.
    blend = smoothstep(58., -8., z[below] - 1000.*_KNEE[2])
    shin = shin_section(z[below], rings.shape[1], sign)
    rings[below] += blend[:, None, None]*(shin - rings[below])
    _knee(rings, right)
    return rings.reshape(-1, 3)


def _clearance(p: np.ndarray, source: np.ndarray, target: np.ndarray, take: float) -> None:
    # Carry a fitted layer along its local ray as the leg changes shape.
    def bounds(rings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = rings[:, 0, 2]
        q = rings[:, :, :2]
        limits = np.column_stack((q.min(1), q.max(1)))
        box = np.column_stack([np.interp(p[:, 2], z, row) for row in limits.T])
        return .5*(box[:, :2] + box[:, 2:]), .5*(box[:, 2:] - box[:, :2])
    c, r = bounds(source)
    new_c, new_r = bounds(target)
    ray = (p[:, :2] - c) / r
    unit = ray / np.linalg.norm(ray, axis=1, keepdims=True)
    p[:, :2] += new_c - c + unit*(new_r - r - take)


def fit(ctx, objects) -> dict:
    """Shape the legs and transport requested layers without redistributing weights."""
    del ctx
    parts = {o.name: o for o in objects if o.type == "MESH"}
    counts = {}
    for side, name in _LEGS.items():
        mesh = parts[name].data
        old = read_mm(mesh.vertices)
        new = _draft(old.copy(), side == "R")
        apply_mm(mesh, new)
        counts[name] = int(np.count_nonzero(np.linalg.norm(new - old, axis=1) > .0001))
        for layer in _FOLLOWERS:
            if layer["side"] != side:
                continue
            source, target = old.reshape(44, 36, 3), new.reshape(44, 36, 3)
            rigid = layer.get("rigid")
            for label, obj in parts.items():
                if not label.startswith(layer["prefix"]):
                    continue
                if rigid and label.startswith(rigid["prefix"]):
                    continue  # The rigid group is seated once the support has its final shape.
                p = read_mm(obj.data.vertices)
                original = p.copy()
                take = next(v for prefix, v in layer["insets"] if label.startswith(prefix))
                _clearance(p, source, target, take)
                apply_mm(obj.data, p)
                counts[label] = int(np.count_nonzero(np.linalg.norm(p - original, axis=1) > .0001))
    return {"parts": counts, "vertices": sum(counts.values())}


def mounts():
    """Named rigid assemblies and the actual surfaces that can support them."""
    from common.pelvis import NAME
    for layer in _FOLLOWERS:
        if spec := layer.get("rigid"):
            yield layer["prefix"], spec, (NAME, _LEGS[layer["side"]])


def seat_hardware(objects):
    """Fit each rigid assembly between two support contacts without bending links.
    Solve in the bind frame after the hip bridge is sewn, not on a proxy radius.
    """
    from common import mesh_io
    parts = {obj.name: obj for obj in objects if obj.type == "MESH"}
    for prefix, spec, skin in mounts():
        head = spec["prefix"]
        unit = [ob for name, ob in parts.items() if name.startswith(head)]
        support = [ob for name, ob in parts.items() if name in skin or
                   (name.startswith(prefix) and not name.startswith(head))]
        points = [read_mm(ob.data.vertices) for ob in unit]
        ends = np.cumsum([len(q) for q in points])
        cluster = np.concatenate(points)
        base = read_mm(parts[spec["seat"]].data.vertices).mean(0)
        rim = read_mm(parts[head].data.vertices)
        pivot = rim.mean(0)
        axis = pivot - base
        axis[2] = 0.
        if np.linalg.norm(axis) < .01:
            raise ValueError("配件没有可确定的安装方向：" + head)
        axis /= np.linalg.norm(axis)
        mesh, faces, offset = [], [], 0
        for ob in support:
            mesh.append(read_mm(ob.data.vertices))
            faces.append(mesh_io.triangles(ob.data) + offset)
            offset += len(mesh[-1])
        tree = mesh_io.surface_tree(np.concatenate(mesh), np.concatenate(faces))
        vertical = np.array([0., 0., 1.])
        split = rim[:, 2].min()
        groups = (cluster[:, 2] >= split, cluster[:, 2] < split)
        depth, level = (cluster-pivot) @ axis, cluster[:, 2]-pivot[2]
        reach = float(np.ptp(cluster[:, 2]) + np.linalg.norm(pivot-base))

        def contact(angle):
            # Rotation in the radial/vertical plane preserves every inter-link distance.
            c, s = np.cos(angle), np.sin(angle)
            swung = (cluster + np.outer((c-1.)*depth + s*level, axis)
                     + np.outer((c-1.)*level - s*depth, vertical))
            rays = swung + reach*axis
            distances = np.array([tree.ray_cast(q, -axis)[3] for q in rays], dtype=float) - reach
            near = [np.nanmin(distances[mask]) for mask in groups]
            if not np.isfinite(near).all():
                raise ValueError("挂件缺少可测支承面：" + head)
            return near[0] - near[1], min(near), swung

        # Balance the seat and the lower end, then translate once along the same ray.
        lo, hi = -.30, .30
        for _ in range(10):
            angle = (lo + hi) / 2
            balance, gap, swung = contact(angle)
            if balance < 0:
                lo = angle
            else:
                hi = angle
        shift = spec["clearance_mm"] - gap
        if abs(balance) > 1. or abs(shift) > .5*reach:
            raise ValueError("挂件安装超出支座范围：" + head)
        fitted = swung + shift*axis
        for ob, q in zip(unit, np.split(fitted, ends[:-1]), strict=True):
            apply_mm(ob.data, q)
        print("MOUNT_MM", head, "travel", round(float(shift), 3), "pitch_deg", round(float(np.degrees(angle)), 3),
              "clearance", spec["clearance_mm"], "imbalance", round(float(balance), 3), flush=True)
