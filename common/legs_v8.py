"""Refine both 44 x 36 leg lofts and their optional dependents in bind-space mm."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from common.design import value
from common.top_geo import apply_mm, read_mm

_LEGS = value("body", "names")["leg"]
_PROFILE = np.array(value("legs_v8", "profile"), float)
_ACTIVE = value("legs_v8", "active")
_FORM = PchipInterpolator(_PROFILE[:, 0], _PROFILE[:, 1:])
_ADJUSTMENTS = value("legs_v8", "adjustments", {})
_FOLLOWERS = value("legs_v8", "followers", ())


# 局部截面：以踝关节为零高，沿静息胫骨轴记录外半宽、内半宽、胫前和后缘，毫米。
# 轴后只有一个肌腹峰；前缘不随腓肠肌向后漂移。膝上各列平滑交还大腿。
_RAILS = np.array([
    (-20., 24.8, 25.0, 36., 36.), (0., 23.6, 23.8, 28.6, 32.5),
    ( 25., 22.1, 22.6, 24.8, 29.1), (55., 21.8, 22.2, 24.1, 28.4),
    ( 88., 22.4, 22.9, 24.6, 30.3), (125., 24.4, 25.0, 25.6, 34.3),
    (165., 27.8, 28.7, 26.7, 39.5), (205., 31.5, 32.4, 27.9, 45.0),
    (245., 34.6, 35.8, 29.0, 49.0), (278., 36.0, 36.9, 30.0, 50.2),
    (303., 36.1, 36.1, 30.8, 49.4), (330., 35.4, 34.3, 31.8, 45.7),
    (360., 34.0, 32.6, 33.2, 40.0), (388., 33.3, 32.3, 35.0, 36.6),
    (419., 34.0, 34.1, 37.5, 35.1), (452., 35.9, 37.7, 39.0, 36.5),
    (492., 38.7, 42.2, 43.2, 41.6), (535., 41.5, 47.0, 48.8, 46.3),
    (575., 45.3, 51.5, 53.0, 49.6), (619., 49.1, 54.6, 56.0, 53.0),
])
_SHIN = PchipInterpolator(_RAILS[:, 0], _RAILS[:, 1:])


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
    return np.stack((sign * x, y, np.broadcast_to(z[:, None], x.shape)), axis=-1)


def _draft(p: np.ndarray, right: bool) -> np.ndarray:
    rings = p.reshape(44, 36, 3)
    heights = rings[:, 0, 2].copy()
    if not np.all(np.diff(heights) > 0.) or not np.allclose(rings[:, :, 2], heights[:, None]):
        raise ValueError("Legs require ordered, level bind-space rings")
    # Only a fitted outer layer calls for extra support rings and local compression.
    adjustment = _ADJUSTMENTS.get("R" if right else "L")
    if adjustment:
        rows = np.arange(*adjustment["rows"])
        stations = np.array(adjustment["heights"])
        rings[rows] = PchipInterpolator(heights, rings, axis=0)(stations)
    z = rings[:, 0, 2]
    active = (z > _ACTIVE[0]) & (z < _ACTIVE[1])
    y = rings[:, :, 1]
    s = (y - y.mean(1, keepdims=True)) / (.5*np.ptp(y, axis=1, keepdims=True))
    front, back = _FORM(z[active]).T
    y[active] += .5*((1. - s[active])*front[:, None] + (1. + s[active])*back[:, None])
    if value("legs_v8", "barefoot", False):
        from common.catmull import smoothstep
        mask = z < 707.
        shin = shin_section(z[mask], rings.shape[1], -1 if right else 1)
        blend = smoothstep(707., 578., z[mask])
        rings[mask] += blend[:, None, None] * (shin - rings[mask])
    if adjustment:
        girth = 1.
        for gain, centre, spread in adjustment["girth"]:
            girth = girth + gain*np.exp(-((z-centre)/spread)**2)
        top, span = adjustment["fade"]
        girth = 1. + (girth-1.)*np.where(active, np.clip((top-z)/span, 0., 1.), 0.)
        x = rings[:, :, 0]
        x[:] = x.mean(1, keepdims=True) + (x-x.mean(1, keepdims=True))*girth[:, None]
        local = rings[rows, :, :2]
        shift = local - local.mean(axis=1, keepdims=True)
        amount = np.array(adjustment["pressure"])
        local += amount[:, None, None]*shift / np.linalg.norm(shift, axis=2, keepdims=True)
        rings[rows, :, :2] = local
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
                p = read_mm(obj.data.vertices)
                original = p.copy()
                if rigid and label.startswith(rigid["prefix"]):
                    # Move the entire rigid group about its mounting axis.
                    angle = rigid["angle"]
                    c, s = np.cos(angle), np.sin(angle)
                    origin = np.array(rigid["pivot"])
                    p[:, 1:] = (p[:, 1:] - origin) @ np.array([[c, s], [-s, c]]) + origin
                    p[:, 1] += rigid["shift"]
                else:
                    take = next(v for prefix, v in layer["insets"] if label.startswith(prefix))
                    _clearance(p, source, target, take)
                apply_mm(obj.data, p)
                counts[label] = int(np.count_nonzero(np.linalg.norm(p - original, axis=1) > .0001))
    return {"parts": counts, "vertices": sum(counts.values())}
