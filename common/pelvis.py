"""连续的骨盆分叉。保留躯干、双腿的采样环，桥面与运动短裤共用边流。"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from common import design
from common.catmull import smoothstep as _ease

NAME = "body_pelvis"
_SIDES = (("L", 1), ("R", -1))
# 以原腰髋底环为基准，单位 mm。两道减线之间保留常规支撑环。
_DEPTH = 100.
_BOWL = ((192, 0.), (192, .17), (128, .37), (128, .57), (96, .80), (96, 1.))
_ROOT = ((72, 0.), (72, .055), (72, .116), (72, .188), (72, .258), (72, .328),
         (72, .402), (48, .488), (48, .574), (48, .661), (36, .765), (36, .88), (36, 1.))


def _station(rows, i):
    """将减线处三个连续点错开成菱形，曲面和 UV 在同一参数位置取样。"""
    n, t = rows[i]
    out = np.full(n, t)
    if i + 1 < len(rows):
        m, next_t = rows[i + 1]
        if m < n:
            step = 2 * n // (n - m)
            k = np.abs(np.arange(n) % step - step // 2)
            span = min(t - rows[i-1][1], next_t - t)
            out += span * (.20 * (k == 1) - .32 * (k == 0))
    return out


def _panels(rings, rows, rect, *, mirror=False):
    """朝下铺带；每组 6→4 或 8→6 在中心用一个回折四边形收掉两列。"""
    u, v, width, height = rect
    for row, (upper, lower) in enumerate(zip(rings, rings[1:])):
        n, m = len(upper), len(lower)
        # 环首只在展开的 UV 上重复。上沿从 i 到 i+1，下沿从 j 到 j+1。
        j = np.arange(m)
        i = j.copy()
        first = n + 1
        if n > m:
            step = 2 * m // (n - m)
            i += 2 * ((j + step // 2) // step)
        faces = np.column_stack((i, first + j, first + j + 1, i + 1))
        if n > m:
            at = j % step == step // 2
            k = i[at]
            faces = np.vstack((faces, np.column_stack((k-2, first + j[at], k, k-1))))
        ids = np.r_[upper, upper[0], lower, lower[0]]
        a, b = _station(rows, row), _station(rows, row + 1)
        x = np.r_[np.linspace(0., 1., n+1), np.linspace(0., 1., m+1)]
        y = 1. - np.r_[a, a[0], b, b[0]]
        if mirror:
            faces = faces[:, ::-1]
            x = 1. - x
        uv = np.column_stack((u + width*x, v + height*y))
        yield ids[faces], uv[faces]


def layout():
    """返回外向四边面、逐角 UV、腰髋环、前至后中桥和左右腿环，均从上到下。

    首 192 点与下躯干底环同序，末 72 点为左右腿上环各 36 点。第 0 腿环
    复用腰髋和中桥索引，第 1 至 5 环为可独立取用的完整 72 列衣片边界。
    """
    start = 0

    def row(n):
        nonlocal start
        start += n
        return np.arange(start - n, start)

    trunk = [row(n) for n, _ in _BOWL]
    rim = trunk[-1]
    # 背中起环。每侧 48 条外边 + 同一条 24 边中桥；两侧面绕序相反。
    saddle = np.r_[rim[48], row(23), rim[0]]
    legs = {}
    for side, sign in _SIDES:
        outside = rim[(48 + sign * np.arange(49)) % len(rim)]
        legs[side] = [np.roll(np.r_[outside, saddle[-2:0:-1]], -24)]
    for n, _ in _ROOT[1:]:
        for side, _ in _SIDES:
            legs[side].append(row(n))

    panels = list(_panels(trunk, _BOWL, (.005, .78, .99, .215)))
    for side, sign in _SIDES:
        rect = (.005 if sign > 0 else .505, .005, .49, .765)
        panels.extend(_panels(legs[side], _ROOT, rect, mirror=sign < 0))
    faces, uv = zip(*panels)
    return np.concatenate(faces), np.concatenate(uv), trunk, saddle, legs


def _sample(row, count):
    """按原环的解剖角度采样，跨越首尾但不重复端点。"""
    q = np.arange(count) * len(row) / count
    i = q.astype(int)
    return row[i] + (row[(i+1) % len(row)] - row[i]) * (q-i)[:, None]


def _hip(rows, base):
    """侧髋在大转子处展开，后侧由两片承重弧衔接到骶部，腰口不动。"""
    x, y, z = rows.transpose(2, 0, 1)
    t = (z - base) / _DEPTH
    back = np.cos(np.arange(rows.shape[1]) * (2.*np.pi / rows.shape[1]))
    q = (x / np.max(np.abs(x), axis=1, keepdims=True))**2
    depth = .5 * np.ptp(y, axis=1, keepdims=True)
    x *= 1. + .029 * q * _ease(1.40, .08, t)
    seat = (1.53*q - .010) * (1. - q)**4
    y += depth * seat * (back > 0.) * _ease(1.40, .28, t) * (.88 + .12*_ease(-.4, .32, t))
    y += .018 * depth * np.maximum(-back, 0.)**4 * _ease(.74, 0., t)


def _thigh(rows, sign, base, knee):
    """把原伸入髋内的冗余圈用于大腿上段，保留膝以下及原 44×36 的列对应。"""
    z = rows[:, 0, 2].copy()
    first = np.searchsorted(z, max(knee, base - 2.70*_DEPTH))
    u = np.linspace(0., 1., len(rows)-first)
    levels = z[first] + (base - _DEPTH - z[first]) * u * (1. + .38*(1. - u))
    rings = rows[first:]
    rings[:] = PchipInterpolator(z, rows, axis=0)(levels)
    rings[:, :, 2] = levels[:, None]
    a = np.arange(rows.shape[1]) * (2.*np.pi / rows.shape[1])
    side, rear = np.cos(a), np.sin(a)
    strength = _ease(z[first], base - 1.18*_DEPTH, levels)[:, None]
    # 股外侧在上段略向外展，股前肌腹先于后侧收束，不把腿根截成正圆。
    rings[:, :, 0] += sign * strength * (1.0 + 1.65*np.maximum(side, 0.)**2)
    rings[:, :, 1] += strength * (1.35*np.maximum(rear, 0.)**2 - 2.4*np.minimum(rear, 0.)**2)
    inner = np.min(sign * rings[:, :, 0], axis=1, keepdims=True)
    rings[:, :, 0] += sign * np.maximum(0., 7. - inner) * (.5 - .5*side)**2


def _bowl(p, lower, trunk, saddle):
    """沿原腹、背、侧髋的末段切线向下，再从两侧逐渐包向同一个弧形底。"""
    slope = (lower[0] - lower[1]) / (lower[1, 0, 2] - lower[0, 0, 2])
    for i, ring in enumerate(trunk):
        t = _station(_BOWL, i)[:, None]
        start = _sample(lower[0], len(ring))
        back = np.cos(np.arange(len(ring)) * (2.*np.pi / len(ring)))
        drop = _DEPTH * (.16 + .01*back**2)[:, None]
        bend = np.zeros_like(start)
        bend[:, 0] = -.004 * start[:, 0]
        bend[:, 1] = -_DEPTH * (.018 * back**3 + .006 * back**5)
        p[ring] = start + drop*t*_sample(slope, len(ring)) + t*t*bend

    front, rear = p[saddle[0]], p[saddle[-1]]
    u = np.linspace(0., 1., len(saddle))[:, None]
    span = .26*u + .37*(1. - np.cos(np.pi*u))
    arc = front + (rear-front)*span
    q = (2.*u[:, 0] - 1.)**2
    arc[:, 2] -= .13*_DEPTH * (1. - q) * (1. + .35*q)
    p[saddle[1:-1]] = arc[1:-1]
    return _sample(slope, len(trunk[-1])) + 2.*bend/drop


def _socket(p, rim, slope, links, leg, sign):
    """外侧循髋弧，前后两翼斜转到股骨，中桥先横向展开再下行到腿内侧。"""
    start = p[links[0]]
    n = len(start)
    end = _sample(leg[-1], n)
    delta = end - start
    arrive = _sample(leg[-1] - leg[-2], n) / (leg[-1, 0, 2] - leg[-2, 0, 2])
    arrive *= delta[:, 2:]

    # 把周向滑动与下行分开。外侧从躯干末圈借切平面，终点用实腿末段斜率。
    j = np.arange(-24, 25)
    k = (48 + sign*(j+24)) % len(rim)
    tangent = np.roll(p[rim], -1, axis=0) - np.roll(p[rim], 1, axis=0)
    tangent[:, 2] = 0.
    tangent = tangent[k] / np.linalg.norm(tangent[k], axis=1, keepdims=True)
    depart = np.zeros_like(start)
    depart[j] = -delta[j, 2:] * slope[k]
    slide = ((delta[j] - depart[j]) * tangent).sum(axis=1, keepdims=True)
    depart[j] += .62 * tangent * slide

    col = np.arange(n)
    angle = col * (2.*np.pi / n)
    side, rear = np.cos(angle), np.sin(angle)
    distance = np.minimum(col, n-col)
    corner = _ease(18., 24., distance)
    sweep = 1. - _ease(24., 33., distance)
    inner = _DEPTH * np.column_stack((sign*(.27 + .045*sweep),
                                     -.28 * np.sign(rear) * sweep, -.54 * sweep))
    depart += corner[:, None] * (inner - depart)
    # 后侧的承重弧向外上斜收，前侧过渡稍长。两个接环均不改位置和一阶导。
    fold = np.maximum(rear, 0.)**5
    for i, ring in enumerate(links[1:-1], start=1):
        t = _station(_ROOT, i)[:, None]
        a, b, v, w = (_sample(q, len(ring)) for q in (start, delta, depart, arrive))
        point = a + t*t*(3. - 2.*t)*b + t*(1.-t)**2*v - t*t*(1.-t)*w
        point[:, 2:] = a[:, 2:] + t*b[:, 2:] + t*(1.-t)**5*(v[:, 2:] - b[:, 2:])
        posterior, lateral = _sample(np.column_stack((fold, side)), len(ring)).T
        s = t[:, 0]
        roll = 16.*s**2 * (1.-s)**2 * (1. + .65*lateral*(1.-2.*s))
        point[:, 1] -= .016*_DEPTH * posterior * roll
        p[ring] = point
    p[links[-1]] = leg[-1]


def _influences(points, base):
    """三块皮肤共用一套连续骨权。中桥由骨盆承托，分腿后各自只随本侧。"""
    x, y, z = points.reshape(-1, 3).T / _DEPTH
    z = z - base / _DEPTH
    front = _ease(.6, -.6, y)
    follow = _ease(.65 + .20*front, -1.15, z)
    cradle = _ease(.56, .03, np.abs(x)) * _ease(-.89, -.30, z)
    follow *= 1. - .76*cradle
    width = .035 + .17*_ease(-.84, -.19, z)
    left = _ease(-width, width, x)
    return {"hips": 1. - follow, "thigh.L": follow*left, "thigh.R": follow*(1. - left)}


def _shares(field, idx, amount):
    for bone, values in field.items():
        share = values[idx] * amount
        keep = share > 0.
        if np.any(keep):
            yield bone, idx[keep], share[keep]


def _uncap(mesh):
    """仅移除大腿顶端的封面。保留下端封面给足部，绝不删除、重排旧点。"""
    import bmesh

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        rim = list(bm.verts)[-36:]
        cap = next((f for f in rim[0].link_faces if len(f.verts) == 36 and set(f.verts) == set(rim)), None)
        if cap is not None:
            bm.faces.remove(cap)
            bm.normal_update()
            bm.to_mesh(mesh)
            mesh.update()
    finally:
        bm.free()


def fit(ctx, objects) -> dict:
    """接在接缝修形后、足部与打底前。原对象不合并，拼接三圈逐点共位共权。"""
    from common import bl, top_geo

    body = design.section("body")
    names = body["names"]
    parts = {o.name: o for o in objects}
    slots = {s.o.name: i for i, s in enumerate(ctx.mesh_w)}
    counts = {}

    def commit(name, rows, weights, rim_z):
        skin = ctx.mesh_w[slots[name]]
        p = rows.reshape(-1, 3)
        delta = p - top_geo.read_mm(parts[name].data.vertices)
        counts[name] = top_geo.remap_mm(parts[name], lambda q: q + delta, tolerance=1.e-5)
        ink = _ease(0., .26*_DEPTH, np.abs(p[:, 2] - rim_z))
        if skin.thick_w is not None:
            ink *= skin.thick_w
        ctx.mesh_w[slots[name]] = skin._replace(weights=weights, line="skin", thick_w=ink)

    waist = names["lower_torso"]
    upper = parts[waist]
    lower = top_geo.read_mm(upper.data.vertices).reshape(-1, 192, 3)
    base = lower[0, 0, 2]
    _hip(lower, base)
    field = _influences(lower, base)
    weights = []
    for bone, idx, values in ctx.mesh_w[slots[waist]].weights:
        if bone == "hips":
            weights.extend(_shares(field, idx, values))
        else:
            weights.append((bone, idx, values))
    commit(waist, lower, weights, base)

    faces, uv, trunk, saddle, legs = layout()
    p = np.empty((int(legs["R"][-1][-1]) + 1, 3))
    slope = _bowl(p, lower, trunk, saddle)
    knee = np.asarray(body["weights"]["knee"]) * 1000.
    for side, sign in _SIDES:
        name = names["leg"][side]
        mesh = parts[name].data
        rows = top_geo.read_mm(mesh.vertices).reshape(44, 36, 3)
        _thigh(rows, sign, base, knee[1])
        _socket(p, trunk[-1], slope, legs[side], rows, sign)
        _uncap(mesh)
        z = rows[:, :, 2].ravel()
        idx = np.arange(len(z))
        thigh = _ease(*knee, z)
        pelvis = _influences(rows, base)["hips"]
        weights = [("shin." + side, idx, 1. - thigh), ("thigh." + side, idx, thigh*(1. - pelvis)),
                   ("hips", idx, thigh*pelvis)]
        commit(name, rows, weights, base - _DEPTH)

    field = _influences(p, base)
    weights = list(_shares(field, np.arange(len(p)), 1.))
    distance = np.minimum(base - p[:, 2], p[:, 2] - (base - _DEPTH))
    ink = _ease(0., .26*_DEPTH, distance) * _ease(0., .29*_DEPTH, np.abs(p[:, 0]))
    fine = int(upper.get("fine", 1))
    bridge = ctx.mesh(name=NAME, v=p*.001, fs=faces, uv=uv.reshape(-1, 2), mats=upper.data.materials[0],
                      weights=weights, outline=ctx.mesh_w[slots[waist]].outline, thick_w=ink,
                      line="skin", fine=fine, normals="keep", crease=0.)
    if fine:
        # 躯干与桥面同级细分；腿和脚保留原笼。固定桥面下口，避免渲染时内缩。
        corners = np.zeros(len(p), np.float32)
        for side, _ in _SIDES:
            corners[legs[side][-1]] = 1.
        bl.layer(bridge.data, "crease_vert", "FLOAT", "POINT").data.foreach_set("value", corners)
    counts[NAME] = len(p)
    return {"parts": counts, "vertices": sum(counts.values())}
