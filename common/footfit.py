"""鞋内静息姿态。脚底、足背、趾间和趾甲都来自同一张公模，单位为毫米。"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from common import mesh_io, top_geo
from common.catmull import smoothstep as _ease
from common.legs_v8 import shin_section


def _profile(rows, at):
    table = np.asarray(rows, dtype=float)
    sample = PchipInterpolator(table[:, 0], table[:, 1:])
    return sample(np.clip(at, table[0, 0], table[-1, 0])).T


def _tuck(data, objects, side, sock):
    """只将原有的袜下摆内翻边收入实测鞋口，保留外摆高低和褶形。"""
    vamp, columns, height, inset = data["tuck"]
    mesh = objects[vamp + side].data
    upper = mesh_io.surface_tree(top_geo.read_mm(mesh.vertices), mesh_io.triangles(mesh))
    edge = sock[:columns]
    edge[:, 2] = height
    centre = edge.mean(axis=0)
    rays = edge - centre
    radii = np.linalg.norm(rays, axis=1)
    for i, ray in enumerate(top_geo.unit(rays)):
        hit = upper.ray_cast(centre.tolist(), ray.tolist())[3]
        if hit is not None and hit - inset < radii[i]:
            edge[i] = centre + (hit - inset) * ray


def _cuff(data, objects, side, sign):
    """袜跟留在鞋口。筒身平移而不压掉褶量，上段和吊饰用同一刚性位移。"""
    if "cuff" not in data:
        return
    sock, trim = (prefix + side for prefix in data["cuff"])
    for name, obj in objects.items():
        if name != sock and not name.startswith(trim):
            continue
        p = top_geo.read_mm(obj.data.vertices)
        dx, dy = _profile(data["cuff_shift"], p[:, 2])
        p[:, 0] += sign * dx
        p[:, 1] += dy
        if name == sock:
            _tuck(data, objects, side, p)
        top_geo.apply_mm(obj.data, p)


def _shaft(data, p, sign):
    """以原胫骨截面为基准收放，只给靴口以下和上方缓冲带施加压量。"""
    z = p[:, 2]
    lift, dx, dy, sx, sy = _profile(data["shaft"], z)
    axis = shin_section(z, 4, sign).mean(axis=1)
    x = axis[:, 0] + sign*dx + (p[:, 0] - axis[:, 0])*sx
    y = axis[:, 1] + dy + (p[:, 1] - axis[:, 1])*sy
    return np.column_stack((x, y, z + lift))


def _plant(data, local, origin, sign):
    # 沿原脚掌的前后位置采样。斜跟处足背随足垫前倾，到跖趾关节
    # 重新展平；鞋尖两边逐渐后收，保持五趾的横向次序。
    x, forward, z = local.T
    cx, cy, bed, width, lean, depth = _profile(data["bed"], forward)
    sweep = data["toe_sweep"] * x*x * _ease(105., 169., forward)
    p = np.column_stack((sign*(cx + width*x), cy - lean*z + sweep, bed + depth*z))
    # 沿跟腱转回竖直胫轴。趾尖朝向不牵动上方腿网，也不在踝部拼接第二个网。
    join = z > 72.
    rest = origin + local[join] * (sign, -1., 1.)
    blend = _ease(72., 114., z[join])[:, None]
    p[join] += blend * (_shaft(data, rest, sign) - p[join])
    return p


def _cavity(data, objects, side):
    """只读已经成型的鞋面、足垫、靴筒或袜里，不采样装饰和描边。"""
    points, faces = [], []
    start = 0
    for prefix in data["shells"]:
        mesh = objects[prefix + side].data
        points.append(top_geo.read_mm(mesh.vertices))
        faces.append(mesh_io.triangles(mesh) + start)
        start += len(mesh.vertices)
    return mesh_io.surface_tree(np.concatenate(points), np.concatenate(faces))


def _clearance(data, cavity, p, sign):
    # 鞋内导线由趾向跟再向上，Y+Z 单调。沿此坐标分配射线起点，
    # 免得踝弯内侧在跟杯和鞋舌之间跳段；筒口改用水平射线。
    path = np.asarray(data["core"], dtype=float)
    s = path[:, 1] + path[:, 2]
    _, y, z = p.T
    core = np.column_stack([np.interp(y+z, s, v) for v in path.T])
    core[:, 0] *= sign
    core[:, 2] += _ease(*data["ankle"], z) * (z - core[:, 2])
    ray = p - core
    r = np.linalg.norm(ray, axis=1)
    margin = 2.4 + 1.3 * _ease(85., 180., z)
    for i in np.flatnonzero((r > 1e-6) & (z < path[-1, 2])):
        direction = ray[i] / r[i]
        _, normal, _, hit = cavity.ray_cast(core[i].tolist(), direction.tolist())
        if hit is None:
            continue
        # 将法向余量换算到射线。窄处渐进受压，不把相邻点逐个截平在鞋壁上。
        gap = margin[i] / max(.55, abs(np.dot(direction, normal)))
        limit = max(.5 * hit, hit - gap)
        band = min(2., .5 * limit)
        excess = r[i] - (limit - band)
        if excess > 0.:
            p[i] -= direction * (excess**2 / (band + excess))


def fit(data, objects, mesh, side, sign, origin, local):
    """先出穿鞋的足姿，再按实物内壁留量；原腿首圈与新接胫部使用同一变换。"""
    _cuff(data, objects, side, sign)
    cavity = _cavity(data, objects, side)
    leg = top_geo.read_mm(mesh.vertices)
    below = leg[:, 2] < data["shaft"][-1][0]
    foot = _plant(data, local, origin * 1000., sign)
    fitted = np.vstack((foot, _shaft(data, leg[below], sign)))
    _clearance(data, cavity, fitted, sign)
    leg[below] = fitted[len(foot):]
    top_geo.apply_mm(mesh, leg)
    return .001 * fitted[:len(foot)]


def weights(data, side, points, indices):
    """鞋面和脚掌共用折弯区。带趾骨时甲床也要沿着同一条折线屈伸。"""
    _, y, z = (points * 1000.).T
    shin = _ease(*data["ankle"], z)
    foot = 1. - shin
    parts = [("shin.", shin)]
    if "hinge" in data:
        low, high, fore, back, top_fore, top_back = data["hinge"]
        t = _ease(low, high, z)
        toe = 1. - _ease(fore + t*(top_fore - fore), back + t*(top_back - back), y)
        parts.append(("toe.", foot * toe))
        foot = foot * (1. - toe)
    parts.append(("foot.", foot))
    return [(bone + side, indices[w > 0.], w[w > 0.]) for bone, w in parts if np.any(w > 0.)]
