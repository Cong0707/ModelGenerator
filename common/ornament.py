"""饰物制版：局部标架、等弧镶口、封头线材与独立金属壳。长度单位随调用方。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from . import mesh_io
from .pleating import panel_quads


def unit(v):
    v = np.asarray(v, float)
    return v / max(1.e-12, float(np.linalg.norm(v)))


@dataclass(frozen=True)
class Plane:
    """芯、围托、背板和安装线共用一个可滚转的切平面。"""
    origin: np.ndarray
    ux: np.ndarray
    vx: np.ndarray
    n: np.ndarray

    @classmethod
    def rolled(cls, center, normal, roll=0.):
        n = unit(normal)
        up = np.array((0., 0., 1.)) - n * n[2]
        if np.linalg.norm(up) < 1.e-6:
            up = np.array((1., 0., 0.)) - n * n[0]
        v = unit(up)
        u = unit(np.cross(v, n))
        c, s = math.cos(roll), math.sin(roll)
        return cls(np.asarray(center, float).reshape(3), u*c - v*s, u*s + v*c, n)

    def pt(self, u, v, height=0.):
        return (self.origin + np.asarray(u)[..., None]*self.ux
                + np.asarray(v)[..., None]*self.vx + np.asarray(height)[..., None]*self.n)


class Lame:
    """一份象限弧长表同时驱动围边取样、镶珠插位和不等点数圈之间的缝合。"""
    def __init__(self, aspect, power, divisions, samples):
        self.aspect, self.power = aspect, power
        self.angle = np.linspace(0., math.pi/2, samples)
        c, s = np.cos(self.angle), np.sin(self.angle)
        speed = power * np.hypot(np.abs(c)**(power-1)*s, np.abs(s)**(power-1)*c*aspect)
        distance = np.r_[0., np.cumsum(.5*(speed[1:] + speed[:-1])*np.diff(self.angle))]
        self.fraction = distance / distance[-1]
        self.quarter = np.interp(np.linspace(0., distance[-1], divisions+1), distance, self.angle)
        self.quarter[-1] = math.pi/2
        self.theta = (np.arange(4)[:, None]*(math.pi/2) + self.quarter[:-1]).ravel()

    def xy(self, theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.sign(c)*np.abs(c)**self.power, self.aspect*np.sign(s)*np.abs(s)**self.power

    def indices(self, angles):
        """Find the nearest perimeter samples for angular spokes; include the closing seam."""
        q, local = divmod(angles, math.pi/2)
        arc = (q + np.interp(local, self.angle, self.fraction))/4
        bounds = np.r_[np.rint(arc*len(self.theta)).astype(int), len(self.theta)]
        if bounds[0] or np.any(np.diff(bounds) <= 0):
            raise ValueError("镶口采样不足，无法逐弧缝合")
        return bounds


def part(vertices, faces, slots, uv=None):
    """A point-UV piece, or a loop-UV piece with a separate seam."""
    v = np.asarray(vertices, float).reshape(-1, 3)
    mi = np.broadcast_to(np.asarray(slots, np.int32), (len(faces),)).copy()
    return v, faces, mi, np.zeros((len(v), 2)) if uv is None else uv


def join(pieces):
    """拼合独立闭壳，不焊接、不去重；保留每个壳的材质分段及点 UV。"""
    vs, fs, slots, uv = [], [], [], []
    offset = 0
    for v, faces, mi, tex in pieces:
        if len(v) != len(tex):
            raise ValueError("单独接缝的面角 UV 不可与点 UV 合并")
        vs.append(v)
        fs.extend(tuple(int(j) + offset for j in f) for f in faces)
        slots.append(mi)
        uv.append(tex)
        offset += len(v)
    return np.vstack(vs), fs, np.concatenate(slots), np.vstack(uv)


def bands(rows, cols, *, ring=True, closed=False, reverse=False):
    """横列可成环，纵列可合缝，绕序变化时维持每面相同的首角。"""
    ids = np.arange(rows*cols).reshape(rows, cols)
    if closed:
        ids = np.vstack((ids, ids[:1]))
    quads = panel_quads(ids, ring=ring).reshape(-1, 4)
    return (quads if reverse else quads[:, (0, 3, 2, 1)]).tolist()


def bezel(plane, outline, profile, radius, thickness):
    """以截面列 (径向比例，升高，槽序) 绕平面轮廓闭合成双向环。"""
    x, y = outline.xy(outline.theta)
    scale, rise, slots = np.asarray(profile, float).T
    m = len(x)
    u, v = (scale[:, None]*x).ravel(), (scale[:, None]*y).ravel()
    xyz = plane.pt(u*radius, v*radius, np.repeat(rise, m)*thickness)
    uv = np.stack((.5 + .5*u, .5 + .5*v/outline.aspect), axis=1)
    return part(xyz, bands(len(scale), m, closed=True), np.repeat(slots, m), uv)


def bead(center, radii, slot, *, segments, rings, axes=None):
    """Oriented ellipsoid with one vertex per pole and no collapsed quads."""
    center = np.asarray(center, float)
    a, b, c = (unit(x) for x in (np.eye(3) if axes is None else axes))
    rx, ry, rz = radii
    theta = math.tau*np.arange(segments)/segments
    phi = math.pi*np.arange(1, rings)[:, None]/rings
    x, y = np.cos(theta)*np.sin(phi)*rx, np.sin(theta)*np.sin(phi)*ry
    mid = center + a*x[..., None] + b*y[..., None] + c*(np.cos(phi)*rz)[..., None]
    v = np.vstack((center + c*rz, mid.reshape(-1, 3), center - c*rz))
    last = len(v)-1-segments
    fs = [(0, 1+j, 1+(j+1)%segments) for j in range(segments)]
    fs.extend(tuple(i+1 for i in f) for f in bands(rings-1, segments, reverse=True))
    fs.extend((len(v)-1, last+(j+1)%segments, last+j) for j in range(segments))
    return part(v, fs, slot)


def _caps(rows, cols, flip=False):
    """Two interleaved fans. Keep their face order in sync with loop UVs."""
    end = rows*cols
    last = end-cols
    for j in range(cols):
        a, b = (j, (j+1)%cols) if flip else ((j+1)%cols, j)
        yield end, a, b
        yield end+1, last+b, last+a


def wire(points, radii, sides, slots, *, side=None, uv=None):
    """变截面线材。平面爪可锁定侧向，空间线按相邻截面平行传输。"""
    p = np.asarray(points, float)
    tang = np.vstack((p[1]-p[0], p[2:]-p[:-2], p[-1]-p[-2]))
    if side is None:
        tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1.e-12
        ref = (0., 0., 1.) if abs(tang[0, 2]) < .9 else (1., 0., 0.)
        x = [unit(np.cross(tang[0], ref))]
        for t in tang[1:]:
            prev = x[-1] - t*float(np.dot(x[-1], t))
            x.append(unit(np.cross(t, ref) if np.linalg.norm(prev) < 1.e-9 else prev))
        x = np.asarray(x)
    else:
        tang = np.array([unit(t) for t in tang])
        x = np.broadcast_to(unit(side), p.shape)
    y = np.array([unit(v) for v in np.cross(tang, x)])
    angle = (math.tau*np.arange(sides)/sides)[:, None]
    r = np.broadcast_to(np.asarray(radii, float), (len(p),))
    sweep = x[:, None]*np.cos(angle) + y[:, None]*np.sin(angle)
    v = (p[:, None] + r[:, None, None]*sweep).reshape(-1, 3)
    fs = bands(len(p), sides)
    fs.extend(_caps(len(p), sides))
    return part(np.vstack((v, p[0], p[-1])), fs, slots, uv)


def oval(plane, rx, rz, gauge, major, minor, slot):
    """Closed oval link with a circular section normal to its tangent."""
    t = math.tau*np.arange(major)/major
    line = plane.pt(rx*np.cos(t), rz*np.sin(t))
    tangent = plane.ux*(-rx*np.sin(t))[:, None] + plane.vx*(rz*np.cos(t))[:, None]
    radial = np.array([unit(np.cross(unit(v), plane.n)) for v in tangent])
    phi = (math.tau*np.arange(minor)/minor)[:, None]
    v = line[:, None] + gauge*(radial[:, None]*np.cos(phi) + plane.n*np.sin(phi))
    return part(v, bands(major, minor, closed=True, reverse=True), slot)


def plate(plane, center, half, corner, front, back, bevel, divisions, cap, edge):
    """Rounded plate with front and back bevels, four bands and two radial caps."""
    cu, cv = center
    layers = []
    for inset, z in ((bevel, front), (0., front-bevel), (0., back+bevel), (bevel, back)):
        w, h = np.asarray(half)-inset
        r = max(0., min(corner-inset, w, h))
        pts = []
        for k, (u, v) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            a = np.radians(90.*(k + np.arange(divisions+1)/divisions))
            pts.append(plane.pt(cu + (u*(w-r) + r*np.cos(a)), cv + (v*(h-r) + r*np.sin(a)), z))
        layers.append(np.vstack(pts))
    n = len(layers[0])
    fs = bands(len(layers), n)
    fs.extend(_caps(len(layers), n, flip=True))
    slots = np.repeat((cap, edge, edge, cap, cap), n)
    return part(np.vstack((*layers, plane.pt(cu, cv, front), plane.pt(cu, cv, back))), fs, slots)


def pattern_ridges(points, faces, angle):
    """在裁片静息形上找折线。挂接后的角度会变，顶点与边的对应关系不变。"""
    if not angle:
        return set()
    # 三角面将末角补回首角，统一用两条对角线的叉积取法向。
    quads = np.asarray([(*f, f[0]) if len(f) == 3 else f for f in faces], np.int32)
    a, b, c, d = points[quads].transpose(1, 0, 2)
    normals = np.cross(c-a, d-b)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.e-12)
    limit = math.cos(math.radians(angle))
    adjacent, sharp = {}, set()
    for face, n in zip(faces, normals, strict=True):
        for i, k in enumerate(face):
            edge = tuple(sorted((face[i-1], k)))
            if edge in adjacent and np.dot(n, adjacent[edge]) < limit:
                sharp.add(edge)
            adjacent[edge] = n
    return sharp


def triangles(faces):
    """Triangulate convex strips around the stored first corner for preflight contact."""
    return np.asarray([(f[0], f[k], f[k+1]) for f in faces for k in range(1, len(f)-1)], np.int32)


def support(meshes, *, scale=1., bounds=None):
    """按静息三角形合并多个支承面。窗口只剔除整片在外的面，不漏掉跨界长边。"""
    vs, fs, offset = [], [], 0
    for mesh in meshes:
        p = mesh_io.positions(mesh)*scale
        t = mesh_io.triangles(mesh)
        if bounds is not None:
            low, high = bounds
            q = p[t]
            keep = np.all((q.min(axis=1) <= high) & (q.max(axis=1) >= low), axis=1)
            ids, inverse = np.unique(t[keep].ravel(), return_inverse=True)
            p, t = p[ids], inverse.reshape(-1, 3)
        if len(t):
            vs.append(p)
            fs.append(t+offset)
            offset += len(p)
    if not fs:
        raise ValueError("挂件区域中没有支承面")
    return mesh_io.surface_tree(np.vstack(vs), np.vstack(fs))
