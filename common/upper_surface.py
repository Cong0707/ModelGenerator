"""数值鞋面：可由双轨截面或实际环网求值。制版域、曲率和采样密度由调用方给定。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .kinds import F64


def unit(v: F64) -> F64:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-12)


def signed(x, power):
    """保留象限的超椭圆分量，指数可沿截面连续变化。"""
    return np.sign(x) * np.abs(x)**power


def stations(controls: F64, at: F64) -> F64:
    """按截面编号插值一组同步导线；两端延续割线，不折平末站切向。"""
    n = len(controls)
    i = np.clip(np.floor(at).astype(int), 0, n - 2)
    t = np.clip(at - i, 0., 1.)[..., None]
    b, c = controls[i], controls[i + 1]
    a = np.where((i > 0)[..., None], controls[np.maximum(0, i - 1)], 2*b - c)
    d = np.where((i + 2 < n)[..., None], controls[np.minimum(n - 1, i + 2)], 2*c - b)
    return .5 * (2*b + (c - a)*t + (2*a - 5*b + 4*c - d)*t*t + (3*b - a - 3*c + d)*t**3)


@dataclass(frozen=True)
class RailLast:
    """一站给出脚背与鞋底两条纵轨的 YZ 及半宽；截面可由幂曲线过渡到等角超椭圆。"""
    rails: F64
    axis: float
    exponents: Callable

    def point(self, k, degrees, fullness=0.):
        k, a = np.broadcast_arrays(np.asarray(k, float), np.radians(degrees))
        rail = stations(self.rails, k)
        f, g, width = rail[..., :2], rail[..., 2:4], rail[..., 4]
        mid, line = (f + g) / 2, f - g
        height = np.linalg.norm(line, axis=-1) / 2
        c, s = np.cos(a), np.sin(a)
        px, py, degree = self.exponents(k, s)
        radius = (np.abs(c)**degree + np.abs(s)**degree)**(-1 / degree)
        x, y = width * signed(c, px), height * signed(s, py)
        x += (width*c*radius - x) * fullness
        y += (height*s*radius - y) * fullness
        yz = mid + line / (2*height)[..., None] * y[..., None]
        return np.concatenate(((x + self.axis)[..., None], yz), axis=-1)


def grid_sample(grid: F64, row, col, *, wrap: bool) -> F64:
    """闭合靴面周期插值，开口裁片只在本片边界内取样。"""
    n, m = grid.shape[:2]
    r = np.clip(np.asarray(row, float), 0., n - 1.)
    c = np.asarray(col, float) if wrap else np.clip(np.asarray(col, float), 0., m - 1.)
    i = np.minimum(np.floor(r).astype(int), n - 2)
    j = np.floor(c).astype(int)
    if not wrap:
        j = np.minimum(j, m - 2)
    v, u = (r - i)[..., None], (c - j)[..., None]
    left, right = j % m, (j + 1) % m
    low = grid[i, left]*(1. - u) + grid[i, right]*u
    high = grid[i + 1, left]*(1. - u) + grid[i + 1, right]*u
    return low*(1. - v) + high*v


@dataclass(frozen=True)
class Surface:
    """沿楦方向为 r，环向为 c。法向由实曲面的两条切线决定，筒口可沿末端切向延长。"""
    sample: Callable
    stop: float
    step: tuple[float, float]
    extend: float = 0.
    reverse: bool = False
    normalize: Callable = unit

    def frame(self, r, c):
        r, c = np.broadcast_arrays(np.asarray(r, float), np.asarray(c, float))
        q = np.clip(r, 0., self.stop)
        dr, dc = self.step
        along = self.sample(np.minimum(q + dr, self.stop), c) - self.sample(np.maximum(q - dr, 0.), c)
        across = self.sample(q, c + dc) - self.sample(q, c - dc)
        n = np.cross(across, along) if self.reverse else np.cross(along, across)
        base = self.sample(q, c)
        if self.extend and np.any(r > self.stop):
            end = np.full_like(q, self.stop)
            tangent = (self.sample(end, c) - self.sample(end - self.extend, c)) / self.extend
            base += tangent * np.maximum(r - self.stop, 0.)[..., None]
        return base, self.normalize(n)

    def __call__(self, r, c, lift=None):
        if lift is None:
            if not self.extend or np.max(r) <= self.stop:
                return self.sample(np.clip(r, 0., self.stop), c)
            return self.frame(r, c)[0]
        r, c, lift = np.broadcast_arrays(r, c, np.asarray(lift, float))
        base, normal = self.frame(r, c)
        return base + normal*lift[..., None]

    def across(self, r, c):
        return np.linalg.norm(self(r, c + 1.) - self(r, c - 1.), axis=-1) / 2

    def seam(self, course, r, c, step):
        """求与缝线正交的单位站距和相对缝线的有符号距离。"""
        q = course(c)
        t = self.normalize(self(course(c + 1.), c + 1.) - self(course(c - 1.), c - 1.))
        d = (self(q + step, c) - self(q - step, c)) / (2 * step)
        scale = np.linalg.norm(d - t * (d*t).sum(-1, keepdims=True), axis=-1)
        return (r - q)*scale, scale

    def project(self, targets, rows, cols, *, steps, limits, iterations):
        """先由规则采样找到最近面域，再作有界的切平面最小二乘迭代。"""
        rows, cols = np.meshgrid(rows, cols, indexing="ij")
        nearest = cKDTree(self(rows, cols).reshape(-1, 3)).query(targets)[1]
        r, c = rows.ravel()[nearest], cols.ravel()[nearest]
        dr, dc = steps
        for _ in range(iterations):
            jac = np.stack(((self(r + dr, c) - self(r - dr, c))/(2*dr),
                            (self(r, c + dc) - self(r, c - dc))/(2*dc)), -1)
            rhs = np.einsum("nij,ni->nj", jac, targets - self(r, c))
            metric = np.einsum("nij,nik->njk", jac, jac)
            shift = np.linalg.solve(metric, rhs[..., None])[..., 0]
            r, c = (np.stack((r, c), -1) + np.clip(shift, -np.asarray(limits), limits)).T
        return np.stack((r, c), -1)


class Strip(NamedTuple):
    points: F64
    normals: F64
    width: F64
    course: F64

    def at(self, j, v):
        r = np.interp(v, self.width, np.arange(len(self.width)))
        return grid_sample(self.points, r, j, wrap=False), unit(grid_sample(self.normals, r, j, wrap=False))

    def frame(self, at, du, dv):
        j = np.interp(at, self.course, np.arange(len(self.course)))
        p, n = self.at(j, 0.)
        x = unit(self.at(j + du, 0.)[0] - self.at(j - du, 0.)[0])
        y = unit(self.at(j, dv)[0] - self.at(j, -dv)[0])
        z = unit(np.cross(x, y))
        if z @ n < 0:
            y, z = -y, -z
        return p, x, y, z


def strap(surface: Surface, course, columns, start, end, target, component, width, span, height, *,
          fraction, bounds, steps, stride) -> Strip:
    """从两个截面之间的目标线打版；把实际半宽换算为逐列站数，再沿局部法线起棱。"""
    lo = surface.sample(start, columns)[..., component]
    hi = surface.sample(end, columns)[..., component]
    t = np.clip((target - lo) / (hi - lo + 1.e-9), *fraction)
    centre = np.clip(start + t*(end - start), *bounds)
    chord = surface(centre + stride, columns) - surface(centre - stride, columns)
    metric = np.linalg.norm(chord, axis=-1) / (2*stride)
    reach = np.clip(span / (metric + 1.e-9), *steps)
    row = centre + width[:, None]*reach
    base, normals = surface.frame(row, columns)
    return Strip(base + normals*height[:, None, None], normals, width, course)


def quads(rows: int, cols: int, *, wrap=True, loop=False, drop=()):
    """未取模的四角格点：几何闭合时仍保留纹理的末列和末行。可整格留孔。"""
    i, j = np.indices((rows if loop else rows - 1, cols if wrap else cols - 1)).reshape(2, -1)
    if drop:
        keep = ~np.isin(i*cols + j, [r*cols + c for r, c in drop])
        i, j = i[keep], j[keep]
    return np.stack((i, i, i + 1, i + 1), 1), np.stack((j, j + 1, j + 1, j), 1)


def corners(ij, rows, cols):
    i, j = ij
    return [tuple(face) for face in ((i % rows)*cols + j % cols).tolist()]


def uv_grid(ij, us, vs):
    i, j = ij
    return np.stack((np.asarray(us)[j], np.asarray(vs)[i]), axis=-1).reshape(-1, 2)


def round_rect(hu, hv, radius, straight, curved):
    half = np.array([hu, hv]) - radius
    if np.any(half < 0):
        raise ValueError("扣角半径超过窄边半宽")
    path = []
    for k, sign in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        t = np.linspace(k*np.pi/2, (k+1)*np.pi/2, curved)
        path.append(half*sign + radius*np.column_stack((np.cos(t), np.sin(t))))
    u = np.linspace(0., 1., straight + 2)[1:-1, None]
    return np.concatenate([p for a, b in zip(path, path[1:] + path[:1])
                           for p in (a, a[-1]*(1. - u) + b[0]*u)])


def rolled_loop(centre, axis, up, radii, wire, count, sides, *, contour=None):
    """平面闭环，可采样椭圆或显式扣形。保留扁管两轴，返回角点索引和相位供逐面分色。"""
    a, b = unit(np.asarray(axis, float)), unit(np.asarray(up, float))
    n = unit(np.cross(a, b))
    if contour is None:
        t = np.arange(count) * (2*np.pi / count)
        x, y = np.cos(t)[:, None], np.sin(t)[:, None]
        rx, ry = radii
        # 轴端以极小的横距区分相交的圆弧切向。
        def away(v):
            return np.sign(v)*np.maximum(np.abs(v), 1.e-7)
        path = centre + a*rx*away(x) + b*ry*away(y)
        tangent = unit(-a*rx*y + b*ry*x)
    else:
        path = centre + a*contour[:, :1] + b*contour[:, 1:]
        tangent = unit(np.roll(path, -1, 0) - np.roll(path, 1, 0))
    radial = unit(np.cross(tangent, n))
    phase = np.arange(sides) * (2*np.pi / sides)
    rings = path[:, None] + radial[:, None]*wire[0]*np.cos(phase)[:, None] + n*wire[1]*np.sin(phase)[:, None]
    ij = quads(len(path), sides, loop=True)
    return rings.reshape(-1, 3), corners(ij, len(path), sides), ij, phase


def cord(path, side, normal, radius, squash, sides, *, phase=0.):
    """沿给定标架扫掠；平移标架适合细滚边，曲面标架适合贴面编绳。"""
    phi = 2*np.pi*(np.arange(sides) + phase)/sides
    r = np.broadcast_to(np.asarray(radius, float), (len(path),))[:, None, None]
    return (path[:, None] + side[:, None]*r*np.cos(phi)[:, None]
            + normal[:, None]*r*squash*np.sin(phi)[:, None])


def spline(points, n, *, samples, scale=1.):
    """先按各轴量纲做向心参数化，再沿样条弦长等距取样。"""
    p = np.asarray(points, float)*scale
    t = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)**.5)]
    end = "periodic" if np.allclose(p[0], p[-1]) else "natural"
    q = CubicSpline(t, p, bc_type=end)(np.linspace(0, float(t[-1]), samples))
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    at = np.linspace(0, float(d[-1]), n)
    return np.stack([np.interp(at, d, x) for x in q.T], 1)/scale


def outlined_panel(edge, bottom, side, u, v):
    """由左右边、顶边与独立底边作跨界插值；扣除双计入的四角双线性项。"""
    u, v = np.meshgrid(u, v)
    l, r = edge(v*side), edge(1 - v*side)
    b, t = bottom(u), edge(side + (1 - 2*side)*u)
    p, q, s, w = edge(np.array([0., 1., side, 1. - side]))
    u, v = u[..., None], v[..., None]
    return (l*(1 - u) + r*u + b*(1 - v) + t*v
            - (p*((1 - u)*(1 - v)) + q*(u*(1 - v)) + s*((1 - u)*v) + w*(u*v)))


def swags(angle, z, allowance, ridges, *, phase, focus, sharpen=0., core=1.):
    """偏斜的局部褶峰/褶谷。带独立的峰位、方位、收束幂和双侧宽度。"""
    for centre, amp, tilt, turn, azimuth, power, w0, *other in ridges:
        dz = z - (centre + tilt*np.cos(angle - turn - phase))
        width = np.where(dz < 0., w0, other[0]) if other else w0
        profile = np.exp(-(dz / width)**2)
        if sharpen:
            profile = (1. - sharpen)*profile + sharpen*np.exp(-(dz / (core*width))**2)
        strength = (.5 + .5*np.cos(angle - azimuth - focus))**power
        allowance = allowance + amp*strength*profile
    return allowance


def folded_tube(angle, hem, top, *, axis, side, wall, trim, length, border, turn, roll, inner):
    """连续放样内折、外筒、罗口、卷边与回落内衬；每段独立布站，仍用同一周向接缝。"""
    def ring(z, radius, offset=0.):
        cx, cy = axis(z)
        return np.stack((side*(cx + radius*np.cos(angle)), cy + radius*np.sin(angle), z + offset), -1)

    body_top, rows = length
    z = hem + (body_top - hem)*(np.arange(rows)[:, None] / (rows - 1))
    radius = wall(angle, z)
    reverse = ring(hem + turn[0], radius[0] - turn[1])
    start, count = border
    cuff = start + (top - start)*(np.arange(count)[:, None] / (count - 1))
    outside = trim(angle, cuff)
    inside, depth, levels, gain = inner
    lip = outside[-1] + (inside(top) - outside[-1])*roll[0]
    end = top - roll[2]
    t = np.asarray(levels, float)[:, None]
    back = end + (depth - end)*t
    return np.concatenate((reverse[None], ring(z, radius), ring(cuff, outside),
                           ring(top, lip, roll[1])[None], ring(back, inside(back) + gain*t)))


def scalloped(profile, count, rows, repeats, *, top, valley, depth, tooth, scallops, teeth, power, ease, wave):
    """齿边裁片：大弧、小齿及内外放量相互独立，按实际支撑环取点。"""
    a = np.linspace(-np.pi, np.pi, count, endpoint=False)
    s = np.linspace(0., 1., rows)[:, None]
    u = np.arange(count, dtype=float)/count*repeats*scallops
    scallop = (.5 - .5*np.cos(2*np.pi*(u % 1.)))**power
    fringe = 1. - np.abs(2.*((u*teeth) % 1.) - 1.)
    low = valley - depth*scallop - tooth*fringe
    z = low + (top - low)*s
    amp, freq, drift, phase, falloff = wave
    gap = ease[0] + (ease[1] - ease[0])*(1. - s) + amp*np.sin(freq*a + drift*s + phase)*(1. - s)**falloff
    return profile(a, z, gap), a


def support(layers, axis, azimuth, half, lo, hi):
    """沿挂件方向在指定高度、角域内取各实面支承距离，空区不伪造支承点。"""
    span = -np.inf
    for grid, angles in layers:
        x = angles - azimuth
        columns = np.abs(np.arctan2(np.sin(x), np.cos(x))) <= half
        points = grid[:, columns].reshape(-1, 3)
        points = points[(points[:, 2] >= lo) & (points[:, 2] <= hi)]
        if len(points):
            span = max(span, float((points @ axis).max()))
    return span


@dataclass(frozen=True)
class Crown:
    """纵向端盖：用切向连续的 Hermite 弧接入首个完整截面。"""
    fractions: tuple[float, ...]
    join: float
    axis: int
    direction: int
    follow: int
    clearance: float
    tangent: float
    uv: tuple[float, float]

    def round_end(self, r, points, base, bent):
        n = len(self.fractions)
        first, second = points[n:n + 2]
        centre = first.mean(0)
        axis = self.axis
        r0, r1 = (np.linalg.norm(p - p.mean(0), axis=1).mean() for p in (first, second))
        rise = (second[:, axis].mean() - centre[axis]) / (r1 - r0) * r0 / 2
        for i, t in enumerate(self.fractions):
            points[i] = centre + (first - centre)*t
            points[i, :, axis] -= rise*(1 - t*t)
            base[i] = bent[i] = points[i]
        m = int((r.max(1) < self.join).sum())
        if not n <= m < len(points) - 1:
            raise ValueError("端盖必须在完整的相邻截面之间接续")
        section = [i for i in range(3) if i != axis]
        radial = (points - points.mean(1, keepdims=True))[:, :, section]
        radii = np.linalg.norm(radial, axis=2).mean(1)
        pole = first.mean(0)
        pole[self.follow] = points[m, :, self.follow].mean()
        pole[axis] = self.direction * (np.max(self.direction * first[:, axis]) + self.clearance)
        f = (radii[:m] / radii[m])[:, None, None]
        far = (points[m + 1] - points[m]) / (radii[m + 1] - radii[m]) * radii[m]
        near = (points[m] - pole) * self.tangent
        near[:, axis] = 0.
        cap = ((2*f**3 - 3*f**2 + 1)*pole + (f**3 - 2*f**2 + f)*near
               + (3*f**2 - 2*f**3)*points[m] + (f**3 - f**2)*far)
        delta = cap - points[:m]
        base[:m] += delta
        bent[:m] += delta
        points[:m] = cap

    def close(self, points, count):
        p = points[:count]
        end = p.mean(0)
        end[self.axis] = self.direction*np.max(self.direction*p[:, self.axis])
        tip = [(i, (i + 1) % count, len(points)) for i in range(count)]
        if self.direction * np.cross(p[1] - p[0], end - p[0])[self.axis] < 0:
            tip = [f[::-1] for f in tip]
        return end, tip, np.broadcast_to(self.uv, (3*count, 2))


def raised_panel(surface, r, c, h, *, flex, chart, seam, period, holes=(), crown=None):
    """同一次曲面采样生成起伏面、承重底面、弯折面。闭端和开片使用同一套角点拓扑。"""
    if crown is not None:
        n = len(crown.fractions)
        r, c, h = (np.concatenate([x[:1]]*n + [x]) for x in (r, c, h))
    rows, cols = r.shape
    base, normal = surface.frame(r, c)
    p = base + normal*h[..., None]
    bent = base + normal*(h + flex(r, c))[..., None]
    ij = quads(rows, cols, wrap=crown is not None, drop=holes)
    i, j = ij
    angle = c[i, j % cols] + period*(j // cols)
    angle += np.where(angle.mean(1) < seam, period, 0.)[:, None]
    uv = chart(r[i, j % cols], (angle - seam)/period)
    faces = corners(ij, rows, cols)
    x, y = rows // 2, cols // 3
    if np.cross(p[x, y + 1] - p[x, y], p[x + 1, y] - p[x, y]) @ normal[x, y] < 0:
        faces, uv = [f[::-1] for f in faces], uv[:, ::-1]
    if crown is not None:
        crown.round_end(r, p, base, bent)
    p, base, bent = (x.reshape(-1, 3) for x in (p, base, bent))
    uv = uv.reshape(-1, 2)
    if crown is not None:
        pole, cap, patch = crown.close(p, cols)
        p, base, bent = (np.vstack((grid, pole)) for grid in (p, base, bent))
        faces.extend(cap)
        uv = np.concatenate((uv, patch))
    return p, faces, uv, base, bent


def pierced_rows(start, end, holes, half, pitch, metric):
    """依据局部站距逐段布环；孔两侧保留实际半径，不以固定环数代替。"""
    rows, omitted = [start], []

    def reach(stop):
        a = rows[-1]
        intervals = max(1, round((stop - a)*metric((stop + a) / 2)/pitch))
        rows.extend(np.linspace(a, stop, intervals + 1)[1:].tolist())

    for centre in holes:
        offset = half / metric(centre)
        reach(centre - offset)
        omitted.append(len(rows) - 1)
        rows.append(centre + offset)
    reach(end)
    return rows, omitted


def crossed_lacing(surface, course, a, b, t, *, guide, clearance, derivative, lift_curve, width_curve,
                   transition, seat, gauge):
    """跨孔绳按两端实距收细并升降，离开同一个孔的两股沿纵向错位。"""
    def shift(r):
        left = surface(r - derivative, guide)
        right = surface(r + derivative, guide)
        return clearance*np.sign(b - a)*(2*derivative) / np.linalg.norm(right - left)

    start, finish = a + shift(a), b - shift(b)
    rows = start + (finish - start)*t
    path = surface(rows, course)
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    d = np.minimum(lengths, lengths[-1] - lengths)
    h = np.interp(d, *lift_curve)
    lift = h + (seat - h)*transition(d, lengths[-1]/2)
    return rows, lift, gauge*np.interp(d, *width_curve), d
