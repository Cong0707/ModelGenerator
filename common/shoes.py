"""从真实腿截面接续脚型、鞋底、鞋面与弧长绗缝。绑定前由 shoelast_v8.fit 终调一次。"""
from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    from collections.abc import Callable, Sequence
    from dataclasses import dataclass
    from math import pi
    from typing import Final, final

    from common import toon, upper_surface as surface
    from common.upper_surface import unit as _unit
    from common.rig import Ctx, Faces, Weights, frames, sweep
    from common.design import section
    from common.bl import mesh, read, tree
    from common.kinds import F64, Ints

    import bpy
    import numpy as np

    # All closed lofts run bottom-to-top, with angle zero towards -Y.
    _DRAFT = section("shoes")
    _NAMES = _DRAFT["names"]
    _LINES = _DRAFT["lines"]
    _COLS: Final[int] = 192
    _TAU: Final[float] = 2.*pi


    def _ss(a: float, b: float, x: F64) -> F64:
        t = np.clip((x - a)/(b - a), 0., 1.)
        return t*t*(3. - 2.*t)


    def _xyz(x: F64, y: F64, z: float | F64) -> F64:
        return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


    class Fittings:
        """收集同一安装位的裁片。表面变换先于建网，不按名称找回或改写场景对象。"""
        def __init__(self):
            self._cuts = []

        def mesh(self, name, v, fs, mats, weights, uv=None, **style):
            # 以静息笼精度量净距；模型中的面次序、UV、材质和骨权仍逐件交给原始出网口。
            positions = np.asarray(v, np.float32).astype(float)
            self._cuts.append((positions, dict(name=name, fs=fs, mats=mats, weights=weights, uv=uv, **style)))

        def place(self, ctx: Ctx, shape: Callable[[F64], None]) -> None:
            points = np.concatenate([p for p, _ in self._cuts])
            shape(points)
            if not np.isfinite(points).all():
                raise ValueError("贴合后存在无效的饰件坐标")
            offset = 0
            for original, params in self._cuts:
                end = offset + len(original)
                ctx.mesh(v=points[offset:end], **params)
                offset = end
            self._cuts.clear()

        def seat(self, ctx: Ctx, axis: F64, surface: Callable, gap: float) -> None:
            """同一组只平移一次，链环互锁、宝石和镶座之间的距离不变。"""
            def align(points):
                z = points[:, 2]
                limit = surface(z.min(), z.max())
                if not np.isfinite(limit):
                    raise ValueError("装饰件的安装区没有支撑面")
                points += axis * (limit + gap - (points @ axis).min())
            self.place(ctx, align)


    def ring(ctx, name, centre, axes, radii, wire, bind, mats, *, count, sides, line, ink,
             contour=None, facets=None):
        """金属圈、扣与链环按环向和线径展开；多材质按截面朝向分配。"""
        verts, faces, ij, phase = surface.rolled_loop(centre, *axes, radii, (wire, wire), count, sides,
                                                    contour=contour)
        along, around = ij
        uv = np.stack((along / (len(verts) // sides), around / sides), axis=-1).reshape(-1, 2)
        ids = np.zeros(len(faces), int)
        if facets is not None:
            facing = np.sin(phase[around[:, :2] % sides].mean(axis=1))
            ids = np.where(facing > facets[0], 1, np.where(facing < facets[1], 2, 0))
        ctx.mesh(name, verts, faces, list(mats), bind, uv=uv, mat_idx=ids, outline=ink, fine=0,
                 crease=0., smooth=True, normals="auto", line=line)


    def cushion(ctx, name, centre, up, axis, radii, mat, bind, *, nv, nu, ink, line, cutoff):
        """沿安装轴扫掠有截平两端的软垫或铆头。"""
        rx, ry, rz = radii
        s = np.cos(np.linspace(cutoff, pi - cutoff, nv))
        path = centre + _unit(np.asarray(axis, float))*(rz*s[:, None])
        size = np.sqrt(np.maximum(0., 1. - s*s))
        t = np.linspace(0., _TAU, nu, endpoint=False)
        section = list(zip(np.cos(t), np.sin(t)))
        v, fs, uv, _ = sweep(path, section, rx*size, ry*size, up=tuple(_unit(np.asarray(up, float))), cap=True)
        ctx.mesh(name, v, fs, mat, bind, uv=uv, outline=ink, fine=1, crease=0., smooth=True, normals="auto", line=line)


    def _blend(heights: F64, side: str) -> Weights:
        """骨权取未起褶的纸样高度，不能改读堆叠或回折以后的外露面。"""
        shin = _ss(*_DRAFT["blend"], heights.ravel())
        return [(bone+"."+side, np.flatnonzero(w), w[w > 0.]) for bone, w in (("shin", shin), ("foot", 1.-shin))
                if np.any(w > 0.)]


    def _dense_row(contour: F64, angles: F64) -> F64:
        """Resample one measured ring at 360 uniformly spaced polar angles."""
        a = np.linspace(0., _TAU, 361)
        u = np.r_[angles - _TAU, angles, angles + _TAU]
        return np.stack([np.interp(a, u, np.r_[contour[:, k], contour[:, k], contour[:, k]]) for k in range(2)], axis=1)


    @final
    @dataclass(frozen=True, slots=True)
    class _Skin:
        height: F64
        centre: F64
        radius: F64
        join: F64
        contour: F64
        angles: F64
        dense: F64

        def profile_ring(self, a: F64, z: float | F64, ease: float | F64) -> F64:
            """Interpolate the measured leg section at arbitrary angle and height."""
            aa, zz, ee = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float), np.asarray(ease, float))
            shape = aa.shape
            aa, zz, ee = aa.reshape(-1), zz.reshape(-1), ee.reshape(-1)
            hi = np.searchsorted(self.height, zz, side="right").clip(1, len(self.height)-1)
            lo = hi - 1
            f = np.clip((zz - self.height[lo])/(self.height[hi] - self.height[lo] + 1.e-12), 0., 1.)
            j = (aa % _TAU)/_TAU*360.
            j0 = np.floor(j).astype(int) % 360
            jf = (j - np.floor(j))[:, None]
            ring0 = self.dense[lo, j0]*(1. - jf) + self.dense[lo, j0 + 1]*jf
            ring1 = self.dense[hi, j0]*(1. - jf) + self.dense[hi, j0 + 1]*jf
            xy = ring0*(1. - f[:, None]) + ring1*f[:, None]
            centre = self.centre[lo]*(1. - f[:, None]) + self.centre[hi]*f[:, None]
            delta = xy - centre
            xy = xy + ee[:, None]*delta/(np.linalg.norm(delta, axis=1, keepdims=True) + 1.e-12)
            return np.column_stack((xy, zz)).reshape(shape + (3,))


    def _sections(ctx: Ctx, side: str) -> _Skin:
        """Use the actual rest leg, not a second guessed calf/thigh centreline."""
        leg = mesh(next(o for o in ctx.objs if o.name == _NAMES["leg"] + side))
        xyz = np.empty(3*len(leg.vertices), np.float32)
        read(leg.vertices, "co", xyz)
        p = xyz.reshape(-1, 3).astype(float)
        z, idx, count = np.unique(p[:, 2], return_inverse=True, return_counts=True)
        valid = (count >= 8) & (z >= _DRAFT["calf_start"] - 1.e-6)
        if not np.any(valid):
            raise ValueError(f"Unexpected {leg.name} boot interface")
        z = z[valid]
        count_valid = count[valid]
        m = int(count_valid[0])
        if np.any(count_valid != m) or m % 2:
            raise ValueError(f"Unexpected {leg.name} ring sampling at {z[0]:.3f} m")
        # idx still addresses the unfiltered heights, including non-ring cap vertices.
        lo, hi = np.full((len(valid), 2), np.inf), np.full((len(valid), 2), -np.inf)
        np.minimum.at(lo, idx, p[:, :2])
        np.maximum.at(hi, idx, p[:, :2])
        centre = (hi[valid] + lo[valid])*.5
        radius = (hi[valid] - lo[valid])*.5
        contours: list[F64] = []
        angles: list[F64] = []
        for zz in z:
            ring = p[p[:, 2] == zz]
            c = (ring[:, :2].min(axis=0) + ring[:, :2].max(axis=0))*.5
            ang = np.arctan2(ring[:, 0] - c[0], c[1] - ring[:, 1])
            order = np.argsort(ang)
            order = np.roll(order, -int(np.argmin(np.abs(ang[order]))))
            ordered = np.unwrap(ang[order])
            ordered -= ordered[0]
            contours.append(ring[order, :2])
            angles.append(ordered)
        contour = np.asarray(contours)
        angle = np.asarray(angles)
        dense = np.asarray([_dense_row(contour[i], angle[i]) for i in range(len(z))])
        z0 = float(z[0])
        if abs(z0 - _DRAFT["calf_start"]) > 1.e-6:
            raise ValueError(f"Unexpected {leg.name} boot interface at {z0:.3f} m")
        join = np.column_stack((contour[0], np.full(m, z0)))
        ankle = next(b.head for b in ctx.bones if b.name == "foot."+side)
        a_bone = np.asarray(ankle[:2], float)
        xy = np.vstack((a_bone, .64*a_bone + .36*centre[0], .21*a_bone + .79*centre[0], centre[0]))
        r = np.asarray(_DRAFT["ankle_radii"], float)
        heights = np.r_[ankle[2], _DRAFT["ankle_z"], z]
        if r.shape != xy.shape or len(heights) != len(z) + len(xy) or np.any(np.diff(heights) <= 0.):
            raise ValueError(f"Invalid ankle profile or leg heights for {leg.name}")
        profile_a = np.arange(m, dtype=float)*(_TAU/m)
        extra_contour = np.stack(tuple(
            np.column_stack((cxy[0] + rr[0]*np.sin(profile_a), cxy[1] - rr[1]*np.cos(profile_a)))
            for cxy, rr in zip(xy, r, strict=True)))
        extra_angle = np.broadcast_to(profile_a, (4, m))
        dense_a = np.linspace(0., _TAU, 361)
        extra_dense = np.stack(tuple(
            np.column_stack((cxy[0] + rr[0]*np.sin(dense_a), cxy[1] - rr[1]*np.cos(dense_a)))
            for cxy, rr in zip(xy, r, strict=True)))
        return _Skin(heights, np.vstack((xy, centre)), np.vstack((r, radius)), join,
                     np.concatenate((extra_contour, contour), axis=0),
                     np.concatenate((extra_angle, angle), axis=0),
                     np.concatenate((extra_dense, dense), axis=0))


    type RowInt = Sequence[int] | Ints | F64


    def _band(ctx: Ctx | Fittings, name: str, rows: F64, mats: Sequence[bpy.types.Material], dye: RowInt,
              bind: str | Weights, *, us: F64 | None = None, vs: F64 | None = None, wrap: bool = True,
              floor: bool = False, pad_uv_fn: Callable[[F64], F64] | None = None, pad_mat: int = 0,
              ink: float = .0012, fine: int = 1, line: str = "line", normals: str = "keep",
              crease: float = 0., smooth: bool = True, sharp: float | None = None, uv_vertex: F64 | None = None,
              pad_fan: F64 | None = None) -> bpy.types.Object | None:
        """Loft an open grid of rings; columns wrap around the limb unless wrap=False."""
        rows = np.asarray(rows, float)
        height, cols = int(rows.shape[0]), int(rows.shape[1])
        fc = cols if wrap else cols - 1
        lattice = surface.quads(height, cols, wrap=wrap)
        faces = surface.corners(lattice, height, cols)
        d = np.asarray(dye, dtype=int)
        if d.ndim == 1:
            if len(d) == height - 1:
                ids = np.broadcast_to(d[:, None], (height - 1, fc)).reshape(-1)
            else:
                ids = np.broadcast_to(d[None, :], (height - 1, fc)).reshape(-1)
        elif d.shape == (height - 1, 1):
            ids = np.broadcast_to(d, (height - 1, fc)).reshape(-1)
        else:
            ids = d[:, :fc].reshape(-1)
        mat_ids: list[int] = ids.astype(int).tolist()
        if uv_vertex is None:
            if us is None:
                us = np.linspace(0., 1., cols + 1) if wrap else np.linspace(0., 1., cols)
            if vs is None:
                vs = np.linspace(0., 1., height)
            corners = surface.uv_grid(lattice, us, vs)
        else:
            corners = np.asarray(uv_vertex, float)
        verts = rows.reshape(-1, 3)
        if floor and pad_fan is not None:
            # A single fan closes the sole.  With a flat plateau this gives a broad
            # ground-support patch after subdivision instead of a centre keel.
            ci = len(verts)
            verts = np.vstack((verts, np.asarray(pad_fan, float).reshape(1, 3)))
            pad = [(j, (j + 1) % cols, ci) for j in range(cols)]
            for fc_ in pad:
                faces.append(fc_)
                mat_ids.append(pad_mat)
            if pad_uv_fn is None:
                corners = np.vstack((corners, np.zeros((len(pad)*3, 2))))
            else:
                corners = np.vstack((corners, np.vstack([pad_uv_fn(verts[list(fc_)]) for fc_ in pad])))
        elif floor:
            pad = [(0, cols - 1, 1)]
            pad.extend((j, cols - j, cols - j - 1, j + 1) for j in range(1, cols//2 - 1))
            pad.append((cols//2 - 1, cols//2 + 1, cols//2))
            for fc_ in pad:
                faces.append(fc_)
                mat_ids.append(pad_mat)
            if pad_uv_fn is None:
                corners = np.vstack((corners, np.zeros((sum(len(fc_) for fc_ in pad), 2))))
            else:
                corners = np.vstack((corners, np.vstack([pad_uv_fn(rows[0, list(fc_)]) for fc_ in pad])))
        return ctx.mesh(name=name, v=verts, fs=faces, mats=list(mats), weights=bind, uv=corners,
                        mat_idx=mat_ids, fine=fine, crease=crease, normals=normals, outline=ink, line=line,
                        smooth=smooth, sharp=sharp)


    def _pipe(ctx: Ctx | Fittings, name: str, path: F64, radius: float, mats: Sequence[bpy.types.Material], bind: str,
              *, closed: bool = False, sides: int = 8, up: tuple[float, float, float] = (0., 0., 1.),
              ink: float = .00035, fine: int = 0, line: str = "line") -> None:
        """Round cord along an arbitrary polyline."""
        ps = np.asarray(path, float)
        _ts, bn, nn = frames(ps, up=up)
        rings = surface.cord(ps, nn, bn, radius, 1., sides)
        if closed:
            rings = np.vstack((rings, rings[:1]))
        n = len(rings)
        _band(ctx, name, rings, mats, np.zeros((n - 1, 1), int), bind, wrap=True,
              us=np.linspace(0., 1., sides + 1), vs=np.linspace(0., 1., n), ink=ink, fine=fine,
              normals="auto", crease=0., smooth=True, line=line)


    def _stitches(ctx: Ctx | Fittings, name: str, centres: F64, tangents: F64, normals: F64, length: float, radius: float,
                  mat: bpy.types.Material, bind: str) -> None:
        """Raised topstitch dashes. Every dash is its own closed island."""
        c, t, n = (np.asarray(v, float) for v in (centres, tangents, normals))
        t = _unit(t)
        n = _unit(n - t*np.sum(n*t, axis=1, keepdims=True))
        b = np.cross(n, t)
        prof = ((-.5, .38), (-.30, 1.), (.30, 1.), (.5, .38))
        k = 6
        verts = np.empty((len(c), 4, k, 3))
        for i, (sf, rf) in enumerate(prof):
            cc = c + t*(length*sf)
            for j in range(k):
                ang = _TAU*j/k
                verts[:, i, j] = cc + radius*rf*(b*np.cos(ang) + n*np.sin(ang))
        faces: Faces = []
        for i in range(len(c)):
            off = i*4*k
            for r in range(3):
                for j in range(k):
                    j2 = (j + 1) % k
                    faces.append((off + r*k + j, off + r*k + j2, off + (r + 1)*k + j2, off + (r + 1)*k + j))
            faces.append(tuple(off + j for j in range(k)))
            faces.append(tuple(off + 3*k + j for j in range(k)))
        _ = ctx.mesh(name=name, v=verts.reshape(-1, 3), fs=faces, mats=mat, weights=bind, outline=0., fine=0,
                     crease=0., smooth=True, normals="auto", line=_LINES["thread"])


    @dataclass(frozen=True, slots=True)
    class Palette:
        upper: bpy.types.Material
        platform: bpy.types.Material
        welt: bpy.types.Material
        sole: bpy.types.Material
        piping: bpy.types.Material
        stitch: bpy.types.Material


    def _sidewall(materials: dict) -> bpy.types.Material:
        """Periodic leather colour bands and narrow glints, mapped to the sole UVs."""
        mat = toon.toon(**materials["platform"])
        nt = tree(mat)
        dye = nt.nodes["TOON"]
        if not dye.inputs["Base"].is_linked:
            b = toon.Builder(nt)
            uv = b.sep(b.n("ShaderNodeUVMap", uv_map="UV").outputs[0])
            wave = b.math("MULTIPLY_ADD", uv[0], 7.*pi, b.math("MULTIPLY", uv[1], .38))
            glint = b.math("SINE", b.math("MULTIPLY_ADD", uv[0], 26.*pi, .45))
            tint = b.math("MULTIPLY_ADD", b.math("SINE", wave), .40, b.math("MULTIPLY_ADD", glint, .10, .50))
            ramp = toon.color_ramp(nt, tint, materials["wall_ramp"])
            b.link(ramp, dye.inputs["Base"])
            b.link(b.mix(1., ramp, materials["wall_tint"], "MULTIPLY"), dye.inputs["Shade"])
        return mat


    def palette() -> Palette:
        mats = _DRAFT["materials"]
        pipe = mats["piping"]
        return Palette(
            upper=toon.toon(**mats["upper"]), platform=_sidewall(mats),
            welt=toon.toon(**mats["welt"]), sole=toon.toon(**mats["sole"]),
            piping=toon.toon(**pipe) if "base" in pipe else toon.gold(**pipe),
            stitch=toon.toon(**mats["stitch"]),
        )


    def _last(a: F64, sd: float, z: float | F64, front: float, back: float, toe: float, heel: float, waist: float,
              *, py: float = .92, px: float = .88) -> F64:
        """A rounded toe box, waisted arch and narrow heel around one foot centre."""
        s, c = np.sin(a), np.cos(a)
        reach = surface.signed(c, py)
        y = .5*(front + back) + .5*(front - back)*reach
        axis, shift, heel_y, toe_y = _DRAFT["axis"]
        centre = sd*(axis + shift*_ss(heel_y, toe_y, y))
        width = heel + (toe - heel)*_ss(-.44, .30, reach)
        arch = np.exp(-((reach + .29)/.26)**2)
        width = width - waist*arch*(1. - .32*sd*s)
        return _xyz(centre + width*surface.signed(s, px), y, z)


    def _edge(a: F64) -> F64:
        c = np.cos(a)
        height, rise, spring = _DRAFT["edge"]
        return height + rise*_ss(.18, -.72, c) + spring*_ss(.82, 1., c)


    def _floor(a: F64) -> F64:
        return np.full_like(a, _DRAFT["sole_lift"])


    def _platform(ctx: Ctx, m: Palette, a: F64, side: str, sd: float) -> F64:
        cols = len(a)
        edge, floor = _edge(a), _floor(a)
        base = _last(a, sd, edge, *_DRAFT["upper_rings"][0][2:])
        cx, cy = _DRAFT["sole_centre"]
        centre = np.array([sd*cx, cy])
        ux, uy = _DRAFT["sole_uv_half"]
        ts = np.array([0., .055, .15, .28, .45, .63, .80, .92, .98, 1.])
        sc = np.array([.952, .971, .988, 1.000, 1.005, 1.004, 1.000, 1.002, 1.008, 1.010])
        rows = np.empty((len(ts), cols, 3))
        for i, (t, k) in enumerate(zip(ts, sc, strict=True)):
            rows[i, :, :2] = centre + k*(base[:, :2] - centre)
            rows[i, :, 2] = floor + (edge - floor)*t

        def pad_uv(pts: F64) -> F64:
            u = .5 + (pts[:, 0] - centre[0])/(2.*ux)*.94
            v = .5 + (pts[:, 1] - centre[1])/(2.*uy)*.92
            return np.column_stack((np.clip(u, 0., 1.), np.clip(v, 0., 1.)*.085))

        _band(ctx, _NAMES["sole"] + side, rows, [m.sole, m.platform, m.welt],
              np.array([0, 0, 1, 1, 1, 1, 1, 2, 2], int), "foot." + side, us=np.linspace(0., 1., cols + 1),
              vs=ts, floor=True, pad_uv_fn=pad_uv, pad_mat=0, ink=.0015, fine=1, line=_LINES["sole"],
              pad_fan=(centre[0], centre[1], _DRAFT["sole_lift"]))
        return rows[-1]


    def _radial_hits(src: F64, origin: F64, dst: F64, dst_z: F64) -> tuple[F64, F64]:
        """For each source point, intersect the ray from origin with a closed 2D loop.

        Both loops are given counter-clockwise; returns the hit XY and the linearly
        interpolated loop height.  Used to nest the throat rings without twisting.
        """
        d = np.asarray(src, float) - origin
        dst = np.asarray(dst, float)
        m = len(d)
        best = np.full(m, np.inf)
        seg = np.zeros(m, int)
        uu = np.zeros(m)
        for j in range(len(dst)):
            a = dst[j] - origin
            e = dst[(j + 1) % len(dst)] - dst[j]
            den = d[:, 0]*e[1] - d[:, 1]*e[0]
            num_t = a[0]*e[1] - a[1]*e[0]
            num_u = a[0]*d[:, 1] - a[1]*d[:, 0]
            ok = np.abs(den) > 1.e-14
            t = np.where(ok, num_t/np.where(ok, den, 1.), -1.)
            u = np.where(ok, num_u/np.where(ok, den, 1.), -1.)
            valid = ok & (t > 0.) & (u >= 0.) & (u < 1.) & (t < best)
            best = np.where(valid, t, best)
            seg = np.where(valid, j, seg)
            uu = np.where(valid, u, uu)
        if not np.isfinite(best).all():
            raise ValueError("The throat must be radially visible from the instep focus")
        hit = np.asarray(origin, float) + d*best[:, None]
        z = dst_z[seg]*(1. - uu) + dst_z[(seg + 1) % len(dst)]*uu
        return hit, z


    def _upper(ctx: Ctx, m: Palette, skin: _Skin, a: F64, side: str, sd: float) -> F64:
        c = np.cos(a)
        high = _ss(.86, -.40, c)
        edge = _edge(a)
        specs = _DRAFT["upper_rings"]
        if len(specs) != 11:
            raise ValueError("Eleven upper sections are required before the throat transition")
        rows = [_last(a, sd, edge + dz + amp*high, f, b, t, h, w) for dz, amp, f, b, t, h, w in specs]
        height, rise, lift, ease = _DRAFT["rim"]
        zc = height + rise*high + lift*np.maximum(c, 0.)**2
        rim = skin.profile_ring(a, zc, ease)
        # Morph the forefoot ring into the measured ankle opening along rays from a
        # common throat centre.  A plain angle-matched blend folds over itself at the
        # rear quarter because the ankle ring is centred behind the foot last; radial
        # projection keeps every intermediate ring nested and fold-free.
        fx, fy = _DRAFT["throat_focus"]
        focus = np.array([sd*fx, fy])
        hit_xy, hit_z = _radial_hits(rows[10][:, :2], focus, rim[:, :2], rim[:, 2])
        for tt in np.linspace(0., 1., 12)[1:]:
            xy = rows[10][:, :2]*(1. - tt) + hit_xy*tt
            z = rows[10][:, 2]*(1. - tt) + hit_z*tt
            rows.append(np.column_stack((xy, z)))
        if collar := _DRAFT.get("collar"):
            # Return the exposed leather edge into the throat along the same rays.
            radius, depth = collar
            radial = _unit(hit_xy - focus)
            for angle in np.linspace(0., pi, 7)[1:]:
                xy = hit_xy - radial * (radius * (1. - np.cos(angle)))
                rows.append(np.column_stack((xy, hit_z + radius*np.sin(angle))))
            rows.append(np.column_stack((hit_xy - 2.*radius*radial, hit_z - depth)))
        up = np.asarray(rows)
        front, back = specs[0][2:4]
        xl = sd*(up[:, :, 0] - sd*_DRAFT["sole_centre"][0])
        u = np.clip(.5 + xl/(2.*_DRAFT["upper_uv_half"]), 0., 1.)
        v = np.clip((up[:, :, 1] - front)/(back - front), 0., 1.)
        uv = np.stack((u, v), axis=-1).reshape(-1, 2)
        _band(ctx, _NAMES["vamp"] + side, up, [m.upper], np.zeros((len(up) - 1, 1), int), "foot." + side,
              uv_vertex=uv, ink=.0014, fine=1, normals="keep", line=_LINES["vamp"])
        return up


    def _dashes(path: F64, pitch: float, *, skip: float = .004) -> tuple[F64, F64]:
        """Sample stitch centres and unit tangents by true arc length, never by vertex index."""
        length = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cum = np.r_[0., np.cumsum(length)]
        total = float(cum[-1])
        count = int((total - 2.*skip)//pitch) + 1
        if count <= 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        first = .5*(total - (count - 1)*pitch)
        centres: list[F64] = []
        tang: list[F64] = []
        for k in range(count):
            s = first + k*pitch
            i = int(np.clip(np.searchsorted(cum, s), 1, len(path) - 2))
            f = float((s - cum[i - 1])/(cum[i] - cum[i - 1] + 1.e-12))
            centres.append(path[i - 1]*(1. - f) + path[i]*f)
            tang.append(_unit(path[i + 1] - path[i - 1]))
        return np.asarray(centres), np.asarray(tang)


    def stitching(ctx, name, path, normals, mat, bind, *, pitch, skip, length, radius, lift=0.):
        """按实长落针，取相邻采样的表面方向；先沿面布线或落针后起绣均可。"""
        points, tangents = _dashes(path, pitch, skip=skip)
        if not len(points):
            return
        nearest = [int(np.argmin(np.sum((path - p)**2, axis=1))) for p in points]
        ns = normals[nearest]
        _stitches(ctx, name, points + ns*lift, tangents, ns, length, radius, mat, bind)


    def _upper_details(ctx: Ctx, m: Palette, draft: Shoe) -> None:
        skin, side = draft.surface, draft.side
        cc = draft.columns(np.linspace(-1.56, 1.56, 98))
        p, n = skin.frame(5., cc)
        lift, radius = _DRAFT["toe_pipe"]
        _pipe(ctx, _NAMES["pipe"] + side, p + n*lift, radius, [m.piping], "foot." + side,
              ink=.00034, line=_LINES["pipe"])
        pp, nn = skin.frame(6.45, draft.columns(np.linspace(-1.42, 1.42, 260)))
        pitch, length, thread, relief = _DRAFT["toe_thread"]
        stitching(ctx, _NAMES["thread"] + side, pp + nn*(thread + relief), nn, m.stitch, "foot." + side,
                  pitch=pitch, skip=.003, length=length, radius=thread)


    def _stocking(ctx: Ctx, skin: _Skin, a: F64, side: str, spec: dict) -> None:
        """薄针织袜：贴合实测截面，罗口渐入，翻边收回内层。"""
        hem, top, cuff = spec["hem"], spec["top"], spec["cuff"]
        ease, roll = spec["ease"], spec["roll"]
        if not (skin.height[0] <= hem < top - cuff < top <= skin.height[-1] and ease > roll > 0.):
            raise ValueError("Stocking outside measured profile")
        rib = spec["rib_depth"]*np.cos(spec["rib_count"]*a)
        # Keep control rows at measured section heights, especially the calf joint.
        anchors = skin.height[(skin.height > hem) & (skin.height < top - cuff)]
        levels = [hem]
        for z in (*anchors, top - cuff):
            steps = max(1, round((z - levels[-1]) / ((top - cuff - hem)/29.)))
            levels.extend(np.linspace(levels[-1], z, steps + 1)[1:])
        rows = [skin.profile_ring(a, z, ease) for z in levels]
        for t in np.linspace(0., 1., 12)[1:]:
            ribs = rib * _ss(0., .22, t) * _ss(1., .82, t)
            rows.append(skin.profile_ring(a, top - cuff*(1. - t), ease + roll*_ss(0., .15, t) + ribs))
        for angle in np.linspace(0., pi, 7)[1:]:
            rows.append(skin.profile_ring(a, top + roll*np.sin(angle), ease + roll*np.cos(angle)))
        rows.append(skin.profile_ring(a, top - cuff*.5, ease - roll))
        grid = np.asarray(rows)
        dye = np.zeros(len(grid) - 1, int)
        dye[len(levels)-1:] = 1
        dye[len(levels)+1:len(levels)+3] = 0
        materials = [toon.toon(**spec[k], tones=toon.CLOTH) for k in ("body", "border")]
        _band(ctx, _NAMES["sock"] + side, grid, materials, dye, _blend(grid[..., 2], side),
              ink=.00085, line=_LINES["sock"], fine=1)


    @dataclass(frozen=True, slots=True)
    class Shoe:
        """Per-side surfaces for fittings, still in the same rest space as the leg."""
        side: str
        sign: float
        skin: _Skin
        angles: F64
        upper: F64
        lip: F64
        surface: surface.Surface

        def columns(self, angles):
            return (np.asarray(angles, float) + pi)/_TAU * len(self.angles)


    def build(ctx: Ctx, *, materials: Palette | None = None,
              decorate: Callable[[Shoe], None] | None = None) -> None:
        """Build after the legs and before painting. Fit the last once before skinning."""
        m = materials if materials is not None else palette()
        a = np.linspace(-pi, pi, _COLS, endpoint=False)
        for side, sd in (("L", 1.), ("R", -1.)):
            skin = _sections(ctx, side)
            lip = _platform(ctx, m, a, side, sd)
            upper = _upper(ctx, m, skin, a, side, sd)
            sheet = surface.Surface(lambda r, c, grid=upper: surface.grid_sample(grid, r, c, wrap=True),
                                    len(upper) - 1.001, (.22, .35), reverse=True)
            draft = Shoe(side, sd, skin, a, upper, lip, sheet)
            _upper_details(ctx, m, draft)
            if sock := _DRAFT.get("sock"):
                _stocking(ctx, skin, a, side, sock)
            if decorate is not None:
                decorate(draft)
