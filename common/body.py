"""Bind-space skin, continuous shoulder sweeps and shared garment surfaces (metres)."""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import math

    from common import toon
    from common.design import value
    from common.rig import BASE, Ctx
    from common.top_geo import Torso, sheet_faces, unit

    import numpy as np
    from scipy.interpolate import PchipInterpolator

    _TORSO = Torso()
    _T_SAMPLE = np.linspace(0.0, 1.0, 1201)
    _Z_SAMPLE = _TORSO.point(np.zeros_like(_T_SAMPLE), _T_SAMPLE, bust=False)[:, 2]
    _ORDER = np.argsort(_Z_SAMPLE)
    _Z_SORT = _Z_SAMPLE[_ORDER]
    _T_SORT = _T_SAMPLE[_ORDER]

    _NAMES = value("body", "names")
    _WEIGHTS = value("body", "weights")
    CLOTH_CLEARANCE = value("body", "cloth_clearance")

    # Waist and hip envelope: side radius, centre depth and front/back profiles.
    _ENV_Z = np.array(value("body", "env_z"), float)
    _ENV_SIDE_R = np.array(value("body", "env_side_r"), float)
    _ENV_SIDE_Y = np.array(value("body", "env_side_y"), float)
    _ENV_FRONT_Y = np.array(value("body", "env_front_y"), float)
    _ENV_BACK_Y = np.array(value("body", "env_back_y"), float)
    _ENV_E = 2.0 / value("body", "envelope_power")
    _ENV_SIDE = PchipInterpolator(_ENV_Z, _ENV_SIDE_R)
    _ENV_SIDEY = PchipInterpolator(_ENV_Z, _ENV_SIDE_Y)
    _ENV_FRONT = PchipInterpolator(_ENV_Z, _ENV_FRONT_Y)
    _ENV_BACK = PchipInterpolator(_ENV_Z, _ENV_BACK_Y)
    _BLEND_Z, _JOIN_Z = value("body", "join")
    _TORSO_Z = value("body", "torso_z")

    def _ss(a: float, b: float, x: np.ndarray) -> np.ndarray:
        q = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
        return q * q * (3.0 - 2.0 * q)

    def _t_of_z(z: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(z, float), _Z_SORT, _T_SORT)

    def cloth_offset(extra: float | np.ndarray = 0.0) -> float | np.ndarray:
        """Return the shared outward allowance plus an optional layer delta."""
        return CLOTH_CLEARANCE + np.asarray(extra, float)

    def _join_weight(z: np.ndarray) -> np.ndarray:
        """smootherstep on the hand-off: w=w'=0 at both ends (C1)."""
        q = np.clip((np.asarray(z, float) - _BLEND_Z) / (_JOIN_Z - _BLEND_Z), 0.0, 1.0)
        return q * q * q * (q * (6.0 * q - 15.0) + 10.0)

    def _lower_point(a: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Measured waist/hip envelope in the same 0-front angle frame."""
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        zc = np.clip(z, _ENV_Z[0], _ENV_Z[-1])
        side_r, side_y = _ENV_SIDE(zc), _ENV_SIDEY(zc)
        front_y, back_y = _ENV_FRONT(zc), _ENV_BACK(zc)
        c, s = np.cos(a), np.sin(a)
        x = side_r * np.sign(s) * np.abs(s) ** _ENV_E
        cy = np.abs(c) ** _ENV_E
        y = np.where(c > 0.0, side_y - (side_y - front_y) * cy, side_y + (back_y - side_y) * cy)
        return np.stack((x, y, z), axis=-1)

    def _torso_slice(a: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Upstream Torso sampled by side-ring height and flattened to absolute z."""
        upper = _TORSO.point(a, _t_of_z(z), bust=True)
        upper[..., 2] = z
        return upper

    def _surface_point(a: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Keep world height fixed during the smooth hand-off between lofts."""
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        lower = _lower_point(a, z)
        w = _join_weight(z)
        if not np.any(w > 0.0):
            return lower
        upper = _torso_slice(a, z)
        return lower + w[..., None] * (upper - lower)

    def _surface_normal(a: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Finite-difference normal of the same absolute-height surface used by garments."""
        eps = 0.0015
        side = _surface_point(a + eps, z) - _surface_point(a - eps, z)
        rise = _surface_point(a, z + eps) - _surface_point(a, z - eps)
        return unit(np.cross(side, rise))

    def surface(a: float | np.ndarray, z: float | np.ndarray, offset: float | np.ndarray = 0.0) -> np.ndarray:
        """Angle from front and absolute height, offset along the surface normal."""
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        p = _surface_point(a, z)
        o = np.broadcast_to(np.asarray(offset, float), a.shape)
        if np.any(o != 0.0):
            p = p + _surface_normal(a, z) * o[..., None]
        return p

    def cloth_surface(a: float | np.ndarray, z: float | np.ndarray, extra: float | np.ndarray = 0.0) -> np.ndarray:
        """Surface with the shared CLOTH_CLEARANCE applied outward."""
        return surface(a, z, cloth_offset(extra))

    def weights(points: np.ndarray) -> dict[str, np.ndarray]:
        """Normalized torso weights matching the BASE chest and shoulder bones."""
        p = np.asarray(points, float).reshape(-1, 3)
        x, z = p[:, 0], p[:, 2]
        h = _ss(*_WEIGHTS["hip"], z)
        c = _ss(*_WEIGHTS["chest"], z)
        shoulder = _ss(*_WEIGHTS["shoulder_x"], np.abs(x)) * _ss(*_WEIGHTS["shoulder_z"], z)
        core = h * c
        result = {
            "hips": 1.0 - h,
            "spine": h * (1.0 - c),
            "chest": core * (1.0 - shoulder),
            "shoulder.L": core * shoulder * (x > 0.0),
            "shoulder.R": core * shoulder * (x <= 0.0),
        }
        total = np.maximum(sum(result.values()), 1.0e-9)
        return {name: value / total for name, value in result.items()}

    def _weights_list(p: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
        ws = weights(p)
        return [(name, np.flatnonzero(q > 1.0e-4), q[q > 1.0e-4]) for name, q in ws.items() if np.any(q > 1.0e-4)]

    def _grid_mesh(ctx: Ctx, name: str, points: np.ndarray, mats, *, outline: float = 0.0024, fine: int = 1) -> None:
        nv, nu = points.shape[:2]
        fs, loops = sheet_faces(nv, nu, cu=True)
        uv = np.stack((loops[..., 1] / max(1, nu), loops[..., 0] / max(1, nv - 1)), axis=-1).reshape(-1, 2)
        ctx.mesh(name=name, v=points.reshape(-1, 3), fs=fs, mats=mats, weights=_weights_list(points.reshape(-1, 3)),
                 uv=uv, outline=outline, fine=fine, normals="auto")

    _TORSO_COLS = 192
    _NAVEL = value("body", "navel")

    def _torso(ctx: Ctx, skin) -> None:
        a = np.linspace(-math.pi, math.pi, _TORSO_COLS, endpoint=False)
        z = np.linspace(*_TORSO_Z, 68)
        p = _surface_point(a[None, :], z[:, None])
        _grid_mesh(ctx, _NAMES["torso"], p, skin, outline=0.0025, fine=1)

    def _navel(p: np.ndarray) -> np.ndarray:
        """Press a shallow vertical navel with a soft hooded upper rim into the belly.

        Front is -Y: +Y sinks into the skin, -Y lifts the hood above the slit.
        """
        x, z = p[..., 0], p[..., 2]
        front = p[..., 1] < 0.0
        rise = z - _NAVEL["centre"]
        width, upper, lower = _NAVEL["slit"]
        breadth, offset, height, lift = _NAVEL["hood"]
        sz = np.where(rise >= 0.0, upper, lower)
        slit = np.exp(-((x / width) ** 2) - (rise / sz) ** 2)
        hood = np.exp(-((x / breadth) ** 2) - ((rise - offset) / height) ** 2)
        dy = front * (_NAVEL["depth"] * slit - lift * hood)
        return p + np.stack((np.zeros_like(dy), dy, np.zeros_like(dy)), axis=-1)

    def _lower_torso(ctx: Ctx, skin) -> None:
        """Close the bind-space waist/hip volume below the blouse draft."""
        a = np.linspace(-math.pi, math.pi, _TORSO_COLS, endpoint=False)
        # Extra rows around the navel keep the indentation smooth on a C1 grid.
        rows = [np.linspace(*span) for span in value("body", "lower_z")]
        z = np.unique(np.concatenate([*rows, [_TORSO_Z[0]]]))
        p = _navel(_surface_point(a[None, :], z[:, None]))
        _grid_mesh(ctx, _NAMES["lower_torso"], p, skin, outline=0.0025, fine=1)

    def _tube(ctx: Ctx, name: str, p0, p1, r0: float, r1: float, bone: str, mat) -> None:
        """Emit a softly capped arm tube.

        The two extra stations are buried in the shoulder/hand junctions.  Their
        smoothstep radius ramp removes the flat cut visible at the shoulder and
        gives the elbow and wrist a continuous round transition.
        """
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        axis_vec = p1 - p0
        length = float(np.linalg.norm(axis_vec))
        if length < 1.0e-8:
            raise ValueError(f"{name} has a zero length centreline")
        axis = axis_vec / length
        seed = np.array([0.0, 1.0, 0.0]) if abs(float(axis[1])) < 0.85 else np.array([1.0, 0.0, 0.0])
        u = unit(np.cross(axis, seed))
        v = unit(np.cross(axis, u))
        n = 32
        cap = min(0.020, 0.10 * length)
        s = np.linspace(-cap / length, 1.0 + cap / length, 20)
        centre = p0[None, :] + s[:, None] * axis_vec[None, :]
        base = r0 + (r1 - r0) * np.clip(s, 0.0, 1.0)
        left = _ss(-cap / length, 0.0, s)
        right = 1.0 - _ss(1.0, 1.0 + cap / length, s)
        blend = left * right
        radius = 0.0015 + (base - 0.0015) * blend
        ang = np.arange(n) * 2.0 * math.pi / n
        rings = [c + (r * np.cos(ang))[:, None] * u + (r * np.sin(ang))[:, None] * v
                 for c, r in zip(centre, radius, strict=True)]
        vv = np.concatenate(rings, axis=0)
        ff = [(i*n+j, i*n+(j+1)%n, (i+1)*n+(j+1)%n, (i+1)*n+j)
              for i in range(len(rings)-1) for j in range(n)]
        ff += [tuple(range(n-1, -1, -1)), tuple((len(rings)-1)*n+j for j in range(n))]
        ctx.mesh(name=name, v=vv, fs=ff, mats=mat, weights=bone, outline=0.0021, fine=1, normals="auto")


    # Circular thigh/calf loft, also queried by shoes, garments and pose fitting.
    _LEG_R_Z = np.array(value("body", "leg_r_z"), float)
    _LEG_R_V = np.array(value("body", "leg_r_v"), float)
    _LEG_CX_Z = np.array(value("body", "leg_cx_z"), float)
    _LEG_CX_V = np.array(value("body", "leg_cx_v"), float)
    _LEG_CY_Z = np.array(value("body", "leg_cy_z"), float)
    _LEG_CY_V = np.array(value("body", "leg_cy_v"), float)
    _LEG_R = PchipInterpolator(_LEG_R_Z, _LEG_R_V)
    _LEG_CX = PchipInterpolator(_LEG_CX_Z, _LEG_CX_V)
    _LEG_CY = PchipInterpolator(_LEG_CY_Z, _LEG_CY_V)

    # A continuous sweep runs from the clavicle around the acromion to the elbow.
    # Use the bind skeleton for limb endpoints; the profile sets local curvature.
    _SH_ROOT = np.array(value("body", "sh_root"), float)
    _SH_TOP = np.array(value("body", "sh_top"), float)
    _SH_BEND_R = value("body", "sh_bend_r")
    _SH_ELBOW = np.array(next(t for name, _, _, t in BASE if name == "upperarm.L"), float)[[0, 2]]
    _SH_AXIS = np.array(value("body", "sh_axis"), float)
    _SH_AXIS /= float(np.hypot(*_SH_AXIS))
    _SH_U = np.array(value("body", "sh_u"), float)
    _SH_RV = np.array(value("body", "sh_rv"), float)
    _SH_RY = np.array(value("body", "sh_ry"), float)
    _SH_Y = np.array(value("body", "sh_y"), float)
    _SH_RV_C = PchipInterpolator(_SH_U, _SH_RV)
    _SH_RY_C = PchipInterpolator(_SH_U, _SH_RY)
    _SH_Y_C = PchipInterpolator(_SH_U, _SH_Y)
    _SH_ARM_BLEND = _WEIGHTS["arm"]

    def _shoulder_path() -> tuple[np.ndarray, np.ndarray]:
        """Arc-length parameterised centreline (x, z): clavicle run, shoulder arc, arm axis."""
        dx = float(_SH_TOP[0] - _SH_ROOT[0])
        ta = np.linspace(0.0, 1.0, 24)
        seg_a = np.stack((_SH_ROOT[0] + dx * ta,
                          _SH_TOP[1] - (_SH_TOP[1] - _SH_ROOT[1]) * (1.0 - ta) ** 2), axis=-1)
        theta_e = math.atan2(-float(_SH_AXIS[1]), float(_SH_AXIS[0]))
        tb = np.linspace(0.0, 1.0, 96)[1:]
        th = theta_e * tb
        centre_o = _SH_TOP - np.array((0.0, _SH_BEND_R))
        seg_b = centre_o + _SH_BEND_R * np.stack((np.sin(th), np.cos(th)), axis=-1)
        dist = float(np.linalg.norm(_SH_ELBOW - seg_b[-1]))
        tc = np.linspace(0.0, 1.0, 72)[1:]
        seg_c = seg_b[-1] + (tc * dist)[:, None] * _SH_AXIS[None, :]
        path = np.vstack((seg_a, seg_b, seg_c))
        length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        return path, length / length[-1]

    def _shoulder_arm(ctx: Ctx, name: str, side: str, sd: float, mat) -> None:
        """Clavicle-to-elbow skin sweep replacing the capped upper-arm pipe."""
        n, n_u, n_ext = 36, 48, 6
        path, us = _shoulder_path()
        u = np.linspace(0.0, 1.0, n_u)
        x, z = np.interp(u, us, path[:, 0]), np.interp(u, us, path[:, 1])
        rv, ry, yc = (np.asarray(c(u), float) for c in (_SH_RV_C, _SH_RY_C, _SH_Y_C))
        tx, tz = np.gradient(x, u), np.gradient(z, u)
        norm = np.hypot(tx, tz)
        tx, tz = tx / norm, tz / norm
        ang = np.arange(n) * 2.0 * math.pi / n
        ca, sa = np.cos(ang), np.sin(ang)
        centres = np.stack((sd * x, yc, z), axis=-1)
        # Planar frame: side vector (-tz, 0, tx) points up over the acromion and
        # outward (+X) down the arm for L; mirroring X gives R.  Mirrored rings
        # reverse winding (side x Y = +t on R), so R faces are flipped below.
        across = np.stack((sd * (-tz), np.zeros(n_u), tx), axis=-1)
        rings = [centres[i] + across[i] * (rv[i] * ca)[:, None]
                 + np.array((0.0, 1.0, 0.0)) * (ry[i] * sa)[:, None] for i in range(n_u)]
        # Distal overlap buried in the forearm tube, along the real bone axis.
        end_dir = np.array((sd * _SH_AXIS[0], 0.0, _SH_AXIS[1]), float)
        ext_len = value("body", "elbow_overlap")
        tip = value("body", "elbow_tip")
        ext_r = np.sqrt(np.clip(1.0 - (np.linspace(0.0, 1.0, n_ext + 1)[1:] ** 2), 0.0, 1.0))
        for q, e in zip(np.linspace(0.0, 1.0, n_ext + 1)[1:], ext_r, strict=True):
            rr = tip + (rv[-1] - tip) * e
            rings.append(centres[-1] + end_dir * (q * ext_len) + across[-1] * (rr * ca)[:, None]
                         + np.array((0.0, 1.0, 0.0)) * (rr * sa)[:, None])
        vv = np.concatenate(rings, axis=0)
        n_rings = len(rings)
        root_tip = len(vv)
        end_tip = root_tip + 1
        vv = np.concatenate((vv, centres[0][None, :], (centres[-1] + end_dir * ext_len)[None, :]), axis=0)
        fs: list[tuple[int, ...]] = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
                                     for i in range(n_rings - 1) for j in range(n)]
        fs += [(root_tip, (j + 1) % n, j) for j in range(n)]
        fs += [(end_tip, (n_rings - 1) * n + j, (n_rings - 1) * n + (j + 1) % n) for j in range(n)]
        if sd < 0:
            fs = [f[::-1] for f in fs]
        # Blend: static shoulder girdle (torso weights) -> upperarm along the arc.
        # The inner (axilla-facing) side of the bend keeps most of its torso
        # weight; that lets the raised display arm stretch the armpit skin instead
        # of swinging it forward through the armhole.
        uu = np.r_[u, np.ones(n_ext)]
        w_arm = np.repeat(_ss(_SH_ARM_BLEND[0], _SH_ARM_BLEND[1], uu), n)
        w_arm = np.r_[w_arm, 0.0, 1.0]
        ring_u = np.repeat(uu, n)
        ring_u = np.r_[ring_u, 0.0, 1.0]
        ring_ca = np.r_[np.tile(ca, n_u + n_ext), 1.0, 1.0]
        gate = _ss(0.22, 0.42, ring_u) * (1.0 - _ss(0.44, 0.56, ring_u))
        w_arm = w_arm * (1.0 - 0.80 * np.clip(-ring_ca, 0.0, 1.0) ** 2 * gate)
        tw = weights(vv)
        idx = np.arange(len(vv))
        ws: list[tuple[str, np.ndarray, np.ndarray]] = [("upperarm." + side, idx, w_arm)]
        for bone, w in tw.items():
            share = w * (1.0 - w_arm)
            keep = share > 1.0e-4
            if np.any(keep):
                ws.append((bone, idx[keep], share[keep]))
        ctx.mesh(name=name, v=vv, fs=fs, mats=mat, weights=ws, outline=0.0021, fine=1, normals="auto")

    def _leg(ctx: Ctx, mat, sd: int, side: str) -> None:
        """Circular thigh/calf loft keeping the 44-ring x 36-column leg contract."""
        z = np.linspace(_LEG_R_Z[0], _LEG_R_Z[-1], 44)
        leg_loft(ctx, mat, sd, side, z, _LEG_R(z), _LEG_CX(z), _LEG_CY(z))


    def leg_loft(ctx, mat, sd, side, z, r, cx, cy, *, caps=True):
        """Shared shin/thigh grid and weights; the shoe last may provide its own sections."""
        m = 36
        a = np.linspace(0.0, 2.0 * math.pi, m + 1)[:-1]
        ca, sa = np.cos(a), np.sin(a)
        rings = [np.stack((sd * (x + q * ca), y + q * sa, np.full(m, h)), 1)
                 for h, q, x, y in zip(z, r, cx, cy, strict=True)]
        vs = np.concatenate(rings, axis=0)
        fs = [(i*m+j, i*m+(j+1)%m, (i+1)*m+(j+1)%m, (i+1)*m+j)
              for i in range(len(z)-1) for j in range(m)]
        if caps:
            fs += [tuple(range(m-1, -1, -1)), tuple((len(z)-1)*m+j for j in range(m))]
        i = np.arange(len(vs))
        t, h = _ss(*_WEIGHTS["knee"], vs[:, 2]), _ss(*_WEIGHTS["thigh"], vs[:, 2])
        ctx.mesh(name=_NAMES["leg"][side], v=vs, fs=fs if sd > 0 else [f[::-1] for f in fs], mats=mat,
                 weights=[("shin." + side, i, 1.0 - t), ("thigh." + side, i, t * (1.0 - h)),
                          ("hips", i, t * h)], outline=0.0028, normals="keep", fine=0)


    def build(ctx: Ctx) -> None:
        skin = toon.toon("skin", "skin", tones=toon.Tones(term=toon.SKIN_EDGE))
        _torso(ctx, skin)
        _lower_torso(ctx, skin)
        bones = {b.name: b for b in ctx.bones}
        radii = value("body", "forearm_radii")
        for side, s in (("L", 1.0), ("R", -1.0)):
            forearm = bones["forearm." + side]
            _shoulder_arm(ctx, _NAMES["upperarm"][side], side, s, skin)
            _tube(ctx, _NAMES["forearm"][side], forearm.head, forearm.tail, *radii, forearm.name, skin)
            _leg(ctx, skin, int(s), side)
