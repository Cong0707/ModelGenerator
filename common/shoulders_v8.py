"""Refit clavicles and upper arms before skinning. Work in bind-space millimetres."""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import numpy as np
    from scipy.interpolate import PchipInterpolator

    from common.design import value
    from common.kinds import F64, xyz
    from common.rig import Ctx
    from common.top_geo import read_mm, remap_mm

    _NAMES = value("body", "names")
    _PIVOT = np.array(value("shoulders_v8", "pivot"), float)
    _CAP = np.array(value("shoulders_v8", "cap"), float)
    _ARM = value("shoulders_v8", "arm")
    _YOKE = value("shoulders_v8", "yoke")

    def _smooth(x: F64, a: float, b: float) -> F64:
        t = np.clip((x - a) / (b - a), 0., 1.)
        return t*t*(3. - 2.*t)


    def _yoke(p: F64) -> F64:
        # The skin and any already fitted layers share one shoulder field.
        x, _, z = p.T
        start, span, gain = _YOKE["lateral"]
        a, b, c, d = _YOKE["height"]
        free = np.maximum(np.abs(x) - start, 0.)
        run = np.minimum(free, span)
        side = free - run + run*run/(2.*span)
        gate = _smooth(z, a, b) * (1. - _smooth(z, c, d))
        q = p.copy()
        q[:, 0] -= np.sign(x)*gain*side*gate
        return q


    def _sweep(elbow: F64) -> F64:
        axis = elbow - _PIVOT
        unit = axis / np.linalg.norm(axis)
        out = np.array([-unit[2], 0., unit[0]])
        out /= np.linalg.norm(out)
        rows = []
        # The upper arm is slightly adducted above the biceps; ease back to
        # the epicondyles, with no sudden change at the sleeve line.
        for i, t, offset, radius, depth in _ARM:
            c = _PIVOT + t*axis + offset*out
            a, b = c + radius*out, c - radius*out
            rows.append([i, a[0], a[2], b[0], b[2], c[1], depth])
        rails = np.vstack((_CAP, rows))
        xo, zo, xi, zi, yc, ry = PchipInterpolator(rails[:, 0], rails[:, 1:])(np.arange(48)).T
        centres = np.column_stack(((xo + xi)*.5, yc, (zo + zi)*.5))
        radii = np.column_stack(((xo - xi)*.5, np.zeros(48), (zo - zi)*.5))
        # Keep the original six closing rows nested in the elbow.
        t = np.arange(1, 7) / 6.
        tip = value("body", "elbow_tip") * 1000.
        overlap = value("body", "elbow_overlap") * 1000.
        r = tip + (_ARM[-1][3] - tip)*np.sqrt(1. - t*t)
        centres = np.vstack((centres, elbow + overlap*t[:, None]*unit))
        radii = np.vstack((radii, r[:, None]*out))
        theta = np.arange(36)*(np.pi/18.)
        rings = centres[:, None] + np.cos(theta)[None, :, None]*radii[:, None]
        rings[:, :, 1] += np.r_[ry, r][:, None]*np.sin(theta)
        return np.vstack((rings.reshape(-1, 3), centres[0], centres[-1]))


    def _frame(axis: F64) -> F64:
        along = axis / np.linalg.norm(axis)
        side = np.array([-along[2], 0., along[0]])
        side /= np.linalg.norm(side)
        return np.stack((side, np.cross(side, along), along))


    def _arm(ctx: Ctx, parts, bones: dict[str, int], side: str, sign: float) -> dict[str, int]:
        counts = {}
        mirror = np.array([sign, 1., 1.])
        a, b = bones["shoulder." + side], bones["upperarm." + side]
        upper = ctx.bones[b]
        old = np.asarray(upper.head)*1000.*mirror
        elbow = np.asarray(upper.tail)*1000.*mirror
        joint = xyz(_PIVOT*mirror*.001)
        ctx.bones[a] = ctx.bones[a]._replace(tail=joint)
        ctx.bones[b] = upper._replace(head=joint)
        name = _NAMES["upperarm"][side]
        counts[name] = remap_mm(parts[name], lambda _: _sweep(elbow)*mirror, tolerance=1e-5)

        # A garment built later needs no remapping. Existing soft layers and
        # their rigid attachments follow the same change of arm frame.
        fit = value("shoulders_v8", "gather", {})
        if side not in fit:
            return counts
        layer = fit[side]
        scale, taper = fit["contraction"]
        inset, release = fit["shift"]
        length, roll = fit["tilt"]
        old_frame, new_frame = _frame(elbow - old), _frame(elbow - _PIVOT)
        ratio = np.linalg.norm(elbow - _PIVOT) / np.linalg.norm(elbow - old)

        def gather(p: F64) -> F64:
            local = (p*mirror - elbow) @ old_frame.T
            root = _smooth(-local[:, 2], *fit["span"])
            turn = local[:, 0].copy()
            local[:, :2] *= (scale - taper*root)[:, None]
            local[:, 0] -= (inset - release*_smooth(-turn, *fit["turn"]))*root
            local[:, 2] = local[:, 2]*ratio*length - roll*turn*root
            return (elbow + local @ new_frame)*mirror

        for name in layer["cloth"]:
            counts[name] = remap_mm(parts[name], gather, tolerance=1e-5)
        rigid_parts = layer.get("rigid", ())
        if not rigid_parts:
            return counts
        centre = read_mm(parts[rigid_parts[0]].data.vertices).mean(axis=0, keepdims=True)
        mount = gather(centre)
        radial = mount*mirror - elbow
        radial -= (radial @ new_frame[2])[:, None]*new_frame[2]
        seat = layer["seat"]
        mount -= seat * radial / np.linalg.norm(radial) * mirror

        def rigid(p: F64) -> F64:
            return mount + (((p - centre)*mirror) @ old_frame.T @ new_frame)*mirror

        for name in rigid_parts:
            counts[name] = remap_mm(parts[name], rigid, tolerance=1e-5)
        return counts


    def fit(ctx: Ctx, objects) -> dict:
        """Re-loft both shoulders and align any specified followers, preserving deferred weights."""
        parts = {o.name: o for o in objects}
        bones = {b.name: i for i, b in enumerate(ctx.bones)}
        counts = {}
        for name in (_NAMES["torso"], *value("shoulders_v8", "yoke_followers", ())):
            counts[name] = remap_mm(parts[name], _yoke, tolerance=1e-5)
        counts.update(_arm(ctx, parts, bones, "L", 1.))
        counts.update(_arm(ctx, parts, bones, "R", -1.))
        return {"parts": counts, "vertices": sum(counts.values()), "shoulder_mm": _PIVOT.tolist()}
