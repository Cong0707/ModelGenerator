"""Smooth bind-space fields for skin and optional fitted layers, in millimetres."""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    from common.design import section, value
    from common.rig import BASE
    from common.top_geo import read_mm, remap_mm

    _FORM = section("form_v8")
    _YC = PchipInterpolator(*_FORM["centre"])
    _ARM_PIVOT = value("shoulders_v8", "pivot")
    _ARM_ELBOW = np.array(next(t for name, _, _, t in BASE if name == "upperarm.L"), float) * 1000.
    _DRAPE = _FORM.get("drape", {})
    _FLAPS = _DRAPE.get("names", ())
    if _FLAPS:
        _FLAP_DRAW = PchipInterpolator(*_DRAPE["draw"])


    def _smooth(x, a, b):
        t = np.clip((x - a) / (b - a), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)


    def _band(z, direction, curve):
        gain, a, b, c, d, power = curve
        return gain * _smooth(z, a, b) * (1. - _smooth(z, c, d)) * direction ** power


    def _torso_field(p):
        """Radial mm field for the trunk (and, identically, its bodice followers)."""
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        dy = y - np.asarray(_YC(z), float)
        r = np.maximum(np.hypot(x, dy), 1.0e-6)
        cf = np.clip(-dy / r, 0.0, 1.0)   # 1 at the front centre
        cb = np.clip(dy / r, 0.0, 1.0)    # 1 at the back centre
        belly = _band(z, cf, _FORM["belly"])
        lumbar = _band(z, cb, _FORM["lumbar"])
        ribs = _band(z, cf, _FORM["ribs"])
        seat = _band(z, cb, _FORM["seat"])
        dr = belly + lumbar + ribs + seat
        out = p.copy()
        out[:, 0] = x + dr * x / r
        out[:, 1] = y + dr * dy / r
        return out


    def _arm_field(p, sign):
        """Soften the lateral front quadrant along the refined upper-arm axis."""
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        px, py, pz = _ARM_PIVOT
        ex, ey, ez = _ARM_ELBOW
        t = (pz - z) / (pz - ez)
        ax = px + (ex - px) * t
        ay = py + (ey - py) * t
        dx, dy = sign * x - ax, y - ay
        r = np.maximum(np.hypot(dx, dy), 1.0e-6)
        ux, uy = dx / r, dy / r
        vx, vy = _FORM["direction"]
        g = np.clip(ux * vx + uy * vy, 0.0, 1.0)
        dr = _band(z, g, _FORM["arm"])
        out = p.copy()
        out[:, 0] = x + sign * dr * ux
        out[:, 1] = y + dr * uy
        return out


    def _bvh(obj):
        mesh = obj.data
        mesh.calc_loop_triangles()
        pts = read_mm(mesh.vertices).tolist()
        tris = [tuple(t.vertices) for t in mesh.loop_triangles]
        return BVHTree.FromPolygons([Vector(q) for q in pts], tris)


    def _conform_flap(p, trees):
        """Draw the hanging flap inward so it lies softly on waist and belly."""
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        qx, qy = x, y - _DRAPE["axis_y"]
        r = np.maximum(np.hypot(qx, qy), 1.0e-6)
        ux, uy = qx / r, qy / r
        gap = np.full(len(p), 1.0e6)
        for q in range(len(p)):
            v = Vector((float(p[q, 0]), float(p[q, 1]), float(p[q, 2])))
            for tree in trees:
                hit = tree.find_nearest(v)
                if hit[0] is not None and hit[3] < gap[q]:
                    gap[q] = hit[3]
        stations = _DRAPE["draw"][0]
        dr = np.asarray(_FLAP_DRAW(np.clip(z, stations[0], stations[-1])), float)
        # Gentle angular easing: the free side of the flap hangs farther out than its
        # front edge. The per-point travel is limited by actual skin clearance.
        sphi = np.sin(np.radians(np.degrees(np.arctan2(np.abs(x), -qy))))
        base, gain, scale = _DRAPE["angular_ease"]
        ang = (base + gain * sphi * sphi) / scale
        dr = np.maximum(dr, 0.0) * ang * (1.0 - _smooth(z, *_DRAPE["top"]))
        dr = np.minimum(dr, np.maximum(gap - _DRAPE["gap"], 0.0))
        out = p.copy()
        out[:, 0] = x - _DRAPE["lateral"] * dr * ux
        out[:, 1] = y - dr * uy
        return out


    _NAMES = value("body", "names")
    _TORSO = (_NAMES["torso"], _NAMES["lower_torso"])
    _FOLLOW = _FORM.get("followers", ())
    _ARMS = ((_NAMES["upperarm"]["L"], 1.0), (_NAMES["upperarm"]["R"], -1.0))


    def fit(ctx, objects) -> dict:
        """Refine the skin, carrying along layers already present at fit time."""
        del ctx
        parts = {o.name: o for o in objects}
        need = (*_TORSO, *_FOLLOW, *_FLAPS, *(n for n, _ in _ARMS))
        missing = [n for n in need if n not in parts]
        if missing:
            raise KeyError(f"form_v8 prerequisites missing: {missing}")
        counts = {}
        for name in (*_TORSO, *_FOLLOW):
            counts[name] = remap_mm(parts[name], _torso_field, tolerance=1e-4)
        for name, sign in _ARMS:
            counts[name] = remap_mm(parts[name], lambda p, s=sign: _arm_field(p, s), tolerance=1e-4)
        if _FLAPS:
            trees = [_bvh(parts[n]) for n in _TORSO]
            for name in _FLAPS:
                counts[name] = remap_mm(parts[name], lambda p: _conform_flap(p, trees), tolerance=1e-4)
        return {"parts": counts, "vertices": int(sum(counts.values())),
                "mm": {name: _FORM[name][0] for name in ("belly", "lumbar", "ribs", "seat", "arm")}}
