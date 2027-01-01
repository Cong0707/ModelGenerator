"""Open brow ribbons, seated independently of the eyelid and makeup layers."""
from __future__ import annotations

import numpy as np

from common import facedraw as pen
from common.design import current, value
from common.runtime import NATIVE

_SIDES = ((1, "L"), (-1, "R"))
_U, _V = np.meshgrid(np.linspace(0., 1., 45), np.linspace(0., 1., 3))


def _outline(curve, side):
    """Use the same arc-length stations, eye transform and brush on every pose."""
    line = pen.sample(curve, _U.shape[1])
    widths = pen._STYLE["brow"]["widths"]
    w = np.interp(_U, *np.asarray(widths).T)
    # A minute end cut keeps both tapered tips open and the end quads nonzero.
    cross = (_V - .5) * np.maximum(w, .09)
    x, z = line.T[:, None, :] + pen.normals(line).T[:, None, :] * cross
    return (side * .001 * (pen.EYE_X + pen.EYE_S * x),
            pen.EYE_Z + .001 * (pen.EYE_DY + pen.EYE_S * z))


def _stops():
    brush = pen._STYLE["brow"]
    if "gradient" in brush:
        # The brush has translucent ends. Resolve the wash against the skin palette.
        return [(p, pen.mix(pen.SKIN, c, a[0]) if a else c) for p, c, *a in brush["gradient"]]
    edge, fill, hair = brush["stroke"]
    return [(0., edge), (.3, fill), (.65, pen.mix(fill, hair, .35)), (1., edge)]


def _seat(surface, curve, side, clearance):
    """Preserve the frontal arch while fitting true surface distance, not Y depth."""
    return _project(surface, *_outline(curve, side), clearance)


def _project(surface, x, z, clearance):
    xyz = np.empty((x.size, 3))
    for row, xx, zz in zip(xyz, x.flat, z.flat, strict=True):
        hit = surface.ray_cast((float(xx), -.20, float(zz)), (0, 1, 0), .20)[0]
        if hit is None or hit.y >= 0.:
            raise ValueError(f"Missing anterior brow surface at {(xx, zz)}")
        y = hit.y - clearance
        # Project in depth only; displacing along triangle normals kinks the outline.
        for _ in range(8):
            point = (float(xx), y, float(zz))
            nearest, _, _, distance = surface.find_nearest(point)
            error = clearance - distance
            if abs(error) < .000002:
                break
            y -= error / max(.25, (nearest.y - y) / distance)
        else:
            raise ValueError(f"Could not seat brow at {(xx, zz)}")
        row[:] = point
    return xyz


if NATIVE:
    import bpy
    from mathutils.bvhtree import BVHTree

    from common import face_v8, toon
    from common.placement import head_draft
    from common.posekeys_v8 import morph
    from common.stature import head_scale


    def _surface(mesh):
        mesh.calc_loop_triangles()
        return BVHTree.FromPolygons([v.co[:] for v in mesh.vertices],
                                    [tuple(t.vertices) for t in mesh.loop_triangles], all_triangles=True)


    def build(ctx, head_obj):
        """Fit the rest stroke on the head shell before the head bone is scaled."""
        bone = next(b for b in ctx.bones if b.name == "head")
        scale, _ = head_draft(head_obj.data, bone.head, bone.tail)
        controls = current()["controls"]
        if controls.proportions:
            scale *= head_scale(controls)
        clearance = .00125 / scale
        surface = _surface(head_obj.data)
        _, params = next(iter(value("expressions", "sheet").values()))
        rest = pen.State(**params)
        stops = _stops()
        mat = toon.toon("face_v8_brow", stops[1][1], cast=.1, rim=0.)
        face_v8._brush(mat, stops)
        ids = np.arange(_U.size).reshape(_U.shape)
        faces = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), -1).reshape(-1, 4)
        uv = np.column_stack((_U.ravel(), _V.ravel()))
        for side, label in _SIDES:
            xyz = _seat(surface, pen.brow_curve(rest, side), side, clearance)
            obj = ctx.mesh(f"head_brow_{label}", xyz, faces[:, ::side], mat, weights="head",
                           uv=uv, outline=0., normals="keep", fine=0)
            obj.visible_shadow = False
            obj["brow_rest_gap"] = clearance


    def refit(objects):
        """Seat each expression on the final forehead after cranial fitting."""
        from . import top_geo
        surface = _surface(objects["head"].data)
        for _, label in _SIDES:
            obj = objects[f"head_brow_{label}"]
            gap = obj["brow_rest_gap"]

            def place(points):
                from .catmull import smoothstep as ease
                x, _, z = points.T * .001
                # An arch ending on the central forehead would silhouette on
                # both sides. Keep the inner taper on its own orbital wall.
                x += np.sign(x)*.00225*ease(.0145, .0075, np.abs(x))
                return _project(surface, x, z, gap) * 1000.

            top_geo.remap_mm(obj, place, tolerance=.001)
            if obj.data.shape_keys:
                obj.data.shape_keys.update_tag()
            obj.update_tag()


    def bind(menu, path, first, offered):
        """Share identical targets within a brow, never between left and right."""
        surface = _surface(bpy.data.objects["head"].data)
        for side, label in _SIDES:
            obj = bpy.data.objects[f"head_brow_{label}"]
            rest = pen.brow_curve(offered[0].state, side)
            groups = {}
            for i, entry in enumerate(offered[1:], 1):
                curve = pen.brow_curve(entry.state, side)
                if np.array_equal(curve, rest):
                    continue
                key = curve.tobytes()
                if key not in groups:
                    groups[key] = (entry.pose, curve, [0.] * len(offered))
                groups[key][2][i] = 1.
            for pose, curve, values in groups.values():
                target = _seat(surface, curve, side, obj["brow_rest_gap"])
                morph(obj, f"Brow {pose}.{label}", target, values, menu, path, first)
