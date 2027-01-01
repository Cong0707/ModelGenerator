"""Keep the radix, ridge and painted nose in one eye-to-chin coordinate frame."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from .catmull import smoothstep as ease


def frame(skull, irises):
    """Measure fitted geometry, not the earlier template eye height or a chosen ring."""
    cloud = np.concatenate(irises)
    centre = (cloud.min(0) + cloud.max(0)) * .5
    span = centre[2] - skull[:, 2].min()
    if not np.isfinite(span) or span <= 0.:
        raise ValueError("Invalid eye/chin frame")
    return centre, span


def sculpt(points, centre, span, design, *, lip_limit=-40.4):
    """Deform the existing anterior rings. Depth is positive towards the viewer."""
    size = design["ruler"]
    coord = (points - centre) * (size / span)
    x, y, z = coord.T
    ax = np.abs(x)
    peak = design["peak"]
    # The lip shelf, the orbital seats and the back of the head stay outside support.
    front = ease(-15., 2., -y)
    # Carry the nasion arc up to the frontal eminence before blending back.
    # Widen above the orbital roof, not across the mobile lids.
    band = front * ease(lip_limit, -31.8, z) * ease(71., 44., z)
    brow = ease(15., 39., z)
    lateral = ease(18. + 25.*brow, 4.5 - 3.5*ease(-4., 16., z) + 3.*brow, ax)
    select = band * lateral
    # Subdivide neither the dome nor the opening. Move ring samples towards the turn.
    dz = z - peak
    focus = ease(8., 3., ax) * front * ease(7., 4., np.abs(dz))
    z -= .52 * dz * np.exp(-(dz / 3.3)**2) * focus
    # A broad upper shoulder, a narrower last fifth and a short rounded cap.
    height, depth, half_width, rounding = np.array(design["sections"]).T
    pen = PchipInterpolator(height, np.c_[depth, half_width, rounding])
    ridge, width, radius = pen(z.clip(height[0], height[-1])).T
    # Smooth absolute distance prevents a crease on the symmetry axis. W denotes
    # half the width at unit setback; the flanks soften into the cheek before the lids.
    setback = design["setback"]
    r = (np.hypot(x, radius) - radius) / (np.hypot(width, radius) - radius)
    shoulder = .029 + .056 * ease(3.4, 1.15, width)
    roll = setback * r * (1. + shoulder) / (1. + shoulder*r)
    target = -ridge + roll
    y += select * (target - y)
    fitted = points.copy()
    active = (select > 0.) | (focus > 0.)
    fitted[active] = coord[active] * (span / size) + centre
    return fitted, coord, select


def fit(objects, authored):
    """A single displacement for Basis, rest and every relative facial key."""
    from . import brow_v8, design, mesh_io, top_geo

    head = objects["head"]
    mesh = head.data
    points = mesh_io.positions(mesh)
    centre, span = frame(points, [mesh_io.positions(objects["head_iris_" + end].data)
                                  for end in ("L", "R")])
    shape = design.section("midface")
    # Keep the top of every opening, not just the resting seam, outside
    # the support. One additional latitude protects the triangles at the lip.
    lips = objects["head_oral"].data
    top = max(top_geo.read_mm(key.data)[:, 2].max() for key in lips.shape_keys.key_blocks)
    limit = max(-40.4, (top*.001 - centre[2]) * shape["ruler"] / span + 1.55)
    if limit >= -31.8:
        raise ValueError("No transition between philtrum and upper lip")
    fitted, coord, weight = sculpt(points, centre, span, shape, lip_limit=limit)
    fringe = design.current().get("fringe", {})
    if (clearance := fringe.get("brow_relief_mm")) and design.current()["controls"].hair:
        # Keep a swept bang clear without moving a hair vertex or flattening
        # the nasion. The inset ends above the inner corners of the eyes.
        x, _, z = coord.T
        pad = ease(16., 5., np.abs(x))*ease(4., 18., z)*ease(36., 21., z)
        fitted[:, 1] += .001*clearance*pad*weight
    delta = fitted - points
    if mesh.shape_keys:
        for key in mesh.shape_keys.key_blocks:
            control = top_geo.read_mm(key.data) + delta*1000.
            key.data.foreach_set("co", np.ascontiguousarray(control*.001, np.float32).ravel())
        mesh.shape_keys.update_tag()
    top_geo.apply_mm(mesh, fitted*1000.)

    # The stroke, gradient and highlight follow the cap through each fitting; never
    # depend on an assumed atlas height, a camera offset or a particular face scale.
    x, y, z = coord.T
    coords = np.c_[x, z - shape["peak"], weight]
    if (mask := mesh.attributes.get("inl")) is not None:
        # Stop the inverted hull from also tracing the medial orbit. Only
        # the high-angle silhouette takes over from the short material stroke.
        quiet = ease(24., 17., np.abs(x)) * ease(-44., -38., z) * ease(42., 28., z)
        mask.data.foreach_set("value", (quiet * ease(-4., 1., -y)).astype(np.float32))
    pen = mesh.attributes.get("nose_frame")
    if pen is None:
        pen = mesh.attributes.new(name="nose_frame", type="FLOAT_VECTOR", domain="POINT")
    pen.data.foreach_set("vector", np.ascontiguousarray(coords, np.float32).ravel())
    # Drawn normals are a separate corner field. Preserve the eye and jaw drawing,
    # relax the nasal wall and let the circular end take more of its real curvature.
    if (dn := mesh.attributes.get("dn")) is not None:
        indices = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", indices)
        normals = mesh_io.vertex_field(mesh, "normal").reshape(-1, 3).astype(float)
        if authored is None:
            authored = np.empty((len(indices), 3), np.float32)
            dn.data.foreach_get("vector", authored.ravel())
        soft = normals.copy()
        gain = .32 + .39*ease(5., .8, np.abs(z - shape["peak"]))
        soft[:, [0, 2]] *= gain[:, None]
        soft /= np.maximum(np.linalg.norm(soft, axis=1, keepdims=True), 1.e-9)
        mixed = authored + weight[indices, None] * (soft[indices] - authored)
        mixed /= np.maximum(np.linalg.norm(mixed, axis=1, keepdims=True), 1.e-9)
        dn.data.foreach_set("vector", np.ascontiguousarray(mixed, np.float32).ravel())
    mesh.update()
    head.update_tag()
    # Face paint proxies start as a subset of the forehead, before fitting.
    # Their anchors must travel with the source vertices, not the hair rig.
    for obj in objects:
        if obj.type != "MESH" or "forehead_anchor" not in obj.data.attributes:
            continue
        indices = np.empty(len(obj.data.vertices), np.int32)
        obj.data.attributes["forehead_anchor"].data.foreach_get("value", indices)
        skin = fitted[indices]
        skin[:, 1] -= obj["cast_offset"]
        top_geo.apply_mm(obj.data, skin*1000.)
        obj.update_tag()
    brow_v8.refit(objects)
    return authored
