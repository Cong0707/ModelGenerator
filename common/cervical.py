"""One continuous chest–clavicle–nape loft. Both ends of the neck move with the same skin."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import body, design, mesh_io, top_geo
from .catmull import smoothstep as ease


def _sweep(rings, root):
    """Keep the original angular order of the thorax. No cylindrical insert at the collar."""
    cols = rings.shape[1]
    i = np.searchsorted(rings[:, 0, 2], root - .010) - 1
    line = rings[i, 0, 2]
    angle = np.linspace(-np.pi, np.pi, cols, endpoint=False)
    sx, cy = np.sin(angle), np.cos(angle)
    rear = .5 * (1. - cy)
    start = rings[i, :, :2]
    # Relative rise, transverse half span, front and back rails. The first
    # two knots preserve the actual shoulder tangent instead of an average radius.
    rails = np.asarray([
        ( 10, 67.0, -27.0, 64.0), ( 18, 49.0, -19.5, 57.0),
        ( 26, 36.0, -13.0, 52.5), ( 36, 28.0, -8.6, 48.0),
        ( 49, 24.3, -6.0, 44.2), ( 66, 23.2, -5.2, 42.0),
        ( 80, 23.1, -6.4, 42.0), ( 92, 23.4, -9.7, 42.8),
        (103, 24.8, -17.9, 44.3), (114, 26.3, -29.0, 45.4),
        (128, 25.1, -33.0, 43.2), (141, 21.6, -29.0, 36.3),
    ]) * .001
    dz, radius, front, back = rails.T[:, :, None]
    side = sx * radius
    sagittal = front + (back - front) * rear
    target = np.stack((side, sagittal), axis=-1)
    # Widen toward the trapezius and the dorsal edge, but keep the sternum low.
    target[0] = .52 * start + .48 * target[0]
    target[1] = .15 * start + .85 * target[1]
    knots = np.r_[rings[i-1, 0, 2] - line, 0., rails[:, 0]]
    control = np.vstack((rings[i-1:i+1, :, :2], target))
    h = np.linspace(0., rails[-1, 0], 61)[1:, None]
    xy = PchipInterpolator(knots, control, axis=0)(h[:, 0])
    # The sternomastoid narrows into the clavicle, never into a horizontal ridge.
    cord = np.exp(-((np.abs(sx) - .39 - h * 4.35) / .19)**2) * np.maximum(cy, 0.)
    xy[..., 1] -= .0022 * cord * ease(.002, .028, h) * ease(.110, .071, h)
    up = .046 * ease(.032, .138, h) * rear**1.35
    zz = line + h + up
    return np.vstack((rings[:i+1], np.dstack((xy, zz))))


def fuse(ctx):
    """Replace temporary draping guides with one weighted, shared-edge skin before binding."""
    import bpy
    names = design.value("body", "names")
    source = {s.o.name:s for s in ctx.mesh_w}
    torso = source[names["torso"]]
    collar = source[design.value("neck_v8", "neck")["name"]]
    old = mesh_io.positions(torso.o.data).reshape(-1, 192, 3)
    root = next(b.head[2] for b in ctx.bones if b.name == "shoulder.L")
    rings = _sweep(old, root)
    n, m = rings.shape[:2]
    points = rings.reshape(-1, 3)
    x, y, z = points.T
    dorsal = ease(-.010, .046, y)
    axis = z - .041 * dorsal * ease(root + .010, root + .132, z)
    up = ease(root - .028, root + .049, axis)
    follow = ease(root + .077, root + .121, axis)
    ws = {bone:w*(1.-up) for bone,w in body.weights(points).items()}
    ws["neck"], ws["head"] = up*(1. - follow), up*follow
    weights = [(bone,np.flatnonzero(w > 0.),w[w > 0.]) for bone,w in ws.items() if np.any(w > 0.)]
    fs, uv = top_geo.sheet_faces(n,m,cu=True)
    chart = np.stack((uv[..., 1] / m, uv[..., 0] / (n-1)), -1).reshape(-1,2)
    width = np.ones((n, m), float)
    kept = min(n, len(old))
    if torso.thick_w is not None:
        width[:kept] = np.asarray(torso.thick_w).reshape(-1,m)[:kept]
    share = ease(root - .023, root + .024, z)
    outline = ((1.-share) * width.ravel() + .60 * share) * ease(root+.105, root+.072, axis)
    joined = ctx.mesh("TorsoNeck", points, fs, torso.o.data.materials[0], weights, chart,
                      outline=torso.outline, line=torso.line, thick_w=outline, fine=1, normals="keep", crease=0.)
    joined["garment_layer"] = "body"
    # Both sources were created here, in the empty factory scene, as fitting guides.
    # Only the continuous mesh is kept. No overlapping front wall or dark cylinder remains.
    for guide in (collar.o, torso.o):
        ctx.objs.remove(guide)
        ctx.mesh_w[:] = [skin for skin in ctx.mesh_w if skin.o != guide]
        data = guide.data
        bpy.data.objects.remove(guide, do_unlink=True)
        if not data.users:
            bpy.data.meshes.remove(data)
    joined.name = names["torso"]
    joined.data.name = joined.name
    joined["clavicle_columns"] = m
    return {"shared_columns":m, "rings":n}


def shade_bridge(scene, skin_tone, palette):
    """Carry the same under-occipital bounce and pigment over the two rotating surfaces."""
    from . import toon
    from .bl import fed
    anchor = design.value("head", "ear")["anchor"][2]
    pair = design.value("facedraw", "skin") if skin_tone == "original" else palette[skin_tone]
    for label in ("head", design.value("body", "names")["torso"]):
        obj = scene.objects[label]
        mesh = obj.data
        nt = mesh.materials[0].node_tree
        if "nape_blend" not in mesh.attributes:
            x, y, z = mesh_io.positions(mesh).T
            if label == "head":
                amount = ease(anchor + .013, anchor - .011, z) * ease(.066, .034, np.abs(x))
                amount *= ease(-.014, .023, y)
            else:
                amount = ease(anchor - .132, anchor - .082, z) * ease(-.009, .016, y)
            mesh.attributes.new("nape_blend", "FLOAT", "POINT").data.foreach_set("value", amount.astype(np.float32))
            b = toon.Builder(nt)
            factor = b.n("ShaderNodeAttribute", attribute_name="nape_blend").outputs["Fac"]
            out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
            socket = out.inputs["Surface"]
            mix = b.n("ShaderNodeMixShader")
            glow = b.n("ShaderNodeEmission")
            glow.name = "Nape bounce"
            b.link(factor, mix.inputs[0])
            b.link(fed(socket), mix.inputs[1])
            b.link(glow.outputs[0], mix.inputs[2])
            b.link(mix.outputs[0], socket)
        # One warm shadow across the nape. Colour follows the active skin swatch.
        base, shade = (np.array(toon.lin(k)[:3]) for k in pair)
        nt.nodes["Nape bounce"].inputs[0].default_value = (*(.975*shade + .025*base), 1.)
