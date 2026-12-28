from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Static V8 fringe. Install after fitting the locks, before Ctx.finish().

    All input meshes share the head rest frame (metres, front = -Y). Only the
    cast is sampled at build time. Visibility through hair is real transparency.
    """

    import math
    from array import array

    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    from common import hairlook, toon

    _WEIGHT = "v8_fringe_transmission"
    _SWITCH = "V8_FringeEnabled"
    from common.face_v8 import EYE_X as _EYE_X, EYE_Z as _EYE_Z


    def _smooth(x):
        x = min(1., max(0., x))
        return x*x*(3. - 2.*x)


    def _points(mesh, name, values):
        attr = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "POINT")
        attr.data.foreach_set("value", array("f", values))


    def _fringe_bvh(fringe):
        points, triangles = [], []
        for obj in fringe:
            mesh = obj.data
            offset = len(points)
            points.extend(v.co.copy() for v in mesh.vertices)
            mesh.calc_loop_triangles()
            triangles.extend(tuple(offset + i for i in tri.vertices) for tri in mesh.loop_triangles)
        if not triangles:
            raise ValueError("V8 requires fitted gh_fringe meshes in head rest space")
        return BVHTree.FromPolygons(points, triangles, all_triangles=True)


    def _key_rays():
        # The portrait key in head space. Two concentric disks give a legible inner
        # edge and a longer penumbra whose width grows with the air gap.
        for radius, power in ((.048, .68), (.102, .32)):
            for i in range(43):
                r = radius * math.sqrt((i + .5) / 43.)
                theta = i * 2.39996323
                d = Vector((.028 + r*math.cos(theta), -1., .231 + r*math.sin(theta)))
                yield d.normalized(), power / 43.


    def _shadow_material():
        mat = bpy.data.materials.new("V8_HairShadow_soft")
        mat.use_nodes = True
        mat.surface_render_method = "BLENDED"
        mat.use_transparent_shadow = False
        nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
        nodes.clear()
        attr = nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "fringe_alpha"
        tint = nodes.new("ShaderNodeEmission")
        tint.inputs[0].default_value = toon.lin("#A36887")
        clear = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        link(attr.outputs["Fac"], mix.inputs[0])
        link(clear.outputs[0], mix.inputs[1])
        link(tint.outputs[0], mix.inputs[2])
        link(mix.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs[0])
        return mat


    def _shadow(ctx, head, bvh):
        rays = list(_key_rays())
        offset = Vector((0., -.000105, 0.))  # below even the first optical layer
        ids, positions, alpha, faces = {}, [], [], []
        for v in head.data.vertices:
            x, y, z = v.co
            if not (1.557 < z < 1.632 and abs(x) < .069 and y < -.009):
                continue
            w = _smooth((.068 - abs(x)) / .013) * _smooth((-y - .010) / .012)
            w *= _smooth((z - 1.560) / .011) * _smooth((1.630 - z) / .016)
            p = v.co + offset
            cover = sum(k for d, k in rays if bvh.ray_cast(p, d, .090)[0] is not None) if w else 0.
            ids[v.index] = len(positions)
            positions.append(tuple(p))
            alpha.append(.315 * w * min(1., cover))
        for poly in head.data.polygons:
            if all(i in ids for i in poly.vertices):
                faces.append(tuple(ids[i] for i in poly.vertices))
        if not faces or not any(alpha):
            raise ValueError("No V8 forehead/fringe overlap; check input units and rest space")
        layer = ctx.mesh("V8_HairShadow", positions, faces, _shadow_material(),
                         weights="head", outline=0., normals="keep", fine=0)
        layer.visible_shadow = False
        if hasattr(layer, "visible_raycast"):
            layer.visible_raycast = False
        _points(layer.data, "fringe_alpha", alpha)
        return layer, {"max_alpha": round(max(alpha), 4), "faces": len(faces),
                       "feather_vertices": sum(.01 < a < .30 for a in alpha),
                       "skin_offset_mm": .105, "rays_per_sample": len(rays)}


    def _weights(obj, bvh, lid_z):
        # Keep front blades distinct. Give a buried lock slightly more transmission
        # so that a second surface under a wisp does not erase the entire brow.
        mesh = obj.data
        length, thin = mesh.attributes.get("ha"), mesh.attributes.get("wd")
        side = obj.name.startswith("gh_face_locks")
        for v in mesh.vertices:
            x, y, z = v.co
            ax = abs(x)
            if side:
                # Only the inside lip at upper-lid height, not the roots or long fall.
                yield (.105 * _smooth((.084 - ax) / .012) * _smooth((-y - .025) / .020)
                       * _smooth((.018 - abs(z - (lid_z - .006))) / .011))
                continue
            u = (ax - _EYE_X) / .020
            brow_z = _EYE_Z + .031 - .004*u*u
            brow = _smooth((.012 - abs(z - brow_z)) / .009)
            lash = _smooth((.015 - abs(z - lid_z)) / .010)
            area = _smooth((.066 - ax) / .015) * _smooth((-y - .036) / .025)
            area *= .24 + .76 * _smooth((ax - .003) / .013)
            if length is not None:  # ha.z = arc length remaining, not global lock fraction
                area *= _smooth((.062 - length.data[v.index].vector[2]) / .030)
            weight = area * max(.335 * brow, .15 * lash)
            if not weight:
                yield 0.
                continue
            edge = thin.data[v.index].value if thin is not None else 1.
            hit = bvh.ray_cast((x, -.20, z), (0., 1., 0.), .20)[0]
            under = _smooth((y - hit.y - .001) / .004) if hit is not None else 0.
            yield weight * (.80 + .20*edge + .56*under)


    def _through_material(base, paint):
        # Preserve the hair shader, including its own cutouts and backface rejection.
        # Keep its depth-tested render method: sorting the whole fringe as a single
        # blended object would also reorder the opaque roots and crown.
        mat = base.copy()
        mat.name = "V8_ReadThrough_" + base.name
        nt = mat.node_tree
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
        surface = out.inputs["Surface"]
        original = surface.links[0].from_socket
        net = hairlook.Net(nt)
        geo = net.n("ShaderNodeNewGeometry")
        incoming = hairlook.Val(net, geo.outputs["Incoming"])
        axes = net.n("ShaderNodeGroup", node_tree=toon.head_axes())
        front = net.dot(incoming, hairlook.Val(net, axes.outputs["Front"]))
        amount = net.attr(_WEIGHT) * net.step(front, .30, .90)
        if paint is not None:
            # A short native probe past the thin section. Sample the actual face UV,
            # not projected coordinates. Clear skin needs less transmission than ink.
            # Lashes are real geometry, not in the drawing: when they (or another
            # lock) intercept the probe, retain the local tip weight instead.
            inward = net.scale(incoming, -1.)
            start = net.add(hairlook.Val(net, geo.outputs["Position"]), net.scale(inward, .006))
            ray = net.ray("V8_FaceProbe", start, inward, .078 * net.step(amount, 0., .035),
                          (("FLOAT", "_face"), ("VECTOR", "UV")))
            skin, uv = ray.read
            tex = net.n("ShaderNodeTexImage", image=paint, extension="CLIP")
            net.put(tex.inputs[0], uv)
            ink = hairlook.Val(net, tex.outputs["Alpha"])
            amount = net.min(amount * (1. + ray.hit * skin * (1.42 * ink - .82)), .53)
        switch = net.n("ShaderNodeValue", name=_SWITCH)
        switch.outputs[0].default_value = 1.
        amount *= hairlook.Val(net, switch.outputs[0])
        mix = net.n("ShaderNodeMixShader", name="V8_LocalTipMix")
        net.put(mix.inputs[0], amount)
        net.put(mix.inputs[1], original)
        net.put(mix.inputs[2], net.n("ShaderNodeBsdfTransparent").outputs[0])
        net.put(surface, mix.outputs[0])
        return mat


    def install(ctx, head, objects):
        """Return the head-weighted cast and a JSON-safe build report. No scene lookup."""
        meshes = [o for o in objects if o.type == "MESH"]
        fringe = [o for o in meshes if o.name.split(".")[0] == "gh_fringe" or o.name.startswith("gh_fringe_")]
        receivers = fringe + [o for o in meshes if o.name.split(".")[0] == "gh_face_locks"]
        bvh = _fringe_bvh(fringe)
        layer, stats = _shadow(ctx, head, bvh)
        lid_z = max((v.co.z for o in meshes if o.name.startswith("head_eyeline_")
                     for v in o.data.vertices), default=_EYE_Z + .015)
        paint = next((n.image for m in head.data.materials if m and m.node_tree
                      for n in m.node_tree.nodes if n.name == "FACE" and n.type == "TEX_IMAGE"), None)
        copies, regions = {}, {}
        for obj in receivers:
            slots = [i for i, s in enumerate(obj.material_slots)
                     if s.material and s.material.name.startswith("GEMINI_HAIR_")]
            if not slots:
                continue
            weights = list(_weights(obj, bvh, lid_z))
            regions[obj.name] = {"vertices": sum(w > 0. for w in weights),
                                 "max_weight": round(max(weights, default=0.), 4)}
            if not any(weights):
                continue
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            _points(obj.data, _WEIGHT, weights)
            for index in slots:
                slot = obj.material_slots[index]
                base = slot.material
                if base not in copies:
                    copies[base] = _through_material(base, paint)
                slot.link = "OBJECT"
                slot.material = copies[base]
        if not copies:
            raise ValueError("No V8 front hair material covers the brow/lash region")
        stats.update(regions=regions, lid_z_mm=round(lid_z * 1000., 3), face_uv_probe=paint is not None,
                     materials=[m.name for m in copies.values()])
        return layer, stats


    def toggle(layer, objects, enabled):
        """Switch both effects for a matched A/B, also after reopening the scene."""
        layer.hide_render = layer.hide_viewport = not enabled
        for obj in objects:
            if obj.type != "MESH" or _WEIGHT not in obj.data.attributes:
                continue
            for slot in obj.material_slots:
                mat = slot.material
                if mat and mat.node_tree and (switch := mat.node_tree.nodes.get(_SWITCH)):
                    switch.outputs[0].default_value = float(enabled)
