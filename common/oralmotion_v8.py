"""Project lip seams, opening, enamel and tongue onto the animated mouth bed."""
from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    import bpy
    import numpy as np
    from mathutils.bvhtree import BVHTree

    from common import toon
    from common.design import section
    from common.face_v8 import MOUTH_Z, ORAL_COLS, ORAL_ROWS
    from common.posekeys_v8 import follow, morph

    _MOTION = section("oralmotion_v8")
    _SEAMS = _MOTION["seams"]
    _OPEN = _MOTION["openings"]
    _POSES = _MOTION["poses"]
    _PUFF = _MOTION["puff_key"]
    _JAW = _MOTION["jaw_reference"]

    # Measurements below are mm from the seam under the philtrum.  The template
    # axes run left to right and lower to upper, as in face_v8._oral.
    _U, _V = np.meshgrid(np.linspace(-1., 1., ORAL_COLS), np.linspace(0., 1., ORAL_ROWS))
    _ORIGIN = np.array([0., 0., MOUTH_Z])


    def check_sheet(offered):
        """Check the entire sheet before adding any keys or driver curves."""
        names = [entry.pose for entry in offered]
        if (not names or names[0] != _MOTION["rest"] or len(names) != len(_POSES)
                or set(names) != set(_POSES) or _POSES[names[0]] != ({}, 0.)):
            raise ValueError(f"Incompatible oral expression sheet: {names}")
        if _PUFF not in _SEAMS or _JAW not in _OPEN or _OPEN[_JAW][1] <= 0.:
            raise ValueError("Missing cheek or jaw reference pose")
        known = _SEAMS.keys() | _OPEN.keys()
        for key, (weights, lift) in _POSES.items():
            if weights.keys() - known or not np.isfinite([lift, *weights.values()]).all():
                raise ValueError(f"Invalid oral mix: {key}")
        for key in _OPEN:
            if not any(weights.get(key) == 1. for weights, _ in _POSES.values()):
                raise ValueError(f"Opening requires a full pose: {key}")


    def _smooth(a, b, x):
        t = np.clip((x - a) / (b - a), 0., 1.)
        return t*t*(3. - 2.*t)


    def _muscles(p):
        """Compact fields end below the eye stack and ahead of the neck seat."""
        x, y, z = p.T
        ax = np.abs(x)
        front = _smooth(9., -24., y)

        # The chin swings down and back. Recess the central oral bed, leaving a
        # narrow upper roll and a softer lower roll in the continuous face itself.
        jaw = front * _smooth(43., 11., ax) * _smooth(-1., -20., z)
        bowl = front * _smooth(15., 1., ax)
        depth, height, offset = _MOTION["lip_bed"]
        bed = depth * _smooth(height, 1., np.abs(z + offset))
        (a, az, aw), (b, bz, bw) = _MOTION["rolls"]
        rolls = a*np.exp(-((z - az)/aw)**2) + b*np.exp(-((z - bz)/bw)**2)
        dy, dz = _MOTION["jaw_motion"]
        part = np.column_stack((np.zeros_like(x), dy*jaw + bowl*(bed - rolls), dz*jaw))

        # Keep the central seam fixed when mixing closed smiles. This also stops
        # a raised cheek from pushing through a separately bound lower eyelid.
        lift = front * _smooth(16., 28., ax) * _smooth(54., 36., ax)
        lift *= _smooth(24., 5., z) * _smooth(-12., 3., z)
        dx, dy, dz = _MOTION["cheek_motion"]
        smile = np.column_stack((dx*np.sign(x)*lift, dy*lift, dz*lift))

        # Air pushes round the sides of the face as well as forward, with a
        # smaller pressure roll at the lip purse. Carry it round the silhouette.
        air = _smooth(18., -16., y) * _smooth(11., 36., ax) * _smooth(63., 47., ax)
        air *= _smooth(-21., 1., z) * _smooth(24., 3., z) * (1. - .06*(x < 0.))
        purse = front * _smooth(10., 0., ax) * _smooth(5., .4, np.abs(z))
        dx, dy, inward, dz = _MOTION["puff_motion"]
        puff = np.column_stack((dx*np.sign(x)*air, dy*air + inward*purse, dz*air))
        return part, smile, puff


    def _surface(mesh, p):
        """Only anterior triangles near the lips, remapped once for all poses."""
        mesh.calc_loop_triangles()
        tris = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris.ravel())
        x, y, z = p.T
        region = (np.abs(x) < 22.) & (np.abs(z) < 16.) & (y < -40.)
        tris = tris[region[tris].all(axis=1)]
        ids, index = np.unique(tris, return_inverse=True)
        faces = index.reshape(-1, 3).tolist()

        def project(coords):
            tree = BVHTree.FromPolygons(coords[ids].tolist(), faces, all_triangles=True)

            def place(x, z, relief):
                ys = []
                for xx, zz in zip(x.flat, z.flat, strict=True):
                    hit = tree.ray_cast((float(xx), -100., float(zz)), (0., 1., 0.), 80.)[0]
                    if hit is None:
                        raise ValueError(f"Missing V8 lip bed at {xx:.3f}, {zz:.3f} mm")
                    ys.append(hit.y)
                y = np.asarray(ys) - relief.ravel()
                return np.column_stack((x.ravel(), y, z.ravel()))*.001 + _ORIGIN
            return place
        return project


    def _seam(place, form, *, skew=0.):
        """One projected closed ribbon for both the resting lip and all its targets."""
        from common.expression_menu import rest_curve
        u, v = _U, 2.*_V - 1.
        a = np.abs(u)
        x, z = rest_curve(u, form, skew)
        base, gain = form.get("width", _MOTION["seam_width"])
        if min(form["span"], base, base + gain) <= 0.:
            raise ValueError("The lip requires a positive half-span and stroke width")
        depth, bevel = _MOTION["seam_relief"]
        stroke = (base + gain*a) * (.10 + .90*_smooth(1., .90, a))
        return place(x, z + .5*stroke*v, depth + bevel*stroke*(1. - v*v))


    def _resting_lip(oral, place):
        """Seat the mouth before Basis is created. Teeth and tongue stay behind the skin."""
        from common.top_geo import apply_mm
        if oral.data.shape_keys is not None:
            raise ValueError("Resting lip must precede the oral shape keys")
        params = section("expressions")
        state = params["smile_rest" if params["default_smile"] else "calm_rest"]

        def project(x, z, relief):
            oral["v8_min_gap_mm"] = float(relief.min())
            oral["v8_max_gap_mm"] = float(relief.max())
            return place(x, z, relief)

        target = _seam(project, _MOTION["rest_seam"], skew=state.get("mouth_skew", 0.))
        if not np.isfinite(target).all():
            raise ValueError("Non-finite resting lip coordinates")
        # Ctx.finish created rest and rn already. Update both along with the mesh.
        apply_mm(oral.data, target*1000.)


    def _aperture(place, name):
        span, opening, centre, lift, power, enamel, tongue = _OPEN[name]
        u, v = np.sin(1.54*_U), _V
        dome = (1. - u*u)**.5

        def edges(t):
            axis = centre + lift*(.80*t*t + .20*t**4)
            half = .5*opening*(1. - t*t)**power
            return axis - half, axis + half

        lo, hi = edges(u)
        # Taper relief along with local height: constant depth on a vanishing
        # cross-section would turn the last few faces away in three-quarter view.
        pocket = place(span*u, lo + v*(hi - lo), .115 + .065*(2.*v - 1.)**2*dome**(2.*power))

        def setback(at, channel, thickness, share):
            # A small aperture cannot accommodate a full-size gingival margin.
            # Scale each whole arc, not the individual columns or the inserts.
            bottom, top = edges(at)
            offset, arch = _MOTION[channel]
            margin = offset + arch*u*u
            available = share*(top-bottom) - thickness
            if np.min(available) <= 0. or np.min(margin) <= 0.:
                raise ValueError(f"Incompatible aperture and insert: {name} / {channel}")
            return margin*min(1., float(np.min(available/margin)))

        # Leave at least 12% clear between the complete dental and tongue curves.
        t = (.83 if lift > 3. else .67)*u
        height = opening*enamel*dome
        root = edges(t)[1] - setback(t, "dental_arc", height, .42)
        teeth = place(span*t, root - height*(1. - v), .335 + .075*dome**2*4.*v*(1. - v))

        t = (.52 if lift > 3. else .70)*u
        # Leave a finite edge loop at the ends even on the narrow smile.
        height = opening*tongue*dome**2.20 + .10*(.18 + .82*dome)
        floor = edges(t)[0] + setback(t, "tongue_floor", height, .46)
        tip = place(span*t, floor + v*height, .34 + .11*dome**2.20*4.*v*(1. - v))
        return pocket, teeth, tip


    def _ink(mat, closed, control):
        """Follow the existing pocket UVs, never the camera-offset facial atlas."""
        nt = mat.node_tree
        shader = next(n for n in nt.nodes if n.type == "GROUP" and "Base" in n.inputs)
        uv = nt.nodes.new("ShaderNodeTexCoord")
        axes = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(uv.outputs["UV"], axes.inputs[0])
        seam = toon.color_ramp(nt, axes.outputs["X"], _MOTION["seam_colors"])
        depth = toon.color_ramp(nt, axes.outputs["Y"], _MOTION["depth_colors"])

        def mix(label):
            node = nt.nodes.new("ShaderNodeMix")
            node.data_type = "RGBA"
            node.label = label
            return node

        paint = mix("V8 · inner mouth / closed seam")
        nt.links.new(depth, paint.inputs[6])
        nt.links.new(seam, paint.inputs[7])
        paint.inputs[0].default_value = closed[0]
        follow(paint.inputs[0], "default_value", closed, *control)
        tint = mix("V8 · oral shade")
        tint.blend_type = "MULTIPLY"
        tint.inputs[0].default_value = 1.
        tint.inputs[7].default_value = _MOTION["tint"]
        nt.links.new(paint.outputs[2], tint.inputs[6])
        # The resting ribbon has its own gradient on the actual geometry.
        for channel, node in (("Base", paint), ("Shade", tint)):
            socket = shader.inputs[channel]
            if socket.is_linked:
                raise ValueError(f"Already driven: {mat.name}/{channel}")
            nt.links.new(node.outputs[2], socket)


    def bind(menu, path, first, offered):
        """Bind directly on the approved standard pose. Never install a second menu."""
        poses = [_POSES[entry.pose] for entry in offered]
        control = menu, path, first
        parts = ("head", "head_oral", "head_teeth", "head_tongue")
        head, oral, teeth, tongue = (bpy.data.objects[n] for n in parts)
        for part in oral, teeth, tongue:
            if len(part.data.vertices) != _U.size:
                raise ValueError(f"Unexpected V8 pocket grid: {part.name}")

        weights = {n: [pose.get(n, 0.) for pose, _ in poses] for n in (*_SEAMS, *_OPEN)}
        closed = [float(not any(pose.get(name, 0.) for name in _OPEN)) for pose, _ in poses]
        lifts = [lift for _, lift in poses]
        jaw = [sum(_OPEN[n][1] * pose.get(n, 0.) for n in _OPEN) / _OPEN[_JAW][1] for pose, _ in poses]
        raw = np.empty((len(head.data.vertices), 3), np.float32)
        head.data.vertices.foreach_get("co", raw.ravel())
        p = (raw - _ORIGIN)*1000.
        parting, smile, puff = _muscles(p)
        for name, delta, values in (("Jaw", parting, jaw), ("Cheek lift", smile, lifts),
                                    ("Puff", puff, weights[_PUFF])):
            morph(head, "V8 Mouth · " + name, (p + delta)*.001 + _ORIGIN, values, *control)

        project = _surface(head.data, p)
        rest = project(p)
        _resting_lip(oral, rest)
        for name, params in _SEAMS.items():
            place = project(p + puff) if name == _PUFF else rest
            form = dict(zip(("span", "centre", "rise", "tilt", "ripple"), params, strict=True))
            morph(oral, "V8 Lip · " + name, _seam(place, form), weights[name], *control)
        for name in _OPEN:
            i = weights[name].index(1.)
            place = project(p + jaw[i]*parting + lifts[i]*smile)
            for obj, coords in zip((oral, teeth, tongue), _aperture(place, name), strict=True):
                morph(obj, "V8 Mouth · " + name, coords, weights[name], *control)
        _ink(oral.active_material, closed, control)
