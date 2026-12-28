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


    def _seam(place, params):
        span, centre, rise, tilt, ripple = params
        u, v = _U, 2.*_V - 1.
        a = np.abs(u)
        z = centre + rise*(.79*u*u + .21*u**4) + tilt*u
        z += ripple * (1. - u*u) * np.cos(2.*np.pi*u)
        # A continuous line, heavier near each corner and tapered at the very tip.
        base, gain = _MOTION["seam_width"]
        depth, bevel = _MOTION["seam_relief"]
        width = (base + gain*a) * (.10 + .90*_smooth(1., .90, a))
        return place(span*u, z + .5*width*v, depth + bevel*width*(1. - v*v))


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

        # Round the dental arc into the corners rather than drawing a white bar
        # across the aperture. Both inserts stop short of the actual lip contour.
        t = (.83 if lift > 3. else .67)*u
        offset, arch = _MOTION["dental_arc"]
        root = edges(t)[1] - offset - arch*u*u
        z = root - opening*enamel*(1. - v)*dome
        teeth = place(span*t, z, .335 + .075*dome**2*4.*v*(1. - v))

        t = (.52 if lift > 3. else .70)*u
        offset, arch = _MOTION["tongue_floor"]
        floor = edges(t)[0] + offset + arch*u*u
        z = floor + v*opening*tongue*dome**2.20
        # Leave a finite edge loop at the ends even on the narrow smile.
        z += .10*v*(.18 + .82*dome)
        tip = place(span*t, z, .34 + .11*dome**2.20*4.*v*(1. - v))
        return pocket, teeth, tip


    def _ink(mat, active, closed, control):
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
        paint.inputs[0].default_value = 0.
        follow(paint.inputs[0], "default_value", closed, *control)
        tint = mix("V8 · oral shade")
        tint.blend_type = "MULTIPLY"
        tint.inputs[0].default_value = 1.
        tint.inputs[7].default_value = _MOTION["tint"]
        nt.links.new(paint.outputs[2], tint.inputs[6])
        # At zero the original two shader colours pass through unchanged.
        enabled = nt.nodes.new("ShaderNodeValue")
        enabled.label = "V8 · oral relief"
        enabled.outputs[0].default_value = 0.
        follow(enabled.outputs[0], "default_value", active, *control)
        for channel, node in (("Base", paint), ("Shade", tint)):
            socket = shader.inputs[channel]
            if socket.is_linked:
                raise ValueError(f"Already driven: {mat.name}/{channel}")
            blend = mix("V8 · " + channel)
            blend.inputs[6].default_value = socket.default_value[:]
            nt.links.new(enabled.outputs[0], blend.inputs[0])
            nt.links.new(node.outputs[2], blend.inputs[7])
            nt.links.new(blend.outputs[2], socket)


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
        active = [float(bool(pose)) for pose, _ in poses]
        closed = [float(bool(pose.keys() & _SEAMS.keys())) for pose, _ in poses]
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
        for name, params in _SEAMS.items():
            place = project(p + puff) if name == _PUFF else rest
            morph(oral, "V8 Lip · " + name, _seam(place, params), weights[name], *control)
        for name in _OPEN:
            i = weights[name].index(1.)
            place = project(p + jaw[i]*parting + lifts[i]*smile)
            for obj, coords in zip((oral, teeth, tongue), _aperture(place, name), strict=True):
                morph(obj, "V8 Mouth · " + name, coords, weights[name], *control)
        _ink(oral.active_material, active, closed, control)
