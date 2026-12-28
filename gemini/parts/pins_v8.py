from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Seat the complete V8 star brooch after envelope_v8.fit, before or after binding.
    All measurements are from the supplied local rest cages. Never use the posed
    dependency graph here: the temporary portrait already has a scaled head bone.
    """

    import numpy as np
    from mathutils import Euler
    from mathutils.bvhtree import BVHTree


    _STAR = "gh_star_hairpin"
    _CLIP = "gh_hairpin_clip"
    _HAIR = ("gh_fringe", "gh_curls", "gh_face_locks", "gh_waves_", "gh_crown", "gh_buns", "gh_ahoge")
    _FITTED = "gemini_v8_pins"
    # Contact targets on the control cage in mm, leaving room for Fine and the head scale.
    _GAPS = {_STAR: .73, _STAR + "_small": .81, _STAR + "_small_r": .80, _CLIP: 1.10}
    _GIRDLE = {_STAR + "_gem": 2.45, _STAR + "_small_gem": .86, _STAR + "_small_r_gem": .82}


    def _mesh(me):
        p = np.empty((len(me.vertices), 3), np.float32)
        me.vertices.foreach_get("co", p.ravel())
        me.calc_loop_triangles()
        t = np.empty((len(me.loop_triangles), 3), np.int32)
        me.loop_triangles.foreach_get("vertices", t.ravel())
        return p.astype(float) * 1000., t


    def _surface(hair):
        points, faces = [], []
        offset = 0
        for o in hair:
            p, t = _mesh(o.data)
            points.append(p)
            faces.append(t + offset)
            offset += len(p)
        return BVHTree.FromPolygons(np.vstack(points).tolist(), np.vstack(faces).tolist(), all_triangles=True)


    def _form(name, p):
        """Roll the whole setting around the temple without moving its X/Z outline."""
        if name in _GIRDLE:
            # The long coplanar waist of each cut stone originally sits above the
            # seat. Sink this ring into its own bezel, not the table, back or claws.
            # Plane normals and displacement axes transform differently under the
            # non-uniform scale of the V8 envelope. No dependency on vertex order.
            axis = np.array((.38, -.90, -.10))
            scale = np.array((.88, .847, .875))
            height = p @ (axis / scale)
            belt = np.abs(height - np.median(height)) < .002
            if np.count_nonzero(belt) <= len(p) // 2:
                raise ValueError("Unrecognised crystal cut: " + name)
            p[belt] -= _GIRDLE[name] * (axis * scale) / np.linalg.norm(axis * scale)

        # Shared, gently cambered spring bed, measured from the V8 centre (mm).
        # Wrap the inner points farther forward, relaxing the turn on the bun side.
        # All leaves, wire runs, rivets and faceted fronts follow the same map.
        x, y, z = (p - (88.24, -47.4754, 1633.853)).T
        camber = x*x - np.maximum(x - 9., 0.)**2
        twist = x - np.maximum(x - 15., 0.)**2 / 36.
        p[:, 1] += (7.58 + .098*x + .105*z - .134*y
                    - .00772*camber - .00854*twist*z - .00036*z*z)


    def _close_spring(p):
        """Set the back leaf against the temple, not just the two support wires."""
        # Rotate the spring pack together, leaving the rivets and coil in place
        # relative to the leaves. Ease out along both wires to their star sockets.
        def ease(t):
            u = np.clip(t, 0., 1.)
            return u*u*(3. - 2.*u)

        x, _, z = p.T.copy()
        pivot = np.array((84.55, -38., 1642.15))  # release stud, local mm
        rotation = Euler(np.deg2rad((10.3, 6., -22.4)), "YXZ").to_matrix()
        closed = (p - pivot) @ np.asarray(rotation).T + pivot + (-1.93, 1.29, -.46)
        follow = ease((x - 74.) / 8.) * ease((z - 1616.) / 8.)
        p += (closed - p) * follow[:, None]
        # Turn the short elbows clear of the underside of the back leaf.
        p[:, 0] += .72 * np.clip(1626.3 - z, 0., 1.) * ease((z - 1618.) / 4.)


    def _contact(tree, p, t, outside):
        # Include the spans, rather than fitting just the tips of the gold wires.
        a, b, c = p[t].transpose(1, 0, 2)
        cloud = np.vstack((p, (a+b+c)/3., (a+b)/2., (b+c)/2., (c+a)/2.))
        if outside:
            # The nearest surface can be an inner bang when starting *inside* a
            # lock. Establish the front sheet first, independent of face winding.
            ray = tree.ray_cast
            def gap(x, y, z):
                hit, normal, _, _ = ray((x, -150., z), (0., 1., 0.), 160.)
                return (hit.y - y) * max(.57, abs(normal.y)) if hit else float("inf")
            distances = [gap(*v) for v in cloud.tolist()]
        else:
            nearest = tree.find_nearest
            distances = [d if d is not None else 4. for d in (nearest(v, 4.)[3] for v in cloud.tolist())]
        i = np.argmin(distances)
        point = cloud[i]
        normal = tree.find_nearest(point)[1]
        return point[[0, 2]], float(distances[i]), max(.57, abs(normal.y))


    def _influence(xz, seats):
        # One continuous depth correction across both ends of each mounting wire.
        d2 = np.sum((xz[:, None, :] - seats[None, :, :])**2, axis=2)
        return np.exp(-d2 / (2.*18.**2))


    def fit(objects):
        """Re-seat only the pin meshes; return JSON-safe control-cage diagnostics."""
        items = sorted((o for o in objects if o.type == "MESH"), key=lambda o: o.name)
        pins = [o for o in items if o.name.startswith((_STAR, _CLIP))]
        if not pins or all(o.get(_FITTED) for o in pins):
            return {}
        hair = [o for o in items if o.name.startswith(_HAIR)]
        if not hair or any(o.get(_FITTED) or o.data.shape_keys for o in pins):
            raise ValueError("V8 pins require the complete unfitted setting and hair cages")
        tree = _surface(hair)
        parts = {}
        for o in pins:
            p, t = _mesh(o.data)
            _form(o.name.split(".")[0], p)
            parts[o.name] = p, t

        anchors = [k for k in parts if k.split(".")[0] in _GAPS]
        targets = np.array([_GAPS[k.split(".")[0]] for k in anchors])
        if len(anchors) < len(_GAPS):
            raise ValueError("Missing main star, satellite or spring clip")
        for step in range(5):
            contacts = [_contact(tree, *parts[k], outside=step == 0) for k in anchors]
            seats, gaps, slope = map(np.asarray, zip(*contacts))
            dy = (gaps - targets) / slope
            if not np.isfinite(dy).all():
                raise ValueError("No outer hair under a V8 pin mount")
            if np.max(np.abs(dy)) < .09:
                break
            coeff = np.linalg.solve(_influence(seats, seats) + .03*np.eye(len(seats)), dy)
            for p, _ in parts.values():
                p[:, 1] += _influence(p[:, [0, 2]], seats) @ coeff

        for name, (p, _) in parts.items():
            if name.startswith(_CLIP):
                _close_spring(p)

        # Validate before committing. These are contact samples, not a substitute
        # for the assembly audit on evaluated triangles and the render-level hair.
        gaps = {}
        for name, (p, t) in parts.items():
            bvh = BVHTree.FromPolygons(p.tolist(), t.tolist(), all_triangles=True)
            gap = _contact(tree, p, t, outside=False)[1]
            if tree.overlap(bvh) or gap < .5 or gap > 1.8:
                raise ValueError(f"V8 pin seating failed on {name}: {gap:.4f} mm")
            gaps[name] = round(gap, 4)

        for o in pins:
            me = o.data
            if me.users > 1:
                me = o.data = me.copy()
            co = (parts[o.name][0] * .001).astype(np.float32).ravel()
            me.vertices.foreach_set("co", co)
            me.update()
            # In the unbound build Ctx.finish creates these from the final cages.
            if me.attributes.get("rest"):
                me.attributes["rest"].data.foreach_set("vector", co)
            if me.attributes.get("rn"):
                n = np.empty_like(co)
                me.vertices.foreach_get("normal", n)
                me.attributes["rn"].data.foreach_set("vector", n)
            o[_FITTED] = 1
        return {"hair_meshes": len(hair), "sampled_cage_gap_mm": gaps}
