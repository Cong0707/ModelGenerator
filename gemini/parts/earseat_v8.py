from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Seat the Gemini cat ears in local rest space, after envelope_v8 and grooming.

    The attachment is the long oblique medial roll, not just the small open end
    of the shell. Solve its depth against the actual head/hair triangles. A single
    Y displacement field carries the lining and all four fans with the shell,
    leaving every front projection, tip, vertex index, UV and weight intact.
    """

    import numpy as np
    from mathutils.bvhtree import BVHTree


    _MARK = "gemini_v8_earseat"
    _HAIR = ("gh_crown", "gh_buns", "gh_curls", "gh_fringe", "gh_face_locks",
             "gh_waves_", "gh_ahoge")


    def _coords(me):
        p = np.empty(3 * len(me.vertices), np.float32)
        me.vertices.foreach_get("co", p)
        return p.reshape(-1, 3).astype(float) * 1000.  # mm


    from common.mesh_io import triangles as _triangles, surface_tree as _tree

    def _rings(p):
        # gemini_ears builds horizontal sections and one terminal apex.
        cuts = np.flatnonzero(np.diff(p[:, 2])) + 1
        if (len(cuts) < 3 or cuts[-1] != len(p)-1 or np.any(np.diff(p[cuts, 2]) <= 0.)
                or np.any(np.diff(cuts) != cuts[0])):
            raise ValueError("Expected the original horizontal cat-ear sections")
        return p[:-1].reshape(len(cuts), -1, 3)


    def _smooth(t):
        t = np.clip(t, 0., 1.)
        return t*t*(3.-2.*t)


    def _solve(shell, surfaces, clearance):
        r = _rings(shell)
        h = r[:, 0, 2]
        inner = np.abs(r[:, :, 0]).min(axis=1)
        width = np.ptp(r[:, :, 0], axis=1)
        if np.any(width <= 0.):
            raise ValueError("Collapsed cat-ear section")

        def weights(x, z):
            dx = np.abs(x) - np.interp(z, h, inner)
            span = np.interp(z, h, width)
            # Preserve the roll cross-section; fade into the bowl and outer edge.
            roll = 1. - _smooth((dx - 4.) / (20. + .32*span))
            curl = (1. - (1. - np.clip(dx/span, 0., 1.))**2.4) * _smooth(1. - (z-h[0])/18.)
            return roll, curl

        def limits(row):
            # First hit along +Y. Convert normal clearance to axial clearance,
            # limiting the correction at a grazing hair silhouette.
            cap = np.full(len(row), 100.)
            for j, (x, y, z) in enumerate(row):
                for tree in surfaces:
                    hit, normal, _, _ = tree.ray_cast((x, -200., z), (0., 1., 0.))
                    if hit is not None:
                        cap[j] = min(cap[j], hit.y - y - clearance/max(.12, abs(normal.y)))
            return cap

        roll, curl = weights(r[:, :, 0], r[:, :, 2])
        raw = np.array([limits(row) for row in r])
        # Tuck the narrow foot back towards the bun, but limit the initial slope
        # as the contact surface changes from bun to crown.
        foot = min(19., np.min(raw.min(axis=1) + 1.36*(h-h[0])))
        outer = curl[0] > .1
        turn = np.clip(np.min((raw[0, outer]-foot)/curl[0, outer]), 0., 6.)
        cap = raw - turn*curl
        # A crossing at the fixed outer lip cannot be solved by stretching the
        # medial roll arbitrarily far. Leave it for the triangle gate to flag.
        bound = np.min(np.where(roll > .01, cap / np.maximum(roll, .01), 100.), axis=1)
        bound = np.minimum(bound, 19. * (1. - _smooth((h-h[0])/35.)))
        bound[0] = min(foot, bound[0])

        # The hair can crest between two consecutive rings. Constrain the
        # interpolated displacement on their connecting edges as well.
        constraints = []
        for i in range(len(h)-1):
            for t in (.2, .4, .6, .8):
                a, b = (1.-t)*roll[i], t*roll[i+1]
                cap = limits((1.-t)*r[i] + t*r[i+1]) - turn*((1.-t)*curl[i] + t*curl[i+1])
                for j in np.flatnonzero((a+b > .01) & (a*bound[i] + b*bound[i+1] > cap)):
                    constraints.append((i, a[j], b[j], cap[j]))

        # Projected smoothing: fit the offset curve, penalizing second differences
        # rather than allowing every contact to kink the neighbouring sections.
        q = bound.copy()
        for _ in range(100):
            d = q[2:] + q[:-2] - 2.*q[1:-1]
            grad = q - bound
            grad[2:] += 2.*d
            grad[:-2] += 2.*d
            grad[1:-1] -= 4.*d
            q = np.minimum(bound, q - .029*grad)
            q[0] = bound[0]
            for i, a, b, cap in constraints:
                excess = a*q[i] + b*q[i+1] - cap
                if excess > 0.:
                    k = excess / (a*a + b*b)
                    q[i] -= k*a
                    q[i+1] -= k*b
        if not np.all(np.isfinite(q)) or np.max(np.abs(q)) > .25 * (h[-1]-h[0]):
            raise ValueError("Groom exceeds available ear-root travel; check overlying locks")

        def bend(p):
            out = p.copy()
            x, y, z = out.T
            w, u = weights(x, z)
            y += w*np.interp(z, h, q, right=0.) + u*turn
            return out
        return bend


    def _write(me, p):
        xyz = (.001*p).astype(np.float32).ravel()
        me.vertices.foreach_set("co", xyz)
        me.update()
        if me.attributes.get("rest"):
            me.attributes["rest"].data.foreach_set("vector", xyz)
        if me.attributes.get("rn"):
            normals = np.empty_like(xyz)
            me.vertices.foreach_get("normal", normals)
            me.attributes["rn"].data.foreach_set("vector", normals)


    def fit(objects):
        """Fit both six-piece ears. Report control-cage triangle hits, not render stats."""
        meshes = {o.name: o for o in objects if o.type == "MESH"}
        parts = {s: [f"gh_ear_{s}_shell", f"gh_ear_{s}_lining",
                     *(f"gh_fur_{s}_fan_{k}" for k in ("back", "mid", "front", "accent"))]
                 for s in ("L", "R")}
        ears = parts["L"] + parts["R"]
        for n in ears:
            o = meshes[n]
            if not o.get("gemini_v8_envelope") or o.data.shape_keys or o.data.users != 1:
                raise ValueError("Expected a private, fitted V8 ear mesh: " + n)
        supports = {n: _tree(_coords(o.data), _triangles(o.data)) for n, o in meshes.items()
                    if n == "head" or n.startswith(_HAIR)}
        base = [supports[n] for n in ("head", "gh_crown", "gh_buns")]
        original = {n: _coords(meshes[n].data) for n in ears}
        faces = {n: _triangles(meshes[n].data) for n in ears}

        def overlaps(coords, *, refresh=False):
            counts = {}
            for n, p in coords.items():
                tree = _tree(p, _triangles(meshes[n].data) if refresh else faces[n])
                counts[n] = {k: len(hits) for k, surface in supports.items()
                             if (hits := tree.overlap(surface))}
            return counts

        before = overlaps(original)
        marked = [bool(meshes[n].get(_MARK)) for n in ears]
        if any(marked) != all(marked):
            raise ValueError("Mixed fitted/unfitted cat-ear parts")
        pending = {}
        if not all(marked):
            for group in parts.values():
                # A distant bang in front of the ear is not its seat. Only include
                # overlying locks if the new groom actually crosses the fitted ear.
                surfaces = list(base)
                for clearance in (.2, .32, .5):
                    bend = _solve(original[group[0]], surfaces, clearance)
                    proposed = {n: bend(original[n]) for n in group}
                    hits = overlaps(proposed)
                    if not any(hits.values()):
                        pending.update(proposed)
                        break
                    for row in hits.values():
                        surfaces.extend(supports[k] for k in row if supports[k] not in surfaces)
                else:
                    raise ValueError(f"Cat-ear seat still intersects: {hits}")
            for n, p in pending.items():
                _write(meshes[n].data, p)
                meshes[n][_MARK] = 1

        final = {n: _coords(meshes[n].data) for n in ears}
        after = overlaps(final, refresh=True)
        if any(after.values()):
            raise ValueError(f"Cat-ear triangles after fitting: {after}")
        roots = {}
        for side, group in parts.items():
            shell = _rings(final[group[0]])
            roots[side] = [round(min(tree.find_nearest(p)[3] for p in row for tree in base), 4)
                           for row in shell]
        return {"tested_against": list(supports), "before": before, "after": after,
                "ring_min_vertex_gap_mm": roots,
                "max_abs_y_change_mm": {n: round(float(np.max(np.abs(final[n][:, 1]-original[n][:, 1]))), 4)
                                        for n in ears}}
