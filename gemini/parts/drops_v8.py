from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini V8: clip both drops to the actual lobes, after the portrait envelope.

    All construction below is in local rest millimetres. Only the U-shaped clips are new;
    the chain, both caps, pearl, gold setting and cut crystal retain their mesh data,
    islands, UVs and skinning.  Neither the human ear nor the hair is edited here.
    """

    import math

    from . import jewels_v6 as jv

    from mathutils.bvhtree import BVHTree
    import numpy as np


    def _points(mesh, attr=None):
        a = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        if attr is None:
            mesh.vertices.foreach_get("co", a)
        else:
            attr.data.foreach_get("vector", a)
        return a.reshape(-1, 3).astype(float) * 1000.0


    def _place(obj, points):
        mesh = obj.data
        if mesh.users > 1:
            mesh = obj.data = mesh.copy()
        if mesh.shape_keys or len(mesh.vertices) != len(points):
            raise ValueError("Unexpected jewellery topology: " + obj.name)
        co = (points * 0.001).astype(np.float32).ravel()
        mesh.vertices.foreach_set("co", co)
        mesh.update()
        # In a mounted portrait these already exist; for a fresh Ctx, finish()
        # will also read the fitted positions. The new clips need both in either path.
        normals = np.empty_like(co)
        mesh.vertices.foreach_get("normal", normals)
        for name, values in (("rest", co), ("rn", normals)):
            field = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT_VECTOR", "POINT")
            field.data.foreach_set("vector", values)
        obj["gemini_v8_envelope"] = 1


    def _triangles(mesh):
        mesh.calc_loop_triangles()
        ids = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", ids)
        return ids.reshape(-1, 3)


    def _lobe(ear, side):
        # The Drawn modifier substitutes a second ear shape at render time.
        # Keep both signed surfaces: the right clip must query the right lobe.
        mesh = ear.data
        faces = _triangles(mesh).tolist()
        cage = _points(mesh)
        surfaces = [cage]
        if (flat := mesh.attributes.get("flat")) is not None:
            surfaces.append(_points(mesh, flat))
        lows, layers = [], []
        for p in surfaces:
            q = p * (side, 1, 1)
            lows.append(q[q[:, 2].argmin()])
            layers.append((BVHTree.FromPolygons(p.tolist(), faces, all_triangles=True), float(q[:, 0].max()) + 1))
        return np.array(lows), layers


    def _jaw_bounds(side, layers, y, z):
        # Measure the union of the two ear contours at the lip of the cuff.
        spans = []
        for tree, far in layers:
            for dy, dz in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                inner = tree.ray_cast((0, y + dy, z + dz), (side, 0, 0))[0]
                outer = tree.ray_cast((side * far, y + dy, z + dz), (-side, 0, 0))[0]
                if inner is None or outer is None or side * (outer.x - inner.x) < 1.5:
                    return None
                spans.append((side * inner.x, side * outer.x))
        return min(a for a, _ in spans), max(b for _, b in spans)

    _WIRE = 0.34
    _SEAM = 0.008
    _HAIR = ("gh_crown", "gh_waves_", "gh_curls", "gh_face_locks", "gh_buns", "gh_fringe")


    def _wire_uv(profile, sides):
        # One longitudinal seam in loop space, and two separate closing discs.
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
        v = 0.02 + 0.80 * arc / arc[-1]
        uv = []
        for lo, hi in zip(v[:-1], v[1:], strict=True):
            for j in range(sides):
                a, b = j / sides, (j + 1) / sides
                uv.extend(((a, lo), (b, lo), (b, hi), (a, hi)))
        for j in range(sides):
            for x, sign in ((0.25, -1), (0.75, 1)):
                uv.append((x, 0.91))
                for i in ((j + 1, j) if sign < 0 else (j, j + 1)):
                    t = math.tau * i / sides
                    uv.append((x + 0.065 * math.cos(t), 0.91 + sign * 0.065 * math.sin(t)))
        return np.array(uv)


    def _post(side, x, y, z, inner, outer, lows):
        # Return over the inside lip, pass through the first oval *below* the
        # lobe, then sweep under both contact saddles and up to the gold stud.
        # Keep the 15 x 16 wire topology for an existing bound head too.
        a, b = sorted((lows[0, 0], lows[-1, 0]))
        if b - a < 1.0:
            a, b = a - 0.6, b + 0.6
        profile = np.array((
            (inner - 0.38, 3.35, 0.34), (inner - 0.57, 3.35, 0.74),
            (inner - 1.15, 3.27, 0.76), (x - 1.64, 1.75, 0.52),
            (x - 1.36, 0.53, 0.38), (x - 0.77, 0.0, _WIRE),
            (x + 0.08, 0.0, _WIRE), (a, 0.0, _WIRE), (b, 0.0, _WIRE),
            (outer - 0.4, 0.0, _WIRE), (outer + 0.52, 0.25, 0.38),
            (outer + 1.10, 0.95, 0.42), (outer + 1.38, 1.76, 0.49),
            (outer + 1.40, 2.48, 0.55), (outer + 1.40, 2.76, 0.70),
        ))
        axis = [(side * u, y, z + h) for u, h, _ in profile]
        sides = 16
        vertices, faces, _, _ = jv.tube_path(axis, profile[:, 2], sides=sides)
        bands = [jv.POLISH if i in (0, 1, 3, 4, 11, 12) else jv.DEEP if i == 2 else jv.GOLD
                 for i in range(len(profile) - 1)]
        slots = np.r_[np.repeat(bands, sides), np.full(2 * sides, jv.GOLD)]
        return vertices, faces, slots, _wire_uv(profile, sides), np.array(axis[-1])


    def _findings(side, x, y, z, seat, pearl, refit):
        # Preserve the 8 V6 islands and their original vertex order. The old
        # stud now crowns the outside jaw; the 5 ovals carry the hanging load.
        stud = jv.ellipsoid(seat + (0, 0, 1.16 + _SEAM), (0.96, 1.25, 1.16), nseg=12, nring=6)[0]
        chain = [stud]
        top = z + _WIRE + 0.035
        for rx, rz, wire, count, angle in (
            (1.04, 1.42, 0.31, 24, 90), (1.16, 1.93, 0.32, 26, 12),
            (1.12, 1.81, 0.32, 26, 105), (1.08, 1.70, 0.31, 26, 21),
            (1.01, 1.40, 0.31, 24, 109),
        ):
            a = math.radians(angle)
            normal = (side * math.sin(a), -math.cos(a), 0.0)
            mid = top - (rz - wire)
            chain.append(jv.ellipse_torus((side * x, y, mid), rx, rz, wire, normal=normal,
                                           seg_major=count, seg_minor=8)[0])
            top = mid - (rz - wire) + 0.035
        # The two gold bead caps sit on the pearl poles. Below the last link
        # use its actual lowest surface, not a guessed bounding-box height.
        cap_h = 0.57
        upper = chain[-1][:, 2].min() - _SEAM - cap_h
        center = np.array((side * x, y, upper - cap_h - _SEAM))
        pearl = center + (pearl - pearl[pearl[:, 2].argmax()]) * (1.0 if refit else 0.83)
        lower = pearl[:, 2].min() - _SEAM - cap_h
        for h in (upper, lower):
            chain.append(jv.ellipsoid((side * x, y, h), (0.90, 0.90, cap_h), nseg=10, nring=5)[0])
        tip = np.array((side * x, y, lower - cap_h - _SEAM))
        return np.vstack(chain), pearl, tip


    def _pendant(side, rim, core, tip, refit):
        # Keep the setting and crystal in the same frame. Turn the face toward
        # the ear-side view as in the turnaround and hang it by the actual top tip.
        a = side * math.radians(45.0)
        c, s = math.cos(a), math.sin(a)
        rotation = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
        pivot = rim[rim[:, 2].argmax()]
        if refit:
            return [tip + (v - pivot) for v in (rim, core)]
        return [tip + 1.14 * (v - pivot) @ rotation.T for v in (rim, core)]


    def _surroundings(head, meshes, low):
        # Crop only by triangle bounds; a crowded hair lock can cross the window
        # even when its station vertices lie on either side of it.
        verts, faces = [], []
        back = low[1]
        neighbours = [o for o in meshes if o.name in ("neck", "head_caster") or o.name.startswith(_HAIR)]
        for obj in [head, *neighbours]:
            points = _points(obj.data)
            if points[:, 2].min() > low[2] + 10 or points[:, 1].min() > back + 18:
                continue
            triangles = _triangles(obj.data)
            q = points[triangles]
            outside = ((q[:, :, 2].min(axis=1) > low[2] + 10) | (q[:, :, 2].max(axis=1) < low[2] - 50) |
                       (q[:, :, 1].min(axis=1) > back + 18) | (q[:, :, 1].max(axis=1) < back - 18))
            ids, inverse = np.unique(triangles[~outside].ravel(), return_inverse=True)
            faces.extend((inverse.reshape(-1, 3) + len(verts)).tolist())
            verts.extend(points[ids].tolist())
        return BVHTree.FromPolygons(verts, faces, all_triangles=True)


    def _candidate(side, ears, original, parts, space, y, height, refit):
        lows, layers = ears
        # The two low points differ by about 6 mm in X but only microns in Z.
        # Support both at the same time without cutting or flattening either ear.
        bottom = float(lows[:, 2].min())
        bounds = _jaw_bounds(side, layers, y, bottom + height)
        if bounds is None:
            return None
        inner, outer = bounds
        x, z = lows[0, 0] - 4.30, bottom - _WIRE - 0.06
        post = _post(side, x, y, z, inner, outer, lows)
        chain, pearl, tip = _findings(side, x, y, z, post[4], original[0], refit)
        rim, core = _pendant(side, original[1], original[2], tip, refit)
        points = (chain, pearl, rim, core)
        nearest = min(space.find_nearest(v)[3] for v in np.vstack((*points, post[0])))
        if nearest < 1.0:
            return None
        # Distance samples alone would miss a strand passing through the cuff.
        clip_tree = BVHTree.FromPolygons(post[0].tolist(), post[1])
        seats = [min(ear.find_nearest(v)[3] for v in post[0]) for ear, _ in layers]
        if clip_tree.overlap(space) or any(clip_tree.overlap(ear) for ear, _ in layers):
            return None
        if not all(0.005 <= gap <= 0.14 for gap in seats):
            return None
        for obj, coords in zip(parts, points, strict=True):
            surface = BVHTree.FromPolygons(coords.tolist(), _triangles(obj.data).tolist(), all_triangles=True)
            if surface.overlap(space) or any(surface.overlap(ear) for ear, _ in layers):
                return None
        stats = {"hanger_mm": [round(float(v), 3) for v in (side * x, y, z)],
                 "lobe_cage_and_flat_gap_mm": [round(v, 4) for v in seats],
                 "star_bottom_mm": round(float(rim[:, 2].min()), 3),
                 "surroundings_sample_mm": round(nearest, 3)}
        return points, post, stats

    def fit(ctx, head, objects):
        """Fit the L/R drops in post-envelope rest space, before binding any new meshes."""
        meshes = {o.name: o for o in objects if o.type == "MESH"}
        sides = ((1, "L"), (-1, "R"))
        parts, source, ears = {}, {}, {}
        for side, label in sides:
            prefix = f"gh_earring_{label}_"
            parts[label] = [meshes[prefix + k] for k in ("chain", "pearl", "star", "star_gem")]
            source[label] = [_points(o.data) for o in parts[label][1:]]
            ears[label] = _lobe(meshes["ear." + label], side)
        if all(parts[k][0].get("gemini_v8_drops") == 2 for _, k in sides):
            return {"already_fitted": True}
        # A mounted first-pass drop already has the rotated gem and scaled pearl.
        # Re-seat its bound 15-ring fitting rather than duplicating or re-binding it.
        refit = {k: bool(parts[k][0].get("gemini_v8_drops")) for _, k in sides}
        low = np.vstack([v[0] for v in ears.values()]).mean(axis=0)
        space = _surroundings(head, meshes.values(), low)
        for dy, dz in ((0.0, 2.9), (0.15, 3.0), (-0.15, 3.1), (0.30, 3.7), (-0.3, 4.1)):
            picks = {k: _candidate(s, ears[k], source[k], parts[k], space, low[1] + dy, dz, refit[k])
                     for s, k in sides}
            if all(picks.values()):
                break
        else:
            raise ValueError("No clear bilateral ear cuff route at the lobes")

        report = {}
        for _, label in sides:
            points, (wire, faces, slots, uv, _), stats = picks[label]
            for obj, coords in zip(parts[label], points, strict=True):
                _place(obj, coords)
            chain = parts[label][0]
            name = f"gh_earring_{label}_post"
            post = meshes.get(name)
            if post is None:
                post = ctx.mesh(name=name, v=wire * 0.001, fs=faces, mats=list(chain.data.materials),
                                weights="head", mat_idx=slots, uv=uv, outline=0.0, fine=0, normals="auto")
            _place(post, wire)
            if refit[label]:
                post.data.polygons.foreach_set("material_index", slots.astype(np.int32))
                post.data.uv_layers.active.data.foreach_set("uv", uv.astype(np.float32).ravel())
            chain["gemini_v8_drops"] = 2
            report[label] = {**stats, "post": post.name}
        return report
