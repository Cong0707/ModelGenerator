from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Local rest-space clearance for the covered V8 bun and side-lock roots.
    Run after waves_v8 and before Ctx.finish. The Drawn modifier uses the ear
    mesh's flat attribute, not the cage positions, so both are physical bounds.
    """

    import numpy as np
    from mathutils.bvhtree import BVHTree


    _MARK = "gemini_v8_scalp"
    _FLOOR = 1.42
    _BAGS = ("gh_buns", "gh_waves_side")


    from common.mesh_io import positions as _positions, triangles as _triangles, surface_tree as _tree

    def _contacts(xyz, faces, surfaces):
        loft = _tree(xyz, faces)
        counts, touched = {}, {}
        for name, tree in surfaces.items():
            pairs = loft.overlap(tree)
            counts[name] = len(pairs)
            if pairs:
                touched[name] = np.unique(faces[[i for i, _ in pairs]])
        return counts, touched


    def _ramp(t):
        t = np.clip(t, 0., 1.)
        return t*t*(3.-2.*t)


    def _offset(rows, surfaces, axis):
        """Translate sections together. Fair the minimum clearance over arc length."""
        need = np.zeros(len(rows))
        for i, row in enumerate(rows):
            if row[:, 2].min() < _FLOOR:
                continue
            for v in row:
                for surface in surfaces:
                    hit, normal, _, d = surface.ray_cast(v + .22*axis, -axis)
                    if hit is not None:
                        margin = .0005 / max(.38, abs(np.dot(normal, axis)))
                        need[i] = max(need[i], .22 - d + margin)
        # The support radius follows the required detour. Use the greater of
        # incident ramps rather than summing offsets where several roots touch.
        mid = rows.mean(axis=1)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
        width = .011 + .85*need.max()
        ramps = 1. - _ramp(np.abs(arc[:, None] - arc[None, :])/width)
        q = np.max(ramps*need[None, :], axis=1)
        for _ in range(8):
            q[1:-1] = np.maximum(need[1:-1], .25*q[:-2] + .5*q[1:-1] + .25*q[2:])
        return q[:, None, None]*axis


    def _clear(rows, bun, scalp, ears, radius):
        side = 1. if rows[0, :, 0].mean() > 0. else -1.
        lateral = np.array([side, 0., 0.])

        def lift(start, span):
            # Taper only across the covered inner lip, never widen the outer roll.
            inner = 1. - _ramp((np.abs(rows[:, :, 0]) - start) / span)
            rows[:] += _offset(rows, [scalp], lateral)*inner[:, :, None]

        if scalp is not None:
            lift(radius - (.0075 if bun else .0045), .014)
        if ears:
            if bun:
                # The short second curl starts just below the upper helix.
                rows += _offset(rows, ears, np.array([0., 0., 1.]))
            else:
                # Slip behind the helix, following the skull back inward rather
                # than swelling the side silhouette or approaching the lobe clip.
                back = np.array([-.268*side, 1., 0.])
                rows += _offset(rows, ears, back/np.linalg.norm(back))
                if scalp is not None:
                    lift(radius - .0045, .011)


    def _adjust(obj, surfaces, radius):
        me = obj.data
        xyz, faces = _positions(me), _triangles(me)
        before, touched = _contacts(xyz, faces, surfaces)
        q = xyz.copy()
        locks = []
        if touched and not obj.get(_MARK):
            if me.users != 1 or me.shape_keys:
                raise ValueError("Expected an unshared, unkeyed hair loft: " + obj.name)
            ha = _positions(me, "ha")
            cuts = np.r_[0, np.flatnonzero(np.diff(ha[:, 1]))+1, len(ha)]
            for index, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
                keys = [k for k, ids in touched.items() if np.any((ids >= lo) & (ids < hi))]
                if not keys:
                    continue
                # ha.y identifies each separate strand and ha.x each closed row.
                split = np.flatnonzero(np.diff(ha[lo:hi, 0])) + 1
                if not len(split) or (hi-lo-1) % split[0]:
                    raise ValueError("Unexpected V8 hair section: " + obj.name)
                rows = q[lo:hi-1].reshape(-1, split[0], 3)
                scalp = surfaces["head"] if "head" in keys else None
                ears = [tree for k, tree in surfaces.items() if k != "head"] if any(k != "head" for k in keys) else []
                _clear(rows, obj.name == "gh_buns", scalp, ears, radius)
                locks.append(index)
            q[xyz[:, 2] < _FLOOR] = xyz[xyz[:, 2] < _FLOOR]
        q = q.astype(np.float32)
        after, _ = _contacts(q, faces, surfaces)
        if any(after.values()):
            raise ValueError(f"Unresolved scalp contact {obj.name}: {after}")
        moved = np.any(xyz != q, axis=1)
        report = {"before": before, "after": after, "locks": locks,
                  "moved": int(moved.sum()),
                  "max_change_mm": round(float(np.linalg.norm(q-xyz, axis=1).max())*1000., 4),
                  "lowest_edit_mm": round(float(xyz[moved, 2].min())*1000., 3) if moved.any() else None}
        return q, report


    def fit(ctx, head, objects):
        """Adjust the two root bags once; counts include both ear bases before Fine."""
        meshes = {o.name: o for o in objects if o.type == "MESH"}
        skull = _positions(head.data)
        surfaces = {"head": _tree(skull, _triangles(head.data))}
        for label in ("ear.L", "ear.R"):
            me = meshes[label].data
            faces = _triangles(me)
            surfaces[label] = _tree(_positions(me), faces)
            if me.attributes.get("flat"):
                surfaces[label + ":flat"] = _tree(_positions(me, "flat"), faces)
        radius = np.max(np.abs(skull[:, 0]))
        # Validate both lofts before committing either. No rig, UV, seed, or guide edits.
        results = {n: _adjust(meshes[n], surfaces, radius) for n in _BAGS}
        for n, (q, report) in results.items():
            if not report["moved"]:
                continue
            obj = meshes[n]
            me = obj.data
            me.vertices.foreach_set("co", q.ravel())
            me.update()
            if me.attributes.get("rest"):
                me.attributes["rest"].data.foreach_set("vector", q.ravel())
            if me.attributes.get("rn"):
                normals = np.empty_like(q)
                me.vertices.foreach_get("normal", normals.ravel())
                me.attributes["rn"].data.foreach_set("vector", normals.ravel())
            obj[_MARK] = 1
        return {n: report for n, (_, report) in results.items()}
