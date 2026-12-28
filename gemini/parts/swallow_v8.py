from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Drape Gemini's broad swallowtails and carry their own star pendants.

    Run before ribbons_v8.fit in local bind space. Only two of the nine thread
    islands belong to these panels; no topology, weights or shared shaders change.
    """

    from collections.abc import Mapping
    from math import cos, radians, sin

    import numpy as np
    from mathutils import Vector

    from .ribbons_v8 import _refresh, _wire


    _N = 53
    _BAIL = 28
    _UP = Vector((0., 0., 1.))


    def _ease(t, lo, hi):
        u = np.clip((t - lo) / (hi - lo), 0., 1.)
        return u*u*(3. - 2.*u)


    def _drape(mesh, side):
        # gemini_skirt._cloth: two 53 x 53 grids, outer edge to inner hem.
        # Shape the median in millimetres; the first rows stay sewn to the waist.
        if len(mesh.vertices) != 2 * _N**2 or len(mesh.polygons) != 2 * (_N - 1)**2:
            raise ValueError("Unexpected swallowtail topology: " + mesh.name)
        pts = np.empty((2, _N, _N, 3), np.float32)
        mesh.vertices.foreach_get("co", pts.ravel())
        cloth = pts.astype(float)*1000.
        center = (cloth[0] + cloth[1])*.5
        # _cloth placed the R backing outboard of the decorated face. Put the
        # outward winding on the outside without moving the seam as a pair.
        layer = (cloth[0] - cloth[1])*(.5*side)
        u, v = np.meshgrid(np.linspace(0., 1., _N), np.linspace(0., 1., _N))
        # The right bias used to lean forward into the cuff. Swing the free
        # edge behind it, dying away across the panel well before the back chain.
        if side < 0:
            center[..., 1] += 24.*_ease(v, .10, .30)*(1. - _ease(u, 0., .54))

        # The old shell has sharp ruffle imprints along the upper cross-grain.
        # Relax only that band before extracting the sleeve-side tangent.
        soft = .25*_ease(v[:, 1:-1], .10, .24)[..., None]
        for _ in range(12):
            center[:, 1:-1] += soft*(center[:, :-2] + center[:, 2:] - 2.*center[:, 1:-1])

        # The drawing has a broad diagonal hem, not a cone pinched to a point.
        # Curved cross-sections open below the sleeve, then curl into the hem.
        t = np.clip((v - .32)/.68, 0., 1.)
        release = _ease(v, .29, .60)
        return_fold = _ease(t, .31, 1.)
        outer = 252. + 31.*t + 13.*np.sin(np.pi*t**1.5)**2
        inner = 85. + 68.*t + 5.*t*t
        x = outer*(1. - u) + inner*u + 5.*np.sin(np.pi*u)
        edge = 67. + (43. if side > 0 else -66.)*return_fold
        back = 171. + 20.*np.sin(np.pi*t) - (72. if side > 0 else 139.)*return_fold
        bow = 21.*np.sin(np.pi*u) * (1. - .58*t)
        fold = (6. + 5.*t)*np.sin(np.pi*(2.85*u + .48*t))
        y = edge*(1. - u) + back*u + bow + fold
        if side < 0:
            # Roll the leading corner behind the descending comet. End the
            # turn above the gold bail so its anchor stays on the original bias.
            y += 95.*return_fold*(1. - _ease(u, 0., .53))
        hem = 765. - 137.*u**1.6 - 3.*side + 4.*np.sin(2.*np.pi*u)
        z = 1069.*(1. - v) + hem*v
        target = np.stack((side*x, y, z), axis=-1)
        # Loft from the last fitted rows to the free fall, matching the end
        # tangents so the gathered skirt profile does not kink the wide silk.
        begin, end = 14, 32
        q = np.linspace(0., 1., end - begin + 1)[:, None, None]
        r = 1. - q
        factor = (end - begin)/6.
        a, d = center[begin], target[end]
        b = a + factor*(center[begin + 1] - center[begin - 1])
        c = d - factor*(target[end + 1] - target[end - 1])
        center[begin:end + 1] = r**3*a + 3.*r*q*(r*b + q*c) + q**3*d
        center[end + 1:] = target[end + 1:]

        # Match the outward winding on each side, tapering towards the
        # hem. Both sheets travel with the fold instead of the old body radius.
        down, across = np.gradient(center, axis=(0, 1))
        normal = side*np.cross(down, across)
        normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-9)
        layer += (normal*(1.2 - .42*t)[..., None] - layer)*release[..., None]
        pts[0] = (center + layer)*.001
        pts[1] = (center - layer)*.001
        mesh.vertices.foreach_set("co", pts.ravel())
        # Carry the inset diagonal border across the lining too. The loom
        # already has the gold, periwinkle and moon-silk slots; recording the
        # braid in the face grid keeps it sewn to the star rather than floating.
        span = _N - 1
        for face in mesh.polygons:
            sheet, index = divmod(face.index, span*span)
            row, col = divmod(index, span)
            if col == _BAIL - 1 or (row == span - 4 and col < _BAIL):
                face.material_index = 2
            elif row > span - 4 and col < _BAIL:
                face.material_index = 4 if row == span - 3 else 3
            elif not sheet and col == 0:
                face.material_index = 2
            elif col >= _BAIL:
                face.material_index = 3 if sheet or row > span - 5 else 0
            elif sheet or row > span//2:
                face.material_index = 1
            else:
                face.material_index = 0
        _refresh(mesh, range(len(mesh.vertices)))
        hem = center[-1]
        tangent = hem[_BAIL + 1] - hem[_BAIL - 1]
        cut = np.cross(tangent, layer[-1, _BAIL])
        return Vector(hem[_BAIL]*.001), Vector(-cut[:2]/cut[2])


    def _pendant(rim, gem, top, side):
        # Both swallowtail stars use the 20-sample quadrants of jewels_v6.
        a, b, c, d = (rim.vertices[i].co.copy() for i in (0, 20, 40, 60))
        origin = (a + c)*.5
        u, v = (a - c)*.5, (b - d)*.5
        n = u.cross(v).normalized()
        angle = side*radians(28.)
        axis = Vector((cos(angle), sin(angle), 0.))
        outward = axis.cross(_UP)
        rx, rz = .037, .042
        pivot = top - rz*_UP
        ux, vy, nz = u*(rx/u.length_squared), v*(rz/v.length_squared), n*(rx/u.length)
        for mesh in (rim, gem):
            for vertex in mesh.vertices:
                q = vertex.co - origin
                vertex.co = pivot + axis*q.dot(ux) + _UP*q.dot(vy) + outward*q.dot(nz)
            _refresh(mesh, range(len(mesh.vertices)))


    def fit(ctx, objects) -> dict:
        """Fit the wide train; leave the narrow comets for ribbons_v8.fit."""
        items = objects.values() if isinstance(objects, Mapping) else objects
        meshes = {o.name: o.data for o in items if o.type == "MESH"}
        thread = meshes["sk_astral_thread"]
        changed, parts = [], {}
        # _PENDANTS emits a swallow thread then two comet links on R and L.
        for side, label, start in ((-1, "R", 0), (1, "L", 36)):
            panel = meshes["sk_swallow." + label]
            name = "sk_star_swallow." + label
            rim, gem = meshes[name], meshes[name + "_gem"]
            pin = thread.vertices[start].co
            if not (.14 < side*pin.x < .30 and .60 < pin.z < .78):
                raise ValueError("Unexpected wide train wire on " + label)
            hem, slope = _drape(panel, side)
            top = hem - .006*_UP
            _wire(thread, start, hem - .00024*_UP, top)
            # Bias-cut the top ring to the true hem angle, not through the lining.
            for j in range(start, start + 6):
                p = thread.vertices[j].co
                p.z += slope.x*(p.x - hem.x) + slope.y*(p.y - hem.y)
            changed.extend(range(start, start + 12))
            _pendant(rim, gem, top, side)
            for mesh in (panel, rim, gem):
                parts[mesh.name] = len(mesh.vertices)
        _refresh(thread, changed)
        parts[thread.name] = len(changed)
        return {"parts": parts, "vertices": sum(parts.values())}
