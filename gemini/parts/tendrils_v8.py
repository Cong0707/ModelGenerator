from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini R36. Shape the cheek drapes in the standard pose, then unskin.
    The input and output remain editable V8 rest meshes; no scene or rig edits.
    """

    import numpy as np
    from mathutils.bvhtree import BVHTree


    from common.mesh_io import positions as _read, triangles as _tri

    def _surface(meshes, names):
        pts, faces = [], []
        count = 0
        for name in names:
            me = meshes[name].data
            p = _read(me)*1000.
            pts.append(p)
            faces.append(_tri(me) + count)
            count += len(p)
        return BVHTree.FromPolygons(np.vstack(pts).tolist(), np.vstack(faces).tolist(), all_triangles=True)


    def _ease(x):
        t = np.clip(x, 0., 1.)
        return t*t*(3.-2.*t)


    def _weights(ctx, obj):
        """Deferred Skin records in the builder, vertex groups in a reopened sample."""
        if ctx is not None:
            from common.rig import SUB, smooth_nodes
            for chain in ("hair_sR", "hair_sL"):
                nodes = smooth_nodes(ctx.chains[chain].pts)
                # One deform bone per subsegment (see Ctx._skeleton).
                for i, p in enumerate(nodes[:-1]):
                    yield f"{chain}.{i//SUB:02d}~{i%SUB}", p[2], None, None
            for name, ids, weights in next(s.weights for s in ctx.mesh_w if s.o == obj):
                yield name, None, ids, weights
        else:
            rig = next(m.object for m in obj.modifiers if m.type == "ARMATURE")
            for b in rig.data.bones:
                if b.name.startswith("hair_s"):
                    yield b.name, b.head_local.z, None, None
            groups = {g.index: (g.name, [], []) for g in obj.vertex_groups if g.name in rig.data.bones}
            for v in obj.data.vertices:
                for g in v.groups:
                    if g.group in groups:
                        _, ids, weights = groups[g.group]
                        ids.append(v.index)
                        weights.append(g.weight)
            for name, ids, weights in groups.values():
                yield name, None, np.asarray(ids, int), np.asarray(weights)


    def _standard(ctx, obj):
        """Diagonal LBS of gemini_pose._portrait + _carry_chain, in millimetres."""
        seated = ctx is not None or obj.find_armature().get("v8_seated_locks")
        falloff = .200 if seated else .355
        zmap = {}
        blend = np.zeros((len(obj.data.vertices), 3))
        for name, z, ids, weights in _weights(ctx, obj):
            if ids is None:
                zmap[name] = z
                continue
            if name == "head":
                head, pull = 1., 0.
            elif name.startswith("hair_s"):
                z = zmap[name]
                head = 1. - _ease((1.535-z)/falloff)
                pull = _ease((1.530-z)/.185)
            else:
                head, pull = 0., 0.
            blend[ids] += np.asarray(weights)[:, None]*np.array([1., head, pull])
        if np.any(blend[:, 0] <= 0.):
            raise ValueError("Unweighted V8 front strands")
        frac = blend[:, 1:] / blend[:, :1]
        stretch = .161*frac[:, :1]
        shift = -stretch*np.array([0., 4., 1757.])
        # An unmodified frozen rig still has its earlier forward throw.
        if not seated:
            shift[:, 1] -= 37.*frac[:, 1]
        return 1. + stretch, shift


    def _rings(me, p):
        ha = _read(me, "ha")
        bounds = np.r_[0, np.flatnonzero(np.diff(ha[:, 1])) + 1, len(p)]
        for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            cols = np.flatnonzero(np.diff(ha[lo:hi, 0]))[0] + 1
            yield i, p[lo:hi-1].reshape(-1, cols, 3), p[hi-1]


    def _sample(keys, count):
        """Cubic in projected arc length. The last station is the original tip index."""
        g = np.asarray(keys, float)
        u = np.r_[0., np.cumsum(np.linalg.norm(np.diff(g[:, :3], axis=0), axis=1))]
        t = np.linspace(0., u[-1], count)
        i = np.clip(np.searchsorted(u, t) - 1, 0, len(g)-2)
        h = (u[i+1]-u[i])[:, None]
        f = (t-u[i])[:, None]/h
        slopes = np.gradient(g, u, axis=0)
        return (g[i] + (g[i+1]-g[i])*_ease(f) +
                h*f*(1.-f)*((1.-f)*slopes[i] - f*slopes[i+1]))


    def _fair(v, passes):
        q = v.copy()
        for _ in range(passes):
            q[1:-1] = .25*q[:-2] + .5*q[1:-1] + .25*q[2:]
        return q


    def _section(cols, side):
        # Indexed rim samples in the same winding and seam convention as hairlock.
        if cols == 11:
            u = [1., .915, .55, .06, -.46, -.86, -1., -.68, -.25, .19, .63]
            v = [0., -.47, -.86, -1., -.81, -.44, 0., .63, .97, .92, .55]
        else:
            u = [1., .5, -.5, -1., -.33, .33]
            v = [0., -.88, -.88, 0., .94, .94]
        return np.array(u)*side, np.array(v)


    def _seat(rows, surface):
        # Solve the depth of a whole closed row, not each vertex separately.
        # Start on the camera side of every hit, then find the 3D clearance.
        ys = rows[:, :, 1].mean(axis=1)
        y0 = ys.copy()
        for j, row in enumerate(rows):
            if row[:, 2].mean() > 1427.:
                continue
            limit = 180.
            for x, y, z in row:
                hit = surface.ray_cast((x, -235., z), (0., 1., 0.))[0]
                if hit is not None:
                    limit = min(limit, hit.y - y)
            if limit > 60.:
                continue
            aim = 5.4 + .65*_ease((1258.-row[:, 2].mean())/32.)
            a, b = min(-80., limit-18.), limit
            for _ in range(11):
                d = .5*(a+b)
                if min(surface.find_nearest((x, y+d, z))[3] for x, y, z in row) < aim:
                    b = d
                else:
                    a = d
            ys[j] += a * _ease((1424.-row[:, 2].mean())/12.)
        rows[:, :, 1] += (_fair(ys, 9) - y0)[:, None]


    # x, y, z (SV mm), half width, half depth, lateral rake.
    def _guide(k):
        if k == 0:
            return [(84,-33,1572,2,1,.57), (81.8,-38.5,1550,5.5,2,.52),
                    (79,-39,1534,7.5,2.9,.56), (74.3,-40,1514,11.3,3.7,.57),
                    (70,-38,1491,14,4.4,.45), (70,-34,1462,14.8,4.8,.29),
                    (66,-27,1437,14.5,5.2,.26), (58,-32,1417,14,5.1,.28),
                    (51,-54,1390,13.2,5.2,.30), (50,-68,1362,13.7,5.4,.36),
                    (55,-80,1338,13.2,5.3,.46), (66,-91,1311,12.5,5.,.65),
                    (79,-82,1285,11,4.4,1.), (87,-67,1260,8.7,3.8,1.23),
                    (89,-60,1243,6.3,3.1,1.27), (86,-65,1230,4.3,2.3,1.2),
                    (78,-73,1224,2.2,1.4,.88), (69,-82,1227,0,0,.67)]
        if k == 1:
            return [(85.8,-29,1468,.75,.34,.33), (84.5,-20,1442,1.86,1.02,.36),
                    (76,-14,1423,2.4,1.1,.36), (68.5,-8,1413,2.45,1.17,.44), (65.5,-39,1394,2.6,1.24,.44),
                    (68,-62,1364,2.7,1.3,.51), (76,-68,1338,2.35,1.1,.78),
                    (86,-63,1310,1.6,.8,1.14), (90,-52,1288,.85,.5,1.34),
                    (92,-49,1277,0,0,1.48)]
        return [(39,-46,1400,1.,.51,.25), (36,-58,1382,1.6,.85,.34),
                (34,-73,1356,1.7,.94,.35), (42,-87,1333,1.6,.82,.3),
                (54,-100,1311,1.36,.72,.44), (64,-104,1282,.91,.56,.83),
                (74,-86,1266,0,0,1.)]


    def _loft(r, tip, k, side, surface):
        u, v = _section(r.shape[1], side)
        x, y, z, width, depth, rake = _sample(_guide(k), len(r)+1).T
        dx, dz = np.gradient(x), np.gradient(z)
        length = np.hypot(dx, dz)
        ax, az = -dz/length, dx/length
        w = width[:, None]*u
        xx = x[:, None] + ax[:, None]*w
        zz = z[:, None] + az[:, None]*w
        yy = y[:, None] + rake[:, None]*(xx-x[:, None]) + depth[:, None]*v
        p = np.stack((xx*side, yy, zz), axis=-1)
        _seat(p, surface)
        if k == 1:
            tt = _ease((p[:, :, 2].mean(1)-1385.)/12.)*_ease((1443.-p[:, :, 2].mean(1))/14.)
            p += (_fair(p, 9)-p)*tt[:, None, None]
            lead = _ease((1406.-p[:, :, 2].mean(1))/7.)*_ease((p[:, :, 2].mean(1)-1385.)/12.)
            p[:, :, 0] += side*.8*lead[:, None]
            p[:, :, 1] -= .6*lead[:, None]
        r[:] = p[:-1]
        tip[:] = p[-1, 0]


    def _cheeks(p, me):
        for i, r, tip in _rings(me, p):
            k = i % 5
            if k in (0, 1, 2):
                # Restore the inflection between the high temple and the apple
                # of the cheek. Fair entire rows to keep the rim tangents together.
                z = r[:, :, 2].mean(axis=1)
                if k == 1:
                    r += (_fair(r, 4)-r)*(_ease((1584.-z)/8.)*_ease((z-1556.)/8.))[:, None, None]
                if k == 0:
                    w = _ease((1594.-z)/18.)*_ease((z-1542.)/13.)
                    r += (_fair(r, 12)-r)*w[:, None, None]
                # Widths and outline in front are preserved. Add body towards
                # the cheek and let the last few millimetres close to a point.
                fall = _ease((1540.-z)/32.)
                row = r[:, :, 1]
                reference = np.linspace(row[:, 0], row[:, 8 if k != 2 else 3], 9 if k != 2 else 4, axis=1)
                j = reference.shape[1] - 1
                chord = np.concatenate((reference, np.linspace(row[:, j], row[:, 0], r.shape[1]-j+1, axis=1)[:, 1:-1]), axis=1)
                row += .27*fall[:, None]*(row-chord)
                row += (2.2 if k != 2 else .5)*fall[:, None]
                tip[1] += (2.2 if k != 2 else .5)*_ease((1540.-tip[2])/32.)


    def _underlock(r, side):
        # Tuck the thin return BETWEEN the fringe and the cheek, then ease back
        # into the original longer cut on the right. Stations are original loft rows.
        g = np.array([[0, 64., -35., .8, .5], [3, 66., -34., 1.4, .63],
                      [7, 68., -34., 2.4, .8], [11, 70., -35.4, 3.6, .93],
                      [16, 72., -37.85, 4., .84], [21, 72., -37.8, 4.9, 1.3],
                      [25, 74., -35., 9.8, 1.75], [30, 71., -37., 13.8, 1.9]])
        u, v = _section(6, side)
        t = np.arange(len(r))
        cx, cy, w, d = (_fair(np.interp(t, g[:, 0], col), 4) for col in g.T[1:])
        fade = (1.-_ease((t-22.)/9.))[:, None]
        dx = w[:, None]*u
        r[:, :, 0] += ((cx[:, None]+dx)*side - r[:, :, 0])*fade
        r[:, :, 1] += (cy[:, None]+.73*dx+d[:, None]*v - r[:, :, 1])*fade
        r += (_fair(r, 6)-r)*(_ease((t-17.)/6.)*_ease((38.-t)/7.))[:, None, None]


    def _overlap_lift(r, axis, trees):
        # One displacement per cross-section: individual shrinkwrap would fold
        # the two sides of this thin loft through each other.
        required = np.zeros(len(r))
        for j, row in enumerate(r):
            if row[:, 2].max() < 1567.:
                continue
            for v in row:
                for tree in trees:
                    hit, normal, _, d = tree.ray_cast(v + 175.*axis, -axis)
                    if hit is not None:
                        margin = .52 / max(.28, abs(np.dot(normal, axis)))
                        required[j] = max(required[j], 175.-d+margin)
        q = required.copy()
        for _ in range(20):
            q = np.maximum(_fair(q, 1), required)
        return _fair(q, 2)


    def _temple(r, side, q):
        x, y, z = np.moveaxis(r, 2, 0)
        if side < 0.:
            # The narrow crossing accent on the right is a separate lock.
            sweep = _ease((-x-69.)/18.)*_ease((z-1580.)/28.)*_ease((1648.-z)/28.)
            y -= q[:, None] + 20.*sweep
            return
        # On the other side the spring sits on the outer rim. Keep its seat and
        # carry the inner lip tangentially past the neighbouring leaf instead.
        mask = _ease((x-70.)/6.)*_ease((z-1605.)/12.)*_ease((1640.-z)/11.)
        y -= q[:, None]*(1.-.94*mask)
        weight = _ease((z-1558.)/30.)*_ease((1653.-z)/20.)
        right = x.max(axis=1)[:, None]
        left = x.min(axis=1)[:, None]
        span = right - left
        limit = np.interp(z, [1575,1585,1595,1605,1615,1625,1635,1649],
                            [79.,78.,77.3,74.8,72.5,69.8,67.,64.])
        dx = (right-x)*weight*np.clip((limit-left)/span, 0., .75)
        y += dx*(np.ptp(y, axis=1)[:, None]/span)
        x += dx
        y -= .65*_ease((z-1581.)/12.)*_ease((1613.-z)/9.)
        y += 1.4*_ease((z-1610.)/9.)*_ease((1633.-z)/5.)*_ease((x-71.)/6.)


    def _upper(p, me, meshes):
        crown = _surface(meshes, ("gh_crown",))
        fringe = _surface(meshes, ("gh_fringe", "gh_fringe_fine", "gh_fringe_light"))
        for i, r, _ in _rings(me, p):
            side = 1. if i >= 5 else -1.
            k = i % 5
            if k == 2:
                _underlock(r, side)
                continue
            if k >= 3:
                vec = np.array([side, 0., 0.])
                r += _overlap_lift(r, vec, (crown,))[:, None, None]*vec
                if i == 9:
                    crest = _ease((r[:, :, 2]-1590.)/22.)
                    r[:, :, 0] += 3.8*crest
                    r[:, :, 1] += 1.2*crest
                continue
            q = _overlap_lift(r, np.array([0., -1., 0.]), (crown, fringe))
            if k == 0:
                _temple(r, side, q)
                continue
            z = r.mean(1)[:, 2]
            if side > 0.:
                ripple = 18.*_ease((z-1639.)/41.)
            else:
                ripple = np.interp(z, [1550,1575,1610,1630,1640,1650,1660,1670,1680,1690],
                                     [0.,1.8,2.2,2.2,3.3,7.,12.,16.,18.,20.])
            r[:, :, 1] -= np.maximum(q, _fair(ripple, 2))[:, None]
            if side < 0.:
                r[:, :, 1] -= 4.*_ease((z-1573.)/25.)[:, None]*_ease((1642.-z)/18.)[:, None]


    def _commit(obj, q):
        me = obj.data
        xyz = (q*.001).astype(np.float32)
        if not np.isfinite(xyz).all():
            raise ValueError("Non-finite hair loft: " + obj.name)
        me.vertices.foreach_set("co", xyz.ravel())
        me.update()
        if me.attributes.get("rest"):
            me.attributes["rest"].data.foreach_set("vector", xyz.ravel())
        if me.attributes.get("rn"):
            normal = np.empty_like(xyz)
            me.vertices.foreach_get("normal", normal.ravel())
            me.attributes["rn"].data.foreach_set("vector", normal.ravel())
        obj["gemini_v8_tendrils"] = 1


    def fit(ctx, objects):
        """After waves_v8 and form_v8; before Ctx.finish. Run once per pair of lofts."""
        meshes = {o.name: o for o in objects if o.type == "MESH"}
        locks = meshes["gh_face_locks"]
        curls = meshes["gh_curls"]
        marked = [ob.get("gemini_v8_tendrils") for ob in (locks, curls)]
        if all(marked):
            return {"fitted": False}
        if any(marked) or any(ob.data.users != 1 or ob.data.shape_keys for ob in (locks, curls)):
            raise ValueError("Expected private unkeyed R35 hair meshes")
        # The standard pose leaves this yoke and the bust panels in chest space.
        body = _surface(meshes, ("gem_body_torso", "gm_top_halter", "gm_top_lozenge",
                                 "gm_top_sash", "gm_top_collar"))
        a, b = _standard(ctx, locks)
        p = _read(locks.data)*1000.*a + b
        sections = list(_rings(locks.data, p))
        if len(sections) != 6:
            raise ValueError("Unexpected face-lock count")
        for i, rows, tip in sections:
            _loft(rows, tip, i%3, -1. if i < 3 else 1., body)
        q = _read(curls.data)*1000.
        _cheeks(q, curls.data)
        _upper(q, curls.data, meshes)
        _commit(locks, (p-b)/a)
        _commit(curls, q)
        return {"fitted": True, "locks": len(sections), "space": "standard"}
