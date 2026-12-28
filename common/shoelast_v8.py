"""Rest-space toe, arch, tread and patent finish. Apply once after painting and before skinning."""
from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    import bmesh
    import numpy as np

    from common import toon
    from common.design import section, value
    from common.shoes import _COLS

    _FIT = section("shoelast_v8")
    _NAMES = value("shoes", "names")


    def _ease(x, a, b):
        t = np.clip((x - a) / (b - a), 0., 1.)
        return t * t * (3. - 2. * t)


    def _instep(p):
        # Fair the final two vamp rows into the radial throat without moving its endpoints.
        rings = p.reshape(-1, _COLS, 3)
        x, y, _ = rings[9].T
        a, b, c, d = _FIT["instep_y"]
        w = _ease(abs(x), *_FIT["instep_x"]) * _ease(y, a, b) * _ease(y, c, d)
        for i, t in ((9, 1. / 3.), (10, 2. / 3.)):
            fair = rings[8] * (1. - t) + rings[11] * t
            rings[i] += (fair - rings[i]) * w[:, None]


    def prepare(p, *, platform=False):
        """Continuous pre-shaping field shared by leather and any attached fittings."""
        _, y, z = p.T
        toe = _ease(y, *_FIT["toe"])
        if platform:
            a, b, c = _FIT["arch"]
            y[-1] = b
            arch = _ease(y, a, b) * _ease(y, c, b)
            lift, lo, hi = _FIT["arch_lift"]
            z += lift * arch * _ease(z, lo, hi)
            lift, a, b, lo, hi = _FIT["toe_lift"]
            z += lift * _ease(y, a, b) * _ease(z, lo, hi)
        lift, lo, hi, shorten = _FIT["tip"]
        z += lift * toe * _ease(z, lo, hi)
        y += shorten * toe


    def _round(p, side):
        # Shorten the shoe, keeping the ankle fixed.
        x, y, z = p.T
        u = x - _FIT["centre"] * side
        front = _ease(y, *_FIT["front"])
        cap = _ease(y, *_FIT["cap"])
        rise = _ease(z, *_FIT["rise"])
        span = _ease(y, *_FIT["span"])
        widen, fan, taper = _FIT["breadth"]
        x += u * (widen * span + fan * front) * (1. - taper * rise)
        peak, depth, radius = _FIT["crown"]
        high = np.exp(-((y - peak) / depth) ** 2)
        width = np.clip((u / radius) ** 2, 0., 1.)
        floor, height, drop = _FIT["dome"]
        dome = (floor + height * high) * (1. - width) - drop * width
        slope, lo, hi = _FIT["roll"]
        roll = slope * _ease(y, lo, hi)
        delta, centre, radius, lo, hi = _FIT["turn"]
        roll += delta * np.exp(-((y - centre) / radius) ** 2) * _ease(y, lo, hi)
        retract, lo, hi = _FIT["shorten"]
        y += retract * front + roll * _ease(z, lo, hi)
        lift, lo, hi = _FIT["rise_lift"]
        z += lift * cap * _ease(z, lo, hi)
        z += dome * rise * cap


    def close(mesh, rings, material, *, outsole=False):
        """Reuse the boundary rings. No vertex or weight indices change."""
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.verts.ensure_lookup_table()
            uv = bm.loops.layers.uv.active
            for ring in rings:
                verts = [bm.verts[i] for i in ring]
                edge = bm.edges.get((verts[0], verts[1]))
                if not edge or not edge.is_boundary:
                    raise ValueError(f"Expected an open perimeter on {mesh.name}")
                if edge.link_loops[0].vert == verts[0]:
                    verts[1:] = reversed(verts[1:])
                n = len(verts)
                origin = np.asarray([v.co for v in verts])
                axes = np.argsort(np.ptp(origin, axis=0))[-2:]
                lo = origin.min(0)[axes]
                span = np.maximum(np.ptp(origin, axis=0)[axes], 1.e-8)

                def panel(points):
                    f = bm.faces.new(points)
                    f.material_index = material
                    if uv:
                        for loop in f.loops:
                            loop[uv].uv = ((np.asarray(loop.vert.co)[axes] - lo) / span).tolist()

                # Bridge across the sole one transverse row at a time. A centre
                # fan running up the arch would lift both contact pads in SubD.
                hub = None
                if outsole:
                    hub = bm.verts[len(mesh.vertices) - 1]
                    if n != _COLS or len(hub.link_faces) != n:
                        raise ValueError("Unexpected outsole fan construction")
                    for spoke in list(hub.link_edges):
                        bm.edges.remove(spoke)
                    arc = [bm.verts[k] for k in range(n)]
                    arch_y = _FIT["arch"][1]
                    j_mid = min(range(1, n // 2 - 1), key=lambda j: abs(arc[j].co.y - arch_y))
                for j in range(n // 2):
                    indices = dict.fromkeys((j, j + 1, (-j - 1) % n, (-j) % n))
                    panel([verts[k] for k in indices])
                    if hub is not None:
                        row = [arc[k] for k in indices]
                        if j == j_mid:
                            hub.co = np.asarray([v.co for v in row]).mean(0)
                            for a, b in zip(row, row[1:] + row[:1]):
                                panel((a, b, hub))
                        else:
                            panel(row)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.normal_update()
            bm.to_mesh(mesh)
        finally:
            bm.free()


    def _platform(p):
        # Flatten the inner tread lip so both pads stay broad in subdivision.
        # Roll the top pair inward below the shoe upper before the insole closes.
        rings = p[:-1].reshape(10, _COLS, 3)
        rings[1, :, 2] = rings[0, :, 2] + _FIT["tread_lip"]
        rings[7:, :, 2] -= np.asarray(_FIT["bed_drop"])[:, None]
        x_scale, gather, y_scale, offset = _FIT["bed_taper"]
        rings[9, :, 0] = rings[9, :, 0] * x_scale + rings[9, :, 0].mean() * gather
        rings[9, :, 1] = rings[9, :, 1] * y_scale - offset


    def _patent(mat):
        """Paint the narrow hooked reflection on the toe, not a BRDF dot."""
        nt = mat.node_tree
        g = nt.nodes["TOON"]
        b = toon.Builder(nt)
        m = b.math
        g.inputs["Spec"].default_value = 0.
        if (gloss := nt.nodes.get("GLOSS_COLOR")) is not None:
            rgb = gloss.inputs[0]
            rgb.default_value = tuple(c * .13 for c in rgb.default_value)
        # The rest attribute is written by Ctx.finish *after* the new last.
        # A single reflection is mirrored about each toe, never the camera.
        x, y, z = b.sep(b.attr("rest"))
        h = _FIT["highlight"]
        u = m("MULTIPLY_ADD", m("ABSOLUTE", x), 1. / h["radius"], -_FIT["centre"] / h["radius"])
        r2 = m("MULTIPLY", u, u)
        gate = b.ramp(y, *h["gate"])
        arc = m("MULTIPLY_ADD", r2, *h["arc"])
        dy = m("ABSOLUTE", m("SUBTRACT", z, arc))
        width = m("MULTIPLY", h["width"], m("SUBTRACT", 1., r2, clamp=True))
        stroke = m("MULTIPLY", gate, b.ramp(m("SUBTRACT", width, dy), *h["feather"]))
        stroke = m("MULTIPLY", stroke, b.ramp(r2, 1.02, .75))
        light, falloff = _FIT["glint"]
        glint = b.mix(b.ramp(r2, .04, .90), toon.lin(light), toon.lin(falloff))
        turn = m("MULTIPLY_ADD", r2, h["turn"], z)
        volume = b.ramp(turn, *h["volume"])
        face = b.ramp(y, *h["face"])
        target = nt.nodes.get("RELIEF") or g
        for channel, (low, high) in _FIT["bands"].items():
            socket = target.inputs[channel]
            # A solid-colour input has no incoming texture link.
            old = socket.links[0].from_socket if socket.is_linked else tuple(socket.default_value)
            tint = b.mix(volume, toon.lin(low), toon.lin(high))
            tinted = b.mix(face, old, tint)
            gloss = b.mix(stroke, tinted, glint)
            gloss.node.label = "V8 patent crescent / " + channel
            b.link(gloss, socket)


    def fit(ctx, objects):
        """Fit only the removable outer surfaces."""
        objects = {ob.name: ob for ob in objects if ob.type == "MESH"}
        parts = {(_NAMES[kind] + side): kind for side in ("L", "R")
                 for kind in ("sole", "vamp", "pipe", "thread")}
        for name in parts:
            mesh = objects[name].data
            if mesh.shape_keys or mesh.users != 1:
                raise ValueError(f"Expected independent rest mesh: {name}")
        _patent(objects[_NAMES["vamp"] + "L"].data.materials[0])
        closed = []
        for name, kind in parts.items():
            mesh = objects[name].data
            p = np.empty((len(mesh.vertices), 3), dtype=np.float64)
            mesh.vertices.foreach_get("co", p.ravel())
            if kind == "vamp":
                _instep(p)
            prepare(p, platform=kind == "sole")
            # Preserve the intermediate mesh-coordinate precision of the two shaping passes.
            p = p.astype(np.float32).astype(float)
            side = 1 if p[:, 0].mean() > 0 else -1
            _round(p, side)
            if kind == "sole":
                _platform(p)
            elif kind == "pipe" and "welt" in _FIT:
                mesh.materials[0] = toon.toon(**_FIT["welt"])
            elif kind == "thread" and "seam" in _FIT:
                mesh.materials[0] = toon.toon(**_FIT["seam"])
            mesh.vertices.foreach_set("co", p.ravel())
            if kind == "vamp" and ctx is None and (rest := mesh.attributes.get("rest")):
                rest.data.foreach_set("vector", p.ravel())
            if kind == "sole":
                close(mesh, (range(9 * _COLS, 10 * _COLS),), 0, outsole=True)
                closed.append(name)
            mesh.update()
        return {"closed": sorted(closed)}
