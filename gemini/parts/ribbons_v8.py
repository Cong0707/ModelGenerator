from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini V8: drape the two narrow comet streamers, in local bind space.

    Run after gemini_skirt.build and before Ctx.finish. Both cloth layers, the
    two-part jewels and the individual gold threads share the rigid hips bind.
    The wider swallowtails and the remaining islands of sk_astral_thread stay put.
    """

    from math import cos, pi, radians, sin

    from mathutils import Vector

    _COLS = 15
    _ROWS = 57
    _SHEET = _ROWS * _COLS
    _FACES = (_ROWS - 1) * (_COLS - 1)
    _UP = Vector((0., 0., 1.))


    def _rail(side: int):
        # Four tangent-matched spans: waist roll, sleeve clearance, flare and
        # weighted return. Controls are (out, back, height, half-width) in mm,
        # followed by the angle opening the cloth towards the front in degrees.
        # Both falls trail the hips (+Y); stagger only their depth, keeping
        # the approved front sweep, plumb star centres and terminal heights.
        left = side > 0
        y = 129 if left else 192
        h = 566 if left else 571
        controls = (
            (130.7, -38, 1042.7, 3.0, 1),
            (202, -29, 1023, 5.8, 2),
            (196, 24, 1010, 5.8, 4),
            (215, 37, 974, 6.7, 4),
            (225.7, 44.3, 953.75, 7.2, 4),
            (225, 25 if left else 24, 904, 9, 12),
            (241, 22 if left else 18, 856, 14.5, 30 if left else 25),
            (271.3, 16.3 if left else 6.6, 765, 24.9, 64 if left else 51),
            (375, y - 16, 690, 30.5, 75 if left else 60),
            (373, y, 626, 31.5, 60),
            (372.2, y + 6.4, 600.4, 31.9, 54 if left else 60),
            (353, y, h + 11, 14, 42),
            (353, y, h, 2.5, 38),
        )
        for span, count in enumerate((12, 13, 22, 9)):
            a, b, c, d = controls[3 * span:3 * span + 4]
            for i in range(0 if span == 0 else 1, count + 1):
                t = i / count
                r = 1.0 - t
                x, y0, z, width, angle = (
                    r**3 * p + 3*r*t * (r*q + t*s) + t**3 * u
                    for p, q, s, u in zip(a, b, c, d, strict=True)
                )
                tangent = Vector(tuple(
                    r*r*(b[k] - a[k]) + 2*r*t*(c[k] - b[k]) + t*t*(d[k] - c[k])
                    for k in range(3)
                )).normalized()
                front = Vector((-tangent.z, 0., tangent.x)).normalized()
                theta = radians(angle)
                across = sin(theta) * front - cos(theta) * tangent.cross(front)
                normal = tangent.cross(across)
                yield Vector((x, y0, z)), across, normal, width


    def _refresh(mesh, indices):
        mesh.update()
        # The cold path writes both in Ctx.finish; a bound QA receiver has them.
        rest, rn = mesh.attributes.get("rest"), mesh.attributes.get("rn")
        if rest and rn:
            for i in indices:
                v = mesh.vertices[i]
                rest.data[i].vector = v.co
                rn.data[i].vector = v.normal


    def _drape(mesh, side: int):
        # _cloth emits two contiguous 57 x 15 grids with mirrored winding.
        # Carry the lining on the moving normal, not on the old radial axis.
        for row, (p, width_axis, normal, w) in enumerate(_rail(side)):
            for col in range(_COLS):
                u = 2.0 * col / (_COLS - 1) - 1.0
                center = p + width_axis * (u*w) - normal * (.095*w*u*u)
                for sheet, lift in enumerate((.90, -.90)):
                    q = center + normal * lift
                    q.x *= side
                    mesh.vertices[sheet * _SHEET + row * _COLS + col].co = q * .001
        # Inset braid on both sides with a dark selvage beyond it. Keep the
        # original materials and UVs; do not edit other users of the fabric.
        for face in mesh.polygons:
            j = face.index % (_COLS - 1)
            base = 0 if face.index < _FACES else 2
            face.material_index = 1 if j in (1, _COLS - 3) else base
        _refresh(mesh, range(len(mesh.vertices)))
        tip = _SHEET - 1 - _COLS // 2
        return (mesh.vertices[tip].co + mesh.vertices[tip + _SHEET].co) * .5


    def _jewel(rim, gem, top, side, small):
        # The four cardinal samples of jewels_v6.ring_mesh define a common
        # frame for halo, claws and crystal. A single affine transform preserves
        # all fit clearances and keeps the upper/lower points on the plumb line.
        stride = 16 if small else 20
        a, b, c, d = (rim.vertices[k * stride].co.copy() for k in range(4))
        origin = (a + c) * .5
        u, v = (a - c) * .5, (b - d) * .5
        depth = u.cross(v).normalized()
        rx, rz = (.018, .021) if small else (.045, .050)
        tilt = side * radians(27 if small else 29)
        along = Vector((cos(tilt), sin(tilt), 0.))
        out = along.cross(_UP)
        pivot = top - rz * _UP
        # Project both pieces onto the very same basis (including their depth).
        project_x = u * (rx / u.length_squared)
        project_z = v * (rz / v.length_squared)
        project_depth = depth * (rx / u.length)
        for mesh in (rim, gem):
            for vert in mesh.vertices:
                q = vert.co - origin
                vert.co = (pivot + along * q.dot(project_x) + _UP * q.dot(project_z)
                           + out * q.dot(project_depth))
            _refresh(mesh, range(len(mesh.vertices)))
        return pivot - rz * _UP


    def _wire(mesh, start, a, b):
        # Each link in _hanging_wires is a separate open 6-sided tube.
        for row, z in enumerate((a.z - .0002, b.z + .0002)):
            for j in range(6):
                t = j * pi / 3
                mesh.vertices[start + 6 * row + j].co = (a.x - .0011*sin(t), a.y - .0011*cos(t), z)


    def fit(ctx, objects) -> dict:
        """Refit only sk_comet, its jewel pairs and its four thread islands."""
        items = objects.values() if isinstance(objects, dict) else objects
        meshes = {o.name: o.data for o in items if o.type == "MESH"}
        thread = meshes["sk_astral_thread"]
        parts = {}
        changed = []
        for side, label in ((-1, "R"), (1, "L")):
            band = meshes["sk_comet." + label]
            if len(band.vertices) != 2 * _SHEET or len(band.polygons) != 2 * _FACES:
                raise ValueError("Unexpected comet cloth topology: " + band.name)
            # Select only the two outboard strands, not the adjacent swallowtail
            # hangers nor the waist chain. Order by height, independent of side.
            starts = [
                i for i in range(0, len(thread.vertices), 12)
                if side * thread.vertices[i].co.x > .30 and thread.vertices[i].co.z < .60
            ]
            if len(starts) != 2:
                raise ValueError("Expected two comet wires on " + label)
            starts.sort(key=lambda i: -thread.vertices[i].co.z)
            p = _drape(band, side)
            parts[band.name] = len(band.vertices)
            for suffix, offset, i in zip(("tip", "drop"), (.004, .015), starts, strict=True):
                name = "sk_star_comet_" + label + "_" + suffix
                rim, gem = meshes[name], meshes[name + "_gem"]
                top = p - offset * _UP
                _wire(thread, i, p, top)
                changed.extend(range(i, i + 12))
                p = _jewel(rim, gem, top, side, suffix == "tip")
                parts[name] = len(rim.vertices)
                parts[name + "_gem"] = len(gem.vertices)
        _refresh(thread, changed)
        parts[thread.name] = len(changed)
        return {"parts": parts, "vertices": sum(parts.values())}
