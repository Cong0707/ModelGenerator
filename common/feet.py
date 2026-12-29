"""Continue the fitted calf rings into plantigrade feet before the shared bind."""
from __future__ import annotations

import math

import numpy as np

from common import catmull, design, mesh_io


_ease = catmull.smoothstep
_COLUMNS = 36

# Local millimetres: lateral, forward from the ankle, height above the floor.
# Each section is guided by two sagittal curves, not one bent tube. The front
# rail only has to turn the instep while the rear rail covers the whole heel.
#   front, high,  back, low, lateral centre, half breadth
_SECTIONS = (
    ( 24, 114, -30, 114, -0.2, 22.6),
    ( 26, 105, -31, 105, -0.1, 23.1),
    ( 28,  98, -32,  97,  0.0, 23.6),
    ( 30,  93, -33,  89,  0.0, 24.0),
    ( 32,  89, -34,  81,  0.0, 24.3),
    ( 34,  86, -36,  73,  0.0, 24.6),
    ( 36,  83, -39,  65,  0.0, 25.0),
    ( 38,  80, -42,  57,  0.0, 25.6),
    ( 41,  77, -45,  49,  0.0, 26.4),
    ( 44,  74, -47,  41,  0.1, 27.1),
    ( 47,  71, -48,  33,  0.2, 27.6),
    ( 50,  68, -47,  25,  0.4, 28.0),
    ( 53,  65, -45,  18,  0.6, 28.3),
    ( 56,  62, -42,  12,  0.8, 28.6),
    ( 59,  59, -38,   7,  1.1, 28.8),
    ( 62,  57, -32, 2.5,  1.5, 28.9),
    ( 65,  55, -24, 0.0,  2.1, 28.9),
    ( 68,  53, -15, 0.0,  2.8, 28.8),
    ( 71,  51,  -5, 0.0,  3.6, 28.8),
    ( 74,  49,   5, 0.0,  4.4, 29.0),
    ( 77,  47,  15, 0.3,  5.1, 29.4),
    ( 80,  45,  25, 0.6,  5.6, 30.1),
    ( 84,  43,  36, 0.8,  5.8, 31.2),
    ( 88,  41,  47, 0.7,  5.5, 32.7),
    ( 92,  39,  58, 0.4,  4.6, 34.8),
    ( 96,  38,  69, 0.1,  3.2, 37.5),
    (100,  37,  79, 0.0,  1.6, 40.4),
    (104,  36,  88, 0.0,  0.3, 42.8),
    (108,  35,  96, 0.0, -0.4, 44.5),
)


class _Net:
    """Indexed quad strips. Only side reflection changes the winding."""

    def __init__(self):
        self.points = []
        self.faces = []

    def add(self, points):
        start = len(self.points)
        self.points.extend(points.reshape(-1, 3))
        return np.arange(start, len(self.points)).reshape(points.shape[:-1])

    def sheet(self, rows, *, closed=False):
        from common import top_geo

        faces, _ = top_geo.sheet_faces(*rows.shape, cu=closed, flip=True)
        self.faces.extend(rows.ravel()[faces])


def _rim(grid):
    """From the medial corner across the top, then down the lateral wall."""
    return np.concatenate((grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]))


def _hindfoot(origin, axes, sign, join):
    from common.legs_v8 import shin_section
    a = np.arange(_COLUMNS) * (math.tau / _COLUMNS)
    u, v = np.cos(a), np.sin(a)
    front, high, back, low, centre, radius = np.asarray(_SECTIONS).T[:, :, None]
    forward = front + (back - front) * (1 + v) * .5
    # Turn the floor-facing arc into a contact patch, with a soft roll at its edges.
    flat = np.sin(np.minimum(math.pi / 2, 1.48 * np.arcsin(np.maximum(v, 0))))
    rollout = _ease(21, 0, low)
    arc = v + rollout * (flat - np.maximum(v, 0))
    z = low + (high - low) * (1 - arc) * .5
    x = centre + radius * u
    # Paired hollows frame the Achilles; the tibial prominence is higher and
    # slightly farther forward than the fibular one.
    tendon = _ease(231, 129, z) * _ease(42, 83, z)
    posterior = np.maximum(v, 0)
    x -= 10 * tendon * u * posterior**4
    forward -= 2.8 * tendon * posterior**12
    medial = np.maximum(-u, 0)**10 * _ease(114, 93, z) * _ease(69, 91, z)
    lateral = np.maximum(u, 0)**10 * _ease(101, 79, z) * _ease(56, 76, z)
    x += 4.0 * lateral - 3.6 * medial
    forward += 2.3 * medial - 2.6 * lateral
    # Keep the outside column low. Lift the medial arch between heel and ball.
    instep = _ease(-4, 51, forward) * _ease(109, 54, forward)
    z += (1.4 + 16.5 * (.5 - .5*u)**2) * instep * _ease(-.20, .65, v)
    z -= 3.0 * rollout * _ease(40, 96, forward) * u * np.maximum(-v, 0)
    # 在跗骨处增加体积，前掌与支撑面不抬离地面。
    z += 7.2 * _ease(22., 65., forward) * _ease(132., 78., forward) * _ease(2., 34., z)
    rows = np.stack((x, forward, z), axis=-1)
    # 将胫骨面的最后几圈转入足部局部坐标，脚趾外展不牵动胫骨。
    levels = np.linspace(join, high[0, 0], 16)[1:-1]
    cross = (shin_section(levels, len(u), sign) - origin * 1000.) @ axes.T
    rails = (shin_section(high[:6, 0], len(u), sign) - origin * 1000.) @ axes.T
    ease = _ease(91., 114., high[:6])[:, :, None]
    rows[:6] += ease * (rails - rows[:6])
    # Ease the inner arch and dorsal turn without moving the planted border,
    # tip of the heel or either end of the shared ankle/forefoot seam.
    ankle = np.concatenate((cross, rows))
    gate = _ease(5., 32., ankle[1:-1, :, 2]) * _ease(147., 92., ankle[1:-1, :, 2])
    for _ in range(3):
        curve = .5 * (ankle[:-2] + ankle[2:])
        ankle[1:-1] += .45 * gate[..., None] * (curve - ankle[1:-1])
    return ankle


def _last(points):
    """前掌向跟骨收拢，脚趾和甲床等量跟随，不挤压趾间距。"""
    local = np.asarray(points, dtype=float)
    local[:, 1] -= .074 * np.maximum(0., local[:, 1] - 32.)
    return local


# Five arc widths on the dorsal and plantar borders of a 14 x 4 opening.
# The intervening four-edge walls are shared, not caps between the digits.
_WIDTHS = (4, 3, 3, 2, 2)
_ROOTS = np.array([
    # side, forward, dorsal, plantar
    (-44.0, 144, 22.0, 8.0),
    (-18.0, 149, 23.5, 6.9),
    ( -0.3, 146, 21.4, 6.4),
    ( 15.8, 140, 19.3, 6.1),
    ( 30.7, 132, 17.4, 5.8),
    ( 44.2, 122, 13.4, 6.2),
])


def _forefoot(net, last, section):
    cuts = np.cumsum((0, *_WIDTHS))
    columns = np.arange(cuts[-1] + 1)
    x, d, high, low = (np.interp(columns, cuts, q) for q in _ROOTS.T)
    # A shallow row of knuckles, rolling down toward the fifth metatarsal.
    scallop = np.sin(np.pi * np.interp(columns, cuts, np.arange(len(cuts))))**2
    high += np.interp(columns, cuts, [3.7, 3.2, 2.8, 2.6, 2.2, 1.9]) * scallop
    low -= 1.8 * scallop
    rim = np.empty_like(section)
    top, base = 20 + columns, 16 - columns
    rim[top] = np.column_stack((x, d, high))
    rim[base] = np.column_stack((x, d + 1.5, low))
    # Round the inside and outside corners; keep the widest point on the side.
    for edge, sign in ((0, -1), (-1, 1)):
        j = (top[edge] + sign * np.arange(5)) % _COLUMNS
        t = np.linspace(0., 1., 5)[:, None]
        rim[j] = (1-t) * rim[top[edge]] + t * rim[base[edge]]
        rim[j, 0] -= sign * np.array([3.4, .8, 0., .7, 2.8])
    # The ball stays on the ground before the toes rise out of the pad.
    t = np.array([.14, .28, .43, .58, .72, .84, .93, 1.])[:, None, None]
    rows = section + t * (rim - section)
    rows[:, base, 2] = section[base, 2] + _ease(.41, 1, t[..., 0]) * (low - section[base, 2])
    rows[:, top, 2] += np.sin(t[..., 0] * math.pi) * (1.1 + .7 * scallop)
    rows[1:-1, top, 2] = .26*rows[:-2, top, 2] + .48*rows[1:-1, top, 2] + .26*rows[2:, top, 2]
    ids = net.add(rows)
    net.sheet(np.vstack((last, ids)), closed=True)
    perimeter = ids[-1]
    # Each interior wall bows back into the valley and is used in both directions.
    walls = [perimeter[20:15:-1]]
    for i in cuts[1:-1]:
        t = np.array([.25, .50, .75])[:, None]
        bridge = (1-t) * rim[top[i]] + t * rim[base[i]]
        bridge[:, 1] -= [1.5, 2.3, 1.6]
        walls.append(np.r_[perimeter[top[i]], net.add(bridge), perimeter[base[i]]])
    walls.append(perimeter[[34, 35, 0, 1, 2]])
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        root = np.empty((5, b-a+1), dtype=int)
        root[0], root[-1] = perimeter[top[a:b+1]], perimeter[base[a:b+1]]
        root[:, 0], root[:, -1] = walls[i], walls[i+1]
        yield _rim(root)


# Tip reach, half-width, height, lateral drift and cuticle position.
_TOES = (
    (185., 11.75, 21.8,  1.20, .53),
    (182.,  7.90, 17.7,  0.40, .61),
    (174.,  7.10, 16.2, -0.35, .63),
    (163.,  6.55, 14.8, -1.00, .65),
    (150.,  5.90, 13.5, -1.80, .67),
)
# Progress, transverse radius, crown and underside. The first joint narrows,
# then the last pad swells slightly before the short rounded end.
_DIGIT = np.array([
    (.080, .990, 1.015, .240), (.165, .973, 1.010, .195),
    (.265, .953, 1.015, .144), (.355, .970, 1.030, .100),
    (.430, .953,  .995, .082), (.490, .921,  .948, .062),
    (.555, .944,  .954, .031), (.635, .979,  .973, .006),
    (.710, .987,  .970, .000), (.775, .965,  .953, .000),
    (.835, .932,  .920, .021), (.885, .868,  .872, .057),
    (.924, .788,  .801, .113), (.958, .644,  .723, .188),
    (.981, .449,  .642, .267),
])


def _nail(plates, charts, crown, cuticle):
    """Sample the actual dorsal quads, sinking the root and the side folds."""
    u, v = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(0, 1, 15))
    across = .79 * u * (1 - .17 * (2*v-1)**4)
    along = (1-v) * (cuticle + .042*u*u) + v * (.914 - .038*u**4)
    row = np.interp(along, _DIGIT[:, 0], np.arange(len(crown)))
    col = .5 * (across+1) * (crown.shape[1]-1)
    j, i = row.astype(int), col.astype(int)
    y, x = (row-j)[..., None], (col-i)[..., None]
    near = (1-x) * crown[j, i] + x * crown[j, i+1]
    far = (1-x) * crown[j+1, i] + x * crown[j+1, i+1]
    surface = (1-y) * near + y * far
    surface[..., 2] += .32 + .15 * np.sin(math.pi*v) - .62 * np.maximum(u**6, (1-v)**8)
    outer = plates.add(surface)
    inner = plates.add(surface - [0, 0, .82])
    plates.sheet(outer)
    plates.sheet(inner[::-1])
    plates.sheet(np.stack((_rim(inner), _rim(outer))), closed=True)
    uv = np.column_stack(((.5 + .5*u).ravel(), v.ravel()))
    charts.extend((uv, uv))


def _toe(net, root, index):
    cells = _WIDTHS[index]
    tip, width, height, drift, cuticle = _TOES[index]
    centre = .5 * (_ROOTS[index, 0] + _ROOTS[index+1, 0])
    u, v = np.meshgrid(np.linspace(-1, 1, cells+1), np.linspace(1, -1, 5))
    # Map the square to a rounded cross-section, retaining a broad nail bed.
    side = u * np.sqrt(1 - .5*v*v)
    rise = v * np.sqrt(1 - .5*u*u)
    rise += .29 * rise * (1 - rise*rise)
    start = np.array([net.points[j] for j in root])
    rings = []
    for t, r, high, low in _DIGIT:
        x = centre + drift*t + width * r * side
        z = height * (low + .5 * (1 + rise) * (high-low))
        d = (1-t) * start[:, 1] + t * tip
        row = np.column_stack((_rim(x), d, _rim(z)))
        # Allow the individual walls to part gradually rather than cutting a slit.
        k = _ease(0, .32, t)
        row[:, ::2] = (1-k) * start[:, ::2] + k * row[:, ::2]
        rings.append(row)
    rings = np.asarray(rings)
    ids = net.add(rings)
    net.sheet(np.vstack((root, ids)), closed=True)
    # Close the final ring with a curved grid rather than a pole on the tip.
    cap = np.empty_like(u, dtype=int)
    border = _rim(np.arange(cap.size).reshape(cap.shape))
    cap.flat[border] = ids[-1]
    depth = tip - np.mean(rings[-1, :, 1])
    d = tip - depth * (1 - (1-u*u) * (1-v*v))
    cap[1:-1, 1:-1] = net.add(np.stack((x, d, z), axis=-1)[1:-1, 1:-1])
    net.sheet(cap)
    return ids[:, :cells+1], cuticle


def _join(mesh, points, faces, sign):
    """Remove only the calf end face. Its rim is the first row of the new net."""
    import bmesh

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        rim = list(bm.verts)[:_COLUMNS]
        cap = next(f for f in rim[0].link_faces if len(f.verts) == _COLUMNS)
        bm.faces.remove(cap)
        new = [bm.verts.new(p) for p in points.tolist()]
        verts = rim + new
        for face in faces:
            quad = bm.faces.new(tuple(verts[j] for j in face[::sign]))
            quad.smooth = True
        bm.verts.index_update()
        indices = np.array([v.index for v in new])
        bm.normal_update()
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return indices


def _bare_weights(side, indices, local, pivot):
    """A shorter fold on the instep and a gradual transfer along the heel cord."""
    _, forward, z = local.T
    front = np.maximum(forward, 0)
    span = 48 - .20 * np.minimum(front, 40)
    follow = _ease(span, -span, z - pivot - .35 * front)
    weights = []
    for bone, w in (("shin.", 1-follow), ("foot.", follow)):
        mask = w > 0
        weights.append((bone+side, indices[mask], w[mask]))
    return weights


def _skin(skin, indices, local, weights):
    # Retain the leg contour and taper the ink before the interdigital gaps.
    _, forward, z = local.T
    line = np.ones(len(skin.o.data.vertices))
    if skin.thick_w is not None:
        line[:len(skin.thick_w)] = skin.thick_w
    line[indices] = (1 - .58 * _ease(180, 58, z)) * (1 - .82 * _ease(103, 142, forward))
    return skin._replace(weights=[*skin.weights, *weights], thick_w=line)


def build(ctx) -> None:
    """接在腿、鞋袜静息修形之后，Ctx.finish 之前。赤足和着靴沿用同一张足网。"""
    legs = design.value("body", "names")["leg"]
    objects = {obj.name: obj for obj in ctx.objs}
    nail_material = objects["nails_L"].data.materials[0]
    barefoot = design.current()["foundation"]
    if not barefoot:
        from common import footfit
        last = design.section("last_fit")
    angle = math.radians(6.0) if barefoot else 0.
    c, s = math.cos(angle), math.sin(angle)
    for side, sign in (("L", 1), ("R", -1)):
        slot = next(i for i, skin in enumerate(ctx.mesh_w) if skin.o.name == legs[side])
        skin = ctx.mesh_w[slot]
        mesh = skin.o.data
        ankle = next(b.head for b in ctx.bones if b.name == "foot." + side)
        origin = np.array((ankle[0], ankle[1], 0.))
        axes = np.array(((sign*c, s, 0), (sign*s, -c, 0), (0, 0, 1)))
        seam = mesh_io.positions(mesh)[:_COLUMNS]
        seam = (seam - origin) @ axes.T * 1000.
        net, plates, charts = _Net(), _Net(), []
        rows = _hindfoot(origin, axes, sign, seam[0, 2])
        ids = net.add(np.concatenate((seam[None], rows)))
        net.sheet(ids, closed=True)
        beds = [_toe(net, root, i) for i, root in enumerate(_forefoot(net, ids[-1], rows[-1]))]
        local = _last(net.points[_COLUMNS:])
        if barefoot:
            points = origin + .001 * (local @ axes)
            surface = np.asarray(net.points)[_COLUMNS:]
        else:
            points = footfit.fit(last, objects, mesh, side, sign, origin, local)
            surface = points * 1000.
        # 鞋尖收弧和内壁让量完成后，直接从趾背四边面取甲床，不再单独挤压甲片。
        for crown, cuticle in beds:
            _nail(plates, charts, surface[crown - _COLUMNS], cuticle)
        if barefoot:
            nails = origin + .001 * (_last(plates.points) @ axes)
            nail_bind = "foot." + side
        else:
            nails = np.asarray(plates.points) * .001
            nail_bind = footfit.weights(last, side, nails, np.arange(len(nails)))
        indices = _join(mesh, points, net.faces, sign)
        weights = (_bare_weights(side, indices, local, ankle[2]*1000.) if barefoot else
                   footfit.weights(last, side, points, indices))
        ctx.mesh_w[slot] = _skin(skin, indices, local, weights)
        ctx.mesh(name="toenails_" + side, v=nails,
                 fs=np.asarray(plates.faces)[:, ::sign], mats=nail_material, weights=nail_bind,
                 uv=np.concatenate(charts), outline=.55 * design.value("hands", "nail_outline"),
                 line="skin", normals="keep", fine=0)
