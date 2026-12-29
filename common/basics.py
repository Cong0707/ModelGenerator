"""Opaque sports kit and optional everyday layers on the same fitted bind mesh (metres)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from common import body, design, kinds, mesh_io, pelvis, rig, toon, top_geo

F64 = kinds.F64
Ints = kinds.Ints


class _Pattern:
    """Cut panels share their seam indices. Only the free edges get a turn-under."""

    def __init__(self) -> None:
        self.points: list[F64] = []
        self.faces: list[Ints] = []
        self.uv: list[F64] = []
        self.count = 0

    def add(self, points: F64) -> Ints:
        start = self.count
        self.points.append(points.reshape(-1, 3))
        self.count += len(self.points[-1])
        return np.arange(start, self.count).reshape(points.shape[:-1])

    def panel(self, grid: Ints, rect: tuple[float, float, float, float], *,
              closed: bool = True, reverse: bool = False) -> None:
        rows, cols = grid.shape
        faces, loops = top_geo.sheet_faces(rows, cols, cu=closed, flip=reverse)
        self.faces.append(grid.ravel()[faces])
        u, v, width, height = rect
        uv = loops[..., ::-1] / np.array([cols if closed else cols - 1, rows - 1])
        self.uv.append(uv * (width, height) + (u, v))

    def finish(self, ctx: rig.Ctx, name: str, fabric: str, skins: list[rig.Skin],
               covers: tuple[str, ...] = (), *, saddle: F64 | None = None) -> None:
        anchor, f, uv = np.concatenate(self.points), np.concatenate(self.faces), np.concatenate(self.uv)
        edges = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
        _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
        a, b = edges[first[counts == 1]].T
        split = saddle is not None
        full = bool(covers)
        # Bind at the skin, before adding ease. Both sides of the fabric carry the same weights.
        weights = _carry(skins, anchor, edges, split=split)
        p = anchor.copy()
        if not split:
            # Fair the edge itself, including the four corners at each shoulder insert.
            for _ in range(4):
                step = .23 * (p[b] - p[a])
                np.add.at(p, a, step)
                np.add.at(p, b, -step)
            # Soften the junction of the two source surfaces without flattening the chest.
            level = design.value("top_geo", "bust")[2]
            mix = .38 * top_geo.ss(level - .112, level - .016, p[:, 2])
            mix[a] = 0.
            for _ in range(4):
                p += (_adjacent(p, edges) - p) * mix[:, None]
        normal = np.zeros_like(p)
        face_n = np.cross(p[f[:, 2]] - p[f[:, 0]], p[f[:, 3]] - p[f[:, 1]])
        for col in f.T:
            np.add.at(normal, col, face_n)
        normal = top_geo.unit(normal)
        # A spread direction across the sewn edges, not separate offsets for individual panels.
        for _ in range(3):
            normal = top_geo.unit(normal + _adjacent(normal, edges))
        dist = cKDTree(p[a]).query(p)[0]
        room, lip, thickness = _ease(p, normal, dist, split, full)
        room += np.maximum(0., ((anchor - p) * normal).sum(axis=1) - .0004)
        inner = p + normal * (room - thickness)[:, None]
        if saddle is not None:
            # A normal offset alone would turn the crest inside out where the crotch
            # radius is less than the outer ease. Lower the first courses together.
            x, y, z = p.T
            along = np.interp(y, saddle[:, 1], np.linspace(-1., 1., len(saddle)))
            rise = np.interp(y, saddle[:, 1], saddle[:, 2]) - z
            gather = top_geo.ss(.97, .60, np.abs(along)) * top_geo.ss(.025, .006, np.abs(x))
            gather *= top_geo.ss(.049, .011, rise) * top_geo.ss(-.015, .0, rise)
            drop = room[np.argmin(np.linalg.norm(p - saddle[len(saddle) // 2], axis=1))] - thickness
            inner[:, 2] += gather * (z - drop - inner[:, 2])
        if full:
            # Check the lining against the actual finished outer ply of each item underneath.
            meshes = {skin.o.name: skin.o.data for skin in ctx.mesh_w}
            for layer in covers:
                _stand_off(inner, normal, edges, meshes[layer], .001 if split else .0019)
        outer = inner + normal * (thickness + lip)[:, None]
        rim = np.column_stack((b, a, a + len(p), b + len(p)))
        faces = np.vstack((f, f[:, ::-1] + len(p), rim))
        # Keep outer, lining and folded-edge islands disjoint in one UV set.
        uv = uv * (.99, .48) + (.005, .005)
        u = np.linspace(.005, .995, len(rim) + 1)
        edge_uv = np.stack((u[1:], u[:-1], u[:-1], u[1:]), axis=-1)
        edge_uv = np.stack((edge_uv, np.broadcast_to([.49, .49, .51, .51], edge_uv.shape)), axis=-1)
        loops = np.concatenate((uv, uv[:, ::-1] + (0., .51), edge_uv)).reshape(-1, 2)
        colors = design.section("basics")
        base = "bottom" if split else "top"
        pair = (colors.get(fabric, colors[base]), colors.get(fabric + "_shadow", colors[base + "_shadow"]))
        if full and design.section("flat"):
            from .illustration import fabric as painted
            mat = painted("basic_" + fabric, "skirt" if split else "top", pair, rim=.40, rim_depth=.009)
        else:
            mat = toon.toon("basic_" + fabric, *pair, tones=toon.CLOTH, rim=.40, rim_depth=.009)
        turn = toon.toon("basic_turn", colors["piping"], colors["piping_shadow"], tones=toon.CLOTH, rim=.25)
        slots = np.r_[np.zeros(2 * len(f), int), np.ones(len(rim), int)]
        ink = colors["line"] if split else colors.get("line_light", colors["line"])
        mesh = top_geo.Mesh()
        tone = None
        if split:
            # The seam stays visible as a narrow fabric rib rather than a black
            # inverted hull through the fold. Material is still opaque on both plies.
            width = np.clip(np.ptp(p[:, 2]) * .045, .004, .008)
            cuff = top_geo.ss(p[:, 2].max()-.035, p[:, 2].max()-.086, p[:, 2])
            bound = cuff * top_geo.ss(width+.0007, width-.0007, dist)
            edge = bound[f].mean(axis=1) > .5
            slots[:len(f)][edge] = 2
            mat_rib = toon.toon("basic_" + fabric + "_rib", colors.get(fabric, colors[base]),
                                colors.get(fabric + "_shadow", colors[base + "_shadow"]),
                                tones=toon.CLOTH, rim=.19, rim_depth=.003)
            # Derive the fold tone from the active swatch, never a fixed character colour.
            sockets = mat_rib.node_tree.nodes["TOON"].inputs
            for key in ("Base", "Shade"):
                src = np.array(sockets[key].default_value)
                src[:3] *= .79
                sockets[key].default_value = tuple(src)
            for textile in (mat, mat_rib):
                shader = textile.node_tree.nodes["TOON"].inputs
                shader["HalfSoft"].default_value = .14
                # Softer tonal transitions on the two layers of the matte knit kit.
                if design.current().get("everyday"):
                    shader["Soft"].default_value = .41
                    shader["HalfSoft"].default_value = .35
                    shader["Hug"].default_value = .15
                    shader["CastScale"].default_value *= .56
                    shader["Shade"].default_value = tuple(
                        .70*np.array(shader["Shade"].default_value) + .30*np.array(shader["Base"].default_value))
                shader["Contact"].default_value *= .58
                shader["DeepScale"].default_value *= .62
            x = np.abs(p[:, 0])
            tone = np.tile(.32 + .68 * top_geo.ss(.002, .026, x), 2)
        mesh.add(np.vstack((outer, inner)), faces, weights, loops, slots, ts=tone)
        mats = [mat, turn, mat_rib] if split else [mat, turn]
        mesh.out(ctx, name, mats, outline=.0014 if full else .0008, line=ink, fine=1, taper=split)


def _adjacent(values: F64, edges: Ints) -> F64:
    """One-ring averages on sewn cloth, never across the gap between limbs."""
    i, j = edges.T
    degree = np.bincount(i, minlength=len(values)) + np.bincount(j, minlength=len(values))
    return np.column_stack([(np.bincount(i, v[j], len(v)) + np.bincount(j, v[i], len(v))) / degree
                            for v in values.T])


def _ease(p: F64, normal: F64, dist: F64, split: bool, full: bool) -> tuple[F64, F64, float]:
    x, _, z = p.T
    thickness = .00115 if full else .00072
    lip = top_geo.lip(dist, .007, .00065 if full else .00036, soft=.003)
    if full:
        room = np.full(len(p), float(body.cloth_offset(.0025)))
        if split:
            # Slightly flared outer legs, clear of both the elastic and the rolled inner cuffs.
            room += .007 * top_geo.ss(z.min() + .135, z.min(), z)
        else:
            waist = design.value("body", "navel")["centre"]
            room += .009 * top_geo.ss(waist + .075, waist - .023, z)
            # Narrow the two opposing allowances under the sleeve, leaving the shoulder free.
            level = design.value("top_geo", "bust")[2]
            under = top_geo.ss(.063, .088, np.abs(x)) * top_geo.ss(level + .014, level - .042, z)
            under *= top_geo.ss(level - .112, level - .075, z)
            room -= under * (.0017 + .0025 * top_geo.ss(.4, -.6, np.sign(x) * normal[:, 0]))
    else:
        room = np.full(len(p), .0033 if design.current()["foundation"] else .0024)
    if split:
        room += top_geo.lip(z.max() - z, .029, .00085 if full else .00044, soft=.005)
        # The saddle drops vertically. Only opposing medial walls share the tight inter-leg gap.
        facing = top_geo.ss(.025, .007, np.abs(x)) * top_geo.ss(.04, .78, -np.sign(x) * normal[:, 0])
        room += ((.0045 if full else .00195) - room) * facing
        # A turned edge with a soft binding and shallow stitch groove. Keep the
        # two confronting returns slim where the inside leg changes direction.
        width = np.clip((z.max()-z.min()) * .045, .004, .008)
        cuff = top_geo.ss(z.max()-.035, z.max()-.086, z)
        roll = .00076 * np.exp(-((dist - .38*width)/(.48*width))**2)
        turn = .00044 * np.exp(-((dist - width)/(.15*width))**2)
        room += cuff * (roll - turn) * (1. - .73 * facing)
        lip += cuff * .00045 * top_geo.ss(.56*width, 0., dist)
        lip *= 1. - .58 * facing
        inward = x * normal[:, 0] < 0.
        normal[inward, 0] *= np.tanh(np.abs(x[inward]) / .006)
    return room, lip, thickness


def _stand_off(lining: F64, normal: F64, edges: Ints, mesh, gap: float) -> None:
    """Only compare similarly oriented surfaces; exclude the return, hems and reverse ply."""
    from mathutils import Vector

    shell = mesh_io.positions(mesh)
    count = len(shell) // 2
    triangles = mesh_io.triangles(mesh)
    tree = mesh_io.surface_tree(shell[:count], triangles[(triangles < count).all(axis=1)])
    lift = np.zeros(len(lining))
    for i, q in enumerate(lining):
        point = Vector(q.tolist())
        hit, n, _, _ = tree.find_nearest(point, .012)
        if hit is None:
            continue
        along = n.dot(Vector(normal[i].tolist()))
        if along > .35:
            lift[i] = max(0., (gap - (point - hit).dot(n)) / along)
    if np.any(lift):
        lift = np.maximum(lift, _adjacent(lift[:, None], edges)[:, 0])
        lining += normal * lift[:, None]


def _carry(skins: list[rig.Skin], p: F64, edges: Ints, *, split: bool) -> dict[str, F64]:
    """Transfer deferred skin weights, including the shoulder arc and inner-thigh falloff."""
    positions = [mesh_io.positions(s.o.data) for s in skins]
    points = np.concatenate(positions)
    source: dict[str, F64] = {}
    offset = 0
    for skin, part in zip(skins, positions, strict=True):
        for bone, idx, weight in skin.weights:
            row = source.setdefault(bone, np.zeros(len(points)))
            row[np.asarray(idx) + offset] = weight
        offset += len(part)
    dist, idx = cKDTree(points).query(p, k=12)
    # Preserve coincident source vertices on the hip bridge and both cuffs.
    kernel = 1. / (dist**2 + (.00015 if split else .0014)**2)
    if split:
        exact = dist[:, 0] < 1.e-7
        kernel[exact] = dist[exact] < 1.e-7
        side = top_geo.ss(-.0035, .0035, p[:, :1])
        x = points[idx, 0]
        kernel *= np.where(x > .00001, side, np.where(x < -.00001, 1. - side, 1.))
    kernel /= kernel.sum(axis=1, keepdims=True)
    weights = {}
    for bone, values in source.items():
        w = (values[idx] * kernel).sum(axis=1)
        if not np.any(w):
            continue
        if not split:
            for _ in range(2):
                w = .5 * (w + _adjacent(w[:, None], edges)[:, 0])
        weights[bone] = np.tile(w, 2)
    return weights


def _levels(rings: F64, z: F64) -> F64:
    """Interpolate each column of the fitted horizontal rings at its own cutting height."""
    # The dorsal columns continue up the sloping nape, so each has its own heights.
    heights = rings[..., 2]
    i = np.arange(rings.shape[1])
    j = np.stack([np.searchsorted(heights[:, k], z[:, k]) for k in i], axis=1)
    j = np.clip(j, 1, len(rings) - 1)
    t = np.clip((z - heights[j-1, i]) / (heights[j, i] - heights[j-1, i]), 0., 1.)
    return rings[j - 1, i] + t[..., None] * (rings[j, i] - rings[j - 1, i])


def _cast(tree, p: F64, direction: F64, inward: float = 0.) -> F64:
    """Approach the skin from outside. A shoulder arc can also settle *below* the draft."""
    flat, rays = p.reshape(-1, 3), direction.reshape(-1, 3)
    far = .14
    lengths = np.zeros(len(flat))
    for i, (start, ray) in enumerate(zip(flat + far * rays, -rays, strict=True)):
        hit = tree.ray_cast(start.tolist(), ray.tolist(), far + inward)[3]
        if hit is not None:
            lengths[i] = far - hit
    return (flat + rays * lengths[:, None]).reshape(p.shape)


def _yoke(rings: F64, seam: float, inside: int, outside: int, inner: float, outer: float) -> None:
    """Grade the upper columns to the two strap widths without moving the skin surface."""
    column = np.arange(49)
    quarters = (column, 96 - column, 96 + column, (-column) % 192)
    for row in rings:
        z = row[0, 2]
        if z < seam - .090 or z > seam + .008:
            continue
        blend = top_geo.ss(seam - .090, seam - .008, z)
        for indices in quarters:
            arc = row[indices]
            x = np.maximum.accumulate(np.abs(arc[:, 0]))
            right = min(outer, .95 * x[-1])
            a, b = np.interp([min(inner, right - .012), right], x, column)
            u = np.interp(column, [0, inside, outside, 48], [0., a, b, 48.])
            u = column + blend * (u - column)
            j = np.minimum(u.astype(int), 47)
            row[indices] = arc[j] + (arc[j + 1] - arc[j]) * (u - j)[:, None]


def _sleeve(skin: rig.Skin, opening: F64) -> F64:
    """Register each sleeve meridian on its own shoulder station, then follow the arm."""
    arm = mesh_io.positions(skin.o.data)[:48 * 36].reshape(48, 36, 3)
    cols = np.arange(len(opening)) * 36. / len(opening)
    i = cols.astype(int)
    section = arm[:, i] + (arm[:, (i + 1) % 36] - arm[:, i]) * (cols - i)[:, None]
    root = np.argmin(np.linalg.norm(section[:34] - opening, axis=-1), axis=0).astype(float)
    for _ in range(5):
        root = .5 * root + .25 * (np.roll(root, 1) + np.roll(root, -1))
    t = np.linspace(0., 1., 29)[:, None]
    row = root + (37. - root) * t
    j, k = row.astype(int), np.arange(len(opening))
    p = section[j, k] + (section[j + 1, k] - section[j, k]) * (row - j)[..., None]
    # Travel across the axillary gap before descending, rather than folding the
    # sleeve back against the side seam as two nearly parallel vertical walls.
    medial = top_geo.ss(.38, .96, -np.cos(cols * top_geo.TAU / 36.))
    under = p + (opening - p) * np.maximum(0., 1. - t / .54)[..., None]**2
    p += (opening - p[0]) * (1. - top_geo.ss(0., .58, t))[..., None]
    piece = p + (under - p) * medial[:, None]
    if diameter := design.section("flat_cut").get("sleeve_diameter"):
        from .illustration import sleeve
        return sleeve(piece, t, diameter)
    return piece


def _shirt(ctx: rig.Ctx, lower: rig.Skin, chest: rig.Skin, arms: list[rig.Skin], full: bool, cut: dict) -> None:
    pattern = _Pattern()
    skins = [lower, chest, *arms]
    upper = [mesh_io.positions(s.o.data) for s in skins[1:]]
    rings = np.vstack((mesh_io.positions(lower.o.data).reshape(-1, 192, 3)[:-1], upper[0].reshape(-1, 192, 3)))
    rings = np.roll(rings, 96, axis=1)  # centre front at column zero
    crown = max(part[:, 2].max() for part in upper[1:])
    navel = design.value("body", "navel")["centre"]
    index = np.arange(192)
    a = index * top_geo.TAU / len(index)
    local = np.abs((index + 48) % 96 - 48)
    angle = local * top_geo.TAU / len(index)
    front = np.cos(a) >= 0.
    # The waist has independent front, side and rear stations. A side opening can
    # override only the flanks, leaving the centre chevron and lower back intact.
    side_z = cut.get("hem_side", navel + (-.087 if full else .036))
    front_z = cut.get("hem_front", side_z + (-.006 if full else .007))
    back_z = cut.get("hem_back", side_z + (-.012 if full else .004))
    hem = side_z + np.where(front, (front_z - side_z) * (1. - np.sin(angle)),
                            (back_z - side_z) * np.cos(angle)**2)
    if "window" in cut:
        hem += np.maximum(0., cut["window"] - hem) * top_geo.ss(.50, .90, angle)

    neck = np.where(front, cut.get("neck_front", crown - (.057 if full else .078)),
                    cut.get("neck_back", crown - (.048 if full else .062)))
    armhole = cut.get("armhole", crown - (.190 if full else .155))
    straps = not cut.get("strapless", False)
    # 18 front + 18 back + 36 across the shoulder = 72 sleeve edges.
    inside, outside = (13 if full else 17), 30
    seam = crown - .040
    if straps:
        crest = upper[1][np.argmax(upper[1][:, 2]), 0]
        _yoke(rings, seam, inside, outside, cut.get("strap_inner", crest * (.49 if full else .62)),
              cut.get("strap_outer", crest * (1.03 if full else .96)))
        u = np.minimum(1., local / inside)
        scoop = np.sin(.25 * top_geo.TAU * np.maximum(local - outside, 0.) / (48 - outside))
        top = neck + (seam - neck) * (.52 * u**2 + .48 * u**5) - (seam - armhole) * scoop
    else:
        # Broad, continuous training panel under a cut-away neckline and open shoulders.
        top = neck + (armhole - neck) * top_geo.ss(.41, 1.20, angle)
    if np.any(top - hem < .025):
        raise ValueError("运动上衣下摆与领口或腋口间距不足")
    t = np.linspace(0., 1., 81 if full else 57)[:, None]
    z = hem + (top - hem) * t
    p = _levels(rings, z)
    if straps:
        offsets = np.cumsum([0, *(len(part) for part in upper[:-1])])
        tris = [mesh_io.triangles(s.o.data) + off for s, off in zip(skins[1:], offsets, strict=True)]
        tree = mesh_io.surface_tree(np.concatenate(upper), np.concatenate(tris))
        mask = (z > armhole) & (local < 48)
        rays = np.zeros_like(p)
        rays[..., 1] = -np.sign(np.cos(a))
        p[mask] = _cast(tree, p[mask], rays[mask])
    torso = pattern.add(p)
    pattern.panel(torso, (0., 0., 1., .60))

    if straps:
        for side, arm in enumerate(arms):
            sign = 1 if side == 0 else -1
            fore = sign * np.arange(inside, outside + 1)
            back = 96 - fore
            # Cast an elliptical fan through the joined shoulder, not an arch of fixed height.
            phase = np.linspace(0., .5 * top_geo.TAU, 37)[:, None]
            start, end = p[-1, fore], p[-1, back]
            fan = np.zeros((len(phase), len(fore), 3))
            fan[..., 1] = -.5 * (end[:, 1] - start[:, 1]) * np.cos(phase)
            fan[..., 2] = (crown - seam) * np.sin(phase)
            strap = .5 * (start + end) + fan
            strap[1:-1] = _cast(tree, strap[1:-1], top_geo.unit(fan[1:-1]), .05)
            # Bridge the shallow groove where the shoulder head meets the trapezius.
            along = np.linspace(0., 1., len(fore))[None, :]
            arc = (1.-along)*strap[:, :1, 2] + along*strap[:, -1:, 2]
            strap[..., 2] += np.sin(phase)**2 * np.maximum(0., arc - strap[..., 2])
            strap[0], strap[-1] = start, end
            bridge = np.vstack((torso[-1, fore], pattern.add(strap[1:-1]), torso[-1, back]))
            pattern.panel(bridge, (side * .5, .62, .135, .36), closed=False, reverse=side == 1)
            if full:
                across = sign * np.arange(96 - outside - 1, outside, -1)
                hole = np.r_[bridge[18:, -1], torso[-1, across], bridge[:18, -1]]
                opening = np.vstack((strap[18:, -1], p[-1, across], strap[:18, -1]))
                sleeve = _sleeve(arm, opening)
                grid = np.vstack((pattern.add(sleeve[:0:-1]), hole))
                pattern.panel(grid, (side * .5 + .15, .62, .34, .36), reverse=side == 1)
    if full:
        pattern.finish(ctx, "basic_tee", "tee", skins, ("basic_tank", "basic_outer_shorts"))
    else:
        pattern.finish(ctx, "basic_tank", "top", skins)


def _cuff_rows(thigh: F64, hem: float) -> F64:
    """Cut around each column, from the curved folded edge up to the socket seam."""
    a = np.arange(thigh.shape[1]) * top_geo.TAU / thigh.shape[1]
    outside, rear = np.cos(a), np.sin(a)
    # Higher over the outer seam, a little longer over the rear leg; soften the
    # low point on the inner track rather than stretching one long terminal quad.
    rise = min(.011, .32 * (thigh[-1, 0, 2] - hem))
    low = hem + rise * (.80*outside - .35*rear - .32*rear**2 + .18*outside*rear)
    support = np.array([0., .0014, .0035, .0058, .0074, .0088, .0104, .013])[:, None]
    remain = thigh[-1, 0, 2] - low
    scale = np.minimum(1., .42*remain / support[-1, 0])
    band = low + support*scale
    count = max(5, int((remain.max() - support[-1, 0])/.007))
    grid = np.vstack((band[:-1], np.linspace(band[-1], low + remain, count+1)[:-1]))
    return _levels(thigh, grid)


def _shorts(ctx: rig.Ctx, lower: rig.Skin, seat: rig.Skin, legs: list[rig.Skin], full: bool, cut: dict) -> None:
    pattern = _Pattern()
    hp = mesh_io.positions(seat.o.data)
    faces, uv, trunk, saddle, branches = pelvis.layout()
    torso = mesh_io.positions(lower.o.data).reshape(-1, 192, 3)
    thighs = [mesh_io.positions(s.o.data)[:44 * 36].reshape(44, 36, 3) for s in legs]
    base = float(torso[0, 0, 2])
    waist = cut.get("waist", design.value("body", "navel")["centre"] - (.021 if full else .036))
    hem = cut.get("leg_hem", base - (.205 if full else .145))
    high = hem >= thighs[0][-1, 0, 2] - .002
    seam = -1
    cuffs = {}
    if high:
        for key, thigh in zip(("L", "R"), thighs, strict=True):
            seam, cuffs[key] = pelvis.cuff_tracks(hp, branches[key], hem, thigh)
        # Keep the entire saddle, then join each rounded opening as one strip.
        keep = np.zeros(len(hp), dtype=bool)
        keep[np.concatenate(trunk)] = True
        for branch in branches.values():
            keep[np.concatenate(branch[:seam+1])] = True
        include = keep[faces].all(axis=1)
        faces, uv = faces[include], uv[include]
    used = np.unique(faces)
    ids = np.full(len(hp), -1, int)
    ids[used] = pattern.add(hp[used])
    pattern.faces.append(ids[faces])
    pattern.uv.append(uv * (1., .39) + (0., .29))

    band = waist + .0035 * np.cos(top_geo.TAU * np.arange(192) / 192.)
    rows = torso[(torso[:, 0, 2] > base) & (torso[:, 0, 2] < band.min() - .006)]
    edge = _levels(torso, np.stack((band - .0035, band)))
    belt = np.vstack((ids[trunk[0]], pattern.add(rows), pattern.add(edge)))
    pattern.panel(belt, (0., .70, 1., .30))

    for side, (key, thigh) in enumerate(zip(("L", "R"), thighs, strict=True)):
        cuff = cuffs[key] if high else _cuff_rows(thigh, hem)
        grid = np.vstack((pattern.add(cuff), ids[branches[key][seam]]))
        pattern.panel(grid, (side * .5, 0., .49, .27), reverse=side == 1)
    skins = [lower, seat, *legs]
    if full:
        pattern.finish(ctx, "basic_outer_shorts", "shorts", skins, ("basic_shorts",), saddle=hp[saddle])
    else:
        pattern.finish(ctx, "basic_shorts", "bottom", skins, saddle=hp[saddle])


def _clear_layers(ctx: rig.Ctx, legs: list[rig.Skin], cut: dict) -> None:
    """Fit nearby lining and recessed mounts to the actual sewn ply before binding.
    Only the neighbouring pieces listed in the clothing pattern receive this offset.
    """
    panels = cut.get("clearance", ())
    if not panels:
        return
    parts = {ob.name: ob for ob in ctx.objs}
    mesh = parts["basic_shorts"].data
    shell = mesh_io.positions(mesh)
    count = len(shell)//2
    triangles = mesh_io.triangles(mesh)
    tree = mesh_io.surface_tree(shell[:count], triangles[(triangles < count).all(axis=1)])
    lo, hi = shell[:, 2].min(), shell[:, 2].max()
    for label, zone, gap in panels:
        if zone not in ("L", "R", "front", "back") or gap < 0.:
            raise ValueError("贴合分区或间距无效：" + label)
        obj = parts[label]
        before = mesh_io.positions(obj.data)
        p = before.copy()
        if zone in ("L", "R"):
            # A gathered lining needs its own leg centre. Never expand towards
            # the opposite thigh or use the full waist as a radial origin.
            section = mesh_io.positions(legs[int(zone == "R")].o.data)[:44*36].reshape(44, 36, 3)
            axis = section.mean(axis=1)
            select = np.flatnonzero(p[:, 2] > lo-.078)
            centre = np.column_stack([np.interp(p[select, 2], axis[:, 2], col) for col in axis.T])
            centre[:, 2] = p[select, 2]
            rays = top_geo.unit(p[select] - centre)
            # At the inner wall keep space between the two linings.
            for i, start, ray in zip(select, centre, rays, strict=True):
                z = start[2]
                start[2] = max(z, lo+.033)
                hit, _, _, length = tree.ray_cast(start.tolist(), ray.tolist(), .125)
                if hit is None:
                    continue
                radius = np.linalg.norm(p[i, :2] - start[:2])
                scale = top_geo.ss(lo-.078, lo-.004, z)
                p[i] += scale * (length + gap - radius) * ray
        else:
            # Front and back panels lift as a unit: do not crush their double
            # thickness by projecting both sides onto the same envelope.
            sign = 1. if zone == "back" else -1.
            x, y, z = p.T
            band = top_geo.ss(lo-.018, lo+.003, z)*top_geo.ss(hi+.025, hi-.004, z)
            band *= top_geo.ss(.023, .049, sign*y)*top_geo.ss(.135, .091, sign*y)
            band *= top_geo.ss(.110, .073, np.abs(x))
            margin = 0.
            for i in np.flatnonzero(band > .25):
                start = (x[i], sign*.24, float(np.clip(z[i], lo+.010, hi-.009)))
                hit, _, _, _ = tree.ray_cast(start, (0., -sign, 0.), .24)
                if hit is not None:
                    margin = max(margin, (sign*(hit[1] - y[i]) + gap)/band[i])
            y += sign * band * min(.014, margin)
        delta = 1000.*(p - before)
        top_geo.remap_mm(obj, lambda v: v + delta, tolerance=1e-5)
        print("LAYER_EASE_MM", label, round(float(np.linalg.norm(delta, axis=1).max()), 3), flush=True)


def build(ctx: rig.Ctx, outfit: str) -> None:
    """Dress the refined neutral mesh before Ctx.finish and the shared morph field."""
    if outfit not in ("underwear", "full"):
        raise ValueError(f"未知的基础服装方案：{outfit}")
    names = design.value("body", "names")
    parts = {skin.o.name: skin for skin in ctx.mesh_w}
    lower = parts[names["lower_torso"]]
    arms = [parts[names["upperarm"][side]] for side in ("L", "R")]
    legs = [parts[names["leg"][side]] for side in ("L", "R")]
    full = outfit == "full"
    cut = {} if full or design.current()["foundation"] else design.section("basics").get("cut", {})
    _shorts(ctx, lower, parts[pelvis.NAME], legs, full, cut)
    _clear_layers(ctx, legs, cut)
    _shirt(ctx, lower, parts[names["torso"]], arms, full, cut)
