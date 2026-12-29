"""Fit a lined, tubular garment and its trimmings in a common bind frame (metres)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from . import mesh_io
from .top_geo import TAU, gnorm, remap_mm, ss, unit


def _surface(objects, origin, axis, low, high):
    """Keep triangles spanning the band, even on sparsely sampled long panels."""
    vertices, faces, offset = [], [], 0
    for obj in objects:
        points = mesh_io.positions(obj.data)
        z = (points - origin) @ axis
        tri = mesh_io.triangles(obj.data)
        heights = z[tri]
        inside = (heights.min(1) <= high) & (heights.max(1) >= low)
        if inside.any():
            ids, indices = np.unique(tri[inside].ravel(), return_inverse=True)
            vertices.append(points[ids])
            faces.append(indices.reshape(-1, 3) + offset)
            offset += len(ids)
    if not faces:
        raise ValueError("量体范围内没有支承面或衣片")
    points = np.concatenate(vertices)
    reach = float(np.linalg.norm(points - origin, axis=1).max())
    return mesh_io.surface_tree(points, np.concatenate(faces)), reach


def _radii(surface, centres, directions, *, outside):
    tree, reach = surface
    radii = np.full((len(centres), len(directions)), np.nan)
    # Outside in: outermost supporting layer. Inside out: first lining,
    # rolled hem or recessed seam, not the nominal pattern radius.
    rays = (-directions if outside else directions).tolist()
    for i, centre in enumerate(centres):
        starts = (centre + reach * directions).tolist() if outside else [centre.tolist()] * len(rays)
        for j, (start, ray) in enumerate(zip(starts, rays, strict=True)):
            d = tree.ray_cast(start, ray, reach)[3]
            if d is not None:
                radii[i, j] = reach - d if outside else d
    return radii


def _outer_only(support, targets):
    fixed = {o.name for o in support}
    unsafe = [(o.name, o.get("garment_layer")) for o in targets
              if o.get("garment_layer") != "outer" or o.name in fixed]
    if unsafe:
        raise ValueError(f"只允许对独立外装放量：{unsafe}")
    if len({o.name for o in targets}) != len(targets):
        raise ValueError("同一件外装不能在同一分区重复放量")
    return fixed


def release(support, lining, trim, *, origin, axis, window, gap, feather, radial_fade=None):
    """Move only outer cloth. Window: free / fully fitted / fitted / free stations.
    Feather spans axial metres and radians. Gap is extra air beyond the real lining.
    All plies and ornaments sample the same periodic *additive* radial displacement.
    """
    targets = (*lining, *trim)
    fixed = _outer_only(support, targets)
    low, first, last, high = window
    if not low < first < last < high or gap <= 0 or not np.linalg.norm(axis):
        raise ValueError("量体轴、渐消区间或净距无效")
    axis = unit(np.asarray(axis, float))
    origin = np.asarray(origin, float)
    x = unit(np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))]))
    y = np.cross(axis, x)
    stations = np.linspace(low, high, max(32, int(np.ceil((high - low) / gap)) + 1))
    centres = origin + stations[:, None] * axis
    angles = np.arange(144)[:, None] * TAU / 144
    rays = np.cos(angles) * x + np.sin(angles) * y
    body = _radii(_surface(support, origin, axis, low, high), centres, rays, outside=True)

    def measure():
        shell = _surface(lining, origin, axis, low, high)
        return _radii(shell, centres, rays, outside=False) - body

    before = measure()
    core = ((stations >= first) & (stations <= last))[:, None]
    valid = np.isfinite(before)
    if not (core & valid).any():
        raise ValueError("衣片与支承面无共同量体射线：" + lining[0].name)
    need = np.where(valid, np.maximum(gap - before, 0.), 0.)
    # Bridge open pattern slits and gaps between separate panels. Low-frequency
    # grading carries a recessed fold out as a unit instead of ironing it flat.
    for column, mask in zip(need.T, valid.T, strict=True):
        if mask.any():
            column[~mask] = np.interp(stations[~mask], stations[mask], column[mask])
    width = np.array([feather[0] / (stations[1] - stations[0]), feather[1] * len(rays) / TAU])
    field = gaussian_filter(need, width, mode=("nearest", "wrap"))
    for scale in (.65, .35):
        field += gaussian_filter(np.maximum(need - field, 0.), width * scale, mode=("nearest", "wrap"))
    field = np.maximum(field, need)

    # A fold represented by sparse stations interpolates the displacements
    # of its corners. Close the residual deficit measured on the actual new
    # triangles, rather than increasing the whole pattern radius.
    total, moved = {}, 0
    for step in range(4):
        for obj in targets:
            points = mesh_io.positions(obj.data)
            depth = (points - origin) @ axis
            mask = (depth > low) & (depth < high)
            if not mask.any():
                continue
            z = depth[mask]
            ray = points[mask] - origin - z[:, None] * axis
            angle = np.arctan2(ray @ y, ray @ x) % TAU
            u = np.minimum((z - low) * (len(stations) - 1) / (high - low), len(stations) - 1.)
            v = angle * (len(rays) / TAU)
            i, j = np.minimum(u.astype(int), len(stations) - 2), v.astype(int) % len(rays)
            a, b = u - i, v - np.floor(v)
            k = (j + 1) % len(rays)
            amount = ((1 - a) * ((1 - b) * field[i, j] + b * field[i, k])
                      + a * ((1 - b) * field[i + 1, j] + b * field[i + 1, k]))
            amount *= ss(low, first, z) * ss(high, last, z)
            if radial_fade is not None:
                inner, outer = radial_fade
                amount *= ss(outer, inner, np.linalg.norm(ray, axis=1))
            if not amount.any():
                continue
            delta = np.zeros_like(points)
            delta[mask] = unit(ray) * (1000. * amount[:, None])
            total[obj.name] = total.get(obj.name, 0.) + float(amount.max())
            # Add the same bind delta to every key; never resample a posed key.
            count = remap_mm(obj, lambda p: p + delta, tolerance=1e-5)
            if not step:
                moved += count

        after = measure()
        paired = core & valid & np.isfinite(after)
        if not paired.any():
            raise ValueError("放量后丢失量体截面：" + lining[0].name)
        if float(after[paired].min()) >= gap * .5:
            break
        short = np.where(core & np.isfinite(after), np.maximum(gap * .7 - after, 0.), 0.)
        spread = tuple(1 + 2 * int(np.ceil(v)) for v in width)
        patch = maximum_filter(short, size=spread, mode=("nearest", "wrap"))
        field = gaussian_filter(patch, width * .5, mode=("nearest", "wrap"))
    if (after[paired] < 0.).any():
        raise ValueError(f"衣装核心区仍有负余量：{lining[0].name} {after[paired].min()*1000.:.4f} mm")
    for panel in lining:
        panel["lining_support"] = "\n".join(sorted(fixed))
    peak = max(total.values(), default=0.)
    print("LAYER_EASE_MM", lining[0].name, round(peak * 1000., 3), flush=True)
    print("RADIAL_FIT_MM", lining[0].name, "moved", moved, "rays", int(paired.sum()),
          "before", round(float(before[paired].min()) * 1000., 3),
          "after", round(float(after[paired].min()) * 1000., 3), flush=True)


def bend_cap(panel, backing, *, start, end, turn, gap, phase):
    """Lead a closed cap around the bent root of a swept support.

    The support is in courses with a centre fan; the cap uses courses and a
    closing polygon. Phase is the fraction of a support turn at the cloth seam.
    Both meshes keep their own point count and longitudinal spacing.
    """
    _outer_only([backing], [panel])
    source, skin = mesh_io.positions(panel.data), mesh_io.positions(backing.data)
    n = max(len(f.vertices) for f in panel.data.polygons)
    m = int((mesh_io.triangles(backing.data) == len(skin) - 1).any(axis=1).sum())
    if min(n, m) < 4 or len(source) % n or (len(skin) - 1) % m:
        raise ValueError("袖山和支承面必须保留环序与封顶：" + panel.name)
    cloth, body = source.reshape(-1, n, 3), skin[:-1].reshape(-1, m, 3)
    along = np.asarray(end) - start
    along /= along @ along
    u = (cloth.mean(1) - start) @ along
    v = (body.mean(1) - start) @ along
    join, free = turn
    cut = int(np.argmin(np.abs(u - join)))
    if cut < 3 or u[cut] > v[-1]:
        raise ValueError("闭口放样缺少转折站：" + panel.name)

    # Match the folded-back section by arc length, not by height: two courses
    # can share a height on the inside of the bend. The straight section and
    # the distal grading remain in the original frame.
    def arc(rings):
        return np.r_[0., np.cumsum(np.linalg.norm(np.diff(rings, axis=0), axis=2).mean(1))]

    route = arc(body)
    target = np.interp(u, np.maximum.accumulate(v), route)
    entry = arc(cloth[1:cut + 1])
    target[0] = 0.
    target[1:cut + 1] = target[cut] * entry / entry[-1]
    i = np.interp(target, route, np.arange(len(body)))
    j = np.minimum(i.astype(int), len(body) - 2)
    rings = body[j] + (body[j + 1] - body[j]) * (i - j)[:, None, None]
    col = ((np.arange(n) / n + phase) % 1.) * m
    k = col.astype(int)
    base = rings[:, k] + (rings[:, (k + 1) % m] - rings[:, k]) * (col - k)[None, :, None]
    normal = gnorm(base, True)
    if ((base - base.mean(1, keepdims=True)) * normal).sum() < 0.:
        normal = -normal

    # Replace only the broad draft, keeping the local relief of every fold.
    draft = gaussian_filter(cloth, (.55, .018 * n, 0.), mode=("nearest", "wrap", "nearest"))
    relief = cloth - draft
    floor = maximum_filter(-(relief * normal).sum(2), size=(3, 9), mode=("nearest", "wrap"))
    room = ((draft - base) * normal).sum(2) * ss(u[1], join, u)[:, None]
    space = np.maximum(gap + np.maximum(floor, 0.), room)
    cap = base + normal * space[..., None] + relief
    # Carry the closing polygon beyond the *actual* end plane. A straight
    # cylinder would run through the bend, even if the side clearances pass.
    root = body[0].mean(0)
    axis = unit(np.cross(body[0, 0] - root, body[0, m // 4] - root))
    if axis @ (body[1].mean(0) - root) < 0.:
        axis = -axis
    cap[0] = base[0] - (2. * gap + (base[0] - root) @ axis)[:, None] * axis
    delta = (cap - cloth) * ss(free, join, u)[:, None, None]
    shift = 1000. * delta.reshape(-1, 3)
    remap_mm(panel, lambda p: p + shift, tolerance=1e-5)
    print("CAP_RETURN_MM", panel.name, "root", round(float(np.linalg.norm(delta[0].mean(0))) * 1000., 3),
          "courses", cut + 1, flush=True)
    return body[np.argmin(np.abs(v - .5 * join))].mean(0)


def release_dome(support, panel, followers, *, origin, rise, gap, feather, rigid=()):
    """Fit an open or capped panel on a local angular chart above a seam.

    The origin belongs inside this support, never on its far side. Probe both
    directions up to that origin: narrow loops can fall between panel vertices
    and a deep crease can fall between support vertices. The same chart moves
    the adjoining trims, without changing the existing whole-panel registration.
    """
    _outer_only(support, (panel, *followers, *rigid))
    low, high = rise
    origin = np.asarray(origin, float)
    base, faces = mesh_io.positions(panel.data), mesh_io.triangles(panel.data)
    points, triangles, off = [], [], 0
    for obj in support:
        part = mesh_io.positions(obj.data)
        tri = mesh_io.triangles(obj.data)
        points.append(part)
        triangles.append(tri[part[tri, 2].max(1) >= low] + off)
        off += len(part)
    backing = np.concatenate(points)
    tree = mesh_io.surface_tree(backing, np.concatenate(triangles))
    back = backing[backing[:, 2] >= low] - origin
    reach = float(np.linalg.norm(back, axis=1).max() + gap)
    lengths = np.linalg.norm(back, axis=1) + gap
    paths = unit(back).tolist()
    centre = origin.tolist()
    pixels = 128
    modes = ("nearest", "wrap")
    width = np.asarray(feather) * (pixels / np.pi)

    def chart(ray):
        x, y, z = ray.T
        u = np.arctan2(z, np.hypot(x, y)) / np.pi + .5
        v = np.arctan2(y, x) % TAU
        return np.minimum(u * pixels, pixels - 1.), v * (pixels / np.pi)

    def sample(field, rays):
        u, v = chart(rays)
        i, j = np.minimum(u.astype(int), pixels - 2), v.astype(int) % (2 * pixels)
        a, b = u - i, v - np.floor(v)
        k = (j + 1) % (2 * pixels)
        return ((1. - a) * ((1. - b) * field[i, j] + b * field[i, k])
                + a * ((1. - b) * field[i + 1, j] + b * field[i + 1, k]))

    active = base[:, 2] > low
    rays = unit(base - origin)
    starts, inward = (origin + reach * rays[active]).tolist(), (-rays[active]).tolist()
    links = np.nonzero(active)[0]
    u, v = chart(rays)
    index = (np.rint(u).astype(int), np.rint(v).astype(int) % (2 * pixels))
    fade = ss(low, high, base[:, 2])
    current = base.copy()
    total = np.zeros((pixels, 2 * pixels))
    history = []
    for iteration in range(5):
        cloth = mesh_io.surface_tree(current, faces)
        hits = cloth.overlap(tree)
        history.append(len(hits))
        if (iteration and not hits) or iteration == 4:
            break
        need = np.zeros(len(base))
        distance = np.linalg.norm(current - origin, axis=1)
        for i, start, ray in zip(links, starts, inward, strict=True):
            d = tree.ray_cast(start, ray, reach)[3]
            if d is not None:
                need[i] = max(0., reach - d + gap - distance[i])
        # Reverse probes stop at the local support plus air: a disconnected
        # opposite wall or a far-away open hem cannot pull on this panel.
        for ray, length in zip(paths, lengths, strict=True):
            _, _, face, d = cloth.ray_cast(centre, ray, float(length))
            if d is not None:
                ids = faces[face]
                need[ids] = np.maximum(need[ids], length - d)
        if hits:
            ids = faces[np.unique([i for i, _ in hits])].ravel()
            need[ids] = np.maximum(need[ids], gap)
        field = np.zeros_like(total)
        np.maximum.at(field, index, need * (fade > 0.))
        spread = tuple(1 + 2 * int(np.ceil(s)) for s in width)
        smooth = gaussian_filter(maximum_filter(field, size=spread, mode=modes), width, mode=modes)
        field = np.maximum(field, smooth)
        total += field
        current = base + rays * (sample(total, rays) * fade)[:, None]

    move = current - base
    remap_mm(panel, lambda p: p + 1000. * move, tolerance=1e-5)
    # A loose overlayer must not inherit the entire lift of a buried seam.
    # Fade over more than twice the peak shift to keep the layer order.
    if followers:
        nearby = cKDTree(base)
        contact = 7. * gap
        free = contact + 2. * max(gap, float(total.max()))
    for obj in followers:
        points = mesh_io.positions(obj.data)
        directions = unit(points - origin)
        amount = sample(total, directions) * ss(low, high, points[:, 2])
        amount *= ss(free, contact, nearby.query(points)[0])
        shift = directions * (1000. * amount[:, None])
        remap_mm(obj, lambda p: p + shift, tolerance=1e-5)
    if rigid:
        mount = np.concatenate([mesh_io.positions(o.data) for o in rigid]).mean(0, keepdims=True)
        direction = unit(mount - origin)
        shift = direction * (1000. * sample(total, direction) * ss(low, high, mount[:, 2]))[:, None]
        for obj in rigid:
            remap_mm(obj, lambda p: p + shift, tolerance=1e-5)
    print("DOME_FIT_MM", panel.name, "bind_contacts", history,
          "peak", round(float(np.linalg.norm(move, axis=1).max()) * 1000., 3), flush=True)
