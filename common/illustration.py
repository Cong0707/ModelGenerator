"""Convert a front-view cut sheet into binding-space dimensions and garment anchors.

A single image measures projections, not depth. Keep the measurements public
on all designs. A ready-to-wear template may also cut a starter overskirt.
"""
from __future__ import annotations

from math import isfinite
import re


_LENGTHS = ("waist_z", "skirt_length", "hem_width", "sleeve_diameter")


def measure(source, scale):
    """Input is in image heights, measured up from the floor; +X is image right."""
    def real(x):
        return type(x) in (float, int) and isfinite(x)

    if not isinstance(source, dict) or set(source).difference((*_LENGTHS, "tones", "mounts")):
        raise ValueError("未知立绘量体项")
    sizes = {k: source[k] for k in _LENGTHS if k in source}
    if any(not real(v) or not 0 < v <= (2 if k == "hem_width" else 1) for k, v in sizes.items()):
        raise ValueError("立绘量体必须是有限的正投影比例")
    if sizes.get("skirt_length", 0) >= sizes.get("waist_z", 1):
        raise ValueError("下摆不能落在地面以下")
    tones, mounts = source.get("tones", {}), source.get("mounts", {})
    if not isinstance(tones, dict) or not isinstance(mounts, dict):
        raise ValueError("色阶和挂件均须有明确分区")
    for key, row in tones.items():
        if (key not in ("top", "skirt", "trim") or not isinstance(row, (tuple, list)) or len(row) != 3
                or not all(isinstance(q, str) and re.fullmatch(r"#[a-fA-F0-9]{6}", q) for q in row)):
            raise ValueError(f"色阶应按暗、中、亮给出三种六位色值：{key}")
    for name, item in mounts.items():
        if (not isinstance(name, str) or not name.isidentifier() or not isinstance(item, (tuple, list))
                or len(item) != 3 or not all(map(real, item)) or abs(item[0]) > 1
                or not (0 <= item[1] <= 1 and 0 < item[2] < 1)):
            raise ValueError(f"挂点应为可见中心横距、离地高、半径：{name}")
    return dict(dimensions_m={k: scale*v for k, v in sizes.items()}, tones=tones,
                targets_m={name: tuple(scale*c for c in item) for name, item in mounts.items()})


def fabric(name, role, palette, **look):
    from . import design, toon
    triad = design.section("flat").get("tones", {}).get(role)
    if triad:
        dark, base, gloss = triad
        return toon.toon(name, base, dark, spec=.08, spec_col=gloss, tones=toon.CLOTH, **look)
    return toon.toon(name, *palette, tones=toon.CLOTH, **look)


def pin_targets(scene, layers, sheet):
    """Intersect visible front rays with evaluated garments. Return no depth on a miss."""
    if not sheet["targets_m"]:
        return {}
    from . import body_evidence, mesh_io
    names = layers["outer"] or layers["base"]
    patches = body_evidence.posed_surfaces(scene, names)
    trees = {key: mesh_io.surface_tree(*piece) for key, piece in patches.items()}
    start = min(float(p[:, 1].min()) for p, _ in patches.values()) - .01
    result = {}
    for name, (x, z, radius) in sheet["targets_m"].items():
        best = None
        for panel, tree in trees.items():
            p, normal, index, distance = tree.ray_cast((x, start, z), (0, 1, 0))
            if p is not None and (best is None or distance < best[0]):
                best = (distance, dict(panel=panel, triangle=index, world_m=tuple(p),
                                       normal=tuple(normal), visible_radius_m=radius))
        result[name] = best[1] if best else None
    return result


def sleeve(points, t, diameter):
    """Grade the sleeve radially without moving its sewn armhole or compressing the support."""
    import numpy as np
    from .catmull import smoothstep
    axis = points.mean(axis=1, keepdims=True)
    rays = points - axis
    original = 2*np.linalg.norm(rays[-1], axis=1).mean()
    scale = max(1., diameter/max(original, 1.e-8))
    return points + (scale-1.)*smoothstep(0., .94, t)[..., None]*rays


def cut_skirt(ctx, spec):
    """A lined, closed first pattern over the actual underlying sports outfit.
    The half-width and drop are projections; ease and depth come from the real support.
    """
    import numpy as np
    from . import body, design, mesh_io, pelvis
    from .cloth_panels import PlyMap
    from .gathers import Gathers
    from .top_geo import TAU

    length, width, waist = (spec[k] for k in ("skirt_length", "hem_width", "waist_z"))
    names = design.value("body", "names")
    under = {names["torso"], names["lower_torso"], *names["leg"].values(), pelvis.NAME, "basic_outer_shorts"}
    cloud = np.vstack([mesh_io.positions(o.data) for o in ctx.objs if o.name in under])
    # Sample an enclosing tube with clearance for the lining. Do not infer the
    # unseen depth of the dress by interpreting its apparent width as a radius.
    course = np.linspace(0., 1., max(32, int(length / .014)))
    levels = waist - course*length
    rr = np.linalg.norm(cloud[:, :2], axis=1)
    centres = np.abs(cloud[:, 2] - levels[:, None]) < max(.018, length/len(course))
    limit = np.max(np.where(centres, rr, 0.), axis=1) + .018
    base = np.maximum.accumulate(limit)
    radius = np.maximum(base, base[0] + (width*.5-base[0])*course**1.14)
    depth = np.maximum(base, base[0] + (radius-base[0])*.68)
    count = int(np.clip(np.rint(TAU*radius[-1]/.09), 12, 56))
    pattern = Gathers(np.linspace(0., TAU, count+1), 12, np.full(count, 36.), root=6., power=.8)
    def section(v, angle, wave):
        return waist - length*v, wave * (.001 + .035*radius[-1]*v)
    def surface(angle, z, ripple):
        a = np.interp(z, levels[::-1], radius[::-1])
        b = np.interp(z, levels[::-1], depth[::-1])
        return np.stack(((a+ripple)*np.sin(angle), -(b+ripple)*np.cos(angle), z), axis=-1)
    shell = pattern.loft(course, section, surface)
    grid = shell.points
    row, col = grid.shape[:2]
    inner = grid.copy()
    inner[..., :2] -= .0015 * grid[..., :2] / np.linalg.norm(grid[..., :2], axis=2, keepdims=True)
    cut = PlyMap((row, col), ring=True)
    xyz = cut.points(grid, inner)
    uv = cut.loops(shell.angle/TAU, np.broadcast_to(1.-course[:, None], (row, col))).reshape(-1,4,2)
    uv[..., 1] = uv[..., 1]*.46 + np.where(cut.under, .54, 0.)[:, None]
    end = np.arange(col)
    start = np.r_[end, end + (row-1)*col]
    stop = np.r_[np.roll(end,-1), np.roll(end,-1) + (row-1)*col]
    edge = np.column_stack((start, stop, stop+row*col, start+row*col))
    edge[col:] = edge[col:, ::-1]
    face = np.vstack((cut.faces, edge))
    u = np.arange(2*col+1)/(2*col)
    rim = np.stack((u[:-1], u[1:], u[1:], u[:-1]), axis=1)
    bands = np.stack((rim, np.broadcast_to((.47,.47,.53,.53), rim.shape)), axis=-1)
    loops = np.vstack((uv, bands)).reshape(-1,2)
    indices = cut.materials(np.where(course[:-1,None] < .95, 0, 1), 0)
    indices = np.r_[indices, np.ones(len(edge), int)]
    colors = design.section("basics")
    base_mat = fabric("draft_field", "skirt", (colors["bottom"], colors["bottom_shadow"]))
    binding = fabric("draft_binding", "trim", (colors["piping"], colors["piping_shadow"]))
    weights = [(name, np.flatnonzero(w > 0), w[w > 0]) for name, w in body.weights(xyz).items() if np.any(w > 0)]
    ctx.mesh("draft_skirt", xyz, face, [base_mat, binding], weights, loops, mat_idx=indices, outline=.0014)
