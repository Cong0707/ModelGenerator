"""只量取当次装配的静息笼、姿态网格与原生驱动；不重建或切换角色。"""
from __future__ import annotations

import numpy as np

from . import evidence, mesh_io, section_sheet
from .pelvis import NAME as BRIDGE


def posed_surfaces(scene, names):
    """Copy data out of the dependency graph before restoring the modifiers."""
    import bpy

    changed = []

    def temporarily(mod, prop, value):
        old = getattr(mod, prop)
        if old != value:
            changed.append((mod, prop, old))
            setattr(mod, prop, value)

    try:
        for name in names:
            for mod in scene.objects[name].modifiers:
                if mod.type == "SUBSURF":
                    temporarily(mod, "levels", mod.render_levels)
                ink = ((mod.type == "SOLIDIFY" and mod.name == "Outline")
                       or (mod.type == "NODES" and mod.name == "Push"))
                # Drawn may set actual positions from the ear canvas. Keep it in the evaluation.
                temporarily(mod, "show_viewport", not ink and mod.show_render)
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        result = {}
        for name in names:
            obj = scene.objects[name].evaluated_get(graph)
            mat = np.asarray(obj.matrix_world)
            pos = mesh_io.positions(obj.data) @ mat[:3, :3].T + mat[:3, 3]
            result[name] = pos, mesh_io.triangles(obj.data)
        return result
    finally:
        for mod, prop, state in reversed(changed):
            setattr(mod, prop, state)
        bpy.context.view_layer.update()


def _span(points):
    """Rigid-motion invariant dimensions along the three principal axes (mm)."""
    centred = points - points.mean(axis=0)
    axes = np.linalg.svd(centred, full_matrices=False)[2]
    return (np.ptp(centred @ axes.T, axis=0)*1000.).tolist()


def _shell(points, faces):
    """沿薄轴双向投射，量外表面间弦长；不把点云包围盒当耳壁厚度。"""
    centre = points.mean(axis=0)
    u, v, n = np.linalg.svd(points-centre, full_matrices=False)[2]
    tree = mesh_io.surface_tree(points, faces)
    projected = (points-centre) @ np.stack((u, v, n)).T
    span = np.ptp(projected, axis=0)
    reach = float(span.max())
    chords, first, last = [], [], []
    lines = np.linspace(-.35, .35, 9)
    for x in lines:
        for y in lines:
            origin = centre + x*span[0]*u + y*span[1]*v
            a = tree.ray_cast(origin + reach*n, -n, 2.*reach)[3]
            b = tree.ray_cast(origin - reach*n, n, 2.*reach)[3]
            if a is None or b is None:
                continue
            first.append(reach-a)
            last.append(b-reach)
            chords.append((2.*reach-a-b)*1000.)
    return dict(axis_span_mm=(span*1000.).tolist(), valid_rays=len(chords), sample_count=len(lines)**2,
                chord_mm_p10_p50_p90=np.percentile(chords, (10, 50, 90)).tolist() if chords else None,
                face_relief_mm=[float(np.ptp(f)*1000.) for f in (first, last)] if chords else None)


def _morphs(mesh):
    """A driver count alone cannot prove that a key changes vertex coordinates."""
    keys = mesh.shape_keys
    if keys is None:
        return {}
    anim = keys.animation_data
    raw = np.empty(3*len(mesh.vertices), dtype=np.float32)
    keys.reference_key.data.foreach_get("co", raw)
    reference = raw.reshape(-1, 3).astype(float)
    result = {}
    for key in keys.key_blocks:
        if key == keys.reference_key:
            continue
        key.data.foreach_get("co", raw)
        delta = np.linalg.norm(raw.reshape(-1, 3)-reference, axis=1)
        curve = anim.drivers.find(key.path_from_id("value")) if anim else None
        result[key.name] = dict(max_delta_mm=float(delta.max()*1000.),
                                has_driver=curve is not None and curve.driver is not None,
                                samples=len(curve.keyframe_points) if curve is not None else 0)
    return result


def _contacts(surfaces, legs):
    """Report actual triangle pairs and separate deliberate interface contacts."""
    trees = {}

    def overlap(a, b):
        for name in (a, b):
            if name not in surfaces:
                return None
            if name not in trees:
                trees[name] = mesh_io.surface_tree(*surfaces[name])
        return len(trees[a].overlap(trees[b]))

    pairs = [tuple(legs), ("ear.L", "ear.R"), ("head_teeth", "head_tongue")]
    for side in "LR":
        eye, iris, cornea = (f"head_{part}_{side}" for part in ("eye", "iris", "cornea"))
        pairs.extend(((iris, cornea), (eye, cornea)))
    return dict(independent_pairs={a+":"+b: overlap(a, b) for a, b in pairs},
                head_interfaces={n: overlap("head", n) for n in surfaces
                                 if n.startswith(("ear.", "head_"))})


def _linings(scene, layers):
    """Check each graded lining against its own support, not unrelated draw layers."""
    pairs = {}
    for key in layers["outer"]:
        supports = scene.objects[key].get("lining_support")
        if supports:
            pairs[key] = supports.split("\n")
    if not pairs:
        return {}
    needed = set(pairs).union(*(set(names) for names in pairs.values()))
    surfaces = posed_surfaces(scene, sorted(needed))
    trees = {name: mesh_io.surface_tree(*surface) for name, surface in surfaces.items()}
    report = {}
    for panel, support in pairs.items():
        p, f = surfaces[panel]
        for name in support:
            hits = trees[panel].overlap(trees[name])
            row = dict(pairs=len(hits))
            if hits:
                xyz = p[f[np.unique([i for i, _ in hits])]].reshape(-1, 3)
                row.update(low_m=xyz.min(0).tolist(), high_m=xyz.max(0).tolist())
            report[panel+":"+name] = row
    return report


def capture(scene, session, layers, out):
    """Measure the installed assembly after fitting, without moving bones or expressions."""
    legs = [session.names["leg"][s] for s in "LR"]
    body = set(layers["body"])
    expected = {BRIDGE, *legs, "head", "ear.L", "ear.R", "head_oral", "head_teeth", "head_tongue"}
    expected.update(f"head_{part}_{s}" for part in ("eye", "iris", "cornea", "eyeline", "lowerline") for s in "LR")
    names = sorted(n for n in body if n in expected or (n.startswith("head_") and n != "head_caster"))
    surfaces = posed_surfaces(scene, names)
    sections = section_sheet.measure(session, surfaces)
    before = {surface.obj.name: surface.base for surface in session.surfaces}
    objects, ears = {}, {}
    for name, (points, triangles) in surfaces.items():
        mesh = scene.objects[name].data
        fitted = mesh_io.positions(mesh)
        prior = before.get(name)
        delta = None if prior is None else np.linalg.norm(fitted-prior, axis=1)
        keys = _morphs(mesh)
        objects[name] = dict(bind_vertices=len(fitted), evaluated_vertices=len(points), triangles=len(triangles),
                             span_mm=_span(points), fit_max_delta_mm=None if delta is None else float(delta.max()*1000.),
                             morph_count=len(keys), driven_count=sum(item["has_driver"] for item in keys.values()),
                             morphs=keys)
        if name.startswith("ear."):
            faces = mesh_io.triangles(mesh)
            relief = None
            if "flat" in mesh.attributes:
                distance = np.linalg.norm(mesh_io.positions(mesh, "flat")-fitted, axis=1)*1000.
                relief = dict(peak=float(distance.max()), rms=float(np.sqrt(np.mean(distance**2))))
            ears[name] = dict(before_fit=None if prior is None else _shell(prior, faces),
                              fitted_bind=_shell(fitted, faces), evaluated_world=_shell(points, triangles),
                              canvas_offset_mm=relief,
                              wall_fields=[key for key in ("ear_back", "ear_sulcus") if key in mesh.attributes])
    report = dict(sections=sections, ears=ears, objects=objects, missing=sorted(expected-body),
                  contacts=_contacts(surfaces, legs), lining_support=_linings(scene, layers),
                  method={
                      "pose": "当次装配姿态。世界空间、渲染细分，移除反壳和线条推移，保留渲染画布。",
                      "sections": "真实三角面与股骨法面唯一闭环，膝至髋计站；长短卡径、圆度和等弧长半径离散。",
                      "fit": "before_fit、fitted_bind 为量体前后物件空间静息笼；未保留源网格记 null。",
                      "ears": "沿最薄主轴在中心 70% 投影网格双向取首交。弦长是外壳跨度；两面浮雕为各自深度极差，顺序可互换。",
                      "canvas_offset_mm": "静息拟合笼与实际耳部着色画布对应点的位移，不是壁厚。",
                      "morphs": "不含基准键；记录键相对基准的静息最大位移、值通道驱动和曲线采样数，未轮播表情。",
                      "contacts": "当前姿态指定面组的三角面相交对数，未测记 null；不检验包含关系、全域净距或未测动作。",
                      "lining_support": "放量内衬与已登记支承网整件互交，包含量体区以外的起止缝、双层折边和有意插接。",
                      "head_interfaces": "耳根、眼睑和口腔与头壳属于嵌接面，单独列出，需结合实拍区分故意穿接与可见破面。",
                  })
    evidence.write_json(out / "body_evidence.json", report)
    return report
