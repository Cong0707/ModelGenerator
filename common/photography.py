"""A read-only turntable camera. Run in a new background process after saving."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys


def camera_for(scene):
    import bpy
    if not scene.camera:
        camera=bpy.data.objects.new("Portrait Camera",bpy.data.cameras.new("Portrait Camera"))
        scene.collection.objects.link(camera)
        scene.camera=camera
    cam=scene.camera
    cam.data.type,cam.data.sensor_fit="ORTHO","VERTICAL"
    cam.data.clip_start,cam.data.clip_end=.05,12.
    return cam


def photo(scene, folder, label, target, span, yaw=0., elevation=0., pixels=(1240,1680), samples=32, clip_end=12.):
    import bpy
    from mathutils import Vector
    cam=camera_for(scene)
    cam.data.clip_end = clip_end
    yaw,elevation=map(math.radians,(yaw,elevation))
    direction=Vector((math.sin(yaw)*math.cos(elevation),-math.cos(yaw)*math.cos(elevation),math.sin(elevation)))
    cam.location=Vector(target)+5*direction
    cam.rotation_euler=(-direction).to_track_quat("-Z","Y").to_euler()
    cam.data.ortho_scale=span
    r=scene.render
    r.engine="BLENDER_EEVEE"
    scene.eevee.taa_render_samples=samples
    r.resolution_x,r.resolution_y=pixels
    r.resolution_percentage=100
    r.use_motion_blur=r.use_border=r.use_sequencer=r.use_compositing=False
    r.use_file_extension=r.film_transparent=True
    r.pixel_aspect_x=r.pixel_aspect_y=1.
    r.image_settings.file_format="PNG"
    r.image_settings.color_mode="RGBA"
    r.image_settings.color_depth="8"
    key=scene.objects.get("TOON_KEY")
    if key:
        key["pxk"]=span/pixels[0]
        key.update_tag()
    bpy.context.view_layer.update()
    path=folder/(label+".png")
    r.filepath=str(path)
    if "FINISHED" not in bpy.ops.render.render(write_still=True):
        raise RuntimeError(f"拍摄失败：{label}")
    print("EXPOSED",label,flush=True)
    return dict(file=path.name,matrix=[list(row) for row in cam.matrix_world],pixels=pixels,samples=samples,span=span)


def contact_sheet(scene, folder, center, width):
    import bpy
    name="表情 Expressions"
    menu=scene.objects[name]
    mod=menu.modifiers[name]
    group=mod.node_group
    node=next(n for n in group.nodes if n.type=="MENU_SWITCH")
    labels=[x.name for x in node.enum_items]
    ident=next(t.identifier for t in group.interface.items_tree if t.name==name and t.in_out=="INPUT")
    prop=getattr(mod.properties.inputs,ident)
    shots=[]
    for i,caption in enumerate(labels+labels[:1],1):
        prop.value=caption
        menu.update_tag()
        bpy.context.view_layer.update()
        record=photo(scene,folder,f"face_{i:02d}",center,width,pixels=(480,480),samples=12)
        shots.append(dict(label=caption,**record))
    return shots


def matrix_shots(scene, folder, session, params, mode):
    """All panels use the saved character and a common bind pose, never a different model."""
    from dataclasses import asdict, replace
    from .controls import Params, STYLES, STYLE_LABELS, COMBINATIONS, LIMITS
    from .evidence import write_json
    from .paths import workspace
    from .plates import preview_group
    if params.outfit != "underwear" or params.hair or not session.simple:
        raise ValueError("参数工作台必须是无发打底状态")
    if folder.resolve() != folder:
        raise ValueError("不允许重定向摄影目录")
    folder.mkdir(exist_ok=True, parents=True)
    board = workspace(scene["profile"]) / "debug_matrix"
    center, span = (0., 0., .91), 1.96
    result = dict(center=center, span=span, source=scene["profile"])
    neutral = Params(skin_tone="warm", outfit="underwear", hair=False)

    def publish(key):
        write_json(folder / "photographs.json", result)
        for page in preview_group(folder, board, result, key):
            print("PLATE", page, flush=True)

    def exposure(key, row, col, p, *, axis=None, label=None):
        values = session.apply(p)
        stem = f"{key}_{row}_{col}"
        shot = dict(row=row, col=col, controls=asdict(p), measures=values, axis=axis, label=label)
        if key == "face_details":
            front, side = (640,640), (640,640)
            target, width = eye, detail
        else:
            front, side = (680,1120), (396,1120)
            target, width = center, span
        count = 24 if key == "styles" else 16
        shot["front"] = photo(scene, folder, stem, target, width, pixels=front, samples=count)
        shot["side"] = photo(scene, folder, stem+"_side", target, width, 90, pixels=side, samples=count)
        if key == "styles":
            shot["back"] = photo(scene, folder, stem+"_back", target, width, 180, pixels=front, samples=count)
            shot["head"] = photo(scene, folder, stem+"_head", session.camera["portrait"],
                                 session.camera["detail"] * .91, pixels=(640,640), samples=24)
        result.setdefault(key, []).append(shot)

    styles = [replace(neutral, **fields) for fields in STYLES.values()]
    for i, p in enumerate(styles):
        exposure("styles", i//3, i%3, p, label=STYLE_LABELS[i])
    publish("styles")
    if mode == "styles":
        return

    for row, weight in enumerate((-1., 0., 1.)):
        for col, height in enumerate((1.55, 1.65, 1.75)):
            exposure("body", row, col, replace(neutral, weight=weight, height=height))
    publish("body")

    other = [(name, replace(neutral, **fields)) for name, fields in COMBINATIONS.items()]
    for i, (label, p) in enumerate((*zip(STYLE_LABELS[:4], styles[:4]), *other)):
        exposure("archetypes", i//4, i%4, p, label=label)
    publish("archetypes")

    def triplet(group, row, axis, values=None):
        if values is None:
            lo, hi = LIMITS[axis]
            values = (lo, getattr(neutral, axis), hi)
        for col, value in enumerate(values):
            exposure(group, row, col, replace(neutral, **{axis:value}), axis=axis)

    dimensions = ("neck_length", "neck_slim", "shoulder_width", "shoulder_slope", "ribcage_width",
                  "waist_height", "leg_ratio", "pelvis_tilt", "chest_posture", "weight", "bust_size",
                  "bust_perk", "waist_cinch", "hip_width", "glute_fullness", "thigh_fullness",
                  "calf_shape", "arm_softness", "head_ratio", "height")
    for row, axis in enumerate(dimensions):
        triplet("measurements", row, axis)
    publish("measurements")
    session.apply(neutral)
    eye, detail = session.camera["portrait"], session.camera["detail"] * .97
    result["faces"] = []
    rows = (
        [replace(neutral, eye_size=v) for v in (.78, 1., 1.22)],
        [replace(neutral, eye_spacing=v) for v in (.82, 1., 1.18)],
        [replace(neutral, face_shape=v) for v in ("round", "standard", "long")],
        [replace(neutral, skin_tone=v) for v in ("porcelain", "warm", "natural", "tan")],
    )
    rows[0].append(replace(neutral, eye_size=1.15, eye_spacing=.90, face_shape="round", skin_tone="porcelain"))
    rows[1].append(replace(neutral, eye_size=1.16, eye_spacing=1.13, skin_tone="natural"))
    rows[2].append(replace(neutral, eye_size=.90, eye_spacing=1.06, face_shape="long", skin_tone="tan"))
    for row, group in enumerate(rows):
        for col, p in enumerate(group):
            values = session.apply(p)
            yaw = 32 if col == 3 and row == 2 else 0
            shot = photo(scene, folder, f"portrait_{row}_{col}", eye, detail, yaw, pixels=(800,800), samples=24)
            result["faces"].append(dict(row=row, col=col, controls=asdict(p), measures=values, photo=shot))
    publish("faces")

    face_axes = ("face_shape", "jaw_sharpness", "midface_ratio", "cheek_fullness", "eye_size",
                 "eye_aspect", "eye_spacing", "eye_tilt", "skin_tone", "skin_tone", "skull_width",
                 "skull_depth", "skull_roundness", "ear_size", "ear_flare")
    named = {0: ("round", "standard", "long"), 8: ("porcelain", "warm", "natural"),
             9: ("natural", "tan", "original")}
    for row, axis in enumerate(face_axes):
        triplet("face_details", row, axis, named.get(row))
    publish("face_details")


def neck_stress(scene, raw, session):
    """Two requested proportion sets; then the combined neck and jaw endpoints."""
    from dataclasses import asdict, replace
    from .controls import Params, STYLES, NECK_STUDIES
    from .evidence import write_json
    if raw.resolve() != raw:
        raise ValueError("头颈目录不可重定向")
    raw.mkdir(exist_ok=True, parents=True)
    base = Params(outfit="underwear", hair=False, skin_tone="warm")
    studies = [(name, replace(base, **fields)) for name, fields in NECK_STUDIES.items()]
    studies.insert(2, ("原组合", replace(base, **STYLES["petite"])))
    rows = []
    for i, (label, p) in enumerate(studies):
        measure = session.apply(p)
        rig = session.rig
        clavicle = (rig.matrix_world @ rig.pose.bones["shoulder.L"].head).z
        height = measure["crown_m"] - clavicle
        span = max(.53, height + .209)
        center = (0., .002, clavicle + height*.5 - .053)
        views = [photo(scene, raw, f"neck_{i}_{v}", center, span, yaw, pixels=(900,900), samples=22)
                 for v, yaw in enumerate((0.,90.,180.))]
        rows.append(dict(label=label, controls=asdict(p), measures=measure, views=views))
    write_json(raw / "photographs.json", rows)


def bald_views(scene, folder):
    """Measure the evaluated silhouette only for framing; leave the scene geometry untouched."""
    import bpy
    from mathutils import Vector
    graph = bpy.context.evaluated_depsgraph_get()

    def frame(name):
        obj = scene.objects[name].evaluated_get(graph)
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        a = Vector(tuple(min(v[k] for v in corners) for k in range(3)))
        b = Vector(tuple(max(v[k] for v in corners) for k in range(3)))
        return (a + b) / 2, b - a

    center, size = frame("head")
    ear, ear_size = frame("ear.L")
    center.z -= .060 * size.z
    span = 1.39 * max(size)
    shots = []
    for label, angle, elevation in (("head_front",0,0), ("head_side",90,0), ("head_back",180,0),
                                    ("head_three",38,0), ("head_rear",137,0), ("head_top",0,90)):
        shots.append(photo(scene, folder, label, center, span, angle, elevation, pixels=(1024,1024), samples=32,
                           clip_end=5.+.52*size.z if elevation else 12.))
    for label, angle in (("ear_front",68), ("ear_back",147)):
        shots.append(photo(scene, folder, label, ear, 1.79*max(ear_size), angle, 0, pixels=(960,960), samples=40))
    return shots


def garment_views(scene, folder, profile):
    """Open a saved outfit once. Use level views, then examine the fabric alone."""
    import bpy
    from mathutils import Vector
    if scene.get("profile") != profile or not scene.get("layer_outer"):
        raise ValueError("服装工艺摄影需要本次已保存的常服工程")
    group = scene.collection.children
    shell = group[scene["layer_outer"]]
    shorts = scene.objects["basic_shorts"]
    rig = shorts.parent
    hip = rig.matrix_world @ rig.pose.bones["thigh.L"].head
    knee = rig.matrix_world @ rig.pose.bones["shin.L"].head
    scale = (hip - knee).length
    # Waist through knees, no under-skirt camera. Retain the authored display pose.
    centre = (0., .0, hip.z - .21*scale)
    size = 1.85*scale
    views = ((0., "正面"), (38., "前斜"), (90., "侧面"))
    shots = {}
    def snap(key, title, focus, span, yaw, pitch=0.):
        view = photo(scene, folder, key, tuple(focus), span, yaw, pitch, pixels=(920, 920), samples=24)
        shots[key] = dict(title=title, **view)
    for j, (yaw, text) in enumerate(views):
        snap(f"out{j}", "外装 · " + text, centre, size, yaw)
    shell.hide_render = True
    bpy.context.view_layer.update()
    for j, (yaw, text) in enumerate(((0., "正面"), (155., "后斜"), (90., "侧面"))):
        snap(f"base{j}", "运动层 · " + text, centre, size, yaw)
    # No low camera until the only renderable geometry is the real folded garment.
    for ob in scene.objects:
        if ob != shorts and ob.type not in {"CAMERA", "LIGHT", "ARMATURE"}:
            ob.hide_render = True
    bpy.context.view_layer.update()
    if shorts.hide_render or any(not ob.hide_render and ob != shorts and
                                 ob.type not in {"CAMERA", "LIGHT", "ARMATURE"} for ob in scene.objects):
        raise RuntimeError("裤片独立摄影未能隔离服装")

    # This process loads the saved file, never the authoring package. The folded
    # bridge joins vertex i on the outer panel to i + half on its lining.
    import numpy as np
    half, extra = divmod(len(shorts.data.vertices), 2)
    links = {}
    for face in shorts.data.polygons:
        if face.material_index != 1:
            continue
        outside = [i for i in face.vertices if i < half]
        inside = [i-half for i in face.vertices if i >= half]
        if extra or len(outside) != 2 or sorted(outside) != sorted(inside):
            raise ValueError("裤片折返面缺少成对内外片")
        a, b = outside
        links.setdefault(a, set()).add(b)
        links.setdefault(b, set()).add(a)
    if any(len(neighbours) != 2 for neighbours in links.values()):
        raise ValueError("裤片包边有断点或分支")
    loops = []
    while links:
        start = min(links)
        ring = [start]
        nxt = min(links.pop(start))
        while nxt != start:
            neighbours = links.pop(nxt)
            neighbours.remove(ring[-1])
            ring.append(nxt)
            nxt = neighbours.pop()
        loops.append(ring)
    if len(loops) != 3:
        raise ValueError(f"裤片需要一个腰口和两个独立裤口，实测 {len(loops)} 个闭环")

    def centre_of(ring, axis):
        return sum(shorts.data.vertices[i].co[axis] for i in ring) / len(ring)
    loops.remove(max(loops, key=lambda ring: centre_of(ring, 2)))
    loops.sort(key=lambda ring: centre_of(ring, 0), reverse=True)  # +X is anatomical left.

    def measure(points, ring):
        centre = points.mean(axis=0)
        _, singular, basis = np.linalg.svd(points-centre, full_matrices=False)
        if singular[1] < 1e-7:
            raise ValueError("裤口平面退化")
        flat = (points-centre) @ basis[:2].T
        after = np.roll(flat, -1, axis=0)
        edges = after-flat
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths < 1e-7):
            raise ValueError("裤口出现重合顶点")
        unit = edges / lengths[:, None]
        previous = np.roll(unit, 1, axis=0)
        dot = (previous*unit).sum(axis=1)
        cross = previous[:, 0]*unit[:, 1] - previous[:, 1]*unit[:, 0]
        turns = np.degrees(np.arctan2(cross, dot))
        signed = (flat[:, 0]*after[:, 1] - flat[:, 1]*after[:, 0]).sum() / 2.
        turns *= np.sign(signed)
        # Include a dense half-turn for concave contours, not just adjacent-edge normals.
        angle = np.arange(720)*np.pi/720.
        directions = np.vstack((np.column_stack((-unit[:, 1], unit[:, 0])),
                                np.column_stack((np.cos(angle), np.sin(angle)))))
        short = np.ptp(flat @ directions.T, axis=0).min()
        long = np.linalg.norm(flat[:, None]-flat, axis=2).max()
        peak = int(np.abs(turns).argmax())
        return dict(count=len(ring), vertex_ids=ring, centre_mm=centre.tolist(),
                    plane_basis=basis.tolist(), outline_mm=flat.tolist(),
                    plane_rms_mm=float(singular[2]/math.sqrt(len(ring))),
                    circularity=float(4.*math.pi*abs(signed)/lengths.sum()**2),
                    long_mm=float(long), short_mm=float(short), long_over_short=float(long/short),
                    max_turn_deg=float(abs(turns[peak])), max_turn_vertex=ring[peak],
                    min_signed_turn_deg=float(turns.min()), turns_deg=turns.tolist())

    # Keep the armature and the active shape keys, but remove tessellation and
    # ink from the evaluation only while reading the original boundary indices.
    disabled = [m for m in shorts.modifiers if m.show_viewport and m.type != "ARMATURE"]
    try:
        for mod in disabled:
            mod.show_viewport = False
        bpy.context.view_layer.update()
        obj = shorts.evaluated_get(bpy.context.evaluated_depsgraph_get())
        if len(obj.data.vertices) != 2*half:
            raise ValueError("求值后的裤片没有保留控制笼点序")
        cuffs = {}
        for side, ring in zip("LR", loops, strict=True):
            points = [tuple(obj.matrix_world @ obj.data.vertices[i].co) for i in ring]
            cuffs[side] = measure(np.asarray(points)*1000., ring)
    finally:
        for mod in disabled:
            mod.show_viewport = True
        bpy.context.view_layer.update()
    obj = shorts.evaluated_get(bpy.context.evaluated_depsgraph_get())
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    focus = sum(corners, Vector((0., 0., 0.))) / len(corners)
    span = max(max(p[k] for p in corners) - min(p[k] for p in corners) for k in (0, 2))*1.28
    fabric = ((0., 0., "前片"), (180., 0., "后片"), (28., -28., "折返与拼接"),
              (0., -90., "正底视"), (24., -66., "深斜底视"), (70., -53., "侧斜底视"))
    for i, (yaw, pitch, title) in enumerate(fabric):
        key = f"cloth{i}"
        snap(key, "独立裤片 · " + title, focus, span, yaw, pitch)
        shots[key].update(only=shorts.name, yaw_deg=yaw, elevation_deg=pitch)
    return dict(source=Path(bpy.data.filepath).name, shots=shots, hidden_collection=shell.name,
                garment=shorts.name, version=bpy.app.version_string, engine=scene.render.engine,
                cuffs=cuffs, cuff_method="姿态求值、未细分外片折边闭环；世界毫米；最小二乘平面投影；"
                "圆度 4πA/P²；相邻边转角，负值为内凹；最小投影宽度每 0.25° 及各边法线取样")


def main():
    import bpy
    if not bpy.app.background or bpy.context.preferences.filepaths.use_scripts_auto_execute:
        raise RuntimeError("只允许隔离的后台摄影")
    kind,x,y,z,span,u,v,w,width,expressions=sys.argv[sys.argv.index("--")+1:]
    name=os.environ["MODELGEN_PROFILE"]
    if kind not in ("renders","reference","inside","head_views","garment_views") or not name.isidentifier():
        raise ValueError("输出位置无效")
    take=os.environ.get("MODELGEN_TAKE", "")
    if take and (not take.isidentifier() or take.startswith("_")):
        raise ValueError("试装位置无效")
    folder=Path(__file__).resolve().parent.parent/".build"/name/take/kind
    if folder.resolve()!=folder:
        raise ValueError("不允许输出目录重定向")
    folder.mkdir(exist_ok=True,parents=True)
    scene=bpy.context.scene
    bpy.context.view_layer.update()
    full=(float(x),float(y),float(z))
    face=(float(u),float(v),float(w))
    if kind == "garment_views":
        record = garment_views(scene, folder, name)
        (folder / "photographs.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf8")
        return
    notes = {}
    if kind == "inside":
        # This process only opens the saved full outfit. No recipe, fitting or pose code is loaded.
        if scene.get("profile") != name or not scene.get("layer_outer"):
            raise ValueError("衣内摄影必须重开本次完整工程")
        outer = scene.collection.children[scene["layer_outer"]]
        if not len(outer.all_objects):
            raise ValueError("成装无可隐藏外衣")
        notes = dict(hidden_collection=outer.name, hidden_objects=[o.name for o in outer.all_objects],
                     body=scene["layer_body"], base=scene["layer_base"])
        outer.hide_render = True
        bpy.context.view_layer.update()
    if kind == "head_views":
        photos = bald_views(scene, folder)
    else:
        photos = []
        for label,yaw,pitch in (("front",0,0),("side",90,0),("back",180,0),("three_quarter",32,3)):
            if kind == "inside" and label == "three_quarter":
                continue
            photos.append(photo(scene,folder,label,full,float(span),yaw,pitch))
        if kind != "inside":
            photos.append(photo(scene,folder,"portrait",face,float(width),pixels=(1080,1080),samples=40))
            photos.append(photo(scene,folder,"portrait_side",face,float(width),66,0,pixels=(960,960),samples=32))
            photos.append(photo(scene,folder,"portrait_quarter",face,float(width),34,0,pixels=(960,960),samples=32))
    expressions=contact_sheet(scene,folder,face,float(width)) if int(expressions) else []
    metadata=dict(source=Path(bpy.data.filepath).name,role=kind,camera=photos,expressions=expressions,
                  version=bpy.app.version_string,engine=scene.render.engine,auto_run=False,**notes)
    (folder/"photographs.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    main()
