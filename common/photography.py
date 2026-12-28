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


def main():
    import bpy
    if not bpy.app.background or bpy.context.preferences.filepaths.use_scripts_auto_execute:
        raise RuntimeError("只允许隔离的后台摄影")
    kind,x,y,z,span,u,v,w,width,expressions=sys.argv[sys.argv.index("--")+1:]
    name=os.environ["MODELGEN_PROFILE"]
    if kind not in ("renders","reference","inside","head_views") or not name.isidentifier():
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
    expressions=contact_sheet(scene,folder,face,float(width)) if int(expressions) else []
    metadata=dict(source=Path(bpy.data.filepath).name,role=kind,camera=photos,expressions=expressions,
                  version=bpy.app.version_string,engine=scene.render.engine,auto_run=False,**notes)
    (folder/"photographs.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    main()
