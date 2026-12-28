"""Factory-startup backend: local staging, scene validation and atomic pack."""
from __future__ import annotations

import hashlib
import os
from uuid import uuid4

from common.runtime import NATIVE
from common.evidence import write_json


def reset():
    if not NATIVE:
        raise RuntimeError("未授权原生编译")
    import bpy
    if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
        raise RuntimeError("只在空白、后台、未改动的独立宿主内装配")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Stage")
    scene.world.use_nodes = True
    scene.render.film_transparent = True
    scene.render.resolution_percentage = 100
    scene.render.use_sequencer = scene.render.use_compositing = False
    scene.render.use_motion_blur = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.eevee.taa_render_samples = 64
    bpy.context.preferences.filepaths.save_version = 0


def stage(spec, *, lights=True):
    import bpy
    from mathutils import Vector
    scene = bpy.context.scene
    h = spec["height"]
    focus = Vector((0., 0., .5*h))
    camera = bpy.data.objects.new("Portrait",bpy.data.cameras.new("Portrait"))
    scene.collection.objects.link(camera)
    camera.location = focus + Vector((0.,-3.*h,0.))
    camera.rotation_euler = (focus-camera.location).to_track_quat("-Z","Y").to_euler()
    camera.data.type, camera.data.sensor_fit, camera.data.ortho_scale = "ORTHO","VERTICAL",h*1.18
    scene.camera = camera
    scene.render.resolution_x,scene.render.resolution_y = 1600,2048
    if not lights:
        bpy.context.view_layer.update()
        return
    for label,offset,strength in (("Key",(.7,-1.4,.85),.95),("Fill",(-1.,-.7,.2),.42),("Edge",(.3,1.2,.75),.8)):
        light = bpy.data.lights.new(label,"AREA")
        light.energy, light.size = strength*h*h*48, h*1.2
        obj = bpy.data.objects.new(label,light)
        scene.collection.objects.link(obj)
        obj.location = focus+Vector(offset)*h
        obj.rotation_euler = (focus-obj.location).to_track_quat("-Z","Y").to_euler()
    bpy.context.view_layer.update()


def realtime(scene, tab, center, push):
    import bpy
    from mathutils import Vector
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    for screen in bpy.data.screens:
        for area in screen.areas:
            space = area.spaces.active
            if isinstance(space,bpy.types.SpaceProperties) and screen.name==tab:
                space.context = "MODIFIER"
            if not isinstance(space,bpy.types.SpaceView3D):
                continue
            space.clip_start = .01
            sh, over = space.shading, space.overlay
            sh.color_type,sh.show_object_outline = "MATERIAL",False
            over.show_bones = over.show_relationship_lines = over.show_object_origins = over.show_extras = False
            if screen.name not in (tab, "Layout", "Animation", "Shading"):
                continue
            sh.type,sh.use_scene_lights,sh.use_scene_world = "MATERIAL",True,True
            view = space.region_3d
            if not view or view.view_perspective == "CAMERA":
                continue
            detail = screen.name==tab
            if detail:
                over.show_overlays = space.show_gizmo = False
            view.view_perspective = "PERSP"
            view.view_location = Vector(center if detail else (0,0,.56*center[2]))
            view.view_distance = center[2]*(.257 if detail else 2.3)
            direction = (-.12,-1.,.02) if detail else (-.35,-.93,.04)
            view.view_rotation = Vector(direction).normalized().to_track_quat("Z","Y")
    if push:
        for obj in scene.objects:
            for mod in obj.modifiers:
                if mod.type=="NODES" and mod.node_group and mod.node_group.name==push:
                    mod.show_viewport = False


def _pack(count):
    import bpy
    report = []
    for im in bpy.data.images:
        if im.source not in {"FILE","TILED","MOVIE","SEQUENCE"}:
            continue
        if not im.packed_file:
            im.pack()
        if not im.packed_file or not im.packed_files or any(p.packed_file.size<=0 for p in im.packed_files):
            raise RuntimeError(f"贴图打包失败：{im.name}")
        tiles = sorted(p.tile_number for p in im.packed_files) if im.source=="TILED" else []
        if tiles and tiles != list(range(1001,1001+count)):
            raise RuntimeError(f"表情图块不完整：{im.name}")
        report.append(dict(name=im.name,tiles=tiles,bytes=sum(p.packed_file.size for p in im.packed_files)))
    if len(bpy.data.libraries):
        raise RuntimeError("工程包含外部链接库")
    return report


def finalize(spec, name, pose, rig, menu, tab, push, labels, out):
    import bpy
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    expected = spec["acceptance"]
    measured = dict(bones=len(rig.data.bones),chains=len(rig.get("chains", ())),expressions=len(labels))
    for key, value in measured.items():
        if key in expected and value != expected[key]:
            raise RuntimeError(f"{key} 数量不符合目标：{value} != {expected[key]}")
    if not menu or not scene.camera or not scene.world or len(set(labels))!=23:
        raise RuntimeError("菜单、相机、世界或表情缺失")
    meshes = [o for o in scene.objects if o.type=="MESH" and len(o.data.polygons)]
    if not meshes or not any(o.type=="ARMATURE" for o in scene.objects):
        raise RuntimeError("无有效网格或骨架")
    correction = {}
    for o in meshes:
        if not any(m.type=="ARMATURE" and m.object==rig for m in o.modifiers):
            continue
        deform = {g.index for g in o.vertex_groups if g.name in rig.data.bones and rig.data.bones[g.name].use_deform}
        fixes = []
        maximum = 0.
        # Sparse painted influences drop tiny contributors. Preserve relative
        # influences, and never normalize outline/opacity/other non-bone masks.
        for vertex in o.data.vertices:
            pairs = [(g.group,g.weight) for g in vertex.groups if g.group in deform]
            mass = sum(w for _,w in pairs)
            if not .98 <= mass <= 1.02:
                raise RuntimeError(f"骨权异常 {o.name} v{vertex.index}={mass}")
            maximum = max(maximum,abs(mass-1.))
            if abs(mass-1.)>1.e-5:
                fixes.append((vertex.index,[(group,w/mass) for group,w in pairs]))
        for i,pairs in fixes:
            for group,w in pairs:
                o.vertex_groups[group].add([i],w,"REPLACE")
            total=sum(g.weight for g in o.data.vertices[i].groups if g.group in deform)
            if not abs(total-1.)<1.e-5:
                raise RuntimeError(f"无法归一 {o.name} v{i}={total}")
        if fixes:
            correction[o.name] = dict(count=len(fixes),maximum_before=maximum)
    bpy.context.view_layer.update()
    print("WEIGHT_REPAIR",sum(v["count"] for v in correction.values()),len(correction),flush=True)
    packed = _pack(len(labels))
    realtime(scene, tab, spec["head"]["center"], push)
    for obj in bpy.context.view_layer.objects:
        obj.select_set(False)
    menu.select_set(True)
    bpy.context.view_layer.objects.active = menu
    scene["profile"] = name
    scene["pose"] = pose
    scene.render.filepath = "//"+name+".png"
    guide = bpy.data.texts.new("使用指南")
    guide.write(f"{spec['label']} · {pose}\n选择 {menu.name}，在修改器或自定义属性中切换表情。首项复位。\n")
    guide.write("\n".join(f"{i+1:02d} {s}" for i,s in enumerate(labels)))
    bpy.context.view_layer.update()
    tmp = out / ("."+uuid4().hex+".blend")
    target = out / f"Model_{name}.blend"
    result = bpy.ops.wm.save_as_mainfile(filepath=str(tmp),relative_remap=False,compress=True,copy=True)
    if "FINISHED" not in result or tmp.stat().st_size==0:
        raise RuntimeError("写入失败")
    with tmp.open("rb") as fp:
        digest = hashlib.file_digest(fp,"sha256").hexdigest()
    os.replace(tmp,target)
    write_json(out/f"native_{pose}.json",dict(file=target.name,sha256=digest,measured=measured,
               packed=packed,weight_corrections=correction,meshes=len(meshes),reopen="not_run", visual_review="not_run"))
