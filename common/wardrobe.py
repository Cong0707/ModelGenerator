"""Four independently editable garment layers on a single armature."""
from __future__ import annotations


def organize(scene, rig, params):
    import bpy
    from . import design
    names = {"body": "00  ·  身体与五官", "base": "01  ·  运动打底",
             "outer": "02  ·  外装与鞋饰", "hair": "03  ·  发型"}
    groups, inventory = {}, {}
    for key, label in names.items():
        group = bpy.data.collections.new(label)
        scene.collection.children.link(group)
        groups[key] = group
        inventory[key] = []
        scene["layer_" + key] = group.name
    hair_prefixes = ("hair_", *design.current().get("hair_prefixes", ()))
    for ob in tuple(scene.objects):
        if ob.type != "MESH" or ob.parent != rig:
            continue
        kind = ob.get("garment_layer")
        if ob.name.startswith(tuple(design.current().get("outer_prefixes", ()))):
            kind = "outer"
        if not kind:
            kind = "hair" if ob.name.startswith(hair_prefixes) else "outer"
        dest = groups[kind]
        if dest not in ob.users_collection:
            dest.objects.link(ob)
        for old in tuple(ob.users_collection):
            if old != dest:
                old.objects.unlink(ob)
        inventory[kind].append(ob.name)
    required = ("body", "base", "outer") if params.outfit == "full" else ("body", "base")
    for kind in required:
        if not inventory[kind]:
            raise RuntimeError("缺少人台或服装层：" + kind)
    groups["hair"].hide_viewport = groups["hair"].hide_render = not params.hair
    scene["wardrobe_note"] = "隐藏 02 外装与鞋饰即可查看原位运动打底。身体、打底和发束均跟随当前骨架。"
    bpy.context.view_layer.update()
    return inventory
