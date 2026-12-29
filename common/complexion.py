"""收尾后仅替换肌肤色素。不改画师图集、共用节点组和照明。"""
from __future__ import annotations


# 只认生产材质，不按物体名或面部图集节点筛选。
_AREAS = {
    "skin": "共用皮肤", "skin_neck": "颈部 · 颌下遮挡", "skin.hand": "手部 · 血色与掌纹",
    "skin_v8_body": "身体 · 法线渐变", "skin_v8_legs": "腿部 · 法线渐变", "sk_leg": "腿部 · 独立底色",
    "face_v8_oral": "唇缝 · 保留口腔深浅",
    "face": "面部 · 肤色与妆容", "ear": "耳廓 · 贴绘", "nail": "甲床 · 高光前",
}
_FRAME = "COMPLEXION"
_GAINS = ("COMPLEXION_BASE", "COMPLEXION_SHADE")


def shade_limbs(ctx, parts, names, finish):
    """Optional, parameterized normal ramps on the existing shared skin surfaces.
    Side weights only tint arm ink or blend into the original painted palm.
    """
    import numpy as np
    from . import bl, hands_geo, mesh_io, toon
    from .catmull import smoothstep

    zones = finish["limbs"]
    proto = parts[names["upperarm"]["L"]].data.materials[0]
    material = {}
    def ramp(b, values):
        lit, rear, front = map(toon.lin, values)
        depth = b.ramp(b.sep(b.attr("rn"))[1], *finish["ramp"])
        return lit, b.mix(depth, rear, front)

    for zone, role in (("arms", "skin_v8_body"), ("legs", "skin_v8_legs")):
        if zone not in zones:
            continue
        mat = material[zone] = proto.copy()
        mat.name = role
        builder = toon.Builder(mat.node_tree)
        sockets = mat.node_tree.nodes["TOON"].inputs
        base, shade = ramp(builder, zones[zone])
        sockets["Base"].default_value = base
        builder.link(shade, sockets["Shade"])
        for key, value in zip(("CastScale", "DeepScale", "Contact"), finish["lighting"], strict=True):
            sockets[key].default_value = value
    legs = set(names["leg"].values())
    arms = {*names["upperarm"].values(), *names["forearm"].values(), names["torso"], names["lower_torso"]}
    for key in legs | arms:
        selected = material.get("legs" if key in legs else "arms")
        if selected is not None:
            for slot in parts[key].material_slots:
                if slot.material == proto:
                    slot.material = selected

    if "arms" in material and "wrist" in finish:
        axis = hands_geo.unit(hands_geo.EL - hands_geo.W)
        for side, sign in (("L", 1.), ("R", -1.)):
            mesh = parts["hand_"+side].data
            distance = (mesh_io.positions(mesh)*(sign,1.,1.) - hands_geo.W) @ axis
            alpha = smoothstep(*finish["wrist"], distance).astype(np.float32)
            mesh.attributes.new("wrist_blend", "FLOAT", "POINT").data.foreach_set("value", alpha)
        tree = parts["hand_L"].data.materials[0].node_tree
        b = toon.Builder(tree)
        mix = b.n("ShaderNodeAttribute", attribute_name="wrist_blend").outputs["Fac"]
        hand = tree.nodes["TOON"].inputs
        for key, tint in zip(("Base", "Shade"), ramp(b, zones["arms"]), strict=True):
            b.link(b.mix(mix, bl.fed(hand[key]), tint), hand[key])
        for key, value in zip(("CastScale", "DeepScale", "Contact"), finish["lighting"], strict=True):
            b.link(b.ramp(mix, 0., 1., hand[key].default_value, value), hand[key])

    if "inner_outline" in finish:
        height, lateral, gain = finish["inner_outline"]
        for i, skin in enumerate(ctx.mesh_w):
            if skin.o.name in names["upperarm"].values():
                xyz = mesh_io.positions(skin.o.data).astype(float)
                inside = smoothstep(*height, xyz[:, 2]) * smoothstep(*lateral, np.abs(xyz[:, 0]))
                ctx.mesh_w[i] = skin._replace(thick_w=1.-gain*inside)

def _materials(scene):
    seen = set()
    for obj in scene.objects:
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.name in seen:
                continue
            seen.add(mat.name)
            stem, dot, suffix = mat.name.rpartition(".")
            role = stem if dot and suffix.isdecimal() else mat.name
            if role in _AREAS and mat.node_tree and mat.node_tree.nodes.get("TOON"):
                yield role, mat


def _paint_mask(b, rgb, original, *, brow=False):
    """同步换肤，不染亮光和眉线墨芯。"""
    # 发光另有独立通道。画在底图内的近白反光也不吃深肤色。
    blue = original[2]
    matte = b.ramp(b.sep(rgb)[2], blue + .30 * (1. - blue), blue + .80 * (1. - blue), 1., 0.)
    if not brow:
        return matte
    # 立体眼不在底图上。保留眉线墨芯，混合像素中的原肤色须一起换，避免白边。
    return b.math("MULTIPLY", matte, b.ramp(b.sep(rgb)[0], .045, .22))


def _install(nt, role):
    from common import bl, design, toon

    b = toon.Builder(nt)
    group = nt.nodes["TOON"]
    pigment = nt.nodes.get("FINISH") or group
    base, shade = pigment.inputs["Base"], pigment.inputs.get("Shade")
    before = {n.name for n in nt.nodes}
    reference = (toon.lin("skin")[:3], toon.lin("skin_s")[:3])
    weight = 1.
    if role in ("face", "ear"):
        reference = tuple(toon.lin(h)[:3] for h in design.value("facedraw", "skin"))
        weight = _paint_mask(b, bl.fed(base), reference[0], brow=role == "face")
    elif role == "face_v8_oral":
        # 嘴线稍暗于周围皮肤。口袋 UV 不变，牙、舌独立材质不参与。
        weight = .86
    elif role == "nail":
        # 两条线都从本色进入各自的镜面混合器。只染甲床，月牙和游离缘渐退。
        base = bl.node_of(bl.fed(base)).inputs[6]
        shade = bl.node_of(bl.fed(shade)).inputs[6]
        nail = design.value("hands_tex", "nail")
        weight = b.ramp(b.sep(bl.fed(base))[2], toon.lin(nail["centre"])[2], toon.lin(nail["tip"])[2], .35, 0.)
    elif role in ("skin", "sk_leg"):
        # 独立腿部也有自己的明暗色，不一定来自全身色表。
        reference = (bl.vector(base)[:3], bl.vector(shade)[:3])
    elif role in ("skin_v8_body", "skin_v8_legs"):
        # 分体皮肤的暗面沿原法线混合两色。以中点作基准，不抹去背侧反光。
        gradient = bl.node_of(bl.fed(shade))
        a, z = (bl.vector(gradient.inputs[i])[:3] for i in (6, 7))
        reference = (bl.vector(base)[:3], tuple((x + y) * .5 for x, y in zip(a, z)))

    # 左操作数为绝对目标，右操作数始终是原始线性底色。保留每个纹理、
    # 掌纹、血色和颈下阴影的原支路，反复切换不取上一次调色的结果。
    gains = []
    for name, anchor in zip(_GAINS, reference):
        gain = b.vector_math("DIVIDE", anchor, anchor)
        gain.node.name = gain.node.label = name
        gains.append(gain)
    light, dark = gains

    def tint(socket, gain, factor):
        source = bl.source(socket)
        raw = source if source is not None else tuple(bl.vector(socket))
        out = b.mix(factor, raw, gain, "MULTIPLY")
        out.node.label = socket.name
        b.link(out, socket)

    if group.inputs.get("Skin Tint") is not None:
        # SDF 已在 Skin Tint 中乘了原暗 / 原亮。只在 Base 前插值两档倍率：
        # 背光端为 原亮 × (目标暗 / 原暗) × (原暗 / 原亮)，不再重复乘暗色。
        shadow = bl.fed(group.inputs["Shadow"])
        tint(base, b.mix(shadow, light, dark), weight)
    else:
        tint(base, light, weight)
        tint(shade, dark, weight)
        if role not in ("nail", "sk_leg", "face_v8_oral"):
            tint(group.inputs["TermColor"], light, weight if role in ("face", "ear") else .8)

    added = [n for n in nt.nodes if n.name not in before]
    frame = nt.nodes.new("NodeFrame")
    frame.name = _FRAME
    frame.label = "肤色 · 目标 / 原色"
    for i, node in enumerate(added):
        node.parent = frame
        node.location = (-280. * (len(added) - i), -360. * (i % 2))


def _restore(nt, frame):
    """原值插口从未改写。先接回原图，再移除本层，复位后连节点也不留。"""
    from common import bl

    added = [n for n in nt.nodes if n.parent == frame]
    for node in added:
        if node.bl_idname == "ShaderNodeMix" and node.blend_type == "MULTIPLY":
            source = bl.source(node.inputs[6])
            if source is not None:
                for dest in [link.to_socket for link in node.outputs[2].links]:
                    nt.links.new(source, dest)
    for node in added:
        nt.nodes.remove(node)
    nt.nodes.remove(frame)


def apply(scene, skin_tone: str, palette: dict[str, tuple[str, str]]) -> dict:
    """在绑定好的设计表下切换同场景肤色。色板依次给出受光、背光 sRGB。"""
    colors = None
    if skin_tone != "original":
        from common import toon

        light, dark = palette[skin_tone]
        colors = {"Base": light, "Shade": dark}
        target = (toon.lin(light)[:3], toon.lin(dark)[:3])

    materials = {}
    for role, mat in _materials(scene):
        nt = mat.node_tree
        frame = nt.nodes.get(_FRAME)
        if colors is None:
            if frame is None:
                continue
            _restore(nt, frame)
            materials[mat.name] = "恢复原色"
        else:
            if frame is None:
                _install(nt, role)
            for name, value in zip(_GAINS, target):
                nt.nodes[name].inputs[0].default_value = value
            materials[mat.name] = "面部 · SDF + LUT" if nt.nodes.get("SKIN_LUT") else _AREAS[role]
    return {"skin_tone": skin_tone, "colors": colors, "materials": materials}
