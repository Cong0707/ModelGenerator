"""Fitting-room closeups of the real opaque sports kit. No alternate meshes or outfits."""
from __future__ import annotations

from dataclasses import asdict, replace
import math


def contact(scene, names, garments=(), *, surfaces=None, mount_gaps=None):
    """短裤与邻层、髋桥和两条腿各自非邻面、左右腿互交。腿按完整网格检查。"""
    import bpy
    import numpy as np
    from mathutils import Vector
    from . import mesh_io

    shorts = scene.objects["basic_shorts"]
    labels = [names["lower_torso"], "body_pelvis", *names["leg"].values()]
    skin = [scene.objects[name] for name in labels]

    # Check only external clothing with an overlapping world bounding box.
    def limits(ob):
        corners = np.array([ob.matrix_world @ Vector(corner) for corner in ob.bound_box])
        return corners.min(0), corners.max(0)

    low, high = limits(shorts)
    for label in garments:
        ob = scene.objects[label]
        bottom, top = limits(ob)
        if (top >= low).all() and (bottom <= high).all():
            skin.append(ob)
    # Trim may hang below the shorts. Its entire support and all rigid pieces
    # still need render-level evaluation, with the ink hull removed.
    hardware = []
    evaluate = {o.name: o for o in [shorts, *skin]}
    if garments:
        from .legs_v8 import mounts
        for prefix, spec, adjacent in mounts():
            tag = spec["prefix"]
            unit = [n for n in garments if n.startswith(tag)]
            support = [n for n in garments if n.startswith(prefix) and not n.startswith(tag)]
            if tag not in unit or spec["seat"] not in support:
                raise ValueError("外装缺少挂件或其支座：" + tag)
            hardware.append((tag, unit, [*adjacent, *support]))
            evaluate.update((n, scene.objects[n]) for n in unit + support)
    settings = []
    try:
        for ob in evaluate.values():
            for mod in ob.modifiers:
                if mod.type == "SUBSURF":
                    settings.append((mod, "levels", mod.levels))
                    mod.levels = mod.render_levels
                if mod.type == "SUBSURF" or (mod.type == "SOLIDIFY" and mod.name == "Outline"):
                    settings.append((mod, "show_viewport", mod.show_viewport))
                    mod.show_viewport = mod.type == "SUBSURF"
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()

        def surface(ob):
            evaluated = ob.evaluated_get(graph)
            m = evaluated.data
            pos = mesh_io.positions(m)
            faces = mesh_io.triangles(m)
            transform = np.asarray(evaluated.matrix_world)
            world = pos @ transform[:3, :3].T + transform[:3, 3]
            return world, faces, mesh_io.surface_tree(world, faces)

        def self_contact(label, points, faces, tree):
            # Adjacent triangles touch by construction. Keep separate any folded
            # non-neighbours so a mesh collision is not mistaken for a shadow.
            own = [(a, b) for a, b in tree.overlap(tree) if a < b]
            if not own:
                return
            a, b = np.asarray(own).T
            crossing = ~np.any(faces[a, :, None] == faces[b, None, :], axis=(1, 2))
            if np.any(crossing):
                hit = points[faces[a[crossing]]].reshape(-1, 3)
                result[label] = dict(pairs=int(crossing.sum()), lo=hit.min(0).tolist(), hi=hit.max(0).tolist())

        def overlap(label, first, second):
            points, faces, tree = first
            hits = tree.overlap(second[2])
            if hits:
                hit = points[faces[np.unique([a for a, b in hits])]].reshape(-1, 3)
                result[label] = dict(pairs=len(hits), lo=hit.min(0).tolist(), hi=hit.max(0).tolist())

        cloth = surface(shorts)
        result, legs = {}, {}
        left, right = names["leg"]["L"], names["leg"]["R"]
        if surfaces is not None:
            surfaces[shorts.name] = cloth[:2]
        for ob in skin:
            patch = surface(ob)
            if ob.name in (left, right):
                legs[ob.name] = patch
            if ob.name == "body_pelvis" or ob.name in legs:
                self_contact(ob.name + ":self", *patch)
                if surfaces is not None:
                    surfaces[ob.name] = patch[:2]
            overlap(ob.name, cloth, patch)
        overlap(left + ":" + right, legs[left], legs[right])
        self_contact(shorts.name, *cloth)
        for tag, unit, support in hardware:
            surfaces_for_trim = [(name, surface(evaluate[name])) for name in support]
            gaps = {}
            for name in unit:
                fitting = surface(evaluate[name])
                closest = float("inf")
                for backing, patch in surfaces_for_trim:
                    overlap(name+":"+backing, fitting, patch)
                    tree = patch[2]
                    # Sample from the fitted hardware vertices to the support faces.
                    closest = min(closest, min(tree.find_nearest(q)[3] for q in fitting[0]))
                gaps[name] = round(closest*1000., 4)
            print("MOUNT_GAPS_MM", tag, gaps, flush=True)
            if mount_gaps is not None:
                mount_gaps[tag] = gaps
        return result
    finally:
        for modifier, key, state in reversed(settings):
            setattr(modifier, key, state)
        bpy.context.view_layer.update()


def capture(scene, raw, session, detailed):
    import bpy
    from . import section_sheet
    from .evidence import write_json
    from .photography import photo
    from .placement import aim
    params = session.previous
    if params.outfit != "underwear" or params.hair or not session.everyday:
        raise ValueError("近景量体仅用于无发的基础运动装人台")
    if raw.resolve() != raw:
        raise ValueError("近景目录不可重定向")
    raw.mkdir(parents=True, exist_ok=True)
    rig = session.rig
    shots, contacts, sections, midline, release = {}, {}, {}, {}, {}

    def joint(name):
        return rig.matrix_world @ rig.pose.bones[name].head

    def take(key, title, yaw, pitch=0, *, at=None, span=.455, size=820):
        if at is None:
            hip = joint("thigh.L").z
            at = (0., 0., hip - .041)
        item = photo(scene, raw, key, at, span, yaw, pitch, pixels=(size, size), samples=18)
        shots[key] = dict(item, title=title, controls=asdict(session.previous))

    def inspect_fit(key, *, standing=False):
        surfaces = {}
        contacts[key] = contact(scene, session.names, surfaces=surfaces)
        print("FIT_CONTACT", key, contacts[key], flush=True)
        midline[key] = section_sheet.midline(session, surfaces)
        keys = scene.objects["body_pelvis"].data.shape_keys.key_blocks
        release[key] = {s: float(keys["HipFan."+s].value) for s in "LR"}
        if detailed and standing:
            sections[key] = section_sheet.measure(session, surfaces)

    inspect_fit("neutral", standing=True)
    for key, title, yaw, pitch in (("front", "正面平视", 0, 0), ("rise", "微仰 · 裤口", 14, -12),
                                   ("back", "后片与下缘", 180, 0), ("side", "侧缝与外弧", 90, 0),
                                   ("oblique", "前斜 3/4", 38, 0), ("rear", "后斜 3/4", 142, 0)):
        take(key, title, yaw, pitch, size=960)

    if detailed:
        views = section_sheet.capture(scene, raw, session)
        axes = {"thigh_fullness": ("大腿围", 34), "hip_width": ("髋宽", 145),
                "glute_fullness": ("后片纵深", 110), "weight": ("整体体量", 40)}
        for axis, (title, angle) in axes.items():
            for column, value in enumerate((-1., 0., 1.)):
                session.apply(replace(params, **{axis: value}))
                key = f"{axis}_{column}"
                if value:
                    inspect_fit(key, standing=True)
                caption = title + ("  −1", "  0", "  +1")[column]
                take(key, caption, 0, size=640)
                take(key+"_turn", caption, angle, size=640)
        session.apply(params)
        write_json(raw / "section_record.json", dict(profile=scene["profile"], shots=views, sections=sections,
                   method="渲染级无描边三角面；膝至髋股骨轴法面；mm；截面面积重心；Feret 长短径；"
                          "半径 CV 按等弧长 360 点；圆度 4πA/P²"))

    bones = [rig.pose.bones[stem + side] for stem in ("thigh.", "shin.") for side in "LR"]
    original = [b.matrix_basis.copy() for b in bones]

    def rest():
        for bone, before in zip(bones, original, strict=True):
            bone.matrix_basis = before
        bpy.context.view_layer.update()

    def pose(lift, spread):
        rest()
        angle = math.radians(spread)
        for side, sign in (("L", 1), ("R", -1)):
            if spread or (lift and sign > 0):
                bend = math.radians(lift if sign > 0 else 0)
                lateral = sign*math.sin(angle) if spread else .055
                aim(rig, "thigh." + side, (lateral, -math.sin(bend)*math.cos(angle), -math.cos(bend)*math.cos(angle)))
        if lift:
            aim(rig, "shin.L", (.04, .16, -.985))

    try:
        for i, (lift, spread, yaw) in enumerate(((30, 0, 28), (60, 0, 52), (0, 16, 0),
                                                 (0, 32, 0), (0, 32, 165), (40, 18, 36),
                                                 (0, 45, 0), (0, 45, 180), (0, 45, 38))):
            pose(lift, spread)
            key = "move_" + str(i)
            inspect_fit(key)
            caption = (f"屈髋 {lift}° " if lift else "") + (f"外展 {spread}°" if spread else "")
            if yaw > 90:
                caption += " · 背面"
            elif spread and not lift and yaw:
                caption += " · 前斜"
            take(key, caption, yaw, span=.635, size=760)
            shots[key]["pose"] = {b.name: list((b.tail-b.head).normalized()) for b in bones}
        if detailed:
            for axis in axes:
                for value in (-1., 1.):
                    rest()
                    session.apply(replace(params, **{axis: value}))
                    for lift, spread in ((60, 0), (0, 32), (0, 45)):
                        pose(lift, spread)
                        key = f"{axis}_{value:+g}_raise{lift}_open{spread}"
                        inspect_fit(key)
                        title = axes[axis][0] + (" −1" if value < 0 else " +1")
                        take(key, title + (f" · 屈髋 {lift}°" if lift else f" · 外展 {spread}°"),
                             46 if lift else 0, span=.64, size=540)
                        shots[key]["pose"] = {b.name: list((b.tail-b.head).normalized()) for b in bones}
    finally:
        rest()
        if detailed:
            session.apply(params)

    if detailed:
        for i, (bone, title, yaw, pitch, width) in enumerate((
                ("upperarm.L", "肩臂 · 前", 32, 0, .325), ("upperarm.L", "肩臂 · 后", 139, 0, .325),
                ("forearm.L", "肘 · 外侧", 68, 0, .221), ("forearm.L", "肘 · 后", 155, 0, .24),
                ("shin.L", "膝 · 前", 0, 0, .274), ("shin.L", "膝 · 侧", 90, 0, .274),
                ("shin.L", "膝窝", 180, 0, .274), ("foot.L", "踝与足弓", 74, 6, .303),
                ("foot.L", "足背与趾端", 24, 34, .3))):
            pos = joint(bone)
            if bone == "foot.L":
                pos.y -= .052
                pos.z -= .025
            take("joint_"+str(i), title, yaw, pitch, at=tuple(pos), span=width, size=680)
    write_json(raw / "fit_record.json", dict(profile=scene["profile"], shots=shots, contacts=contacts,
               hip_fan=release, midline_mm=midline, midline_origin="髋关节中点，沿骨盆轴向上为正，正中矢状面交线最低点"))


def proof_grid(raw, shots, rows, dst, title, subtitle, edge=540):
    from .plates import _caption, _save, _BAND, _GAP, _TOP, page, proof
    dst.parent.mkdir(exist_ok=True, parents=True)
    width = max(len(row) for row in rows) * (edge + _GAP) + _GAP
    height = _TOP + len(rows) * (edge + _BAND + _GAP)
    board, pen = page(title, subtitle, width, height)
    for j, row in enumerate(rows):
        y = _TOP + j * (edge + _BAND + _GAP)
        for i, key in enumerate(row):
            tile = shots[key]
            x = _GAP + i * (edge + _GAP)
            _caption(pen, x, y, edge, tile["title"], accent=j%2 == 0)
            board.paste(proof(raw / tile["file"], (edge, edge)), (x, y + _BAND))
    return _save(board, dst)


def assemble(raw, target):
    import json
    record = json.loads((raw / "fit_record.json").read_text(encoding="utf8"))
    shots = record["shots"]
    hero = [["front", "rise", "oblique"], ["back", "side", "rear"]]
    rows = hero.copy()
    if "weight_1" in shots:
        for axis in ("thigh_fullness", "hip_width", "glute_fullness", "weight"):
            rows.append([f"{axis}_{i}" for i in range(3)])
    boards = [proof_grid(raw, shots, rows, target / "hip_thigh_closeup.png",
                         "01   /   运动短裤 · 髋腿衔接", "无发运动人台     /     等视幅 · 正交", 610),
              proof_grid(raw, shots, [[f"move_{i+j}" for i in range(3)] for j in (0, 3, 6)],
                         target / "hip_thigh_motion.png", "02   /   运动短裤 · 动作",
                         "原骨架    /    屈髋与双侧外展", 600)]
    if "joint_0" in shots:
        views = [[key+"_turn" for key in row] for row in rows[2:]]
        boards.append(proof_grid(raw, shots, views, target / "hip_thigh_angles.png",
                                 "03   /   分档侧后观察", "同一中性配方     /     每行仅变一个参数"))
        stress = [[f"{axis}_{value:+g}_raise{lift}_open{spread}"
                   for lift, spread in ((60, 0), (0, 32), (0, 45)) for value in (-1., 1.)]
                  for axis in ("thigh_fullness", "hip_width", "glute_fullness", "weight")]
        stress.insert(0, [f"move_{i}" for i in (0, 1, 2, 3, 6, 7)])
        boards.append(proof_grid(raw, shots, stress, target / "hip_thigh_stress.png",
                                 "05   /   四轴端值与动作", "首行：基准体型    /    下四行：各轴两端 × 屈髋 60°、外展 32° / 45°", 460))
        boards.append(proof_grid(raw, shots, [["joint_"+str(i+j) for i in range(3)] for j in (0, 3, 6)],
                                 target / "limb_closeup.png", "04   /   四肢转面", "肩、肘、膝与足部    /    原生细部镜头"))
        from . import section_sheet
        boards.append(section_sheet.assemble(raw, target, shots, record["midline_mm"]))
    return boards


def garment_page(name, raw, target):
    import json
    data = json.loads((raw / "photographs.json").read_text(encoding="utf8"))
    rows = [[f"{layer}{n}" for n in range(3)] for layer in ("out", "base", "cloth")]
    rows.append(["cloth3", "cloth4", "cloth5"])
    def metric(side):
        ring = data["cuffs"][side]
        return f"{side}  {ring['circularity']:.4f}  /  {ring['long_over_short']:.3f}  /  {ring['max_turn_deg']:.1f}°"
    subtitle = "末两排仅裤片    ·    控制笼投影：圆度 / 长短比 / 最大转角     " + metric("L") + "      " + metric("R")
    return proof_grid(raw, data["shots"], rows, target / f"{name}_thigh_closeup.png",
                      name+"    /    裙裤与腿部衔接", subtitle, 640)
