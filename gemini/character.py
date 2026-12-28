"""Presentation design: star-metal fittings, two-layer trains and a blue-violet grooming program."""
from __future__ import annotations

from common.controls import Params

BODY = Params()  # 中性量体，保留定稿配色及头脸工艺


def design():
    return dict(controls=BODY, label="星光猫 · Gemini", version="V8-R38 / M6", height=1.76, pose="display",
                hair_prefixes=("gh_waves_", "gh_curls", "gh_face_locks", "gh_buns", "gh_crown", "gh_fringe", "gh_ahoge"),
                outer_prefixes=("gh_earring_",),
                portrait="volumetric",head=dict(center=(0.,0.,1.555)),
                references={"sheet":"references/Gemini_三视图.png", "portrait":"references/_avatar.png",
                            "original":"references/ZipZipPipe_Gemini_original.jpg"},
                acceptance=dict(bones=1159,chains=15,expressions=23,hair_islands=148),
                camera=dict(center=(.026,0.,.89),span=1.976,portrait=(0.,-.035,1.549),detail=.262),
                parts=("双分长发","额发与鬓角","星光饰品","猫耳","星纹织物与燕尾","尾巴","松糕鞋"))


def parameters():
    """将本文件的美术参数按原有分区交给装配器；表情等有序数据不重排。"""
    return {
        "basics": ART_BASICS,
        "last_fit": ART_LAST_FIT,
        "rig": ART_RIG,
        "raise_psd": ART_RAISE_PSD,
        "toon": ART_TOON,
        "stitch": ART_STITCH,
        "costume_fx": ART_COSTUME_FX,
        "top_tex": ART_TOP_TEX,
        "hairlock": ART_HAIRLOCK,
        "hairlook": ART_HAIRLOOK,
        "head": ART_HEAD,
        "facedraw": ART_FACEDRAW,
        "face": ART_FACE,
        "expressions": ART_EXPRESSIONS,
        "hands": ART_HANDS,
        "hands_tex": ART_HANDS_TEX,
        "hands_v8": ART_HANDS_V8,
        "body": ART_BODY,
        "shoulders_v8": ART_SHOULDERS_V8,
        "neck_v8": ART_NECK_V8,
        "form_v8": ART_FORM_V8,
        "legs_v8": ART_LEGS_V8,
        "shoes": ART_SHOES,
        "shoelast_v8": ART_SHOELAST_V8,
        "face_v8": ART_FACE_V8,
        "oralmotion_v8": ART_ORALMOTION_V8,
    }


def model(p):
    from .parts import gemini_hair
    if p.controls.outfit == "underwear":
        if p.controls.hair:
            p.hair(gemini_hair)
        return
    from common import body, form_v8, legs_v8, shoelast_v8, shoulders_v8
    from .parts import (gemini_accessories, gemini_ears, gemini_pose, footwear,
                        gemini_skirt, gemini_sleeves, gemini_tail, gemini_top, gemini_ribbon)
    for part in (gemini_top, gemini_ribbon, gemini_hair, gemini_ears, gemini_tail,
                 gemini_accessories, gemini_sleeves, gemini_skirt, footwear):
        if part is gemini_hair:
            p.hair(part)
        else:
            p.detail(part)
    ctx = p.ctx
    cranium=next(o for o in ctx.objs if o.name=="head")
    p.neck(tuple(ctx.objs))
    p.run(gemini_hair.attach_v8_portrait,ctx,cranium,tuple(ctx.objs))
    from .parts import (swallow_v8, ribbons_v8, tail_v8, waves_v8, seams_v8, drape_v8, scalp_v8,
                        paint_v6, boot_v8, hem_v8, sock_v8, parting_v8, tendrils_v8, flow_v8, skylight_v8)
    rest=tuple(ctx.objs)
    p.shape(shoulders_v8, rest)
    for stage in (swallow_v8,ribbons_v8,tail_v8,waves_v8,seams_v8,drape_v8):
        p.adjust(stage,rest)
    p.run(scalp_v8.fit,ctx,cranium,rest)
    results=p.run(paint_v6.install,ctx)
    errors=[(r["name"],r["error"]) for r in results["entries"] if r["status"]=="error"]
    if errors or not results["painted"]:
        raise RuntimeError(f"织物画师失败：{errors}")
    p.run(drape_v8.finish,ctx,tuple(ctx.objs))
    p.adjust(boot_v8,tuple(ctx.objs))
    p.shape(form_v8, rest)
    p.shape(legs_v8, rest)
    for stage in (hem_v8,shoelast_v8,sock_v8,parting_v8,tendrils_v8,flow_v8,skylight_v8):
        p.adjust(stage,rest)
    ctx.after.append(gemini_pose.apply)


def before_expression(p,rig):
    import bpy
    from common import expressions as ex
    from common.host import realtime
    from .parts import stage,joinery
    spec=design()
    out=p.out
    if rig.get("gemini_pose_mode") != "standard":
        raise RuntimeError("先完成标准姿再修整发束")
    scene = bpy.context.scene
    realtime(scene, ex.NAME, spec["head"]["center"], "OpusPush")
    cam = stage.setup(scene, (0., 0., .906), 32)
    stage.aim(scene, (0., 0., .894), (0, 0), 1.87, (937, 1678), ortho=True)
    cam.data.sensor_fit = "VERTICAL"
    bpy.context.view_layer.update()
    join = p.run(joinery.fit,scene,out,True)
    if (join["locks"] != spec["acceptance"]["hair_islands"] or join["rim_dressing"][-1]
            or any(len(j["pieces"]) != 1 for j in join["joints"].values())):
        raise RuntimeError("独立发束装配门禁失败，请检查接缝报告")
    bpy.context.view_layer.update()


def present(p,rig,menu,pose):
    import bpy
    from common import expressions as ex
    from .parts import stage,presentation_v8
    scene=bpy.context.scene
    if not menu or menu.get("v8_expression_count") != 23:
        raise RuntimeError("三维口眼绑定不完整")
    if pose == "display":
        presentation_v8.apply(rig)
    if rig["gemini_pose_mode"] != pose:
        raise RuntimeError("展示姿未正确应用")
    scene["gemini_character"] = "Gemini"
    scene["gemini_expression_count"] = len(ex.expressions())
    scene["gemini_chain_count"] = len(rig["chains"])
    scene["gemini_face_version"] = "v8"
    scene["gemini_release"] = "R38"
    scene["gemini_pose_mode"] = pose
    scene["gemini_pipeline"] = __name__
    scene["gemini_palette"] = "violet-celestial"
    guide = bpy.data.texts.new("GEMINI_BUILD_GUIDE")
    guide.write("Gemini 星光猫 · V8 · R38 · ModelGenerator 独立制作\n")
    guide.write(f"当前姿势：{pose}。面朝 −Y；+X 是角色左侧（金眼）。\n")
    guide.write("表情：打开『表情 Expressions』工作区，在同名对象的修改器菜单切换；首项自然微笑复位。\n")
    guide.write("眉与红晕由图集切换；眼、睫毛、口腔和面颊由实际形态驱动。布局使用材质预览和场景灯光。\n")
    guide.write(f"骨架：{len(rig.data.bones)} 骨，{len(rig['chains'])} 条链，无需自动执行脚本。\n")
    guide.write("全部贴图和表情图块由编译器打包。完整操作项目请查看使用指南文本。\n")
    scene["gemini_build_guide"] = guide.name
    scene.eevee.taa_render_samples = 64
    stage.aim(scene, (.026 if pose == "display" else 0., 0., .89), (0, 0), 1.976, (1984, 2688), ortho=True)


# ── 01 · 骨架、体型与姿态校正 ───────────────────────────────────────────

# 画稿坐标系和服饰、发束的网格处理；骨位由共用静息骨架提供。
ART_RIG = {
    "S": 571.5,
    "ORIGINS": {"front": (293, 1000), "side": (745, 1000), "back": (1245, 1000)},
    "SUBDIVIDED": ("hair_b", "hair_m", "hair_i", "hair_s", "hair_x"),
    "DENSE": (
        "hair_braid",
        "hair_tight",
        "hair_inner",
        "hair_mid",
        "hair_front",
        "hair_fringe",
        "hair_wisp",
        "hair_cap",
        "neck",
    ),
    "CREASE": 48,
    "SOFT": (
        "hair",
        "_petals",
        "_gold",
        "_dome",
        "orn_loop",
        "orn_black",
        "orn_ivory",
        "orn_silk",
        "head",
        "hand",
        "nail",
        "skin",
    ),
    "SHELL_NAMES": ("sk_goldware", "top_jewels"),
    "SHELL_SUFFIXES": ("_gold",),
    # 按顺序取第一个匹配的前缀，单位：米。
    "PUSH": (
        ("hair_fringe", 0.0030),
        ("hair_tight", 0.0025),
        ("hair_braid", 0.0015),
        ("hair_front", 0.0015),
        ("hair", 0.0080),
        ("head", 0.0),
        ("hand", 0.0),
        ("nail", 0.0),
        ("ear", 0.0),
        ("neck", 0.0),
        ("orn_flower", 0.0008),
        ("brooch", 0.0008),
        ("sk_flower", 0.0008),
        ("orn_loop", 0.0006),
        ("orn_silk", 0.0004),
        ("orn", 0.0012),
        ("top_jab", 0.0004),
        ("top_armfrill", 0.0004),
        ("top_cuff", 0.0015),
        ("top_band", 0.0015),
        ("top_collar", 0.0010),
        ("top", 0.0022),
        ("sk_flounce", 0.0030),
        ("sk_front", 0.0015),
        ("sk", 0.0025),
    ),
}

# 抬臂形变档案与标定的驱动通道；不匹配的衣装不安装校正键。
ART_RAISE_PSD = {
    "enabled": False,
    "folder": "data/pose",
    "file": "raise_psd.npz",
    "rest": "raise_psd_rest.npz",
}

# 此套服装相对基础人台的差量。
ART_BODY = {
    "names": {
        "torso": "gem_body_torso",
        "lower_torso": "gem_body_lower_torso",
        "upperarm": {"L": "gem_body_upperarm_L", "R": "gem_body_upperarm_R"},
        "forearm": {"L": "gem_body_forearm_L", "R": "gem_body_forearm_R"},
        "leg": {"L": "sk_legL", "R": "sk_legR"},
    },
}

# 此套服装相对基础人台的差量。
ART_SHOULDERS_V8 = {
    "yoke_followers": ("gm_top_halter", "gm_top_lozenge"),
    "gather": {
        "span": (34., 174.), "turn": (36., 63.),
        "contraction": (.94, .23), "shift": (14., 8.5), "tilt": (.862, .22),
        "L": {
            "cloth": ("gm_gather.L",), "seat": 3.5,
            "rigid": ("gm_upper_pin.L", "gm_upper_pin.L_solid", "gm_upper_drop.L", "gm_upper_drop.L_gem"),
        },
        "R": {
            "cloth": ("gm_gather.R",), "seat": 6.0,
            "rigid": ("gm_upper_pin.R", "gm_upper_pin.R_solid", "gm_upper_drop.R", "gm_upper_drop.R_gem"),
        },
    },
}

# 此套服装相对基础人台的差量。
ART_NECK_V8 = {
    "followers": ("gm_top_halter",),
    "collar": {
        "names": ("gm_top_collar",),
        "across": (1.399, 1.439, .447),
        "depth": (1.402, 1.440, .452),
        "front": (.005, .030),
        "base": (1.4165, 1.433),
        "notch": (.002, .015, .72),
        "arch": (-.0002, .0073, .009, .031),
        "rim": (1.427, 1.439, -.005, .015),
        "drop": (1.427, 1.462, .0075),
        "shift": (.00785, .003, .00525),
    },
}

# 此套服装相对基础人台的差量。
ART_FORM_V8 = {
    "followers": (
        "gm_top_halter", "gm_top_lozenge", "gm_top_sash", "gm_top_eyelets",
        "gm_top_drop", "gm_top_drop_gem", "gm_top_clasp", "gm_top_clasp_solid",
        "gm_top_dart.L", "gm_top_dart.L_solid", "gm_top_dart.R", "gm_top_dart.R_solid",
        "gm_top_bias_L", "gm_top_bias_R",
    ),
    "drape": {
        "names": ("gm_top_bias_L", "gm_top_bias_R"),
        "axis_y": -18.0,
        "draw": (
            (1088., 1097., 1107., 1117., 1127., 1137., 1147., 1157., 1166.),
            (26.5, 22.0, 15.5, 11.2, 7.8, 4.7, 2.4, 0.8, 0.0),
        ),
        "top": (1152., 1166.),
        "angular_ease": (0.45, 0.68, 0.926),
        "gap": 4.6,
        "lateral": .22,
    },
}

# 此套服装相对基础人台的差量。
ART_LEGS_V8 = {
    "adjustments": {
        "R": {
            "rows": (32, 37),
            "heights": (786., 797., 809., 820., 838.),
            "pressure": (1.1, -1.15, -1.15, 1.15, .1),
            "girth": ((.047, 739., 54.), (.049, 459., 36.)),
            "fade": (779., 33.),
        },
    },
    "followers": (
        {
            "side": "R", "prefix": "gem_thigh_",
            "insets": (("gem_thigh_ring_R", 4.1), ("gem_thigh_", 1.8)),
            "rigid": {
                "prefix": "gem_thigh_ring_R_star",
                "pivot": (-55., 803.), "angle": -.205, "shift": -17.8,
            },
        },
    ),
}


# ── 02 · 头脸、五官和表情 ───────────────────────────────────────────

# 此头型的下巴、脸颊、发顶与勾边；骨相和鼻唇基准共用。
ART_HEAD = {
    "chin_lift": (0.008, 1.572),
    "cheek": (1.045, 0.003, 1.514, 0.008, (1.500, 1.504)),
    "crown": (0.0095, 1.628, 1.703),
    "terminal_fraction": 1.0,  # 保留原稿的末环位置和顶序
    "inline": ((0.0240, 0.0180), (1.5300, 1.5350), (1.5680, 1.5640), -0.05),
    "outline": 0.00125,
    "neck": {
        "to_head": (1.434, 1.520),
        "shade": "#DCA79C",
    },
    # 耳夹的夹口和颈侧金属垂链需要固定的耳垂与耳座。
    "ear": {
        "ink": "#5E2C22", "anchor": (.069, .0215, 1.568), "angles": (33, -8),
        "relief": 0., "wall_relief": 0., "lobe_setback": 0., "outline": .0026,
    },
}

# 面部阴影与视角校正：距离以米计，画布范围以毫米计。
ART_FACE = {
    "shadow_hug": 0.79,
    "fringe": (0.0185, 0.0070, 0.105),
    "ear_shade": 0.42,
    "ear_zone": (55.0, 68.0, -42.0, -26.0),
    "forehead_zone": (-12.0, 14.0),
    "shadow_soft": 0.0006,
    "planes": (
        ([(1.6, -11.6), (-0.3, -17.6), (1.5, -25.4), (8.6, -19.3)], 64.0),
        ([(14.0, -16.2), (23.2, -25.0), (28.6, -19.0)], 0.0),
    ),
    "plane_light": 0.75,
    "band_lit": (1.24, 1.0, 0.87),
    "band_dark": (0.71, 0.69, 0.71),
    "forehead": (0.84, 0.83, 0.85),
    "near_tint": (0.955, 0.86, 0.83, 1),
    "base_tint": (0.985, 0.955, 0.94, 1),
    "peak_tint": (1.005, 1.005, 1.0, 1),
    "through": (0.578, 0.375, 0.268),
    # 横移、上下渐隐区间、横向渐隐区间。口部上界相对嘴中心。
    "lean_mouth": (9.6, (-64.0, -57.0, 5.0, 10.5), (20.0, 34.0)),
    "lean_nose": (-6.5, (-31.0, -29.0, -22.2, -20.6), (5.0, 9.0)),
    "lean_lash": (-27.0, -19.0, 20.5, 24.5),
}

# 面部画师参数。位置按眼中点的局部毫米记录；眼高是世界坐标米数。
ART_FACEDRAW = {
    "revision": "gemini-v8-r31",
    "FULL": (-90.0, -95.0, 90.0, 85.0),
    "skin": ("#FFE7DE", "#EBBFB9"),
    # 眼横距、基准高度、眼局部偏移、比例；虹膜半轴；鼻唇颊整体偏移和口线高度。
    "placement": (35.2, 1.5715, -4.8, 1.0), "iris": (14.2, 14.6),
    "feature_dy": -5.5, "mouth_y": -38.0,
    "shaping": (1.0, 1.0, 0.0, 1.0),
    # 开口按序缩放（横、上、下），不折叠乘法；睫毛按根、深、宽、长缩放。
    "aperture": ((1.03, 1.38, 1.12), (0.92, 0.72, 0.72)), "lash_scale": (0.92, 0.90, 0.70, 0.70),
    # -1 睁大、0 休止、0.5 半闭、1 闭合；点序同时约束实体睫毛。
    "contours": {
        "margin": {
            -1: [(-15.6, 0.6), (-13.1, 4.4), (-10, 7.6), (-6.5, 9.7), (-2.8, 10.8), (1.2, 11.25),
                 (5.1, 10.8), (9.1, 9.5), (12.7, 7.0), (15.6, 3.6)],
            0: [(-16.0, 0.2), (-13.6, 3.55), (-10.5, 6.25), (-7.0, 8.1), (-3.2, 9.3), (0.9, 9.75),
                (5.2, 9.45), (9.4, 8.25), (13.1, 6.2), (16.0, 3.3)],
            0.5: [(-16.0, -2.9), (-13.5, -1.1), (-10.5, 0.3), (-7, 1.3), (-3.2, 1.9), (0.9, 2.15),
                  (5.2, 2.0), (9.4, 1.45), (13.1, 0.45), (16.0, -1.2)],
            1: [(-16.0, -5.6), (-13.5, -3.9), (-10.5, -2.4), (-7, -1.2), (-3.2, -0.5), (0.9, -0.3),
                (5.2, -0.5), (9.4, -1.3), (13.1, -2.8), (16.0, -4.6)],
        },
        "top": {
            -1: [(-15.6, 0.6), (-14.2, 3.97), (-11.95, 7.55), (-8.5, 10.40), (-4.1, 12.28), (0.6, 13.09),
                 (5, 13.03), (9.6, 12.02), (13.7, 9.93), (17.4, 7.25), (19.5, 6.90), (22.0, 8.00)],
            0: [(-16.0, 0.2), (-14.64, 3.24), (-12.1, 6.42), (-8.6, 8.86), (-4.3, 10.65), (0.6, 11.55),
                (5.3, 11.50), (10, 10.59), (14.2, 8.78), (17.7, 6.60), (19.5, 6.35), (22.0, 7.55)],
            0.5: [(-16, -2.9), (-14.5, -0.97), (-12.1, 0.90), (-8.5, 2.48), (-4.2, 3.55), (0.6, 4.03),
                  (5.3, 4.0), (10, 3.58), (14.2, 2.69), (17.7, 1.50), (19.5, 1.36), (22.0, 2.30)],
            1: [(-16, -5.6), (-14.5, -3.55), (-12.1, -1.43), (-8.5, 0.27), (-4.2, 1.40), (0.6, 1.73),
                (5.3, 1.65), (10, 0.88), (14.2, -0.72), (17.7, -2.00), (19.5, -2.40), (22.0, -1.70)],
        },
        "wedge": {
            -1: [(15.9, -0.3), (13.6, -6.4), (15.8, -3.25), (17.6, 1.75), (19.4, 4.70)],
            0: [(16, -0.4), (13.8, -5.5), (15.9, -2.95), (17.5, 1.75), (19.4, 4.35)],
            0.5: [(16, -3.0), (14.3, -5.4), (16.4, -4.2), (17.9, -1.57), (19.6, 0.45)],
            1: [(16.2, -4.9), (16.0, -5.4), (17.6, -5.1), (18.8, -4.30), (20.5, -3.20)],
        },
        "lower": {
            -1: [(13.6, -6.4), (10.4, -9.95), (5.9, -11.7), (0.8, -12.15), (-4.3, -11.6),
                 (-9.1, -9.5), (-13.1, -5.7), (-15.6, 0.6)],
            0: [(13.8, -5.5), (10.5, -8.65), (6, -10.4), (0.8, -10.95), (-4.3, -10.4),
                (-9.1, -8.55), (-13.2, -5.1), (-16, 0.2)],
            0.5: [(14.3, -5.4), (10.5, -7.0), (6, -7.82), (0.8, -8.15), (-4.3, -7.82),
                  (-9.1, -7.0), (-13.2, -5.35), (-16, -2.9)],
            1: [(16, -5.4), (13.1, -3.0), (9.4, -1.4), (5.2, -0.6), (0.9, -0.4), (-4.3, -0.8),
                (-10.5, -2.6), (-16, -5.6)],
        },
        "crease": {
            -1: [(-15.2, 8.5), (-12.1, 12.2), (-7.8, 14.8), (-2.5, 16.1), (3, 16.3), (8.8, 15.1), (14, 12.9)],
            0: [(-15.3, 7.3), (-12.1, 10.7), (-7.8, 13.0), (-2.5, 14.5), (3, 14.6), (8.8, 13.9), (14, 11.9)],
            0.5: [(-15.3, 2.2), (-12.1, 4.4), (-7.8, 6.1), (-2.5, 7.1), (3, 7.3), (8.8, 6.8), (14, 5.5)],
            1: [(-15.3, -0.6), (-12.1, 1.6), (-7.8, 3.5), (-2.5, 4.4), (3, 4.5), (8.8, 3.6), (14, 2.0)],
        },
    },
    "lashes": [
        (4.0, 0.30, 1.45, 1, {-1: (80, 6.3), 0: (84, 6.5), 0.5: (72, 5.3), 1: (60, 4.5)}),
        (9.8, 0.42, 1.95, 1, {-1: (96, 9.0), 0: (98, 8.8), 0.5: (84, 7.1), 1: (70, 5.8)}),
        (15.2, 0.44, 1.62, 1, {-1: (112, 9.6), 0: (114, 9.2), 0.5: (100, 7.2), 1: (82, 5.6)}),
        (19.8, 0.48, 1.16, 1, {-1: (124, 6.6), 0: (126, 6.2), 0.5: (108, 4.9), 1: (88, 3.8)}),
        (-10.2, 0.50, 0.78, -1, {-1: (204, 3.5), 0: (200, 3.4), 0.5: (192, 2.8), 1: (184, 2.5)}),
        (-6.8, 0.42, 0.90, -1, {-1: (178, 4.0), 0: (180, 3.8), 0.5: (176, 3.2), 1: (177, 2.9)}),
        (6.4, 0.30, 1.00, 1, {-1: (112, 5.0), 0: (114, 4.9), 0.5: (98, 4.1), 1: (82, 3.5)}),
        (12.2, 0.32, 1.12, 1, {-1: (132, 6.8), 0: (134, 6.5), 0.5: (116, 5.0), 1: (94, 3.9)}),
    ],
    "style": {
        "scalp": "#6B46A6", "ink": "#241110",
        "forehead": [(0, "#F3E1DA", 0.62), (0.45, "#F8EAE4", 0.40), (1, "#FFFFFF", 0)],
        # +1 是角色左眼，-1 是右眼；同瞳只写 0。
        "irises": {
            -1: {
                "scale": (1.11, 1.34), "offset_y": 0.0,
                "dome": ("#5E2B62", "#7A3373", "#A53B7D", "#C84484", "#E35B8D"),
                "window": "#FFD0E5",
                "horizon": "#A23B76",
                "floor": ("#C74882", "#E05D92", "#F47EA0", "#FBA5B5", "#FEC8CA"),
                "pool": "#FFD2CE",
                "caustic": ("#FF9CB8", "#FFE1E8", "#FFFDF1"),
                "fibres": ("#FFD6D1", "#FFF0EA", "#8D3A78", "#C45188"),
                "rim": ("#6B2D64", "#7B356F"),
                "pupil_edge": "#7D326F",
                "pupil": ("#50225A", "#642B64", "#8C387C", "#A64485"),
                "reflex": ("#B8558F", "#E64082"),
                "halo": "#FFC7E1",
                "glow": ("#F25892", "#FFCB43", "#D22561", "#D78A23"),
                "bloom": ("#A3235C", "#AA5034", "#FFF1FA", "#FFFBE5"),
                "rays": "#FFF4C8",
            },
            1: {
                "scale": (1.10, 1.32), "offset_y": -1.0,
                "dome": ("#6B4B46", "#875A42", "#A36A3D", "#C18135", "#DEA141"),
                "window": "#FFF0C0",
                "horizon": "#9A5F32",
                "floor": ("#BA7B32", "#D79836", "#EBB244", "#FFE29A", "#FFF8E2"),
                "pool": "#FFF0A6",
                "caustic": ("#FFF2B8", "#FFFFF2", "#FFFDF1"),
                "fibres": ("#FCE299", "#FFF9D8", "#83522F", "#B17134"),
                "rim": ("#7A4B33", "#8C5838"),
                "pupil_edge": "#8A5635",
                "pupil": ("#4D322A", "#64422E", "#845538", "#A26C3E"),
                "reflex": ("#BA7B3D", "#E39122"),
                "halo": "#FFF5B8",
                "glow": ("#DC993E", "#FFDF7D", "#D88819", "#E2A63D"),
                "bloom": ("#A55322", "#FFF5D5", "#FFD8E8", "#FFF4C0"),
                "rays": "#FFF4C8",
            },
        },
        "eye": {
            "sharp": "#241418", "soft": "#4A2A2A", "rim": "#2C1D24",
            "shadow": "#BFB2BA", "smoke": "#8E767C", "lower": "#EBD6CF",
            "occlusion": "#7A5E60", "waterline": "#DE9C8A", "film": "#E9F1F8",
            "drop": "#EFF5FA", "edge": "#A9BBD0",
            "ring": (-0.045, 0.88, 0.90, 0.61), "almond": True, "pupil_x": 0.158,
            "glints": "star", "catch": ("#FFE6D7", "#FFFEFB", "#FFFAEF", "#FFFFFA", "#FFFEFA"),
            "rim_glints": ((1.05, 0.32), (0.66, 0.25)),
            "whites": [(0, "#F4ECF6"), (1, "#FFFCFC")],
            "lid_shadow": 0.71, "depth": 0.76, "frown_release": 0.0,
            "emission_power": (1.0, 1.42, 2.1),
        },
        "lids": {
            "corner": "#EFB79E", "wash": "#D79E88", "crease": "#7A3B2A",
            "crease_edge": "#A8604A", "rim": "#74403A", "tint": "#DDA08A",
            "tick": "#6E3A30", "silk": "#8E7268", "sheen": "#A08A7C",
            "lustre": "#C6B0A0", "stroke": "#140A0B",
            "base": [(0, "#EFC3AF", 0.95), (0.45, "#F1CBB9", 0.62), (0.8, "#F4D5C6", 0.18), (1, "#F6DCD0", 0)],
            "strands": (("#4E2E26", 0.30), ("#0E0607", 0.60), ("#36201C", 0.46)),
            "follow": 0.43, "arc": True, "seal": False, "fold": 0.56,
            "ticks": (0.85, 0.78, 0.78, 0.0, 0.0), "crescent": ("#FFF7F5", "#CA7984"),
            "band": [(0, "#BC7581"), (0.10, "#773B4D"), (0.28, "#35182C"), (0.50, "#241229"),
                     (0.72, "#321728"), (0.86, "#4A1C2C"), (1, "#682034")],
            "wing": [(0, "#331326"), (0.42, "#582033"), (1, "#873644")],
        },
        "brow": {
            "socket": "#EDC2AE",
            "arch": [(-18.8, 18.35), (-13.8, 19.85), (-8, 21.10), (-1.5, 21.95), (5, 22.20), (11.6, 21.45), (18.9, 19.0)],
            "pressed": [(-18, 9.1), (-13, 10.7), (-8, 12.9), (-1.5, 15.5), (5, 17.8), (12, 19.3), (19, 19.9)],
            "lift": (15.2, 0.70),
            "widths": [(0, 0), (.12, .78), (.30, 1.84), (.51, 2.16), (.78, .96), (1, 0)],
            "shadow": (1., "#805479", 0.15, 0.48),
            "gradient": [(0, "#A17A99", 0.46), (0.27, "#795580", 0.84), (0.63, "#694673", 0.92), (1, "#8D6A96", 0.54)],
        },
        "cheek_tear": {
            "origin": {-1: (10.3, -12.5, 5.7), 1: (11.2, -11.8, .75)},
            "rim": [(1., -12.5), (4., -12.4), (8., -11.9), (11.2, -10.4), (14., -8.9)],
            "film": "#A8CAFA", "edge": "#FFFDF9", "trail": "#C1DCFF",
            "shadow": "#91618B", "drop": "#C1D8FE", "light": "#F2FAFF",
        },
        "lid_light": {
            "arc": (19.5, 1.45, 1.05, 12.4, 14.2),
            "wash": "#EFA29D", "light": "#FFF1E2", "glint": "#FFFBF3", "undertone": "#BF627D",
        },
        "nose": {
            "mirror": False, "facet": [(-.54, 2.82), (.82, 3.50), (.46, 2.13)],
            "base": (.65, 6.4, 3.55, 2.18, "#F39B88", .19, 1.45),
            "shadow": [(-.83, 4.80), (1.31, 4.95), (.22, 3.2)], "shadow_ink": "#C26B65",
            "lights": [(.18, 10.12, 3.55, 3.72, "#FFF3F0", .78, .89),
                       (.18, 10.45, 2.32, 2.16, "#FFFEF5", 1.24, .25)],
        },
        "lips": {
            "shade": "#E9AE9D", "turned": "#D98F81", "side_teeth": "#F2E8E2",
            "upper_teeth": "#F0DDD4", "smiling_teeth": "#FDF6F2", "lower_line": "#7A352B",
            "upper_line": "#3E1812", "chin": "#E2AC96", "dimples": "#C98370",
            "arc": (15.58, -.49, 2.92, .78),
            "widths": [(0.,.035),(.038,1.03),(.18,.87),(.40,.62),(.5,.5),(.60,.62),(.82,.87),(.962,1.03),(1.,.035)],
            "wash": "#F59094", "lower": "#F7ABA7", "gloss": "#FFF8EC",
            "gradient": [
                (0.,"#9D5356",.42),(.052,"#7E393F",.97),(.24,"#C77677",.84),(.46,"#E89E95",.51),
                (.50,"#F9B5A8",.35),(.54,"#E89E95",.51),(.76,"#C77677",.84),
                (.948,"#7E393F",.97),(1.,"#9D5356",.42),
            ],
            "cavity": [(0, "#994259"), (0.35, "#D87083"), (1, "#FFA8B3")], "tongue": "#FFAFBC",
            "hide_teeth_above": 3.0,
        },
        "blush": {
            "centre": (39.8, -24.1), "radius": 36.2, "aspect": .57, "power": 1.,
            "transform": (.91, 7.25), "swell": (3.4, -3.2, 3., .12), "squint": 2.,
            "bridge": (0, -21.8, 52., 7.6, "#F58492"), "bounce": "#FFF5F0",
            "stops": [
                (0, "#F98895", 0.58), (0.32, "#FB9CA5", 0.49),
                (0.66, "#FDB1B3", 0.28), (0.86, "#FFC3BA", 0.10), (1, "#FFD0C4", 0),
            ],
            "hatch": (0.60, 0.40, 0.52, "#DD647E", 0.40, 0.12),
            "marks": [(-7.1, 1.7), (-3.8, 2.45), (-0.7, 2.8), (2.9, 2.28), (6.9, 1.5)],
        },
        "ear": {
            "rim": "#FFF6EF", "bowl": "#E6B9AB", "canal": "#D6A394",
            "helix": "#F9E6DC", "stroke": "#8A5042", "inner": "#6E382C",
            "outer": "#7E4638", "crease": "#A55F4E",
        },
        "sun": {
            "ray": "#FFD257", "core": "#FFF6D8", "flare": "#FFF3C2",
            "tip": "#FFAE26", "disc": "#FFD976", "centre": "#FFFEF4",
            "ring": "#FFD769",
            "halo": [(0, "#FFC23A", 0.80), (0.35, "#FF9A1E", 0.40), (1, "#FF7A10", 0)],
        },
    },
}

# 三维眼口静置标定。几何用米，眼睑样条及注明 mm 的序列用毫米。
ART_FACE_V8 = {
    # 颅面、眼睑、光学层和表情形态键共用同一组锚点。
    "eye_x": 0.0352, "eye_z": 1.5667, "eye_half": 0.01772,
    "lid_x": .03691, "iris_x": .0142, "iris_z": .0146,
    "iris_inset": .0004, "mouth_z": 1.5280,
    "orbit": (-.05214, .00315, .365, .017, 59.),
    "iris_depth": .0020, "cornea_depth": .00115,
    "shadow_strip": (.417, .583),
    "lids_mm": {
        "knots": (-1., -.96, -.86, -.71, -.54, -.34, -.12, .12, .36, .54, .70, .86, 1.),
        "upper": (3.70,5.47,7.05,8.61,9.79,10.86,11.54,11.67,11.29,10.31,8.81,6.14,1.68),
        "lower": (3.70,-.78,-5.35,-8.3,-10.15,-11.30,-11.88,-12.04,-11.76,-10.91,-8.51,-4.83,1.68),
        "brush": (.08,1.64,3.08,4.22,4.83,5.37,5.97,5.83,6.37,6.48,6.98,9.10,9.51),
    },
    "lashes": {
        "upper_overlap": (.00019, .00038), "tuft_height": .825,
        "wing": (.00866, .00318, .00128),
        "sweep_depth": (.00115, .00105, .00054, .00169, .00067),
        "fan": .000055,
        "feather": (.00898, .00542, .000025),
        "lower_width": (.000065, .00019, .00512),
        "hook_x_mm": (5.38, 8.84),
        "hook_knots": (0., .10, .20, .36, .50, .61, .72, .86, 1.),
        "hook_lower_mm": (2.35, 1.39, .29, -1.57, -2.97, -4.02, -5.1, -6.44, -7.54),
        "hook_upper_mm": (2.39, 3.31, 3.95, 4.36, 3.68, 2.40, -.91, -4.73, -7.49),
        "crease_offset": (.00254, .0006),
        # 睫束依次是根部位置、跨度、高度和宽度，后三项以毫米计。
        "upper_tufts_mm": ((.256, 5.46, 4.14, 4.14), (.741, 8.37, 2.22, 6.48)),
        # 下睫束直接按米标定，列序与上睫束相同。
        "lower_tufts": (
            (0.56, 0.00095, 0.0008500000000000001, 0.0007700000000000001),
            (0.73, 0.00116, 0.00062, 0.0009),
            (0.865, 0.0013700000000000001, 0.0008500000000000001, 0.00064),
        ),
    },

    # L 为角色自身左眼（+X）。同瞳可按侧引用同一个调色方案。
    "iris_by_side": {"L": "gold", "R": "rose"},
    "iris_stops": (-1., -.64, -.35, -.18, -.05, .10, .24, .49, .73, 1.),
    "iris_profiles": {
        "gold": {
            "centre": (-.006, -.036),
            "radii": (.863, .988),
            "pupil_centre": (-.018, -.092),
            "pupil_radii": (.253, .321),
            "washes": (
                (115,70,55),(176,143,118),(169,118,74),(161,97,39),(229,146,45),
                (255,179,63),(255,200,67),(255,221,85),(255,225,112),(234,163,74)
            ),
            "heart": (255,200,89),
            "pool": (255,234,154),
            "inner_rim": (139,77,47),
            "outer_rim": (87,41,47),
            "pupil": (116,60,21),
            "core": (235,157,58),
            "glint_origin": (-.066, -.580),
        },
        "rose": {
            "centre": (.013, -.036),
            "radii": (.857, .988),
            "pupil_centre": (.041, -.092),
            "pupil_radii": (.253, .362),
            "washes": (
                (93,38,83),(166,72,157),(184,71,160),(151,41,103),(195,54,111),
                (250,112,146),(254,132,153),(255,171,179),(255,186,192),(250,139,157)
            ),
            "heart": (251,119,147),
            "pool": (255,193,187),
            "inner_rim": (145,36,89),
            "outer_rim": (95,23,64),
            "pupil": (128,23,71),
            "core": (230,77,132),
            "glint_origin": (-.008, -.580),
        },
    },
    # 形状、中心、横纵半径、颜色、遮盖率、柔边。None 取本眼偏心高光位置。
    "catchlights": (
        ("oval", None, .144, .142, "#FFF5FC", .32, .039),
        ("oval", None, .098, .096, "#FFFFFF", 1., .005),
        ("sparkle", (.824, .025), .14, .141, "#FFFDF8", .97, .006),
        ("sparkle", (-.835, .025), .130, .128, "#FFFAF4", .98, .006),
        ("oval", (.493, .244), .041, .039, "#FFFFFF", 1., .005),
        ("oval", (-.502, .196), .029, .027, "#FFF0D8", .73, 0.),
    ),
    "limbus_rgb": (255, 250, 245), "limbus_edge": "#FEF9F6",
    "cornea_tint": (1.0, .98, .96, 1.0),
    "shadow_tint": (.071, .046, .196, 1.),
    "cornea_opacity": .052, "refraction": .075,
    "cornea_arc": (-.28, .38, .175, .034, .29, 1.35),
    "shine": (.50, .42, .36, 4.2, .32),
    "colors": {
        "sclera": ("#FFFBF7", "#DECDDF"),
        "eyeline": ("#4A2635", "#421E2F"),
        "lower_lash": ("#8C5A6B", "#75475B"),
        "crease": ("#BA7D86", "#AF737F"),
        "brush_light": "#D88D87",
        "upper_stops": [(0., "#C77A7B"), (.18, "#6E2D3B"), (.39, "#4A2635"), (.62, "#401C29"), (.91, "#4B1B27"), (1., "#873B4A")],
        "lower_stops": [(0., "#FDDADA"), (.30, "#C88282"), (.72, "#BC6974"), (.88, "#903949"), (1., "#842D3D")],
    },

    "oral_rise": .00125, "oral_width": 1.32,
    # 口袋、牙带和舌头：材质底色、半宽、高度基准、半高、深度和弧量。
    "oral_layers": (
        ("oral", "#411C32", 0.010, -0.0003, 0.0032, 0.0055, 0.0040),
        ("teeth", "#FFF1DF", 0.0081, 0.00082, 0.00068, 0.0057, 0.00015),
        ("tongue", "#D17585", 0.0074, -0.00130, 0.00074, 0.0059, 0.00020),
    ),
    "revision": "R38",
}

# 唇缝与口腔深度用色。
ART_ORALMOTION_V8 = {
    "seam_colors": [
        (0., "#994E58"), (.06, "#873942"), (.25, "#BE6D70"), (.50, "#E59790"),
        (.75, "#BE6D70"), (.94, "#873942"), (1., "#994E58"),
    ],
    "depth_colors": [
        (0., "#A74960"), (.40, "#92374F"), (.78, "#6F253E"), (1., "#552036"),
    ],
    "tint": (.76, .63, .68, 1.),
}

# 菜单按插入顺序映射图块。键是姿态 ID，显示名可独立翻译。
ART_EXPRESSIONS = {
    "default_smile": True,
    "smile_rest": {"mouth": "smile", "blush": 0.60},
    # 虹膜反光参数为字典时，使用程序化日光图案。
    "sheet": {
        "自然微笑": ("自然微笑 Natural smile", {
            "mouth": (11.1, 1.87, -0.50, 0.0, 0.62, 1.0), "mouth_skew": 0.31, "blush": 0.59,
            "brow_angle": 0.10, "brow_raise": 0.09, "gaze_x": 0.04, "highlight_size": 1.38,
        }),
        "平静": ("平静 Calm", {"mouth": (6.9, -0.25, 0.0, 0.0, 0.55, 0.9), "blush": 0.39}),
        "惊讶": ("惊讶 Surprised", {
            "mouth": "gasp", "wide": 0.82, "brow_raise": 0.54, "blush": 0.42, "pupil": 0.85,
            "highlight_size": 1.40,
        }),
        "害羞": ("害羞 Shy", {
            "mouth": (7.2, -0.3, -0.2, 0.0, 0.58, 1.0), "mouth_skew": 0.24, "blush": 1.0,
            "gaze_x": -0.36, "gaze_y": -0.38, "squint": 0.26, "brow_angle": 0.66,
            "brow_raise_r": 0.13,
        }),
        "鼓腮": ("鼓腮 Puffed cheeks", {
            "mouth": "pout", "puff": 1.0, "mouth_skew": 0.32, "brow_angle": -0.43, "blink": 0.08,
            "blush": 0.74,
        }),
        "闭眼轻笑": ("闭眼轻笑 Closed-eye smile", {
            "blink": 1.0, "mouth": (11.6, 2.22, -0.54, 0.0, 0.62, 1.0), "mouth_skew": 0.19,
            "blush": 0.68, "brow_raise": 0.12,
        }),
        "认真": ("认真 Focused", {"mouth": "neutral", "brow_angle": -0.94, "blink": 0.18, "blush": 0.29}),
        "委屈": ("委屈 Hurt", {
            "mouth": "sad", "brow_angle": 0.98, "brow_raise": -0.24, "gaze_y": -0.22, "blink": 0.06,
            "tear": 0.45, "blush": 0.62, "pupil": 1.12, "highlight_size": 1.48,
        }),
        "俏皮微笑": ("俏皮微笑 Playful smile", {
            "mouth": "smile", "blush": 0.78, "wide": 0.62, "brow_raise": 0.48, "brow_angle": 0.25,
            "gaze_x": 0.05, "mouth_skew": 0.12, "highlight_size": 1.45,
        }),
        "浅笑": ("浅笑 Faint smile", {"mouth": "faint", "blush": 0.55}),
        "微笑": ("微笑 Smile", {"mouth": "smile", "blush": 0.6, "squint": 0.25, "brow_raise": 0.15}),
        "开心": ("开心 Happy", {
            "mouth": {"smile": 0.45, "ah": 0.55}, "blush": 0.7, "squint": 0.35, "brow_raise": 0.35,
        }),
        "闭眼笑": ("闭眼笑 Smiling, eyes closed", {
            "blink": 1.0, "mouth": "smile", "blush": 0.7, "brow_raise": 0.3,
        }),
        "说话": ("说话 Speaking", {"mouth": "ah"}),
        "难过": ("难过 Sad", {"mouth": "sad", "brow_angle": 0.9, "gaze_y": -0.35, "blink": 0.12}),
        "含泪": ("含泪 In tears", {"mouth": "sad", "brow_angle": 1.0, "tear": 1.0, "blink": 0.08}),
        "严厉": ("严厉 Stern", {"brow_angle": -1.0, "blink": 0.2}),
        "冷淡": ("冷淡 Cold", {"blink": 0.32, "gaze_x": 0.2}),
        "闭眼": ("闭眼 Eyes closed", {"blink": 1.0}),
        "单眼眨": ("单眼眨 Wink", {"blink_l": 1.0, "mouth": "smile", "blush": 0.6, "brow_raise_r": 0.3}),
        "看向她的左边": ("看向她的左边 Looking to her left", {"gaze_x": 0.9}),
        "看向她的右边": ("看向她的右边 Looking to her right", {"gaze_x": -0.9}),
        "眼中有光": ("眼中有光 Light in her eyes", {"eye_glow": 0.4, "iris_reflection": {}, "reflection": 0.35}),
    },
}


# ── 03 · 发型、发束和头皮 ───────────────────────────────────────────

# Hair envelope in rest space (metres); angles in degrees, +X to the left.
ART_HAIRLOCK = {
    "C0": (0., .012, 1.594),
    "HA": .0975, "HL": .110, "HBF": .1075, "HBB": .1185, "HC": .1160,
    "INK": "#54200F",
    # Local seats: azimuth, elevation, widths before/after the centre, height, radial offset.
    "bed": ((96., 34., 15., 10., 9., -.0095),),
    "hanging": ("back", "mid", "inner", "front", "wisp", "fly_f"),
    "clear_front": ("front",),
    # Elliptical clearance envelope of the garment below the waist.
    "clearance": {
        "z": (.70, .80, .90, 1., 1.10),
        "a": (.345, .300, .245, .180, .130),
        "b": (.247, .203, .153, .107, .066),
        "top": 1.08, "front": -.02,
    },
    "crown_z": 1.668,
    "mw_z": (1.40, 1.50),
    "density_z": (1.47, 1.56),
    "body_z": (1.46, 1.58),
    "free_z": (1.52, 1.40),
    "widen_x": (.55, .90),
    "widen_z": (.100, .060),
    "axis_y": .030,
}

# Painted sRGB stops, linear socket defaults and optical transmission multipliers.
ART_HAIRLOOK = {
    "LIT": ((0.0, "#4B4B9C"), (0.20, "#636CC8"), (0.36, "#7682DC"),
            (0.50, "#8596E9"), (0.62, "#97AAF3"), (0.80, "#B0C5FF"), (1.0, "#D9EEFF")),
    "SHD": ((0.0, "#31306A"), (0.15, "#494DA3"), (0.32, "#5B65BC"),
            (0.50, "#6A75CC"), (0.66, "#7D85DB"), (0.85, "#9C95E6"), (1.0, "#BFC4FF")),
    "MAT_BASE": "#8596E9", "MAT_SHADE": "#6A75CC", "MAT_SPEC": "#CDEBFF",
    "MAT_SPEC_SHADE": "#A9BEFA", "MAT_PASS": "#B59BF4", "MAT_LINE": "#2B2452",
    "MAT_LINE_LIT": "#5C55A4", "TIPS": ("#E6B4EE", "#DEA6E6", "#BC92D8"),
    "TIP_GRADIENT_M": 0.0,
    "TIP_GRADIENT_W": 1.0,
    "TIP_GRADIENT_LIT": (1.0, 0.46, 0.84, 1.0),
    "TIP_GRADIENT_SHD": (0.48, 0.18, 0.62, 1.0),
    "RING": (.405, .235),
    "FLAT": .80,
    "sockets": {
        "Base": (1, 1, 1, 1),
        "Shade": (0.6, 0.4, 0.35, 1),
        "SpecColor": (1, 0.62, 0.32, 1),
        "DeepTint": (0.60, 0.48, 0.52, 1),
        "TermColor": (0.89, 0.30, 0.20, 1),
        "SpecColor2": (0.90, 0.22, 0.08, 1),
        "Core": (1, 0.80, 0.58, 1),
        "Pass": (1.0, 0.42, 0.12, 1),
        "LineColor": (0.144, 0.024, 0.0086, 1),
        "LineLit": (0.27, 0.045, 0.0095, 1),
        "SpecShade": (0.60, 0.17, 0.08, 1),
        "TipLit": (0.88, 0.33, 0.165, 1),
        "TipShade": (0.347, 0.135, 0.0865, 1),
        "TipGlow": (0.676, 0.267, 0.147, 1),
    },
    "transmission": {
        "backlight": (1.0, 1.50, 2.50, 1.0),
        "depth": (0.80, 0.60, 0.46, 1.0),
        "glass": (0.92, 0.72, 0.58, 1.0),
        "seep": (0.40, 0.21, 0.17, 1.0),
        "silk_lo": (0.92, 0.76, 0.64, 1.0),
        "silk_hi": (1.10, 1.03, 0.94, 1.0),
        "silk_far": (0.66, 0.42, 0.31, 1.0),
        "silk_spec": (1.10, 1.30, 1.42, 1.0),
        "rim": (1.0, 0.62, 0.34, 1.0),
        "bleed_lit": (0.97, 0.72, 0.55, 1.0),
        "bleed_shd": (0.96, 0.74, 0.66, 1.0),
        "ink_lit": (1.30, 1.35, 1.5, 1.0),
    },
    # Tangent highlights and stroke contrast are independent of length-wise dyeing.
    "anisotropy": {
        "strength": .42,
        "dye": True,
        "halo_root": "#C9E7FF",
        "halo_tip": "#F2D6F3",
        "sheen_root": "#DCEAFF",
        "sheen_tip": "#F2DDF2",
        "groove_lit": "#4C4C9E",
        "groove_shd": "#3B3888",
        "dye_lit": "#DCA9E6",
        "dye_shd": "#B690DA",
        "tip_lit": "#F0D2F4",
        "tip_shd": "#D8B2E8",
        "edge_lit": "#4A469E",
        "edge_shd": "#3A3688",
        "depth_lit": "#7C86E4",
    },
}


# ── 04 · 手型、腕部与甲片 ───────────────────────────────────────────

# 手腕蒙皮、关节辅助骨、皮肤与甲片材质。
ART_HANDS = {
    "continuous_wrist": True,
    # 关节最大外凸、向前补偿（米）和满屈角（度）。
    "KNOB": (
        (0.0027, 0.0006, 82.0),
        (0.0012, 0.0008, 90.0),
        (0.0004, 0.0004, 60.0),
    ),
    "grain_tint": (-0.03, -0.17, -0.20),
    "skin_tones": {"RimScale": 0.55, "RimDepth": 0.16, "SSS": 0.36, "Term": 0.15},
    "nail_tones": {"SSS": 0.25, "Term": 0.0, "RimScale": 0.55, "RimDepth": 0.16},
    "nail_base": "#F8CFC4",
    "nail_shade": (0.84, 0.63, 0.59),
    "nail_sheen": (1.0, 0.955, 0.925, 1.0),
    "skin_outline": 0.0014,
    "nail_outline": 0.0009,
}

# 此套服装相对基础人台的差量。
ART_HANDS_V8 = {
    "forearm_prefix": "gem_body_forearm_",
}

# 手部底色沿用全身肤色；以下为局部血色、掌纹、腕静脉和甲面染色。
ART_HANDS_TEX = {
    "rose": "#F6BAB0",
    "deep": "#D98474",
    "ink": "#9A4E3D",
    "fold": "#CF8A7A",
    "cool": (0.950, 0.985, 1.03),
    "pale": (1.0, 1.012, 1.0),
    "undertone": (0.3, 1.0, -1.2),
    "cuff_tint": (0.6, 1.0, 1.05),
    "ink_seed": 5,
    "nail": {
        "bed": "#F6C1B6",
        "centre": "#F8CDC2",
        "edge": "#EDAA9E",
        "moon": "#FBE0D8",
        "smile": "#F2B3A7",
        "tip": "#FAE3D8",
        "light": "#FFF6F1",
    },
}


# ── 05 · 色板、服装与缝线 ───────────────────────────────────────────

# 角色色板、分层饰面、命名前缀与精确反射表。色值为 sRGB，倍率为线性值。
ART_TOON = {
    "PAL": {
        "skin": "#FCE8E2",
        "skin_s": "#E3AFA3",
        "hair": "#E77C4E",
        "hair_s": "#B65534",
        "hair_hi": "#F9B08A",
        "ivory": "#F9EEEA",
        "ivory_s": "#CDB4AF",
        "black": "#2C2322",
        "black_s": "#15100F",
        "orange": "#DE6239",
        "orange_s": "#9C3F22",
        "gold": "#EAB98C",
        "gold_s": "#9E6244",
        "boot": "#F5E9E4",
        "boot_s": "#C3AAA4",
        "lace": "#EFE3DB",
        "line": "#2A1512",
    },
    "INKMAP": {
        "line": "#4A231A",
        "#4A2A25": "#6B4034",
        "#6E4A44": "#895D4A",
        "#5A3630": "#7A4E40",
        "#4A1A0E": "#55190A",
        "#1A1011": "#120D0F",
        "#5A3214": "#592405",
        "skin": "#954B3A",
        "face": "#6E3428",
    },
    "INK": 0.80,
    "SKIN_EDGE": (0.60, "#F3A08A", 0.050),
    "CLOTH": {"half": (0.30, 0.62), "contact": 0.85, "deep": (0.85, (0.60, 0.52, 0.55))},
    "KEY_COLOR": "#FFFFFF",
    "SHADE_COLOR": "#FFFFFF",
    "RIM_COLOR": "#FFD29A",
    "SPEC_COLOR": "#FFFFFF",
    "GLOSS_COLOR": "#FFF2E0",
    "SILK_WIDE": "#4C444C",
    "SILK_PEAK": "#918080",
    "SHADE_TINT": (0.6, 0.4, 0.35, 1),
    "DEEP_TINT": (0.52, 0.44, 0.50, 1),
    "TERM_TINT": (0.89, 0.30, 0.20, 1),
    "TRANS_TINT": (1, 0.72, 0.48, 1),
    "SHADE_MULT": (0.62, 0.42, 0.38),
    "DROP_RANGE": (1.05, 0.10),
    "DROP_TINT": (0.86, 0.79, 0.78, 1.0),
    "METAL_BASE": ("#DB9E74", "#91533A"),
    "METAL_SHADE": (0.60, 0.50, 0.50),
    "METAL_TONES": {"half": (0.20, 0.55)},
    "GOLD": [
        (0, "#CD8E60"),
        (0.16, "#6E3B24"),
        (0.40, "#AB6C45"),
        (0.62, "#E3AA7C"),
        (0.76, "#824A2E"),
        (0.82, "#FFF0DC"),
        (0.93, "#FFDCB6"),
    ],

    # 值为（继承层，覆盖字段）；后一层只覆盖明确声明的字段。
    "PROFILES": {
        "WHITE": ((), {
            "near_tint": (0.76, 0.69, 0.67, 1), "base_tint": (0.90, 0.875, 0.85, 1), "peak_tint": (1.0, 1.01, 0.985, 1)
        }),
        "BLACK": ((), {
            "near_tint": (0.74, 0.72, 0.74, 1), "base_tint": (0.95, 0.93, 0.95, 1), "peak_tint": (1.12, 1.09, 1.10, 1)
        }),
        "RICH": ((), {
            "near_tint": (0.82, 0.72, 0.66, 1), "base_tint": (0.95, 0.89, 0.85, 1), "peak_tint": (1.08, 1.16, 1.22, 1)
        }),
        "LINEN": (("WHITE",), {
            "thread": 0.052,
            "pitch": 0.00060,
            "slub": 0.027,
            "slub_w": 0.0012,
            "slub_l": 0.040,
            "mottle": 0.028,
            "mottle_size": 0.065,
            "hue": 0.80,
            "crumple": 0.15,
            "crumple_size": 0.030,
            "relief": 0.36,
            "drop": 0.40,
            "form": 1.0,
            "soft": 0.040,
            "half_width": 0.42,
            "half_mix": 0.80,
            "half_soft": 0.21,
            "deep_scale": 0.25,
            "ambient": 0.60,
            "amb_lum": 0.9,
            "occ": 1.0,
            "fuzz": 0.055,
            "fuzz_pow": 1.5,
            "trans": 0.30,
            "pen": 0.034,
        }),
        "skin": ((), {
            "near_tint": (0.90, 0.735, 0.685, 1),
            "base_tint": (0.965, 0.905, 0.880, 1),
            "peak_tint": (1.0, 1.0, 0.985, 1),
            "half_width": 0.0,
            "mottle": 0.012,
            "mottle_size": 0.022,
            "hue": 0.6,
            "form": 1.0,
            "soft": 0.028,
            "sss": 1.0,
            "term": 0.25,
            "ambient": 0.30,
            "amb_lum": 0.55,
            "occ": 0.75,
            "pen": 0.040,
        }),
    },
    # 服饰由装配模块直接指定染色及丝光；主体、指甲与颈部共享皮肤曲率响应。
    "MATTER": [(("skin", "nail"), "skin")],
    "SILK": [],
    "GLOSS": [],
}

# 与短裙肩线和裙腰配套的运动内层，位置以米计。
ART_BASICS = {
    "top": "#403560", "top_shadow": "#2E2949",
    "bottom": "#453866", "bottom_shadow": "#302646",
    "piping": "#AA9ADA", "piping_shadow": "#766097",
    "line": "#241E34", "line_light": "#302944",
    "cut": {
        "strapless": True, "hem_front": 1.209, "hem_side": 1.149, "hem_back": 1.157,
        "window": 1.218, "neck_front": 1.354, "neck_back": 1.334, "armhole": 1.264,
        "waist": 1.044, "leg_hem": .870,
    },
}

# Woven fabric, hem and metal underpaint for this pattern.
ART_TOP_TEX = {
    "black_hollow": "#0B0808",
    "black_mid": "#2A2325",
    "black_gloss": "#5E555B",
    "weft_base": "#AB4729",
    "weft_top": "#E1744E",
    "weft_glint": "#F7B392",
    "leaf_base": "#9C3A20",
    "leaf_top": "#D05F3C",
    "leaf_glint": "#ED9670",
    "silk_light": "#F9EEEA",
    "silk_shade": "#CDB4AF",
    "lit_thread": "#FFFDFB",
    "lit_edge": "#94746B",
    "deep_thread": "#DCC7C2",
    "deep_edge": "#6A4C46",
    "hem_line": "#EFE3DD",
    "dark_mid": "#2A2426",
    "dark_shadow": "#161213",
    "ink_second": "#231D1F",
    "ink_third": "#1A1516",
    "ink_last": "#0F0B0C",
    "cool_edge": "#6F656C",
    "inner_seam": "#0A0607",
    "shade_second": "#120E0F",
    "shade_third": "#0E0A0B",
    "shade_tail": "#080506",
    "shade_edge": "#373136",
    "shade_deep": "#050304",
    "dark_thread": "#4C4449",
    "paper": "#FFFFFF",
    "lining": "#EDE1DB",
    "cord": "#DCC8C0",
}

# 缝线从沟底、线身到高光的三色，附衣料正反光阶与起伏量程。
ART_STITCH = {
    "SPAN": 0.0045,
    "SEAM": "#DCC8C0",
    "OCC_TINT": (0.80, 1.06, 1.10),
    "BRAID_TINT": (0.9, 0.75, 0.6),
    "GOLD": ("#5E3222", "#C4855A", "#FADCB6"),
    "GOLDW": ("#855440", "#CE9268", "#FADFC4"),
    "SILK": ("#A23F23", "#DA663E", "#F3A380"),
    "SILKD": ("#94351D", "#C45230", "#E98C66"),
    "CREAM": ("#DEA070", "#FFE4CC", "#FFF9F0"),
    "BEAD": ("#8C5438", "#DEA276", "#FFEFDC"),
    "WHITE": ("#B59C95", "#E9DAD4", "#FFFBF7"),
    "IVORY": [
        (0, "#F9EEEA"),
        (0.30, "#EDDAD4"),
        (0.60, "#DCC4BD"),
        (0.90, "#C6ABA4"),
        (1.35, "#A5877F"),
    ],
    "IVORY_S": [
        (0, "#CDB4AF"),
        (0.30, "#C3A8A2"),
        (0.60, "#B49791"),
        (0.90, "#A38580"),
        (1.35, "#84655F"),
    ],
}

# 局部浮雕、釉光与金线反射的线性色偏。
ART_COSTUME_FX = {
    "RELIEF_TINT": (0.88, 1.0, 1.07),
    "THREAD_TINT": (1.05, 0.92, 0.76),
    "GLAZE": "#FFE2C2",
    "ROUGHNESS": 0.36,
    "GLOSS_TINT": (1.0, 0.80, 0.50),
}


# ── 06 · 鞋履与足部贴合 ───────────────────────────────────────────

# 鞋面、鞋底与袜口；嵌入现有画师和收边流程的材质槽。
ART_SHOES = {
    "names": {
        "leg": "sk_leg", "sole": "gem_platform_lower_",
        "vamp": "gem_shoe_vamp_", "pipe": "gem_shoe_toe_pipe_", "thread": "gem_shoe_stitch_toe_",
    },
    # 绑定空间，米。腿部有效起始高度、足胫混合区及踝口下的过渡截面。
    "calf_start": .300,
    "blend": (.094, .154),
    "ankle_z": (.125, .170, .240),
    "ankle_radii": ((.027, .030), (.025, .029), (.024, .027), (.028, .030)),
    # 跟心横坐标、趾偏移、向前渐变起止。
    "axis": (.048, .004, .06, -.12),
    # 起高、跟部增高、前沿、后沿、前掌半宽、跟半宽、收腰。首环同步定义底围。
    "upper_rings": (
        (0., 0., -.161, .068, .052, .042, .0060),
        (.0035, 0., -.1602, .0674, .0516, .0416, .0058),
        (.009, .006, -.1595, .0670, .0512, .0413, .0056),
        (.015, .012, -.1588, .0665, .0507, .0410, .0053),
        (.020, .018, -.1575, .0658, .0501, .0407, .0050),
        (.024, .024, -.1555, .0650, .0492, .0404, .0046),
        (.027, .029, -.1525, .0642, .0478, .0400, .0042),
        (.0285, .032, -.1480, .0632, .0460, .0395, .0037),
        (.0295, .034, -.1420, .0620, .0443, .0390, .0032),
        (.0305, .0355, -.1330, .0608, .0430, .0385, .0027),
        (.0320, .0365, -.1210, .0595, .0422, .0380, .0022),
    ),
    "sole_lift": .0008,
    "edge": (.036, .007, .004),
    "sole_centre": (.050, -.046),
    "sole_uv_half": (.054, .120),
    "upper_uv_half": .053,
    "throat_focus": (.0465, .0175),
    # 开口高度、后跟增高、前中抬量、与实测踝围的径向间隙。
    "rim": (.112, .004, .001, .0065),
    "toe_pipe": (.00170, .00112),
    "toe_thread": (.00265, .00180, .00030, .00072),
    "lines": {"sole": "#23173C", "vamp": "#281C44",
              "pipe": "#3A2545", "thread": "#3B2535"},
    "materials": {
        "upper": {"name": "gem_shoe_upper", "base": "#28225A", "shade": "#120E30",
                      "spec": .32, "spec_col": "#C6BAFF", "spec_size": .72, "rim": .40},
        "welt": {"name": "gem_shoe_platform_pink", "base": "#F1AEE5", "shade": "#A265B4",
                     "spec": .40, "spec_size": .82, "rim": .58},
        "sole": {"name": "gem_shoe_sole", "base": "#584A8E", "shade": "#2D285A", "rim": .30},
        "platform": {"name": "gem_shoe_platform", "base": "#A7A2FF", "shade": "#5C58B5",
                         "spec": .24, "spec_col": "#E3F7FF", "spec_size": .78, "rim": .44},
        "wall_ramp": [(0., "#8D83EA"), (.24, "#A99AF4"), (.42, "#EDB3F0"), (.55, "#FFE5FA"),
                      (.68, "#B9E8FF"), (.82, "#8CD7FA"), (1., "#8C9AF2")],
        "wall_tint": (.58, .50, .78, 1.),
        "piping": {"name": "gem_shoe_gold", "rim": .78},
        "stitch": {"name": "gem_shoe_stitch", "base": "#FFE7BE", "shade": "#C89A70", "spec": .20,
                       "spec_col": "#FFF6E0", "spec_size": .90, "rim": .42, "glow": .06},
    },
}

# 短楦终调：原始足底接地与靛色漆光。
ART_SHOELAST_V8 = {
    # 预整形的脚背顺切权、支承面和足弓。YZ 为绑定空间的绝对量（米）。
    "instep_x": (.024, .014),
    "instep_y": (-.075, -.051, .002, -.024),
    "toe": (-.055, -.159),
    "arch": (-.072, -.021, .016),
    "arch_lift": (.018, .035, .002),
    "toe_lift": (.0032, -.125, -.161, .031, .002),
    "tip": (.0110, .039, .072, .0080),
    # 趾盒和包裹的前掌同步回收；鞋口与足踝不变。
    "centre": .052,
    "front": (-.054, -.169),
    "cap": (-.057, -.115),
    "rise": (.041, .080),
    "span": (-.061, -.122),
    "breadth": (.106, .092, .75),
    "crown": (-.118, .039, .048),
    "dome": (.0046, .0108, .003),
    "roll": (.013, -.060, -.132),
    "turn": (.004, -.105, .028, -.055, -.097),
    "shorten": (.033, .052, .086),
    "rise_lift": (.0034, .017, .036),
    # 外底踏面细台阶、围边下沉量和内收。
    "tread_lip": .00032,
    "bed_drop": (.0005, .0002, .00038),
    "bed_taper": (.93, .07, .985, .00068),
    # 漆光在 rest 坐标内的位置固定，沿同一条圆弧改变两级明暗。
    "highlight": {
        "radius": .028, "gate": (-.081, -.102), "arc": (.008, .0645),
        "width": .0027, "feather": (-.00035, .00055),
        "turn": -.007, "volume": (.042, .078), "face": (-.048, -.088, 0., .72),
    },
    "glint": ("#FFF5FF", "#9BA5FF"),
    "bands": {"Base": ("#413769", "#5B5196"), "Shade": ("#352856", "#50467D")},
    "welt": {"name": "gem_v8_welt_indigo", "base": "#514782", "shade": "#352C56", "spec": .009, "rim": .10},
    "seam": {"name": "gem_v8_welt_stitch", "base": "#73669D", "shade": "#514573", "spec": .012, "rim": .10},
}

# 松糕鞋：厚底上沿与宽趾盒，距地、脚楦和踝饰位移均用绑定态毫米。
ART_LAST_FIT = {
    "shells": ("gem_shoe_vamp_", "gem_platform_lower_", "gem_legwarmer_"),
    "cuff": ("gem_legwarmer_", "gem_ankle_"),
    # 袜筒首圈内翻边：鞋面、环列数、压入高度、内搭宽度。
    "tuck": ("gem_shoe_vamp_", 192, 109., 1.4),
    # 靠鞋口处锁定，到吊饰最低点前完成移位，硬件整组平移。
    "cuff_shift": ((122, 0, 0), (140, .3, -1), (180, 2.1, -12),
                   (238, 4.6, -19), (283, 6, -21), (405, 6, -21)),
    "ankle": (106, 157),
    # 原胫高，抬升，外移，后移，横径比，纵深比。
    "shaft": (
        ( 75, 34,  0, 3.0, .96, .94), (125, 31,  0, 3.3, .98, .96),
        (185, 21,  0, 5.2, 1.0, 1.0), (245,  8,  0, 5.3, 1.0, .98),
        (300,  0,  0, 5.0, 1.0, .95), (345,  0,  0, 3.8, .96, .91),
        (375,  0,  0, 1.8, .94, .89), (402,  0,  0, 0.0, .95, .89),
        (468,  0,  0, 0.0, 1.0, 1.0), (490,  0,  0, 0.0, 1.0, 1.0),
    ),
    # 原足前距，楦心 X/Y、足垫高、宽度比、向前倾量、厚度比。
    "bed": (
        (-50, 48,   62, 46.5, .94, .00, .81), (-33, 48,  50, 46.0, .95, .00, .81),
        (  0, 48,   23, 45.5, .96, .04, .82), ( 32, 49,  -4, 42.5, .94, .07, .83),
        ( 55, 49,  -23, 40.5, .92, .07, .81), ( 80, 50, -43, 40.0, .90, .04, .83),
        (102, 51,  -60, 40.0, .89, .01, .88), (135, 52, -85, 42.0, .88, .00, .93),
        (154, 53, -100, 44.0, .85, .00, .94), (175, 56,-116, 47.0, .81, .00, .95),
    ),
    "toe_sweep": .006,
    # 从趾尖向上穿过鞋面、跟杯、踝口及袜筒的内腔导线。
    "core": ((52, -98, 59), (51, -60, 60), (49, -23, 65), (48, 12, 77),
             (48, 20, 120), (49, 21, 180), (51, 23, 300), (53, 16, 405)),
}
