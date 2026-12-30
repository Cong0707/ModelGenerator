"""Presentation design: star-metal fittings, two-layer trains and a blue-violet grooming program."""
from __future__ import annotations

from common.controls import Params

# 轻巧比例，头冠为绑定缩放锚点；衣饰和鞋楦跟随同一人台。
BODY = Params(
    height=1.665, head_units=8.34019749, head_pivot=1.28, head_ratio=1.008,
    shoulder_width=-.08, shoulder_slope=.055, leg_ratio=.045, chest_posture=.03,
    weight=-.035, waist_cinch=.08, hip_width=-.035, thigh_fullness=.055,
    calf_shape=-.04, arm_softness=.035, pelvis_tilt=.025,
)


ART_RIG = {
    "finish": {
        "soft": ("_gold",), "suffixes": ("_gold",),
        "strokes": (("sk_flounce", 3), ("sk_front", 1.5), ("sk", 2.5)),
    },
}


def design():
    return dict(controls=BODY, label="Gemini", version="V8-R38 / M6", height=BODY.height, pose="display",
                fringe=dict(objects=("gh_fringe", "gh_fringe_fine", "gh_fringe_light"),
                            material="GEMINI_HAIR_", transmission=(.38, .31),
                            arch=.034, lash=.012, angles=(.13, .655), filter=(.97, .94, 1., 1.)),
                hair_prefixes=("gh_waves_", "gh_curls", "gh_face_locks", "gh_buns", "gh_crown", "gh_fringe", "gh_ahoge"),
                outer_prefixes=("gh_earring_",), ear_links=("gh_earring_",),
                head=dict(center=(0.,0.,1.555)),
                acceptance=dict(bones=1159,chains=15,expressions=23,hair_islands=148),
                camera=dict(center=(.026,0.,.89),span=1.976,portrait=(0.,-.035,1.549),detail=.262),
                parts=("双分长发","额发与鬓角","星形饰品","猫耳","星纹织物与燕尾","尾巴","松糕鞋"))


def parameters():
    """只登记角色差量；基础尺寸、表情和着色算法由公共层提供。"""
    return {
        "basics": ART_BASICS,
        "rig": ART_RIG,
        "last_fit": ART_LAST_FIT,
        "toon": ART_TOON,
        "hairlock": ART_HAIRLOCK,
        "hairlook": ART_HAIRLOOK,
        "head": ART_HEAD,
        "head_v8_watertight": ART_HEAD_V8_WATERTIGHT,
        "oralmotion_v8": ART_ORALMOTION_V8,
        "facedraw": ART_FACEDRAW,
        "face": ART_FACE,
        "expressions": ART_EXPRESSIONS,
        "body": ART_BODY,
        "shoulders_v8": ART_SHOULDERS_V8,
        "neck_v8": ART_NECK_V8,
        "form_v8": ART_FORM_V8,
        "legs_v8": ART_LEGS_V8,
        "shoes": ART_SHOES,
        "shoelast_v8": ART_SHOELAST_V8,
        "face_v8": ART_FACE_V8,
    }


def model(p):
    from .parts import gemini_hair
    if p.controls.outfit == "underwear":
        if p.controls.hair:
            p.hair(gemini_hair)
        return
    from common import form_v8, legs_v8, shoelast_v8, shoulders_v8
    from .parts import (crown, falls, footwear, gemini_accessories, gemini_ears, gemini_pose,
                        gemini_ribbon, gemini_skirt, gemini_sleeves, gemini_tail, gemini_top, paint_v6)

    ctx = p.ctx
    cranium = next(o for o in ctx.objs if o.name == "head")
    p.detail(gemini_top)
    p.detail(gemini_ribbon)
    p.hair(gemini_hair)
    p.neck(tuple(ctx.objs))
    p.run(crown.style_roots, tuple(ctx.objs))
    p.detail(gemini_ears)
    p.detail(gemini_accessories)
    p.run(crown.cast_fringe, ctx, cranium, tuple(ctx.objs))
    for part in (gemini_tail, gemini_sleeves, gemini_skirt, footwear):
        p.detail(part)

    rest = tuple(ctx.objs)
    p.shape(shoulders_v8, rest)
    results = p.run(paint_v6.install, ctx, dyes=gemini_skirt.DYE_PLAN)
    errors = [(r["name"], r["error"]) for r in results["entries"] if r["status"] == "error"]
    if errors or not results["painted"]:
        raise RuntimeError(f"织物画师失败：{errors}")
    p.shape(form_v8, rest)
    p.shape(legs_v8, rest)
    p.adjust(shoelast_v8, rest)
    p.run(falls.fit, ctx, cranium, rest, crown.part_crown)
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
    from .parts import stage,gemini_pose
    scene=bpy.context.scene
    if not menu or menu.get("v8_expression_count") != 23:
        raise RuntimeError("三维口眼绑定不完整")
    if pose == "display":
        gemini_pose.present(rig)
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
    guide.write("Gemini · V8 · R38 · ModelGenerator 独立制作\n")
    guide.write(f"当前姿势：{pose}。面朝 −Y；+X 是角色左侧（金眼）。\n")
    guide.write("表情：打开『表情 Expressions』工作区，在同名对象的修改器菜单切换；首项自然微笑复位。\n")
    guide.write("眉与红晕由图集切换；眼、睫毛、口腔和面颊由实际形态驱动。布局使用材质预览和场景灯光。\n")
    guide.write(f"骨架：{len(rig.data.bones)} 骨，{len(rig['chains'])} 条链，无需自动执行脚本。\n")
    guide.write("全部贴图和表情图块由编译器打包。完整操作项目请查看使用指南文本。\n")
    scene["gemini_build_guide"] = guide.name
    scene.eevee.taa_render_samples = 64
    stage.aim(scene, (.026 if pose == "display" else 0., 0., .89), (0, 0), 1.976, (1984, 2688), ortho=True)


# 此套服装相对基础人台的差量。
ART_BODY = {"upper_prefix": "gem_body_"}

# 此套服装相对基础人台的差量。
ART_SHOULDERS_V8 = {
    # 法线明暗过渡与接缝墨线分区；这里只控制着色，不调整人体。
    "finish": {
        "limbs": {
            "arms": ("#FFEEE9", "#F8D1C8", "#FFEBE6"),
            "legs": ("#FFF0E6", "#FAD4C7", "#FFEBE4"),
        },
        "ramp": (-.48, .36), "lighting": (.36, .21, .23),
        "wrist": (-.045, .016),
        "inner_outline": ((1.30, 1.37), (.117, .075), .87),
    },
    "yoke_followers": ("gm_top_halter", "gm_top_lozenge"),
    "gather": {
        "span": (34., 174.), "turn": (36., 63.),
        "contraction": (.94, .23), "shift": (14., 8.5), "tilt": (.862, .22),
        "seat": (3.5, 6.0), "cloth": "gm_gather",
        "mounts": ("gm_upper_pin", "gm_upper_drop"),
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
        "draw": ((1088, 1166), (26.5, 22., 15.5, 11.2, 7.8, 4.7, 2.4, .8, 0.)),
        "top": (1152., 1166.),
        "angular_ease": (0.45, 0.68, 0.926),
        "gap": 4.6,
        "lateral": .22,
    },
}

# 此套服装相对基础人台的差量。
ART_LEGS_V8 = {
    "followers": (
        {
            "side": "R", "prefix": "gem_thigh_",
            "insets": (("gem_thigh_ring_R", 4.1), ("gem_thigh_", 1.8)),
            "rigid": {
                "prefix": "gem_thigh_ring_R_star",
                "seat": "gem_thigh_ring_R", "clearance_mm": .60,
            },
        },
    ),
}


# 此头型的下巴、脸颊、发顶与勾边；骨相和鼻唇基准共用。
ART_HEAD = {
    # 唇周两翼也须后退，避免斜侧外缘仍由旧面颊平面撑住。
    "front": (
        (1.4912, -.0498), (1.492, -.0532), (1.494, -.0556), (1.4985, -.0569423),
        (1.505, -.0567328), (1.512, -.0567625), (1.519, -.0586), (1.526, -.0606),
        (1.534, -.0617776), (1.542, -.0626224), (1.55, -.061), (1.558, -.0584),
        (1.566, -.0566), (1.574, -.056), (1.582, -.057), (1.59, -.0598),
        (1.6, -.0642), (1.611, -.0682), (1.625, -.0706), (1.64, -.0692),
        (1.657, -.0634), (1.673, -.0522), (1.688, -.0342), (1.698, -.0135),
        (1.703, .015),
    ),
    "profile": (
        (1.4912, -.0498), (1.492, -.0532), (1.494, -.0554), (1.4985, -.0566152),
        (1.505, -.0564372), (1.5085, -.0564631), (1.5115, -.0571885), (1.5145, -.0589354),
        (1.5172, -.060208), (1.5198, -.060608), (1.5212, -.061508), (1.5228, -.064408),
        (1.5255, -.065408), (1.5285, -.0658178), (1.5329, -.0687053), (1.5383, -.074873),
        (1.5431, -.0795027), (1.5463, -.0812918), (1.548, -.0805), (1.5513, -.0756),
        (1.5549, -.0713), (1.5583, -.0685), (1.5618, -.0668), (1.5655, -.0656),
        (1.57, -.0649), (1.578, -.0645), (1.587, -.0652), (1.597, -.0673),
        (1.608, -.0695), (1.62, -.0705),
    ),
    "chin_lift": (.01055, 1.572), "jaw_extension_mm": -3.6,
    "crown": (.0095, 1.628, 1.703),
    "neck": {"shade": "#DCA79C"},
    # 将窄带颌峰铺宽，眼下支撑与眶缘分开过渡。
    "cheek_mm": (.85, 1520.5, 15.8),
    "malar": (.00091, .034, .019, 1.542, .016),
    "socket": (.0005, .0061, .032, .014, .018, .0167, .0173),
    # 挂点只控制耳廓摆放；浮雕、耳墙、耳垂及卷缘全部来自公模。
    "ear": {"ink": "#5E2C22", "anchor": (.069, .0215, 1.568), "angles": (33, -8)},
}

# 用更宽、更浅的眶下弧衔接远侧睑缘；不移动颅顶、耳座或发饰。
ART_HEAD_V8_WATERTIGHT = {
    # 鼻下短退，唇峰与颏沟错位；颏底前后切线同向，再顺着下颌收向耳下。
    # 在实际环带上给鼻底和鼻尖各留一站；人中微退，鼻尖以下只跨六圈。
    "meridian_mm": (
        (1501.75, 45.6), (1502.27, 48), (1503.26, 49.804), (1505.18, 51.831),
        (1508.15, 54.473), (1511.5, 56.895), (1515.3, 58.67), (1518.27, 60.02),
        (1521.26, 61.56), (1523.45, 62.83), (1525.22, 63.94), (1526.55, 64.53),
        (1527.96, 64.48), (1529.04, 65.57), (1530.23, 67.19), (1531.64, 68.26),
        (1532.6, 68.49), (1534.6, 68.81), (1537.2, 69.16), (1539.35, 69.64),
        (1540.095, 70.56), (1541.6, 74.08), (1543.14, 77.66), (1543.92, 79.56),
        (1544.34, 79.14), (1545.48, 77.84), (1547.85, 75.34), (1550.7, 72.57),
        (1553.75, 70.04), (1556.7, 68.11), (1559.6, 66.76), (1563, 65.89),
        (1568, 64.85),
    ),
    "jaw_mm": ((-46.45, -42.81, -39.465, -34.916, -30.725, -23.871, -14, -3, 9, 20, 31, 40),
               (1501.75, 1501.82, 1502.4, 1503.85, 1505.54, 1508.66, 1512.51, 1516.26, 1520.12, 1523.74, 1527.34, 1529.6)),
    "alar": (1533.2, 1543.8),
    "philtrum": ((1514.5, 1523.5), (1553.5, 1543.9)),
    "chin_tip": (1.504, .0074, .033), "underside": (1507.75, 1501.35),
    "lips": ((-.00014, 0, 0, .008, .00138), (-.00011, 0, -.00173, .007, .00135)),
    "lower": (.00021, .0034, .0052),
    "recess": (.00364, .77, .00054),
    "upper": (.00172, .00249, .00192), "fold": (.00074, .00572, .00159),
    "temple": ((1.521, 1.575), (1.633, 1.585), .00154),
    "support": (1.529, .025, (1.558, 1.53), .031),
    "orbit": (.00085, .0157, .016),
    "outer_fade": ((1.508, 1.529), (1.569, 1.553)),
}

# 收束鬓发下方的横向鼓腮行程，保留唇心鼓气与面颊前推。
ART_ORALMOTION_V8 = {"puff_motion": (2.25, -3.35, -1.1, -.48)}

# 面部阴影与视角校正：距离以米计，画布范围以毫米计。
ART_FACE = {
    # 固定画布上的鼻尖纵位、笔锋半宽、上折、下收、勾线与淡影。
    "nose_turn": (-27.58, .67, .87, 1.84, "#803C36", "#E78E78"),
    "lean_nose": (-.65, (-33., -30., -25., -21.), (4., 10.)),
    "band_lit": (1.24, 1., .87), "band_dark": (.71, .69, .71), "forehead": (.84, .83, .85),
    "near_tint": (.955, .86, .83, 1), "base_tint": (.985, .955, .94, 1),
    "peak_tint": (1.005, 1.005, 1., 1),
    "through": (0.578, 0.375, 0.268),
}

# 面部画师参数。位置按眼中点的局部毫米记录；眼高是世界坐标米数。
ART_FACEDRAW = {
    "revision": "gemini-v8-orbit-fold",
    "skin": ("#FFE7DE", "#EBBFB9"),
    "placement": (32.60, 1.5715, -4.8, 1.0), "iris": (14.2, 14.6),
    "feature_dy": -5.5, "mouth_y": -38.0,
    "style": {
        "scalp": "#6B46A6",
        "forehead": ("#F3E1DA", "#F8EAE4", "#FFFFFF"),
        "brow": {"socket": "#EDC2AE", "lift": (15.2, .70), "shadow": "#805479",
                 "gradient": ("#A17A99", "#795580", "#694673", "#8D6A96")},
        "cheek_tear": {
            "film": "#A8CAFA", "edge": "#FFFDF9", "trail": "#C1DCFF",
            "shadow": "#91618B", "drop": "#C1D8FE", "light": "#F2FAFF",
        },
        "lid_light": {
            "wash": "#EFA29D", "light": "#FFF1E2", "glint": "#FFFBF3", "undertone": "#BF627D",
        },
        "nose": {
            "base": (.68, 4.82, 4.8, 2.55, "#E78E78", .12, 1.6),
            "facet": ((.19, 3.12), (3.06, 6.92), (.61, 4.56)),
            "shadow": ((-.22, 3.3), (.72, 2.88), (.24, 1.33), (.02, 2.66)),
            "shadow_ink": "#803C36",
            "lights": ((-.04, 4.4, 1.07, .79, "#FFF3EE", .37, .49),),
        },
        "lips": {"wash": "#F59094", "lower": "#F7ABA7", "gloss": "#FFF8EC"},
        "blush": {
            "bridge": "#F58492", "bounce": "#FFF5F0", "hatch": "#DD647E",
            "colors": ("#F98895", "#FB9CA5", "#FDB1B3", "#FFC3BA", "#FFD0C4"),
            "opacity": (.58, .49, .28, .10, 0),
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
            "halo": ("#FFC23A", "#FF9A1E", "#FF7A10"),
        },
    },
}

# 三维眼口静置标定。几何用米，眼睑样条及注明 mm 的序列用毫米。
ART_FACE_V8 = {
    # 闭壳、眼睑和口型共用的测量锚点（米）。
    "eye_half": .01735, "lid_x": .03348, "iris_inset": .00024,
    "orbit": (-.05239, .00332, .296, .018, 64.), "globe_roll": .00045,
    # 内眦收尖，近上庭略抬，保留异瞳的开阔眼裂。
    "lid_stations_mm": (
        (-1, 3.37, 0, .08), (-.96, 2.23, 5.36, 1.5), (-.86, .91, 11.63, 2.96),
        (-.71, .18, 16.53, 4.13), (-.54, -.1, 19.71, 4.91), (-.34, -.16, 21.85, 5.32),
        (-.12, -.09, 23.02, 5.73), (.12, -.02, 23.28, 5.91), (.36, .05, 22.67, 6.26),
        (.54, .08, 20.71, 6.5), (.7, .29, 16.96, 7.26), (.86, .88, 10.78, 8.64),
        (1, 1.76, 0, 9.17),
    ),
    "eye_motion": {
        "seams_mm": {"Blink": (.12, .77, -5.84, -.34, 5.65, -2.89),
                     "SmileBlink": (-2.54, 1.02, 5.05, -.79, 1.59, 3.04)},
        "travel_mm": {"Focus": (.76, .07, -4.45, 3.89), "Heavy": (.71, 0., -6.51, -.58)},
        "gaze_shift": .00447,
    },
    "iris_depth": .00318, "cornea_depth": .00143,
    "canopy": (.68, .35, .272), "shadow_strip": (.445, .555),
    "refraction": .093, "cornea_opacity": .069,
    "limbus_rgb": (255, 250, 245), "limbus_edge": "#FEF9F6",
    "oral_ink": {
        "layers": ("#411C32", "#FFF1DF", "#D17585"),  # 口袋、齿带、舌头
        "seam": ("#994E58", "#873942", "#BE6D70", "#E59790"),  # 嘴角到中心
        "depth": ("#A74960", "#92374F", "#6F253E", "#552036"),
        "tint": (.76, .63, .68, 1.),
    },
    # axis_x：虹膜中心、虹膜横半径、瞳孔相对中心；纵向沿用共同眼轴。
    # L 为角色自身左眼（+X）。同瞳可按侧引用同一个调色方案。
    "iris_by_side": {"L": "gold", "R": "rose"},
    "iris_profiles": {
        "gold": {
            "axis_x": (-.004, .863, -.009),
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
            "axis_x": (.004, .857, .009),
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
    "cornea_tint": (1.0, .98, .96, 1.0),
    "shadow_tint": (.071, .046, .196, 1.),
    "colors": {
        "crease": ("#BA7D86", "#AF737F"),
        "sclera": ("#FFFBF7", "#DECDDF"),
        "eyeline": ("#4A2635", "#421E2F"),
        "lower_lash": ("#8C5A6B", "#75475B"),
        "brush_light": "#D88D87",
        "upper_ink": ("#C77A7B", "#6E2D3B", "#4A2635", "#401C29", "#4B1B27", "#873B4A"),
        "lower_ink": ("#FDDADA", "#C88282", "#BC6974", "#903949", "#842D3D"),
    },
}

# 菜单按插入顺序映射图块。键是姿态 ID，显示名可独立翻译。
ART_EXPRESSIONS = {
    "smile": {"mouth_skew": .31, "blush": .59, "brow_angle": .10, "brow_raise": .09,
              "gaze_x": 0., "highlight_size": 1.38},
}


# Hair envelope in rest space (metres); angles in degrees, +X to the left.
ART_HAIRLOCK = {
    "center_yz_mm": (12, 1594), "side_mm": (97.5, 110), "depth_mm": (107.5, 118.5),
    "rise_mm": 116, "crown_mm": 1668, "release_mm": 1520, "normal_blend_mm": 1400,
    "INK": "#54200F", "long": True,
    # 座位：方位角、仰角、前后角宽、角高、径向偏移（米）。
    "bed": ((96., 34., 15., 10., 9., -.0095),),
    "clearance": {
        "levels_mm": (700, 100), "top_mm": 1080, "front_mm": -20,
        "radii_mm": ((345, 247), (300, 203), (245, 153), (180, 107), (130, 66)),
    },
}

# Painted sRGB stops, linear socket defaults and optical transmission multipliers.
ART_HAIRLOOK = {
    # 亮、暗色阶由暗到明；材质底色默认取各阶半调。
    "LIT": ("#4B4B9C", "#636CC8", "#7682DC", "#8596E9", "#97AAF3", "#B0C5FF", "#D9EEFF"),
    "SHD": ("#31306A", "#494DA3", "#5B65BC", "#6A75CC", "#7D85DB", "#9C95E6", "#BFC4FF"),
    "spec": ("#CDEBFF", "#A9BEFA"), "pass": "#B59BF4",
    "line": ("#2B2452", "#5C55A4"), "TIPS": ("#E6B4EE", "#DEA6E6", "#BC92D8"),
    "gradient": ((1.0, .46, .84), (.48, .18, .62)),
    # 线性 RGB；亮度增益允许超过 1，不能转为八位色卡。
    "sockets": {
        "Shade": (0.6, 0.4, 0.35), "SpecColor": (1, 0.62, 0.32),
        "DeepTint": (0.60, 0.48, 0.52), "TermColor": (0.89, 0.30, 0.20),
        "SpecColor2": (0.90, 0.22, 0.08), "Core": (1, 0.80, 0.58),
        "Pass": (1.0, 0.42, 0.12), "LineColor": (0.144, 0.024, 0.0086),
        "LineLit": (0.27, 0.045, 0.0095), "SpecShade": (0.60, 0.17, 0.08),
        "TipLit": (0.88, 0.33, 0.165), "TipShade": (0.347, 0.135, 0.0865),
        "TipGlow": (0.676, 0.267, 0.147),
    },
    "transmission": {
        "backlight": (1.0, 1.50, 2.50), "depth": (0.80, 0.60, 0.46),
        "glass": (0.92, 0.72, 0.58), "seep": (0.40, 0.21, 0.17),
        "silk_lo": (0.92, 0.76, 0.64), "silk_hi": (1.10, 1.03, 0.94),
        "silk_far": (0.66, 0.42, 0.31), "silk_spec": (1.10, 1.30, 1.42),
        "rim": (1.0, 0.62, 0.34), "bleed_lit": (0.97, 0.72, 0.55),
        "bleed_shd": (0.96, 0.74, 0.66), "ink_lit": (1.30, 1.35, 1.5),
    },
    "anisotropy": {
        "strength": 0.42, "halo": ("#C9E7FF", "#F2D6F3"), "sheen": ("#DCEAFF", "#F2DDF2"),
        "groove": ("#4C4C9E", "#3B3888"), "edge": ("#4A469E", "#3A3688"),
        "dye": ("#DCA9E6", "#B690DA"), "tip": ("#F0D2F4", "#D8B2E8"),
        "depth_lit": "#7C86E4",
    },
}


# 角色色板、分层饰面、命名前缀与精确反射表。色值为 sRGB，倍率为线性值。
ART_TOON = {
    # 通用材质色卡与发片染色独立；色卡按亮、暗、可选高光排列。
    "PAL": {
        "skin": ("#FCE8E2", "#E3AFA3"), "hair": ("#E77C4E", "#B65534", "#F9B08A"),
        "ivory": ("#F9EEEA", "#CDB4AF"), "black": ("#2C2322", "#15100F"),
        "orange": ("#DE6239", "#9C3F22"), "gold": ("#EAB98C", "#9E6244"),
        "boot": ("#F5E9E4", "#C3AAA4"), "lace": "#EFE3DB", "line": "#2A1512",
    },
    "INKMAP": {
        "line": "#4A231A", "#4A2A25": "#6B4034", "#6E4A44": "#895D4A",
        "#5A3630": "#7A4E40", "#4A1A0E": "#55190A", "#1A1011": "#120D0F", "#5A3214": "#592405",
        "skin": "#954B3A", "face": "#6E3428",
    },
    "SKIN_EDGE": "#F3A08A", "cloth_shadow": (.60, .52, .55),
    "RIM_COLOR": "#FFD29A", "GLOSS_COLOR": "#FFF2E0", "silk_dye": ("#4C444C", "#918080"),
    "SHADE_TINT": (.6, .4, .35), "DEEP_TINT": (.52, .44, .50),
    "TERM_TINT": (.89, .30, .20), "TRANS_TINT": (1, .72, .48),
    "SHADE_MULT": (.62, .42, .38), "DROP_TINT": (.86, .79, .78),
    "METAL_BASE": ("#DB9E74", "#91533A"), "METAL_SHADE": (.60, .50, .50),
    "GOLD": [
        (0, "#CD8E60"), (.16, "#6E3B24"), (.40, "#AB6C45"), (.62, "#E3AA7C"),
        (.76, "#824A2E"), (.82, "#FFF0DC"), (.93, "#FFDCB6"),
    ],
    # 近、底、峰三组线性增益。
    "bands": {
        "WHITE": ((.76, .69, .67), (.90, .875, .85), (1., 1.01, .985)),
        "BLACK": ((.74, .72, .74), (.95, .93, .95), (1.12, 1.09, 1.10)),
        "RICH": ((.82, .72, .66), (.95, .89, .85), (1.08, 1.16, 1.22)),
        "skin": ((.90, .735, .685), (.965, .905, .880), (1., 1., .985)),
    },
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
        "waist": 1.016, "leg_hem": .870,
        # 打底收在腰头卷入段下方；后座和内衬根据裤面让量（米）。
        "clearance": (("sk_guard_backplate", "back", .0015), ("gh_tail", "back", .0008)),
    },
}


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
    # 跟心、趾偏移、轴向渐变两端（毫米）。以下轨道：起值，(终环, 0~2 个贝塞尔柄, 终值)。
    "axis_mm": (48, 4, 60, -120),
    "vamp_mm": {
        "rise": (0, (5, 4, 19.5, 24), (10, 30.5, 28.5, 32)),
        "heel_lift": (0, (1, 0), (5, 24), (10, 34, 34.5, 36.5)),
        "front": (-161, (7, -158.65, -160.25, -148), (10, -141.25, -121)),
        "back": (68, (1, 67.4), (10, 66.35, 63.65, 59.5)),
        "toe_radius": (52, (7, 50.9, 50.95, 46), (10, 43.1, 42.2)),
        "heel_radius": (42, (8, 40.9, 40.6, 39), (10, 38)),
        "waist": (6, (10, 5.6, 3.9, 2.2)),
    },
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
    "toe_spring": (.0032, -.125, .031, .002),  # 终点随鞋底前缘
    "tip": (.0110, .039, .072, .0080),
    # 趾盒和包裹的前掌同步回收；鞋口与足踝不变。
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
    "tuck_pct_mm": (7, 1.5, .68),  # 横纵内收百分比、前移毫米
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
    # 终站改用原胫高、原足前距（毫米）；末站以上的压量和移位保持不变。
    "shin_mm": {
        "levels": (75, 125, 185, 245, 300, 345, 375, 402, 468, 490),
        "lift": (34, (300, 36, 6.5, 0)),
        "backward": (3, (245, 1.8, 7.2, 5.3), (375, 5, 5.6, 1.8), (402, 0)),
        "width_pct": (96, (300, 100, 101, 100), (468, 93, 92, 100)),
        "depth_pct": (94, (125, 96), (185, 100), (375, 97, 89), (402, 89), (468, 100)),
    },
    "insole_mm": {
        "forward": (-50, -33, 0, 32, 55, 80, 102, 135, 154, 175),
        "axis_x": (48, (154, 48, 53), (175, 56)),
        "axis_y": (62, (80, 32, -10, -43), (175, -116)),
        "height": (46.5, (0, 45.5), (55, 40.5), (175, 37.5, 47)),
        "height_step": .5,
        "width_pct": (94, (80, 98, 94, 90), (175, 89, 89, 81)),
        "lean_pct": (0, (-33, 0), (55, 3, 8.5, 7), (154, -1, 0)),
        "depth_pct": (81, (32, 83), (102, 78, 88), (175, 95, 95)),
    },
    "toe_sweep": .006,
    # 从趾尖向上穿过鞋面、跟杯、踝口及袜筒的内腔导线。
    "core": ((52, -98, 59), (51, -60, 60), (49, -23, 65), (48, 12, 77),
             (48, 20, 120), (49, 21, 180), (51, 23, 300), (53, 16, 405)),
}
