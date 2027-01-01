"""Amber-eyed portrait, flower and lace ensemble."""
from __future__ import annotations

from common.controls import Params

# 高挑的服装人台：肩背展开、脊柱舒展，腰线和腿长独立调节。
BODY = Params(
    # 收颏后保留原发帽与骨架的初稿倍率：原头身 × 旧裸颅纵径 / 新纵径。
    height=1.723, head_units=9.06326303, head_pivot=.96, head_ratio=.996,
    neck_length=.055, shoulder_width=.06, shoulder_slope=-.035, waist_height=.055,
    leg_ratio=.08, chest_posture=.045, pelvis_tilt=.035, waist_cinch=.10,
    hip_width=.045, glute_fullness=.05, thigh_fullness=.035,
)


ART_RIG = {
    "finish": {
        "dense": ("hair_braid",), "hair_strokes": (("hair_braid", 1.5),),
        "soft": ("_petals", "_gold", "_dome", "orn_loop", "orn_black", "orn_ivory", "orn_silk"),
        "transparent": ("sk_goldware", "top_jewels"), "suffixes": ("_gold",),
        "strokes": (
            ("orn_flower", .8), ("brooch", .8), ("sk_flower", .8), ("orn_loop", .6),
            ("orn_silk", .4), ("orn", 1.2), ("top_jab", .4), ("top_armfrill", .4),
            ("top_cuff", 1.5), ("top_band", 1.5), ("top_collar", 1), ("top", 2.2),
            ("sk_flounce", 3), ("sk_front", 1.5), ("sk", 2.5),
        ),
    },
}


def design():
    return dict(controls=BODY, label="Claude",version="M6",height=BODY.height, pose="standard",
                # 主刘海和背发共网；只有向前且落在眉眼高度的顶点拿到非零透度。
                fringe=dict(objects=("hair_fringe", "hair_back"), material="HAIR",
                            transmission=(.36, .28), arch=.026, lash=.010,
                            angles=(.15, .69), filter=(.99, .72, .60, 1.)),
                outer_prefixes=("orn_",), ear_links=("orn_ear",), head=dict(center=(0.,.006,1.57)),
                acceptance=dict(expressions=23,bones=2096,chains=116),
                camera=dict(center=(0.,0.,.87),span=2.1,portrait=(0.,-.035,1.5715),detail=.277),
                parts=("Claude 长发","花领披肩","双层裙摆","衬装与长靴"))


def parameters():
    """只登记角色差量；基础尺寸、表情和着色算法由公共层提供。"""
    return {
        "border": ART_BORDER,
        "basics": ART_BASICS,
        "rig": ART_RIG,
        "last_fit": ART_LAST_FIT,
        "raise_psd": ART_RAISE_PSD,
        "toon": ART_TOON,
        "stitch": ART_STITCH,
        "top_geo": ART_TOP_GEO,
        "top_tex": ART_TOP_TEX,
        "hairlock": ART_HAIRLOCK,
        "hairlook": ART_HAIRLOOK,
        "head": ART_HEAD,
        "head_v8_watertight": ART_HEAD_V8_WATERTIGHT,
        "facedraw": ART_FACEDRAW,
        "face": ART_FACE,
        "expressions": ART_EXPRESSIONS,
        "oralmotion_v8": ART_ORALMOTION_V8,
        "face_v8": ART_FACE_V8,
        "hairskin": ART_HAIRSKIN,
    }


def prepare(scene):
    bg=next(n for n in scene.world.node_tree.nodes if n.type=="BACKGROUND")
    bg.inputs[0].default_value=(0.,0.,0.,1.)
    bg.inputs[1].default_value=1.


def model(p):
    # The textile shader allocates its materials on import. Preserve the authoring order.
    from .parts import hair
    if p.controls.hair or p.controls.outfit == "full":
        p.hair(hair)
    if p.controls.outfit == "underwear":
        return
    from .parts import top
    p.detail(top)
    from .parts import skirt
    p.detail(skirt)


def present(p,rig,menu,pose):
    import math
    import bpy
    from common import host,toon
    if pose=="display":
        for name,angle in (("head",-3.),("neck",-1.)):
            joint=rig.pose.bones[name]
            joint.rotation_mode="XYZ"
            joint.rotation_euler.y=math.radians(angle)
    host.stage(design(),lights=False)
    toon.pixel(bpy.context.scene)


# 抬臂形变档案与标定的驱动通道；不匹配的衣装不安装校正键。
ART_RAISE_PSD = {"enabled": True}


# 此头型的下巴、脸颊、发顶与勾边；骨相和鼻唇基准共用。
ART_HEAD = {
    # 唇周两翼也须后退，避免斜侧外缘仍由旧面颊平面撑住。
    "cheek_plane_mm": (56.9481, 56.8595, 57.0662, 58.96, 60.96, 62.0598, 62.7002),
    # 仅指定颏端至上唇的深度；鼻面由公模续接。
    "chin_lip_depths_mm": (56.6236, 56.6235, 56.7868, 57.6197, 59.4419, 60.7372,
                           61.1372, 62.0372, 64.9372, 65.9372, 66.346, 69.1548),
    "crown": (.0095, 1.628, 1.703),
    "chin_lift": (.0102, 1.572), "jaw_extension_mm": -3.22,
    "cheek_mm": (.96, 1516.8, 12.6),
    "inline": ((.0085, .0055), (1.5405, 1.5425), (1.5496, 1.5474), -.05),
    "outline": .00175,
    "neck": {"shade": "#DCA79C", "to_head": (1.472, 1.512)},
    "ear": {"ink": "#5E2C22", "anchor": (.069, .0215, 1.568), "angles": (33, -8)},
}

ART_HEAD_V8_WATERTIGHT = {
    "recess": (.00347, .77, .00055), "fold": (.00069, .00567, .00168),
    "upper": (.00165, .00255, .00186),
    # 角色的颏沟与唇弓（站高、前深），止于人中。
    "chin_lip_mm": (
        (1501.4, 46.53), (1501.91, 48.88), (1502.96, 50.73), (1504.7, 52.583),
        (1508, 55.113), (1511.8, 57.707), (1515.6, 59.49), (1518.65, 60.94),
        (1521.1, 62.09), (1523.25, 63.25), (1524.84, 64.31), (1525.85, 64.62),
        (1526.99, 64.51), (1528.12, 65.61), (1529.7, 67.33), (1531.3, 68.1),
        (1532.2, 68.28), (1534.8, 68.69),
    ),
    "jaw_mm": ((-47.47, -43.72, -40.61, -36.69, -31.563, -24.78, -17, -9, 1, 12, 25, 40),
               (1501.39, 1501.45, 1501.94, 1503.06, 1505.27, 1508.28, 1511.42, 1514.46, 1517.7, 1521.33, 1525.82, 1529.1)),
    "philtrum": ((1514.5, 1523.5), (1553.5, 1543.9)),
    "chin_tip": (1.5037, .0075, .022), "underside": (1507.4, 1501),
    "lips": ((-.00014, 0, 0, .008, .00138), (-.00011, 0, -.00173, .007, .00135)),
}

# 面部阴影与视角校正：距离以米计，画布范围以毫米计。
ART_FACE = {
    "band_lit": (1.24, 1., .87), "band_dark": (.71, .69, .71), "forehead": (.84, .83, .85),
    "near_tint": (.955, .86, .83, 1), "base_tint": (.985, .955, .94, 1),
    "peak_tint": (1.005, 1.005, 1., 1),
    "through": (0.578, 0.375, 0.268),
    # 口部上沿相对嘴中心；睫毛上沿按画布坐标，单位毫米。
    "mouth_fade_mm": (7.8, 12.8),
    "lash_fade_mm": (10., 15.),
}

# 面部画师参数。位置按眼中点的局部毫米记录；眼高是世界坐标米数。
ART_FACEDRAW = {
    "revision": "amber-portrait-arc-fold",
    "skin": ("#FCECE4", "#E0BEB4"),
    # 眼横距、基准高度、眼局部偏移、比例；虹膜半轴；鼻唇颊整体偏移和口线高度。
    "placement": (33.92, 1.5715, -3.65, 1.05), "iris": (10.4, 10.4),
    "feature_dy": 0.0, "mouth_y": -44.55,
    "style": {
        "scalp": "#AA5634",
        "forehead": [(0, "#EFDCD3", 0.80), (0.45, "#F5E6DE", 0.55), (1, "#FFFFFF", 0)],
        "cheek_tear": {
            "film": "#E9F1F8", "edge": "#A9BBD0", "trail": "#E9F1F8",
            "shadow": "#8E767C", "drop": "#EFF5FA", "light": "#FFFFFF",
        },
        "brow": {
            "socket": "#EDC2AE",
            "arch": [(-25.0, 21.5), (-17.5, 22.4), (-11.0, 23.1), (-4.0, 23.7), (3.5, 23.9), (11.5, 23.4), (22.4, 21.5)],
            "pressed": [(-24.0, 9.3), (-17.0, 9.6), (-11.0, 10.0), (-4.0, 11.6), (3.5, 14.1), (11.5, 16.3), (21.0, 16.8)],
            "lift": (0., 0.), "marks": "#C48E7B",
            "widths": [(0, 0), (0.08, 1.15), (0.22, 1.95), (0.48, 1.90), (0.71, 1.66), (0.88, 1.0), (1, 0)],
            "shadow": (1.45, "#C98A6C", 0.26, 0.5), "stroke": ("#8A432A", "#CF7B55", "#6B2D1B"),
        },
        "nose": {"base": "#DE9678", "shadow_ink": "#743424", "lights": ("#FFF3EE",)},
        "lips": {"wash": "#E2A48F", "chin": "#E2AC96", "dimples": "#C98370"},
        "blush": {
            "centre": (37.5, -18.0), "radius": 30., "aspect": .54, "power": .5,
            "bounds": (36., 22.),
            "stops": [(0, "#F2AE8A", 0.50), (0.40, "#F3B290", 0.42), (0.72, "#F5BEA0", 0.17), (1, "#F7C6AE", 0)],
            "hatch": (0.55, 0.45, 0.75, "#DE8468", 0.42, 0.),
            "hatching": (4, 4.),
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

# 同一三维眼口。长度为米；标 mm 的站位与笔触以毫米记录，角膜与瞳纹自用单位圆。
ART_FACE_V8 = {
    "lid_x": .03317, "eye_half": .01815, "iris_inset": .00076,
    # 中央视轴的切平面与鼻、颞两侧曲率；虹膜内凹、角膜外凸。
    "orbit": (-.04984, .00344, .309, .017, (10., 91.)), "globe_roll": .00032,
    "iris_depth": .00280, "cornea_depth": .00116,
    "canopy": (.64, .32, .253), "shadow_strip": (.471, .529),
    "refraction": .089, "cornea_opacity": .060,
    # 鼻侧 -1 到颞侧 1：中线高度、开度、上睫笔宽。内外眦都收为一点。
    "lid_stations_mm": (
        (-1, .59, 0, .08), (-.955, .44, 1.42, .84), (-.86, .19, 3.74, 1.94),
        (-.71, -.185, 6.89, 3.03), (-.54, -.55, 9.95, 3.8), (-.34, -.775, 12.45, 4.27),
        (-.12, -.885, 13.76, 4.6), (.08, -.91, 14.04, 4.79), (.34, -.68, 13.51, 4.98),
        (.59, -.18, 11.96, 5.11), (.78, .57, 9.08, 5.16), (.88, 1.43, 6.19, 5.23),
        (.96, 2.48, 2.68, 5.26), (1, 3.25, 0, 5.32),
    ),
    "lashes": {
        "upper_overlap": (.00008, .00016), "wing": (.00825, .00182, .00098),
        "feather": (.00533, .00361, .000025), "lower_width": (.00009, .00030, .00056),
        "hook_x_mm": (5.91, 9.96),  # 外翼起点与折返跨度
        "hook_mm": ((0., 3.68, .04), (.2, 2.67, 1.41), (.35, 2.40, 1.93),
                    (.49, 1.43, 3.56), (.59, 1., 4.66), (.67, -.38, 3.02),
                    (.86, -2.80, .96), (1., -4.09, .05)),
        "crease_span": (-.91, .855), "crease_half": .00023,
        "crease_arc_mm": ((-.91, 6.62), (-.71, 5.38), (-.34, 3.71), (.08, 2.86), (.59, 2.27), (.855, 2.1)),
        "tuft_normal": None, "tuft_curve": (.12, .25, .00004, .00008),
        # 根站、梢横移、梢抬高、宽、前伸、根占带高、合眼时的梢向量。超过 1 的根落在翼缘。
        "upper_tufts_mm": (
            (.463, 6.49, 2.30, 2.20, 2.36, .898, (6.63, -9.46)),
            (.974, 7.56, -.32, 1.22, 1.67, .818, (7.31, -.94)),
            (.005, -.38, .13, .22, 1.60, .914, (2.08, -5.72)),
            (-.558, -6.48, -2.31, 1.72, 1.44, .718, (-5.93, .82)),
            (-.346, -6.51, -1.24, 1.42, 2.58, .773, (-5.99, .81)),
            (-.765, -4.31, -3.08, 1.34, 2.21, .535, (-4.52, 3.13)),
            (.326, .38, .15, .23, 1.96, .628, (3.33, -7.48)),
            (.754, .37, .15, .24, 1.48, .557, (5.15, -7.56)),
            # 五层前梳，在上睫带内逐层分根，侧面轮廓由真实离面量决定。
            (.24, -8.20, .04, .85, 7.20, .885, (-8.2, -.35)),
            (.24, -11.2, -.48, 1.60, 9.95, .760, (-11.2, -2.95)),
            (.232, -10.25, -.42, 1.11, 7.65, .596, (-9.1, -2.82)),
            (.24, -16.1, -2.36, 1.48, 10.77, .344, (-15.78, -7.87)),
            (.24, -15.2, -1.75, 1.25, 10.50, .155, (-15.2, -9.65)),
        ),
        # 交叠睫梳按根到梢分层，单位毫米：前置量、延伸量、根部带厚。
        "fan_planes_mm": {
            1: (2.86, 0.4, 0.28),
            8: (2.84, 0.45, 0.26),
            9: (6.85, 4.1, 0.27),
            10: (6.12, 5.6, 0.29),
            11: (5.39, 5.13, 0.27),
            12: (4.66, 8.05, 0.31),
            13: (3.93, 7.6, 0.28),
            14: (3.05, 3.66, 0.26),
            15: (2.94, 2.89, 0.26),
            16: (2.94, 1.45, 0.26),
            17: (2.91, 0.39, 0.25),
            19: (3.88, 3.7, 0.27),
        },
        "comb_mm": {
            "roots": (.37, .542, .674, .796), "tips": (.33, .512, .659, .758, .805),
            "lengths": (5., 4.57, 6.8, 6.2, 7., 5.65, 4.48), "height": .45, "rise": 2.32, "width": 1.48,
        },
        "lower_tufts_mm": ((.69, 1.63, 1., .36), (.5, 1.31, 1.47, .44), (.31, .89, 1.73, .46),
                           (.115, .32, 1.63, .42), (-.13, -.26, 1.31, .34)),
    },
    "eye_motion": {
        "limits": {"wide": .90, "down": .45, "squint": .55},
        "seams_mm": {"Blink": (-7.41, -1.01, -3.16, .51, 2.37, -.82),
                     "SmileBlink": (-4.12, .89, 3.65, -.48, 1.92, 1.47)},
        "travel_mm": {"Wide": (-3.38, -.57, 3.45, -.25), "SmileLift": (2.55, .36, -.91, .10),
                      "Focus": (.40, .16, -2.42, 1.40), "Heavy": (-.65, -.28, -3.54, -.45),
                      "Downcast": (-.38, 0., -1.36, -.48)},
        "gaze_shift": .00442, "downcast_drop": .00116, "closed_band_scale": .82,
        "closed_crease": (.00683, .31e-3), "eyeline_drop": .00015, "return_drop": .00066,
    },
    "oral_ink": {
        "layers": ("#6E2624", "#FDF6F2", "#DE8576"),
        "seam": ("#E2A48F", "#6B3026", "#4A2018", "#3E1812"),
        "depth": ("#F0A898", "#DE8576", "#94403A", "#6E2624"), "tint": (.83, .64, .56, 1.),
    },
    "limbus_rgb": (247, 243, 242), "limbus_edge": "#F7F3F2",
    "iris_stops": (-.885, -.52, -.20, -.12, -.06, 0., .155, .467, .80, 1.115),
    "iris_by_side": {"L": "amber", "R": "amber"},
    "iris_profiles": {
        "amber": {
            "centre": (0., 0.), "radii": (.968, 1.), "horizon": (.115, .40, 0.),
            "pupil_centre": (0., .03), "pupil_radii": (.226, .34),
            "washes": ((60,44,50), (76,59,64), (95,76,78), (115,86,79), (135,95,76),
                       (185,119,75), (199,135,88), (210,149,104), (223,169,124), (235,190,146)),
            "heart": (210,149,104), "pool": (240,182,132),
            "inner_rim": (74,51,54), "outer_rim": (51,35,42),
            "pupil": (90,54,34), "core": (67,43,36),
            "pupil_grade": ((0., (43,29,33)), (.30, (67,43,36)), (.62, (116,73,46)), (1., (143,88,56))),
            "fibres": (64, 11, ("#DDA272", "#FFEBCB"), ("#99603A", "#C58A5C")),
            "caustic": (.92, .2967, (.36, .43, .36), "#FFE8C0", "#CF9A6C"),
            "glint_origin": (.010, -.282),
        },
    },
    "catchlights": (
        ("oval", (-.37, -.41), .125, .10, "#93ABCB", .40, .050),
        ("oval", (.37, -.41), .125, .10, "#93ABCB", .40, .050),
        ("oval", (0., .69), .33, .24, "#FFE2B8", .42, .075),
        ("oval", (.03, .05), .149, .204, "#A9713F", .18, .045),
        ("oval", (.105, 0.), .104, .122, "#FBD9A0", .08, .034),
        ("oval", (.281, -.005), .075, .085, "#FFE4B2", .20, .030),
        ("oval", None, .153, .153, "#FFE9CF", .26, .043),
        ("oval", None, .098, .100, "#FFFEFB", .98, .005),
        ("oval", (.88, .298), .135, .045, "#FFFFFF", .97, .006),
        ("oval", (-.88, .298), .108, .048, "#FFFFFF", .97, .006),
    ),
    "cornea_tint": (1., .965, .905, 1.), "shadow_tint": (.096, .050, .053, 1.),
    "colors": {
        "crease": ("#A8604A", "#7A3B2A"), "sclera": ("#F7F3F2", "#EDE8EA"),
        "eyeline": ("#241418", "#140A0B"), "lower_lash": ("#74403A", "#6E3A30"),
        "brush_light": "#8E7268",
        "upper_stops": [(0., "#B4613F"), (.07, "#8C442C"), (.17, "#51261C"), (.30, "#271614"),
                        (.46, "#1B1012"), (.70, "#1D1113"), (.84, "#2E1815"), (.94, "#4C241A"), (1., "#5E2E20")],
        "lower_ink": ("#DDA08A", "#74403A", "#6E3A30", "#482820", "#231413"),
    },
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
    "LIT": ("#7F3421", "#BC5A38", "#D96E45", "#E77C4E", "#EC8656", "#F3966A", "#F9AE86"),
    "SHD": ("#5C271A", "#7D3722", "#8E4129", "#A2492C", "#B45434", "#BB5D3C", "#C56946", "#D07C5B"),
    "MAT_SHADE": "#B65534",
    "spec": ("#F9AE82", "#CF7750"), "pass": "#FF7A3A",
    "line": ("#6E2816", "#96452A"), "TIPS": ("#EA9571", "#D98E70", "#9C6454"),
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
}

# Scalp strip map in angular coordinates. Width and depth offsets are in metres unless marked.
ART_HAIRSKIN = {
    # The first bag owns the assembled surface.
    "bags": ("back", "fringe", "tight"),
    "min_radius": .075, "mask_radius": .110, "mask_halfwidth": .008, "mask_elevation": 52.,
    "arc_radius": .112, "held_z": 1.590,
    "fixed_z": (1.7, 1.5), "fixed_rim": 1.6,
    "parting": {
        "depth": .0034, "fade_y": (.080, .045),
        "whorl_depth": .0010, "whorl_y": -.047, "whorl_width": .010,
        "rounding": .0016, "width": .0065, "fade_angle": (30., 48.),
    },
    # 角度母弧（度）。标量是手绘锚点；(步数, 初速度[, 每步增速[, 分度]]) 从上一点续画。
    # 字符串接入公共段；(母弧名, 初偏, 速差, 加速差) 在母弧上叠加侧向张角。
    "arcs": {
        "nape": (-20, -42, -60),
        "brow": (57, 53.5, 46, (4, -8, -1)),
        "fan": (1.6, 4.8, 7.8, 9.6, 10.2),
    },
    # 从后中缝绕头一周。组：方位方向、发带过渡长 (mm)、各带的左界；组间也连续。
    # 带：发束、界名、沟深 (mm)、脱离仰角、方位轨、仰角轨。分叉界末端另按左、右续画。
    "closing_seam": "R1|L1",
    "ring": (
        (1, 135, (
            ("hair_bL1", "L1|R1", 2.0, -20, (180, (6, -1, .2, .5)), (62, 40, (5, -20))),
            ("hair_bL2", "L2|L1", .5, -20, (180, 175.5, 171, 168.5, (4, -1, .2, .5)),
             (67, 54, 38, 20, 0, "nape")),
            ("hair_bL3", "L3|L2", 1.7, -20, (180, 172, 163, 157, (5, -2.4, .6, .5)),
             (75, 70, 59, 43, 25, 0, "nape")),
            ("hair_bL5", "L5|L3", .8, -20, (180, 163, 152, 146, 143.5, 143.5, 144, 143, 141.5, 141),
             (84, 80, 72, 61, 45, 20, 0, "nape")),
            ("hair_bL6", "L6|L5", 1.6, -14, (0, 70, 96, 110, 118, 122.5, (4, 2.5), 134),
             (87, 85, 76, 66, 55, 42, 25, 5, -14, -42, -60)),
        )),
        (1, 0, (
            (None, "tT0|L6", .8, None, (0, 30, 54, 72, 85, 94, 100, 103.5),
             (74, 72, 68.5, 62.5, 54.5, 45, 36, 28)),
        )),
        (1, 35, (
            ("L1c", "L1c|tT0", 2.2, None, (0, 22, 42, 55, 62.5), (67, 65, 59.5, 52.5, 45)),
            ("L1a", "L1a|L1c", 1.9, 22, (0, 10, 22, 33, 40.5, 46, 49.5, 52, 54, 51),
             (62.5, 61.5, 58, 51, 43, 33, 22, 8, 0, -12)),
            ("L2", "Lf|L1a", .9, 21, (0, 7, 15, 24, 31, 34.8, 37, 40, 44),
             (59.5, 57, 53, 46.5, 37, 27, 15, 3, -6)),
        )),
        (1, 22, (
            ("A2", "M|Lf", 2.2, None, (0, 3, 8, 12.3, 15, 16.8), (57.5, 54, 47, 39, 30, 21.5)),
            ("C1", "A2|C1", 1.1, 17, (0, ("fan", .6, .6, -.2), 11.8, 10.5), ("brow", -4)),
        )),
        (1, 26, (
            ("C2", "C1|C2", .4, 13, (0, "fan", 9.8, 7), ("brow", -6)),
        )),
        (-1, 22, (
            ("B2", "C2|B2", 1.2, 15, (0, ("fan", 0, -.2, 0), 6.5, 3), ("brow", -4)),
            ("B1", "B2|B1", .4, 12, (0, 2, 5.8, 9.4, 11.5, 12.4, 11.6, 9), ("brow", -6)),
            ("A1", "B1|A1", .7, 14, (0, 2.4, 7, 11.2, 13.6, 14.6, 14.4, 13), ("brow", -4)),
        )),
        (-1, 35, (
            ("R2", "Rf|M", 2.2, None, (0, 3, 9, 14, 17.3, 19.4, 20.6), (57.5, 54, (5, -7))),
            ("R1a", "R1a|Rf", 1.1, 20, (0, 6, 15, 23.5, 28.5, 32, 37, 41, 47),
             (59.5, 55, 47.5, 39.5, 30, 18, 7, -2, -14)),
        )),
        (-1, 40, (
            ("R1c", "R1c|R1a", 2.0, 21, (0, 9, 20, 31.5, 39, 43, 47, 50, 51),
             (62.5, 59.5, 53.5, 45, 35, 25, (3, -15))),
            ("W11", "W11|R1c", .7, 20, (0, 18, 36, 48, 55, 59, 63, 66, 67),
             (66, 63, 55, 44, 32, 21, 8, -5, -20)),
            ("W9", "W9|W11", 1.8, 16, (0, 24, 44, 57, (5, 7.7, -1.3, 1)),
             (70, 66.5, 57, 45, 32, 19, 7, -3, -14)),
        )),
        (-1, 45, (
            ("W8", "W8|W9", .6, 12, (0, 32, 54, 67, 76, 81, 85, 88, 92),
             (74, 70, 60, 48, 34, 21, 8, -2, -12)),
        )),
        (-1, 135, (
            ("hair_bR6", "R6|W8", 1.8, 4, (0, 42, 66, 80, 89, 94, (3, 4), 109, 116),
             (79, 74, 64, 52, 37, (3, -14), -18, -34, -60)),
            ("hair_bR5", "R5|R6", .8, -14, (180, 108, 118, 121, 121.5, 122.5, 124.5, 127, 131, 137),
             (87, 83, 71, 58, 40, 15, -8, -25, -42, -60)),
            ("hair_bR3", "R3|R5", 1.7, -20, (180, 153, 141, 136, 134.5, 134, 134.5, 135.5, 138),
             (80, 76, 67, 52, 30, 5, "nape")),
            ("hair_bR2", "R2|R3", .8, -20, (180, 170, 160, 155, 153.5, (3, .5)),
             (72, 66, 50, 30, 5, "nape")),
            ("hair_bR1", "R1|R2", 1.7, -20, (180, 174, 169, 167, 166.5, 164.5, 164),
             (65.5, 52, 35, 10, "nape")),
        )),
    ),
    # 分岔后的左、右延长段仍是独立方向；仰角终点不一定等于发束离开头皮的高度。
    "forks": {
        "tT0|L6": (([(103.5, 15), (105, 0), (108, -20), (112, -42), (117, -60)], -6),
                   ([(106, 21)], 22)),
        "L1c|tT0": (([(71, 42), (83, 37), (95, 30), (103, 22)], 23),
                    ([(67, 37), (70, 27), (71, 15), (70, 0), (66, -14)], 24)),
        "M|Lf": (([(21, 15.5), (30, 6), (40, -4), (45, -10)], 20.5),
                 ([(16.8, 13), (15.6, 6), (13, -8)], 20.5)),
        "Rf|M": (([(-20.2, 12), (-19, 6), (-15, -10)], 18.5),
                 ([(-24, 13.5), (-30, 5), (-37, -5), (-46, -16)], 18.5)),
    },
    # 以左界为键；横向偏移（始、峰、末或仅始末）、展宽、高度 (mm)、可选峰位。
    "crest_at": .6,
    "crests": {
        "L2|L1": (((.2, -.35, -.1), .7, 1.),),
        "L5|L3": (((-.2, .3, .35), .6, .9),),
        "L6|L5": (((.3, -.3, -.4), .6, .8, .5),),
        "tT0|L6": (((.4, .35, .4), .5, .9), ((-.3, -.35), .5, .6)),
        "L1c|tT0": (((.1, -.3, -.3), .6, .9),),
        "Lf|L1a": (((0, .35, .4), .6, .7),),
        "C1|C2": (((0, -.35, -.35), .7, .8), ((0, .5, .55), .45, .5)),
        "R6|W8": (((-.3, .25, .3), .6, .9, .5),),
        "R3|R5": (((.3, -.25, -.3), .6, .9),),
    },
    # Replaced, recessed and fine locks, followed by smoothing passes.
    "GONE": ("tT0", "L1e", "S", "T1", "tT1", "HL0", "HL1", "HL2", "HR0", "HR1", "HR2", "FR", "FL"),
    "UNDER": (
        "R1d",
        "L1d",
        "W6",
        "W10",
        "W1",
        "W2",
        "W3",
        "W4",
        "W5",
        "W7",
        "W12",
        "W13",
        "RT",
        "R1b",
        "L1b",
        "TL1",
        "TL2",
        "TL3",
        "TR1",
        "TR2",
        "TR3",
    ),
    "FINE": ("W0", "W3", "W4", "W5", "W7", "W12", "W13", "RT"),
    "CALM": {
        "A2": 12,
        "C1": 24,
        "C2": 24,
        "B2": 12,
        "B1": 8,
        "A1": 8,
        "L2": 8,
        "R2": 8,
        "R1a": 10,
        "R1c": 14,
        "W11": 14,
        "W9": 14,
        "W8": 10,
    },
    "tucks": {
        "C2": {"min_z": 1.5738, "offset_y": .0004, "offset_z": (1.586, 1.575),
               "taper_z": (1.5735, 1.5885), "taper_floor": .02, "taper_power": .8},
    },
    "recesses": {
        "L1d": {"offset_y": -.0035, "fade_z": (1.595, 1.632), "fade_y": (-.030, -.014)},
    },
    "fine_caps": {"W0": 14.},
}


# 静息姿态使用平静口缝；表情图块、闭合键与齿舌仍用同一实体菜单。
# 保留平静首项。额外直接拉满鼓腮键时也给近颊后卷留出净空；不缩减唇心收束。
ART_ORALMOTION_V8 = {"puff_motion": (3.38, -3.92, -1.1, -.51)}

ART_EXPRESSIONS = {"rest": "平静", "default_smile": False,
                   "neutral_seam_mm": {"rise": -1.4, "quartic": -.09}}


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
    # 先继承，再覆盖；纹理强度后可附周期（毫米），竹节纹附宽和长。
    "PROFILES": {
        "metal": ((), {"grain": (.05, .8), "mottle": (.07, 12), "hue": 1., "occ": .9, "ambient": (.7, .5)}),
        "lining": (("LINEN",), {"fuzz": .02, "trans": .35, "crumple": 0., "form": .5}),
        "lace": (("LINEN",), {"thread": .045, "slub": .020, "crumple": (.07, 16), "trans": .45, "half_soft": .12}),
        "heavy": (("LINEN",), {"thread": (.070, .90), "fuzz": (.06, 1.1), "half_soft": .22}),
        "dark": (("LINEN", "BLACK"), {
            "thread": .14, "slub": .07, "mottle": .07, "fuzz": .018, "trans": 0., "crumple": .10, "ambient": .8,
        }),
        "satin": (("BLACK",), {
            "mottle": .04, "form": .6, "soft": .10, "ambient": (.8, .8), "occ": .9, "pen": .030,
        }),
        "bright": (("LINEN", "RICH"), {
            "thread": (.030, .50), "slub": (.030, 1.1, 50), "mottle": (.040, 60), "hue": 1.,
            "crumple": (.12, 28), "soft": .09, "fuzz": .02, "trans": .35, "ambient": .7,
        }),
        "calf": (("LINEN",), {
            "thread": 0., "slub": 0., "grain": (.030, 1.3), "mottle": (.040, 26), "hue": 1.,
            "crumple": (.07, 18), "half_soft": .12, "soft": .06, "fuzz": 0., "trans": 0.,
            "spec": (.10, "#FFF3E4"), "drop": .35,
        }),
        "sole": (("RICH",), {
            "grain": (.06, 1.6), "mottle": (.07, 20), "hue": 1., "form": .6,
            "ambient": (.6, .8), "occ": 1., "pen": .025, "spec": 0.,
        }),
        "petal": ((), {"mottle": (.05, 10), "hue": .8, "occ": .7, "ambient": (.6, .5)}),
        "cord": (("RICH",), {"mottle": (.05, 12), "occ": .8, "ambient": (.7, .6), "form": .6}),
    },
    "MATTER": [
        (("top_ivory_in", "sk_ivory_in", "sk_lining", "sk_black_in", "top_black_in"), "lining"),
        (("top_flute", "top_frill", "sk_flounce"), "lace"),
        (("top_capelet", "top_yoke"), "heavy"),
        (("top_blouse", "top_bib", "top_puff", "top_lower", "top_band", "top_ivory",
          "sk_front", "sk_over", "sk_under", "orn_ivory"), "LINEN"),
        (("sk_black", "top_corset", "top_peplum", "top_cravat", "top_black", "sk_tail"), "dark"),
        (("orn_ribbon", "sk_satin"), "satin"),
        (("sk_orange", "sk_otail", "sk_sash", "sk_cloth_or", "sk_orn_cloth", "top_orange"), "bright"),
        (("sk_boot", "sk_heel"), "calf"),
        (("sk_sole",), "sole"),
        (("skin", "nail"), "skin"),
        (("top_gold", "sk_gold", "sk_piping", "orn_gold"), "metal"),
        (("flower_petal",), "petal"),
        (("sk_silk", "orn_silk", "orn_tassel", "top_cord", "sk_lace"), "cord"),
    ],
    "SILK": [
        (("sk_front", "sk_over", "sk_under", "top_capelet", "top_puff", "top_lower",
          "top_yoke", "top_bib", "sk_flounce"), {
            "lobes": (.045, .050), "shade": .5, "thread": .5, "band": .05,
        }),
        (("sk_boot", "sk_heel"), {
            "lobes": (.12, .20), "shade": .45, "thread": 0., "wave": .05, "band": .12,
            "a_wide": (.50, .50), "a_narrow": (.20, .24), "edge": (.10, .95),
        }),
        (("sk_sash", "sk_cloth_or", "sk_orn_cloth", "top_orange"), {
            "dye": ("#EA7E50", "#F5A47C"), "lobes": (.52, .36), "keep": "rich",
        }),
        (("sk_orange", "sk_otail", "sk_lining"), {
            "dye": ("#E97C4E", "#F4A27A"), "lobes": (.44, .38), "keep": "rich",
        }),
        (("sk_black", "top_corset", "top_peplum", "top_cravat", "sk_tail"), {
            "dye": ("#494042", "#9C8E8B"), "lobes": (.27, .33),
            "shade": .40, "thread": .22, "wave": .10, "band": .42, "keep": "pale",
            "a_wide": (.60, .36), "a_narrow": (.30, .15), "flat": .35, "edge": (.16, .90),
        }),
    ],
    "GLOSS": [
        (("sk_boot", "sk_heel"), .17, .30, "#FFF1E2"),
        (("sk_sole",), .12, .34, "#FFD9B8"),
        (("flower_petal",), .075, .20, "#FFE9CF"),
        (("flower_dome",), .16, .09, None),
        (("top_gold",), .40, .24, "#FFD6B0"),
        (("top_goldcord",), .30, .32, "#FFD6B0"),
        (("sk_gold",), .40, .24, "#FFD6B0"),
        (("sk_piping",), .40, .26, "#FFD6B0"),
        (("orn_gold",), .40, .24, "#FFD6B0"),
        (("orn_goldcord",), .30, .32, "#FFD6B0"),
        (("orn_ribbon", "sk_satin"), .026, .38, None),
    ],
}

# 与象牙白披肩区分的陶土色运动内层。
ART_BASICS = {
    "top": "#B57462", "top_shadow": "#794841",
    "bottom": "#614548", "bottom_shadow": "#452F33",
    "piping": "#F5E1B9", "piping_shadow": "#D7B89C",
    "line": "#42282D", "line_light": "#623B34",
    "cut": {
        "hem_front": 1.239, "hem_side": 1.224, "hem_back": 1.222,
        "clearance": (("sk_under", "back", .0019),
                      ("sk_drawersL", "L", .0032), ("sk_drawersR", "R", .0032)),
    },
}

# 披肩压花与中心扣环。
ART_TOP_GEO = {
    # 径向浮雕的外卷边、内凹花瓣和中心弧顶。三元组为半径、高度、闭塞。
    "relief": {
        "wave": (12, .8), "pole": 1.11,
        "rim": ((1., -.35), (1.03, .18), (1., .46), (.93, .62), (.86, .52, .15), (.815, .26, .85)),
        "petals": ((.72, .27, .75), (.63, .32, .55), (.52, .36, .60), (.41, .36, .60), (.325, .33, .70)),
        "flute": (.10, .34, .44, .42, .20), "scallop": .075, "valleys": (-.55, -.60),
        "dome": ((.285, .40, .80), (.262, .66, .10), (.20, .92), (.11, 1.06)),
    },
}

# Woven fabric, hem and metal underpaint for this pattern.
ART_TOP_TEX = {
    "black": ("#0B0808", "#2A2325", "#5E555B"),
    "weft": ("#AB4729", "#E1744E", "#F7B392"),
    "leaf": ("#9C3A20", "#D05F3C", "#ED9670"),
    "silk": ("#F9EEEA", "#CDB4AF", "#FFFDFB", "#94746B", "#DCC7C2", "#6A4C46", "#EFE3DD"),
    "lit": ("#2A2426", "#231D1F", "#1A1516", "#0F0B0C", "#6F656C", "#0A0607"),
    "shadow": ("#161213", "#120E0F", "#0E0A0B", "#080506", "#373136", "#050304"),
    "trim": ("#4C4449", "#EDE1DB", "#DCC8C0"),
}

# 缝线从沟底、线身到高光的三色，附衣料正反光阶与起伏量程。
ART_STITCH = {
    "GOLD": ("#5E3222", "#C4855A", "#FADCB6"),
    "GOLDW": ("#855440", "#CE9268", "#FADFC4"),
    "SILK": ("#A23F23", "#DA663E", "#F3A380"),
    "SILKD": ("#94351D", "#C45230", "#E98C66"),
    "CREAM": ("#DEA070", "#FFE4CC", "#FFF9F0"),
    "WHITE": ("#B59C95", "#E9DAD4", "#FFFBF7"),
    "IVORY": ("#F9EEEA", "#EDDAD4", "#DCC4BD", "#C6ABA4", "#A5877F"),
    "IVORY_S": ("#CDB4AF", "#C3A8A2", "#B49791", "#A38580", "#84655F"),
}

# Collar and bib twin-cord relief, metres from the finished fold.
ART_BORDER = {
    "cords": ((.0063,.0019,.00095),(.0101,.0014,.00075)),
    "edge": (.0124,.00045), "roll": (.0008,.0009,.00035),
    "knots": (0.,.0005,.0011,.0020,.0034), "margin": .0008,
}


# 系带靴：前掌承重，掌后斜升到跟座，踝骨沿靴筒后移。绑定态毫米。
ART_LAST_FIT = {
    "shells": ("sk_boot",),  # 连续皮革从鞋头绕回底面、跟杯，再到筒口内折边。
    "ankle": (92, 158),
    # 趾骨弯折区：高度范围、底面和背面的前后界，和靴面同相位。
    "hinge": (12, 58, -53.5, -21, -79, -30),
    # 原胫高和前距是非等距毫米站。各轨道为初值、(终站, 0~2 个贝塞尔柄, 终值)。
    "shin_mm": {
        "levels": (74, 117, 165, 222, 280, 320, 370, 430, 500, 520),
        "lift": (46, (222, 52, 26), (370, 11, 1, 0)),
        "outward": (-4, (117, -4.2), (320, -7.7), (500, -9.2, -.7, 0)),
        "backward": (26, (117, 26), (280, 24, 23.5), (320, 22.8), (500, 20.4, 3.2, 0)),
        "width_pct": (94, (117, 96), (165, 100), (320, 100, 98), (370, 100)),
        "depth_pct": (94, (320, 102.5, 100.5, 98), (370, 100)),
    },
    "insole_mm": {
        "forward": (-50, -34, 0, 23, 42, 55, 65, 80, 100, 120, 136, 155, 175),
        "axis_x": (44, (136, 44), (175, 44, 48)),
        "axis_y": (102, (65, 73, 40, 10), (175, -27, -59, -97)),
        "height": (85, (23, 72, 56), (80, 36, 20), (100, 15), (155, 14, 14), (175, 16)),
        "width_pct": (94, (55, 95.5, 95.5, 93), (100, 75), (175, 72, 76, 72)),
        "lean_pct": (6, (-34, 12), (42, 8, 47), (80, 60, 55), (155, 57, -2, 0)),
        "depth_pct": (78, (23, 86), (55, 83), (175, 90, 102, 99)),
    },
    "toe_sweep": .0045,
    "core_yz": ((-85, 27), (-52, 32), (-16, 44), (15, 66),
                (39, 98), (44, 151), (45, 230), (44, 330)),
}
