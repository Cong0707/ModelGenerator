"""DeepSeek · 独立人台、肖像和演出配方。只在生产上下文已绑定后载入部件。"""
from __future__ import annotations

from common.controls import Params


BODY = Params(
    # 1.60 米的身高补偿是 +0.065；由初稿头身控制比例，避免再次放大。
    height=1.60, head_units=7.176, head_pivot=.944, head_ratio=.935,
    shoulder_width=-.674, shoulder_slope=.038, ribcage_width=-.426,
    chest_posture=.075, waist_height=.912, pelvis_tilt=.046, leg_ratio=.322,
    weight=-.046, bust_size=.198, bust_perk=.072, waist_cinch=.232, hip_width=-.038,
    thigh_fullness=-.024, calf_shape=-.084, arm_softness=-.317,
    neck_length=-.21, neck_slim=.42, skull_width=-.169, skull_roundness=.086,
    cheek_fullness=.032, jaw_sharpness=.106, midface_ratio=.031,
    eye_spacing=.986, eye_size=.987, eye_aspect=.99, eye_tilt=-.014,
    outfit="full", hair=True,
)


def design():
    return dict(label="DeepSeek", version="M13-P2", controls=BODY, height=BODY.height,
                pose="standard", fitted_study=True, acceptance=dict(expressions=23),
                fringe=dict(objects=("tide_bangs_lobes", "tide_bangs_lace", "tide_bangs_drop"),
                            material="R2_WASH_veil", transmission=(.34, .258),
                            arch=.027, lash=.010, angles=(.16, .67), filter=(.47, .63, .94, 1.)),
                hair_prefixes=("tide_",),
                head=dict(center=(0., -.012, 1.55)),
                camera=dict(center=(.084, .175, .905), span=2.012, portrait=(0., -.015, 1.568), detail=.514),
                parts=("独立肩颈及素体", "蓝宝石眼与睑睫", "微笑口腔与表情", "展示手型",
                       "潮卷与颊鬓", "羽鳍与褶缎发箍", "晨雾胸衣与泡袖",
                       "金枝潮纹的三层裙", "小鲸白围裙", "软结与宝石", "白袜与玛丽珍", "连体鲸尾与分叉鳍"))


def parameters():
    return {
        "last_fit": ART_LAST_FIT,
        "hairlock": ART_HAIRLOCK, "hairlook": ART_HAIRLOOK,
        "rig": ART_RIG, "body": ART_BODY, "shoulders_v8": ART_SHOULDERS_V8,
        "form_v8": ART_FORM_V8, "neck_v8": ART_NECK_V8,
        "hands": ART_HANDS, "hands_v8": ART_HANDS_V8,
        "head": ART_HEAD, "head_v8_watertight": ART_HEAD_V8_WATERTIGHT,
        "face": ART_FACE, "facedraw": ART_FACEDRAW, "face_v8": ART_FACE_V8,
        "skin_v8": ART_SKIN_V8, "expressions": ART_EXPRESSIONS,
        "toon": ART_TOON, "basics": ART_BASICS,
    }


def model(p):
    from .parts import visage, figure, iris, eyelash
    p.run(visage.inspect_shell, p.ctx, PORTRAIT["chin_z"])
    p.run(iris.install, p.ctx)
    p.run(eyelash.install, p.ctx)
    figure.construct(p)
    if p.controls.hair:
        from .parts import hair, ears, headdress
        p.hair(hair)
        p.hair(ears)
        p.hair(headdress)
    if p.controls.outfit == "full":
        from .parts import footwear
        p.detail(footwear)

        # 让鞋先确定真实足腔。其余衣片在同一人体接缝、骨盆、肩肘定稿后制版。
        def fit_outer(ctx):
            from .parts import top, sleeves, skirt, apron, bows, tail

            def cut(fn, *args):
                return p.layer("outer", p.run, fn, ctx, *args)

            cut(top.build)
            cut(sleeves.build)
            dress = cut(skirt.build)
            cut(apron.build, dress)
            cut(bows.build, dress)
            cut(tail.build, dress)

        p.tailors.append(fit_outer)
        p.tailors.append(visage.grade)


# 绑定空间毫米；半颌只按到中轴的距离采样。收束比例和口床退量按层高插值。
PORTRAIT = {
    "chin_z": 1502.623586, "lift": 7.18,
    "socket": (0.987, 0.63, 1.85, 1.06),
    "cheek_depth": (
        (1507, 1514, 1521, 1528, 1536, 1542, 1548, 1556, 1563, 1572, 1582),
        (0, 0.52, 1.54, 2.31, 1.69, 0.81, 1.05, 1.95, 1.96, 0.86, 0),
    ),
    "jaw": (
        (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48),
        (0, -0.26339, -0.47327, -0.41937, -1.13023, -1.88664, -1.96935, -1.7312, -1.36253, -1.00304, -0.78711, -0.59132, -0.31387, 0.18786, 0.47829, 0.47803, 0.48132),
    ),
    "taper": (
        (1502, 1514, 1521, 1532, 1540, 1549, 1557, 1565, 1573, 1585, 1604, 1628),
        (0.034, 0.067, 0.101, 0.107, 0.123, 0.135, 0.143, 0.134, 0.112, 0.075, 0.031, 0),
    ),
    "recess": (
        (1502, 1509, 1516, 1521, 1527, 1531, 1536, 1541, 1544),
        (0.52, 1.27, 1.73, 1.93, 1.96, 1.75, 0.81, 0.09, 0),
    ),
}

def present(p, rig, menu, pose):
    from .parts import visage, pose as acting
    p.run(visage.tint_lips, p.ctx, ("#F17E89", "#BD636B", "#FFFCF8"))
    p.run(visage.fit_portrait, p.ctx, PORTRAIT)
    p.run(visage.shade_eyes, p.ctx, liner=(1.07972, 0.54111, 0.27071),
          depth=(1.23465, 1.07981, 0.97793))
    p.run(acting.display, rig, pose)
    p.run(visage.light, rig, menu)


ART_RIG = {
    # 所有标称外轮廓的实际制图毫米值，按最长专属前缀优先。和下方遮线后移量分开。
    "ink_width_mm": (
        ("tide_shell_under",.40),("tide_shell_part",.48),("tide_shell_fly",.40),("tide_shell",.62),
        ("tide_bangs_lace",.40),("tide_bangs",.62),("tide_cheek_soft",.50),("tide_cheek",.64),
        ("tide_spray",.40),("tide_fountain",.68),("tide_sea_glaze",.40),("tide_sea_inner",.57),
        ("tide_sea_ice",.62),("tide_sea",.88),("tide_knot_temple",.46),("tide_knot",.55),
        ("tide_cap_frill",.55),("tide_cap",.61),("tide_fin",1.22),
        ("head",1.19),("ear.",.54),("nails_",.51),("toenails_",.40),("hand_",.83),
        ("body_upperarm",1.12),("body_forearm",1.16),("body_",1.46),("sk_leg",1.52),
        ("basic_",.64),("whale_flukes",1.60),("flounce_snow",1.04),("flounce_depth",.83),
        ("dress_satin",1.55),("dress_brocade_",1.97),("bls_jabot_",.48),("bls_scallop",.53),
        ("bls_placket",.59),("bls_buttons",.61),("bls_epaulet_",1.04),("bls_brace_",1.01),
        ("bls_petal_collar",.83),("bls_smocks",1.26),("corset_buttons",.57),("corset_",1.56),
        ("apr_facing",.41),("apr_frill",.87),("apr_",1.32),("bow_sash_loop_",1.43),
        ("bow_sash_tail_",1.11),("bow_sash_wrap",.99),("bow_neck_",.85),("bow_hem_",.72),
        ("jewel_sapphire",.40),("jewel_trefoils",.40),("jewel_",.52),("cuff_aster_",.40),
        ("cuff_arch_",1.32),("cuff_falls_",.93),("cuff_",.60),("slv_dolman_",1.35),
        ("slv_cross_",.40),("slv_love_",.71),("slv_",.78),("sock_",1.09),
        ("mj_clasp_",.45),("mj_upper_",1.31),("mj_strap_",.81),("mj_bed_",.62),
        ("mj_heel_",1.44),("mj_sole_",1.50),
    ),
    "finish": {
        "strokes": (("whale_flukes", 2.10), ("dress_brocade_", 2.50), ("dress_satin", 2.15), ("flounce_snow", 1.19),
                    ("flounce_depth", 1.27), ("apr_frill", .88), ("apr_", 1.38),
                    ("jewel_", .48), ("bow_", 1.04), ("bls_", 1.34), ("corset_", 1.56),
                    ("slv_", 1.52), ("cuff_", .96), ("mj_", 1.63), ("sock_", .71),
                    ("tide_spray", .40), ("tide_bangs", .55), ("tide_cheek", .66),
                    ("tide_sea", .84), ("tide_shell", .56), ("tide_fountain", .72),
                    ("tide_fin", .96), ("tide_cap", .70), ("tide_knot", .65),
                    ("basic_piping", .45), ("basic_tank", 1.05), ("basic_shorts", 1.20),
                    ("body_forearm", .82), ("body_upperarm", .86), ("body_torso", 1.05),
                    ("body_lower_torso", .96), ("sk_leg", 1.18)),
        "soft": ("body_torso", "body_lower_torso", "basic_tank"),
    },
}

# 下胸廓、腰窝与上髋共 19 个实长截面；末段延续上胸模板的交叠窗口。
ART_BODY = {
    "env_side_r": (.1258,.1262,.1251,.1218,.1138,.1035,.0941,.0865,.0840,.0848,
                   .0878,.0917,.0945,.0953,.0964,.0976,.0990,.1004,.1024),
    "env_front_y": (-.0805,-.0851,-.0875,-.0883,-.0879,-.0858,-.0832,-.0810,-.0800,
                    -.0810,-.0837,-.0866,-.0883,-.0888,-.0895,-.0902,-.0908,-.0912,-.0914),
    "env_back_y": (.0778,.0810,.0793,.0719,.0635,.0561,.0507,.0464,.0427,
                   .0408,.0403,.0448,.0491,.0520,.0550,.0582,.0611,.0640,.0666),
    "envelope_power": 2.11,
    "femoral": {"knee": .0348, "middle": .0522, "root": .0607, "bow": .0021, "forward": .0037},
    "forearm_radii": (.0338,.0238),
}

ART_FORM_V8 = {
    "centre": ((880.,930.,964.,990.,1030.,1080.,1140.,1170.,1200.,1230.,1260.,1290.,1320.,1360.,1400.,1420.),
               (-1.,-2.8,-5.4,-9.7,-14.,-16.8,-18.2,-20.1,-21.1,-21.3,-18.8,-12.,-4.,3.4,12.6,19.)),
    "belly": (1.36,1007.,1050.,1086.,1136.,1.95),
    "lumbar": (1.83,1004.,1061.,1112.,1169.,3.8),
    "ribs": (1.56,1174.,1199.,1213.,1260.,1.65),
    "seat": (1.55,897.,921.,958.,1003.,1.32),
    "arm": (1.04,1304.,1332.,1380.,1402.,1.23),
}

ART_SHOULDERS_V8 = {
    "pivot": (100.5, 7.6, 1381.),
    "cap": (
        (0,28.,1403.,42.,1376.,16.,16.), (2,43.,1409.,53.,1372.,17.,20.),
        (4,57.,1413.,61.,1368.,17.,23.7), (6,71.,1416.,66.,1364.,16.,27.5),
        (8,84.5,1417.,69.,1360.,15.,30.2), (9,92.,1415.4,71.,1358.,14.,31.1),
        (10,98.,1412.6,73.,1356.,13.,32.3), (11,104.,1408.,74.,1354.,12.,33.2),
        (12,109.,1402.6,75.,1352.,11.,34.3), (14,116.,1389.,76.9,1347.,10.,35.4),
        (16,120.8,1374.,77.4,1341.,10.,35.5), (18,125.,1360.,78.8,1333.,10.,34.7),
        (20,129.7,1345.,81.2,1321.,10.,33.9), (22,134.6,1330.9,85.9,1308.,10.,32.6),
        (24,139.6,1317.,90.5,1293.,10.,31.9), (26,145.4,1297.,97.3,1277.,11.,31.),
    ),
    "arm": ((30,.465,-10.5,28.9,30.),(34,.58,-7.8,29.4,30.8),(39,.742,-4.,30.,30.9),
            (42,.834,-2.,30.2,31.2),(45,.935,-.45,31.7,32.1),(47,1.,0.,33.8,33.8)),
    "finish": {
        "limbs": {"arms": ("#FFF1EA","#F6CDC5","#FFE8E0"), "legs": ("#FFF1E9","#F3CFC8","#FFE6DE")},
        "ramp": (-.46,.39), "lighting": (.33,.23,.21), "wrist": (-.044,.017),
        "inner_outline": ((1.30,1.37),(.117,.075),.83),
    },
}

ART_NECK_V8 = {
    "neck": {"narrow": (.221,.234), "lean": (1.427,1.508,.00325)},
    "yoke": {"gain": .50, "tuck": (.0,.018,1.418,1.436,.00154)},
}

ART_HANDS = {
    "nail_base": "#F6CECB", "nail_shade": (.79, .61, .64), "nail_sheen": (.99, .94, .98, 1.),
    "skin_outline": .00104, "nail_outline": .00067,
    "polish": {"bed": ("#F6C8C5","#FAD6CE","#F0B4B7"),
               "edge": ("#FFF3EC","#FDBFBC","#F5BAB9"), "light": "#FFF8F5"},
}

ART_HANDS_V8 = {
    "EXTEND": {"thumb": .00145, "index": .0027, "middle": .0034, "ring": .0029, "pinky": .0019},
    "PALM_WIDTH": ((-.060,.801),(-.008,.793),(.016,.808),(.044,.835),(.07,.862),(.12,.863)),
    "PALM_HEIGHT": ((-.060,.71),(-.008,.696),(.016,.704),(.042,.736),(.07,.766),(.12,.78)),
    "WEB_PART": .00057, "wrist_tuck": (-.037,.0,.235),
}

# 上颅、耳前、颧弓、颏面是独立的曲率控制。宽度截面使用中性绑定空间的绝对米高。
ART_HEAD = {
    # 唇周两翼也须后退，避免斜侧外缘仍由旧面颊平面撑住。
    "cheek_plane_mm": (56.9535, 56.9792, 57.3531, 59.3, 61.3, 62.3264, 62.7736),
    # 仅指定颏端至上唇的深度；鼻面由公模续接。
    "chin_lip_depths_mm": (56.6317, 56.51, 56.72, 57.46, 59.17, 60.49,
                           60.84, 61.73, 64.61, 65.57, 66.04, 68.91),
    "crown": (.0091,1.627,1.703), "cheek_mm": (.61, 1522.8, 11.7),
    "chin_lift": (.0102, 1.572), "jaw_extension_mm": -3.36,
    "inline": ((.0115,.0058),(1.539,1.542),(1.5501,1.5478),-.048),
    "outline": .00143,
    "width": (
        (1.4912, .00124), (1.4919, .00352), (1.4934, .00695), (1.4955, .01036),
        (1.4982, .01444), (1.501, .01893), (1.504, .02335), (1.508, .02914),
        (1.512, .03449), (1.516, .03948), (1.52, .04397), (1.524, .04784),
        (1.528, .05105), (1.532, .05376), (1.538, .05695), (1.545, .0598),
        (1.553, .06216), (1.562, .06429), (1.572, .06628), (1.584, .0684),
        (1.6, .0701), (1.62, .0706), (1.64, .0691), (1.657, .0647),
        (1.672, .0555), (1.688, .0406), (1.698, .0226), (1.703, 0),
    ),
    "neck": {"shade": "#D29691", "to_head": (1.466,1.517), "outline": .00126},
    "ear": {"ink": "#82505B", "angles": (31.,-9.), "anchor": (.067,.015,1.566), "outline": .00102},
}

# 连续实心头网的纵向子午线：下唇小隆起、唇弓、人中、鼻底和鼻尖各自有切线。
ART_HEAD_V8_WATERTIGHT = {
    # 角色的颏沟与唇弓（站高、前深），止于人中。
    "chin_lip_mm": (
        (1501.4, 45.66), (1501.92, 48.37), (1503.1, 50.61), (1505.39, 53.134),
        (1508.93, 55.76), (1512.16, 57.59), (1515.98, 58.98), (1518.2, 59.93),
        (1521.02, 61.29), (1523.06, 62.48), (1524.93, 63.71), (1526.06, 64.06),
        (1527.1, 63.98), (1528.39, 65.07), (1529.83, 66.72), (1531.3, 67.79),
        (1532.58, 68.06), (1534.8, 68.45),
    ),
    "jaw_mm": ((-46.48, -42.9, -39.515, -34.844, -28.543, -21, -12, -3, 9, 20, 32, 41),
               (1501.4, 1501.46, 1501.92, 1503.38, 1505.74, 1508.6, 1511.98, 1515.26, 1519.39, 1522.85, 1526.43, 1529.65)),
    "philtrum": ((1514.5, 1523.5), (1553.5, 1543.9)),
    "chin_tip": (1.503, .0064, .017), "underside": (1507.4, 1501),
    "jaw": (1.529,.028,.041,.047), "support": (1.529,.018,(1.552,1.531),.024),
    "temple": ((1.524,1.574),(1.632,1.591),.00151),
    "dome": (.0096,1.605,1.698),
    "recess": (.00352, .77, .00058), "fold": (.00063, .00548, .00167),
    "upper": (.00153,.00237,.00189), "lower": (.00043,.00296,.00435),
    "lips": ((-.00014, 0, 0, .008, .00138), (-.00011, 0, -.00173, .007, .00135)),
}

ART_SKIN_V8 = {
    "contour": ((-100,5),(-76,5),(-71,9),(-65,19),(-58,32),(-52,42),(-46,49),(-38,55),
                (-31,59),(-23,62),(-15,64),(-8,65),(-2,67),(11,69),(27,72),(40,72),(54,69),(70,63),(90,55)),
    "soft": (-.032,.068), "loss": (-.65,.26,.372),
}

ART_FACE = {
    "band_lit": (1.192, 1., .896), "band_dark": (.745,.695,.815), "forehead": (.896,.855,.916),
    "near_tint": (.98,.896,.9,1.), "base_tint": (.99,.975,.973,1.),
    "peak_tint": (1.005,1.002,1.,1.), "through": (.54,.39,.40),
    "mouth_fade_mm": (6.2,11.8), "lash_fade_mm": (17.,22.),
    "shadow_hug": .68, "plane_light": .65, "shadow_soft": .00071,
}

ART_FACEDRAW = {
    "revision": "indigo-almond-fog-fold", "skin": ("#FDE7E1", "#E5ADA8"),
    "placement": (34.7,1.571,-2.72,1.), "iris": (14.203, 13.362),
    "feature_dy": -1., "mouth_y": -42.85,
    "style": {
        "scalp": "#414A7B",
        "forehead": ((0.,"#EDC3C5",.48),(.42,"#FFE9E2",.32),(1.,"#FFEEE5",0.)),
        "brow": {
            "arch": (
                (-14.524, 39.451), (-4.274, 39.917), (0.852, 39.493), (5.977, 38.54),
                (11.102, 37.022), (16.227, 34.942), (26.478, 29.397),
            ),
            "pressed": ((-19.3,11.43),(-13.8,12.57),(-8.1,14.56),(-1.2,16.66),(5.8,18.89),(13.2,20.34),(21.1,19.88)),
            "lift": (.07,.17), "widths": ((0.,0.),(.12,.76),(.29,1.53),(.46,1.78),(.65,1.37),(.85,.74),(1.,0.)),
            "gradient": ("#6C749C","#535E89","#606C93","#8895B6"),
            "marks": "#939ABB", "socket": "#F5CFC9", "shadow": (.72,"#D8A6AA",.071,.37),
        },
        "lid_light": {"wash":"#E79D93", "light":"#FFF0DE", "glint":"#FFF5F2", "undertone":"#975874",
                      "arc": (16.8,1.26,.88,11.85,13.92)},
        "nose": {"base": "#E99C94", "shadow_ink": "#82404D", "lights": ("#FFF3EE",)},
        "lips": {},  # 改用各口型上下沿生成的局部色层。
        "cheek_tear": {"film":"#C7E4F6", "edge":"#AACCED", "light":"#FFFBFF", "drop":"#D9ECFC",
                       "shadow":"#A0879B", "trail":"#E1F0FF"},
        "blush": {
            "centre": (42.,-23.1), "radius": 32.6, "aspect": .59, "transform": (.986,3.1),
            "bridge": (0.,-18.,49.,6.9,"#F99491"), "bounce": "#FFF3ED",
            "hatch": (.37,.61,.36,"#CF7377",.26,.10),
            "marks": ((-7.8,1.9),(-5.94,2.92),(-3.91,3.47),(-1.86,3.65),(.4,3.2),(2.59,2.84),(4.63,2.32),(6.58,1.66)),
            "colors": ("#F69897","#FCABA6","#FAB5AE","#FFC9B9","#FADACC"), "opacity": (.52,.43,.26,.11,0.),
        },
        "ear": {"rim":"#FFEEE5", "bowl":"#E8B3AD", "canal":"#D59891", "helix":"#FCE0D6",
                "stroke":"#955961", "inner":"#773D47", "outer":"#804753", "crease":"#B56D6B"},
        "sun": {"ray":"#CEE6FF", "core":"#FBFFFF", "flare":"#E2F3FF", "tip":"#7CBBE6",
                "disc":"#BCDEFF", "centre":"#FFFFFF", "ring":"#D2EFFF", "halo": ("#98D0F1","#77AFE7","#9A8FD9")},
    },
}

ART_FACE_V8 = {
    "eye_half": .01836, "lid_x": .03733, "iris_inset": -0.0002296,
    "orbit": (-.05218,.00336,.299,.016,(51.,49.)), "globe_roll": .00038,
    "iris_depth": .00298, "cornea_depth": .00141,
    "canopy": (.65, .30, .251), "shadow_strip": (.466, .534),
    "limbus_rgb": (247,240,243), "limbus_edge": "#F8EEF1",
    "cornea_opacity": .055, "refraction": .088, "shine": (.39,.37,.29,3.67,.28),
    "cornea_tint": (.89,.958,1.,1.), "shadow_tint": (.042,.053,.136,1.),
    # 保留上弧。下睑从内侧缓降，最低点落在瞳心外，回锋与外眦共切。
    "lid_stations_mm": (
        (-1, 1.5, 0, 0.065), (-0.984, 1.98, 5.1, 0.46), (-0.956, 1.72, 7.52, 0.82),
        (-0.91, 1.315, 9.85, 0.868), (-0.845, 1.08, 12.2, 2.131), (-0.75, 0.965, 14.89, 3.182),
        (-0.62, 1.005, 17.65, 4.111), (-0.49, 1.075, 19.69, 4.373), (-0.34, 1.1, 21.36, 4.389),
        (-0.17, 1.08, 22.46, 4.354), (0, 0.9, 22.9, 4.473), (0.14, 0.65, 22.62, 4.74),
        (0.31, 0.33, 21.52, 5.093), (0.47, 0.09, 19.58, 5.311), (0.615, -0.09, 17, 5.638),
        (0.736, -0.225, 14.01, 5.923), (0.835, -0.25, 10.82, 5.811), (0.91, -0.145, 7.69, 5.617),
        (0.963, 0.075, 4.55, 5.775), (0.989, 0.31, 2.28, 6.089), (1, 0.61, 0, 6.684),
    ),
    "lashes": {
        "upper_overlap": (.00022, .00036),
        "wing": (.00857, 0.002008, .00066),
        "feather": (.00496, .00246, .000055),
        "sweep_depth": (.00139, .00102, .00045, .00184, .00065),
        "hook_x_mm": (3.38, 6.92),
        "hook_mm": (
            (0., 1.54, .024), (.14, .69, 1.76), (.32, -.35, 3.28),
            (.47, -1.63, 3.12), (.58, -2.63, 2.54),
            (.72, -4.03, 1.85), (.87, -5.56, .94), (1., -6.89, .03),
        ),
        "lower_width": (.00014, .00074, .00173),
        "crease_span": (-.91, .69), "crease_half": .00032,
        "crease_arc_mm": ((-.94, 1.09), (-.56, 2.27), (-.12, 2.52),
                          (.26, 2.19), (.53, 1.44), (.72, .98)),
        "tuft_curve": (.30, .87, .00010, .00012),
        "tuft_normal": (.74, .68),
        # Root, open sweep, lift, brush, depth, seat and closed sweep/lift.
        "upper_tufts_mm": (
            (.237, 0.148, 4.536, 1.57, 2.86, .78, (3.02, 1.88)),
            (.625, 4.034, 3.67, 2.09, 3.3, .79, (4.62, 1.54)),
            (.745, 8.433, 0.287, 2.81, 3.46, .72, (5.76, 1.16)),
            (.938, 6.67, 3.54, 3.56, 3.06, .62, (6.47, .46)),
        ),
        # 交叠睫梳按根到梢分层，单位毫米：前置量、延伸量、根部带厚。
        "fan_planes_mm": {
            3: (2.86, 2.05, 0.28),
            11: (5.5, 0.85, 0.29),
            12: (5.48, 0.64, 0.29),
        },
        "comb_mm": {
            "roots": (.255, .47, .781, .949), "tips": (.271, .54, .90, 1.072),
            "lengths": (2.09, 2.78, 2.61, 3.49, 3.42, 3.18, 3.69, 2.94),
            "height": .8, "rise": 1.54, "width": .36,
        },
        "lower_tufts_mm": ((.39, .56, .82, .44), (.57, .83, .96, .56),
                           (.72, 1.08, .84, .62), (.834, 1.29, .61, .52)),
    },
    "eye_motion": {
        "limits": {"down": .38, "wide": .82, "squint": .35,
                   "focus": .20, "heavy": .32, "look": .90},
        "seams_mm": {
            "Blink": (.86, -.68, -5.69, -.32, 6.94, -3.72),
            "SmileBlink": (-1.06, -.35, 4.85, -.78, 1.82, 3.26),
        },
        "travel_mm": {
            "Wide": (-1.28, -.10, 2.27, .24),
            "SmileLift": (2.86, .62, -.83, -.16),
            "Focus": (.62, .15, -4.28, 3.46),
            "Heavy": (.66, -.08, -6.21, -.42),
            "Downcast": (-.49, .10, -2.26, -2.06),
        },
        "gaze_shift": .00413, "downcast_drop": .00148,
        "closed_crease": (.0051, .00094), "closed_band_scale": .59,
        "eyeline_drop": .00045, "return_drop": .00091,
    },
    "iris_by_side": {"L":"sapphire", "R":"sapphire_west"},
    "iris_profiles": {
        "sapphire": {
            "centre": (0.03841, -.036), "radii": (.87, .988),
            "pupil_centre": (-0.046, -.075), "pupil_radii": (.221, .292),
            "glint_origin": (-0.04388, -.612),
            "tone": (
                (84.2, 37.7, 28.3), (73.4, 32.4, 24.4), (62.6, 28.4, 20.5),
                (51.2, 19.8, 10.1), (48.3, 19.4, 2.1), (79.7, 59.4, 9.1),
                (107.5, 77.8, 7.4), (111.8, 59, 0.7), (87.8, 40, 0.9),
                (77.6, 26, 7.1), (66.7, 10.2, 13.2),
            ),
            "washes": ((13,18,56),(23,32,85),(29,49,129),(35,72,175),(42,101,210),
                       (49,136,238),(51,168,249),(76,196,251),(86,199,247),(33,79,167)),
            "heart": (75,128,214), "pool": (159,219,246),
            "inner_rim": (48,66,132), "outer_rim": (38,31,78),
            "pupil": (15,16,48), "core": (28,36,82),
        },
    },
    "catchlights": (("oval",None,.108,.118,"#FFFFFF",.96,.014),),
    "oral_ink": {
        "layers": ("#552035","#FFF2E5","#D98190"),
        "seam": ("#6E343D","#763441","#A85256","#ECABA0"),
        "depth": ("#B35463","#8D3957","#68243F","#461836"), "tint": (.815,.67,.695,1.),
    },
    "colors": {
        "sclera": ("#FFF9F6","#CECCD9"), "eyeline": ("#553141","#352237"),
        "lower_lash": ("#592D37","#371C29"), "crease": ("#C57476","#AB6268"),
        "brush_light": "#AB8795",
        "upper_ink": ("#BA7771","#663443","#3B2632","#2E1825","#46232A","#773E39"),
        "lower_ink": ("#BF706A","#582C37","#3B1E29","#311929","#48222D"),
    },
}

_SAPPHIRE = ART_FACE_V8["iris_profiles"]
_SAPPHIRE["sapphire_west"] = {
    **_SAPPHIRE["sapphire"],
    "pupil_centre": (0.142, -.075), "pupil_radii": (.221, .292),
    "glint_origin": (0.10893, -.612),
}

ART_EXPRESSIONS = {
    "rest": "自然微笑", "default_smile": True,
    "neutral_seam_mm": {"span":12.0719, "centre":-.15355, "rise":2.167, "quartic":0.271,
                        "tilt":0., "width":(.37,.61)},
    "smile_rest": {"mouth_skew": 0., "blush": .711, "brow_angle": .043, "brow_raise": .029},
}

ART_BASICS = {
    "cut": {"strapless": True, "neck_front":1.286, "neck_back":1.308,
            "armhole":1.241, "hem_side":1.129},
    "top": "#E4E1ED", "top_shadow": "#ADA5C3", "bottom": "#353B61", "bottom_shadow": "#22233C",
    "piping": "#B0CADD", "piping_shadow": "#7883AA", "line": "#45375A", "line_light": "#775D7A",
}

ART_TOON = {
    "PAL": {
        "skin": ("#FDE7E1","#E5ADA8"), "ivory": ("#FCF9F5","#C8C1CE"),
        "black": ("#32273D","#1C182C"), "gold": ("#DBAD80","#945642"),
        "hair": ("#414C85","#262E5A","#8FB9E9"), "line": "#392235",
    },
    "INKMAP": {"line":"#392339", "skin":"#86484C", "face":"#663B45"},
    "SKIN_EDGE": "#F5A295", "cloth_shadow": (.62,.57,.72),
    "RIM_COLOR": "#FFE1C8", "GLOSS_COLOR": "#FFF2EA", "silk_dye": ("#8086A3","#EFF6FF"),
    "SHADE_TINT": (.648,.443,.46), "DEEP_TINT": (.545,.467,.565),
    "TERM_TINT": (.875,.35,.313), "TRANS_TINT": (1.,.706,.615),
    "SHADE_MULT": (.66,.458,.458), "DROP_TINT": (.855,.799,.838),
    "METAL_BASE": ("#E0B284","#97614B"), "METAL_SHADE": (.606,.526,.482),
    "GOLD": ((0.,"#C68F60"),(.16,"#70412F"),(.38,"#B27E5E"),(.59,"#E3B992"),
             (.72,"#8F543D"),(.84,"#FFF3E1"),(.96,"#FFE1C4")),
    "bands": {
        "WHITE": ((.74,.72,.805),(.875,.87,.92),(1.,1.,1.)),
        "BLACK": ((.73,.725,.796),(.925,.927,.975),(1.052,1.060,1.106)),
        "RICH": ((.73,.715,.79),(.908,.908,.945),(1.10,1.14,1.17)),
        "skin": ((.933,.78,.736),(.973,.929,.904),(1.003,1.,.996)),
    },
    "PROFILES": {"cotton_lisle": (("LINEN",), {"thread": (.031,.58), "mottle": (.014,39),
                                                  "fuzz": (.018,2.1), "form": .32, "ambient": (.46,.73)})},
    "MATTER": ((("skin","nail"),"skin"), (("basic_",),"cotton_lisle")),
}

# 海水、矢车菊和冰的三个色域共享角向高光，色标为 sRGB、透射系数为线性。
ART_HAIRLOCK = {
    "center_yz_mm": (9.,1590.), "side_mm": (88.,91.), "depth_mm": (98.,107.),
    "rise_mm": 114., "crown_mm": 1667., "release_mm": 1519., "normal_blend_mm": 1461.,
    "INK": "#292947", "long": True,
}

ART_HAIRLOOK = {
    "LIT": ("#282A52","#35416E","#414F87","#4E609A","#6079B0","#7495CA","#A1C6E5"),
    "SHD": ("#222341","#2B2B50","#343762","#3B4271","#485587","#586DA2","#778DBA"),
    "spec": ("#7FA7D9","#566B9A"), "pass": "#7787BC",
    "line": ("#212142","#444F82"), "TIPS": ("#A5AED4","#8696C5","#6877A6"),
    "sockets": {
        "Shade": (.127,.152,.306), "SpecColor": (.313,.471,.749),
        "DeepTint": (.398,.441,.684), "TermColor": (.554,.612,.827),
        "SpecColor2": (.213,.332,.675), "SpecShade": (.21,.253,.49),
        "Core": (.673,.773,.94), "Pass": (.394,.446,.652),
        "LineColor": (.019,.021,.066), "LineLit": (.071,.089,.184),
        "TipLit": (.437,.593,.85), "TipShade": (.194,.256,.495), "TipGlow": (.36,.44,.716),
    },
    "transmission": {
        "backlight": (.86,1.16,1.51), "depth": (.64,.70,.83),
        "glass": (.82,.874,.997), "seep": (.24,.34,.55),
        "silk_lo": (.82,.89,1.03), "silk_hi": (1.,1.045,1.10),
        "silk_far": (.49,.55,.72), "silk_spec": (.96,1.12,1.28),
        "rim": (.59,.78,.91), "bleed_lit": (.84,.89,.986),
        "bleed_shd": (.781,.814,.921), "ink_lit": (1.21,1.27,1.39),
    },
    "anisotropy": {
        "strength": .192, "halo": ("#748FCA","#99D2E9"), "sheen": ("#869FDA","#B5DFEF"),
        "groove": ("#363C6A","#2A2C52"), "edge": ("#383B63","#2B2C52"),
        "depth_lit": "#455487",
    },
}

# 低方跟的前掌承托和跟窝回升；鞋口、白袜、足床分别参与足腔测量。
ART_LAST_FIT = {
    "shells": ("sock_silk_", "mj_upper_", "mj_bed_"),
    "ankle": (113., 166.),
    "shin_mm": {
        "levels": (74, 95, 114, 142, 180, 230, 280, 331, 370, 408),
        "lift": (42, (142, 42, 37), (331, 25, 5, 1), (408, 0, 0)),
        "backward": (0, (142, 0), (280, 1.5, 1), (408, 0, 0)),
        "width_pct": (96, (114, 96), (180, 99, 100)),
        "depth_pct": (95, (114, 95), (180, 99, 100)),
    },
    "insole_mm": {
        "forward": (-52, -36, -20, 0, 18, 34, 50, 64, 78, 94, 110, 130, 150, 166, 178),
        "axis_x": (48, (20, 48), (110, 48, 50, 51), (178, 52, 53)),
        "axis_y": (58, (0, 46, 31, 17), (78, -6, -22, -42), (178, -69, -98, -122)),
        "height": (65, (-20, 64, 63), (18, 63, 60, 54), (94, 43, 21, 20),
                   (130, 19, 19), (178, 19, 23)),
        "height_step": .5,
        "width_pct": (90, (18, 93, 89), (94, 85, 74, 75), (178, 76, 72)),
        "lean_pct": (5, (-20, 7, 9), (45, 14, 19, 19), (105, 19, 6, 2), (150, 0, 0)),
        "depth_pct": (81, (18, 83, 86), (78, 79, 80), (126, 84, 91), (178, 95)),
    },
    "toe_sweep": .006,
    "core": ((50, -117, 32), (51, -88, 33), (51, -63, 40), (50, -42, 54),
             (49, -17, 76), (48, 4, 97), (48, 14, 131), (49, 16, 161), (50, 17, 225)),
}
