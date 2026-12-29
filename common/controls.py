"""只在这里定义调形范围。角色配方与命令行共用同一个不可变对象。"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from math import isfinite


FACE_SHAPES = ("round", "standard", "long")
SKIN_TONES = ("original", "porcelain", "warm", "natural", "tan")
OUTFITS = ("full", "underwear")
WEIGHTS = {"thin": -1., "slim": -1., "standard": 0., "full": 1., "curvy": 1.,
           "纤细": -1., "标准": 0., "丰润": 1.}
CIRCUMFERENCE = ("weight", "bust_size", "bust_perk", "waist_cinch", "hip_width", "glute_fullness",
                 "shoulder_width", "ribcage_width", "thigh_fullness", "calf_shape", "arm_softness")
PROPORTION = ("height", "head_ratio", "neck_length", "neck_slim", "leg_ratio")
POSTURE = ("shoulder_slope", "waist_height", "pelvis_tilt", "chest_posture")
CRANIUM = ("skull_width", "skull_depth", "skull_roundness", "ear_size", "ear_flare")
FEATURES = ("face_shape", "jaw_sharpness", "midface_ratio", "cheek_fullness",
            "eye_size", "eye_aspect", "eye_spacing", "eye_tilt")
SIGNED = {
    "neck_length": "颈长", "neck_slim": "颈部纤细度", "shoulder_width": "肩宽",
    "shoulder_slope": "肩斜，负溜肩正平肩", "ribcage_width": "胸廓宽度",
    "waist_height": "腰线位置，正值上移", "leg_ratio": "腿躯比",
    "pelvis_tilt": "骨盆前倾与腰窝弧度", "chest_posture": "胸椎和展肩程度",
    "weight": "整体体量（也可填 thin / standard / full）",
    "bust_size": "上胸围度", "bust_perk": "上胸体量重心，正值上移",
    "waist_cinch": "收腰程度，负直正收", "hip_width": "骨盆横宽",
    "glute_fullness": "臀部纵深", "thigh_fullness": "大腿围度",
    "calf_shape": "小腿轮廓", "arm_softness": "手臂软组织厚度",
    "jaw_sharpness": "下颌收窄度", "midface_ratio": "中庭长度",
    "cheek_fullness": "脸颊饱满度", "eye_tilt": "眼尾方向，负垂正挑",
    "skull_width": "颅宽", "skull_depth": "枕部纵深", "skull_roundness": "颅顶圆度",
    "ear_size": "耳廓尺寸", "ear_flare": "耳轮外展角",
}
LIMITS = {"height": (1.48, 1.82), "head_ratio": (.85, 1.18), "head_units": (5.5, 9.2),
          "head_pivot": (0., 1.5), "eye_size": (.78, 1.22),
          "eye_aspect": (.75, 1.25), "eye_spacing": (.82, 1.18),
          **{key: (-1., 1.) for key in SIGNED}}


@dataclass(frozen=True, slots=True)
class Params:
    """站高按米，倍率以 1 为基准，其他解剖量按 -1..1 连续变化。"""
    # 1 · 骨架。头部倍率越大，头占站高的比例越高。
    height: float = 1.70
    head_units: float = 7.08  # 画稿中性头身数，不计鞋和附加物；每套设计只定一次。
    head_pivot: float = .44  # 沿头骨的缩放锚点：0 为颈端、1 为颅顶，可锁在发冠附近。
    head_ratio: float = 1.
    neck_length: float = 0.
    neck_slim: float = 0.
    shoulder_width: float = 0.
    shoulder_slope: float = 0.
    ribcage_width: float = 0.
    waist_height: float = 0.
    leg_ratio: float = 0.

    # 2 · 站姿。0 为自然脊柱曲线，并非垂直轴。
    pelvis_tilt: float = 0.
    chest_posture: float = 0.

    # 3 · 软组织。收腰的正方向是更细，髋宽与臀部后向深度互相独立。
    weight: float = 0.
    bust_size: float = 0.
    bust_perk: float = 0.
    waist_cinch: float = 0.
    hip_width: float = 0.
    glute_fullness: float = 0.
    thigh_fullness: float = 0.
    calf_shape: float = 0.
    arm_softness: float = 0.

    # 4 · 头颅、耳廓、轮廓与实际眼裂。
    skull_width: float = 0.
    skull_depth: float = 0.
    skull_roundness: float = 0.
    ear_size: float = 0.
    ear_flare: float = 0.
    face_shape: str = "standard"
    jaw_sharpness: float = 0.
    midface_ratio: float = 0.
    cheek_fullness: float = 0.
    eye_size: float = 1.
    eye_aspect: float = 1.
    eye_spacing: float = 1.
    eye_tilt: float = 0.

    skin_tone: str = "original"
    outfit: str = "full"
    hair: bool = True

    def __post_init__(self):
        for key, (lo, hi) in LIMITS.items():
            v = getattr(self, key)
            if type(v) not in (int, float) or not isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"{key} 应为 {lo} 到 {hi} 之间的数，收到 {v!r}")
        for key, options in (("face_shape", FACE_SHAPES), ("skin_tone", SKIN_TONES), ("outfit", OUTFITS)):
            if getattr(self, key) not in options:
                raise ValueError(f"{key} 只支持 {options}")
        if type(self.hair) is not bool:
            raise ValueError("hair 应为 True 或 False")

    @property
    def sculpt(self):
        return (self.face_shape != "standard" or self.jaw_sharpness != 0. or self.midface_ratio != 0.
                or self.cheek_fullness != 0. or self.eye_tilt != 0. or self.eye_size != 1.
                or self.eye_spacing != 1. or self.eye_aspect != 1.)

    @property
    def cranium(self):
        return any(getattr(self, k) for k in CRANIUM)

    @property
    def volume(self):
        return any(getattr(self, k) for k in CIRCUMFERENCE)

    @property
    def posture(self):
        return any(getattr(self, k) for k in POSTURE)

    @property
    def proportions(self):
        return (self.height != 1.70 or self.head_ratio != 1. or self.leg_ratio != 0.
                or self.neck_length != 0. or self.neck_slim != 0.)

    @property
    def reshape(self):
        return self.sculpt or self.cranium or self.volume or self.posture or self.proportions

    def changed(self, previous, keys):
        return any(getattr(self, k) != getattr(previous, k) for k in keys)


def _weight(token):
    token = token.casefold()
    return WEIGHTS[token] if token in WEIGHTS else float(token)


def arguments(parser):
    g = parser.add_argument_group("共享公模 · 显式传入项覆盖 Python 配方")
    g.add_argument("--height", type=float, help="站高 1.48–1.82 米，脚底至头顶，不计头发")
    g.add_argument("--head-units", type=float, help="中性画稿头身数 5.5–9.2；数值越大头越小")
    g.add_argument("--head-pivot", type=float, help="缩放锚点，沿颅骨根端至颅顶，0–1.5")
    g.add_argument("--head-ratio", type=float, help="头部比例 0.85–1.18，默认 1")
    for key, note in SIGNED.items():
        g.add_argument("--" + key.replace("_", "-"), type=_weight if key == "weight" else float,
                       help=note + "，范围 -1..1")
    g.add_argument("--eye-size", type=float, help="眼睛倍率 0.78–1.22")
    g.add_argument("--eye-aspect", type=float, help="眼裂高宽倍率 0.75–1.25")
    g.add_argument("--eye-spacing", type=float, help="眼距倍率 0.82–1.18")
    g.add_argument("--face-shape", choices=FACE_SHAPES, help="圆润 / 标准 / 瘦长")
    g.add_argument("--skin-tone", choices=SKIN_TONES, help="原设 / 冷白 / 暖白 / 自然暖黄 / 小麦")
    clothes = g.add_mutually_exclusive_group()
    clothes.add_argument("--outfit", choices=OUTFITS)
    clothes.add_argument("--undress", "--base-body", dest="outfit", action="store_const",
                         const="underwear", help="仅保留运动背心和高腰打底短裤，赤足，无饰品")
    hair = g.add_mutually_exclusive_group()
    hair.add_argument("--no-hair", "--hide-hair", dest="hair", action="store_false", default=None)
    hair.add_argument("--hair", dest="hair", action="store_true", default=None)
    g.add_argument("--bald-head", action="store_true", help="先单独拍无发头型、耳部与头颈全角度板")
    g.add_argument("--preset", choices=tuple(STYLES), help="选择骨相、站姿、体量和面部的组合；单项覆盖优先")
    g.add_argument("--matrix", nargs="?", const="all", choices=("styles", "all", "seams", "fit"),
                   help="styles 六型，seams 运动装接缝与动作，fit 加拍分档和四肢；不指定则拍全套形态板")
    g.add_argument("--inside", action="store_true", help="仅重开成装并隐藏外装集合，追加衣内三视")


def overrides(args):
    values = dict(STYLES[args.preset]) if args.preset else {}
    values.update({f.name: getattr(args, f.name) for f in fields(Params) if getattr(args, f.name) is not None})
    if args.bald_head or args.matrix:
        if args.hair is True or args.outfit == "full":
            raise ValueError("头型与参数板在无发打底条件下拍摄，请去掉 --hair 或 --outfit full")
        values.update(hair=False, outfit="underwear")
    return values


def resolve(spec, changes, matrix):
    base = spec.get("controls", Params())
    if matrix and changes.get("outfit") == "full":
        raise ValueError("--matrix 用运动打底测量，请勿同时指定 --outfit full")
    if matrix:
        changes = dict(changes, outfit="underwear", hair=False)
    return replace(base, **changes)


def take(spec, params):
    """成装、打底及临时试衣分开；不覆盖原作或相同角色的标准打底。"""
    base = spec.get("controls", Params())
    if params == base and params.outfit == "full":
        return ""
    outfit = params.outfit
    if params == replace(base, outfit=outfit):
        return outfit
    tag = [outfit]
    for f in fields(params):
        key, val = f.name, getattr(params, f.name)
        if key != "outfit" and val != getattr(base, key):
            tag.append(f"{key}_{val}")
    name = "_".join(tag).replace("-", "m").replace(".", "p").replace("+", "p")
    if len(name) > 110:
        from hashlib import sha256
        return outfit + "_" + sha256(name.encode("ascii")).hexdigest()[:16]
    return name


# 同一成年人台的六组比例起点；不切换模型、姿势库或艺术资源。
STYLE_LABELS = ("娇小柔和", "轻盈甜美", "高挑清冷", "沙漏曲线", "梨形下重心", "修长运动")


# 每列是一种比例组合。除身高（米）与枚举外，全是 Params 的无量纲系数。
def _columns(names, rows):
    """空格沿用当前配方。按参数轴并排，便于审阅同一旋钮的不同量级。"""
    table = {key: {} for key in names}
    for axis, *values in rows:
        for name, value in zip(names, values, strict=True):
            if value is not None:
                table[name][axis] = value
    for overrides in table.values():
        Params(**overrides)
    return table


STYLES = _columns(("petite", "soft", "tall", "hourglass", "pear", "athletic"), (
    # 解剖量                   娇小        轻盈        高挑        沙漏        梨形        运动
    ("height",                    1.50,       1.62,       1.78,       1.70,       1.59,       1.75),
    ("head_ratio",                1.16,       1.06,        .93,        .98,       1.04,        .95),
    ("leg_ratio",                 -.77,        .03,        .85,       None,       -.42,        .60),
    ("neck_length",               -.78,       -.24,        .82,       None,       -.18,       None),
    ("neck_slim",                  .68,        .48,        .74,       None,       None,       -.36),
    ("shoulder_width",            -.76,       -.36,        .45,        .29,       -.59,        .93),
    ("shoulder_slope",            -.88,       -.38,        .86,       None,       -.41,        .91),
    ("ribcage_width",             -.62,       -.34,       None,        .20,       -.65,        .62),
    ("chest_posture",             -.46,       None,        .58,        .52,       None,        .83),
    ("waist_height",              -.56,       None,        .61,        .20,       -.36,        .39),
    ("weight",                    -.50,       -.27,       -.66,        .62,        .22,       -.08),
    ("bust_size",                 -.77,       -.18,       None,        .78,       -.66,       -.24),
    ("waist_cinch",               -.74,        .25,        .31,        .94,        .35,        .37),
    ("hip_width",                 -.63,       None,       -.23,        .68,        .97,        .02),
    ("glute_fullness",            -.35,       None,       None,        .84,        .73,        .39),
    ("arm_softness",              -.32,       None,       -.58,        .28,       -.42,        .42),
    ("thigh_fullness",            -.25,        .54,       -.55,        .51,        .96,        .52),
    ("calf_shape",                -.44,        .12,       -.48,        .12,        .34,        .78),
    ("skull_roundness",            .72,        .30,       None,       None,       None,       None),
    ("skull_width",                .22,       None,       -.27,       None,        .26,       None),
    ("ear_size",                  -.16,       None,       None,       None,       None,       None),
    ("face_shape",             "round",    "round",     "long",       None,       None,       None),
    ("cheek_fullness",             .56,        .32,       None,        .22,        .53,       None),
    ("midface_ratio",             -.78,       -.40,        .68,       None,       None,        .46),
    ("jaw_sharpness",             -.60,       None,        .52,        .18,       -.65,        .21),
    ("eye_size",                  1.10,       1.07,        .91,       None,       None,        .95),
    ("eye_aspect",                1.19,       1.05,        .80,        .92,       1.12,        .88),
    ("eye_spacing",                .96,       1.03,        .95,       None,       1.09,       None),
    ("eye_tilt",                  -.55,       -.18,        .72,       None,       -.36,        .47),
    ("skin_tone",          "porcelain",     "warm","porcelain",  "natural",     "warm",      "tan"),
    ("pelvis_tilt",               None,        .16,       None,        .83,        .46,        .19),
    ("bust_perk",                 None,       None,       None,        .38,       None,       None),
    ("skull_depth",               None,       None,       None,        .18,       None,        .26),
))


COMBINATIONS = _columns(("娇小丰润", "高挑纤细", "细腰宽胯", "宽肩长腿"), (
    ("height",          1.58, 1.76, 1.70, 1.82),
    ("head_ratio",      1.06, None, None, None),
    ("weight",           .78, -.83, None, None),
    ("leg_ratio",       None,  .72, None,  .85),
    ("waist_cinch",      .45, None,  .85, None),
    ("hip_width",        .36, None,  .82, None),
    ("neck_length",     None,  .68, None, None),
    ("glute_fullness",  None, None,  .42, None),
    ("shoulder_width",  None, None, None,  .83),
    ("calf_shape",      None, None, None,  .54),
))

NECK_STUDIES = _columns(("短颈", "长颈", "下限组合", "上限组合"), (
    ("height",          1.52, 1.78, 1.48, 1.82),
    ("head_ratio",      1.12,  .90, 1.18,  .85),
    ("neck_length",     -.50,  .70,  -1.,   1.),
    ("neck_slim",       None, None,   1.,  -1.),
    ("shoulder_width",  None, None, -.72,  .78),
    ("shoulder_slope",  None, None, -.86,  .80),
    ("midface_ratio",   None, None,  -1.,  .85),
    ("cheek_fullness",  None, None,  .76, None),
    ("jaw_sharpness",   None, None, -.79,  .64),
    ("face_shape",      None, None, "round", "long"),
))
