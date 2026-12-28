"""制作空间（米）内的头面形变。输入是绝对点位，不含姿态、身高或胖瘦。"""
from __future__ import annotations

import numpy as np

from common import catmull, controls, design


def _anchors():
    """眼轴、眼裂半宽和口缝高度。贴绘表只有纵向基准用米。"""
    if design.volumetric():
        eye = design.section("face_v8")
        return eye["eye_x"], eye["eye_z"], eye["eye_half"], eye["mouth_z"]

    paint = design.section("facedraw")
    x, z, dy, scale = paint["placement"]
    rim = paint["contours"]["margin"][0]
    half = .5 * (rim[-1][0] - rim[0][0]) * scale * paint["shaping"][3]
    mouth = z + (paint["mouth_y"] + paint["feature_dy"]) / 1000.
    return x / 1000., z + dy / 1000., half / 1000., mouth


def _jaw_landmarks(head):
    chin = head["width"][0][0] + head["chin_lift"][0]
    return chin, max(w for _, w in head["width"]), head["ear"]["anchor"][1]


def _contour(out, rest, shape, sharpness, fullness, eye, mouth, head, between):
    """在静息截面一次合成颧弓、下颌和颊垫，避免后一个遮罩采到已扩宽的点。"""
    ease = catmull.smoothstep
    x, y, z = rest
    chin, width, hinge = _jaw_landmarks(head)
    height, depth = eye - chin, mouth - chin
    lateral = np.abs(x) / width
    front = ease(hinge, -.45 * width, y)
    follow = ease(head["neck"]["to_head"][0], chin, z)
    follow *= ease(1.65, .86, lateral) * ease(hinge + .74 * width, hinge, y)
    side = ease(.24, .62, lateral)

    # 颞侧至颏底只有一条缓变的收放曲线，最宽处跟随颧弓而不是口角。
    # 侧面以耳座为界，不让沿颌缘迅速后退的深度再截断收颌曲线。
    temple = ease(.59, .99, lateral) * ease(eye + .66 * height, mouth, z)
    angle = ease(eye + .10 * height, chin - .17 * height, z)
    tip = ease(mouth - .24 * depth, chin - .10 * depth, z)
    arc = side * angle + (1. - side) * tip
    bone = shape * follow
    jaw = sharpness * (1. - .26 * max(0., -shape * sharpness))
    jaw *= ease(chin - .46 * depth, chin, z) * ease(1.36, .88, lateral)
    jaw *= ease(hinge + .85 * width, hinge + .12 * width, y) * ease(-1.55 * width, -1.10 * width, y)
    breadth = bone * (.022 * temple + .050 * arc) - jaw * .079 * arc

    # 软组织主要向前充盈；颧外侧较高，向内避开唇床与下睑。
    span = eye - mouth
    pad = ease(chin - .26 * depth, mouth + .55 * span, z)
    pad *= ease(eye + .32 * span - .50 * span * front, mouth - .16 * span, z)
    pad *= ease(.27, .62, lateral) * ease(1.32, .90, lateral)
    pad *= ease(hinge + .58 * width, hinge - .12 * width, y) * ease(-1.50 * width, -width, y)
    volume = fullness * pad
    breadth += .035 * volume * (1. - .26 * max(0., shape * fullness))
    # Leave a continuous tangent between the cheek and the chin. The lower
    # silhouette must not expand faster than the zygomatic arch above it.
    bow = ease(chin + .12*height, chin + .59*height, z)
    breadth *= .62 + .38 * bow
    out[:, 0] += x * breadth

    # 口袋和牙舌一起平移；圆脸的口床抬升与缩中庭共享同一条过渡。
    point = jaw * depth * tip * ease(.76, .23, lateral) * ease(-.04 * width, -.55 * width, y)
    travel = height * front * bone * ease(.99, .28, lateral)
    out[:, 2] += travel * (.017 * (1. - between) + .022 * tip) - .060 * point
    out[:, 1] += travel * (.011 * tip * (1. - side) - .009 * angle * side) - .035 * point
    out[:, 1] -= .031 * width * volume * front


def _eye_transition(rest, cx, eye, half, mouth):
    """同一静息坐标划分眼座与口床；口角以外可借用整片面颊渐变。"""
    x, _, z = rest
    outer = catmull.smoothstep(.42 * cx, .96 * cx, np.abs(x))
    bed = mouth + (.20 - .72 * outer) * (eye - mouth)
    rim = eye - (.32 + .46 * outer) * half
    return catmull.smoothstep(bed, rim, z), rim


def _orbits(out, rest, params, cx, cz, half, between, rim, *, hair):
    """眼白开口和虹膜共用同一眼轴，不能按各个物件的包围盒分别缩放。"""
    ease = catmull.smoothstep
    x, y, z = rest
    ax = np.abs(x)
    side = np.sign(x)
    shift = cx * (params.eye_spacing - 1.)
    grow = params.eye_size - 1.
    front = ease(.15 * cx, -.9 * cx, y)

    if hair:
        # 只让靠外眦的鬓束随眼尾略微收让，发旋和额心不跟随局部眼睑。
        fringe = ease(.66 * cx, 1.55 * cx, ax) * ease(3.30 * cx, 1.72 * cx, ax)
        fringe *= ease(cz - 1.7 * cx, cz - .5 * half, z) * ease(cz + 2. * cx, cz + half, z)
        out[:, 0] += .44 * side * (shift + grow * half) * front * fringe
        return

    # 睑内严格仿射。越过睑缘后以同斜率接入有界力臂，避免越远离眼轴，
    # 缓出时反而要在越短的皮肤上追回更大的眼高和旋转位移。
    below = np.maximum(rim - z, 0.)
    above = np.maximum(z - cz - half, 0.)
    v = z - cz + below**2 / (below + .32 * half) - above**2 / (above + .32 * half)
    socket = front * ease(0., .60 * cx, ax) * ease(2.23 * cx, cx + .83 * half, ax)
    seat = socket * ease(cz + 2.05 * cx, cz + 1.25 * half, z)
    across = seat * (shift + grow * (ax - cx))
    aperture = socket * ease(cz + 2.35 * half, cz + .90 * half, z)
    lift = v * (grow * seat + params.eye_size * (params.eye_aspect - 1.) * aperture)

    if params.eye_tilt:
        # 瞳芯不转；内眦轻随，外眦与睫翼同向，止于眉弓。
        radius = np.hypot(ax - cx, z - cz) / half
        angle = .16 * params.eye_tilt * ease(.30, .95, radius)
        angle *= ease(.20 * cx, .84 * cx, ax) * ease(2.38 * cx, cx + 1.55 * half, ax)
        angle *= ease(cz + 2.15 * half, cz + .90 * half, z) * ease(.15 * cx, -.56 * cx, y)
        u, v = ax + across - (cx + shift), v + lift
        sine, cos_delta = np.sin(angle), np.cos(angle) - 1.
        across += cos_delta * u - sine * v
        lift += sine * u + cos_delta * v

    # 扩眼、改眼高、眼尾旋转合成后仅缓出一次，不再逐层压缩下睑。
    across *= between
    lift *= between
    out[:, 0] += side * across
    out[:, 2] += lift
    if design.volumetric():
        # 沿光学承托面的倾角移动，保持相同投影处的层距、虹膜凹度和闭眼埋深。
        _, _, slope_x, slope_z, _ = design.section("face_v8")["orbit"]
        out[:, 1] += slope_x * across + slope_z * lift


def _midface(out, rest, ratio, cx, eye, mouth, head, between):
    """用原始眼口跨度重分配中庭，不在缩放后的下睑处二次取样。"""
    ease = catmull.smoothstep
    x, y, z = rest
    chin, width, _ = _jaw_landmarks(head)
    span = eye - mouth
    jaw = mouth - chin
    front = ease(0., -.52 * cx, y) * ease(-1.70 * width, -1.20 * width, y)
    # Fade out at the mandibular edge: the corner of the jaw does not rise with the mouth.
    front *= ease(.99 * width, .38 * width, np.abs(x))
    front *= ease(chin + .08 * jaw, mouth - .15 * jaw, z) * ease(eye + 1.95 * span, eye + .85 * span, z)
    out[:, 2] += ratio * span * front * (.152 * between - .063)


def warp(points, params: controls.Params, *, region: str = "face") -> np.ndarray:
    """逐点返回新的 N×3 坐标；Basis、各键及贴绘画布都从各自原位调用一次。

    face（含口腔、耳）与 optic.L/R 在相同位置严格同动，+X 为本人左侧。
    hair 跟颊颞和鬓束，neck 仅跟轮廓。始终保留原点序和 UV 对应。
    """
    if region not in ("face", "optic.L", "optic.R", "hair", "neck"):
        raise ValueError(f"未知头面分区：{region}")
    out = np.array(points, dtype=float, order="C", copy=True)
    if not params.sculpt or not len(out):
        return out

    cx, cz, half, mouth = _anchors()
    head = design.section("head")
    shape = {"round": 1., "standard": 0., "long": -1.}[params.face_shape]
    rest = out.T.copy()
    between, rim = _eye_transition(rest, cx, cz, half, mouth)
    sharpness = 0. if region == "neck" else params.jaw_sharpness
    fullness = 0. if region == "neck" else params.cheek_fullness
    if shape or sharpness or fullness:
        _contour(out, rest, shape, sharpness, fullness, cz, mouth, head, between)
    if region == "neck":
        return out

    resize = params.eye_size != 1. or params.eye_spacing != 1.
    reshape = params.eye_aspect != 1. or params.eye_tilt != 0.
    if resize or (reshape and region != "hair"):
        _orbits(out, rest, params, cx, cz, half, between, rim, hair=region == "hair")
    if params.midface_ratio:
        _midface(out, rest, params.midface_ratio, cx, cz, mouth, head, between)
    return out
