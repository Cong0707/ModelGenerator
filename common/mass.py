"""在精修后的米制静息空间调围度。+X 为左，-Y 为前，先于姿态和身段。

不从当前物件估计中心或半径。接缝两边、各层衣片、发束、关节和链节点
即使分批传入，也按同一位置取同一个位移。
"""
from __future__ import annotations

from math import tanh

import numpy as np

from common import controls, design
from common.catmull import smoothstep as _ease


class _Volume:
    """先合成整体和局部需求，再按部位软限幅；中性点两侧有同一切线。"""
    def __init__(self, p: controls.Params):
        w = p.weight * (.83 + .19 * p.weight)
        self.bulk = tanh(w)
        self.shoulder = .022 * tanh(.46 * w + .93 * p.shoulder_width)
        self.ribs = tanh(.84 * w + .94 * p.ribcage_width)
        self.bust = tanh(.69 * w + .93 * p.bust_size)
        self.lift = tanh(p.bust_perk)
        self.waist = tanh(.93 * w - .96 * p.waist_cinch)
        self.hip = tanh(.95 * w + .96 * p.hip_width)
        self.seat = tanh(.88 * w + 1.04 * p.glute_fullness)
        self.thigh = tanh(.86 * w + .91 * p.thigh_fullness)
        self.calf = tanh(.67 * w + .87 * p.calf_shape)
        self.arm = tanh(.81 * w + .92 * p.arm_softness)


def _mix(a, b, t):
    return a + (b - a) * t


def _reach(d, span):
    """贴身处随截面伸展，离体的裙摆、袖摆不按离轴距离无限放大。"""
    return d / (1. + (d / span)**4)**.25


def _trunk(p, bones, q):
    x, y, z = p.T
    lumbar, ribs = bones["spine"]
    collar = bones["chest"][1]
    hip = bones["thigh.L"][0, 2]
    waist = design.section("body")["navel"]["centre"]
    _, _, chest, _, span, _ = design.section("top_geo")["bust"]

    # 骨盆、腰、肋弓分别给出横向收放，交接处只插值，不叠三层膨胀。
    belt = _ease(hip - .018, waist + .006, z)
    thorax = _ease(waist - .020, chest - .020, z)
    # 锁骨处只交给肩带展开，避免调肋宽时颈根也按同一比例变粗。
    cage = _ease(collar[2], chest + .5 * span, z)
    middle = .190 * q.waist + .020 * (q.hip + q.ribs)
    side = _mix(.225 * q.hip, middle, belt)
    side = _mix(side, (.207 * q.ribs + .034 * q.bust) * cage, thorax)
    dx = _reach(x, .165) * side

    # 前后分开处理。上背随胸廓，腰后保留内收；下腹的重心低于侧腰。
    axis = _mix(lumbar[1], ribs[1], _ease(lumbar[2], ribs[2], z))
    axis = _mix(axis, collar[1], _ease(ribs[2], collar[2], z))
    d = y - axis
    front = _ease(.004, .072, -d)
    rear = _ease(.006, .065, d)
    flank = belt * (1. - thorax)
    fore = .110 * q.bulk + .083 * q.waist * flank
    scapula = thorax * _ease(collar[2] + .024, chest + span, z)
    back = .048 * q.bulk + .057 * q.waist * flank + .111 * q.bulk * scapula
    dy = _reach(d, .117) * _mix(back, fore, _ease(.027, -.025, d))
    belly = front * np.exp(-((z - waist + .070) / .103)**2)
    dy -= (.006 * q.bulk + .001 * q.waist) * belly
    dz = -.004 * q.bulk * belly

    # 上衣前幅：围度主要沿前向，重心则移动整段弧面，肩带和脊柱不跟着升降。
    t = (z - chest) / (1.95 * span)
    panel = front * np.exp(-t*t)
    dy -= panel * (.019 * q.bust * (.82 + .27 * q.bust) + .008 * q.lift * t)
    dz += panel * (.016 * q.lift - .003 * q.bust)

    # 臀峰在髋轴下方。纵深不与横宽相乘，向下交给腿后的斜折转。
    seat = rear * (1. - _ease(hip - .026, waist - .012, z)) * q.seat
    dy += _reach(d, .125) * (.200 + .033 * q.seat) * seat
    dz -= .005 * seat
    return np.column_stack((dx, dy, dz))


def _legs(p, trunk, bones, q):
    x, y, z = p.T
    hip, knee = bones["thigh.L"]
    ankle = bones["shin.L"][1]
    shin = (z - ankle[2]) / (knee[2] - ankle[2])
    thigh = (z - knee[2]) / (hip[2] - knee[2])

    # 膝下严格沿精修小腿的胫骨轴，膝上才转到股部的前后、左右两条引导线。
    body = design.section("body")
    levels, fore, back = np.asarray(design.section("legs_v8")["profile"], float).T
    tx = np.interp(z, body["leg_cx_z"], body["leg_cx_v"])
    ty = np.interp(z, body["leg_cy_z"], body["leg_cy_v"])
    ty += .0005 * np.interp(1000. * z, levels, fore + back)
    upper = _ease(.12, .44, thigh)
    cx = _mix(_mix(ankle[0], knee[0], shin), tx, upper)
    cy = _mix(_mix(ankle[1], knee[1], shin), ty, upper)
    # 在两腿之间连续交换参考轴，固定中线，保留内侧的裤缝间距。
    side = 2. * _ease(-.61 * cx, .61 * cx, x) - 1.
    lateral, depth = x - side * cx, y - cy

    # 肌腹峰区用恒定倍率，不再用另一个钟形叠出次峰。胫前只略随动。
    heel = _ease(.14, .58, shin)
    patella = _ease(.73, .98, shin)
    joint = .037 * q.bulk + .044 * q.calf
    sx = q.calf * (.152 + .055 * q.calf)
    sy = q.calf * _mix(.043, .218 + .048 * q.calf, _ease(-.012, .031, depth))
    sx = _mix(sx * heel, joint, patella)
    sy = _mix(sy * heel, joint, patella)

    # 大腿前弧略早于后侧展开，髋宽带动近端股骨而非等量平移至膝踝。
    front = _ease(.017, -.040, depth)
    sx = _mix(sx, .240 * q.thigh, _ease(.00, .55, thigh))
    sy = _mix(sy, (.179 + .068 * front) * q.thigh, _ease(.00, .62 - .13 * front, thigh))
    dx = sx * _reach(lateral, .089) + .203 * q.hip * cx * side * _ease(.0, .97, thigh)
    dy = sy * _reach(depth, .092)
    leg = np.column_stack((dx, dy, np.zeros_like(z)))

    # 远离双腿的垂片沿臀部下垂，不把膝盖形状印到外层。
    free = _ease(.079, .154, np.hypot(lateral, depth))
    fall = np.column_stack((.211 * q.hip * _reach(x, .165),
                            .155 * q.bulk * _reach(y - hip[1], .120), np.zeros_like(z)))
    leg = _mix(leg, fall * _ease(-.65, .84, thigh)[:, None], free[:, None])

    # 侧面用长弧衔接。后方从内向外略升，饱满时下缘较明确，平直时放长。
    crease = hip[2] - .110 + .015 * _ease(.0, .122, np.abs(x))
    span = .101 - .009 * q.seat
    saddle = _ease(crease - span, crease + span, z)
    join = _mix(_ease(.54, .96, thigh), saddle, _ease(.009, .062, depth))
    return _mix(leg, trunk, join[:, None])


def _section(p, start, axis):
    v = p - start
    along = (v @ axis) / (axis @ axis)
    return along, v - along[:, None] * axis


def _upper_section(p, pivot, axis, normal, rails):
    """肩帽各圈取内外缘中点，再接上臂导轨；相对肱骨的内弓不是额外肉厚。"""
    u, radial = _section(p, pivot, axis)
    _, xo, zo, xi, zi, yc, _ = np.asarray(rails["cap"], float).T
    centre = .001 * np.column_stack(((xo + xi) * .5, yc, (zo + zi) * .5))
    along, offset = _section(centre, pivot, axis)
    _, t, bow, _, _ = np.asarray(rails["arm"], float).T
    stations = np.concatenate((along, t))
    sample = np.clip(u, 0., 1.)
    inset = np.interp(sample, stations, np.concatenate((offset @ normal, .001 * bow)))
    radial -= inset[:, None] * normal
    radial[:, 1] -= np.interp(sample, stations, np.concatenate((offset[:, 1], np.zeros_like(t))))
    return u, radial


def _arms(p, trunk, bones, q):
    rails = design.section("shoulders_v8")
    pivot = .001 * np.asarray(rails["pivot"], float)
    elbow, wrist = bones["forearm.L"]
    axis = elbow - pivot
    normal = np.array((-axis[2], 0., axis[0]))
    normal /= np.linalg.norm(normal)
    sign = np.sign(p[:, 0])
    local = p.copy()
    local[:, 0] *= sign
    x, _, z = local.T
    u, upper = _upper_section(local, pivot, axis, normal, rails)
    v, fore = _section(local, elbow, wrist - elbow)
    bend = _ease(-.14, .14, v)
    radial = _mix(upper, fore, bend[:, None])

    # 腋下的分界跟随弯曲实轴，越过肘后包住整个掌指区。只看静息位置，
    # 不区分袖片和躯干是否同一物件，也不在肩下按水平切面换场。
    across = radial @ normal
    room = .044 * _ease(.40, .86, u) + .035 * _ease(.25, 1., v)
    sleeve = _ease(-.070, .0, across + room) * _ease(.035, pivot[0] - .012, x)
    sleeve *= _ease(.140, .058, np.abs(radial[:, 1])) * _ease(.186, .098, across)
    sleeve *= _ease(wrist[2] - .230, wrist[2] - .171, z)

    # 肩宽沿锁骨展开，到肩轴成为平移；整臂、袖口和手指等量跟随。
    root = bones["shoulder.L"][0, 0]
    yoke = _ease(root, pivot[0], x) * _ease(bones["chest"][0, 2] + .050, pivot[2], z)
    trunk[:, 0] = _mix(trunk[:, 0], sign * q.shoulder, yoke)

    # 后臂的厚度铺成长弧，肘尖减量；前臂由同一倍率起步，腕前收净。
    rear = _ease(-.012, .030, radial[:, 1])
    muscle = _ease(.0, .37, u) * _ease(1., .53, u)
    a = .076 * _ease(.0, .32, u) + (.112 + .062 * rear) * muscle
    b = (.076 + .065 * _ease(.0, .29, v)) * _ease(.97, .38, v)
    gain = q.arm * _mix(a, b, bend)
    arm = gain[:, None] * _reach(radial, .066)
    arm[:, 0] = sign * (arm[:, 0] + q.shoulder)
    return _mix(trunk, arm, sleeve[:, None])


def warp(points, params: controls.Params, *, region: str = "surface") -> np.ndarray:
    """返回独立的 N×3 米制坐标。region 只校验调用协议，不用于切换形变场。"""
    if region not in ("surface", "joint", "hair", "leg.L", "leg.R", "foot.L", "foot.R",
                      "arm.L", "arm.R", "hand.L", "hand.R"):
        raise ValueError(f"未知体型分区：{region}")
    out = np.array(points, dtype=float, copy=True, order="C")
    if out.ndim != 2 or out.shape[1] != 3:
        raise ValueError("体型变换需要 N×3 米制绑定坐标")
    if not params.volume or not len(out):
        return out

    bones = {name: np.asarray((a, b), float) for name, _, a, b in design.section("rig")["BASE"]}
    neck = bones["neck"][1, 2] - .030
    active = (out[:, 2] > bones["shin.L"][1, 2]) & (out[:, 2] < neck)
    if not np.any(active):
        return out

    p = out[active]
    q = _Volume(params)
    delta = _trunk(p, bones, q)
    legs = p[:, 2] < bones["thigh.L"][0, 2] + .016
    if np.any(legs):
        delta[legs] = _legs(p[legs], delta[legs], bones, q)
    arms = (p[:, 2] > bones["forearm.L"][1, 2] - .230) & (np.abs(p[:, 0]) > bones["shoulder.L"][0, 0])
    if np.any(arms):
        delta[arms] = _arms(p[arms], delta[arms], bones, q)
    fade = _ease(neck, bones["chest"][1, 2] + .019, p[:, 2])
    out[active] = p + fade[:, None] * delta
    return out
