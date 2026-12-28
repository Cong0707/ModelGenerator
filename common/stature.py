"""静息空间的相对身段（米）。不在这里落脚或按目标站高整体缩放。"""
from __future__ import annotations

import numpy as np

from . import design
from .catmull import smoothstep as _ease
from .controls import LIMITS, Params


_NEUTRAL = 1.70
_HEAD_RESPONSE = .65


def head_scale(params: Params) -> float:
    """头部相似变换的倍率；近景视幅还需乘最终的站高标定倍率。"""
    def drive(ratio, height):
        return ratio - 1. - _HEAD_RESPONSE * (height - _NEUTRAL)

    # 站姿负责中性七头身。两端手动和自动量同向叠加时渐缓，
    # 使最大/最小驱动恰好对应 7/5.5 和 7/7.6，中性处斜率仍为 1。
    d = drive(params.head_ratio, params.height)
    short, tall = LIMITS["height"]
    small, large = LIMITS["head_ratio"]
    if d > 0.:
        edge, cap = drive(large, short), 7. / 5.5 - 1.
    else:
        edge, cap = drive(small, tall), 7. / 7.6 - 1.
    return 1. + d / (1. + (d / cap)**2 - (d / edge)**2)**.5


def _frame(height):
    """将不对称身高区间连续映到 -1..1，在中性身高两侧保持同一斜率。"""
    low, high = LIMITS["height"]
    t = (height - low) / (high - low)
    span = (1. - t) * (_NEUTRAL - low) + t * (high - _NEUTRAL)
    return (height - _NEUTRAL) / span


def _span(start, stop, z):
    """骨段中部近线性伸缩，端点位移斜率归零，保留关节附近的原形。"""
    t = np.clip((z - start) / (stop - start), 0., 1.)
    u = 2. * t - 1.
    return t + t * (1. - t) * u * u * u


def _arms(points, move, shoulder, forearm, lift, stretch, breadth):
    """两臂从肩带出发，按上臂、前臂的斜轴延展；腕以下整手平移。"""
    elbow, wrist = forearm
    sx, _, sz = shoulder
    ex, ey, ez = elbow
    wx, _, wz = wrist
    x, _, z = points.T
    zone = (np.abs(x) > sx - .026) & (z < sz) & (z > wz - .32)
    if not np.any(zone):
        return

    x, y, z = points[zone].T
    # 腋下到手腕之间逐渐放开躯干，袖口和袖片无需单独分区。
    fore = _ease(ez, wz, z)
    inner = (1. - fore) * (sx - .026) + fore * (wx - .105)
    axis = ex + (wx - ex) * fore
    share = _ease(inner, axis - .051, np.abs(x)) * _ease(sz, ez + .05, z)
    share *= _ease(wz - .32, wz - .18, z) * _ease(.18, .09, np.abs(y - ey))
    palm = _ease(wz + .05, wz - .045, z)
    share *= _ease(.20, .075, np.abs(x) - axis - .11 * palm)

    upper = _span(sz, ez, z)
    lower = _span(ez, wz + .02, z)
    reach = stretch * (upper[:, None] * (elbow - shoulder) + lower[:, None] * (wrist - elbow))
    reach[:, 0] = (reach[:, 0] + sx * breadth) * np.sign(x)
    reach[:, 2] += lift
    move[zone] += share[:, None] * (reach - move[zone])


def _body(points, bones, leg_ratio, lift, frame):
    hip, knee = (p[2] for p in bones["thigh.L"])
    ankle = bones["shin.L"][1][2]
    shoulder = .001 * np.asarray(design.section("shoulders_v8")["pivot"], float)
    leg, spine = hip - ankle, shoulder[2] - hip

    # 放大头部所需的高度由双腿和脊柱分担；腿长滑杆只在二者间转移长度。
    pelvis = leg * (.027 * frame + .04 * leg_ratio) + .60 * lift
    pelvis /= (1. + (pelvis / (.12 * leg))**4)**.25
    trunk = lift - pelvis
    z = points[:, 2]
    shin = (knee - ankle) / leg
    calf = _span(ankle + .08 * (knee - ankle), knee, z)
    thigh = _span(knee, hip - .10 * (hip - knee), z)
    move = np.zeros_like(points)
    move[:, 2] = pelvis * (shin * calf + (1. - shin) * thigh) + trunk * _span(hip, shoulder[2], z)

    # 肩胯反向微调，膝与踝不横移。臂展兼顾腿和躯干的相对长度。
    breadth = .045 * frame
    waist, ribs = (p[2] for p in bones["spine"])
    seat = _ease(knee, hip, z) * _ease(ribs, waist, z)
    move[:, 0] = points[:, 0] * (breadth * _ease(waist, shoulder[2], z) - .028 * frame * seat)
    stretch = .55 * pelvis / leg + .45 * trunk / spine + .029 * frame
    _arms(points, move, shoulder, np.asarray(bones["forearm.L"], float), lift, stretch, breadth)
    return move


def _neck(points, move, neck, base, crown, gain, length, slim):
    """用颈段接收头部位移和切线；围度只在颈柱周围调整，不收窄领外长发。"""
    low, centre, high = neck["neck"]["levels"]
    axis = neck["yoke"]["axis"]
    band = points[:, 2] > base - .10
    if not np.any(band):
        return
    x, y, z = points[band].T
    # 颈根与肩带同切线，上端与整头等比场同切线。
    t = np.clip((z - low) / (high - low), 0., 1.)
    move[band, 2] += t * t * (length * (3. - 2. * t) + gain * (z - high))

    # The neck radius is not the radius of the head. Never pinch a single band
    # at the base; distribute the small width change across the entire collar.
    radius = np.hypot(x, y - axis)
    column = _ease(.085, .032, radius)
    column *= _ease(low - .025, centre - .002, z)
    narrow = .84 * slim * column
    cranial = _ease(centre + .013, high + .046, z)
    share = _ease(.054, .105, radius) * _ease(base - .040, high, z)
    follow = np.maximum(cranial, share)
    move[band, 0] = (1. - follow) * move[band, 0] + gain * follow * (x - crown[0]) - narrow * x
    move[band, 1] = (1. - follow) * move[band, 1] + gain * follow * (y - crown[1]) - narrow * (y - axis)


def warp(points, params: Params, *, region="surface") -> np.ndarray:
    """返回独立 N×3 米制数组。region 仅为适配调用接口，不改变坐标场。

    应用于五官、体量修形之后。关节、长链各节点和衣发都按同一静息坐标
    求值；颈上方以头骨顶端为中心等比缩放，眼口与发根无局部拉伸。
    """
    out = np.array(points, dtype=float, order="C", copy=True)
    if out.ndim != 2 or out.shape[1] != 3:
        raise ValueError("身段变换需要 N×3 米制绑定坐标")
    if not params.proportions or not len(out):
        return out

    bones = {name: (a, b) for name, _, a, b in design.section("rig")["BASE"]}
    crown = np.asarray(bones["head"][1], float)
    neck = design.section("neck_v8")
    jaw = neck["neck"]["levels"][-1]
    frame = _frame(params.height)
    gain = head_scale(params) - 1.
    length = .018 * params.neck_length + .005 * frame
    slim = .17 * params.neck_slim + .025 * frame
    z = out[:, 2]
    # The collar continues up inside the cranium; an independent radial field must
    # survive past the jaw reference, even at the largest head/shortest neck.
    is_collar = region == "torso"
    below = (z > bones["shin.L"][1][2]) & ((z < jaw) | is_collar)

    # 肩带跟随头顶至上颈的长度差，颈长只平移头部，最后由站高标定吸收。
    if gain or length:
        head = (z >= jaw) & ~below
        out[head] += gain * (out[head] - crown)
        out[head, 2] += length
    if np.any(below):
        body = out[below]
        lift = -gain * (crown[2] - jaw)
        move = _body(body, bones, params.leg_ratio, lift, frame)
        _neck(body, move, neck, bones["neck"][0][2], crown, gain, length, slim)
        out[below] += move
    return out
