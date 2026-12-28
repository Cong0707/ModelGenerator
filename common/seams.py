"""中性体的衣下接缝。只在绑定前调整原皮肤环及其待绑定权重，长度用毫米。"""
from __future__ import annotations

from common import design, runtime

if runtime.NATIVE:
    import numpy as np
    from scipy.interpolate import PchipInterpolator

    from common import form_v8, top_geo

_PELVIS_TOP = 1040.  # 与下一道骨盆修形共用的静息分界（毫米）。


def _pad(offset, span):
    """有界面片；边缘的斜率和曲率一起退回原曲面。"""
    return np.maximum(1. - (offset / span)**2, 0.)**3


def _girdle(points, shoulder, free):
    """躯干和肩头共用同一组胸锁、肩峰与肩胛地标，交界两侧一起弯。"""
    x, y, z = top_geo.columns(points)
    span, _, pivot = shoulder
    u = np.abs(x) / span
    h = (z - pivot) / span
    depth = (y - np.interp(z, *design.value("form_v8", "centre"))) / span
    front = top_geo.ss(0., -.34, depth)
    back = top_geo.ss(0., .34, depth)

    # 胸骨上窝两侧起脊，内段前弓，外段回退再接肩峰。衣内以让出脊旁空间代替顶起领片。
    path = (.025 + .125 * top_geo.ss(.04, .50, u) - .046 * top_geo.ss(.46, .74, u)
            + .075 * top_geo.ss(.73, 1., u))
    across = top_geo.ss(.015, .15, u) * top_geo.ss(1.04, .70, u)
    ridge = _pad(h - path, .134)
    hollow = _pad(h - path - .115, .162)
    notch = _pad(u, .155) * _pad(h - .066, .157)
    collar = .023 * (ridge - (1. - free) * _pad(h - path, .26)) - .014 * hollow
    y -= span * front * (across * collar - .023 * notch)

    # 肩胛下角比上缘更靠近脊柱；内缘与胸椎之间留出一条柔和的转面。
    flare = top_geo.ss(-1.18, -.03, h)
    offset, width = u - (.39 + .23 * flare), .18 + .25 * flare
    blade = _pad(offset, width) - (1. - free) * _pad(offset, 1.7 * width)
    border = _pad(u - (.28 + .07 * flare), .17) * _pad(h + .41, .65)
    arch = _pad(h + .53, .91) * _pad(u, 1.15)
    y += span * back * (.033 * blade * _pad(h + .35, .77) + .022 * free * arch - .013 * border)


def _trunk(points, shoulder, ribs, free):
    """从骨盆交界上方开始塑造腰椎前弧、竖脊肌和肋弓；不改变水平环高。"""
    x, y, z = top_geo.columns(points)
    span, _, pivot = shoulder
    waist = design.value("body", "navel")["centre"] * 1000. + .09 * span
    u = np.abs(x) / span
    # 第 0 列在背中，第 1/4 圈在侧线；不让腰部本身的前移污染前后分区。
    turn = np.cos(np.arange(points.shape[1]) * top_geo.TAU / points.shape[1])
    back = top_geo.ss(0., .75, turn)
    front = top_geo.ss(0., -.75, turn)
    rise = top_geo.ss(_PELVIS_TOP, waist, z)
    lumbar = rise * top_geo.ss(ribs + .76 * span, waist, z)
    furrow = rise * top_geo.ss(pivot + .34 * span, pivot - .26 * span, z)
    spine = _pad(u, .155 + .086 * lumbar)
    muscles = _pad(u - .225, .20) * _pad(z - ribs, 1.49 * span)
    dimples = _pad(u - .374, .173) * _pad(z - waist + .65 * span, .34 * span)
    y -= span * back * (.084 * lumbar + (.016 + .014 * lumbar) * spine * furrow
                        + .020 * dimples - .012 * free * muscles)
    y -= span * front * (.015 * free * lumbar)
    x *= 1. - .022 * lumbar * (1. - turn**2)

    # 肋缘由胸骨下端向外下方绕至侧腰。用较宽的肋面和短一些的下缘过渡，不逐根描肋。
    edge = ribs + span * (.47 - .51 * top_geo.ss(.04, .89, u))
    rib = _pad(z - edge, .41 * span) * top_geo.ss(.02, .47, u)
    below = _pad(z - edge + .28 * span, .32 * span)
    y += span * front * (.010 * below - .018 * free * rib)


def _neckline(torso, neck, ink_width):
    """以实际后颈的升高量逐列取样；上胸的末圈藏到颈内，不动下颌与颈的明暗带。"""
    z = torso[:, 0, 2]
    start = design.value("neck_v8", "yoke")["taper"][0] * 1000.
    band = torso[np.searchsorted(z, start):]
    neck = neck[:-2].reshape(-1, 56, 3)[::-1]
    # 躯干从背中起环，颈从前中起环。沿真实环插值，不能拿正面高度代替后颈。
    n = torso.shape[1]
    u = (np.arange(n) / n + .5) % 1. * neck.shape[1]
    j = u.astype(int)
    rays = neck[:, j] + (neck[:, (j + 1) % neck.shape[1]] - neck[:, j]) * (u - j)[None, :, None]
    xy = band[:, :, :2]
    collar = np.empty_like(xy)
    for i, ray in enumerate(rays.transpose(1, 0, 2)):
        for k in range(2):
            collar[:, i, k] = np.interp(band[:, i, 2], ray[:, 2], ray[:, k])
    width = .12 * np.max(collar[-1, :, 0])
    gap = collar - xy
    xy += .68 * top_geo.ss(4. * width, 0., np.linalg.norm(gap, axis=2))[..., None] * gap
    inside = collar - 1.4 * max(ink_width, width) * top_geo.unit(collar - collar.mean(axis=1, keepdims=True))
    tuck = top_geo.ss(z[-1] - 5. * width, z[-1], band[:, :, 2])
    xy += tuck[..., None] * (inside - xy)
    return top_geo.ss(z[-1], z[-1] - 8. * width, torso[:, :, 2])


def _shoulder(points, orientation, other, gate, reach):
    """两侧在同一交界面沿法线平分线展开；腋下相对的内壁不做黏合。"""
    from mathutils import Vector

    normals = orientation * top_geo.gnorm(points, cu=True)
    across = np.zeros_like(normals)
    distance = np.ones_like(gate)
    for i, j in zip(*np.nonzero(gate)):
        p = Vector(points[i, j].tolist())
        hit, normal, _, _ = other.find_nearest(p, float(reach))
        if hit is not None:
            across[i, j] = normal
            distance[i, j] = (p - hit).dot(normal) / reach
    cosine = (normals * across).sum(axis=2)
    contact = gate * top_geo.ss(-.45, .15, cosine)
    # 平滑并集在交线上提升带宽的 1/4，内埋半边退出，避免生成双层共面片。
    lift = .25 * reach * (1. - distance)**2 * top_geo.ss(-1., 0., distance)
    delta = (normals + across) * (contact * lift / np.maximum(.65, 1. + cosine))[..., None]
    # 消除最近三角面切换带来的微小阶梯；只平滑增量，不钝化原肩峰。
    delta = .5 * delta + .25 * (np.roll(delta, -1, 1) + np.roll(delta, 1, 1))
    delta[1:-1] = .5 * delta[1:-1] + .25 * (delta[:-2] + delta[2:])
    ink = 1. - .90 * contact * top_geo.ss(.6, -.5, distance)
    return delta, ink


def _deltoid(rings, sign, free):
    """分别梳顺肩峰至肌腹的外、内纵线。按实际环高走线，避免斜肩环的间距变化造出折角。"""
    rows = rings[12:48]
    index = np.arange(12, 48)
    fade = top_geo.ss(12., 18., index) * top_geo.ss(44., 36., index)
    turn = np.cos(np.arange(rows.shape[1]) * top_geo.TAU / rows.shape[1])
    for col, side in ((0, 1.), (18, -1.)):
        # 越过肩帽末端到直臂的短促变坡，用上下方未受影响的纵线定切线。
        guide = rings[[47, 40, 30, 18, 12], col]
        profile = PchipInterpolator(guide[:, 2], guide[:, 0])
        change = sign * side * (profile(rows[:, col, 2]) - rows[:, col, 0])
        if not free:
            # 有外袖时从两边削顺，不把新的肩弧顶到袖外。
            change -= max(0., change.max()) * _pad(index - 24., 14.)
            change = np.minimum(change, 0.)
        arc = .5 * (1. + side * turn)
        rows[:, :, 0] += sign * side * (fade * change)[:, None] * arc


def _elbow(upper, fore, arm_bone, fore_bone, sign, free):
    """用同一肘截面连接两张原网格；屈侧、伸侧和横宽三条曲线沿各自骨轴延续。"""
    at = np.asarray(fore_bone.head) * 1000.
    wrist = np.asarray(fore_bone.tail) * 1000.
    humerus = at - np.asarray(arm_bone.head) * 1000.
    arm, lower = top_geo.unit(humerus), top_geo.unit(wrist - at)
    axis = top_geo.unit(arm + lower)
    rings = upper[:-2].reshape(-1, 36, 3)
    tube = fore.reshape(-1, 32, 3)

    # 以肘封口之前和前臂肌腹的实测周向均值定标；负站距为上臂比例，正值为前臂比例。
    def radius(row):
        return np.linalg.norm(row - row.mean(axis=0), axis=1).mean()

    r = .5 * (radius(rings[-10]) + radius(tube[6]))
    #                 横向半径   肘前/屈肌   肘后/尺骨
    profile = PchipInterpolator(
        (-.57, -.39, -.26, -.10, -.025, .045, .19, .31, .54, .75, .92),
        ((.895, .965, 1.000), (.942, 1.025, 1.020), (.927, .982, .955),
         (.855, .865, .915), (.871, .798, .947), (.875, .830, .937),
         (.955, .974, .969), (.946, .981, .946), (.861, .885, .849),
         (.786, .771, .749), (.792, .762, .743)))

    def section(rows, centres, tangent, s, cap):
        # 只旋转截面，不重排两侧相反的点序；肘窝先收，鹰嘴下方才转入前臂肌腹。
        ray = rows - rows.mean(axis=1, keepdims=True)
        along = tangent[:, None, :]
        ray = top_geo.unit(ray - (ray * along).sum(axis=2, keepdims=True) * along)
        side = sign * top_geo.unit(np.cross(tangent, (0., 1., 0.)))
        rear = sign * np.cross(side, tangent)
        depth = (ray * rear[:, None, :]).sum(axis=2)
        outside = (ray * side[:, None, :]).sum(axis=2)
        width, flex, ext = profile(np.clip(s, -.57, .92)).T
        sagittal = np.where(depth < 0., flex[:, None], ext[:, None])
        scale = width[:, None] * outside**2 + sagittal * depth**2
        # 桡侧肌腹向前转，尺侧更直；腕口留给手掌共用的旋前与收腕场。
        scale += .038 * _pad(s[:, None] - .22, .33) * outside * _pad(depth + .23, 1.24)
        size = r * (.956 + .044 * free) * scale * cap[:, None]
        return centres[:, None, :] + ray * size[..., None]

    # 保留原肩弓，接近肘点再旋到二分轴；六个封口环在前臂内部收完。
    rows = rings[27:]
    centres = rows.mean(axis=1)
    t = (centres - at) @ arm
    s = t / np.linalg.norm(humerus)
    closing = np.clip(t / t[-1], 0., 1.)
    frame = top_geo.unit(arm + top_geo.ss(-.22, 0., s)[:, None] * (axis - arm))
    centres += top_geo.ss(-.21, 0., s)[:, None] * (at + t[:, None] * frame - centres)
    tip = radius(rows[-1]) / r
    cap = tip + (1. - tip) * np.sqrt(1. - closing**2)
    target = section(rows, centres, frame, s, cap)
    rows += top_geo.ss(-.56, -.33, s)[:, None, None] * (target - rows)
    upper[-1] = centres[-1]

    # 前臂第一圈埋在肘内，余下支撑圈渐开。腕端最后三圈保持原位。
    rows = tube[1:-3]
    t = (rows.mean(axis=1) - at) @ lower
    run = t[5]
    t[:5] = run * np.array([-.16, -.058, .078, .31, .64])
    s = t / np.linalg.norm(wrist - at)
    frame = top_geo.unit(axis + top_geo.ss(0., .23, s)[:, None] * (lower - axis))
    cap = .66 + .34 * top_geo.ss(-.26 * run, .035 * run, t)
    target = section(rows, at + t[:, None] * frame, frame, s, cap)
    rows += top_geo.ss(.925, .73, s)[:, None, None] * (target - rows)

    # 同一位置的两层皮肤共享渐变，不让动作把不同骨的硬封口拉成双线。
    u, v = (upper - at) @ axis, (fore - at) @ axis
    arm_share = top_geo.ss(-1.12*r, 1.12*r, u)
    fore_share = top_geo.ss(1.12*r, -1.12*r, v)
    arm_ink = top_geo.ss(.36*r, -.10*r, u)
    fore_ink = top_geo.ss(-.35*r, .13*r, v) * top_geo.ss(.50*r, -.40*r, (fore - wrist) @ lower)
    return (arm_share, arm_ink), (fore_share, fore_ink)


def _transfer(weights, source, destination, share):
    """只从指定主骨让出份额，保留肩带与腋下的原蒙皮。"""
    result = []
    for bone, indices, values in weights:
        if bone == source:
            moved = values * share[indices]
            keep = moved > 0.
            result.append((destination, indices[keep], moved[keep]))
            values = values - moved
        result.append((bone, indices, values))
    return result


def fit(ctx, objects) -> dict:
    """接在躯干和四肢修形之后。衣片可照常采样水平躯干环和待绑定的 ctx.mesh_w。"""
    # 所有装束都保留同一套实环。正式衣片已经就位，外侧正向余量从严。
    free = float(design.current()["foundation"])
    names = design.value("body", "names")
    parts = {o.name: o for o in objects}
    slots = {s.o.name: i for i, s in enumerate(ctx.mesh_w)}
    bones = {b.name: b for b in ctx.bones}
    shoulder = np.asarray(bones["upperarm.L"].head) * 1000.
    ribs = bones["chest"].head[2] * 1000.
    counts = {}

    def read(name):
        return top_geo.read_mm(parts[name].data.vertices)

    def commit(name, points, ink=None, transfer=None):
        delta = points.reshape(-1, 3) - read(name)
        counts[name] = top_geo.remap_mm(parts[name], lambda p: p + delta, tolerance=1e-5)
        index = slots[name]
        skin = ctx.mesh_w[index]
        weights = _transfer(skin.weights, *transfer) if transfer else skin.weights
        width = skin.thick_w
        if ink is not None:
            width = ink.ravel() if width is None else ink.ravel() * width
        ctx.mesh_w[index] = skin._replace(weights=weights, line="skin", thick_w=width)

    body, waist = names["torso"], names["lower_torso"]
    torso = read(body).reshape(-1, 192, 3)
    lower = read(waist).reshape(-1, 192, 3)
    trunk = form_v8._bvh(parts[body])
    lift = np.zeros_like(torso)
    ink = np.ones(torso.shape[:2])
    ease = .18 + .82 * free
    for side, sign in (("L", 1.), ("R", -1.)):
        up, down = names["upperarm"][side], names["forearm"][side]
        upper, fore = read(up), read(down)
        rings = upper[:-2].reshape(-1, 36, 3)
        reach = .43 * np.linalg.norm(rings[12, 9] - rings[12, 27]) * .5

        def zone(p):
            height = top_geo.ss(rings[22, 18, 2], rings[14, 18, 2], p[:, :, 2])
            return height * top_geo.ss(sign*rings[0, 0, 0], sign*rings[4, 0, 0], sign*p[:, :, 0])

        d, fade = _shoulder(torso, 1., form_v8._bvh(parts[up]), zone(torso), reach)
        lift += ease * d
        ink *= fade
        d, fade = _shoulder(rings, -sign, trunk, zone(rings), reach)
        _deltoid(rings, sign, free)
        rings += ease * d
        _girdle(rings, shoulder, free)
        a, b = "upperarm." + side, "forearm." + side
        (u, ui), (v, vi) = _elbow(upper, fore, bones[a], bones[b], sign, free)
        ui[:-2] *= fade.ravel()
        commit(up, upper, ui, (a, b, u))
        commit(down, fore, vi, (b, a, v))

    # 保留相邻层至少四分之一的间距，再在抬起的肩坡上重取衣片所需的原 Z 层。
    step = np.diff(torso[:, :1, 2], axis=0)
    compression = -np.diff(lift[:, :, 2], axis=0) / step
    lift[:, :, 2] /= np.maximum(1., compression.max(axis=0) / .75)
    for column, curve in zip(torso.transpose(1, 0, 2), (torso + lift).transpose(1, 0, 2), strict=True):
        for k in range(2):
            column[:, k] = np.interp(column[:, 2], curve[:, 2], curve[:, k])
    neck = read(design.value("neck_v8", "neck")["name"])
    ink *= _neckline(torso, neck, ctx.mesh_w[slots[body]].outline * 1000.)
    _girdle(torso, shoulder, free)
    _trunk(torso, shoulder, ribs, free)
    # 骨盆的后髋体量和腿根统一在下一步接手。
    start = np.searchsorted(lower[:, 0, 2], _PELVIS_TOP, side="right")
    _trunk(lower[start:], shoulder, ribs, free)
    # 共用一圈位置和一阶斜率，不在上下两片的相接处收墨。
    a, b = lower[-2], torso[1]
    t = (torso[0, 0, 2] - a[0, 2]) / (b[0, 2] - a[0, 2])
    lower[-1] = torso[0] = a + t * (b - a)
    commit(body, torso, ink)
    commit(waist, lower)
    return {"parts": counts, "vertices": sum(counts.values())}
