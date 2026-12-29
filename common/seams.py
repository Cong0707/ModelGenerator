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


def _girdle(points, shoulder):
    """躯干和肩头共用同一组胸锁、肩峰与肩胛地标，交界两侧一起弯。"""
    x, y, z = top_geo.columns(points)
    span, _, pivot = shoulder
    u = np.abs(x) / span
    h = (z - pivot) / span
    depth = (y - np.interp(z, *design.value("form_v8", "centre"))) / span
    front = top_geo.ss(0., -.34, depth)
    back = top_geo.ss(0., .34, depth)

    # 胸骨上窝两侧起脊，内段前弓，外段回退再接肩峰。
    path = (.025 + .125 * top_geo.ss(.04, .50, u) - .046 * top_geo.ss(.46, .74, u)
            + .075 * top_geo.ss(.73, 1., u))
    across = top_geo.ss(.015, .15, u) * top_geo.ss(1.04, .70, u)
    ridge = _pad(h - path, .134)
    hollow = _pad(h - path - .115, .162)
    notch = _pad(u, .155) * _pad(h - .066, .157)
    collar = .023 * ridge - .014 * hollow
    y -= span * front * (across * collar - .023 * notch)

    # 肩胛下角比上缘更靠近脊柱；内缘与胸椎之间留出一条柔和的转面。
    flare = top_geo.ss(-1.18, -.03, h)
    offset, width = u - (.39 + .23 * flare), .18 + .25 * flare
    blade = _pad(offset, width)
    border = _pad(u - (.28 + .07 * flare), .17) * _pad(h + .41, .65)
    arch = _pad(h + .53, .91) * _pad(u, 1.15)
    y += span * back * (.033 * blade * _pad(h + .35, .77) + .022 * arch - .013 * border)

    # 锁骨下缘绕向三角肌前束，后方的肩胛冈斜升至同一肩峰。
    # 在上臂骨头高度前退净，保留后续颈根放样所依赖的两道切线环。
    sweep = top_geo.ss(0., -.18, h)
    under = across * _pad(h - path + .25, .19)
    groove = _pad(u - .91 - .20 * h, .19) * _pad(h + .29, .43)
    crest = _pad(h + .16 - .43 * (u - .97), .21) * _pad(u - .63, .50)
    y += span * sweep * (front * (.010 * under + .008 * groove) + .012 * back * crest)

    # 侧束沿上臂往下收尖；只扩展外弧，腋下内壁不加厚。
    cap = sweep * _pad(h + .30, .53) * top_geo.ss(.83, 1.16, u)
    x += .015 * x * cap * _pad(depth, .61)
    y += .038 * span * depth * cap


def _ribcage(torso, ribs, span):
    """肩带内收和胸腰换片在腋下重叠。用收量带两侧的实测侧线和切向跨过这段。"""
    start, settled, *_ = design.value("shoulders_v8", "yoke")["height"]
    height = torso[:, 0, 2]
    knots = np.searchsorted(height, (ribs, .5 * (ribs + start), settled - .07 * span, settled + .25 * span))
    width = np.max(np.abs(torso[:, :, 0]), axis=1)
    guide = PchipInterpolator(height[knots], width[knots])
    band = slice(knots[0], knots[-1] + 1)
    level = height[band]
    a, b, c, d = height[knots]
    blend = top_geo.ss(a, b, level) * top_geo.ss(d, c, level)
    # 沿周向按横向距离的三次方衰减，胸骨和背中都不产生横向扯动。
    x = torso[band, :, 0]
    x += (blend * (guide(level) - width[band]))[:, None] * (x / width[band, None])**3


def _trunk(points, shoulder, ribs):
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
    # 竖脊肌向髂嵴展开，腰窝上端略向内收。下端切向交还骨盆。
    level = (z - waist) / span
    base = top_geo.ss(_PELVIS_TOP, waist - .65 * span, z)
    fan = top_geo.ss(.36, -.68, level)
    muscles = base * _pad(u - (.21 + .10 * fan), .21) * _pad(z - ribs, 1.49 * span)
    dimples = base * _pad(u - .374 + .12 * (level + .65), .17) * _pad(level + .65, .35)
    y -= span * back * (.084 * lumbar + (.016 + .014 * lumbar) * spine * furrow
                        + .021 * dimples - .016 * muscles)
    y -= span * front * (.015 * lumbar)

    # 肋弓自胸骨绕向侧面，再稍向背侧抬起；下缘接腹斜肌，不刻出单根肋骨。
    edge = ribs + span * (.47 - .51 * top_geo.ss(.04, .89, u) + .16 * back)
    rib = _pad(z - edge, .41 * span) * top_geo.ss(.02, .47, u)
    below = _pad(z - edge + .28 * span, .32 * span)
    y += span * front * (.010 * below - .018 * rib)

    # 腰线前低后高；下方借髂嵴回展。胸、腰两片在同一环角和相对高度求值。
    side = 1. - turn**2
    tuck = _pad(level - .15 * turn, .89)
    iliac = _pad(level + .57 + .09 * turn, .46)
    flank = side * base * (.012 * (rib + iliac) - .007 * below - .016 * tuck)
    x *= 1. + flank - .022 * lumbar * side
    y += span * turn * flank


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


def _deltoid(rings, sign):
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
        arc = .5 * (1. + side * turn)
        rows[:, :, 0] += sign * side * (fade * change)[:, None] * arc


def _elbow(upper, fore, arm_bone, fore_bone, sign):
    """用同一肘截面连接两张原网格；屈侧、伸侧和横宽三条曲线沿各自骨轴延续。"""
    at = np.asarray(fore_bone.head) * 1000.
    wrist = np.asarray(fore_bone.tail) * 1000.
    humerus = at - np.asarray(arm_bone.head) * 1000.
    arm, lower = top_geo.unit(humerus), top_geo.unit(wrist - at)
    axis = top_geo.unit(arm + lower)
    rings = upper[:-1].reshape(-1, 36, 3)
    tube = fore.reshape(-1, 36, 3)

    # 以肘封口之前和前臂肌腹的实测周向均值定标；负站距为上臂比例，正值为前臂比例。
    def radius(row):
        return np.linalg.norm(row - row.mean(axis=0), axis=1).mean()

    r = .5 * (radius(rings[-4]) + radius(tube[6]))
    #                 横向半径   肘前/屈肌   肘后/尺骨
    profile = PchipInterpolator(
        (-.57, -.39, -.26, -.10, -.025, .045, .19, .31, .54, .75, .92),
        ((.895, .965, 1.000), (.942, 1.025, 1.020), (.927, .982, .955),
         (.855, .865, .915), (.871, .798, .947), (.875, .830, .937),
         (.955, .974, .969), (.946, .981, .946), (.861, .885, .849),
         (.786, .771, .749), (.792, .762, .743)))

    def section(rows, centres, tangent, s):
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
        size = r * scale
        return centres[:, None, :] + ray * size[..., None]

    # 保留原肩弓，接近肘点再旋到二分轴；原来的相交封口改为同位、同权、同切向。
    rows = rings[27:]
    centres = rows.mean(axis=1)
    t = (centres - at) @ arm
    s = t / np.linalg.norm(humerus)
    frame = top_geo.unit(arm + top_geo.ss(-.22, 0., s)[:, None] * (axis - arm))
    centres += top_geo.ss(-.21, 0., s)[:, None] * (at + t[:, None] * frame - centres)
    target = section(rows, centres, frame, s)
    rows += top_geo.ss(-.56, -.33, s)[:, None, None] * (target - rows)

    # Use the bisection plane at the elbow, then bend toward the real wrist.
    rows = tube[:-3]
    t = (rows.mean(axis=1) - at) @ lower
    t[0] = 0.
    s = t / np.linalg.norm(wrist - at)
    frame = top_geo.unit(axis + top_geo.ss(0., .23, s)[:, None] * (lower - axis))
    target = section(rows, at + t[:, None] * frame, frame, s)
    rows += top_geo.ss(.925, .73, s)[:, None, None] * (target - rows)
    # The shared tangent is evaluated over comparable distances on either side.
    elbow = .5 * (rings[-1] + rows[0])
    step = .5 * (rows[1] - rings[-2])
    rings[-2] += .43 * (elbow - step - rings[-2])
    rows[1] += .43 * (elbow + step - rows[1])
    rings[-1] = rows[0] = elbow

    # The coincident boundary has the same ramp on both meshes.
    u, v = (upper - at) @ axis, (fore - at) @ axis
    arm_share = top_geo.ss(-1.12*r, 1.12*r, u)
    fore_share = top_geo.ss(1.12*r, -1.12*r, v)
    arm_ink = top_geo.ss(.20*r, -.32*r, u)
    fore_ink = top_geo.ss(-.20*r, .32*r, v) * top_geo.ss(.50*r, -.40*r, (fore - wrist) @ lower)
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
    # 肩背、躯干和肘窝共用同一张净体；由外装按实环留出衣料余量。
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
    for side, sign in (("L", 1.), ("R", -1.)):
        up, down = names["upperarm"][side], names["forearm"][side]
        upper, fore = read(up), read(down)
        rings = upper[:-1].reshape(-1, 36, 3)
        reach = .43 * np.linalg.norm(rings[12, 9] - rings[12, 27]) * .5

        def zone(p):
            height = top_geo.ss(rings[22, 18, 2], rings[14, 18, 2], p[:, :, 2])
            return height * top_geo.ss(sign*rings[0, 0, 0], sign*rings[4, 0, 0], sign*p[:, :, 0])

        d, fade = _shoulder(torso, 1., form_v8._bvh(parts[up]), zone(torso), reach)
        lift += d
        ink *= fade
        d, fade = _shoulder(rings, -sign, trunk, zone(rings), reach)
        _deltoid(rings, sign)
        rings += d
        _girdle(rings, shoulder)
        a, b = "upperarm." + side, "forearm." + side
        (u, ui), (v, vi) = _elbow(upper, fore, bones[a], bones[b], sign)
        ui[:-1] *= fade.ravel()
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
    _girdle(torso, shoulder)
    _ribcage(torso, ribs, shoulder[0])
    _trunk(torso, shoulder, ribs)
    # 骨盆的后髋体量和腿根统一在下一步接手。
    start = np.searchsorted(lower[:, 0, 2], _PELVIS_TOP, side="right")
    _trunk(lower[start:], shoulder, ribs)
    # 共用一圈位置和一阶斜率，不在上下两片的相接处收墨。
    a, b = lower[-2], torso[1]
    t = (torso[0, 0, 2] - a[0, 2]) / (b[0, 2] - a[0, 2])
    lower[-1] = torso[0] = a + t * (b - a)
    commit(body, torso, ink)
    commit(waist, lower)
    return {"parts": counts, "vertices": sum(counts.values())}
