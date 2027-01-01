"""潮光：在原有折射坐标中绘制蓝宝石，不替换眼球、角膜或表情材质。"""
from __future__ import annotations

import numpy as np


def _soft(a, b, v):
    t = np.clip((v - a) / (b - a), 0., 1.)
    return t * t * (3. - 2. * t)


def _glaze(rgb, tint, weight):
    rgb += (np.asarray(tint, dtype=np.float32) - rgb) * weight[..., None]


def _fibres(rgb, x, y, angle, radius):
    """同一束的宽瓣和细纤维共用曲率，根和梢各自退色。角频率取整数，避免背缝。"""
    flow = angle + .031 * np.sin(7. * angle + 6. * radius) + .019 * np.cos(13. * angle - 8. * radius)
    blades = np.sin(18. * flow + 1.3 * np.cos(5. * angle)) + .65 * np.sin(29. * flow + 6. * radius)
    threads = np.sin(59. * flow + 2. * np.sin(11. * angle + 4. * radius))
    threads += .43 * np.cos(127. * angle + 2. * np.cos(21. * angle - 5. * radius))
    bleed = np.sin(13. * x + 2. * np.sin(9. * y)) * np.cos(16. * y - 4. * x)
    bleed += .48 * np.sin(31. * y - 15. * x + 2. * np.cos(22. * x + 3. * y))
    root = .29 + .10 * np.sin(11. * angle) + .04 * np.cos(37. * angle)
    tip = .81 + .07 * np.cos(17. * angle) + .05 * np.sin(41. * angle)
    body = _soft(root, root + .18, radius) * _soft(tip + .11, tip - .12, radius)
    body *= .18 + .82 * _soft(-.49, .21, y)
    rays = .52 * blades + .33 * threads + .49 * bleed
    _glaze(rgb, (15, 31, 112), .21 * body * _soft(.01, -1.14, rays))
    _glaze(rgb, (133, 224, 255), .235 * body * _soft(.09, 1.32, rays))
    return blades


def _caustic(rgb, x, y, blades, paint):
    """透光集中在偏心的下弧；浅水线前后留两道深蓝，不能铺满下半瞳。"""
    bend = np.hypot(.89 * x + .048, y + .068) + .047 * x
    wave = bend - .647 + .007 * blades + .012 * np.sin(14. * x + .48)
    arc = _soft(.16, .49, y) * _soft(.75, .49, np.abs(x))
    light = .51 + .34 * np.cos(8. * x + 1.53) + .12 * np.sin(20. * x)
    _glaze(rgb, paint["heart"], .54 * arc * _soft(.16, .012, np.abs(wave + .146)))
    _glaze(rgb, paint["pool"], arc * _soft(.156, .043, np.abs(wave)) * (.45 + .50 * light))
    _glaze(rgb, (195, 240, 255), .54 * arc * light * _soft(.058, .014, np.abs(wave - .012)))
    lip = bend - .52 + .014 * np.sin(15. * x)
    lip = _soft(.03, .27, x) * _soft(.61, .43, x) * _soft(.022, .004, np.abs(lip))
    _glaze(rgb, (153, 238, 255), .72 * lip * _soft(.22, .36, y))
    flick = np.hypot((x + .38) / .054, (y - .297 + .43 * (x + .38)) / .029)
    _glaze(rgb, (175, 241, 255), .83 * _soft(1.23, .68, flick))


def _reflections(rgb, u, v, x, y, origin):
    """白点跟随折射 UV，两眼保持同向受光；只给主点一层窄的冷色湿边。"""
    gx, gy = origin
    dx, dy = u - gx, v - gy
    spot = np.hypot((dx + .23 * dy) / .102, dy / .109)
    spot += .035 * np.sin(34. * dx + 14. * dy) * np.cos(25. * dy)
    _glaze(rgb, (143, 150, 231), .29 * _soft(2.15, .78, spot))
    _glaze(rgb, (197, 219, 255), .58 * _soft(1.31, .93, spot))
    _glaze(rgb, (255, 254, 255), _soft(1.03, .94, spot))
    pin = np.hypot((dx - .428) / .037, (dy - .13) / .034)
    _glaze(rgb, (249, 253, 255), _soft(1.09, .84, pin))
    # 侧缘的短反光内尖外钝，左右错位，不与主点连成一排。
    for side, height, reach, slope, width in ((-1, .084, .201, -.17, .048),
                                              (1, .237, .162, -.14, .031)):
        t = (.974 - side * x) / reach
        h = y - height - slope * (t - .5) * reach
        taper = _soft(1.06, .47, t)
        mark = np.hypot((t - .48) / .50, h / (width * (.65 + .35 * taper)))
        _glaze(rgb, (242, 252, 255), .96 * _soft(1.10, .78, mark))


def _wash_rows(u, v, paint, stops, edge):
    cx, cy = paint["centre"]
    rx, ry = paint["radii"]
    x, y = (u - cx) / rx, (v - cy) / ry
    radius, angle = np.hypot(x, y), np.arctan2(y, x)
    tide = y - .22 * x * x + .067 * x - .039 + .015 * np.sin(10. * x + 3. * y)
    rgb = np.empty((*tide.shape, 3), dtype=np.float32)
    for i, wash in enumerate(zip(*paint["washes"], strict=True)):
        rgb[..., i] = np.interp(tide, stops, wash)
    crown = y + .16 * x * x + .053 * x + .016 * np.sin(8. * x)
    _glaze(rgb, (22, 26, 82), .57 * _soft(-.22, -.414, crown))
    _glaze(rgb, (21, 65, 177), .48 * _soft(.68, .22, radius))
    facet = np.hypot((x - .15) / .76, (y + .29 + .18 * x) / .176)
    _glaze(rgb, (64, 108, 203), .37 * _soft(1.15, .72, facet))
    blades = _fibres(rgb, x, y, angle, radius)
    _caustic(rgb, x, y, blades, paint)
    # 保留放射细丝与水光起伏，按纵向色阶分别校准各通道；瞳芯和白点在其后绘制。
    if tone := paint.get("tone"):
        stops = np.linspace(-1., 1., len(tone))
        mix = _soft(1.035, .795, radius)
        for channel, row in enumerate(zip(*tone, strict=True)):
            rgb[..., channel] += mix * np.interp(v + .106, stops, row)
    # 深紫的睫影渐透至钴蓝，虹膜下半保留一整瓣散射光，不叠硬白光圈。
    veil = _soft(.24, -.45, y+.09*x) * _soft(.99, .71, radius)
    _glaze(rgb, (62, 50, 109), .33 * veil)
    window = np.hypot((x+.043)/.85, (y-.38+.10*x)/.59)
    _glaze(rgb, (94, 148, 213), .44 * _soft(1.32, .66, window))
    drop = np.hypot((x+.039+.045*y)/.41, (y-.64-.052*x)/.336)
    _glaze(rgb, (178, 221, 246), .79 * _soft(1.33, .54, drop))
    _glaze(rgb, (219, 238, 245), .52 * _soft(.91, .26, drop))
    # 外缘比水光深一层，内侧沿辐射纹起伏，外侧仍平顺接回眼白。
    rim = radius + .006 * np.sin(12. * angle) + .003 * np.sin(27. * angle + 3. * y)
    flank = 1. - .37 * _soft(.42, .88, y)
    _glaze(rgb, paint["inner_rim"], .78 * flank * _soft(.702, .932, rim + .019 * blades))
    _glaze(rgb, paint["outer_rim"], .94 * flank * _soft(.86, .979, rim))
    _glaze(rgb, edge, _soft(.985, 1.018, rim))
    # 瞳心完整保留深蓝明度，末端仅留一小截透色。
    px, py = paint["pupil_centre"]
    a, b = paint["pupil_radii"]
    sx, sy = (x - px) / a, (y - py) / b
    pupil = np.hypot(sx + .042 * sy, sy)
    _glaze(rgb, (18, 42, 127), .58 * _soft(1.41, .96, pupil))
    _glaze(rgb, paint["pupil"], _soft(1.06, .96, pupil))
    _glaze(rgb, paint["core"], _soft(.95, .51, pupil) * _soft(-.97, .16, sy))
    _glaze(rgb, (57, 89, 162), .78 * _soft(.45, .90, sy) * _soft(.98, .74, pupil))
    _reflections(rgb, u, v, x, y, paint["glint_origin"])
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def paint_iris(paint, stops, edge, n=2560):
    """自上而下画入不透明的 sRGB 颜料层。分带采样只限制内存，不重置归一坐标。"""
    axis = (np.arange(n, dtype=np.float32) + .5) * (2. / n) - 1.
    pixels = np.empty((n, n, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    for start in range(0, n, 128):
        block = slice(start, start + 128)
        pixels[block, :, :3] = _wash_rows(axis[None, :], axis[block, None], paint, stops, edge)
    return pixels


def install(ctx):
    """在宿主建眼之后、安装菜单之前，只更换原有折射图像节点的像素来源。"""
    import bpy
    from common import face, face_v8
    from common.design import section

    optics = section("face_v8")
    eyes = {o.name: o for o in ctx.objs if o.name in ("head_iris_L", "head_iris_R")}
    slots = []
    for side, label in ((1, "L"), (-1, "R")):
        mat = eyes["head_iris_" + label].active_material
        nodes = mat.node_tree.nodes
        feed = nodes["V8_IrisPigment"].inputs[0].links[0].from_socket.node
        if feed.type != "TEX_IMAGE" or not feed.inputs["Vector"].is_linked or "V8_CrescentSpark" not in nodes:
            raise ValueError("虹膜必须在动态反光绑定之前接入原有的折射图像节点")
        slots.append((face_v8.iris_tag(side), feed))
    if slots[0][1] == slots[1][1]:
        raise ValueError("左右眼必须具有独立的光学材质")

    images = {}
    for tag, tex in slots:
        if tag not in images:
            pixels = paint_iris(optics["iris_profiles"][tag], optics["iris_stops"], optics["limbus_rgb"])
            path = face_v8.OUTPUT / f"iris_{tag}_tide_{len(pixels)}.png"
            image = bpy.data.images.load(face.save_png(str(path), pixels), check_existing=False)
            image.pack()
            images[tag] = image
    displaced = {tex.image for _, tex in slots}
    for tag, tex in slots:
        tex.image = images[tag]
    # 仅释放本次冷建眼球原位替换出的零用户图，避免打包两份底色。
    for old in displaced:
        if old is not None and not old.users and not old.library:
            bpy.data.images.remove(old)
