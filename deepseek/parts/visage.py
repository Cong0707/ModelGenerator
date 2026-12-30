"""DeepSeek 面部纵剖和肖像灯；三维眼口沿用共用闭壳的真实锚点。"""
from __future__ import annotations


def seat_chin(points, pole):
    """颌长同时影响站高。只重分配颌下环距，固定人台定高所用的两极。"""
    from common.catmull import smoothstep as ease

    y, z = points[:, 1], points[:, 2]
    shift = z.min() - pole
    z -= shift * ease(1519., 1505., z) * ease(-2., -43., y)
    return points

def inspect_shell(ctx, pole):
    import numpy as np
    from common import design, face_v8, mesh_io, top_geo
    objects = {o.name: o for o in ctx.objs}
    head = objects["head"]
    top_geo.apply_mm(head.data, seat_chin(top_geo.read_mm(head.data.vertices), pole))
    shell = mesh_io.positions(head.data)
    face = design.section("face_v8")
    phi = np.linspace(-1.,1.,513)
    for sign in (1,-1):
        lower, upper = face_v8.lid_bounds(phi, sign)
        if not np.all(upper[1:-1] > lower[1:-1]):
            raise ValueError("眼睑内外缘反转")
        iris = objects["head_iris_" + ("L" if sign == 1 else "R")]
        p = mesh_io.positions(iris.data)
        if not np.isfinite(p).all() or not len(p) or np.ptp(p[:,0]) < face["iris_x"]:
            raise ValueError("虹膜开口或眼轴偏离")
    # 同一闭壳的鼻梁、鼻尖和唇峰要能沿正面射线直接采到。
    tree = mesh_io.surface_tree(shell,mesh_io.triangles(head.data))
    z0 = face["mouth_z"]
    levels = (z0-.007,z0,z0+.003,1.537,1.544,1.552,face["eye_z"])
    front = []
    for z in levels:
        hit = tree.ray_cast((0.,-.24,z),(0.,1.,0.),.25)[0]
        if hit is None:
            raise ValueError("面部纵剖没有连续承托")
        front.append(round(-1000.*hit.y,4))
    if front[4] <= max(front[1], front[-1]):
        raise ValueError("侧颜鼻尖未越过唇弓或眉间")
    head["profile_z_mm"] = [round(1000.*x,3) for x in levels]
    head["profile_depth_mm"] = front
    print("PORTRAIT_PROFILE", front, flush=True)


def portrait_points(points, form):
    """共用一道绑定空间位移场，单位毫米；眼白、睑缘、角膜与所有表情一起求值。"""
    import numpy as np
    from common.catmull import smoothstep as ease
    from scipy.interpolate import PchipInterpolator

    x, y, z = points.T
    ax = np.abs(x)
    front = ease(4., -12., y)
    arch = ease(1539., 1554., z) * ease(1612., 1592., z)
    # 眼眶到外睫保持相同抬升量，沿颊部退回，不带动颅顶和颈座。
    bed = ease(-6., -34., y) * ease(70., 52., ax)
    cheek = ease(12., 42., ax)
    lift = bed * ease(1506. + 19.*cheek, 1520. + 25.*cheek, z) * ease(1653., 1610., z)
    orbit = front * ease(72., 65., ax)
    gain = lift + (orbit - lift)*arch
    moved = points.copy()
    moved[:, 2] += form["lift"] * gain

    # 两眼同用半侧坐标。轻压外眦与睫尾，保留内眦和虹膜中央的高度。
    scale, offset, sweep, fall = form["socket"]
    eye = arch * front * ease(9., 18., ax) * ease(73., 65., ax)
    wing = ease(54., 64., ax)
    moved[:, 0] += np.sign(x)*eye*(offset + (scale - 1.)*(ax - 37.33) + sweep*wing)
    moved[:, 2] -= eye*(.037 + fall*ease(34., 62., ax))

    # 以到中轴的距离采样同一条半颌弧，不把原画头倾写入颏端和口床。
    lower = ease(1539., 1518., z) * ease(67., 43., ax) * ease(25., -9., y)
    curve = PchipInterpolator(*form["jaw"])
    moved[:, 2] += lower * ease(1503.8, 1507., z) * curve(np.minimum(ax, curve.x[-1]))

    # 颊弓与下颌连续收束。耳根保留承托，后颅、鼻梁和口床不动。
    level = moved[:, 2]
    taper = PchipInterpolator(*form["taper"])
    shrink = taper(np.clip(level, *taper.x[[0, -1]]))
    rear = ease(-4., 16., y) * ease(1537., 1554., level)
    shrink *= (1. - (.362 + .326*ease(1567., 1549., level))*rear) * ease(54., 23., y)
    # 中央口鼻和眶床减弱，侧面连续过渡到完整收量。
    core = ease(17., 47., ax)
    orbit = ease(45., 70., ax)
    outer = ease(1529., 1578., level) * ease(-3., -40., y)
    hold = core + (orbit - core)*outer
    moved[:, 0] *= 1. - shrink*(hold + (1. - hold)*ease(1532., 1506., level))

    # 随抬升后的唇床平滑后收。鼻尖、眉间和耳座不动，牙舌沿用同一深度场。
    depth = PchipInterpolator(*form["recess"])
    retreat = depth(np.clip(z, *depth.x[[0, -1]]))
    pad = ease(-20., -45., y) * ease(45., 18., ax)
    malar = ease(11., 37., ax) * ease(63., 42., ax) * ease(4., -29., y)
    blend = PchipInterpolator(*form["cheek_depth"])
    moved[:, 1] += retreat*pad + malar*blend(np.clip(level, *blend.x[[0, -1]]))
    return moved


def fit_portrait(ctx, form):
    """Only the welded face and its moving layers, never the caster, hair or rig."""
    from common import top_geo

    def move(points):
        return portrait_points(points, form)

    def lower_lid(points):
        # 下睑为正反两片封合的窄带。混合眨眼和颊提时只让背片中段退让，
        # 保留可见笔锋、两端与眼角处的封口，避免后层压入弯曲的下眶。
        from common.catmull import smoothstep as ease
        rear = points[len(points)//2:]
        x = abs(rear[:, 0])
        rear[:, 1] -= .19*ease(29., 41., x)*ease(51., 45., x)
        return move(points)

    for obj in ctx.objs:
        if obj.name == "head" or obj.name.startswith((
            "head_eye_", "head_eyeline_", "head_iris_", "head_cornea_", "head_crease_",
            "head_lash_", "head_lower_lash_", "head_lowerline_", "head_outer_return_",
            "head_oral", "head_teeth", "head_tongue",
        )):
            transform = lower_lid if obj.name.startswith("head_lowerline_") else move
            top_geo.remap_mm(obj, transform, tolerance=1.e-6)


def _lip_masks(mesh, oral, count):
    """逐个口型把实体上下唇沿投回同一张脸的 UV，三通道分别存晕色、底影和水光。"""
    import numpy as np
    from scipy.interpolate import LinearNDInterpolator
    from common import design, face_v8, top_geo
    from common.catmull import smoothstep

    def poses(data, keep):
        keys = data.shape_keys
        base = top_geo.read_mm(keys.reference_key.data)[keep]
        result = np.repeat(base[None], count, axis=0)
        for key in keys.key_blocks:
            if not key.name.startswith(("V8 Lip · ", "V8 Mouth · ")):
                continue
            curve = keys.animation_data.drivers.find(key.path_from_id("value"))
            weights = np.array([point.co[1] for point in curve.keyframe_points])
            delta = top_geo.read_mm(key.data)[keep] - base
            result += weights[:, None, None]*delta
        return result

    x, y, z = top_geo.read_mm(mesh.vertices).T
    mouth = face_v8.MOUTH_Z*1000.
    region = (np.abs(x) < 22.) & (np.abs(z - mouth) < 17.) & (y < -40.)
    indices = np.empty(len(mesh.loops), np.int32)
    coords = np.empty((len(indices), 2), np.float32)
    mesh.loops.foreach_get("vertex_index", indices)
    mesh.uv_layers["UV"].data.foreach_get("uv", coords.ravel())
    uv = np.empty((len(x), 2))
    uv[indices] = coords
    x0, z0, x1, z1 = design.value("facedraw", "FULL")
    origin = np.array([x0, z0])
    span = np.array([x1, z1]) - origin
    skin = uv[region]*span + origin
    # 在口周局部以每毫米 12 个采样绘制，边缘留白避免相邻格串色。
    centre = np.array([0., mouth - 1000.*design.value("facedraw", "placement")[1]])
    half = np.array([20., 16.])
    low, high = centre - half, centre + half
    w, h = (24*half).astype(int)
    xx = low[0] + (np.arange(w) + .5)/12.
    zz = high[1] - (np.arange(h)[:, None] + .5)/12.
    rim = np.arange(len(oral.vertices)).reshape(face_v8.ORAL_ROWS, face_v8.ORAL_COLS)[[0, -1]].ravel()
    for surface, contour in zip(poses(mesh, region), poses(oral, rim), strict=True):
        sample = LinearNDInterpolator(surface[:, [0, 2]], skin)
        edges = sample(contour[:, [0, 2]]).reshape(2, -1, 2)
        if not np.isfinite(edges).all() or np.any(np.diff(edges[:, :, 0]) <= 0.):
            raise ValueError("口缘超出连续的脸部贴绘区")
        lower, upper = (np.interp(xx, u, v) for u, v in edges.transpose(0, 2, 1))
        left, right = edges[0, [0, -1], 0]
        t = (2.*xx - right - left)/(right - left)
        fade = smoothstep(1., .18, np.abs(t))
        below = lower - zz
        flush = .21*np.exp(-((zz - upper - .16)/1.12)**2)
        blush = .33*np.exp(-((below - .83)/1.53)**2)
        wash = np.maximum(flush, blush)*fade
        shade = .135*np.exp(-(t/.36)**2 - ((below - 3.47)/.68)**2)
        glint = .92*np.exp(-((xx - .84)/.91)**2 - ((below - 1.55)/.36)**2)
        glint += .62*np.exp(-((xx + 1.52)/.41)**2 - ((below - 1.43)/.29)**2)
        mask = np.stack((wash, shade, glint*fade), axis=-1)
        yield np.rint(255.*mask).astype(np.uint8), (low - origin)/span, (high - origin)/span


def tint_lips(ctx, palette):
    """复用原生表情菜单的选格器，直接给皮肤底色着色，不偏移颜料或另挂唇片。"""
    import bpy
    import numpy as np
    from common import expressions, face, face_v8, toon

    objects = {o.name: o for o in ctx.objs}
    head, oral = objects["head"], objects["head_oral"]
    count = len(expressions.expressions())
    cols = expressions.TILES_IN_A_ROW
    rows = (count + cols - 1)//cols
    masks = _lip_masks(head.data, oral.data, count)
    for i, (tile, low, high) in enumerate(masks):
        h, w = tile.shape[:2]
        if i == 0:
            atlas = np.zeros((h*rows, w*cols, 3), np.uint8)
        line, col = divmod(i, cols)
        x, y = w*col, h*(rows - 1 - line)
        atlas[y:y+h, x:x+w] = tile
    path = face.save_png(str(face_v8.OUTPUT/"lip_glaze.png"), atlas)
    image = bpy.data.images.load(path, check_existing=False)
    image.colorspace_settings.name = "Non-Color"
    image.pack()

    tree = head.active_material.node_tree
    b = toon.Builder(tree)
    u, v, _ = b.sep(tree.nodes["FACE_UV0"].outputs[0])
    window = b.xyz(b.ramp(u, low[0], high[0], .002, .998, "LINEAR"),
                   b.ramp(v, low[1], high[1], .002, .998, "LINEAR"))
    choose = b.group(tree.nodes["FACE"].inputs[0].links[0].from_node.node_tree)
    b.link(window, choose.inputs[0])
    coord = b.vector_math("MULTIPLY", choose.outputs[0], (1./cols, 1./rows, 1.))
    paint = b.n("ShaderNodeTexImage", image=image, extension="EXTEND")
    paint.name = "LipGlaze"
    b.link(coord, paint.inputs[0])
    tint = tree.nodes["FACE_RGB"].inputs[6]
    colour = tint.links[0].from_socket
    for amount, ink in zip(b.sep(paint.outputs[0]), palette, strict=True):
        colour = b.mix(amount, colour, toon.lin(ink))
    b.link(colour, tint)


def shade_eyes(ctx, liner, depth):
    """暖棕紫笔锋；只对虹膜上部低亮度颜料做轻微色平衡，水光不改。"""
    def materials(prefix):
        return {o.active_material for o in ctx.objs if o.name.startswith(prefix)}

    for material in materials(("head_eyeline_", "head_lash_")):
        ramp = next(n for n in material.node_tree.nodes if n.type == "VALTORGB")
        for stop in ramp.color_ramp.elements:
            r, g, b, a = stop.color
            stop.color = (r*liner[0], g*liner[1], b*liner[2], a)

    for material in materials("head_iris_"):
        tree = material.node_tree
        pin = tree.nodes["V8_IrisPigment"].inputs[0]
        pigment = pin.links[0].from_socket
        luminance = tree.nodes.new("ShaderNodeRGBToBW")
        tree.links.new(pigment, luminance.inputs[0])
        shade = tree.nodes.new("ShaderNodeMapRange")
        shade.interpolation_type = "SMOOTHSTEP"
        shade.inputs["From Min"].default_value = .036
        shade.inputs["From Max"].default_value = .16
        shade.inputs["To Min"].default_value = 1.
        shade.inputs["To Max"].default_value = 0.
        tree.links.new(luminance.outputs[0], shade.inputs[0])
        balance = tree.nodes.new("ShaderNodeMixRGB")
        balance.name = "IrisInnerWash"
        balance.blend_type = "MULTIPLY"
        balance.inputs[2].default_value = (*depth, 1.)
        tree.links.new(shade.outputs[0], balance.inputs[0])
        tree.links.new(pigment, balance.inputs[1])
        tree.links.new(balance.outputs[0], pin)

def light(rig, menu):
    import bpy
    from common import design, host, toon
    from mathutils import Vector
    if not menu or menu.get("v8_expression_count") != 23:
        raise RuntimeError("面部菜单未绑定")
    spec = design.current()
    host.stage(spec, lights=False)
    scene = bpy.context.scene
    if spec["controls"].outfit == "full":
        # 共用打底在所有裁缝之后才入场，核对宿主产生的真实宽度而非另施一次描边。
        mm = dict(design.value("rig","ink_width_mm"))["basic_"]
        for name in ("basic_tank", "basic_shorts"):
            item = scene.objects[name]
            stroke = next(m for m in item.modifiers if m.name=="Outline" and m.type=="SOLIDIFY")
            if abs(1000.*stroke.thickness - mm) > .001:
                raise ValueError("内搭墨线和量体表不一致："+name)
            item["line_mm"],item["line_family"] = mm,"basic_"
    target = Vector((0.,-.018,1.24))
    # 从额骨斜上方向颊部过渡，副光保留耳廓和下颌反射，背光限于轮廓。
    for name, position, energy, size, rgb in (
        ("Window",(-1.22,-2.14,2.88),117.,2.15,(1.,.951,.928)),
        ("Card",(1.77,-1.20,1.73),54.,2.28,(.866,.90,1.)),
        ("Contour",(.74,1.38,2.43),96.,1.82,(.894,.943,1.)),
    ):
        source = bpy.data.lights.new(name,"AREA")
        source.energy, source.size, source.color = energy, size, rgb
        lamp = bpy.data.objects.new(name,source)
        scene.collection.objects.link(lamp)
        lamp.location = position
        lamp.rotation_euler = (target-lamp.location).to_track_quat("-Z","Y").to_euler()
    scene["portrait_design"] = spec["version"]
    scene["portrait_pose"] = rig["pose_mode"]
    toon.pixel(scene)
    bpy.context.view_layer.update()


def grade(ctx):
    """按真实绑定待办设倒壳厚度；不把压后距离或局部凹缝的颜色错当成粗细。"""
    from common import design
    rows = design.value("rig","ink_width_mm")
    multiplier = design.value("toon","INK")
    for i,skin in enumerate(ctx.mesh_w):
        if not skin.outline:
            continue  # 瞳膜、刺绣、金丝底不再加一道黑壳。
        name = skin.o.name
        match = next(((start,mm) for start,mm in rows if name.startswith(start)),None)
        if not match or not .4 <= match[1] <= 3.:
            raise ValueError("缺少分级墨线："+name)
        key,mm = match
        ctx.mesh_w[i] = skin._replace(outline=mm*.001/multiplier)
        skin.o["line_mm"] = mm
        skin.o["line_family"] = key
