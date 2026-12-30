"""量体后的自然迎宾姿。轴向用骨架空间，角度用度；头颈保留量体给出的正位。"""
from __future__ import annotations


# 每侧从肩到指尖：上臂、前臂、旋前、掌长轴、手背参考向量、指节收拢量。
# X 按离开身体的方向记录，Y 负向朝前。两手都低于腰，肘比腕更靠后。
_ARMS = {
    "standard": {
        "L": ((.288, -.113, -.953), (.569, -.53, -.66), 16.,
              (.841, -.381, -.378), (.014, -1., .258), .91),
        "R": ((.28, -.128, -.951), (.556, -.529, -.678), 15.,
              (.812, -.391, -.427), (.053, -1., .226), 1.01),
    },
    "display": {
        "L": ((.285, -.153, -.946), (.635, -.566, -.526), 34.,
              (.829, -.399, -.394), (.04, -1., .55), .86),
        "R": ((.242, -.120, -.963), (.552, -.518, -.653), 27.,
              (.730, -.437, -.526), (.12, -1., .42), 1.12),
    },
}

# 拇、食、中、无名、小指：三节绝对屈角，末列是掌背轴上的额外张角。
# 拇指离掌，食指轻引，中间两指逐渐弯入，短小指在外轮廓上略放松。
_FINGERS = (
    ((-6., 5., 3.), -8.),
    ((4., 7., 3.), -6.1),
    ((9., 13., 6.), -.4),
    ((12., 18., 10.), 3.0),
    ((13., 21., 11.), 10.4),
)


def _open_hand(bones, side, sign, along, back, close):
    from math import radians
    import bpy
    from mathutils import Matrix, Vector
    from common.hands_geo import FINGERS
    from common.placement import gesture

    curls = tuple(tuple(angle * close for angle in curl) for curl, _ in _FINGERS)
    gesture(bones, side, along, back, curls)
    # gesture 重写了每节的局部屈角，之后再在掌面内分指。只转指根，
    # 不动腕部跟踪、关节半转辅助骨，也不让各节共同绕手腕公转。
    forward = Vector(along).normalized()
    normal = forward.cross(Vector(back)).cross(forward).normalized()
    for name, (_, spread) in zip(FINGERS, _FINGERS, strict=True):
        base = bones[f"{name}1.{side}"]
        matrix = Matrix.Rotation(radians(sign * spread), 4, normal) @ base.matrix
        matrix.translation = base.head.copy()
        base.matrix = matrix
    bpy.context.view_layer.update()


def display(rig, pose):
    """在公共腕部精修之后调用；重复切换两种站姿不累积旋前或指根旋转。"""
    if pose not in _ARMS:
        raise ValueError(f"未知站姿：{pose}")

    import bpy
    from mathutils import Matrix, Vector
    from common.placement import aim, swing

    bones = rig.pose.bones
    for side in ("L", "R"):
        for part in ("shoulder", "upperarm", "forearm", "hand", "thigh", "shin", "foot"):
            bones[f"{part}.{side}"].matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()

    for side, sign in (("L", 1), ("R", -1)):
        def outward(axis):
            x, y, z = axis
            return sign * x, y, z

        # 让肩峰沿锁骨轻退，保持肩颈相接处的自然斜率；不改动头部缩放。
        shoulder = bones["shoulder." + side]
        aim(rig, shoulder.name, shoulder.tail - shoulder.head + Vector((0., .003, -.0015)))
        upper, fore, roll, along, back, close = _ARMS[pose][side]
        # 抽褶胸甲比净体厚。落肩展示时让肘先离开腋窝，回收前臂，保留掌面方向。
        if "corset_basque" in bpy.context.scene.objects:
            arm_gap = .157 if pose == "standard" else .179
            upper = (upper[0]+arm_gap, upper[1]+.019, upper[2]+.045)
            fore = (fore[0]-.058, fore[1]-.019, fore[2]-.011)
        swing(bones["upperarm." + side], outward(upper))
        swing(bones["forearm." + side], outward(fore), sign * roll)
        _open_hand(bones, side, sign, outward(along), outward(back), close)

        # 膝盖略向前，踝回到髋下。两姿共用同一落点和静息足底方向。
        aim(rig, "thigh." + side, outward((-.026, -.052, -.998)))
        aim(rig, "shin." + side, outward((-.009, .044, -.999)))
        foot = bones["foot." + side]
        mat = foot.bone.matrix_local.copy()
        mat.translation = bones["shin." + side].tail.copy()
        foot.matrix = mat
        bpy.context.view_layer.update()

        for a, b in (("shoulder", "upperarm"), ("upperarm", "forearm"),
                     ("forearm", "hand"), ("thigh", "shin"), ("shin", "foot")):
            gap = bones[a + "." + side].tail - bones[b + "." + side].head
            if gap.length > .0001:
                raise RuntimeError(f"{pose} {side} 关节断开：{a} → {b}，间距 {gap.length:.6f} m")
    rig["pose_mode"] = pose
