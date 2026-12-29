"""Rest-space presentation controls operating on the production skeleton."""
from __future__ import annotations


def aim(rig, name, direction):
    import bpy
    from mathutils import Vector
    bone=rig.pose.bones[name]
    current=bone.tail-bone.head
    target=Vector(direction)
    if min(current.length,target.length)<1e-8:
        raise ValueError(f"零长度瞄准：{name}")
    rotation=current.normalized().rotation_difference(target.normalized())
    result=rotation.to_matrix().to_4x4() @ bone.matrix
    result.translation=bone.head.copy()
    bone.matrix=result
    bpy.context.view_layer.update()


def head_draft(skull_mesh, start, end):
    """Match an authored heads-tall proportion using the actual unadorned cranium.

    With pivot P and scale s, crown height is Pz + s*(top-Pz). Divide by
    the scaled skull span to solve for s. Final floor-to-crown calibration
    and the continuous head-ratio control are applied later by Fitting.
    """
    from mathutils import Vector
    from . import design, mesh_io

    controls = design.current()["controls"]
    skull = mesh_io.positions(skull_mesh)
    lo, hi = float(skull[:, 2].min()), float(skull[:, 2].max())
    pivot = Vector(start) + controls.head_pivot * (Vector(end) - Vector(start))
    span = controls.head_units*(hi-lo) - (hi-pivot.z)
    if span <= 0.:
        raise ValueError("无效的头骨站高或头身数")
    return pivot.z / span, pivot


def frame_head(rig):
    import bpy
    from mathutils import Matrix
    head = rig.pose.bones["head"]
    rest = head.bone
    scale, pivot = head_draft(bpy.context.scene.objects["head"].data, rest.head_local, rest.tail_local)
    transform = Matrix.Translation(pivot) @ Matrix.Scale(scale, 4) @ Matrix.Translation(-pivot)
    head.matrix = head.matrix @ rest.matrix_local.inverted() @ transform @ rest.matrix_local
    rig["head_draft_scale"] = scale
    bpy.context.view_layer.update()


def stance(rig, *, thigh, shin, upper, fore, palm):
    import bpy
    for side,s in (("L",1),("R",-1)):
        for stem, direction in (("upperarm",upper),("forearm",fore),("hand",palm),("thigh",thigh),("shin",shin)):
            x,y,z=direction
            aim(rig,f"{stem}.{side}",(s*x,y,z))
        shoe=rig.pose.bones["foot."+side]
        mat=shoe.bone.matrix_local.copy()
        mat.translation=rig.pose.bones["shin."+side].tail.copy()
        shoe.matrix=mat
        bpy.context.view_layer.update()


def carry(rig, links, parent, *, second=None, blend=None, shift=None):
    """Propagate rest→pose matrices to unparented links, with optional two-anchor falloff.
    blend(name, rest_head) permits a chain to ease from its pin to another bone.
    An optional shift uses the same rest point; no transform accumulates on reapplication.
    """
    import bpy
    bones = rig.pose.bones
    def delta(key):
        joint = bones[key]
        return joint.matrix @ joint.bone.matrix_local.inverted()
    origin = delta(parent)
    target = delta(second) if second is not None else None
    if (target is None) != (blend is None):
        raise ValueError("双锚跟随需要同时提供第二支点与混合权重")
    for name in links:
        b = bones[name]
        rest = b.bone.head_local
        matrix = origin.copy() if target is None else origin.lerp(target, blend(name, rest))
        if shift is not None:
            matrix.translation += shift(name, rest)
        b.matrix = matrix @ b.bone.matrix_local
    bpy.context.view_layer.update()


def swing(bone, direction, roll=0.0) -> None:
    """Aim in rig space, then pronate around the new long axis at the same pivot."""
    from math import radians
    import bpy
    from mathutils import Matrix, Vector
    swing = (bone.tail - bone.head).rotation_difference(Vector(direction))
    matrix = swing.to_matrix().to_4x4() @ bone.matrix @ Matrix.Rotation(radians(roll), 4, "Y")
    matrix.translation = bone.head
    bone.matrix = matrix
    bpy.context.view_layer.update()


def gesture(bones, side, along, back, curls) -> None:
    # The wrist bone is not parallel to the flat fingers. Map the mirrored
    # palm draft instead, so the pointing direction is independent of roll.
    from math import radians
    import bpy
    from mathutils import Matrix, Vector
    from .hands_geo import FINGERS, M, REST_CURL
    sign = 1 if side == "L" else -1
    rest = Matrix(M.tolist())
    rest[0] *= sign
    forward = Vector(along).normalized()
    across = forward.cross(Vector(back)).normalized() * sign
    dorsal = across.cross(forward) * sign
    rotation = Matrix((forward, across, dorsal)).transposed() @ rest.transposed()
    for finger, angles in zip(FINGERS, curls, strict=True):
        for i, angle in enumerate(angles):
            flex = radians(angle - REST_CURL[finger][i])
            bones[f"{finger}{i + 1}.{side}"].matrix_basis = Matrix.Rotation(flex, 4, "X")
    wrist = bones["hand." + side]
    matrix = rotation.to_4x4() @ wrist.bone.matrix_local
    matrix.translation = wrist.head
    wrist.matrix = matrix
    bpy.context.view_layer.update()
