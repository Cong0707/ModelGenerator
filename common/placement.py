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


def stance(rig,*,thigh,shin,upper,fore,palm,portrait_center,portrait_scale):
    import bpy
    from mathutils import Matrix, Vector
    pivot=Vector(portrait_center)
    head=rig.pose.bones["head"]
    transform=Matrix.Translation(pivot) @ Matrix.Scale(portrait_scale,4) @ Matrix.Translation(-pivot)
    head.matrix=head.matrix @ head.bone.matrix_local.inverted() @ transform @ head.bone.matrix_local
    bpy.context.view_layer.update()
    for side,s in (("L",1),("R",-1)):
        for stem, direction in (("upperarm",upper),("forearm",fore),("hand",palm),("thigh",thigh),("shin",shin)):
            x,y,z=direction
            aim(rig,f"{stem}.{side}",(s*x,y,z))
        shoe=rig.pose.bones["foot."+side]
        mat=shoe.bone.matrix_local.copy()
        mat.translation=rig.pose.bones["shin."+side].tail.copy()
        shoe.matrix=mat
        bpy.context.view_layer.update()
