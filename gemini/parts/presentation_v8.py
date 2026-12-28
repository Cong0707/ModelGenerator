from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini V8: a rising left fingertip and a low, open right hand.

    Apply to the assembled standard pose, after the fitted locks have been seated.
    Only the two arm chains move. In particular, do not remount the hair, shift the
    pelvis, or run the legacy display drape after applying this pose.
    """

    from math import radians

    import bpy
    from mathutils import Matrix, Vector

    from common.hands_geo import FINGERS, M, REST_CURL


    def _swing(bone, direction, roll=0.0) -> None:
        """Aim in rig space, then pronate around the new long axis at the same pivot."""
        swing = (bone.tail - bone.head).rotation_difference(Vector(direction))
        matrix = swing.to_matrix().to_4x4() @ bone.matrix @ Matrix.Rotation(radians(roll), 4, "Y")
        matrix.translation = bone.head
        bone.matrix = matrix
        bpy.context.view_layer.update()


    def _gesture(bones, side, along, back, curls) -> None:
        # The wrist bone is not parallel to the flat fingers. Map the mirrored
        # palm draft instead, so the pointing direction is independent of roll.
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


    def apply(rig: bpy.types.Object) -> None:
        """Pose the arms on the V8 standard assembly without accumulating twist."""
        bones = rig.pose.bones
        for side in "LR":
            for link in ("upperarm", "forearm"):
                bones[f"{link}.{side}"].matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()

        # Arm directions in rig space; the two distinct sleeve darts follow the
        # forearm rolls. Finger triples are absolute MCP/PIP/DIP curls in degrees.
        _swing(bones["upperarm.L"], (.54, -.27, -.80))
        _swing(bones["forearm.L"], (.80, -.32, .53), -34)
        _gesture(bones, "L", (.76, -.14, .60), (0, 1, .26), (
            (-14, 8, 5), (3, 7, 4), (19, 26, 12), (27, 32, 16), (30, 38, 19),
        ))

        _swing(bones["upperarm.R"], (-.68, -.16, -.72))
        _swing(bones["forearm.R"], (-.58, -.34, -.75), -32)
        _gesture(bones, "R", (-.71, -.32, -.64), (-.58, -1, .40), (
            (-6, 6, 3), (8, 10, 5), (15, 16, 8), (21, 24, 11), (26, 27, 12),
        ))
        rig["gemini_pose_mode"] = "display"
