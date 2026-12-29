"""A single support pose for construction and a hand gesture for presentation."""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector
    from common.placement import carry, gesture, stance, swing

    def _leg_clearance(rig) -> float:
        """Minimum surface air between the two posed legs, using the real loft data.

        Every sample follows the armature deformation of its thigh/shin link from
        the bind-space centreline and radius in the shared loft, so the gate reacts to
        both pose targets and any future section edit in the body module.
        """
        from common import body as gb

        bones = rig.pose.bones
        pts: dict[str, list[tuple[np.ndarray, float]]] = {}
        for side, sd in (("R", -1.0), ("L", 1.0)):
            cloud: list[tuple[np.ndarray, float]] = []
            for name, z0, z1 in (("thigh", .95, .52), ("shin", .52, .30)):
                bone = bones[name + "." + side]
                rest0, rest1 = bone.bone.head_local, bone.bone.tail_local
                rest_dir = (rest1 - rest0).normalized()
                posed_dir = (bone.tail - bone.head).normalized()
                rot = rest_dir.rotation_difference(posed_dir).to_matrix()
                for s in np.linspace(0., 1., 31):
                    z = z0 + (z1 - z0) * s
                    bind = Vector((sd * float(gb._LEG_CX(z)), float(gb._LEG_CY(z)), z))
                    posed = bone.head + rot @ (bind - rest0)
                    cloud.append((np.array(posed), float(gb._LEG_R(z))))
            pts[side] = cloud
        best = 1.0
        for p, r in pts["L"]:
            for q, t in pts["R"]:
                best = min(best, float(np.linalg.norm(p - q) - r - t))
        return best


    def standard_pose_check(rig) -> dict[str, float]:
        """Local mathematical gate for the no-intersection standard stance."""
        bones = rig.pose.bones

        def vec(name: str) -> Vector:
            b = bones[name]
            return (b.tail - b.head).normalized()

        def head(name: str) -> Vector:
            return bones[name].head.copy()

        vl, vr = vec("upperarm.L"), vec("upperarm.R")
        fl, fr = vec("forearm.L"), vec("forearm.R")
        tl, tr = vec("thigh.L"), vec("thigh.R")
        sl, sr = vec("shin.L"), vec("shin.R")
        hl, hr = head("hand.L"), head("hand.R")
        al, ar = head("shin.L"), head("shin.R")
        metrics = {
            "arm_mirror": max(abs(vl.x + vr.x), abs(vl.y - vr.y), abs(vl.z - vr.z)),
            "forearm_mirror": max(abs(fl.x + fr.x), abs(fl.y - fr.y), abs(fl.z - fr.z)),
            "leg_mirror": max(abs(tl.x + tr.x), abs(tl.y - tr.y), abs(tl.z - tr.z)),
            "wrist_x_min": min(abs(hl.x), abs(hr.x)),
            "wrist_y_error": max(abs(hl.y + .065), abs(hr.y + .065)),
            "ankle_x_min": min(abs(al.x), abs(ar.x)),
            # Foot bones retain BASE rest orientation; evaluated shoe sole flatness is checked at the end of fitting.
            "arm_continuity": min(vl.dot(fl), vr.dot(fr)),
            "leg_continuity": min(tl.dot(sl), tr.dot(sr)),
            "foot_rest_error": max(
                bones["foot.L"].matrix.to_quaternion().rotation_difference(bones["foot.L"].bone.matrix_local.to_quaternion()).angle,
                bones["foot.R"].matrix.to_quaternion().rotation_difference(bones["foot.R"].bone.matrix_local.to_quaternion()).angle,
            ),
            "leg_clearance": _leg_clearance(rig),
        }
        checks = (
            (metrics["arm_mirror"] <= .025, "arm mirror"),
            (metrics["forearm_mirror"] <= .025, "forearm mirror"),
            (metrics["leg_mirror"] <= .025, "leg mirror"),
            (metrics["wrist_x_min"] >= .295, "wrist outside skirt"),
            (metrics["wrist_y_error"] <= .030, "wrist front placement"),
            (metrics["ankle_x_min"] >= .064, "ankle separation"),
            (metrics["arm_continuity"] >= .70, "arm continuity"),
            (metrics["leg_continuity"] >= .92, "leg continuity"),
            (metrics["foot_rest_error"] <= 1.0e-4, "foot rest orientation"),
            (metrics["leg_clearance"] >= .004, "leg clearance"),
        )
        failed = [label for ok, label in checks if not ok]
        if failed:
            raise RuntimeError("Gemini standard pose math check failed: " + ", ".join(failed))
        return metrics


    def apply(rig):
        """Establish the geometric support once, before the shell seats are cut."""
        from . import gemini_sleeves
        rig["gemini_pose_mode"] = "standard"
        rig["v8_seated_locks"] = True
        stance(rig, upper=(.50, -.12, -.858), fore=(.39, -.108, -.91), palm=(.38, -.20, -.94),
               thigh=(.030, -.07416, -.997), shin=(0., 0., -1.))
        standard_pose_check(rig)

        def section(stem):
            return sorted(b.name for b in rig.pose.bones if b.name.startswith(stem))

        def fall(name, pt):
            depth = .20 if name.startswith("hair_s") else .355
            t = max(0., min(1., (1.535 - pt.z) / depth))
            return t*t*(3. - 2.*t)

        def spread(name, pt):
            side = 1. if name.startswith("hair_bL") else -1.
            return Vector((side * .090 * float(np.exp(-((pt.z - 1.124) / .15)**2)), 0., 0.))

        carry(rig, section("gm_tail."), "hips")
        carry(rig, section("hair_b"), "head", second="chest", blend=fall, shift=spread)
        carry(rig, section("hair_s"), "head", second="chest", blend=fall)
        gemini_sleeves.drape(rig)
        bpy.context.view_layer.update()


    def present(rig: bpy.types.Object) -> None:
        """Pose the arms after fitting without accumulating twist."""
        bones = rig.pose.bones
        for side in "LR":
            for link in ("upperarm", "forearm"):
                bones[f"{link}.{side}"].matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()

        # Arm directions in rig space; the two distinct sleeve darts follow the
        # forearm rolls. Finger triples are absolute MCP/PIP/DIP curls in degrees.
        swing(bones["upperarm.L"], (.54, -.27, -.80))
        swing(bones["forearm.L"], (.80, -.32, .53), -34)
        gesture(bones, "L", (.76, -.14, .60), (0, 1, .26), (
            (-14, 8, 5), (3, 7, 4), (19, 26, 12), (27, 32, 16), (30, 38, 19),
        ))

        swing(bones["upperarm.R"], (-.68, -.16, -.72))
        swing(bones["forearm.R"], (-.58, -.34, -.75), -32)
        gesture(bones, "R", (-.71, -.32, -.64), (-.58, -1, .40), (
            (-6, 6, 3), (8, 10, 5), (15, 16, 8), (21, 24, 11), (26, 27, 12),
        ))
        for side, upward in (("L", True), ("R", False)):
            upper, lower = (bones[k + "." + side] for k in ("upperarm", "forearm"))
            if (upper.tail-lower.head).length > 1.e-4 or ((lower.tail-lower.head).z > 0) != upward:
                raise RuntimeError("展示手势失去肘腕连续性：" + side)
        rig["gemini_pose_mode"] = "display"
