from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Deterministic Gemini poses applied after Ctx.finish binds the rest mesh."""

    from math import radians, sqrt
    import os

    import bpy
    from mathutils import Matrix, Quaternion, Vector
    import numpy as np

    _DISPLAY_ANKLE_Z = .09430
    _POINT_ANKLE_Z = .15753


    def _aim(rig, name: str, direction) -> None:
        """Aim one pose bone in armature space while preserving its current head."""
        pb = rig.pose.bones[name]
        head = pb.head.copy()
        current = (pb.tail - pb.head)
        if current.length < 1.0e-8:
            raise RuntimeError(f"Gemini pose bone {name} has zero length")
        target = Vector(direction)
        if target.length < 1.0e-8:
            raise ValueError(f"Gemini pose target {name} has zero direction")
        q = current.normalized().rotation_difference(target.normalized())
        matrix = q.to_matrix().to_4x4() @ pb.matrix
        matrix.translation = head
        pb.matrix = matrix
        bpy.context.view_layer.update()


    def _aim_if_present(rig, name: str, direction) -> bool:
        if rig.pose.bones.get(name) is None:
            return False
        _aim(rig, name, direction)
        return True


    def _rest_foot(rig, side: str, lift_z: float = 0.0) -> None:
        """Keep BASE foot rotation; optionally lift a display foot without editing its mesh."""
        foot = rig.pose.bones[f"foot.{side}"]
        shin = rig.pose.bones[f"shin.{side}"]
        rest = foot.bone.matrix_local.copy()
        rest.translation = shin.tail.copy()
        rest.translation.z += lift_z
        foot.matrix = rest
        bpy.context.view_layer.update()


    def _orient(bone, rotation: Matrix, origin=None) -> None:
        """Apply an armature-space rotation relative to rest, without changing bone length."""
        matrix = rotation.to_4x4() @ bone.bone.matrix_local
        matrix.translation = bone.head.copy() if origin is None else origin
        bone.matrix = matrix
        bpy.context.view_layer.update()


    def _reach(rig, first: str, second: str, goal: Vector, pole) -> None:
        """Solve a two-link limb in the plane containing the goal and the bend pole."""
        a, b = rig.pose.bones[first], rig.pose.bones[second]
        delta = goal - a.head
        distance = delta.length
        if not abs(a.length - b.length) < distance < a.length + b.length:
            raise ValueError(f"Gemini display: {second} cannot reach {tuple(goal)}")
        axis = delta.normalized()
        bend = Vector(pole)
        bend = (bend - axis * bend.dot(axis)).normalized()
        along = (a.length**2 - b.length**2 + distance**2) / (2 * distance)
        joint = a.head + axis * along + bend * sqrt(max(0.0, a.length**2 - along**2))
        _aim(rig, first, joint - a.head)
        _aim(rig, second, goal - b.head)


    def _roll_arm(rig, side: str, upper_roll: float, fore_roll: float) -> None:
        """Share pronation along the arm; keep the solved elbow and wrist fixed."""
        upper, fore = rig.pose.bones["upperarm." + side], rig.pose.bones["forearm." + side]
        solved = fore.matrix.copy()
        if upper_roll:
            upper.matrix = upper.matrix @ Matrix.Rotation(radians(upper_roll), 4, "Y")
            bpy.context.view_layer.update()
        fore.matrix = solved @ Matrix.Rotation(radians(fore_roll), 4, "Y")
        bpy.context.view_layer.update()


    def _palm(rig, side: str, along, back, curls) -> Matrix:
        """Orient the actual hand plane and flex each joint about its own palmar axis."""
        from common.hands_geo import REST_CURL, M

        # BASE's hand bone is not parallel to the metacarpals. Map the hand draft's
        # flat-finger, thumb-side and dorsal axes, mirroring both frames together.
        mirror = 1.0 if side == "L" else -1.0
        rest = Matrix(M.tolist())
        rest[0] *= mirror
        forward = Vector(along).normalized()
        across = forward.cross(Vector(back)).normalized() * mirror
        dorsal = across.cross(forward) * mirror
        rotation = Matrix((forward, across, dorsal)).transposed() @ rest.transposed()
        for finger, angles in curls.items():
            for i, angle in enumerate(angles):
                bone = rig.pose.bones.get(f"{finger}{i + 1}.{side}")
                if bone is not None:
                    flex = radians(angle - REST_CURL[finger][i])
                    bone.rotation_quaternion = Quaternion((1, 0, 0), flex)
        _orient(rig.pose.bones["hand." + side], rotation)
        return rotation


    def _head_point(rig, point) -> Vector:
        head = rig.pose.bones["head"]
        return head.matrix @ head.bone.matrix_local.inverted() @ Vector(point)


    def _carry_chain(rig, prefix: str, parent: str) -> None:
        """Carry an unparented dynamic chain with its parent after the body pose."""
        p = rig.pose.bones[parent]
        delta = p.matrix @ p.bone.matrix_local.inverted()
        if prefix.startswith("hair_"):
            # A long lock hangs from the tilted head. Its end does not follow
            # every degree of head tilt or inherit the skull fitting scale.
            c = rig.pose.bones["chest"]
            hanger = c.matrix @ c.bone.matrix_local.inverted()
        names = sorted(b.name for b in rig.pose.bones if b.name.startswith(prefix) and b.name != parent)
        for name in names:
            b = rig.pose.bones[name]
            if prefix.startswith("hair_"):
                z = b.bone.head_local.z
                falloff = .200 if prefix == "hair_s" and rig.get("v8_seated_locks") else .355
                t = max(0., min(1., (1.535-z) / falloff))
                q = t*t*(3.-2.*t)
                mount = delta.lerp(hanger, q)
                if prefix == "hair_b":
                    # Keep a clear negative space at the waist like the two
                    # banks of waves in the turnaround. Ends fall free again.
                    side = 1. if name.startswith("hair_bL") else -1.
                    spread = .090 if rig.get("gemini_pose_mode") == "standard" else .059
                    mount.translation.x += side * spread * float(np.exp(-((z-1.124)/.15)**2))
                if prefix == "hair_s":
                    t = max(0., min(1., (1.530-z) / .185))
                    # The V8 standard locks are already draped over the garment.
                    if not rig.get("v8_seated_locks"):
                        mount.translation.y -= .037*t*t*(3.-2.*t)
                    # Pass between the inward fold of the high right cuff and
                    # the front of the brooch; carry roots before the long fall.
                    if prefix == "hair_s" and b.name.startswith("hair_sR") and rig.get("gemini_pose_mode") == "display":
                        mount.translation.x += .030*t*t*(3.-2.*t)
                b.matrix = mount @ b.bone.matrix_local
            elif prefix == "gm_tail." and rig.get("gemini_pose_mode") == "display":
                # Transport the whole tassel along a progressively changing tangent.
                # Keep link lengths, the exit through the waistband and its normal.
                i = int(name.rsplit(".", 1)[-1])
                w = max(0., min(1., (i-3.)/10.))
                wave = 6.0*np.sin(np.pi*w) - 15.*w*w
                bend = Matrix.Rotation(radians(float(wave)), 4, "Y")
                m = bend @ delta @ b.bone.matrix_local
                m.translation = base if i else delta @ b.bone.head_local
                b.matrix = m
                base = m @ Vector((0., b.bone.length, 0.))
            else:
                b.matrix = delta @ b.bone.matrix_local
        bpy.context.view_layer.update()


    def _portrait(rig, lean: float) -> None:
        """Fit the whole portrait in the rig, including lashes and all expressions.

        The crown stays at the height used to calibrate the turnaround. Its jaw
        was 0.258 m below the tuft, against ~0.32 m on the drawing. Allow space
        above the raised collar. Apply tilt about the cranium, not the throat.
        """
        if "head" not in rig.pose.bones:
            return
        bone = rig.pose.bones["head"]
        bone.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        crown = Vector((0., .004, 1.757))
        center = Vector((0., .004, 1.560))
        scale = Matrix.Translation(crown) @ Matrix.Scale(1.161, 4) @ Matrix.Translation(-crown)
        roll = Matrix.Translation(center) @ Matrix.Rotation(radians(lean), 4, "Y") @ Matrix.Translation(-center)
        bone.matrix = bone.matrix @ bone.bone.matrix_local.inverted() @ roll @ scale @ bone.bone.matrix_local
        bpy.context.view_layer.update()


    def _apply_standard(rig) -> None:
        """Symmetric zero-crossing stance with both arms naturally down."""
        _portrait(rig, 0.)
        # Character left/right are mirrored.  The arm targets land the wrists near
        # (+/- .31, -.065), keeping the elbow outside the skirt envelope.
        for side, s in (("L", 1.0), ("R", -1.0)):
            _aim(rig, f"upperarm.{side}", (s * .50, -.12, -.858))
            _aim(rig, f"forearm.{side}", (s * .39, -.108, -.91))
            target = (s * .38, -.20, -.94) if rig.get("v8_seated_locks") else (s * .35, -.58, -.74)
            _aim(rig, f"hand.{side}", target)

        # Match the smaller frontal leg spacing without lowering the platform.
        # Preserve the angle to vertical and distribute the excursion in depth.
        for side, s in (("L", 1.0), ("R", -1.0)):
            _aim(rig, f"thigh.{side}", (s * .030, -.07416, -.997))
            _aim(rig, f"shin.{side}", (0.0, 0.0, -1.0))
            _rest_foot(rig, side)


    def _apply_display(rig) -> None:
        """Counterpoise over the right foot, a soft left knee and a fingertip near the smile."""
        bones = rig.pose.bones
        # _aim preserves twist. Start the solved links from rest so reapplying the
        # pose cannot accumulate forearm roll or alter the sleeve's bend plane.
        for side in "RL":
            for link in ("upperarm", "forearm", "thigh", "shin"):
                bones[f"{link}.{side}"].matrix_basis = Matrix.Identity(4)

        # Support leg follows the pelvis; the free ankle height solves the
        # rolling shoe support, not a second flat-foot constraint.
        hips = bones["hips"]
        pivot = hips.bone.head_local - Vector((0, 0, .01450))
        _orient(hips, Matrix.Rotation(radians(-4.), 3, "Z") @ Matrix.Rotation(radians(8.8), 3, "Y"), pivot)
        _orient(bones["spine"], Matrix.Rotation(radians(-7.0), 3, "Y"))
        turn = Matrix.Rotation(radians(4.0), 3, "Z") @ Matrix.Rotation(radians(-4.5), 3, "Y")
        _orient(bones["chest"], turn)
        _portrait(rig, -11.)
        _reach(rig, "thigh.R", "shin.R", Vector((-.032, .039, _DISPLAY_ANKLE_Z)), (0, -1, 0))
        _rest_foot(rig, "R")
        _reach(rig, "thigh.L", "shin.L", Vector((.130, .065, _POINT_ANKLE_Z)), (-.46, -1, 0))
        shin, foot = bones["shin.L"], bones["foot.L"]
        foot.matrix = shin.matrix @ shin.bone.matrix_local.inverted() @ foot.bone.matrix_local
        bpy.context.view_layer.update()

        # Pose the fingers first. Subtract the real wrist-to-tip vector from the
        # head-relative target so that a wrist never folds back inside the cuff.
        rotation = _palm(rig, "R", (.74, .43, .56), (0, -1, .78), {
            "thumb": (5, 16, 8), "index": (2, 6, 4), "middle": (34, 40, 19),
            "ring": (39, 46, 22), "pinky": (43, 50, 24),
        })
        wrist = bones["hand.R"]
        index = bones.get("index3.R")
        tip = _head_point(rig, (-.019, -.0875, 1.5245))
        reach = index.tail - wrist.head if index is not None else Vector((.091, .095, .074))
        _reach(rig, "upperarm.R", "forearm.R", tip - reach, (-1.22, 0, -1))
        _roll_arm(rig, "R", 17, 98)
        _orient(wrist, rotation)

        _aim(rig, "upperarm.L", (.54, -.27, -.80))
        _aim(rig, "forearm.L", (.93, -.30, .23))
        _roll_arm(rig, "L", 0, -34)
        _palm(rig, "L", (1, -.14, .035), (0, 1, .48), {
            "thumb": (-20, 8, 5), "index": (3, 7, 5), "middle": (26, 39, 17),
            "ring": (38, 45, 21), "pinky": (42, 51, 24),
        })


    def _leg_clearance(rig) -> float:
        """Minimum surface air between the two posed legs, using the real loft data.

        Every sample follows the armature deformation of its thigh/shin link from
        the bind-space centreline and radius in gemini_body, so the gate reacts to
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
            # Foot bones retain BASE rest orientation; evaluated shoe sole flatness is checked by the V3 contact audit.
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


    def display_pose_check(rig) -> dict[str, float]:
        """Check the bent elbow, exposed palms, support sole and lifted heel and the real mouth landmark."""
        bones = rig.pose.bones

        def vec(name: str) -> Vector:
            b = bones[name]
            return (b.tail - b.head).normalized()

        feet = [bones[f"foot.{s}"] for s in "RL"]
        metrics = {
            "arm_continuity.R": vec("upperarm.R").dot(vec("forearm.R")),
            "arm_continuity.L": vec("upperarm.L").dot(vec("forearm.L")),
            "wrist_continuity": min(vec("forearm." + s).dot(vec("hand." + s)) for s in "RL"),
            "left_knee_inset": bones["thigh.L"].head.x - bones["shin.L"].head.x,
            "left_knee_front": bones["shin.R"].head.y - bones["shin.L"].head.y,
            "ankle_gap": max((f.head - f.parent.tail).length for f in feet),
            "ankle_z_error": max(abs(feet[0].head.z - _DISPLAY_ANKLE_Z), abs(feet[1].head.z - _POINT_ANKLE_Z)),
            "foot_rest_error": feet[0].matrix.to_quaternion().rotation_difference(
                feet[0].bone.matrix_local.to_quaternion()).angle,
            "toe_roll": feet[1].matrix.to_quaternion().rotation_difference(
                feet[1].bone.matrix_local.to_quaternion()).angle,
            "ankle_separation": abs(feet[0].head.x - feet[1].head.x),
            "leg_clearance": _leg_clearance(rig),
        }
        checks = [
            # The old positive dot required a nearly straight, forward-pointing arm.
            # A fingertip at the face instead needs an elbow bent roughly 130 degrees.
            (-.77 <= metrics["arm_continuity.R"] <= -.50, "right elbow bend"),
            (metrics["arm_continuity.L"] >= .30, "left arm continuity"),
            (metrics["wrist_continuity"] >= .55, "hand folded into sleeve"),
            # Right heel and toe are level, the opposite shoe is pitched onto
            # the toe. Check bone continuity separately from the outsole audit.
            (metrics["left_knee_inset"] >= .025 and metrics["left_knee_front"] >= .070, "left knee"),
            (metrics["ankle_gap"] <= 1.e-5, "detached ankle"),
            (metrics["ankle_z_error"] <= 1.e-5, "ankle height targets"),
            (metrics["foot_rest_error"] <= 1.e-4, "support foot rest orientation"),
            (metrics["toe_roll"] >= .25, "left heel must lift"),
            (metrics["ankle_separation"] >= .130, "display stance width"),
            (metrics["leg_clearance"] >= .004, "leg clearance"),
        ]
        if bones.get("index3.R") is not None and bones.get("index3.L") is not None:
            right_tip = bones["index3.R"].tail
            metrics.update({
                "right_index_lip_distance": (right_tip - _head_point(rig, (0, -.0658, 1.5185))).length,
                "left_index_outward": vec("index1.L").x,
                "right_index_front": right_tip.y,
                "knuckle_extension": min(
                    (bones[f"{finger}1.{s}"].head - bones["hand." + s].head).dot(vec("forearm." + s))
                    for s in "RL" for finger in ("index", "middle", "ring", "pinky")
                ),
            })
            checks.extend((
                (metrics["right_index_lip_distance"] <= .036, "right index near lips"),
                (metrics["left_index_outward"] >= .70, "left index outward"),
                (metrics["right_index_front"] <= -.080, "right index in front of face"),
                (metrics["knuckle_extension"] >= .024, "knuckles beyond wrist"),
            ))
        failed = [label for ok, label in checks if not ok]
        if failed:
            raise RuntimeError("Gemini display pose math check failed: " + ", ".join(failed))
        return metrics


    def apply(rig, mode="standard") -> None:
        rig["gemini_pose_mode"] = mode
        if mode == "standard":
            rig["v8_seated_locks"] = True
            _apply_standard(rig)
            standard_pose_check(rig)
        else:
            _apply_display(rig)
            display_pose_check(rig)

        # The required order is parent bones, child bones, tail chain, then sleeve
        # supports.  No mesh vertices are edited after posing.
        bpy.context.view_layer.update()
        _carry_chain(rig, "gm_tail.", "hips")
        _carry_chain(rig, "hair_b", "head")
        _carry_chain(rig, "hair_s", "head")
        from . import gemini_sleeves

        gemini_sleeves.drape(rig)
        bpy.context.view_layer.update()
