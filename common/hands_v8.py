"""Post-bind rest shaping of hands, their nails and the distal forearms.

All three follow the same hand-space field. Bone rest positions, weights,
topology, UVs and clothing are preserved; only the standard pose is fanned.
"""
from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    import math

    import numpy as np
    import bpy
    from mathutils import Matrix, Vector
    from common import hands_geo as geo
    from common.design import value

    VERSION = 'hand37-v2'
    FINGERS = tuple(geo.FINGERS)
    ENABLED = value("hands_v8", "enabled")
    if ENABLED:
        WRIST_OUT_DEG = value("hands_v8", "WRIST_OUT_DEG")
        WRIST_ROLL_DEG = value("hands_v8", "WRIST_ROLL_DEG")
        FINGER_SPLAY_DEG = value("hands_v8", "FINGER_SPLAY_DEG")
        EXTEND = value("hands_v8", "EXTEND")
        SHIFT = value("hands_v8", "SHIFT")
        WIDTH_CURVE = value("hands_v8", "WIDTH_CURVE")
        HEIGHT_CURVE = value("hands_v8", "HEIGHT_CURVE")
        PALM_WIDTH = value("hands_v8", "PALM_WIDTH")
        PALM_HEIGHT = value("hands_v8", "PALM_HEIGHT")
        PALM_YC = value("hands_v8", "PALM_YC")
        PALM_ZC = value("hands_v8", "PALM_ZC")
        WEB_PAIRS = value("hands_v8", "WEB_PAIRS")
        WEB_PART = value("hands_v8", "WEB_PART")
        FOREARM_PREFIX = value("hands_v8", "forearm_prefix")
        THUMB_BONUS = value("hands_v8", "thumb_bonus")
        FOREARM_BLEND = value("hands_v8", "forearm_blend")
        WRIST_TUCK = value("hands_v8", "wrist_tuck")


    def _ss(a, b, x):
        t = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)


    def _curve(x, knots):
        """Smooth piecewise curve with flat/continuous joins (no scipy dependency)."""
        xs = np.asarray([k[0] for k in knots], dtype=float)
        ys = np.asarray([k[1] for k in knots], dtype=float)
        xa = np.asarray(x, dtype=float)
        i = np.clip(np.searchsorted(xs, xa, side='right') - 1, 0, len(xs) - 2)
        t = np.clip((xa - xs[i]) / (xs[i + 1] - xs[i]), 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)
        out = ys[i] * (1.0 - t) + ys[i + 1] * t
        out = np.where(xa <= xs[0], ys[0], np.where(xa >= xs[-1], ys[-1], out))
        return out


    def _palm(p):
        x, y, z = p.T
        sy = _curve(x, PALM_WIDTH)
        sz = _curve(x, PALM_HEIGHT)
        yc = _curve(x, PALM_YC)
        zc = _curve(x, PALM_ZC)
        q = p.copy()
        q[:, 1] = yc + (y - yc) * sy
        q[:, 2] = zc + (z - zc) * sz
        return q


    def _finger(p, f):
        """Radial slim/taper, lateral spacing shift and distal cone extension about the finger's own tube."""
        tube = geo.TUBE[f]
        pl = tube.coords(p)
        t, i, h = pl.t, pl.i, pl.h
        c = p - pl.v
        S = tube.at(tube.sides, i, h)
        B = tube.at(tube.backs, i, h)
        T = tube.at(tube.tangents, i, h)
        l = np.interp(t, tube.t, tube.line)
        l0 = float(np.interp(2.05, tube.t, tube.line))
        lt = float(tube.line[-1])
        u = np.clip((l - l0) / (lt - l0), 0.0, 1.0)
        s = u * u * (3.0 - 2.0 * u)
        ext = EXTEND[f] * s
        bonus_w = (THUMB_BONUS[0] if f == "thumb" else 0.0) * _ss(0.25, 0.80, t)
        bonus_h = (THUMB_BONUS[1] if f == "thumb" else 0.0) * _ss(0.25, 0.80, t)
        kw = _curve(t, WIDTH_CURVE) + bonus_w
        kh = _curve(t, HEIGHT_CURVE) + bonus_h
        q = c + S * (pl.side * kw)[:, None] + B * (pl.up * kh)[:, None] + T * ((pl.past + ext)[:, None])
        q[:, 1] += SHIFT[f] * _ss(0.12, 1.20, t)
        return q



    def _open_webs(q, wf):
        """Part the webs by their ownership so opposite offsets do not cancel at the fold."""
        out = q.copy()
        x, y = out[:, 0], out[:, 1]
        wx = _ss(0.055, 0.076, x) * (1.0 - _ss(0.092, 0.108, x))
        dy = np.zeros(len(q))
        for ka, kb, gy in WEB_PAIRS:
            side = np.tanh((wf[:, ka] - wf[:, kb]) / 0.025)
            wy = np.exp(-((y - gy) / 0.0045) ** 2)
            dy += WEB_PART * wx * wy * side
        out[:, 1] = y + dy
        return out


    def _warp_skin(p, wf, wp):
        q = _palm(p) * wp[:, None]
        for k, f in enumerate(FINGERS):
            w = wf[:, k]
            if np.any(w > 1.0e-6):
                q += _finger(p, f) * w[:, None]
        return _open_webs(q, wf)


    def _get_world(ob):
        me = ob.data
        co = np.empty((len(me.vertices), 3), dtype=np.float64)
        me.vertices.foreach_get('co', co.ravel())
        wm = np.asarray(ob.matrix_world, dtype=np.float64)
        return co @ wm[:3, :3].T + wm[:3, 3]


    def _set_world(ob, world):
        me = ob.data
        wm = np.asarray(ob.matrix_world, dtype=np.float64)
        inv = np.linalg.inv(wm[:3, :3])
        local = (world - wm[:3, 3]) @ inv.T
        me.vertices.foreach_set('co', local.ravel())
        me.update()


    def _refresh_finished_attributes(ob):
        """Keep stored rest and normal attributes in step with the new shape when present."""
        me = ob.data
        me.update()
        n = len(me.vertices)
        co = np.empty((n, 3), dtype=np.float32)
        me.vertices.foreach_get('co', co.ravel())
        for name in ('rest', 'rn', 'dn'):
            attr = me.attributes.get(name)
            if attr is None or attr.domain != 'POINT' or attr.data_type != 'FLOAT_VECTOR':
                continue
            if name == 'rest':
                attr.data.foreach_set('vector', co.ravel())
                continue
            nrm = np.empty((n, 3), dtype=np.float32)
            me.vertices.foreach_get('normal', nrm.ravel())
            length = np.linalg.norm(nrm, axis=1)
            ok = length > 1.0e-9
            nrm[ok] /= length[ok, None]
            nrm[~ok] = 0.0
            attr.data.foreach_set('vector', nrm.ravel())


    def _group_values(ob, name):
        me = ob.data
        vg = ob.vertex_groups.get(name)
        out = np.zeros(len(me.vertices), dtype=np.float64)
        if vg is None:
            return out
        gi = vg.index
        for v in me.vertices:
            for ge in v.groups:
                if ge.group == gi:
                    out[v.index] = ge.weight
                    break
        return out


    def _finger_skin_weights(ob, side):
        me = ob.data
        n = len(me.vertices)
        wf = np.zeros((n, len(FINGERS)), dtype=np.float64)
        wp = np.zeros(n, dtype=np.float64)
        for v in me.vertices:
            for ge in v.groups:
                name = ob.vertex_groups[ge.group].name
                base = name[:-2] if name.endswith('.' + side) else name
                if base in ('hand', 'x_wrist', 'x_half'):
                    wp[v.index] += ge.weight
                    continue
                for k, f in enumerate(FINGERS):
                    if base in (f + '1', f + '2', f + '3', 'x_' + f + '1', 'x_' + f + '2', 'x_' + f + '3'):
                        wf[v.index, k] += ge.weight
                        break
        total = wf.sum(1) + wp
        total = np.where(total > 1.0e-9, total, 1.0)
        return wf / total[:, None], wp / total


    def _finger_nail_masks(ob, side):
        me = ob.data
        wf = np.zeros((len(me.vertices), len(FINGERS)), dtype=np.float64)
        for v in me.vertices:
            for ge in v.groups:
                name = ob.vertex_groups[ge.group].name
                for k, f in enumerate(FINGERS):
                    if name in (f + '3.' + side, 'x_' + f + '3.' + side):
                        wf[v.index, k] += ge.weight
        return wf


    def _update_ink(ob, side, p_new):
        me = ob.data; n = len(me.vertices)
        # Wider/cleaner ink removal in the finger webs.
        ds = np.stack([geo.finger(p_new, f) for f in FINGERS], 1)
        near = np.sort(ds, 1)[:, 1]
        web_geo = _ss(0.0060, 0.0021, near) * _ss(0.064, 0.078, p_new[:, 0])
        attr = me.attributes.get('web')
        if attr is not None and attr.data_type == 'FLOAT' and attr.domain == 'POINT':
            old = np.empty(n, dtype=np.float32); attr.data.foreach_get('value', old)
            web_new = np.maximum(old.astype(np.float64), web_geo)
            attr.data.foreach_set('value', web_new.astype(np.float32))
        else:
            web_new = web_geo
        vg = ob.vertex_groups.get('_line')
        if vg is not None:
            old = _group_values(ob, '_line')
            root_fade = 1.0 - 0.30 * _ss(-0.036, -0.012, p_new[:, 0]) * (1.0 - _ss(0.018, 0.042, p_new[:, 0]))
            new = np.clip(old * root_fade * (1.0 - 0.22 * web_new), 0.0, 1.0)
            for i, val in enumerate(new):
                vg.add([i], float(val), 'REPLACE')


    def _pose_abduct(rig):
        """A light outward wrist/finger spread on the bound standard pose (no rest-bone edits)."""
        if rig is None or rig.type != 'ARMATURE':
            return False
        M = np.asarray(geo.M, dtype=float)
        inv_world = rig.matrix_world.inverted().to_3x3()
        frontback = (inv_world @ Vector((0.0, 1.0, 0.0))).normalized()
        # Wrist: tilt the whole bound hand outward in the frontal plane at its original head.
        for sd, s in (('L', 1.0), ('R', -1.0)):
            hb = rig.pose.bones.get('hand.' + sd)
            if hb is None:
                continue
            head = hb.head.copy()
            R = Matrix.Rotation(math.radians(-s * WRIST_OUT_DEG), 4, frontback)
            hb.matrix = Matrix.Translation(head) @ R @ Matrix.Translation(-head) @ hb.matrix
            bpy.context.view_layer.update()
            # Show the backs of the relaxed fingers, as in the turnaround.
            along_rest = Vector((float(M[0, 0] * s), float(M[1, 0]), float(M[2, 0]))).normalized()
            delta = hb.matrix.to_3x3() @ hb.bone.matrix_local.to_3x3().inverted()
            along_now = (delta @ along_rest).normalized()
            Rr = Matrix.Rotation(math.radians(-s * WRIST_ROLL_DEG), 4, along_now)
            hb.matrix = Matrix.Translation(head) @ Rr @ Matrix.Translation(-head) @ hb.matrix
            bpy.context.view_layer.update()
        # Fingers: fan around each MCP within the current palm plane.
        for sd, s in (('L', 1.0), ('R', -1.0)):
            hb = rig.pose.bones.get('hand.' + sd)
            if hb is None:
                continue
            up_rest = Vector((float(M[0, 2] * s), float(M[1, 2]), float(M[2, 2]))).normalized()
            delta = hb.matrix.to_3x3() @ hb.bone.matrix_local.to_3x3().inverted()
            up_now = (delta @ up_rest).normalized()
            for f in FINGERS:
                fb = rig.pose.bones.get(f + '1.' + sd)
                if fb is None:
                    continue
                head = fb.head.copy()
                R = Matrix.Rotation(math.radians(s * FINGER_SPLAY_DEG[f]), 4, up_now)
                fb.matrix = Matrix.Translation(head) @ R @ Matrix.Translation(-head) @ fb.matrix
                bpy.context.view_layer.update()
        rig['v8_hand37_pose'] = VERSION
        return True


    def fit(ctx, objects):
        """Sculpt the bound meshes once, including the forearm seam below the cuff."""
        if not ENABLED:
            return {"version": VERSION, "skipped": "base shape"}
        objs = {o.name: o for o in objects if getattr(o, 'type', None) == 'MESH'}
        hands = {s: objs.get('hand_' + s) for s in 'LR'}
        nails = {s: objs.get('nails_' + s) for s in 'LR'}
        if any(o is None for o in hands.values()) or any(o is None for o in nails.values()):
            raise ValueError('hands_v8 requires hand_L, hand_R, nails_L and nails_R')
        if all(hands[s].get('v8_hand37') for s in 'LR'):
            return {'version': VERSION, 'skipped': 'already fitted'}

        W = np.asarray(geo.W, dtype=np.float64)
        M = np.asarray(geo.M, dtype=np.float64)
        EL = np.asarray(geo.EL, dtype=np.float64)
        arm_axis = W - EL
        arm_len = float(np.linalg.norm(arm_axis))
        arm_u = arm_axis / arm_len
        counts = {name + side: 0 for name in ("hand_", "nails_", FOREARM_PREFIX) for side in "LR"}
        max_move = {k: 0.0 for k in counts}

        for sd, mir in (('L', 1.0), ('R', -1.0)):
            mirror = np.array([mir, 1.0, 1.0])
            # Skin
            ob = hands[sd]
            wf, wp = _finger_skin_weights(ob, sd)
            world = _get_world(ob)
            p = (world * mirror - W) @ M
            q = _warp_skin(p, wf, wp)
            world_new = (W + q @ M.T) * mirror
            _set_world(ob, world_new)
            _refresh_finished_attributes(ob)
            _update_ink(ob, sd, q)
            counts[ob.name] = int(len(p)); max_move[ob.name] = float(np.linalg.norm(q - p, axis=1).max())
            # Nails: exactly the same finger field as the skin under each plate.
            nob = nails[sd]
            wf_n = _finger_nail_masks(nob, sd)
            pw = _get_world(nob)
            pn = (pw * mirror - W) @ M
            qn = pn.copy()
            for k, f in enumerate(FINGERS):
                mask = wf_n[:, k] > 0.5
                if mask.any():
                    qn[mask] = _finger(pn[mask], f)
            qn = _open_webs(qn, wf_n)
            worldn = (W + qn @ M.T) * mirror
            _set_world(nob, worldn)
            _refresh_finished_attributes(nob)
            counts[nob.name] = int(len(pn)); max_move[nob.name] = float(np.linalg.norm(qn - pn, axis=1).max())
            # Distal forearm: exactly the same wrist/palm field in the shared
            # hand space, faded out under the untouched cuff toward the elbow.
            fob = objs.get(FOREARM_PREFIX + sd)
            if fob is not None:
                fw = _get_world(fob)
                fwc = fw * mirror
                ph = (fwc - W) @ M
                sdist = (fwc - EL) @ arm_u - arm_len
                blend = _ss(*FOREARM_BLEND, sdist)
                qp = _palm(ph)
                # Tuck the hidden forearm end further inside the slimmer, rolled wrist.
                yc = _curve(ph[:, 0], PALM_YC); zc = _curve(ph[:, 0], PALM_ZC)
                start, end, amount = WRIST_TUCK
                tuck = 1.0 - amount * _ss(start, end, sdist)
                qp[:, 1] = yc + (qp[:, 1] - yc) * tuck
                qp[:, 2] = zc + (qp[:, 2] - zc) * tuck
                qh = ph * (1.0 - blend[:, None]) + qp * blend[:, None]
                fw_new = (W + qh @ M.T) * mirror
                _set_world(fob, fw_new)
                _refresh_finished_attributes(fob)
                counts[fob.name] = int(len(ph)); max_move[fob.name] = float(np.linalg.norm(qh - ph, axis=1).max())
            hands[sd]['v8_hand37'] = VERSION
            nails[sd]['v8_hand37'] = VERSION
        bpy.context.view_layer.update()
        rig = hands['L'].parent
        if rig is None or rig.type != 'ARMATURE':
            rig = bpy.data.objects.get('RIG')
        pose_done = False
        if (rig is not None and rig.type == "ARMATURE" and rig.get("pose_mode", "standard") == "standard"
                and not rig.get("v8_hand37_pose")):
            pose_done = _pose_abduct(rig)
        scale = {
            "wrist_width": PALM_WIDTH[1][1], "wrist_height": PALM_HEIGHT[1][1],
            "palm_width": PALM_WIDTH[3][1], "palm_height": PALM_HEIGHT[3][1],
        }
        return {"version": VERSION, "scale": scale,
                'finger_extension_m': dict(EXTEND), 'finger_shift_m': dict(SHIFT), 'counts': counts,
                'max_rest_move_mm': {k: round(v * 1000.0, 3) for k, v in max_move.items()},
                'pose_abduct': pose_done, 'wrist_out_deg': WRIST_OUT_DEG, 'wrist_roll_deg': WRIST_ROLL_DEG, 'finger_splay_deg': dict(FINGER_SPLAY_DEG)}
