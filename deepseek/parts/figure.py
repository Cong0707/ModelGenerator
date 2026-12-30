"""骨位先落到上臂支点，再把锁骨、腰肋与颈项过渡给同一份身体。"""
from __future__ import annotations


def construct(p):
    from common import shoulders_v8, form_v8, legs_v8
    rest = tuple(p.ctx.objs)
    # 后续打版必须使用同一批实际修形，不可以让公共补全阶段执行两次。
    p.shape(shoulders_v8, rest)
    p.neck(rest)
    p.shape(form_v8, rest)
    p.shape(legs_v8, rest)
    p.run(_check_landmarks, p.ctx)
    p.tailors.insert(0, _brachial_fan)


def _check_landmarks(ctx):
    import numpy as np
    from common import design, mesh_io
    names = design.value("body", "names")
    bodies = {o.name: o for o in ctx.objs}
    pivot = np.asarray(design.value("shoulders_v8", "pivot"), float) * .001
    joints = {bone.name: bone for bone in ctx.bones}
    for side, sign in (("L", 1), ("R", -1)):
        shoulder = np.asarray(joints["upperarm." + side].head)
        if np.linalg.norm(shoulder - pivot * (sign,1,1)) > .0002:
            raise ValueError("肩帽与臂枢轴脱节：" + side)
        for part in ("upperarm", "forearm", "leg"):
            mesh = bodies[names[part][side]].data
            P = mesh_io.positions(mesh)
            if not np.isfinite(P).all() or np.min(np.ptp(P, axis=0)) < .01:
                raise ValueError("肢段退化：" + mesh.name)
    torso = bodies[names["torso"]]
    torso["cut_shoulder_span_mm"] = float(2000.*pivot[0])


def _brachial_fan(ctx):
    """将肱骨和尺骨各自的权重混成一条连续腕肘带，肩、手和补偿骨保留原份额。"""
    import numpy as np
    from common import design, mesh_io
    names = design.value("body", "names")
    bones = {b.name: b for b in ctx.bones}
    slots = {s.o.name: i for i, s in enumerate(ctx.mesh_w)}
    for side in ("L", "R"):
        keys = ("upperarm." + side, "forearm." + side)
        shoulder, joint = map(np.asarray, (bones[keys[0]].head, bones[keys[1]].head))
        wrist = np.asarray(bones[keys[1]].tail)
        a, b = joint - shoulder, wrist - joint
        axis = a / np.linalg.norm(a) + b / np.linalg.norm(b)
        axis /= np.linalg.norm(axis)
        # 随屈肌与伸肌分配不同长度的活动区，避免弯曲和旋前同时挤在最细的环带。
        ring = []
        for part in ("upperarm", "forearm"):
            slot = slots[names[part][side]]
            skin = ctx.mesh_w[slot]
            xyz = mesh_io.positions(skin.o.data)
            dist = (xyz - joint) @ axis
            back = np.clip((xyz[:, 1] - joint[1]) / .033, -1., 1.)
            t = np.clip(.50 + .5 * dist / (.066 + .008 * back), 0., 1.)
            ratio = t * t * (3. - 2. * t)
            total = np.zeros(len(xyz))
            kept = []
            for key, ids, values in skin.weights:
                if key in keys:
                    np.add.at(total, ids, values)
                else:
                    kept.append((key, ids, values))
            for key, fraction in zip(keys, (1. - ratio, ratio), strict=True):
                mask = np.flatnonzero(total * fraction > 0.)
                kept.append((key, mask, total[mask] * fraction[mask]))
            ctx.mesh_w[slot] = skin._replace(weights=kept)
            edge = slice(-37,-1) if part == "upperarm" else slice(0,36)
            ring.append(np.column_stack((xyz[edge], ratio[edge], total[edge])))
        if np.max(np.abs(ring[0] - ring[1])) > 1.e-5:
            raise ValueError("肘截面坐标或权重不连续：" + side)
