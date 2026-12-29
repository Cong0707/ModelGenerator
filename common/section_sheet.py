"""运动人台的真实切片与原生照片。只测接触检查已求值的表面，不参与建模。"""
from __future__ import annotations

from dataclasses import asdict
import math


# 统一沿当次姿态的股骨轴标定，膝 = 0，髋 = 1。最后一站检查髋桥分支。
_STATIONS = (("upper", "大腿上段", .62), ("middle", "大腿中段", .40),
             ("lower", "大腿下段", .20), ("junction", "髋桥下端", .70))
_VIEWS = (("front", "正面", 0), ("side", "侧面", 90), ("back", "背面", 180), ("oblique", "前斜", 38))


def _segments(vertices, triangles, level):
    """右手局部坐标，第三轴垂直于切面，半开判定避免过顶点时重复计数。"""
    import numpy as np
    distance = vertices[:, 2] - level
    below = distance < 0.
    side = below[triangles]
    faces = triangles[side.any(axis=1) & ~side.all(axis=1)]
    end = np.roll(faces, -1, axis=1)
    crossing = below[faces] != below[end]
    a, b = faces[crossing], end[crossing]
    t = distance[a] / (distance[a] - distance[b])
    uv = vertices[a, :2] + t[:, None] * (vertices[b, :2] - vertices[a, :2])
    return uv.reshape(-1, 2, 2)


def midline(session, surfaces):
    """髋关节中点为原点。记录骨盆正中矢状面与两层实网交线的最低高程，向上为正。"""
    import numpy as np
    from .pelvis import NAME
    rig = session.rig
    left, right = (np.asarray(rig.matrix_world @ rig.pose.bones["thigh." + s].head) for s in "LR")
    centre = (left + right) / 2.
    normal = (left - right) / np.linalg.norm(left - right)
    bone = rig.pose.bones["hips"]
    up = np.asarray(rig.matrix_world @ bone.tail) - np.asarray(rig.matrix_world @ bone.head)
    up -= normal * (normal @ up)
    up /= np.linalg.norm(up)
    axes = np.stack((np.cross(up, normal), up, normal))
    result = {}
    for name in (NAME, "basic_shorts"):
        points, faces = surfaces[name]
        edges = _segments((points - centre) @ axes.T * 1000., faces, 0.)
        result[name] = float(edges[:, :, 1].min())
    return result


def _loop(meshes, level):
    """实际三角面与横平面的交线；按边相接，只取包围本侧股骨的闭环。"""
    import numpy as np
    links, sources = {}, {}
    for name, (vertices, triangles) in meshes.items():
        segments = _segments(vertices, triangles, level)
        # 同一条网格边可能反向插值；仅合并纳米级浮点尾差，不补线或取凸包。
        for first, last in segments.round(6):
            p, q = tuple(first), tuple(last)
            if p != q:
                links.setdefault(p, set()).add(q)
                links.setdefault(q, set()).add(p)
                sources[p, q] = sources[q, p] = name

    loops, visited = [], set()
    for start in links:
        if start in visited:
            continue
        chain, labels = [], set()
        prev, point = None, start
        while point not in visited and len(links[point]) == 2:
            visited.add(point)
            chain.append(point)
            a, b = links[point]
            prev, point = point, b if a == prev else a
            labels.add(sources[prev, point])
        if point != start or len(chain) < 3:
            continue
        # 穿越 +X 射线的奇偶性排除同一桥面上的另一侧，不按世界 X 截断内缘。
        polygon = np.asarray(chain)
        x, y = polygon.T
        u, v = np.roll(polygon, -1, axis=0).T
        cross = (y > 0.) != (v > 0.)
        if np.count_nonzero((x*v - u*y)[cross] / (v-y)[cross] > 0.) % 2:
            loops.append((polygon, sorted(labels)))
    if len(loops) != 1:
        raise ValueError(f"股骨截面 {level:.2f} mm：围绕骨轴的闭环数 {len(loops)}，应为 1")
    return loops[0]


def _metrics(polygon):
    """Feret 最大/最小卡径；半径离散按周长等距取样，避免三角化密度偏置。"""
    import numpy as np
    end = np.roll(polygon, -1, axis=0)
    edges = end - polygon
    lengths = np.linalg.norm(edges, axis=1)
    arc = np.r_[0., lengths.cumsum()]
    twice = polygon[:, 0]*end[:, 1] - polygon[:, 1]*end[:, 0]
    area = abs(twice.sum()) / 2.
    centre = twice @ (polygon + end) / (3.*twice.sum())
    p = polygon - centre
    long = np.linalg.norm(p[:, None] - p, axis=2).max()
    normals = np.column_stack((-edges[:, 1], edges[:, 0])) / lengths[:, None]
    short = np.ptp(p @ normals.T, axis=0).min()
    sample = np.linspace(0., arc[-1], 360, endpoint=False)
    x, y = (np.interp(sample, arc, col) for col in np.vstack((p, p[0])).T)
    radius = np.hypot(x, y)
    return dict(long_mm=long, short_mm=short, long_over_short=long/short,
                transverse_mm=np.ptp(p[:, 0]), depth_mm=np.ptp(p[:, 1]),
                radius_mm=radius.mean(), radius_cv=radius.std()/radius.mean(),
                area_mm2=area, perimeter_mm=arc[-1], circularity=4.*math.pi*area/arc[-1]**2,
                centroid_offset_mm=centre.tolist(), outline_mm=p.round(6).tolist())


def measure(session, surfaces):
    """与接触检查共用世界坐标系、渲染细分和无反壳的逐三角面数据。"""
    import numpy as np
    from .pelvis import NAME
    rig = session.rig
    result = dict(controls=asdict(session.previous))
    for side in ("L", "R"):
        bone = rig.pose.bones["thigh." + side]
        hip, knee = (np.asarray(rig.matrix_world @ point) * 1000. for point in (bone.head, bone.tail))
        length = np.linalg.norm(hip - knee)
        normal = (hip - knee) / length
        lateral = np.array([1., 0., 0.]) - normal[0]*normal
        lateral /= np.linalg.norm(lateral)
        axes = np.stack((lateral, np.cross(normal, lateral), normal))
        meshes = {}
        for name in (session.names["leg"][side], NAME):
            points, faces = surfaces[name]
            meshes[name] = ((points*1000. - knee) @ axes.T, faces)
        result[side] = dict(knee_mm=knee.tolist(), hip_mm=hip.tolist(), axes=axes.tolist())
        for key, _, fraction in _STATIONS:
            polygon, labels = _loop(meshes, length*fraction)
            origin = knee + fraction*(hip-knee)
            result[side][key] = dict(fraction=fraction, origin_mm=origin.tolist(), meshes=labels,
                                     **_metrics(polygon))
    return result


def capture(scene, raw, session):
    """四组等视幅对照；全身按站高，肩腰至膝按此次骨架的世界坐标构图。"""
    from .photography import photo
    rig = session.rig
    height = session.previous.height
    shoulder, knee = ((rig.matrix_world @ rig.pose.bones[bone].head).z
                      for bone in ("upperarm.L", "shin.L"))
    shots = {}
    for prefix, z, span, pixels in (("figure", height/2., 1.10*height, (640, 1280)),
                                    ("curve", (shoulder+knee)/2., 1.22*(shoulder-knee), (720, 1200))):
        for angle, title, yaw in _VIEWS:
            key = prefix + "_" + angle
            item = photo(scene, raw, key, (0., 0., z), span, yaw, pixels=pixels, samples=18)
            shots[key] = dict(item, title=title, center_z=z)
    return shots


def _sections(pen, top, width, current, previous):
    """实测轮廓以各自面积重心重合。所有切面同一毫米标尺，不拉伸为等宽。"""
    from .plates import _GAP, _GRID, _INK, _TEAL, text
    old_ink = (176, 93, 36)
    levels = (current, previous) if previous else (current,)
    extent = max(math.hypot(x, y) for data in levels for side in "LR" for key, _, _ in _STATIONS
                 for x, y in data[side][key]["outline_mm"])
    scale = 137. / extent
    for side, label in (("L", "左"), ("R", "右")):
        for column, (key, title, fraction) in enumerate(_STATIONS):
            x = _GAP + column*(width + _GAP)
            cx, cy = x + width//2, top + 206
            item = current[side][key]
            pen.rectangle((x, top, x+width-1, top+469), fill="white")
            pen.text((x+20, top+12), f"{label}  /  {title}     {fraction:.0%}", font=text(27, True), fill=_INK)
            pen.text((x+width-20, top+16), f'Z  {item["origin_mm"][2]:.1f} mm',
                     anchor="ra", font=text(21), fill=_TEAL)
            pen.line((cx-155, cy, cx+155, cy), fill=_GRID, width=2)
            pen.line((cx, cy-145, cx, cy+145), fill=_GRID, width=2)
            # 正面朝下，+X 向右。灰色虚圆只表示本次切片的等面积圆。
            r = math.sqrt(item["area_mm2"] / math.pi)*scale
            for angle in range(0, 360, 12):
                pen.arc((cx-r, cy-r, cx+r, cy+r), angle, angle+7, fill=(138, 154, 165), width=3)
            for data in reversed(levels):
                row = data[side][key]
                if row["fraction"] != fraction:
                    raise ValueError("截面记录与当前取样位置不符")
                points = [(cx+u*scale, cy-v*scale) for u, v in row["outline_mm"]]
                pen.line(points + points[:1], fill=_TEAL if data is current else old_ink, width=4)
            a, b = x+20, x+20+50*scale
            pen.line((a, cy+118, b, cy+118), width=3, fill=_INK)
            for tick in (a, b):
                pen.line((tick, cy+112, tick, cy+124), width=2, fill=_INK)
            pen.text((a, cy+82), "50 mm", font=text(18), fill=_INK)
            pen.text((cx, top+363), f'长短径  {item["long_mm"]:.1f} / {item["short_mm"]:.1f} mm     比  {item["long_over_short"]:.4f}',
                     anchor="mm", font=text(24, True), fill=_TEAL)
            pen.text((cx, top+403), f'半径 CV  {item["radius_cv"]:.2%}      圆度  {item["circularity"]:.4f}',
                     anchor="mm", font=text(23), fill=_INK)
            if previous:
                old = previous[side][key]
                caption = f'基线比  {old["long_over_short"]:.4f}     CV  {old["radius_cv"]:.2%}     圆度  {old["circularity"]:.4f}'
                pen.text((cx, top+443), caption, anchor="mm", font=text(21), fill=old_ink)
            else:
                caption = f'横宽  {item["transverse_mm"]:.1f} mm      前后  {item["depth_mm"]:.1f} mm'
                pen.text((cx, top+443), caption, anchor="mm", font=text(21), fill=_INK)
        top += 470 + _GAP
    return top


def assemble(raw, target, shots, midline):
    """只拼已拍原片。可选基线仅取同一人台、同一档位的实测轮廓，不加载外部模型。"""
    import json
    from .plates import _BAND, _GAP, _INK, _TEAL, _TOP, _caption, _save, page, proof, text
    record = json.loads((raw / "section_record.json").read_text(encoding="utf8"))
    current = record["sections"]["neutral"]
    previous = None
    baseline = raw / "previous_sections.json"
    if baseline.is_file():
        if baseline.resolve() != baseline:
            raise ValueError("截面基线不可重定向")
        data = json.loads(baseline.read_text(encoding="utf8"))
        previous = data["sections"]["neutral"]
        if data["profile"] != record["profile"] or previous["controls"] != current["controls"]:
            previous = None
            print("SECTION_BASELINE_SKIPPED 人台或量体参数不同，未叠加", flush=True)
    width, edge = 576, 380
    rows = (("全身", ["figure_"+v for v, _, _ in _VIEWS], width, 2*width),
            ("肩腰至膝", ["curve_"+v for v, _, _ in _VIEWS], width, 5*width//3),
            ("", ["front", "side", "back", "oblique", "rear", "rise"], edge, edge),
            ("", ["move_"+str(i) for i in (0, 1, 2, 3, 6, 7)], edge, edge))
    height = _TOP + 2*(470+_GAP) + sum(h+_BAND+_GAP for _, _, _, h in rows) + 48
    legend = "青线：实测    /    " + ("橙线：同档基线    /    " if previous else
                                "旧档参数不同，未叠加    /    " if baseline.is_file() else "")
    board, pen = page("06   /   运动人台   ·   股骨切面与全身曲线",
                      legend + "灰虚线：等面积圆    /    膝 0 → 髋 100%    /    正面朝下    /    圆度 4πA/P²",
                      _GAP + 4*(width+_GAP), height)
    y = _sections(pen, _TOP, width, current, previous)
    views = {**shots, **record["shots"]}
    for prefix, keys, w, h in rows:
        for column, key in enumerate(keys):
            x = _GAP + column*(w+_GAP)
            item = views[key]
            label = (prefix + " · " if prefix else "") + item["title"]
            _caption(pen, x, y, w, label, accent=key.startswith(("figure_", "move_")))
            board.paste(proof(raw / item["file"], (w, h)), (x, y+_BAND))
            if key.startswith("figure_"):
                for tick in range(0, round(current["controls"]["height"]*100)+1, 20):
                    line = y + _BAND + round(h*(.5+(item["center_z"]-tick/100.)/item["span"]))
                    pen.line((x, line, x+13, line), fill=_TEAL, width=2)
                    pen.text((x+20, line), str(tick) + " cm", font=text(16), fill=_TEAL, anchor="lm")
            if key in midline:
                level = midline[key]["body_pelvis"]
                change = level - midline["neutral"]["body_pelvis"]
                label = f"中桥 {level:+.1f}   /   较站姿 {change:+.1f} mm"
                pen.text((x+w//2, y+_BAND+h+25), label, fill=_INK, font=text(22), anchor="mm")
        y += h+_BAND+_GAP
    return _save(board, target / "anatomy_m9_closeup.png")
