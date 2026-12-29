"""连续的骨盆分叉。保留躯干、双腿的采样环，桥面与运动短裤共用边流。"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from common import design
from common.catmull import smoothstep as _ease

NAME = "body_pelvis"
_SIDES = (("L", 1), ("R", -1))
# 以原腰髋底环为基准，单位 mm。两道减线之间保留常规支撑环。
_DEPTH = 100.
_FREE = .280  # Earliest independent radial course, measured along the fork.
# 多列保留至前后分叉完全展开，减线不再挤在同一条斜褶上。
_BOWL = ((192, 0.), (192, .18), (144, .36), (144, .56), (96, .78), (96, 1.))
_ROOT = tuple((72, t) for t in (0., .030, .061, .096, .135, .178, .224, .272, .323, .376,
                                 .430, .487, .544, .601, .655, .707, .756)) + (
    (48, .802), (48, .844), (48, .883), (36, .922), (36, .961), (36, 1.))


def _station(rows, i):
    """将减线处三个连续点错开成菱形，曲面和 UV 在同一参数位置取样。"""
    n, t = rows[i]
    out = np.full(n, t)
    if i + 1 < len(rows):
        m, next_t = rows[i + 1]
        if m < n:
            step = 2 * n // (n - m)
            k = np.abs(np.arange(n) % step - step // 2)
            span = min(t - rows[i-1][1], next_t - t)
            out += span * (.20 * (k == 1) - .32 * (k == 0))
    return out


def _panels(rings, rows, rect, *, mirror=False):
    """朝下铺带；每组 6→4 或 8→6 在中心用一个回折四边形收掉两列。"""
    u, v, width, height = rect
    for row, (upper, lower) in enumerate(zip(rings, rings[1:])):
        n, m = len(upper), len(lower)
        # 环首只在展开的 UV 上重复。上沿从 i 到 i+1，下沿从 j 到 j+1。
        j = np.arange(m)
        i = j.copy()
        first = n + 1
        if n > m:
            step = 2 * m // (n - m)
            i += 2 * ((j + step // 2) // step)
        faces = np.column_stack((i, first + j, first + j + 1, i + 1))
        if n > m:
            at = j % step == step // 2
            k = i[at]
            faces = np.vstack((faces, np.column_stack((k-2, first + j[at], k, k-1))))
        ids = np.r_[upper, upper[0], lower, lower[0]]
        a, b = _station(rows, row), _station(rows, row + 1)
        x = np.r_[np.linspace(0., 1., n+1), np.linspace(0., 1., m+1)]
        y = 1. - np.r_[a, a[0], b, b[0]]
        if mirror:
            faces = faces[:, ::-1]
            x = 1. - x
        uv = np.column_stack((u + width*x, v + height*y))
        yield ids[faces], uv[faces]


def layout():
    """返回外向四边面、逐角 UV、腰髋环、前至后中桥和左右腿环，均从上到下。

    首 192 点与下躯干底环同序，末 72 点为左右腿上环各 36 点。第 0 腿环
    复用腰髋和中桥索引，后续 16 道 72 列支撑环供裤口逐列取样。
    """
    start = 0

    def row(n):
        nonlocal start
        start += n
        return np.arange(start - n, start)

    trunk = [row(n) for n, _ in _BOWL]
    rim = trunk[-1]
    # 背中起环。每侧 48 条外边 + 同一条 24 边中桥；两侧面绕序相反。
    saddle = np.r_[rim[48], row(23), rim[0]]
    legs = {}
    for side, sign in _SIDES:
        outside = rim[(48 + sign * np.arange(49)) % len(rim)]
        legs[side] = [np.roll(np.r_[outside, saddle[-2:0:-1]], -24)]
    for n, _ in _ROOT[1:]:
        for side, _ in _SIDES:
            legs[side].append(row(n))

    panels = list(_panels(trunk, _BOWL, (.005, .78, .99, .215)))
    for side, sign in _SIDES:
        rect = (.005 if sign > 0 else .505, .005, .49, .765)
        panels.extend(_panels(legs[side], _ROOT, rect, mirror=sign < 0))
    faces, uv = zip(*panels)
    return np.concatenate(faces), np.concatenate(uv), trunk, saddle, legs


def _sample(row, count):
    """按原环的解剖角度采样，跨越首尾但不重复端点。"""
    q = np.arange(count) * len(row) / count
    i = q.astype(int)
    return row[i] + (row[(i+1) % len(row)] - row[i]) * (q-i)[:, None]


def _hip(rows, base):
    """侧髋在大转子处展开，后侧由两片承重弧衔接到骶部，腰口不动。"""
    x, y, z = rows.transpose(2, 0, 1)
    t = (z - base) / _DEPTH
    back = np.cos(np.arange(rows.shape[1]) * (2.*np.pi / rows.shape[1]))
    q = (x / np.max(np.abs(x), axis=1, keepdims=True))**2
    depth = .5 * np.ptp(y, axis=1, keepdims=True)
    x *= 1. + .029 * q * _ease(1.40, .08, t)
    seat = (1.63*q - .024) * (1. - q)**4
    y += depth * seat * (back > 0.) * _ease(1.40, .28, t) * (.88 + .12*_ease(-.4, .32, t))
    # Posterior crest and shallow sacral valley fade before the lumbar seam.
    peak = np.exp(-((t-.43)/.54)**2)
    y += peak*np.maximum(back, 0.)**3*(3.9*_ease(.0, .13, q) - 1.0)
    x *= 1. + .013*peak*q
    y += .018 * depth * np.maximum(-back, 0.)**4 * _ease(.74, 0., t)


def _thigh(rows, base, knee):
    """把原伸入髋内的冗余圈用于大腿上段，保留膝以下及原 44×36 的列对应。"""
    z = rows[:, 0, 2].copy()
    first = np.searchsorted(z, max(knee, base - 2.70*_DEPTH))
    u = np.linspace(0., 1., len(rows)-first)
    levels = z[first] + (base - _DEPTH - z[first]) * u * (1. + .38*(1. - u))
    rings = rows[first:]
    rings[:] = PchipInterpolator(z, rows, axis=0)(levels)
    rings[:, :, 2] = levels[:, None]


def _bowl(p, lower, trunk, saddle):
    """侧面从腰髋切平面出发，中段用两端朝下的圆弧分叉，不折回水平中线。"""
    slope = (lower[0] - lower[1]) / (lower[1, 0, 2] - lower[0, 0, 2])
    for i, ring in enumerate(trunk):
        t = _station(_BOWL, i)[:, None]
        start = _sample(lower[0], len(ring))
        back = np.cos(np.arange(len(ring)) * (2.*np.pi / len(ring)))
        drop = _DEPTH * (.097 + .016 * back**2)[:, None]
        bend = np.zeros_like(start)
        bend[:, 0] = -.004 * start[:, 0]
        bend[:, 1] = -_DEPTH * (.013 * back**3 + .005 * back**5)
        p[ring] = start + drop*t*_sample(slope, len(ring)) + t*t*bend

    front, rear = p[saddle[0]], p[saddle[-1]]
    u = np.linspace(0., np.pi, len(saddle))[:, None]
    arc = front + (rear-front) * (.5 - .5 * np.cos(u))
    arc[:, 2] -= _DEPTH * (.108 + .014 * np.cos(u[:, 0])) * np.sin(u[:, 0])
    p[saddle[1:-1]] = arc[1:-1]
    return _sample(slope, len(trunk[-1])) + 2.*bend/drop


def _socket(p, rim, slope, links, leg, sign):
    """Across the inner arc the first derivative is transverse, not vertical.
    The lateral, adductor and rear tracks converge on the measured upper thigh.
    """
    start = p[links[0]]
    n = len(start)
    end = _sample(leg[-1], n)
    delta = end - start
    arrival = _sample(leg[-1] - leg[-2], n) / (leg[-1, 0, 2] - leg[-2, 0, 2])
    arrival *= delta[:, 2:]
    # Outer half of the rim: follow the tangential direction of the torso loft.
    j = np.arange(-24, 25)
    k = (48 + sign*(j+24)) % len(rim)
    tangent = np.roll(p[rim], -1, axis=0) - np.roll(p[rim], 1, axis=0)
    tangent[:, 2] = 0.
    tangent = tangent[k] / np.linalg.norm(tangent[k], axis=1, keepdims=True)
    depart = np.zeros_like(start)
    depart[j] = -delta[j, 2:] * slope[k]
    slide = ((delta[j] - depart[j]) * tangent).sum(axis=1, keepdims=True)
    depart[j] += .72 * tangent * slide

    col = np.arange(n)
    angle = col * (2.*np.pi / n)
    side, rear = np.cos(angle), np.sin(angle)
    distance = np.minimum(col, n-col)
    turn = _ease(17., 25., distance)
    inside = _ease(23., 34., distance)
    # Fan out about the central rail. The two sides share the entire rail,
    # including the weight limits. Shorter transverse spokes at the two poles.
    direction = np.column_stack((sign * (32. + 25.*inside),
                                 -np.sign(rear) * 20.*(1.-inside), -34.*(1.-inside)))
    depart += turn[:, None] * (direction - depart)
    for i, ring in enumerate(links[1:-1], start=1):
        t = _station(_ROOT, i)[:, None]
        a, b, v, w = (_sample(q, len(ring)) for q in (start, delta, depart, arrival))
        point = a + t*t*(3. - 2.*t)*b + t*(1.-t)**2*v - t*t*(1.-t)*w
        lateral, back, medial = _sample(np.column_stack((side, rear, inside)), len(ring)).T
        s = t[:, 0]
        # Roll over the saddle with a quarter-ellipse, then follow the inner leg.
        # Match the composed polynomial and its derivative at the leg seam.
        point[:, 2] = a[:, 2] + s*b[:, 2] + s*(1.-s)**4*(v[:, 2] - b[:, 2])
        arch = 1. - (1. - np.minimum(1., s/.39))**3
        flow = s*s*(3.-2.*s)
        eased = a[:, 0] + arch*(b[:, 0] - w[:, 0]*(1.-s)*s**2)
        point[:, 0] += medial * (eased - point[:, 0])
        point[:, 1] += medial * (a[:, 1] + flow*b[:, 1] - s*s*(1.-s)*w[:, 1] - point[:, 1])
        # Oblique pressure line at the front, a higher release over the outer hip,
        # and a shallow crescent beneath each rear lobe. No hard horizontal shelf.
        crest = .55 + .17*lateral
        roll = 16.*s**2 * (1.-s)**2
        front = np.maximum(-back, 0.)
        seat = np.maximum(back, 0.)
        point[:, 1] += roll * (1.65*front**3 * np.exp(-((s-.47+.20*lateral)/.23)**2)
                                + seat**3 * (2.4 - 4.8*np.exp(-((s-crest)/.225)**2)))
        point[:, 0] += sign * roll * (1.2*np.maximum(lateral, 0.)**2 - .7*medial)
        # By the first free course, the two legs must already have separate
        # circular tracks. Continue the measured femoral tangent towards the hip;
        # extra posterior volume belongs to the seat, not to the medial rim.
        shaft = a + b - (1.-t)*w
        opening = _ease(0., _FREE, t)
        point[:, :2] += opening * (shaft[:, :2] - point[:, :2])
        cushion = _ease(.79, .19, s) * opening[:, 0]
        point[:, 1] += cushion * (4.8*seat**3 - 1.0*front**3)
        point[:, 0] += sign * cushion * 1.2*np.maximum(lateral, 0.)**2
        p[ring] = point
    p[links[-1]] = leg[-1]


def cuff_tracks(points, branch, hem, thigh):
    """Cut below the anatomical fork. Coordinates and hem are in metres.

    Both seams follow the same closed material courses; no column is allowed
    to terminate in the shared saddle. The first row is the turned cloth edge.
    """
    join = 3
    count = len(branch[0])
    section = np.array([t for n, t in _ROOT if n == count])
    path = points[np.stack(branch[:len(section)])]
    a = np.arange(count) * (2.*np.pi/count)
    # A common course coordinate, not 72 unrelated nearest points. Inset the
    # medial arc slightly for adduction and lower the rear run for the gluteal fold.
    first = _FREE + .016
    outer, rear = np.cos(a), np.sin(a)
    bias = .010*(1.-outer) + .026*rear + .014*rear**2
    length = max(first, float(np.interp(-hem, -np.mean(path[..., 2], axis=1), section)))
    end = length + bias
    if end.max() >= section[-1]:
        # Near the transition to a regular short, the source changes column
        # count twice. Resample the reduced courses by anatomical angle, then
        # extend the guide along the real shaft so the rear roll can cross it.
        stations = np.array([t for _, t in _ROOT])
        dz = (path[-2, :, 2].mean() - thigh[-1, :, 2].mean()) / (1. - section[-2])
        if dz <= 0.:
            raise ValueError("股轴裁剪站序不正确")
        extra = thigh[-2::-1]
        beyond = 1. + (thigh[-1, 0, 2] - extra[:, 0, 2]) / dz
        section = np.r_[stations, beyond]
        path = np.stack([_sample(points[row], count) for row in branch]
                        + [_sample(row, count) for row in extra])
        length = np.interp(-hem, -np.mean(path[..., 2], axis=1), section)
        end = length + bias
    rail = PchipInterpolator(section, path, axis=0)
    # The narrow support courses are graded by local arc length; the rest of
    # the fabric spans the distance to the common joining seam.
    cols = np.arange(count)
    speed = np.linalg.norm(rail.derivative()(end)[cols, cols], axis=1)
    rolls = np.array([0., .0012, .0026, .004, .0053, .0068, .0083])[:, None]
    turn = end - rolls/np.maximum(speed, .055)
    fill = np.linspace(turn[-1], np.full(count, section[join]), 7)[1:-1]
    samples = np.vstack((turn, fill))
    return join, np.stack([rail(u)[cols, cols] for u in samples])


def _fair(points, faces, trunk, legs):
    """Distribute the two exceptional fan vertices over the surrounding quadrilateral strips."""
    fixed = np.zeros(len(points), bool)
    fixed[trunk[0]] = True
    for side, _ in _SIDES:
        fixed[legs[side][-1]] = True
    i, j = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    degree = np.bincount(i, minlength=len(points))
    x, _, z = points.T
    level = points[trunk[0][0], 2]
    amount = .075 + .37*_ease(82., 16., np.abs(x)) * _ease(level-55., level-24., z)
    amount[fixed] = 0.
    for _ in range(11):
        mean = np.column_stack([np.bincount(i, col[j], minlength=len(points))/degree for col in points.T])
        points += amount[:, None] * (mean - points)


def _influences(points, base):
    """At the pubic bridge most load stays on the pelvis. The outer fan rolls
    later and over a longer distance so a lifted femur cannot pull a dent in the crest.
    Both the rolled cuff and the inner ply inherit this field at the skin.
    """
    x, y, z = points.reshape(-1, 3).T / _DEPTH
    z = z - base / _DEPTH
    front = _ease(.52, -.56, y)
    outside = _ease(.62, 1.26, np.abs(x))
    # Keep the top of the trochanter with the iliac crest; hand off to a
    # rigid shaft at the common boundary with zero endpoint derivatives.
    top = 1.19 + .25*front
    rollout = _ease(top, -1., z)
    along = np.clip((top-z)/(top+1.), 0., 1.)
    outer = 1. - (1.-along**2)**2
    follow = rollout + outside*(outer-rollout)
    # Wide near the saddle, narrow towards each outlet. Anchor the crown of
    # the bridge, not a strip of inner thigh, which must travel with the knee.
    anchor = _ease(-.99, -.31, z) * _ease(.66, .04, np.abs(x))
    anchor *= 1. - .34*_ease(.36, .76, np.abs(y))
    follow *= 1. - .94*anchor
    width = .042 + .46*_ease(-.98, -.12, z)
    left = _ease(-width, width, x)
    return {"hips": 1. - follow, "thigh.L": follow*left, "thigh.R": follow*(1. - left)}


def _shares(field, idx, amount):
    for bone, values in field.items():
        share = values[idx] * amount
        keep = share > 0.
        if np.any(keep):
            yield bone, idx[keep], share[keep]


def _uncap(mesh):
    """仅移除大腿顶端的封面。保留下端封面给足部，绝不删除、重排旧点。"""
    import bmesh

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        rim = list(bm.verts)[-36:]
        cap = next((f for f in rim[0].link_faces if len(f.verts) == 36 and set(f.verts) == set(rim)), None)
        if cap is not None:
            bm.faces.remove(cap)
            bm.normal_update()
            bm.to_mesh(mesh)
            mesh.update()
    finally:
        bm.free()


def fit(ctx, objects) -> dict:
    """接在接缝修形后、足部与打底前。原对象不合并，拼接三圈逐点共位共权。"""
    from common import bl, top_geo

    body = design.section("body")
    names = body["names"]
    parts = {o.name: o for o in objects}
    slots = {s.o.name: i for i, s in enumerate(ctx.mesh_w)}
    counts = {}

    def commit(name, rows, weights, rim_z):
        skin = ctx.mesh_w[slots[name]]
        p = rows.reshape(-1, 3)
        delta = p - top_geo.read_mm(parts[name].data.vertices)
        counts[name] = top_geo.remap_mm(parts[name], lambda q: q + delta, tolerance=1.e-5)
        ink = _ease(0., .26*_DEPTH, np.abs(p[:, 2] - rim_z))
        if skin.thick_w is not None:
            ink *= skin.thick_w
        ctx.mesh_w[slots[name]] = skin._replace(weights=weights, line="skin", thick_w=ink)

    waist = names["lower_torso"]
    upper = parts[waist]
    lower = top_geo.read_mm(upper.data.vertices).reshape(-1, 192, 3)
    base = lower[0, 0, 2]
    _hip(lower, base)
    field = _influences(lower, base)
    weights = []
    for bone, idx, values in ctx.mesh_w[slots[waist]].weights:
        if bone == "hips":
            weights.extend(_shares(field, idx, values))
        else:
            weights.append((bone, idx, values))
    commit(waist, lower, weights, base)

    faces, uv, trunk, saddle, legs = layout()
    p = np.empty((int(legs["R"][-1][-1]) + 1, 3))
    slope = _bowl(p, lower, trunk, saddle)
    knee = np.asarray(body["weights"]["knee"]) * 1000.
    for side, sign in _SIDES:
        name = names["leg"][side]
        mesh = parts[name].data
        rows = top_geo.read_mm(mesh.vertices).reshape(44, 36, 3)
        _thigh(rows, base, knee[1])
        _socket(p, trunk[-1], slope, legs[side], rows, sign)
        _uncap(mesh)
        z = rows[:, :, 2].ravel()
        idx = np.arange(len(z))
        thigh = _ease(*knee, z)
        pelvis = _influences(rows, base)["hips"]
        weights = [("shin." + side, idx, 1. - thigh), ("thigh." + side, idx, thigh*(1. - pelvis)),
                   ("hips", idx, thigh*pelvis)]
        commit(name, rows, weights, base - _DEPTH)

    _fair(p, faces, trunk, legs)
    field = _influences(p, base)
    weights = list(_shares(field, np.arange(len(p)), 1.))
    distance = np.minimum(base - p[:, 2], p[:, 2] - (base - _DEPTH))
    ink = _ease(0., .26*_DEPTH, distance) * _ease(0., .29*_DEPTH, np.abs(p[:, 0]))
    fine = int(upper.get("fine", 1))
    bridge = ctx.mesh(name=NAME, v=p*.001, fs=faces, uv=uv.reshape(-1, 2), mats=upper.data.materials[0],
                      weights=weights, outline=ctx.mesh_w[slots[waist]].outline, thick_w=ink,
                      line="skin", fine=fine, normals="keep", crease=0.)
    if fine:
        # 躯干与桥面同级细分；腿和脚保留原笼。固定桥面下口，避免渲染时内缩。
        corners = np.zeros(len(p), np.float32)
        for side, _ in _SIDES:
            corners[legs[side][-1]] = 1.
        bl.layer(bridge.data, "crease_vert", "FLOAT", "POINT").data.foreach_set("value", corners)
    counts[NAME] = len(p)
    return {"parts": counts, "vertices": sum(counts.values())}


def _abduction(rig, key, side, far):
    """Law of cosines: lateral projection of this femur onto the pelvic axis.
    Three lengths make the driver independent of facing, floor and rig scale.
    It stays dormant during flexion and works on each side independently.
    """
    from common.bl import driver
    action = driver(key, "value")
    hip, knee, opposite = "thigh."+side, "shin."+side, "thigh."+far
    for letter, a, b in (("a", hip, opposite), ("b", hip, knee), ("c", opposite, knee)):
        var = action.variables.new()
        var.name = letter
        var.type = "LOC_DIFF"
        for item, bone in zip(var.targets, (a, b), strict=True):
            item.id = rig
            item.bone_target = bone
            item.transform_space = "WORLD_SPACE"
    # Use only native simple expressions. Sin(45°) is the full corrective.
    action.expression = "smoothstep(.06,.707107,(c*c-a*a-b*b)/max(2*a*b,1e-8))"


def release(rig, objects):
    """Restore the outer tangent and carry the medial crescent as the joint opens.
    The field is defined on the bind surface; it is not a camera- or pose-specific patch.
    """
    from common import mesh_io
    lower = design.value("body", "names")["lower_torso"]
    root = design.value("body", "lower_z")[0][0]
    for obj in objects:
        if obj.name not in (lower, NAME, "basic_shorts", "basic_outer_shorts"):
            continue
        mesh = obj.data
        rest = mesh_io.positions(mesh)
        x, y, z = rest.T
        h = (z-root)*1000./_DEPTH
        width = np.abs(x)*1000./_DEPTH
        # The outside curve is broad over the trochanter. Its lift is greatest
        # just where the weight fan would compress the iliac tangent.
        edge = _ease(.50, 1.21, width) * _ease(-1., -.09, h) * _ease(1.51, .02, h)
        lift = edge * _ease(1.08, -.18, h)
        # Move the two sloping *sides* of the saddle up. The shared centre and
        # leg outlets stay anchored; moving the entire fork would sharpen its V.
        turn = _ease(.01, .145, width)*_ease(.92, .285, width)
        turn *= _ease(-1., -.60, h)*_ease(.32, -.25, h)*_ease(.79, .15, np.abs(y)*10.)
        for side, sign in _SIDES:
            weight = _ease(0., .09, sign*x*10.)
            delta = np.column_stack((sign*.025*edge, np.zeros_like(x), .022*lift + .017*turn))
            if mesh.shape_keys is None:
                obj.shape_key_add(name="Basis", from_mix=False)
            key = obj.shape_key_add(name="HipFan."+side, from_mix=False)
            key.data.foreach_set("co", np.asarray(rest + weight[:, None]*delta, dtype=np.float32).ravel())
            _abduction(rig, key, side, "R" if sign > 0 else "L")
        mesh.update()
