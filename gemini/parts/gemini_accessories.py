"""共享衣饰星、发夹与耳坠。所有安装均在绑定前的局部静息坐标中完成。"""
from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    import math

    import numpy as np
    from mathutils import Euler
    from mathutils.bvhtree import BVHTree

    from common import design, mesh_io, ornament as metal, toon
    from common.catmull import smoothstep
    from common.rig import Ctx
    from . import jewels_v6 as jv

    GOLD_STOPS = [
        (0.00, "#6B3828"), (0.14, "#9E5C40"), (0.26, "#C8845A"), (0.38, "#E3AC7C"),
        (0.47, "#F5C998"), (0.55, "#FFE2B8"), (0.63, "#F3C291"), (0.76, "#CE9168"),
        (0.88, "#8C5039"), (1.00, "#F4C99B"),
    ]
    POLISH_STOPS = [
        (0.00, "#7A4330"), (0.12, "#B67653"), (0.26, "#E3AD82"), (0.38, "#FBD3A6"),
        (0.46, "#FFE8C6"), (0.52, "#FFFFFF"), (0.60, "#FFDDB4"), (0.74, "#D29870"),
        (0.86, "#9B5F45"), (1.00, "#FFE8C0"),
    ]
    DEEP_STOPS = [
        (0.00, "#3A1D15"), (0.22, "#6A3A27"), (0.44, "#9E6042"), (0.58, "#D39464"),
        (0.78, "#7A4632"), (1.00, "#B87C58"),
    ]

    def _pack_star_texture() -> int:
        """Make sure the 2K crystal texture is really embedded, not only referenced."""
        mat = toon.bl.find(toon.bpy.data.materials, "GEMINI_STAR_CRYSTAL")
        if mat is None or mat.node_tree is None:
            raise RuntimeError("star crystal material was not created")
        packed = 0
        for node in mat.node_tree.nodes:
            img = getattr(node, "image", None)
            if img is None:
                continue
            if img.packed_file is None:
                img.pack()
            if img.packed_file is None or int(img.packed_file.size) <= 0:
                raise RuntimeError(f"star iris texture failed to pack: {img.name}")
            packed += 1
        if packed == 0:
            raise RuntimeError("star crystal material has no image texture node")
        return packed


    def _materials():
        gold = toon.gold("GEMINI_ACCESSORY_GOLD", stops=GOLD_STOPS, rim=0.78)
        polish = toon.gold("GEMINI_JEWEL_GOLD_POLISH", stops=POLISH_STOPS, rim=0.86)
        deep = toon.gold("GEMINI_JEWEL_GOLD_DEEP", stops=DEEP_STOPS, rim=0.45)
        tex = jv.ensure_iris_texture()
        crystal = toon.toon(
            "GEMINI_STAR_CRYSTAL", base="#A98EFF", shade="#3E2CAE", spec=0.10, spec_col="#FFFFFF",
            spec_size=0.82, cast=0.24, glow=0.012, rim=0.15, image=str(tex), mult=(0.68, 0.56, 0.92),
        )
        _ = _pack_star_texture()
        crystal_back = toon.toon(
            "GEMINI_STAR_CRYSTAL_BACK", base="#6C58C8", shade="#33236F", spec=0.20,
            spec_col="#D8CCFF", spec_size=0.76, cast=0.30, glow=0.06, rim=0.32,
        )
        pearl = toon.toon(
            "GEMINI_JEWEL_PEARL", base="#FFE2F4", shade="#CF82C2", spec=0.46, spec_col="#FFFFFF",
            spec_size=0.70, cast=0.48, glow=0.08, rim=0.68,
        )
        return [gold, polish, deep], [crystal, crystal_back], pearl


    def _emit(ctx, name, part, mats, bone="head", *, smooth=True, scale=1.):
        v, faces, slots, uv = part
        return ctx.mesh(name=name, v=v*scale, fs=faces, mats=mats, weights=bone, uv=uv,
                        mat_idx=slots, outline=0., fine=0, normals="auto", smooth=smooth)


    def _setting(ctx, name, rim, core, stock, *, bone="head", gold_only=False, scale=1.):
        gold, crystal, _ = stock
        body = _emit(ctx, name, rim, gold, bone, scale=scale)
        lens = _emit(ctx, name + ("_solid" if gold_only else "_gem"), core,
                     gold if gold_only else crystal, bone, smooth=False, scale=scale)
        return body, lens


    def star(ctx, name, center, radius, bone, normal=(0, -1, 0), gold_only=False, aspect=1.0,
             power=jv.DEFAULT_POWER, roll=0.0, *, transform=None):
        """按原半径定厚和分档，先将米制静息镶口、星芯一起变换，再各发射一次。"""
        geo = jv.build_star(center, radius, normal=normal, aspect=aspect, power=power, roll=roll,
                            gold_only=gold_only)
        if transform is not None:
            pair = transform(geo["rim"][0], geo["core"][0])
            for key, moved in zip(("rim", "core"), pair, strict=True):
                xyz = np.asarray(moved, dtype=float)
                if xyz.shape != geo[key][0].shape or not np.isfinite(xyz).all():
                    raise ValueError(f"{name}: {key} 变换必须保留顶点且为有限值")
                geo[key] = xyz, *geo[key][1:]
        return _setting(ctx, name, geo["rim"], geo["core"], _materials(), bone=bone, gold_only=gold_only)


    # 主星及左右副星共用一个安装平面。槽位 (U,V,N)、半径、纵横比、幂、滚转为原制版米制；
    # 最后两列为在发面控制笼上保留的支承间隙和晶体腰棱嵌入量（毫米）。
    _CENTER = (.10182, -.06520, 1.62126)
    _NORMAL = (.38, -.90, -.10)
    _STONES = (
        ("", (0., 0., 0.), .03779, 1.24972, 2.704, -.07931, .73, 2.45),
        ("_small", (-.02752, -.02179, -.00390), .01691, .9881, 2.948, .15205, .81, .86),
        ("_small_r", (.01449, -.02620, -.00365), .01099, 1.3857, 2.677, .36173, .80, .82),
    )
    _HARMONICS = ((.02267, -.11168), (-.01312, .06445), (.06130, -.03331))


    def _spring_parts(fr):
        """两叶簧、轴筒、扳手及圆钮、螺簧、三齿双铆和抵达副星的两根架线。"""
        gap, shine = jv.GAP, jv.POLISH
        axes = fr.ux, fr.vx, fr.n
        bar, depth, barrel = .0046, -.004, .0009
        for v, hw, corner, top, back in ((-.003, .0026, .0018, -.0018, -.003),
                                        (-.0031, .0024, .0016, -.0044, -.0056)):
            yield metal.plate(fr, (-.0015, v), (hw, .0058), corner, top, back, .00022, 5, jv.GOLD, shine)
        yield metal.wire([fr.pt(x, bar, depth) for x in (-.004, .001)], barrel, 14, shine)
        lever = bar + barrel + gap + .0015
        yield metal.plate(fr, (-.0026, lever), (.0012, .0015), .0009, -.0042, -.0034, .00018, 5, jv.GOLD, shine)
        knob = fr.pt(-.0026, lever + .0015 + gap + .00075, -.0038)
        yield metal.bead(knob, (.0008, .0008, .00075), shine, segments=10, rings=5, axes=axes)

        # 绕轴 2.2 圈，端点与夹片同留微缝。
        gauge = .00026
        axis = metal.unit(fr.ux)
        radial = metal.unit(np.cross(axis, (0., 0., 1.)))
        other = metal.unit(np.cross(axis, radial))
        t = np.arange(41)[:, None]/40
        angle = math.tau*2.2*t
        helix = (fr.pt(.0006, bar, depth) + axis*(.0007*2.2*(t-.5))
                 + (barrel + gauge + gap)*(radial*np.cos(angle) + other*np.sin(angle)))
        yield metal.wire(helix, gauge, 6, shine)
        for stations, normal, radii in (
            ((-.0065, -.004, -.0015), -.0044 + gap + .00055, (.0016, .00075, .00055)),
            ((.001, -.0078), -.003 - gap - .00045, (.00045,)*3),
        ):
            for pos in stations:
                yield metal.bead(fr.pt(-.0015, pos, normal), radii, shine, segments=8, rings=4, axes=axes)

        # 肘部先贴背板，再抬至副星背面。固定线端随副星厚度及槽位一起变。
        routes = (
            ((-.002, -.0075), (-.0026, -.0105), (-.0100, -.0148, -.0001), (-.020, -.0168, 0.)),
            ((.0002, -.0062), (.0008, -.0092), (.003, -.0115, -.0004), (.0065, -.015, 0.), (.0105, -.020, 0.)),
        )
        pin = .00065
        for route, (_, (u, v, n), radius, *_) in zip(routes, _STONES[1:], strict=True):
            end = n - .270*jv.thickness(radius) - gap - pin
            points = [fr.pt(x, y, -.0056 - gap - pin) for x, y in route[:2]]
            points.extend(fr.pt(x, y, end + dz) for x, y, dz in route[2:])
            yield metal.wire([*points, fr.pt(u, v, end)], pin, 8, shine)


    def _asymmetry(v, fr, radius):
        # 主星上、下臂不对称。半径谐波只在星平面内作用，镶口和芯共用。
        d = v - fr.origin
        a, b = (d @ fr.ux)/radius, (d @ fr.vx)/radius
        angle = np.arctan2(b, a)
        scale = 1.
        for k, (c, s) in enumerate(_HARMONICS, 2):
            scale = scale + c*np.cos(k*angle) + s*np.sin(k*angle)
        return fr.origin + radius*((a*scale)[:, None]*fr.ux + (b*scale)[:, None]*fr.vx) + (d @ fr.n)[:, None]*fr.n


    def _camber(piece, *, girdle=None, sink=0., main=None):
        """把原制版变成颞部曲面上的弹性托床，保持控制笼的单精度采样边界。"""
        v, faces, slots, uv = piece
        if main is not None:
            v = _asymmetry(v, main, _STONES[0][2])
        scale = np.array((.88, .847, .875))
        mm = v.astype(np.float32).astype(float)*1000.
        p = (mm - (102., -67., 1618.))*scale + (88.4, -49., 1631.)
        p = (.001*p).astype(np.float32).astype(float)*1000.
        if girdle is not None:
            # 腰棱由切面拓扑直接给出，无须在已经变形的网格上猜测共面点。
            p[girdle] -= sink*metal.unit(_NORMAL*scale)
        x, y, z = (p - (88.24, -47.4754, 1633.853)).T
        camber = x*x - np.maximum(x - 9., 0.)**2
        twist = x - np.maximum(x - 15., 0.)**2 / 36.
        p[:, 1] += (7.58 + .098*x + .105*z - .134*y
                    - .00772*camber - .00854*twist*z - .00036*z*z)
        return p, faces, slots, uv


    def _close_spring(p):
        # 夹片绕释放钮整体闭合，在两条架线的弯肘处向副星平顺消失。
        x, _, z = p.T.copy()
        pivot = np.array((84.55, -38., 1642.15))  # release stud, local mm
        rotation = Euler(np.deg2rad((10.3, 6., -22.4)), "YXZ").to_matrix()
        closed = (p - pivot) @ np.asarray(rotation).T + pivot + (-1.93, 1.29, -.46)
        follow = smoothstep(74., 82., x)*smoothstep(1616., 1624., z)
        p += (closed - p)*follow[:, None]
        p[:, 0] += .72*np.clip(1626.3-z, 0., 1.)*smoothstep(1618., 1622., z)


    def _contact(tree, p, faces, *, first=False):
        # 首次从发面外沿 +Y 投射，避免误认内层；其后用真实最近点和掠射角。
        # 线材内部跨距也须参与，以三角面中心及三条边的中点补充顶点采样。
        a, b, c = p[faces].transpose(1, 0, 2)
        cloud = np.vstack((p, (a+b+c)/3., (a+b)/2., (b+c)/2., (c+a)/2.))
        if first:
            def gap(x, y, z):
                hit, normal, _, _ = tree.ray_cast((x, -150., z), (0., 1., 0.), 160.)
                return (hit.y-y)*max(.57, abs(normal.y)) if hit else float("inf")
            distances = [gap(*v) for v in cloud.tolist()]
        else:
            distances = [d if d is not None else 4. for d in (tree.find_nearest(v, 4.)[3] for v in cloud.tolist())]
        i = np.argmin(distances)
        point = cloud[i]
        normal = tree.find_nearest(point)[1]
        return point[[0, 2]], float(distances[i]), max(.57, abs(normal.y))


    def _pin_set(ctx, hair, stock):
        """用四个支点共同求解七件刚性饰物的连续贴合场。饰物未就位前不创建对象。"""
        tree = metal.support(hair, scale=1000.)
        frame = metal.Plane.rolled(_CENTER, _NORMAL, _STONES[0][5])
        clip = _camber(metal.join(_spring_parts(frame)))
        anchors = [(clip[0], metal.triangles(clip[1]), 1.10)]
        group = []
        for suffix, mount, radius, aspect, power, roll, gap, sink in _STONES:
            cut = jv.build_star(frame.pt(*mount), radius, _NORMAL, aspect, power, roll)
            main = None if suffix else frame
            rim = _camber(cut["rim"], main=main)
            core = _camber(cut["core"], main=main, girdle=cut["girdle"], sink=sink)
            group.append(("gh_star_hairpin" + suffix, rim, core))
            anchors.append((rim[0], metal.triangles(rim[1]), gap))

        def influence(xz, seats):
            d2 = np.sum((xz[:, None, :] - seats[None, :, :])**2, axis=2)
            return np.exp(-d2/(2.*18.**2))

        moving = [clip[0], *(piece[0] for _, rim, core in group for piece in (rim, core))]
        targets = np.array([target for _, _, target in anchors])
        for step in range(5):
            contacts = [_contact(tree, p, t, first=step == 0) for p, t, _ in anchors]
            seats, gaps, slope = map(np.asarray, zip(*contacts))
            dy = (gaps-targets)/slope
            if not np.isfinite(dy).all():
                raise ValueError("星夹支点下方没有发束")
            if np.max(np.abs(dy)) < .09:
                break
            coeff = np.linalg.solve(influence(seats, seats) + .03*np.eye(len(seats)), dy)
            for p in moving:
                p[:, 1] += influence(p[:, [0, 2]], seats) @ coeff
        _close_spring(clip[0])

        made = []
        for name, rim, core in group:
            made.extend(_setting(ctx, name, rim, core, stock, scale=.001))
        made.append(_emit(ctx, "gh_hairpin_clip", clip, stock[0], scale=.001))
        # 用实际成网的三角面复测，而不是假定非平面四边形始终按同一条对角线切分。
        gaps = {}
        for obj in made:
            p, faces = mesh_io.positions(obj.data)*1000., mesh_io.triangles(obj.data)
            gap = _contact(tree, p, faces)[1]
            if tree.overlap(mesh_io.surface_tree(p, faces)) or not .5 <= gap <= 1.8:
                raise ValueError(f"星夹支承异常 {obj.name}: {gap:.4f} mm")
            gaps[obj.name] = round(gap, 4)
        return {"hair_meshes": len(hair), "sampled_cage_gap_mm": gaps}


    _WIRE, _SEAM = .34, .008
    # 下垂方向与耳廓无关。首尾小环、中间三环保留各自线径、分段与交错方向。
    _LINKS = (
        (1.04, 1.42, .31, 24, 90), (1.16, 1.93, .32, 26, 12),
        (1.12, 1.81, .32, 26, 105), (1.08, 1.70, .31, 26, 21), (1.01, 1.40, .31, 24, 109),
    )


    def _lobe(mesh, side):
        """耳垂的实体笼和绘制面按同一侧法向求交，不能用单侧或平均位置替代。"""
        faces = mesh_io.triangles(mesh)
        lows, layers = [], []
        for attr in (None, "flat"):
            p = mesh_io.positions(mesh, attr)*1000.
            q = p*(side, 1., 1.)
            lows.append(q[q[:, 2].argmin()])
            layers.append((mesh_io.surface_tree(p, faces), float(q[:, 0].max())+1.))
        return np.array(lows), layers


    def _jaw_bounds(side, layers, y, z):
        # Measure the union of the two ear contours at the lip of the cuff.
        spans = []
        for tree, far in layers:
            for dy, dz in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                inner = tree.ray_cast((0, y + dy, z + dz), (side, 0, 0))[0]
                outer = tree.ray_cast((side * far, y + dy, z + dz), (-side, 0, 0))[0]
                if inner is None or outer is None or side * (outer.x - inner.x) < 1.5:
                    return None
                spans.append((side * inner.x, side * outer.x))
        return min(a for a, _ in spans), max(b for _, b in spans)


    def _wire_uv(profile, sides):
        # One longitudinal seam in loop space, and two separate closing discs.
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
        v = 0.02 + 0.80 * arc / arc[-1]
        uv = []
        for lo, hi in zip(v[:-1], v[1:], strict=True):
            for j in range(sides):
                a, b = j / sides, (j + 1) / sides
                uv.extend(((a, lo), (b, lo), (b, hi), (a, hi)))
        for j in range(sides):
            for x, sign in ((0.25, -1), (0.75, 1)):
                uv.append((x, 0.91))
                for i in ((j + 1, j) if sign < 0 else (j, j + 1)):
                    t = math.tau * i / sides
                    uv.append((x + 0.065 * math.cos(t), 0.91 + sign * 0.065 * math.sin(t)))
        return np.array(uv)


    def _cuff(side, x, y, z, inner, outer, support, height):
        # 钳口张量由两层耳廓的并集决定；底部横桥覆盖耳垂支点和首环的悬点。
        inside = min(inner - 1.54, x - 1.65, support - 2.15)
        outside = max(outer + 1.40, x + 1.65, support + 2.15)
        lip = height + _WIRE + .06
        profile = np.array((
            (inside + 1.16, lip, .34), (inside + .54, lip - .11, .70),
            (inside + .10, lip - .60, .72), (inside, .54 * lip, .50),
            (inside + .20, .60, .38), (inside + .60, .14, _WIRE),
            (inside + 1.06, 0., _WIRE), (support, 0., _WIRE),
            (outside - 1.06, 0., _WIRE), (outside - .60, .14, _WIRE),
            (outside - .20, .60, .38), (outside, 1.08, .42),
            (outside, 1.76, .49), (outside, 2.48, .55), (outside, 2.76, .70),
        ))
        axis = [(side * u, y, z + h) for u, h, _ in profile]
        sides = 16
        bands = [jv.POLISH if i in (0, 1, 3, 4, 11, 12) else jv.DEEP if i == 2 else jv.GOLD
                 for i in range(len(profile) - 1)]
        slots = np.r_[np.repeat(bands, sides), np.full(2 * sides, jv.GOLD)]
        return metal.wire(axis, profile[:, 2], sides, slots, uv=_wire_uv(profile, sides)), np.array(axis[-1])


    def _pendant(side):
        """从首环挂点向下制一整套活动件，单位毫米；试位时只做刚体平移。"""
        links = []
        top = _WIRE + .035
        for i, (rx, rz, gauge, count, angle) in enumerate(_LINKS):
            a = math.radians(angle)
            mid = top - (rz-gauge)
            plane = metal.Plane.rolled((0., 0., mid), (side*math.sin(a), -math.cos(a), 0.))
            links.append(metal.oval(plane, rx, rz, gauge, count, 8, jv.POLISH if i%2 else jv.GOLD))
            top = mid - (rz-gauge) + .035

        # 末环实际最低点 → 上托 → 珠两极 → 下托。切勿用理论外接框代替离散采样。
        cap = .57
        upper = links[-1][0][:, 2].min() - _SEAM - cap
        scale = np.array((.85, .91, .89))
        radii = (2.65, 2.45, 3.60)*scale*.83
        pearl = metal.bead((0., 0., upper-cap-_SEAM-radii[2]), radii, 0, segments=16, rings=8)
        lower = pearl[0][:, 2].min() - _SEAM - cap
        for h in (upper, lower):
            links.append(metal.bead((0., 0., h), (.90, .90, cap), jv.POLISH, segments=10, rings=5))

        cut = jv.build_star((0., 0., 0.), .0074, (.20*side, -.96, .10), 1.18, 2.8, -.09*side)
        rim = cut["rim"][0]
        pivot = rim[rim[:, 2].argmax()].copy()
        a = side*math.radians(45.)
        c, s = math.cos(a), math.sin(a)
        turn = np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
        for key in ("rim", "core"):
            v = cut[key][0]
            v[:] = (0., 0., lower-cap-_SEAM) + (1.14*((v-pivot)*1000.*scale)) @ turn.T
        return links, pearl, cut["rim"], cut["core"]


    def _suspend(side, ears, pendant, space, dy, height, offset):
        lows, layers = ears
        support, y, bottom = lows[lows[:, 2].argmin()]
        y += dy
        bounds = _jaw_bounds(side, layers, y, bottom+height)
        if bounds is None:
            return None
        x, z = support + offset, bottom - _WIRE - .06
        post, seat = _cuff(side, x, y, z, *bounds, support, height)
        tree = BVHTree.FromPolygons(post[0].tolist(), post[1])
        if tree.overlap(space) or any(tree.overlap(ear) for ear, _ in layers):
            return None
        seats = [min(ear.find_nearest(v)[3] for v in post[0]) for ear, _ in layers]
        if not all(.005 <= gap <= .14 for gap in seats):
            return None

        hanger = np.array((side*x, y, z))
        def hang(piece):
            return piece[0] + hanger, *piece[1:]

        stud = metal.bead(seat + (0., 0., 1.16+_SEAM), (.96, 1.25, 1.16), jv.POLISH, segments=12, rings=6)
        links, pearl, rim, core = pendant
        chain = metal.join([stud, *map(hang, links)])
        parts = chain, hang(pearl), hang(rim), hang(core), post
        nearest = min(space.find_nearest(v)[3] for piece in parts for v in piece[0])
        if nearest < 1.:
            return None
        for v, faces, _, _ in parts[:-1]:
            surface = mesh_io.surface_tree(v, metal.triangles(faces))
            if surface.overlap(space) or any(surface.overlap(ear) for ear, _ in layers):
                return None
        stats = {"hanger_mm": [round(float(v), 3) for v in hanger],
                 "lobe_cage_and_flat_gap_mm": [round(v, 4) for v in seats],
                 "star_bottom_mm": round(float(parts[2][0][:, 2].min()), 3),
                 "surroundings_sample_mm": round(nearest, 3)}
        return parts, stats


    def _earrings(ctx, meshes, hair, stock):
        # 同一次路线选择必须在两侧同时通过，才可发射；绝不改动耳廓、头部或发片。
        sides = {"L": 1, "R": -1}
        lobes = {k: _lobe(meshes["ear." + k], side) for k, side in sides.items()}
        _, y, z = np.vstack([lows for lows, _ in lobes.values()]).mean(axis=0)
        near = [meshes["head"], *(meshes[n] for n in ("neck", "head_caster") if n in meshes), *hair]
        bounds = ((-np.inf, y-18., z-50.), (np.inf, y+18., z+10.))
        space = metal.support(near, scale=1000., bounds=bounds)
        drops = {k: _pendant(side) for k, side in sides.items()}
        routes = ((dy, h, dx) for dy in (0., .25, -.25, .55, -.55)
                  for h in (2.9, 2.35, 3.45, 1.95) for dx in (-4.3, 4.3, 5.6, -3.5))
        for route in routes:
            picks = {k: _suspend(side, lobes[k], drops[k], space, *route) for k, side in sides.items()}
            if all(picks.values()):
                break
        else:
            raise ValueError("无同时满足两侧耳垂夹距及邻近发束净空的悬挂路线")

        report = {}
        for label, ((chain, pearl, rim, core, post), stats) in picks.items():
            prefix = f"gh_earring_{label}_"
            made = [_emit(ctx, prefix + "chain", chain, stock[0], scale=.001),
                    _emit(ctx, prefix + "pearl", pearl, stock[2], scale=.001),
                    *_setting(ctx, prefix + "star", rim, core, stock, scale=.001),
                    _emit(ctx, prefix + "post", post, stock[0], scale=.001)]
            for obj in made:
                tree = metal.support([obj.data], scale=1000.)
                if tree.overlap(space) or any(tree.overlap(ear) for ear, _ in lobes[label][1]):
                    raise ValueError(f"耳饰成网后相交：{obj.name}")
            report[label] = {**stats, "post": made[-1].name}
        return report


    def build(ctx: Ctx):
        """颈部与发根已定形；后续发根避让将读取两侧各五件耳坠（含耳夹）。"""
        meshes = {o.name: o.data for o in ctx.objs if o.type == "MESH"}
        prefixes = tuple(design.current()["hair_prefixes"])
        hair = [meshes[k] for k in sorted(meshes) if k.startswith(prefixes)]
        stock = _materials()
        return {"pins": _pin_set(ctx, hair, stock), "drops": _earrings(ctx, meshes, hair, stock)}
