"""Single-light cel shading, ink hulls and procedural surface finishes."""
from __future__ import annotations
from common.design import section
from common.runtime import NATIVE

if NATIVE:
    from collections.abc import Iterator, Sequence
    from dataclasses import asdict, dataclass, fields
    import math
    from typing import Final, Literal, final

    from common import bl
    from common.bl import driver, lens, mesh, plug, put, setup, shader_group, skeleton, source, tree, value
    from common.say import say

    import bpy
    from mathutils import Vector


    type Tint = tuple[float, float, float]
    type Colour = tuple[float, float, float, float]
    type Socket = bpy.types.NodeSocket
    # what an input may get: a number, a colour or vector, or another socket to be linked
    type Input = float | Sequence[float] | Socket

    _LOOK = section("toon")
    PAL: Final[dict[str, str]] = _LOOK["PAL"]
    SKIN_EDGE: Final[tuple[float, str, float]] = _LOOK["SKIN_EDGE"]

    @dataclass(frozen=True, slots=True)
    class Tones:
        """The steps between light and shade of one material.

        half: width in N.L and place between shade 0 and base 1; deep: strength and tint of the third tone; contact: shade
        under hems on lit cloth 0..1; term: strength, colour and width of the border tone of skin; hug: the light leans
        towards the camera."""

        half: tuple[float, float] | None = None
        deep: tuple[float, Tint] | None = None
        contact: float = 0.0
        term: tuple[float, str, float] | None = None
        hug: float = 0.0

    CLOTH: Final[Tones] = Tones(**_LOOK["CLOTH"])

    def lin(h: str, a: float = 1.0) -> Colour:
        h = PAL.get(h, h).lstrip("#")

        def part(i: int) -> float:
            x = int(h[i : i + 2], 16) / 255
            return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

        return part(0), part(2), part(4), a

    @dataclass(slots=True)
    class Air:
        """What the light around her does besides the key light, as custom properties of TOON_KEY.

        pxk: size of a pixel at one metre from the lens (set for every picture, see pixel()); amb, sky, gnd: light in the
        shade from above and from the floor; occ, pen, trans, grain: strength of soft occlusion, soft shadow edges, light
        through cloth, threads. For one light in the black: point 0..1 lets the light come from the place (lx,ly,lz) instead
        of one direction, fall 0..1 lets it die away with the distance (1 at 30 cm), kick lays a cold edge (kick_rgb) on the
        side away from the light; reach: things farther away than this (metres) throw no shadow on her (glowing letters that
        are the lamp themselves); rimb: with the light behind her, how much of the edge light the contour away from it gets
        (both sides alike look like a sticker).
        silk (hair only): 0 = the calm painted masses of the design sheet, for light from the front; towards 1
        every lock and strand catches the light on its own side, for light from the side or from behind, where the calm mass
        would be one flat dark patch"""

        pxk: float = 0.000375
        amb: float = 1.0
        sky_r: float = 0.90
        sky_g: float = 0.965
        sky_b: float = 1.10
        gnd_r: float = 1.10
        gnd_g: float = 0.995
        gnd_b: float = 0.90
        occ: float = 1.0
        pen: float = 1.0
        trans: float = 1.0
        grain: float = 1.0
        point: float = 0.0
        fall: float = 0.0
        kick: float = 0.0
        lx: float = 0.0
        ly: float = 0.0
        lz: float = 0.0
        kick_r: float = 0.06
        kick_g: float = 0.085
        kick_b: float = 0.15
        reach: float = 4.0
        rimb: float = 0.45
        silk: float = 0.45

    # what set_key() takes where a shot says nothing; a shot sets its own with toon.AIR.silk = .. before its first set_key()
    AIR: Final[Air] = Air()

    def pixel(scene: bpy.types.Scene | None = None) -> None:
        """tell the cloth how large a pixel is, so that threads fade before they flicker. Call it before every picture"""
        sc = scene or bl.scene()
        c = sc.camera
        o = bl.find(bpy.data.objects, "TOON_KEY")
        if not o or not c:
            return
        r = sc.render
        w = r.resolution_x * r.resolution_percentage / 100
        v = lens(c).sensor_width / max(1e-6, lens(c).lens * w) if lens(c).type == "PERSP" else lens(c).ortho_scale / w
        if abs(o.get("pxk", 0) - v) > 1e-9:
            o["pxk"] = float(v)
            o.update_tag()

    # the custom properties of TOON_KEY that hold her key light, at rest
    KEY: Final[dict[str, float]] = {
        "key_r": 1.0,
        "key_g": 1.0,
        "key_b": 1.0,
        "shade_r": 1.0,
        "shade_g": 1.0,
        "shade_b": 1.0,
        "rim": 0.0,
        "rim_r": 1.0,
        "rim_g": 0.82,
        "rim_b": 0.6,
        "level": 1.0,
        "cast": 1.0,
        "soft": 0.012,
        "bias": 0.0,
        "line": 1.0,
        "mid": 0.42,
        "deep": 0.55,
        "hug": 0.0,
        "rimw": 1.0,
    }

    def key_light() -> bpy.types.Object:
        o = bl.find(bpy.data.objects, "TOON_KEY")
        if not o:
            o = bpy.data.objects.new("TOON_KEY", None)
            bl.scene().collection.objects.link(o)
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = Vector((0.45, 0.75, -0.6)).to_track_quat("-Z", "Y")
            for k, v in KEY.items():
                o[k] = v
        for k, v in asdict(AIR).items():
            if k not in o:
                o[k] = float(v)
        return o

    def set_key(
        direction: Sequence[float] | Vector | None = None,
        key: str = _LOOK["KEY_COLOR"],
        shade: str = _LOOK["SHADE_COLOR"],
        level: float = 1.0,
        rim: float = 0.0,
        rim_col: str = _LOOK["RIM_COLOR"],
        cast: float = 1.0,
        soft: float = 0.012,
        bias: float = 0.0,
        line: float = 1.0,
        mid: float = 0.42,
        deep: float = 0.55,
        hug: float = 0.0,
        rimw: float = 1.0,
        frame: float | None = None,
        sky: str | None = None,
        ground: str | None = None,
        amb: float | None = None,
        occ: float | None = None,
        pen: float | None = None,
        trans: float | None = None,
        grain: float | None = None,
        point: float | None = None,
        fall: float | None = None,
        kick: float | None = None,
        reach: float | None = None,
        rimb: float | None = None,
        silk: float | None = None,
        at: Tint | None = None,
        kick_col: Tint | None = None,
    ) -> bpy.types.Object:
        """direction: vector the light travels along. key/shade multiply lit/shadow colours. mid = strength of the crisp
        half tone past the terminator, deep = strength of the dark third tone (0..1).
        hug = how far the light leans towards the camera (0 physical .. .5), on top of what a material does on its own;
        rimw = width of the rim light, 1 = about one and a half ink lines. sky, ground: light in the shade, by itself a cool
        sky that leans to the colour of the shade and a warm floor that throws back the key light. amb .. silk: see Air,
        None takes the value of AIR; at: place of the light for point, kick_col: linear colour of the cold edge. Pass frame to
        keyframe."""
        o = key_light()
        if direction is not None:
            o.rotation_quaternion = Vector(direction[:]).normalized().to_track_quat("-Z", "Y")
        k, s, r = lin(key), lin(shade), lin(rim_col)
        vals: dict[str, float] = {
            "key_r": k[0],
            "key_g": k[1],
            "key_b": k[2],
            "shade_r": s[0],
            "shade_g": s[1],
            "shade_b": s[2],
            "rim": rim,
            "rim_r": r[0],
            "rim_g": r[1],
            "rim_b": r[2],
            "level": level,
            "cast": cast,
            "soft": soft,
            "bias": bias,
            "line": line,
            "mid": mid,
            "deep": deep,
            "hug": hug,
            "rimw": rimw,
        }

        def hue(c: Colour) -> list[float]:
            return [x / max(1e-4, max(c[:3])) for x in c[:3]]

        def mixv(a: Tint, b: list[float], f: float) -> list[float]:
            return [x * (1 - f) + x * y * f for x, y in zip(a, b)]

        above = lin(sky)[:3] if sky else mixv((0.90, 0.965, 1.10), hue(s), 0.25)
        below = lin(ground)[:3] if ground else mixv((1.11, 1.0, 0.90), hue(k), 0.35)
        for n, c in (("sky", above), ("gnd", below)):
            vals.update({f"{n}_{q}": x for q, x in zip("rgb", c)})
        vals.update(
            amb=AIR.amb if amb is None else amb,
            occ=AIR.occ if occ is None else occ,
            pen=AIR.pen if pen is None else pen,
            trans=AIR.trans if trans is None else trans,
            grain=AIR.grain if grain is None else grain,
            point=AIR.point if point is None else point,
            fall=AIR.fall if fall is None else fall,
            kick=AIR.kick if kick is None else kick,
            reach=AIR.reach if reach is None else reach,
            rimb=AIR.rimb if rimb is None else rimb,
            silk=AIR.silk if silk is None else silk,
        )
        if at is not None:
            vals.update(lx=at[0], ly=at[1], lz=at[2])
        if kick_col is not None:
            vals.update(kick_r=kick_col[0], kick_g=kick_col[1], kick_b=kick_col[2])
        for n, v in vals.items():
            o[n] = float(v)
            if frame is not None:
                _ = o.keyframe_insert(f'["{n}"]', frame=frame)
        if frame is not None:
            _ = o.keyframe_insert("rotation_quaternion", frame=frame)
        return o

    def hook() -> None:
        """work out the size of a pixel before every picture; asked for twice it is still done once"""
        handlers = bpy.app.handlers
        if any(getattr(h, "__name__", "") == "_toon_pixel" for h in handlers.render_pre):
            return

        @handlers.persistent
        def _toon_pixel(sc: bpy.types.ID | None, *_graph: bpy.types.Depsgraph | None) -> None:
            pixel(sc if isinstance(sc, bpy.types.Scene) else None)

        handlers.render_pre.append(_toon_pixel)

    hook()

    def drive(sock: Socket, expr: str, names: dict[str, str], idx: int = -1) -> None:
        """let a socket follow TOON_KEY. names: name in the expression -> data path of the empty"""
        d = driver(sock, "default_value", idx)
        o = key_light()
        for n, path in names.items():
            v = d.variables.new()
            v.name = n
            v.type = "SINGLE_PROP"
            t = v.targets[0]
            t.id = o
            t.data_path = path
        d.expression = expr

    # third column of the matrix of a rotation w x y z: where its +Z axis points
    FORWARD: Final[tuple[str, str, str]] = ("2*(x*z+w*y)", "2*(y*z-w*x)", "1-2*(x*x+y*y)")
    QUAT: Final[dict[str, str]] = {
        "w": "rotation_quaternion[0]",
        "x": "rotation_quaternion[1]",
        "y": "rotation_quaternion[2]",
        "z": "rotation_quaternion[3]",
    }

    def towards_light(nt: bpy.types.NodeTree) -> Socket:
        """direction towards the light = +Z axis of the empty"""
        c = nt.nodes.new("ShaderNodeCombineXYZ")
        for i, e in enumerate(FORWARD):
            drive(c.inputs[i], e, QUAT)
        return c.outputs[0]

    def follow_bone(d: bpy.types.Driver, rig: bpy.types.Object, bone: str, expr: str) -> None:
        """drive with the rotation w x y z of a bone in world space"""
        for k in "wxyz":
            q = d.variables.new()
            q.name = k
            q.type = "TRANSFORMS"
            t = q.targets[0]
            t.id = rig
            t.bone_target = bone
            _ = setup(t, transform_type="ROT_" + k.upper())
            t.rotation_mode = "QUATERNION"
            t.transform_space = "WORLD_SPACE"
        d.expression = expr

    # axis, its direction at rest, its three numbers from the rotation of the head bone
    HEADV: Final[tuple[tuple[str, tuple[int, int, int], tuple[str, str, str]], ...]] = (
        ("X", (1, 0, 0), ("1-2*(y*y+z*z)", "2*(x*y+w*z)", "2*(x*z-w*y)")),
        ("Up", (0, 0, 1), ("2*(x*y-w*z)", "1-2*(x*x+z*z)", "2*(y*z+w*x)")),
        ("Front", (0, -1, 0), FORWARD),
    )

    def head_axes() -> bpy.types.ShaderNodeTree:
        """node group with the axes of her head in world space: X (her left), Up, Front. At rest until bind_head(rig)
        hangs them on the head bone"""
        if isinstance(old := bl.find(bpy.data.node_groups, "OpusHead"), bpy.types.ShaderNodeTree):
            return old
        g = shader_group("OpusHead")
        go = g.nodes.new("NodeGroupOutput")
        for n, v, _ in HEADV:
            _ = plug(g, n, "NodeSocketVector", "OUTPUT")
            c = g.nodes.new("ShaderNodeCombineXYZ")
            c.name = "AX_" + n
            for i in range(3):
                put(c.inputs[i], v[i])
            _ = g.links.new(c.outputs[0], go.inputs[n])
        return g

    def bind_head(rig: bpy.types.Object, bone: str = "head") -> None:
        """let head_axes() follow the head bone (its X = her left, Y = up, Z = the way she looks)"""
        g = bl.find(bpy.data.node_groups, "OpusHead")
        if not g or bone not in skeleton(rig).bones:
            return
        for n, _, ex in HEADV:
            c = g.nodes["AX_" + n]
            for i, e in enumerate(ex):
                _ = c.inputs[i].driver_remove("default_value")
                follow_bone(driver(c.inputs[i], "default_value"), rig, bone, e)

    def group() -> bpy.types.ShaderNodeTree:
        if isinstance(old := bl.find(bpy.data.node_groups, "OpusToon"), bpy.types.ShaderNodeTree):
            return old
        g = shader_group("OpusToon")
        c_, f_, v_ = "NodeSocketColor", "NodeSocketFloat", "NodeSocketVector"
        for n, t, d in (
            ("Base", c_, (1, 1, 1, 1)),
            ("Shade", c_, _LOOK["SHADE_TINT"]),
            ("Threshold", f_, 0.12),
            ("CastScale", f_, 1.0),
            ("RimScale", f_, 1.0),
            ("Spec", f_, 0.0),
            ("SpecColor", c_, (1, 1, 1, 1)),
            ("SpecSize", f_, 0.9),
            ("Mask", f_, 1.0),
            ("Glow", f_, 0.0),
            ("Normal", v_, (0, 0, 0)),
            ("Jitter", v_, (0, 0, 0)),
            # width of the half tone past the terminator (N.L), its place between Shade (0) and Base (1) ; strength and
            # tint of the third tone ; contact shade on lit cloth ; coral border of skin ; lean of the light towards the
            # camera ; how far behind a contour nothing may lie for a rim light (thicker than a hollow sleeve, or it would
            # shine through its single layer)
            ("HalfWidth", f_, 0.15),
            ("HalfMix", f_, 0.42),
            ("DeepScale", f_, 1.0),
            ("DeepTint", c_, _LOOK["DEEP_TINT"]),
            ("Contact", f_, 0.0),
            ("Term", f_, 0.0),
            ("TermColor", c_, _LOOK["TERM_TINT"]),
            ("TermWidth", f_, 0.045),
            ("Hug", f_, 0.0),
            ("RimDepth", f_, 0.060),
            # Form = the lit tone turns softly before the crisp edge ; Ambient = sky from above and floor from below in
            # the shade ; Occ = soft occlusion (one random ray per sample) ; Fuzz = light in the fibres at grazing angles
            # ; Trans = light from behind shines through ; Pen = half angle of the light: shadow edges soften with
            # distance
            ("Form", f_, 0.0),
            ("Ambient", f_, 0.0),
            ("Occ", f_, 0.0),
            ("Fuzz", f_, 0.0),
            ("FuzzColor", c_, (1, 1, 1, 1)),
            ("Trans", f_, 0.0),
            ("TransColor", c_, _LOOK["TRANS_TINT"]),
            ("Pen", f_, 0.0),
            ("Relief", f_, 0.0),
            # tones inside the lit side: beside the edge, in the open, where the light falls straight (factors on the
            # colour); width of the one crisp edge; softness of the half tone; red glow of skin at the edge, wider the
            # smaller the form (Kappa = 1/radius); reach of the fibres; how much brighter the shade is from above than
            # from below
            ("NearTint", c_, (1, 1, 1, 1)),
            ("BaseTint", c_, (1, 1, 1, 1)),
            ("PeakTint", c_, (1, 1, 1, 1)),
            ("Soft", f_, 0.0),
            ("HalfSoft", f_, 0.0),
            ("SSS", f_, 0.0),
            ("Kappa", f_, 20.0),
            ("FuzzPow", f_, 1.5),
            ("AmbLum", f_, 0.0),
        ):
            s = setup(plug(g, n, t), default_value=d)
            if n in ("Normal", "Jitter"):
                s.hide_value = True
        _ = plug(g, "Shader", "NodeSocketShader", "OUTPUT")
        _ = plug(g, "Lit", "NodeSocketFloat", "OUTPUT")
        nt = g
        b = Builder(g)
        ms, vs = b.math, b.vector_math
        gi = nt.nodes.new("NodeGroupInput")
        go = nt.nodes.new("NodeGroupOutput")
        ls = nt.links.new

        lss = towards_light(nt)  # the light itself; ld = the light this material draws with
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        vd = geo.outputs["Incoming"]
        lp = nt.nodes.new("ShaderNodeCombineXYZ")
        for i_, q_ in enumerate(("lx", "ly", "lz")):
            _ = ls(b.prop(q_), lp.inputs[i_])
        d_ = vs("SUBTRACT", lp.outputs[0], geo.outputs["Position"])
        pt_ = b.prop("point")
        # a lamp close to her instead of a sun
        lss = vs(
            "NORMALIZE", vs("ADD", vs("SCALE", lss, k=ms("SUBTRACT", 1.0, pt_)), vs("SCALE", vs("NORMALIZE", d_), k=pt_))
        )
        at_ = ms(
            "MINIMUM",
            ms("MAXIMUM", ms("POWER", ms("DIVIDE", 0.30, ms("MAXIMUM", vs("LENGTH", d_, out=1), 0.02)), 1.4), 0.16),
            1.12,
        )
        fl_ = b.prop("fall")
        keyf = ms("ADD", 1.0, ms("MULTIPLY", ms("SUBTRACT", at_, 1.0), fl_))
        shf = ms("ADD", 1.0, ms("MULTIPLY", ms("SUBTRACT", ms("POWER", at_, 0.55), 1.0), fl_))
        hg = ms("MINIMUM", ms("ADD", gi.outputs["Hug"], b.prop("hug")), 0.9)
        ld = vs("NORMALIZE", vs("ADD", vs("SCALE", lss, k=ms("SUBTRACT", 1.0, hg)), vs("SCALE", vd, k=hg)))
        nn = gi.outputs["Normal"]
        has = ms("GREATER_THAN", vs("LENGTH", nn, out=1), 0.01)
        mixn = nt.nodes.new("ShaderNodeMix")
        _ = setup(mixn, data_type="VECTOR")
        _ = ls(has, mixn.inputs[0])
        _ = ls(geo.outputs["Normal"], mixn.inputs[4])
        _ = ls(nn, mixn.inputs[5])
        nv = mixn.outputs[1]
        ndl = vs("DOT_PRODUCT", nv, ld, out=1)
        soft = ms("ADD", b.prop("soft"), gi.outputs["Soft"])
        th = ms("ADD", gi.outputs["Threshold"], b.prop("bias"))
        lit = nt.nodes.new("ShaderNodeMapRange")
        _ = setup(lit, interpolation_type="SMOOTHSTEP")
        _ = ls(ndl, lit.inputs["Value"])
        _ = ls(ms("SUBTRACT", th, soft), lit.inputs["From Min"])
        _ = ls(ms("ADD", th, soft), lit.inputs["From Max"])

        def feel(
            pos: Socket, way: Socket, length: float | Socket, step: float, tries: int, name: str
        ) -> tuple[list[tuple[Socket, Socket]], Socket]:
            """follow a ray through ink hulls and other things that let light pass (attribute _shell). -> [(hit nothing
            but solid, distance)], still inside a hull after the last try"""

            reach: Socket | None = None
            out: list[tuple[Socket, Socket]] = []
            for k in range(tries):
                ray = nt.nodes.new("ShaderNodeRaycast")
                ray.name = f"{name}_{k}"
                sample(ray, "_shell")
                _ = ls(pos, ray.inputs["Position"])
                _ = ls(way, ray.inputs["Direction"])
                b.set(ray.inputs["Length"], length)
                shell = ms("GREATER_THAN", ray.outputs["_shell"], 0.5)
                hit = ray.outputs["Is Hit"] if reach is None else ms("MULTIPLY", ray.outputs["Is Hit"], reach)
                out.append((ms("MULTIPLY", hit, ms("SUBTRACT", 1.0, shell)), ray.outputs["Hit Distance"]))
                reach = ms("MULTIPLY", hit, shell)
                pos = vs("ADD", ray.outputs["Hit Position"], vs("SCALE", way, k=step))
            if reach is None:
                raise ValueError("a ray needs at least one try")
            return out, reach

        def most(q: list[Socket]) -> Socket:
            r = q[0]
            for x in q[1:]:
                r = ms("MAXIMUM", r, x)
            return r

        # shadow ray towards the light; passes through ink-line hulls (vertex group '_shell') so lines never shade the
        # drawing
        wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
        _ = setup(wn, noise_dimensions="3D")
        _ = ls(vs("SCALE", geo.outputs["Position"], k=91733.7), wn.inputs["Vector"])
        sr = nt.nodes.new("ShaderNodeSeparateColor")
        _ = ls(wn.outputs["Color"], sr.inputs[0])  # three random numbers, different for every sample

        def ball(a: Socket, b: Socket) -> Socket:
            z = ms("SUBTRACT", 1.0, ms("MULTIPLY", 2.0, a))
            q = ms("SQRT", ms("MAXIMUM", 0.0, ms("SUBTRACT", 1.0, ms("MULTIPLY", z, z))))
            f = ms("MULTIPLY", b, 2 * math.pi)
            c = nt.nodes.new("ShaderNodeCombineXYZ")
            _ = ls(ms("MULTIPLY", q, ms("COSINE", f)), c.inputs[0])
            _ = ls(ms("MULTIPLY", q, ms("SINE", f)), c.inputs[1])
            _ = ls(z, c.inputs[2])
            return c.outputs[0]

        balls = ball(sr.outputs[0], sr.outputs[1])
        # Jitter bends the shadow ray a little (hair: a different amount per strand, so that shadow edges follow the
        # strands)
        lj = vs(
            "NORMALIZE",
            vs(
                "ADD",
                vs("ADD", ld, vs("SCALE", balls, k=ms("MULTIPLY", gi.outputs["Pen"], b.prop("pen")))),
                gi.outputs["Jitter"],
            ),
        )
        pos = vs("ADD", geo.outputs["Position"], _off(nt, geo))
        s_, reach = feel(pos, lj, b.prop("reach"), 0.0008, 6, "LIGHT_RAY")
        shadow = named(ms("MAXIMUM", most([a for a, _ in s_]), reach), "SHADOW_LAST")
        cast = ms("MULTIPLY", shadow, ms("MULTIPLY", b.prop("cast"), gi.outputs["CastScale"]))
        gate = named(ms("MULTIPLY", 1.0, 1.0), "GATE")
        vis = ms("MULTIPLY", ms("MULTIPLY", ms("SUBTRACT", 1.0, cast), gi.outputs["Mask"]), gate)
        # GATE can be driven independently for a travelling pool of light.
        l_ = ms("MULTIPLY", lit.outputs[0], vis)

        def rgb(p: str) -> Socket:
            c = nt.nodes.new("ShaderNodeCombineColor")
            for i, k in enumerate("rgb"):
                drive(c.inputs[i], "v", {"v": f'["{p}_{k}"]'})
            if p == "key":
                return vs("SCALE", c.outputs[0], k=keyf)
            return vs("SCALE", c.outputs[0], k=shf) if p == "shade" else c.outputs[0]

        def mul(x: Socket, y: Socket) -> Socket:
            return b.mix(1.0, x, y, "MULTIPLY")

        # tones: base | half tone just past the terminator | shade | deep tone where something lies close above the
        # surface or the form turns far away
        a_all = mul(gi.outputs["Shade"], rgb("shade"))
        bs = mul(gi.outputs["Base"], rgb("key"))
        sx = nt.nodes.new("ShaderNodeSeparateXYZ")
        _ = ls(nv, sx.inputs[0])
        up_ = b.ramp(sx.outputs[2], -0.75, 0.85)
        hemi = b.mix(up_, rgb("gnd"), rgb("sky"))
        lum = vs("DOT_PRODUCT", hemi, (0.2126, 0.7152, 0.0722), out=1)
        hemi = vs("SCALE", hemi, k=ms("DIVIDE", 1.0, ms("MAXIMUM", lum, 0.05)))
        a_all = b.mix(ms("MULTIPLY", gi.outputs["Ambient"], b.prop("amb")), a_all, mul(a_all, hemi))
        al = nt.nodes.new("ShaderNodeMapRange")
        _ = ls(up_, al.inputs["Value"])
        put(al.inputs["To Min"], 0.74)
        put(al.inputs["To Max"], 1.16)
        # shade is never one flat colour: cool from above, warm from the floor
        a_all = vs(
            "SCALE",
            a_all,
            k=ms(
                "ADD",
                1.0,
                ms("MULTIPLY", ms("SUBTRACT", al.outputs[0], 1.0), ms("MULTIPLY", gi.outputs["AmbLum"], b.prop("amb"))),
            ),
        )
        pos = vs("ADD", geo.outputs["Position"], _off(nt, geo))
        s_, _ = feel(pos, geo.outputs["Normal"], 0.045, 0.0006, 2, "NEAR_RAY")
        near = most([ms("MULTIPLY", a, b.ramp(d, 0.045, 0.004)) for a, d in s_])  # straight up from the surface
        away = b.ramp(ndl, -0.42, -0.50)
        deep = ms(
            "MULTIPLY",
            ms(
                "MULTIPLY",
                ms("MULTIPLY", ms("MAXIMUM", ms("MULTIPLY", near, 0.85), ms("MULTIPLY", away, 0.55)), b.prop("deep")),
                gi.outputs["DeepScale"],
            ),
            gi.outputs["Mask"],
        )
        a2 = b.mix(deep, a_all, b.mix(1.0, a_all, gi.outputs["DeepTint"], "MULTIPLY"))
        hw = gi.outputs["HalfWidth"]
        hs_ = ms("ADD", 0.005, gi.outputs["HalfSoft"])
        # crisp half tone
        half = ms(
            "MULTIPLY",
            ms(
                "MULTIPLY",
                b.ramp(ndl, ms("SUBTRACT", ms("SUBTRACT", th, hw), hs_), ms("ADD", ms("SUBTRACT", th, hw), hs_)),
                ms("SUBTRACT", 1.0, cast),
            ),
            ms(
                "MULTIPLY",
                ms("MULTIPLY", ms("MINIMUM", ms("DIVIDE", b.prop("mid"), 0.42), 1.6), gi.outputs["HalfMix"]),
                gi.outputs["Mask"],
            ),
        )
        a3 = b.mix(half, a2, bs)
        # lit side: contact shade right under a hem or collar (a short ray that leans upwards), coral border where skin
        # turns into its shade
        up = vs("NORMALIZE", vs("ADD", vs("SCALE", geo.outputs["True Normal"], k=0.45), (0, 0, 0.90)))
        s_, _ = feel(pos, up, 0.011, 0.0005, 2, "CONTACT_RAY")
        touch = ms("MULTIPLY", most([ms("MULTIPLY", a, b.ramp(d, 0.0085, 0.0055)) for a, d in s_]), gi.outputs["Contact"])
        sk = vs("NORMALIZE", vs("ADD", vs("SCALE", lss, k=0.55), (0, 0, 0.80)))
        e_ = ms(
            "ADD",
            ms("MULTIPLY", b.ramp(ndl, th, 1.0), 0.58),
            ms("MULTIPLY", ms("MAXIMUM", vs("DOT_PRODUCT", nv, sk, out=1), 0.0), 0.62),
            clamp=True,
        )
        tone = b.mix(
            f=b.ramp(e_, 0.78, 1.08),
            a=b.mix(b.ramp(e_, 0.02, 0.50), gi.outputs["NearTint"], gi.outputs["BaseTint"]),
            b=gi.outputs["PeakTint"],
        )
        bs = b.mix(gi.outputs["Form"], bs, mul(bs, tone))
        b2 = b.mix(touch, bs, b.mix(0.42, a_all, bs))
        tw = gi.outputs["TermWidth"]
        edge = ms(
            "MULTIPLY",
            ms("SUBTRACT", 1.0, b.ramp(ndl, ms("ADD", th, ms("MULTIPLY", tw, 0.75)), ms("ADD", th, tw))),
            gi.outputs["Term"],
        )
        b2 = b.mix(edge, b2, mul(gi.outputs["TermColor"], rgb("key")))
        # light from behind goes through the cloth: the shade glows where the surface looks straight away from the light
        lv_ = vs("DOT_PRODUCT", lss, vd, out=1)
        thr = ms(
            "MULTIPLY",
            ms(
                "MULTIPLY",
                ms("MULTIPLY", b.ramp(ndl, -0.05, -0.75), b.ramp(lv_, 0.15, -0.55)),
                ms("SUBTRACT", 1.0, ms("MULTIPLY", near, 0.8)),
            ),
            ms("MULTIPLY", gi.outputs["Trans"], b.prop("trans")),
        )
        a3 = b.mix(thr, a3, mul(bs, gi.outputs["TransColor"]))
        kap = ms("MULTIPLY", gi.outputs["Kappa"], gi.outputs["SSS"])
        t3 = nt.nodes.new("ShaderNodeCombineXYZ")
        for i_, mm_ in enumerate((0.0036, 0.0012, 0.0007)):
            _ = ls(
                b.ramp(ndl, ms("SUBTRACT", ms("SUBTRACT", th, soft), ms("MULTIPLY", kap, mm_)), ms("ADD", th, soft)),
                t3.inputs[i_],
            )
        t3s = vs("SCALE", t3.outputs[0], k=vis)
        mv = nt.nodes.new("ShaderNodeMix")
        _ = setup(mv, data_type="VECTOR")
        _ = setup(mv, factor_mode="NON_UNIFORM")
        _ = ls(t3s, mv.inputs[1])
        _ = ls(a3, mv.inputs[4])
        _ = ls(b2, mv.inputs[5])
        col = mv.outputs[1]
        # soft occlusion: one random ray over the hemisphere per sample, near things count more; it takes light from the
        # shade fully and from the lit side a little
        s_, _ = feel(
            pos=pos,
            way=vs("NORMALIZE", vs("ADD", vs("SCALE", geo.outputs["Normal"], k=1.02), balls)),
            length=0.26,
            step=0.0006,
            tries=2,
            name="SKY_RAY",
        )
        occ = most([ms("MULTIPLY", a, b.ramp(d, 0.26, 0.012)) for a, d in s_])
        occ = ms(
            "MULTIPLY",
            ms("MULTIPLY", occ, ms("MULTIPLY", gi.outputs["Occ"], b.prop("occ"))),
            ms("SUBTRACT", 1.0, ms("MULTIPLY", l_, 0.48)),
        )
        col = b.mix(occ, col, b.mix(1.0, col, gi.outputs["DeepTint"], "MULTIPLY"))
        # wrinkles: what the bumped normal does to the light, laid softly over every tone (a flat tone would swallow them)
        rl = ms("MULTIPLY", ms("SUBTRACT", ndl, vs("DOT_PRODUCT", geo.outputs["Normal"], ld, out=1)), gi.outputs["Relief"])
        rl = ms("MAXIMUM", -0.16, ms("MINIMUM", 0.10, rl))
        kk = nt.nodes.new("ShaderNodeCombineColor")
        for i_, w_ in enumerate((0.90, 1.0, 1.06)):
            _ = ls(ms("ADD", 1.0, ms("MULTIPLY", rl, w_)), kk.inputs[i_])
        col = mul(col, kk.outputs[0])
        # fibres stand up and catch light at the edge of a form
        fz = ms(
            "MULTIPLY",
            ms(
                "MULTIPLY",
                ms(
                    "POWER",
                    ms("SUBTRACT", 1.0, ms("ABSOLUTE", vs("DOT_PRODUCT", nv, vd, out=1)), clamp=True),
                    gi.outputs["FuzzPow"],
                ),
                gi.outputs["Fuzz"],
            ),
            ms("ADD", 0.35, ms("MULTIPLY", l_, 0.65)),
        )
        col = b.mix(fz, col, b.mix(0.5, mul(gi.outputs["FuzzColor"], rgb("key")), bs), "ADD")
        # specular band
        h = vs("NORMALIZE", vs("ADD", vd, lss))
        sp = ms("GREATER_THAN", vs("DOT_PRODUCT", nv, h, out=1), gi.outputs["SpecSize"])
        spm = ms("MULTIPLY", ms("MULTIPLY", sp, gi.outputs["Spec"]), l_)
        m2 = nt.nodes.new("ShaderNodeMix")
        _ = setup(m2, data_type="RGBA")
        _ = ls(spm, m2.inputs[0])
        _ = ls(col, m2.inputs[6])
        _ = ls(gi.outputs["SpecColor"], m2.inputs[7])
        col = m2.outputs[2]
        # rim: a ray that passes the point sideways, on the side of the light, and meets nothing behind it: there the form
        # ends. Light from behind draws the opposite contour as well
        w = ms("MULTIPLY", ms("MULTIPLY", b.prop("line"), b.prop("rimw")), 0.0046)
        back = vs("SCALE", vd, k=-1.0)
        front = vs("ADD", geo.outputs["Position"], vs("SCALE", vd, k=0.020))
        lv = vs("DOT_PRODUCT", lss, vd, out=1)
        sa = vs("NORMALIZE", vs("SUBTRACT", lss, vs("SCALE", vd, k=lv)))
        side = vs("NORMALIZE", vs("CROSS_PRODUCT", (0, 0, 1), vd))
        sb = vs("SUBTRACT", sa, vs("SCALE", side, k=ms("MULTIPLY", 2.0, vs("DOT_PRODUCT", sa, side, out=1))))

        def free(way: Socket, name: str) -> Socket:
            ss, reach = feel(vs("ADD", front, vs("SCALE", way, k=w)), back, gi.outputs["RimDepth"], 0.0004, 3, name)
            return ms("SUBTRACT", 1.0, ms("MAXIMUM", most([a for a, _ in ss]), reach), clamp=True)

        edge = ms(
            "MAXIMUM",
            ms("MULTIPLY", free(sa, "RIM_RAY_A"), b.ramp(lv, 0.97, 0.70)),
            ms("MULTIPLY", free(sb, "RIM_RAY_B"), ms("MULTIPLY", b.ramp(lv, -0.45, -0.80), b.prop("rimb"))),
        )
        # never in the middle of a surface that faces the camera
        edge = ms("MULTIPLY", edge, b.ramp(vs("DOT_PRODUCT", nv, vd, out=1), 0.96, 0.84))
        kk_ = ms(
            "MULTIPLY",
            ms(
                "MULTIPLY",
                ms("POWER", ms("SUBTRACT", 1.0, ms("ABSOLUTE", vs("DOT_PRODUCT", nv, vd, out=1)), clamp=True), 1.7),
                ms("SUBTRACT", ms("MULTIPLY", vs("DOT_PRODUCT", nv, lss, out=1), -1.4), 0.05, clamp=True),
            ),
            b.prop("kick"),
        )
        col = b.mix(kk_, col, rgb("kick"), "ADD")  # cold edge on the far side
        rim = ms("MULTIPLY", edge, ms("MULTIPLY", b.prop("rim"), gi.outputs["RimScale"]))
        add = nt.nodes.new("ShaderNodeMix")
        _ = setup(add, data_type="RGBA")
        _ = setup(add, blend_type="ADD")
        _ = setup(add, clamp_result=False)
        _ = ls(rim, add.inputs[0])
        _ = ls(col, add.inputs[6])
        _ = ls(rgb("rim"), add.inputs[7])
        em = nt.nodes.new("ShaderNodeEmission")
        _ = ls(add.outputs[2], em.inputs[0])
        _ = ls(ms("ADD", b.prop("level"), gi.outputs["Glow"]), em.inputs[1])
        _ = ls(em.outputs[0], go.inputs["Shader"])
        _ = ls(l_, go.inputs["Lit"])
        return g

    def named(socket: Socket, name: str) -> Socket:
        """name the node an output belongs to, so that it is found again"""
        if socket.node is None:
            raise ValueError(f"no node behind the output for {name}")
        socket.node.name = name
        return socket

    def sample(ray: bpy.types.Node, name: str, kind: Literal["FLOAT", "VECTOR"] = "FLOAT") -> None:
        """let a ray node read an attribute where it hits"""
        _ = bl.exact(ray, bpy.types.ShaderNodeRaycast).sample_attribute_items.new(kind, name)
        put(ray.inputs[name], name)

    def _off(nt: bpy.types.ShaderNodeTree, geo: bpy.types.Node) -> Socket:
        n = nt.nodes.new("ShaderNodeVectorMath")
        _ = setup(n, operation="SCALE")
        _ = nt.links.new(geo.outputs["True Normal"], n.inputs[0])
        put(n.inputs["Scale"], 0.0004)
        return n.outputs[0]

    def mark(nt: bpy.types.ShaderNodeTree, v: float = 1.0) -> None:
        """count for the picture `char`: where she is"""
        a = nt.nodes.new("ShaderNodeOutputAOV")
        _ = setup(a, aov_name="char")
        put(a.inputs["Value"], v)

    def _times(c: Colour, k: Tint) -> Colour:
        return c[0] * k[0], c[1] * k[1], c[2] * k[2], 1

    def toon(
        name: str,
        base: str,
        shade: str | None = None,
        threshold: float = 0.12,
        spec: float = 0.0,
        spec_col: str = _LOOK["SPEC_COLOR"],
        spec_size: float = 0.95,
        cast: float = 1.0,
        rim: float = 1.0,
        image: str | None = None,
        shade_image: str | None = None,
        uv: str = "UV",
        glow: float = 0.0,
        mult: Tint = _LOOK["SHADE_MULT"],
        back: str | None = None,
        back_shade: str | None = None,
        tones: Tones | None = None,
        rim_depth: float = 0.060,
    ) -> bpy.types.Material:
        """Toon material. base/shade are hex colours (PAL names ok). image: path of a base-colour texture (then shade =
        image*mult unless shade_image).
        rim_depth: see group(), needed for cloth of a single layer (sleeve, blouse)."""
        m = bl.find(bpy.data.materials, name)
        if m:
            return m
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = tree(m)
        nt.nodes.clear()
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        g = nt.nodes.new("ShaderNodeGroup")
        _ = setup(g, node_tree=group())
        g.name = "TOON"
        _ = key_light()
        shade = shade or (base + "_s" if base + "_s" in PAL else None)
        put(g.inputs["Base"], lin(base))
        put(g.inputs["Shade"], lin(shade) if shade else _times(lin(base), mult))
        for k, v in (
            ("Threshold", threshold),
            ("Spec", spec),
            ("SpecSize", spec_size),
            ("CastScale", cast),
            ("RimScale", rim),
            ("Glow", glow),
        ):
            put(g.inputs[k], v)
        put(g.inputs["SpecColor"], lin(spec_col))
        set_tones(g, tones or Tones())
        put(g.inputs["RimDepth"], rim_depth)
        if image:

            def tex(p: str) -> bpy.types.Node:
                t = nt.nodes.new("ShaderNodeTexImage")
                _ = setup(t, image=bpy.data.images.load(p, check_existing=True), interpolation="Cubic")
                u = setup(nt.nodes.new("ShaderNodeUVMap"), uv_map=uv)
                _ = nt.links.new(u.outputs[0], t.inputs[0])
                return t

            t = tex(image)
            _ = nt.links.new(t.outputs[0], g.inputs["Base"])
            if shade_image:
                _ = nt.links.new(tex(shade_image).outputs[0], g.inputs["Shade"])
            else:
                mu = nt.nodes.new("ShaderNodeMix")
                _ = setup(mu, data_type="RGBA", blend_type="MULTIPLY")
                put(mu.inputs[0], 1)
                put(mu.inputs[7], (*mult, 1))
                _ = nt.links.new(t.outputs[0], mu.inputs[6])
                _ = nt.links.new(mu.outputs[2], g.inputs["Shade"])
        if back:  # other colour on the reverse side (skirt lining, ribbons)
            ge = nt.nodes.new("ShaderNodeNewGeometry")
            behind = lin(back)
            dark = lin(back_shade) if back_shade else lin(back + "_s") if back + "_s" in PAL else _times(behind, mult)
            for sock, c in (("Base", behind), ("Shade", dark)):
                x = nt.nodes.new("ShaderNodeMix")
                _ = setup(x, data_type="RGBA")
                _ = nt.links.new(ge.outputs["Backfacing"], x.inputs[0])
                inp = g.inputs[sock]
                if src := source(inp):
                    _ = nt.links.new(src, x.inputs[6])
                else:
                    put(x.inputs[6], value(inp))
                put(x.inputs[7], c)
                _ = nt.links.new(x.outputs[2], inp)
        _ = nt.links.new(g.outputs[0], o.inputs["Surface"])
        mark(nt)
        return m

    def set_tones(g: bpy.types.Node, t: Tones) -> None:
        """give a material its tones; g = its TOON node"""
        i = g.inputs
        put(i["Contact"], t.contact)
        put(i["Hug"], t.hug)
        if t.half:
            put(i["HalfWidth"], t.half[0])
            put(i["HalfMix"], t.half[1])
        if t.deep:
            put(i["DeepScale"], t.deep[0])
            put(i["DeepTint"], (*t.deep[1], 1))
        if t.term:
            put(i["Term"], t.term[0])
            put(i["TermColor"], lin(t.term[1]))
            put(i["TermWidth"], t.term[2])

    # ---------------------------------------------------------------- metal and satin: a colour ramp over the normal as the camera sees it
    GOLD: Final[list[tuple[float, str]]] = _LOOK["GOLD"]
    METAL_DIRECTION: Final[Tint] = (-0.42, 0.80, -0.42)

    def _cam_normal(nt: bpy.types.ShaderNodeTree) -> Socket:
        ge = nt.nodes.new("ShaderNodeNewGeometry")
        v = nt.nodes.new("ShaderNodeVectorTransform")
        _ = setup(v, vector_type="NORMAL", convert_from="WORLD", convert_to="CAMERA")
        _ = nt.links.new(ge.outputs["Normal"], v.inputs[0])
        return v.outputs[0]

    def color_ramp(nt: bpy.types.ShaderNodeTree, x: Socket, stops: Sequence[tuple[float, str]]) -> Socket:
        r = nt.nodes.new("ShaderNodeValToRGB")
        if (ramp := bl.exact(r, bpy.types.ShaderNodeValToRGB).color_ramp) is None:
            raise ValueError("a colour ramp without a ramp")
        e = ramp.elements
        while len(e) < len(stops):
            _ = e.new(0.5)
        for q, (p, c) in zip(e, stops):
            q.position = p
            q.color = lin(c)
        _ = nt.links.new(x, r.inputs[0])
        return r.outputs[0]

    def _tint(nt: bpy.types.ShaderNodeTree, c: Socket, k: Tint) -> Socket:
        m = nt.nodes.new("ShaderNodeMix")
        _ = setup(m, data_type="RGBA", blend_type="MULTIPLY")
        put(m.inputs[0], 1)
        _ = nt.links.new(c, m.inputs[6])
        put(m.inputs[7], (*k, 1))
        return m.outputs[2]

    def gold(
        name: str,
        stops: list[tuple[float, str]] = GOLD,
        shade: Tint = _LOOK["METAL_SHADE"],
        threshold: float = 0.0,
        rim: float = 0.8,
        wrap: tuple[float, float] | tuple[float, float, int] | None = None,
    ) -> bpy.types.Material:
        """Camera-relative metal. Neighbouring dark and bright stops describe reflected bands.
        wrap=(pitch, amount) lays a spiral along a cord; the vertex attribute `dk` darkens grooves."""
        m = bl.find(bpy.data.materials, name)
        if m:
            return m
        m = toon(name, *_LOOK["METAL_BASE"], threshold=threshold, rim=rim, tones=Tones(**_LOOK["METAL_TONES"]))
        nt = tree(m)
        g = nt.nodes["TOON"]
        n = _cam_normal(nt)
        d = nt.nodes.new("ShaderNodeVectorMath")
        _ = setup(d, operation="DOT_PRODUCT")
        _ = nt.links.new(n, d.inputs[0])
        put(d.inputs[1], Vector(METAL_DIRECTION).normalized()[:])
        u = nt.nodes.new("ShaderNodeMath")
        _ = setup(u, operation="MULTIPLY_ADD")
        _ = nt.links.new(d.outputs["Value"], u.inputs[0])
        put(u.inputs[1], 0.5)
        put(u.inputs[2], 0.5)
        b = Builder(nt)
        x = u.outputs[0]
        # turns of thread: along the cord when its uv counts them (wrap[2]), else across a slanted direction in the rest
        # pose, mirrored left and right
        if wrap:
            px = b.math("MULTIPLY", b.n("ShaderNodeCameraData").outputs["View Distance"], b.prop("pxk"))
            r = b.sep(b.attr("rest"))
            uv = b.sep(b.n("ShaderNodeUVMap", uv_map="UV").outputs[0])
            q = (
                b.math("ADD", uv[1], uv[0])
                if len(wrap) > 2 and wrap[2]
                else b.math(
                    "DIVIDE",
                    b.math(
                        "ADD",
                        b.math("SUBTRACT", r[2], b.math("MULTIPLY", b.math("ABSOLUTE", r[0]), 0.80)),
                        b.math("MULTIPLY", r[1], 0.30),
                    ),
                    wrap[0],
                )
            )
            x = b.math(
                "ADD",
                x,
                b.math(
                    "MULTIPLY",
                    b.math("MULTIPLY", b.math("SINE", b.math("MULTIPLY", q, 2 * math.pi)), wrap[1]),
                    b.ramp(b.math("DIVIDE", wrap[0], px), 1.4, 3.2),
                ),
            )
        c = color_ramp(nt, x, stops)
        dk = b.n("ShaderNodeAttribute", attribute_name="dk").outputs[2]
        gk = b.n("ShaderNodeCombineColor")
        for i_, w_ in enumerate((0.56, 0.68, 0.74)):
            _ = b.link(b.math("SUBTRACT", 1.0, b.math("MULTIPLY", dk, w_)), gk.inputs[i_])
        c = b.mix(1.0, c, gk.outputs[0], "MULTIPLY")
        _ = nt.links.new(c, g.inputs["Base"])
        _ = nt.links.new(_tint(nt, c, shade), g.inputs["Shade"])
        return m

    def satin(m: bpy.types.Material, amount: float = 1.0) -> bpy.types.Material:
        """A low, soft satin sheen scaled by amount."""
        return silk(m, broad=0.46 * amount, narrow=0.46 * amount, thread=0.22, wave=0.08, flat=0.35, edge=(0.20, 0.86))

    # ---------------------------------------------------------------- matter: what a thing is made of
    @final
    class Builder:
        """small node builder"""

        def __init__(self, nt: bpy.types.NodeTree) -> None:
            self.nt: bpy.types.NodeTree = nt

        def link(self, out: Socket, sock: Socket) -> None:
            _ = self.nt.links.new(out, sock)

        def set(self, sock: Socket, x: Input) -> None:
            """link a socket, or set the value it has while nothing is linked"""
            if isinstance(x, bpy.types.NodeSocket):
                self.link(x, sock)
            else:
                put(sock, x)

        def n(self, t: str, **k: bl.Setting) -> bpy.types.Node:
            return setup(self.nt.nodes.new(t), **k)

        def math(self, op: str, *a: float | Socket, clamp: bool = False) -> Socket:
            q = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
            for i, x in enumerate(a):
                self.set(q.inputs[i], x)
            return q.outputs[0]

        def vector_math(self, op: str, *a: Input, out: int = 0, k: float | Socket | None = None) -> Socket:
            q = self.n("ShaderNodeVectorMath", operation=op)
            for i, x in enumerate(a):
                self.set(q.inputs[i], x)
            if k is not None:
                self.set(q.inputs["Scale"], k)
            return q.outputs[out]

        def xyz(self, x: float | Socket, y: float | Socket, z: float | Socket = 0.0) -> Socket:
            q = self.n("ShaderNodeCombineXYZ")
            for i, v in enumerate((x, y, z)):
                self.set(q.inputs[i], v)
            return q.outputs[0]

        def sep(self, v: Socket) -> bpy.types.NodeOutputs:
            q = self.n("ShaderNodeSeparateXYZ")
            self.link(v, q.inputs[0])
            return q.outputs

        def ramp(
            self,
            x: Socket,
            a: float | Socket,
            b: float | Socket,
            lo: float = 0.0,
            hi: float = 1.0,
            kind: Literal["SMOOTHSTEP", "LINEAR"] = "SMOOTHSTEP",
        ) -> Socket:
            q = self.n("ShaderNodeMapRange", interpolation_type=kind)
            for k, v in (("Value", x), ("From Min", a), ("From Max", b), ("To Min", lo), ("To Max", hi)):
                self.set(q.inputs[k], v)
            return q.outputs[0]

        def noise(
            self,
            v: Socket,
            scale: float | Socket = 1.0,
            detail: float = 0.0,
            rough: float = 0.5,
            dim: str = "3D",
            dist: float = 0.0,
        ) -> Socket:
            q = self.n("ShaderNodeTexNoise", noise_dimensions=dim)
            self.link(v, q.inputs["Vector"])
            self.set(q.inputs["Scale"], scale)
            put(q.inputs["Detail"], detail)
            put(q.inputs["Roughness"], rough)
            put(q.inputs["Distortion"], dist)
            return q.outputs[0]

        def mix(self, f: float | Socket, a: Input, b: Input, mode: str = "MIX", clamp: bool = False) -> Socket:
            """mix two colours"""
            q = self.n("ShaderNodeMix", data_type="RGBA", blend_type=mode, clamp_result=clamp)
            self.set(q.inputs[0], f)
            self.set(q.inputs[6], a)
            self.set(q.inputs[7], b)
            return q.outputs[2]

        def between(self, f: float | Socket, a: Input, b: Input) -> Socket:
            """mix two vectors"""
            q = self.n("ShaderNodeMix", data_type="VECTOR")
            self.set(q.inputs[0], f)
            self.set(q.inputs[4], a)
            self.set(q.inputs[5], b)
            return q.outputs[1]

        def grey(self, x: float | Socket) -> Socket:
            q = self.n("ShaderNodeCombineColor")
            for i in range(3):
                self.set(q.inputs[i], x)
            return q.outputs[0]

        def prop(self, name: str) -> Socket:
            """a number that lives on TOON_KEY"""
            q = self.n("ShaderNodeValue")
            q.label = name
            drive(q.outputs[0], "v", {"v": f'["{name}"]'})
            return q.outputs[0]

        def attr(self, name: str) -> Socket:
            return self.n("ShaderNodeAttribute", attribute_name=name).outputs["Vector"]

        def uv(self) -> Socket:
            return self.n("ShaderNodeUVMap", uv_map="UV").outputs[0]

        def group(self, inside: bpy.types.NodeTree) -> bpy.types.Node:
            return self.n("ShaderNodeGroup", node_tree=inside)

    def finish_group() -> bpy.types.ShaderNodeTree:
        """threads, slubs, patches of tone, crumples, grain. Everything hangs on the rest position of the costume
        (attributes `rest`, `rn`, written by Ctx.finish), so it travels with the cloth; every detail fades out before it
        gets smaller than two pixels"""
        if isinstance(old := bl.find(bpy.data.node_groups, "OpusFinish"), bpy.types.ShaderNodeTree):
            return old
        g = shader_group("OpusFinish")
        c_, f_, v_ = "NodeSocketColor", "NodeSocketFloat", "NodeSocketVector"
        for n, t, d in (
            ("Base", c_, (1, 1, 1, 1)),
            ("Shade", c_, _LOOK["SHADE_TINT"]),
            ("Thread", f_, 0.0),
            ("Pitch", f_, 0.0006),
            ("Slub", f_, 0.0),
            ("SlubW", f_, 0.0013),
            ("SlubL", f_, 0.034),
            ("Mottle", f_, 0.0),
            ("MottleSize", f_, 0.055),
            ("Hue", f_, 0.0),
            ("Crumple", f_, 0.0),
            ("CrumpleSize", f_, 0.024),
            ("Grain", f_, 0.0),
            ("GrainSize", f_, 0.0012),
            ("Drop", f_, 0.0),
        ):
            _ = setup(plug(g, n, t), default_value=d)
        for n, t in (("Base", c_), ("Shade", c_), ("Normal", v_), ("Streak", f_)):
            _ = plug(g, n, t, "OUTPUT")
        b = Builder(g)
        gi = g.nodes.new("NodeGroupInput").outputs
        go = g.nodes.new("NodeGroupOutput").inputs
        ms, vs = b.math, b.vector_math
        rest = b.attr("rest")
        rn = b.attr("rn")
        _ = key_light()
        px = ms("MULTIPLY", b.n("ShaderNodeCameraData").outputs["View Distance"], b.prop("pxk"))
        all_ = b.prop("grain")

        def fade(w: Socket, k0: float = 1.2, k1: float = 2.6) -> Socket:
            return b.ramp(ms("DIVIDE", w, px), k0, k1)

        # which of the three planes of the rest pose the threads lie in: chosen at random per sample near the borders, so
        # that nothing is computed three times
        a = b.sep(vs("ABSOLUTE", rn))
        w = [ms("POWER", q, 7.0) for q in a]
        t = ms("ADD", ms("ADD", w[0], w[1]), ms("ADD", w[2], 1e-6))
        wn = b.n("ShaderNodeTexWhiteNoise")
        b.link(vs("SCALE", b.n("ShaderNodeNewGeometry").outputs["Position"], k=71993.1), wn.inputs["Vector"])
        r = ms("MULTIPLY", wn.outputs["Value"], t)
        p = b.sep(rest)
        side = ms("LESS_THAN", r, w[0])
        top = ms("GREATER_THAN", r, ms("ADD", w[0], w[1]))
        u = ms("ADD", ms("MULTIPLY", p[1], side), ms("MULTIPLY", p[0], ms("SUBTRACT", 1.0, side)))
        v = ms("ADD", ms("MULTIPLY", p[1], top), ms("MULTIPLY", p[2], ms("SUBTRACT", 1.0, top)))
        # plain weave
        us, ws = ms("DIVIDE", u, gi["Pitch"]), ms("DIVIDE", v, gi["Pitch"])

        def c(x: Socket) -> Socket:
            return ms("COSINE", ms("MULTIPLY", ms("SUBTRACT", ms("FRACT", x), 0.5), math.pi))

        cu, cv = c(us), c(ws)
        par = ms("PINGPONG", ms("ADD", ms("FLOOR", us), ms("FLOOR", ws)), 1.0)
        wp = ms("MULTIPLY", cu, ms("MULTIPLY_ADD", cv, 0.45, 0.55))
        wf = ms("MULTIPLY", cv, ms("MULTIPLY_ADD", cu, 0.45, 0.55))
        weave = ms("ADD", ms("MULTIPLY", wp, par), ms("MULTIPLY", wf, ms("SUBTRACT", 1.0, par)))
        # slubs: threads that are thicker for a finger's length
        s1 = b.noise(b.xyz(ms("DIVIDE", u, gi["SlubW"]), ms("DIVIDE", v, gi["SlubL"])), 1.0, 0.0, dim="2D")
        s2 = b.noise(b.xyz(ms("DIVIDE", u, gi["SlubL"]), ms("DIVIDE", v, gi["SlubW"])), 1.0, 0.0, dim="2D")
        mt = b.noise(vs("DIVIDE", rest, b.xyz(gi["MottleSize"], gi["MottleSize"], gi["MottleSize"])), 1.0, 2.0, 0.55)
        gr = b.noise(vs("DIVIDE", rest, b.xyz(gi["GrainSize"], gi["GrainSize"], gi["GrainSize"])), 1.0, 1.0, 0.6)

        def cen(x: Socket, k: float) -> Socket:
            return ms("MULTIPLY", ms("SUBTRACT", x, 0.5), k)

        streak = ms("MULTIPLY", ms("ADD", cen(s1, 0.40), cen(s2, 1.15)), fade(gi["SlubW"]))
        w2, l2 = ms("MULTIPLY", gi["SlubW"], 2.7), ms("MULTIPLY", gi["SlubL"], 1.7)
        s3 = b.noise(b.xyz(ms("DIVIDE", u, w2), ms("DIVIDE", v, l2)), 1.0, 0.0, dim="2D")
        s4 = b.noise(b.xyz(ms("DIVIDE", u, l2), ms("DIVIDE", v, w2)), 1.0, 0.0, dim="2D")
        streak = ms("ADD", streak, ms("MULTIPLY", ms("MULTIPLY", ms("ADD", cen(s3, 0.30), cen(s4, 1.0)), fade(w2)), 0.62))
        m = ms(
            "ADD",
            ms(
                "ADD",
                ms(
                    "MULTIPLY",
                    ms("MULTIPLY", ms("SUBTRACT", weave, 0.50), 2.0),
                    ms("MULTIPLY", gi["Thread"], fade(gi["Pitch"])),
                ),
                ms("MULTIPLY", ms("MULTIPLY", streak, 2.6), gi["Slub"]),
            ),
            ms(
                "ADD",
                ms("MULTIPLY", cen(mt, 2.6), gi["Mottle"]),
                ms("MULTIPLY", ms("MULTIPLY", cen(gr, 2.4), gi["Grain"]), fade(gi["GrainSize"], 0.9, 2.0)),
            ),
        )
        way = towards_light(g)
        nl_ = vs("DOT_PRODUCT", b.n("ShaderNodeNewGeometry").outputs["Normal"], way, out=1)
        gz = ms("SQRT", ms("MAXIMUM", ms("SUBTRACT", 1.0, ms("MULTIPLY", nl_, nl_)), 0.0))
        m = ms("MULTIPLY", ms("MULTIPLY", m, all_), ms("MULTIPLY_ADD", gz, 0.62, 0.38))
        h = ms(
            "MULTIPLY",
            ms(
                "MULTIPLY",
                cen(
                    x=b.noise(
                        v=vs(
                            "DIVIDE",
                            rest,
                            b.xyz(
                                x=ms("MULTIPLY", gi["MottleSize"], 1.7),
                                y=ms("MULTIPLY", gi["MottleSize"], 1.7),
                                z=ms("MULTIPLY", gi["MottleSize"], 1.7),
                            ),
                        ),
                        scale=1.0,
                        detail=1.0,
                    ),
                    k=3.0,
                ),
                gi["Hue"],
            ),
            all_,
        )
        hc = b.n("ShaderNodeCombineColor")
        b.link(ms("MULTIPLY_ADD", h, 0.022, 1.0), hc.inputs[0])
        put(hc.inputs[1], 1.0)
        b.link(ms("MULTIPLY_ADD", h, -0.050, 1.0), hc.inputs[2])
        dr = b.mix(ms("MULTIPLY", gi["Drop"], b.ramp(p[2], *_LOOK["DROP_RANGE"])),
                   (1.0, 1.0, 1.0, 1.0), _LOOK["DROP_TINT"])
        hc_ = b.mix(1.0, hc.outputs[0], dr, "MULTIPLY")  # clothes get a little darker and warmer towards the floor
        for n, k in (("Base", 1.0), ("Shade", 0.85)):
            b.link(b.mix(1.0, b.mix(1.0, gi[n], b.grey(ms("MULTIPLY_ADD", m, k, 1.0)), "MULTIPLY"), hc_, "MULTIPLY"), go[n])
        # crumples: cloth is never a perfect surface, the edge of the shade wanders a little
        cr = b.noise(
            v=vs("DIVIDE", rest, b.xyz(gi["CrumpleSize"], gi["CrumpleSize"], ms("MULTIPLY", gi["CrumpleSize"], 1.8))),
            scale=1.0,
            detail=1.5,
            rough=0.5,
            dist=0.35,
        )
        bp = b.n("ShaderNodeBump")
        put(bp.inputs["Strength"], 1.0)
        b.link(ms("MULTIPLY", ms("MULTIPLY", gi["Crumple"], gi["CrumpleSize"]), all_), bp.inputs["Distance"])
        b.link(cr, bp.inputs["Height"])
        b.link(bp.outputs["Normal"], go["Normal"])
        b.link(streak, go["Streak"])
        return g

    @dataclass(frozen=True, slots=True)
    class Matter:
        """What a thing is made of: inputs of the finish group, and behind it of the toon group (group() and
        finish_group() say what each one does). None leaves an input as it is."""

        thread: float | None = None
        pitch: float | None = None
        slub: float | None = None
        slub_w: float | None = None
        slub_l: float | None = None
        mottle: float | None = None
        mottle_size: float | None = None
        hue: float | None = None
        crumple: float | None = None
        crumple_size: float | None = None
        grain: float | None = None
        grain_size: float | None = None
        drop: float | None = None
        near_tint: Colour | None = None
        base_tint: Colour | None = None
        peak_tint: Colour | None = None
        half_width: float | None = None
        half_mix: float | None = None
        half_soft: float | None = None
        deep_scale: float | None = None
        form: float | None = None
        soft: float | None = None
        relief: float | None = None
        ambient: float | None = None
        amb_lum: float | None = None
        occ: float | None = None
        fuzz: float | None = None
        fuzz_pow: float | None = None
        trans: float | None = None
        pen: float | None = None
        spec: float | None = None
        spec_color: Colour | None = None
        sss: float | None = None
        kappa: float | None = None
        term: float | None = None
        rim_depth: float | None = None

        def inputs(self) -> Iterator[tuple[str, float | Colour]]:
            """name of the input and its value, for everything that is set"""
            for f in fields(self):
                x: float | Colour | None = getattr(self, f.name)
                if x is not None:
                    yield "SSS" if f.name == "sss" else "".join(part.capitalize() for part in f.name.split("_")), x

    def finish(m: bpy.types.Material, matter: Matter, normal: bool = True) -> bpy.types.Material:
        """put the matter group in front of a toon material and set its numbers; names that belong to the toon group
        (Form, Ambient, Occ, Fuzz, Trans, Pen ..) go there"""
        nt = m.node_tree
        g = bl.find(nt.nodes, "TOON") if nt else None
        if nt is None or g is None:
            return m
        f = bl.find(nt.nodes, "FINISH")
        if not f:
            f = setup(nt.nodes.new("ShaderNodeGroup"), node_tree=finish_group())
            f.name = "FINISH"
            for a in ("Base", "Shade"):
                i = g.inputs[a]
                if src := source(i):
                    _ = nt.links.new(src, f.inputs[a])
                else:
                    put(f.inputs[a], value(i))
                _ = nt.links.new(f.outputs[a], i)
            if normal and matter.crumple and not g.inputs["Normal"].links:
                _ = nt.links.new(f.outputs["Normal"], g.inputs["Normal"])
        for a, v in matter.inputs():
            if q := bl.find(f.inputs, a) or bl.find(g.inputs, a):
                put(q, v)
        if matter.sss and not g.inputs["Kappa"].links:
            at = setup(nt.nodes.new("ShaderNodeAttribute"), attribute_name="kap")
            _ = nt.links.new(at.outputs["Fac"], g.inputs["Kappa"])
        return m

    # how bright her key light is and its colour
    BRIGHT: Final[dict[str, str]] = {"v": '["level"]', "r": '["key_r"]', "g": '["key_g"]', "b": '["key_b"]'}

    def gloss(
        m: bpy.types.Material,
        amount: float = 0.25,
        color: str = _LOOK["GLOSS_COLOR"],
        rough: float = 0.35,
        aniso: float = 0.0,
    ) -> bpy.types.Material:
        """real reflections of the set (lights, windows, sky) laid over the drawing: only adds light"""
        nt = tree(m)
        o = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        g = nt.nodes["TOON"]
        q = bl.find(nt.nodes, "GLOSS")
        if not q:
            q = nt.nodes.new("ShaderNodeBsdfAnisotropic")
            q.name = "GLOSS"
            a = nt.nodes.new("ShaderNodeAddShader")
            if old := source(o.inputs["Surface"]):
                _ = nt.links.new(old, a.inputs[0])
            _ = nt.links.new(q.outputs[0], a.inputs[1])
            _ = nt.links.new(a.outputs[0], o.inputs["Surface"])
            if bent := source(g.inputs["Normal"]):
                _ = nt.links.new(bent, q.inputs["Normal"])
        if not q.inputs["Color"].links:  # follows her own light: in a silhouette nothing shines
            lv = nt.nodes.new("ShaderNodeValue")
            lv.name = "GLOSS_LEVEL"
            drive(lv.outputs[0], "min(1.2,v*max(r,g,b))", BRIGHT)
            vm = nt.nodes.new("ShaderNodeVectorMath")
            _ = setup(vm, operation="SCALE")
            vm.name = "GLOSS_COLOR"
            _ = nt.links.new(lv.outputs[0], vm.inputs["Scale"])
            _ = nt.links.new(vm.outputs[0], q.inputs["Color"])
        put(nt.nodes["GLOSS_COLOR"].inputs[0], [amount * x for x in lin(color)[:3]])
        put(q.inputs["Roughness"], rough)
        put(q.inputs["Anisotropy"], aniso)
        return m

    def silk(
        m: bpy.types.Material,
        wide: str | None = _LOOK["SILK_WIDE"],
        peak: str = _LOOK["SILK_PEAK"],
        broad: float = 0.68,
        narrow: float = 0.70,
        shade: float = 0.45,
        thread: float = 0.35,
        wave: float = 0.055,
        band: float = 0.42,
        keep: Literal["pale", "rich"] | None = None,
        a_wide: tuple[float, float] = (0.42, 0.60),
        a_narrow: tuple[float, float] = (0.17, 0.30),
        flat: float = 1.0,
        edge: tuple[float, float] = (0.30, 0.74),
    ) -> bpy.types.Material:
        """satin: two lobes along the hang of the cloth (Ward): a wide dim one and a narrow bright one that sit on the
        crest of a fold, and right beside them the dark band where the cloth mirrors the horizon. Noise only shifts the
        place of the light, it never frays its edge; fine warp threads comb it a little.
        wide None: the cloth's own colour, only lighter (white cloth). keep 'pale' / 'rich': the light stays off
        embroidery and gold lines. flat: how much of the height of the light counts (.35 brings the band down on upright
        black cloth); edge: softness of the narrow band"""
        nt = tree(m)
        g = nt.nodes["TOON"]
        b = Builder(nt)
        ms, v = b.math, b.vector_math
        ge = b.n("ShaderNodeNewGeometry")
        p = b.sep(b.attr("rest"))
        rest = b.attr("rest")
        _ = key_light()

        def dot(x: Socket, y: Socket | Tint) -> Socket:
            return v("DOT_PRODUCT", x, y, out=1)

        sn = b.n("ShaderNodeVectorMath", operation="ADD")
        sn.name = "SILK_N"
        _ = nt.links.new(ge.outputs["Normal"], sn.inputs[0])
        n = sn.outputs[0]
        vw = ge.outputs["Incoming"]
        way = towards_light(nt)
        h = v("NORMALIZE", v("ADD", v("SCALE", vw, k=2.0), v("MULTIPLY", way, (1.0, 1.0, flat))))
        up = (0.0, 0.0, 1.0)
        ts = v("NORMALIZE", v("ADD", v("SUBTRACT", up, v("SCALE", n, k=dot(n, up))), (0.0007, 0.0003, 0.0)))
        b_ = v("CROSS_PRODUCT", n, ts)
        sw = ms("MULTIPLY", ms("SUBTRACT", b.noise(v("MULTIPLY", rest, (5.0, 5.0, 3.2)), 1.0, 1.0), 0.5), wave * 4.0)
        th_ = ms("ADD", dot(ts, h), sw)
        bh = ms("ADD", dot(b_, h), ms("MULTIPLY", sw, 0.5))
        nh = ms("ADD", 1.0, ms("MAXIMUM", dot(n, h), 0.0))

        def lobe(at: float, ab: float) -> Socket:
            x, y = ms("DIVIDE", th_, at), ms("DIVIDE", bh, ab)
            return ms(
                "EXPONENT", ms("DIVIDE", ms("MULTIPLY", ms("ADD", ms("MULTIPLY", x, x), ms("MULTIPLY", y, y)), -2.0), nh)
            )

        fine = b.noise(
            b.xyz(ms("MULTIPLY", ms("ARCTAN2", p[1], p[0]), 240.0), ms("MULTIPLY", p[2], 15.0)), 1.0, 1.0, dim="2D"
        )
        comb = ms("ADD", 1.0 - thread * 0.5, ms("MULTIPLY", fine, thread))
        wd = ms("MULTIPLY", ms("MULTIPLY", lobe(*a_wide), broad), comb)
        nr = ms("MULTIPLY", ms("MULTIPLY", b.ramp(lobe(*a_narrow), *edge), narrow), comb)
        r_ = v("REFLECT", v("SCALE", vw, k=-1.0), n)
        rz = ms("DIVIDE", b.sep(r_)[2], 0.15)
        hz = ms("SUBTRACT", 1.0, ms("MULTIPLY", ms("EXPONENT", ms("MULTIPLY", ms("MULTIPLY", rz, rz), -1.0)), band))

        def lay(sock: str, k: float) -> None:
            i = g.inputs[sock]
            painted = source(i)
            w_, t_ = ms("MULTIPLY", wd, k), ms("MULTIPLY", nr, k)
            dk = hz
            if keep and painted:
                hs = b.n("ShaderNodeSeparateColor", mode="HSV")
                b.link(painted, hs.inputs[0])
                q = b.ramp(hs.outputs[1], *((0.30, 0.62) if keep == "pale" else (0.66, 0.90)))
                q = ms("SUBTRACT", 1.0, q) if keep == "pale" else q
                w_, t_ = ms("MULTIPLY", w_, q), ms("MULTIPLY", t_, q)
                dk = ms("SUBTRACT", 1.0, ms("MULTIPLY", ms("SUBTRACT", 1.0, hz), q))
            base = b.mix(1.0, painted or bl.vector(i), b.grey(dk), "MULTIPLY")
            x = (
                b.mix(1.0, base, b.grey(ms("ADD", 1.0, ms("ADD", w_, t_))), "MULTIPLY")
                if wide is None
                else b.mix(t_, b.mix(w_, base, lin(wide)), lin(peak))
            )
            _ = nt.links.new(x, i)

        lay("Base", 1.0)
        lay("Shade", shade)
        return m

    def _surfaces() -> dict[str, Matter]:
        """Resolve ordered layers. Only explicitly set fields override an earlier layer."""
        layers: dict[str, dict] = {}
        profiles: dict[str, Matter] = {}
        for name, (parents, changes) in _LOOK["PROFILES"].items():
            row = {}
            for base in parents:
                row.update(layers[base])
            row.update(changes)
            if isinstance(color := row.get("spec_color"), str):
                row["spec_color"] = lin(color)
            layers[name] = row
            profiles[name] = Matter(**row)
        return profiles

    def _match[T](name: str, table: Sequence[tuple[tuple[str, ...], T]]) -> T | None:
        """A specific lining must be allowed to precede its cloth prefix."""
        return next((v for prefixes, v in table if name.startswith(prefixes)), None)

    _profiles = _surfaces()
    WHITE: Final[Matter] = _profiles["WHITE"]
    BLACK: Final[Matter] = _profiles["BLACK"]
    RICH: Final[Matter] = _profiles["RICH"]
    LINEN: Final[Matter] = _profiles["LINEN"]
    MATTER: Final[list[tuple[tuple[str, ...], Matter]]] = [
        (prefixes, _profiles[key]) for prefixes, key in _LOOK["MATTER"]
    ]
    GLOSS: Final[list[tuple[str, float, float, str]]] = _LOOK["GLOSS"]
    _SILK: Final[list[tuple[tuple[str, ...], dict]]] = _LOOK["SILK"]

    def finish_all() -> None:
        """give every material of the costume its matter (called once by Ctx.finish)"""
        n = 0
        for m in list(bpy.data.materials):
            k = _match(m.name, MATTER)
            if k and m.node_tree and bl.find(m.node_tree.nodes, "TOON"):
                _ = finish(m, k)
                n += 1
        for m in list(bpy.data.materials):
            if m.node_tree and bl.find(m.node_tree.nodes, "FINISH") and not m.get("silk"):
                if (options := _match(m.name, _SILK)) is not None:
                    _ = silk(m, **options)
                    m["silk"] = 1
        for a, amount, rough, color in GLOSS:
            if m := bl.find(bpy.data.materials, a):
                _ = gloss(m, amount, color, rough)
        say("MATTER", n, "materials")

    def line_mat(name: str = "LINE", color: str = "line") -> bpy.types.Material:
        m = bl.find(bpy.data.materials, name)
        if m:
            return m
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = tree(m)
        nt.nodes.clear()
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        em = nt.nodes.new("ShaderNodeEmission")
        color = INKMAP.get(color, color)
        put(em.inputs[0], lin(color))
        _ = key_light()
        b = Builder(nt)
        way = towards_light(nt)
        nl = b.vector_math("DOT_PRODUCT", b.n("ShaderNodeNewGeometry").outputs["Normal"], way, out=1)
        c_ = lin(color)
        lit = (*[min(1.0, x * 2.4 + 0.016) for x in c_[:3]], 1.0)
        _ = nt.links.new(b.mix(b.ramp(nl, -0.05, -0.85), c_, lit), em.inputs[0])
        # LINE_LEVEL: ink darkens with her light
        drive(em.inputs[1], "min(1.0,v*(.25+.75*max(r,g,b)))", BRIGHT)
        lp = nt.nodes.new("ShaderNodeLightPath")
        ge = nt.nodes.new("ShaderNodeNewGeometry")
        mu = nt.nodes.new("ShaderNodeMath")
        _ = setup(mu, operation="MULTIPLY")
        mx = nt.nodes.new("ShaderNodeMixShader")
        ad = nt.nodes.new("ShaderNodeMath")
        _ = setup(ad, operation="MAXIMUM")
        _ = nt.links.new(lp.outputs["Is Camera Ray"], ad.inputs[0])
        far = nt.nodes.new("ShaderNodeMath")
        _ = setup(far, operation="GREATER_THAN")
        _ = nt.links.new(lp.outputs["Ray Length"], far.inputs[0])
        put(far.inputs[1], 0.03)
        gr = nt.nodes.new("ShaderNodeMath")
        _ = setup(gr, operation="MULTIPLY")
        _ = nt.links.new(lp.outputs["Is Glossy Ray"], gr.inputs[0])
        _ = nt.links.new(far.outputs[0], gr.inputs[1])
        _ = nt.links.new(gr.outputs[0], ad.inputs[1])
        _ = nt.links.new(ad.outputs[0], mu.inputs[0])
        iv = nt.nodes.new("ShaderNodeMath")
        _ = setup(iv, operation="SUBTRACT")
        put(iv.inputs[0], 1)
        _ = nt.links.new(ge.outputs["Backfacing"], iv.inputs[1])
        _ = nt.links.new(iv.outputs[0], mu.inputs[1])
        _ = nt.links.new(mu.outputs[0], mx.inputs[0])
        _ = nt.links.new(tr.outputs[0], mx.inputs[1])
        _ = nt.links.new(em.outputs[0], mx.inputs[2])
        _ = nt.links.new(mx.outputs[0], o.inputs["Surface"])
        mark(nt)
        return m

    def push_group() -> bpy.types.GeometryNodeTree:
        """geometry nodes: moves only the ink hull (material slot `Line`) away from the camera along the view ray. Its
        place in the picture stays the same, but what lies up to `Distance` behind it no longer gets a line. The part of
        the hull that looks at the camera is never seen and dives 7 mm deeper, so that no splinter of it pokes through a
        fold"""
        if isinstance(old := bl.find(bpy.data.node_groups, "OpusPush"), bpy.types.GeometryNodeTree):
            return old
        g = bl.geometry_group("OpusPush")
        _ = plug(g, "Geometry", "NodeSocketGeometry")
        _ = plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
        _ = setup(plug(g, "Distance", "NodeSocketFloat"), default_value=0.008)
        _ = plug(g, "Line", "NodeSocketInt")
        n = g.nodes.new
        ls = g.links.new
        gi, go = n("NodeGroupInput"), n("NodeGroupOutput")
        ca = n("GeometryNodeInputActiveCamera")
        oi = n("GeometryNodeObjectInfo")
        _ = setup(oi, transform_space="RELATIVE")
        _ = ls(ca.outputs[0], oi.inputs["Object"])
        po = n("GeometryNodeInputPosition")
        sb = n("ShaderNodeVectorMath")
        _ = setup(sb, operation="SUBTRACT")
        _ = ls(po.outputs[0], sb.inputs[0])
        _ = ls(oi.outputs["Location"], sb.inputs[1])
        no = n("ShaderNodeVectorMath")
        _ = setup(no, operation="NORMALIZE")
        _ = ls(sb.outputs[0], no.inputs[0])
        mi = n("GeometryNodeInputMaterialIndex")
        eq = n("FunctionNodeCompare")
        _ = setup(eq, data_type="INT")
        _ = setup(eq, operation="EQUAL")
        ii = [q for q in eq.inputs if q.type == "INT"]
        _ = ls(mi.outputs[0], ii[0])
        _ = ls(gi.outputs["Line"], ii[1])
        mu = n("ShaderNodeMath")
        _ = setup(mu, operation="MULTIPLY")
        _ = ls(eq.outputs[0], mu.inputs[0])
        nn = n("GeometryNodeInputNormal")
        fd = n("ShaderNodeVectorMath")
        _ = setup(fd, operation="DOT_PRODUCT")
        _ = ls(nn.outputs[0], fd.inputs[0])
        _ = ls(no.outputs[0], fd.inputs[1])
        ex = n("ShaderNodeMapRange")
        _ = setup(ex, interpolation_type="SMOOTHSTEP")
        _ = ls(fd.outputs["Value"], ex.inputs["Value"])
        put(ex.inputs["From Min"], 0.10)
        put(ex.inputs["From Max"], 0.38)
        put(ex.inputs["To Min"], 0.0)
        put(ex.inputs["To Max"], 0.007)
        ds = n("ShaderNodeMath")
        _ = setup(ds, operation="ADD")
        _ = ls(gi.outputs["Distance"], ds.inputs[0])
        _ = ls(ex.outputs[0], ds.inputs[1])
        _ = ls(ds.outputs[0], mu.inputs[1])
        sc = n("ShaderNodeVectorMath")
        _ = setup(sc, operation="SCALE")
        _ = ls(no.outputs[0], sc.inputs[0])
        _ = ls(mu.outputs[0], sc.inputs["Scale"])
        sp = n("GeometryNodeSetPosition")
        _ = ls(gi.outputs["Geometry"], sp.inputs["Geometry"])
        _ = ls(sc.outputs[0], sp.inputs["Offset"])
        _ = ls(sp.outputs[0], go.inputs[0])
        return g

    # colour of the line, drawn from the colour it borders: darker and richer, never black
    INKMAP: Final[dict[str, str]] = _LOOK["INKMAP"]
    INK: Final[float] = _LOOK["INK"]

    def outline(
        o: bpy.types.Object, width: float = 0.0036, group_name: str | None = None, color: str = "line", push: float = 0.0
    ) -> None:
        """Inverted-hull ink line. width in metres at full-body framing (sheet lines are about .0035-.0045 outside,
        .002-.003 inside);
        every shot rescales all lines at once with set_key(line=...). vertex group (0..1) can taper it. push: metres the
        hull moves back from the camera (fewer lines inside, same contour)."""
        m = line_mat("LINE" if color == "line" else "LINE_" + color, color)
        _ = mesh(o).materials.append(m)
        s = bl.exact(o.modifiers.new("Outline", "SOLIDIFY"), bpy.types.SolidifyModifier)
        _ = setup(
            node=s,
            thickness=width,
            offset=1,
            use_flip_normals=True,
            use_rim=False,
            material_offset=len(mesh(o).materials) - 1,
            use_quality_normals=True,
        )
        if not bl.find(o.vertex_groups, "_shell"):
            _ = o.vertex_groups.new(name="_shell")
        _ = setup(s, shell_vertex_group="_shell")
        d = driver(s, "thickness")
        v = d.variables.new()
        v.name = "v"
        v.targets[0].id = key_light()
        v.targets[0].data_path = '["line"]'
        d.expression = f"{width * INK}*v"
        if group_name:
            _ = setup(s, vertex_group=group_name, thickness_vertex_group=0.15)
        if push:
            g = push_group()
            p = bl.nodes_modifier(o, g, "Push")
            ids = {i.name: i.identifier for i in g.interface.items_tree if isinstance(i, bpy.types.NodeTreeInterfaceSocket)}
            bl.feed(p, ids["Distance"], float(push))
            bl.feed(p, ids["Line"], len(mesh(o).materials) - 1)
