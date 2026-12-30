"""Opt-in surface recipes for the shared toon renderer. No material-name matching."""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import bpy
    from common import bl, toon

    # Recipes control the surface, not the dye. All default RGB channels are equal.
    _MARK = "textiles_finish"
    _WOOL = toon.Matter(thread=.075, pitch=.00085, slub=.035, mottle=.042,
                        fuzz=.017, fuzz_pow=2.4, ambient=.54, form=.24, occ=.16, soft=.026)
    _MATTER = {
        "cotton": toon.Matter(thread=.058, pitch=.00072, slub=.026, mottle=.021,
                              fuzz=.028, ambient=.36, form=.13, occ=.14, soft=.036, trans=.034),
        "navy": _WOOL,  # legacy name for the weave; no implicit hue
        "twill": _WOOL,
        "pinstripe": _WOOL,
        "lace": toon.Matter(thread=.045, pitch=.00065, fuzz=.04, ambient=.42,
                            form=.12, soft=.042, trans=.11, occ=.06),
        "satin": toon.Matter(thread=.028, slub=.012, ambient=.42, form=.16, soft=.022),
        "patent": toon.Matter(grain=.012, form=.30, ambient=.42, soft=.016, occ=.14),
        "gilt": toon.Matter(grain=.044, grain_size=.0012, form=.22, ambient=.32, soft=.045),
        "jewel": toon.Matter(form=.32, ambient=.52, soft=.012, half_soft=.014),
    }

    def _check(kind):
        if kind not in _MATTER:
            raise ValueError(f"Unknown finish {kind!r}; expected one of {tuple(_MATTER)}")

    def _layer(b, group, mask, tint, shadow, mode="MIX"):
        """Keep the existing upstream network, including separate light and shade paintings."""
        for name, strength in (("Base", 1.), ("Shade", shadow)):
            socket = group.inputs[name]
            old = bl.source(socket) or bl.vector(socket)
            weight = mask if strength == 1. else b.math("MULTIPLY", mask, strength)
            b.link(b.mix(weight, old, tint, mode), socket)

    def _cloth(b, group, mat, lace):
        """Rest-space fibres follow deformation. Fade unresolved repeats to their mean coverage."""
        m = b.math
        rn = b.attr("rn")
        has_rest = m("GREATER_THAN", b.vector_math("LENGTH", rn, out=1), .1)
        fallback = b.vector_math("SCALE", b.uv(), k=.30)
        rest = b.between(has_rest, fallback, b.attr("rest"))
        x, y, z = b.sep(rest)
        nx, _, nz = b.sep(b.vector_math("ABSOLUTE", rn))
        # On UV-only surfaces use U,V. On horizontal panels use Y for the second axis.
        across = b.ramp(nx, .54, .84)
        top = m("MAXIMUM", m("SUBTRACT", 1., has_rest), b.ramp(nz, .54, .84))
        pitch = .0055 if lace else .012
        # Production photographs use orthographic span per pixel, independent of distance.
        pixel = m("MAXIMUM", .00001, b.prop("pxk"))
        visible = b.ramp(m("DIVIDE", pitch, pixel), 2.8, 7.)

        def repeat(u, v):
            def thread(t):
                wave = m("PINGPONG", m("MULTIPLY", t, 2. / pitch), 1.)
                return b.ramp(wave, .29 if lace else .19, .04)

            if not lace:
                return thread(u)
            return m("MAXIMUM", thread(m("ADD", u, v)), thread(m("SUBTRACT", u, v)))

        def crossfade(t, a, c):
            return m("MULTIPLY_ADD", t, m("SUBTRACT", c, a), a)

        threads = crossfade(across, repeat(x, z), repeat(y, z))
        if not lace:
            stripes = m("MULTIPLY", visible, threads)
            _layer(b, group, stripes, (.74, .74, .74, 1.), .74, "MULTIPLY")
            return

        mesh = crossfade(top, threads, repeat(x, y))
        mesh = crossfade(visible, .30, mesh)
        geo = b.n("ShaderNodeNewGeometry").outputs
        facing = b.vector_math("DOT_PRODUCT", geo["Normal"], geo["Incoming"], out=1)
        edge = b.ramp(m("ABSOLUTE", facing), .48, .06)
        density = m("MAXIMUM", mesh, edge)
        _layer(b, group, m("SUBTRACT", 1., density), (.88, .88, .88, 1.), .62, "MULTIPLY")
        opacity = m("MULTIPLY_ADD", density, .52, .42)
        output = bl.shown(b.nt)
        if output is None:
            raise ValueError(f"{mat.name} has no active material output")
        surface = output.inputs["Surface"]
        before = bl.fed(surface)
        mix = b.n("ShaderNodeMixShader")
        mix.name = "TEXTILE_NET"
        b.link(opacity, mix.inputs[0])
        b.link(b.n("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
        b.link(before, mix.inputs[2])
        b.link(mix.outputs[0], surface)
        mat.surface_render_method = "DITHERED"

    def _reflection(b, group, kind, reflection):
        """Reflect a softbox in the curved surface, never at a fixed spot on a mesh."""
        m, v = b.math, b.vector_math
        geo = b.n("ShaderNodeNewGeometry").outputs
        ray = v("REFLECT", v("SCALE", geo["Incoming"], k=-1.), geo["Normal"])
        height = b.sep(ray)[2]
        if kind == "gilt":
            # A broad, muted reflection above a darker horizon.
            horizon = b.ramp(m("ABSOLUTE", m("ADD", height, .12)), .35, .02)
            _layer(b, group, horizon, (.76, .76, .76, 1.), .72, "MULTIPLY")
            _layer(b, group, b.ramp(height, .08, .88, 0., .26), toon.lin(reflection or "E6E6E6"), .42)
            return
        alignment = v("DOT_PRODUCT", ray, toon.towards_light(b.nt), out=1)
        if kind == "patent":
            # A broad dim shoulder surrounds a short ribbon of reflected light.
            shoulder = b.ramp(height, .16, .78, 0., .046)
            ribbon = b.ramp(m("ABSOLUTE", m("SUBTRACT", height, .49)), .12, .025)
            ribbon = m("MULTIPLY", ribbon, b.ramp(alignment, .30, .92, 0., .25))
            _layer(b, group, m("ADD", shoulder, ribbon), toon.lin(reflection or "C8C8C8"), .24)
        else:
            # Return light through the actual dye/painting. Screen with itself keeps
            # saturated facets saturated and bounds the result for bright dyes.
            lower = b.ramp(height, -.24, -.83, 0., .40)
            for channel, amount in (("Base", 1.), ("Shade", .34)):
                socket = group.inputs[channel]
                dye = bl.source(socket) or bl.vector(socket)
                b.link(b.mix(m("MULTIPLY", lower, amount), dye, dye, "SCREEN"), socket)
            _layer(b, group, b.ramp(alignment, .924, .989, 0., .70), toon.lin(reflection or "F8F8F8"), .22)

    def finish(mat, kind, *, reflection=None):
        """Finish an existing toon instance once. Optional reflection: sRGB hex or palette name.

        On subsequent calls the first finish wins. Existing paintings and lights are retained.
        """
        _check(kind)
        previous = mat.get(_MARK)
        if previous == kind:
            return mat
        if previous is not None:
            raise ValueError(f"{mat.name} already has finish {previous!r}")
        nt = mat.node_tree
        if nt is None or (group := bl.find(nt.nodes, "TOON")) is None:
            raise ValueError(f"{mat.name} needs a toon material")
        if reflection is not None and _MATTER[kind].fuzz:
            bl.put(group.inputs["FuzzColor"], toon.lin(reflection))
        toon.finish(mat, _MATTER[kind])
        b = toon.Builder(nt)
        if kind in ("pinstripe", "lace"):
            _cloth(b, group, mat, kind == "lace")
        elif kind == "satin":
            if not mat.get("silk") and not bl.find(nt.nodes, "SILK_N"):
                # Both arguments are explicit: the engine defaults may be dyed.
                toon.silk(mat, wide=reflection or "B6B6B6", peak=reflection or "F4F4F4",
                          broad=.115, narrow=.21,
                          shade=.28, thread=.15, wave=.052, band=.14, flat=.48, edge=(.28, .82))
            mat["silk"] = 1
        elif kind in ("patent", "gilt", "jewel"):
            _reflection(b, group, kind, reflection)
        mat[_MARK] = kind
        return mat

    def material(name, kind, base=None, shade=None, *, image=None, shade_image=None, reflection=None, **overrides):
        """Create or reuse a named toon material. Base defaults to neutral grey.

        Reflection is an optional sRGB hex or palette name. Additional toon.toon
        keywords override the neutral recipe, including mult, spec_col and tones.
        """
        _check(kind)
        old = bl.find(bpy.data.materials, name)
        if old is not None:
            if old.get(_MARK) != kind:
                raise ValueError(f"Material name {name!r} is already in use; use finish for existing toon materials")
            return old
        if shade_image and not image:
            raise ValueError("shade_image requires image")
        # Resolve a palette key before passing it on: implicit <key>_s swatches
        # could add a second dye even when the caller only supplied a base.
        base = base if base is not None else "B0B0B0"
        base = "#" + toon.PAL.get(base, base).lstrip("#")
        deep = (1., (.68, .68, .68))
        cloth = toon.Tones(half=toon.CLOTH.half, contact=toon.CLOTH.contact, hug=toon.CLOTH.hug, deep=deep)
        options = dict(tones=cloth, rim=.46, threshold=.10, mult=(.56, .56, .56),
                       spec_col=reflection or "F4F4F4")
        if kind in ("patent", "gilt", "jewel"):
            options.update(tones=toon.Tones(deep=deep), threshold=.04, rim=.56)
        if kind == "patent":
            options.update(spec=.10, spec_size=.989, spec_col=reflection or "D0D0D0")
        if kind == "lace":
            options.update(cast=.48, rim=.32)
        options.update(overrides)
        mat = toon.toon(name, base, shade, image=image, shade_image=shade_image, **options)
        sockets = bl.tree(mat).nodes["TOON"].inputs
        bl.put(sockets["TransColor"], (1., 1., 1., 1.))
        if not getattr(options["tones"], "term", None):
            bl.put(sockets["TermColor"], (1., 1., 1., 1.))
        return finish(mat, kind, reflection=reflection)
