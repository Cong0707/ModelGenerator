from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Diffuse lavender bounce on the rear coat, using local rest-space dye, not view direction."""

    import numpy as np
    from common import hairlook


    def _smooth(a, b, x):
        u = np.clip((x-a)/(b-a), 0., 1.)
        return u*u*(3.-2.*u)


    def _pigment(m, waves):
        source = m.copy()
        graph = hairlook.Net(source.node_tree)
        slots = source.node_tree.nodes["TOON"].inputs
        if waves:
            # Use the already-bound attributes on the painted long locks.
            amount, rose, cool = graph.sep(graph.attr("v8_wave", "Vector"))
            length, seed, remaining = graph.sep(graph.attr("ha", "Vector"))
            bloom = .86 + .08*seed
            rose = graph.max(rose, .78*graph.step(remaining, .40, .08))
            cool = cool*.62
        else:
            bloom, rose, cool = graph.sep(graph.attr("v8_sky", "Vector"))
        def read(socket):
            return hairlook.Val(graph, socket.links[0].from_socket) if socket.is_linked else socket.default_value
        for key, blue, pearl, pink, mix in (
            ("Base", "#9391EB", "#B0CCFE", "#F1A0FF", .48),
            ("Shade", "#969BFA", "#B0CEFF", "#F39DFF", .63),
            ("SpecColor", "#B1C0FF", "#C6E1FF", "#F9C7FF", .22),
            ("SpecShade", "#98ACF6", "#BEDAFF", "#E0A3FA", .47),
        ):
            socket = slots[key]
            tint = graph.mix(cool, graph.mix(rose, blue, pink), pearl)
            graph.put(socket, graph.mix(mix*bloom, read(socket), tint))
        for key, damp in (("CastScale", .48), ("DeepScale", .43)):
            socket = slots[key]
            graph.put(socket, read(socket) * (1. - damp*bloom))
        return source


    def fit(ctx, objects):
        copies = {}; result = {}
        for o in objects:
            if o.type != "MESH" or not (o.name.startswith("gh_waves_") or o.name in ("gh_buns", "gh_crown")):
                continue
            me = o.data
            if me.attributes.get("v8_sky"):
                continue
            p = np.empty((len(me.vertices), 3), np.float32)
            ha = np.empty_like(p)
            me.vertices.foreach_get("co", p.ravel())
            me.attributes["ha"].data.foreach_get("vector", ha.ravel())
            x,y,z = (1000.*p).T
            u,seed,remaining = ha.T
            # A cooler shoulder, small pearl highlights and a late magenta return.
            rose = _smooth(1320.-80.*seed, 890.+120.*seed, z)
            hue = _smooth(920., 1160., z)*_smooth(1590., 1210., z)
            cool = hue*(.13+.24*np.cos(9.*u+8.*seed)**2)
            mass = .91 + .07*np.sin(7.*u - 16.*seed)
            if o.name in ("gh_crown", "gh_buns"):
                mass *= .93*_smooth(-15., 56., y)
            else:
                mass *= .48+.52*_smooth(9., 115., y)
            waves = o.name.startswith("gh_waves_")
            if not waves:
                mix = np.column_stack((mass, rose, cool)).astype(np.float32)
                me.attributes.new("v8_sky", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", mix.ravel())
            for slot in o.material_slots:
                base = slot.material
                if base and base.name.startswith("GEMINI_HAIR_"):
                    if base not in copies: copies[base] = _pigment(base, waves)
                    slot.material = copies[base]
            result[o.name] = len(p)
        return result
