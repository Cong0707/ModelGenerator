from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """V8 garment inks. Run fit before paint_v6.install, finish immediately after.

    Only the listed cut pieces receive the look. The collar, gathers and trains
    share several V6 dyes with them, so split those slots *after* the painter
    has done its remap. No object, UV, normal, rig or global group edits.
    """

    from collections import Counter
    from math import tau

    from common import toon


    # Light and shade in sRGB, strength of ink over the woven design, finish.
    # The pigments are mixed in *linear* space. They are not display targets:
    # the original day/night maps, key level and separate gold relief still apply.
    _INK = {
        "gm_top_midnight":       ("#2C2142", "#28203E", .64, "indigo"),
        "gm_top_ink":            ("#42375E", "#302748", .48, "indigo"),
        "gm_top_ivory":          ("#FFF8F6", "#E6D5E1", .50, "pearl"),
        "gm_top_orchid":         ("#C485F6", "#9A62C7", .55, "satin"),
        "gm_top_sky":            ("#A4B7FE", "#838BD7", .35, "satin"),
        "gm_sleeve_midnight":    ("#493F75", "#362A54", .52, "indigo"),
        "gm_sleeve_ink":         ("#443664", "#382E59", .48, "indigo"),
        "gm_sleeve_iris":        ("#BB86E5", "#9265C6", .45, "satin"),
        "gm_sleeve_lilac":       ("#E4D0F0", "#BC9FD3", .53, "lining"),
        "gm_sleeve_ivory":       ("#FFF8F6", "#E8D8E5", .59, "pearl"),
        "gm_sleeve_periwinkle":  ("#B8D8FC", "#9598DC", .42, "satin"),
        "GemSk_Midnight":        ("#4B4072", "#302445", .56, "indigo"),
        "GemSk_Binding":         ("#433562", "#382D55", .47, "indigo"),
        "GemSk_Periwinkle":      ("#8EAAFF", "#767CCA", .36, "satin"),
        "GemSk_MoonMilk":        ("#FFF1F3", "#DDCADF", .56, "pearl"),
        "GemSk_Wisteria":        ("#FFF2F1", "#E6D3E4", .56, "pearl"),
        "GemSk_Underfold":       ("#EAD7E3", "#CEB9D5", .68, "lining"),
        "gem_thigh_band":        ("#4B4278", "#3A315B", 1.0, "indigo"),
        "gem_shoe_sock":         ("#FFF5F1", "#FEFBF8", .81, "knit"),
        "gem_shoe_sock_trim":    ("#FFF4EF", "#FFFAF7", .73, "rib"),
        "gem_shoe_lining":       ("#EAD9F0", "#D8C0DE", .60, "lining"),
        "gem_shoe_upper":        ("#534783", "#423569", .67, "leather"),
        "gem_shoe_bow":          ("#453C7C", "#302750", .83, "indigo"),
        "gem_shoe_strap":        ("#B08BEE", "#8864D7", .59, "satin"),
        "gem_shoe_platform":     ("#A9B5F3", "#9998DD", .79, "opal"),
        "gem_shoe_platform_pink": ("#F7C9EF", "#DEB0DF", .54, "satin"),
    }

    _CUTS = {
        "gm_top_halter", "gm_top_lozenge", "gm_top_sash", "gm_top_bias_L", "gm_top_bias_R",
        "gm_bell_cloth.L", "gm_bell_cloth.R", "gm_wrist.L", "gm_wrist.R",
        "sk_front_eclipse", "sk_back_eclipse", "sk_V_band",
        "sk_flounce_petal", "sk_flounce_organza", "sk_flounce_lace", "gem_thigh_ring_R",
        *(stem + side for side in ("L", "R") for stem in (
            "gem_legwarmer_", "gem_platform_lower_", "gem_shoe_vamp_", "gem_shoe_strap_",
        )),
    }


    def _pieces(objects):
        for ob in objects:
            if ob.type == "MESH" and (ob.name in _CUTS or ob.name.startswith("gem_shoe_bow_")):
                yield ob


    def fit(ctx, objects):
        # Shoulder / skirt and jewellery clearances take priority. The knit already
        # has four slanting rolls; reveal those with their own normals, not new cuts.
        return {"panels": sorted(o.name for o in _pieces(objects)), "moved_vertices": 0}


    def _painted(nt, mat, key):
        filename = str(mat.get(key, "")).replace("\\", "/").split("/")[-1]
        if filename:
            for n in nt.nodes:
                if n.type == "TEX_IMAGE" and n.image and n.image.filepath.replace("\\", "/").endswith(filename):
                    return n
        return None


    def _opal(b):
        # Four broad, seam-free colour changes around the whole platform instead
        # of a second high-frequency specular ripple on top of V6 iridescence.
        u = b.sep(b.uv())[0]
        wave = b.math("COSINE", b.math("MULTIPLY_ADD", u, 4 * tau, .39))
        return toon.color_ramp(b.nt, b.math("MULTIPLY_ADD", wave, .5, .5), [
            (0., "#8974D9"), (.30, "#A697E9"), (.59, "#8B9FEE"),
            (.82, "#9ABEF7"), (1., "#C3DEFA"),
        ])


    def _tone(mat, name):
        lit, shade, amount, finish = _INK[name]
        nt = mat.node_tree
        group = nt.nodes["TOON"]
        b = toon.Builder(nt)
        # Also works on a reopened validation scene where costume_fx ran already.
        target = nt.nodes.get("RELIEF") or group
        light = _painted(nt, mat, "pv6_lit")
        dark = _painted(nt, mat, "pv6_shd")
        if mat.get("pv6_style") and (light is None or dark is None):
            raise ValueError(f"drape_v8: missing V6 paint inputs on {name}")
        white = finish in {"pearl", "knit", "rib"}
        # The high yoke shares the halter shell. Fade back to its untouched
        # look below the neck fitting, in rest space even after the rig binds.
        yoke = name in {"gm_top_midnight", "gm_top_ink", "gm_top_ivory"}
        gate = b.ramp(b.sep(b.attr("rest"))[2], 1.365, 1.320) if yoke else None
        mask = light.outputs["Alpha"] if light and mat.get("rl_metal") else None
        if gate is not None:
            mask = gate if mask is None else b.math("MULTIPLY", mask, gate)
        opal = _opal(b) if finish == "opal" else None
        fold = None
        if finish == "knit":
            # Shade only the rolled-under planes, including the ones on the
            # unlit back. Do not feed the tiny thread bump into this cel edge.
            nz = b.sep(b.n("ShaderNodeNewGeometry").outputs["Normal"])[2]
            fold = b.ramp(nz, -.08, -.245, 0., .82)
        for channel, image, ink in (("Base", light, lit), ("Shade", dark, shade)):
            socket = target.inputs[channel]
            before = socket.links[0].from_socket if socket.is_linked else tuple(socket.default_value)
            color = before
            if image is not None:
                # Keep a trace of the Ward lobe, not the wide moving white streak.
                color = b.mix(.10 if white else .075, image.outputs["Color"], before)
            pigment = toon.lin(ink)
            if opal is not None:
                pigment = b.mix(.12 if channel == "Base" else .32, opal, pigment)
            color = b.mix(amount, color, pigment)
            if fold is not None:
                color = b.mix(fold, color, toon.lin("#D8C7DA" if channel == "Base" else "#D4C2D7"))
            if mask is not None:
                color = b.mix(mask, before, color)
            color.node.label = "V8 • " + finish + " / " + channel
            b.link(color, socket)

        # Only instance inputs; never edit the shared OpusToon definition.
        spec, size = {"leather": (.14, .988), "opal": (.035, .983),
                      "satin": (.035, .969)}.get(finish, (.009 if white else .015, .974))
        settings = {
            "Spec": spec, "SpecSize": size, "RimScale": .27,
            "HalfWidth": .145, "HalfMix": .41, "HalfSoft": .022, "Soft": .014,
            "DeepScale": .11 if white else .27, "Contact": .43 if white else .48,
            "CastScale": .78 if white else .86,
        }
        for key, value in settings.items():
            sock = group.inputs[key]
            if not sock.is_linked:
                if gate is None:
                    sock.default_value = value
                else:
                    b.link(b.math("MULTIPLY_ADD", gate, value - sock.default_value, sock.default_value), sock)
        if mat.get("relief") and not yoke:
            # Retain the height and packed metal maps; damp just the fibre noise.
            mat["rl_gain"] = .25 if white else .34
            mat["rl_into"] = .06 if white else .10
            # _picture compares its normalised image path to rl_base verbatim.
            # Restore the packed metal mask on these three embroidered ribbons
            # without changing the global hook or any protected material.
            if name in {"gm_top_orchid", "gm_sleeve_iris", "gem_shoe_strap"} and mat.get("rl_base"):
                mat["rl_base"] = mat["rl_base"].replace("\\", "/")
            if (relief := nt.nodes.get("RELIEF")) is not None:
                relief.inputs["Gain"].default_value = mat["rl_gain"]
            if (bump := nt.nodes.get("BUMP")) is not None:
                bump.inputs["Into"].default_value = mat["rl_into"]
        if (gloss := nt.nodes.get("GLOSS_COLOR")) is not None:
            strength = .10 if finish == "leather" else .045
            rgb = gloss.inputs[0]
            rgb.default_value = tuple(k * strength for k in rgb.default_value)
        mat["v8_drape"] = name


    def finish(ctx, objects):
        """Local slot overrides after V6 installs dye pairs, before Ctx.finish."""
        objects = tuple(objects)
        pieces = {ob.name for ob in _pieces(objects)}
        # V6 gives each sleeve mesh the full palette, including colours used by
        # no polygon. Ignore those dormant references when deciding whether a
        # dye is shared; otherwise no face would keep the painter’s original ID.
        dormant = Counter()
        slots = {}
        for ob in objects:
            if ob.type != "MESH":
                continue
            used = None
            for i, slot in enumerate(ob.material_slots):
                mat = slot.material
                if not mat or mat.name not in _INK or mat.get("v8_drape"):
                    continue
                if used is None:
                    used = {p.material_index for p in ob.data.polygons}
                if i not in used:
                    dormant[mat] += 1
                elif ob.name in pieces:
                    if slot.link == "DATA" and ob.data.users != 1:
                        raise ValueError(f"drape_v8: shared mesh data: {ob.name}")
                    slots.setdefault(mat, []).append(slot)
        copies = {}
        for src, users in slots.items():
            mat = src
            if src.users > len(users) + dormant[src]:
                mat = src.copy()
                mat.name = src.name + ".V8"
                copies[src.name] = mat.name
                for slot in users:
                    slot.material = mat
            _tone(mat, src.name)
        return {"dyes": sorted(m.name for m in slots), "isolated": copies,
                "slots": sum(map(len, slots.values()))}
