from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini V8 head dye. Keep TOON, its cutouts and the downstream eyebrow probe intact."""

    import numpy as np

    from common import hairlook, toon


    def _pigment(mesh, name, xyz):
        """Author the wash on the rest mesh so it moves with the locks, not the camera."""
        x, y, z = (xyz*1000.).T
        def fade(a, b):
            t = np.clip((z-a)/(b-a), 0., 1.)
            return t*t*(3.-2.*t)

        strength = fade(1370., 1505.)
        rose = fade(1640., 1555.)
        if name.startswith("gh_fringe"):
            rose = fade(1630., 1571.)
        elif name == "gh_curls":
            rose = fade(1624., 1540.)
        elif name == "gh_face_locks":
            rose *= .48
        elif name == "gh_ahoge":
            rose = .12 + .30*np.clip(x/40., 0., 1.)
        elif name in ("gh_buns", "gh_crown"):
            rose *= .24
            strength *= .75
        else:  # deeper mantle, retain the blue shadow behind the jaw and warm the side waves
            strength *= .52
            rose *= .21
        # A restrained broad patch across neighbouring sections, set back from the tips.
        height = 1632. - .0023*x*x + .001*x
        gleam = np.exp(-((z-height)/8.8)**2) * np.clip((28.-y)/50., 0., 1.)
        data = np.column_stack((strength, rose, gleam)).astype(np.float32)
        a = mesh.attributes.get("v8_lavender") or mesh.attributes.new("v8_lavender", "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", data.ravel())
        if name == "gh_curls":
            # A local violet lining on the underside of each cheek return. Keep
            # the forward tip pink and the recess underneath the shorter curl dark.
            ha = np.empty(xyz.shape, np.float32)
            mesh.attributes["ha"].data.foreach_get("vector", ha.ravel())
            index = np.r_[0, np.cumsum(np.diff(ha[:,1]) != 0)] % 5
            lip = np.clip((68.-np.abs(x))/17., 0., 1.)
            recess = (index == 2)*fade(1555.,1539.)*fade(1510.,1526.)
            recess *= np.where(x > 0., fade(1524.,1533.), 1.)
            ink = (recess*lip*.86).astype(np.float32)
            a = mesh.attributes.get("v8_lining") or mesh.attributes.new("v8_lining", "FLOAT", "POINT")
            a.data.foreach_set("value", ink)


    def _tint(source):
        # A private copy per original material, not per lock; no changes to shared node groups.
        mat = source.copy()
        nt = mat.node_tree
        net = hairlook.Net(nt)
        inputs = nt.nodes["TOON"].inputs
        cover, warm, halo = net.sep(net.attr("v8_lavender", "Vector"))

        def read(socket):
            return hairlook.Val(net, socket.links[0].from_socket) if socket.is_linked else socket.default_value

        # Retain the original strokes in the paint, but move the large colour transition
        # out of the old 24 mm tip gate: a fringe only covers 0..0.50 of ha.x.
        for key, top, end in (("Base", "#9997F2", "#FFABFC"), ("Shade", "#6858C2", "#B864CF"),
                              ("SpecColor", "#CFD6FF", "#F6DBFF"), ("SpecShade", "#B4B9FA", "#E0B2F2")):
            socket = inputs[key]
            dye = net.mix(warm, top, end)
            net.put(socket, net.mix(.673*cover, read(socket), dye))

        # Use a tapered, violet edge on each actual ribbon rather than a dark line
        # on every little fibre. HL follows the turn right round the back of a lock.
        u = net.sep(net.uv("HL"))[0]
        across = net.abs(net.abs((u-1.)*2.) - 1.)
        thin = net.attr("wd")
        rim = net.step(across, .80 - .41*thin, .971 - .18*thin)
        arc = net.sep(net.attr("ha", "Vector"))[2]
        ink = rim * (.78 + .083*warm) * net.step(arc, .00015, .0023)
        ink = net.max(ink, net.attr("v8_lining"))
        net.put(inputs["Line"], net.max(read(inputs["Line"]) * (1. - .83*cover), ink*cover))
        for key, hexcol in (("LineColor", "#36205D"), ("LineLit", "#50347D"), ("TipLit", "#EFB0F3"),
                            ("TipShade", "#BF8AD9"), ("TipGlow", "#E4A4EB")):
            inputs[key].default_value = toon.lin(hexcol)
        band = halo * net.step(across, .97, .44) * (1. - net.attr("wd"))
        net.put(inputs["Ring"], read(inputs["Ring"])*(1.-.59*cover) + band*.68*cover)
        for key, reduction in (("Spec", .30), ("Spec2", .64), ("Tip", .81), ("RimScale", .46),
                               ("DeepScale", .32), ("CastScale", .29), ("Glass", .78)):
            socket = inputs[key]
            net.put(socket, read(socket)*(1. - cover*reduction))
        net.put(inputs["Soft"], .005 + .14*cover)
        # Gemini also has an additive anisotropic crest *outside* the TOON group.
        # Attenuate only its strength; leave the output shader and backface rejection alone.
        for node in nt.nodes:
            if node.type == "EMISSION" and any(l.to_node.type == "ADD_SHADER" for l in node.outputs[0].links):
                strength = node.inputs[1]
                net.put(strength, read(strength)*(1. - .86*cover))
                break
        return mat


    def apply(obj, xyz, copies):
        slots = [s for s in obj.material_slots if s.material and s.material.name.startswith("GEMINI_HAIR_")]
        if not slots:
            return
        _pigment(obj.data, obj.name, xyz)
        for slot in slots:
            source = slot.material
            if source not in copies:
                copies[source] = _tint(source)
            slot.material = copies[source]
