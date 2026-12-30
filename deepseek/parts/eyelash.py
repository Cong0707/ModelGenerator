"""Inked fans seated on the moving upper and lower lid ribbons."""


def _seat(face, obj, side, row, lower, index, profile):
    # Read the sewn mesh, not the nominal number of lashes. Verify both skins
    # against the same swept cross-sections used by the blink deformation.
    t, dx, dz, width = row[:4]
    if lower:
        from numpy import interp

        axis = profile[0]
        base = interp(t, axis, face.lid_bounds(axis, 1)[0])
    else:
        _, base, _ = face._tuft_root(index, profile)
        dx, dz, width = dx / 1000., dz / 1000., width / 1000.
    x, z, _, _ = face._tuft_curve(t, dx, dz, width, -1 if lower else 1)
    vertices = obj.data.vertices
    if len(vertices) != 2 * x.size:
        raise ValueError(f"{obj.name}: missing front or back of eyelash")
    for i, (px, pz) in enumerate(zip(x.flat, z.flat, strict=True)):
        front, rear = vertices[i].co, vertices[i + x.size].co
        if front[1] >= rear[1] or any(
            abs(side * v[0] - px) > 1.e-6 or abs(v[2] - base - pz) > 1.e-6
            for v in (front, rear)
        ):
            raise ValueError(f"{obj.name}: swept lash off lid at section {i}")
    return width * 1000.


def install(ctx):
    """After the optical pass; preserve mesh order, UVs, weights and blink targets."""
    from common import face_v8 as face, toon

    objects = {obj.name: obj for obj in ctx.objs}
    profile = face._upper_profile()
    # The existing U coordinate runs from the attachment along the lid out
    # to the free tip. Dark quills, cooler comb and translucent-looking ticks.
    inks = {
        "plume": ((0., "75403F"), (.32, "361E2A"), (.58, "251928"),
                  (.79, "37202D"), (.94, "512936"), (1., "663742")),
        "comb": ((0., "643337"), (.44, "37212F"), (.72, "432836"),
                 (.91, "613742"), (1., "814953")),
        "tick": ((0., "A36159"), (.69, "874940"), (.90, "AC655C"), (1., "CB8479")),
    }
    pens = {}
    for side, suffix in ((1, "L"), (-1, "R")):
        for lower, key in ((False, "upper_tufts_mm"), (True, "lower_tufts")):
            prefix = "lower_lash" if lower else "lash"
            for index, row in enumerate(face._LASH[key]):
                obj = objects[f"head_{prefix}_{index + 1}_{suffix}"]
                width = _seat(face, obj, side, row, lower, index, profile)
                ink = "tick" if lower else "comb" if width < 1. else "plume"
                if ink not in pens:
                    stops = inks[ink]
                    pen = toon.toon("face_v8_fan_" + ink, stops[1][1], rim=0., cast=.08)
                    face._brush(pen, stops)
                    pens[ink] = pen
                obj.data.materials[0] = pens[ink]
