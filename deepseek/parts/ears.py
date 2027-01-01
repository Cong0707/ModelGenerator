"""A swept pair of ear fins.  All shaping takes place in unscaled head millimetres."""


def _sections():
    # Study the open fin on the diagonal through the ear.  s runs out and back;
    # q runs out and forwards. The three tracks are the leading edge, the ends of
    # the dark coverts and the clefts in the pale trailing edge. The tracks do
    # not stay abreast: the long primaries lean towards the tip of the wing.
    #    ridge s,z     covert s,z       hem s,z   q, half-depth,   scallop drops
    return (
        (-22, 1571,   -22, 1566,    -22, 1561,    -3.2,  2.3,   .0,  .0),
        (-19, 1584,   -19, 1564,    -19, 1549,    -4.1,  6.7,   .0,  .0),
        (-13, 1593,   -13, 1563,    -13, 1541,    -5.5, 10.1,   .0,  .0),
        ( -6, 1596,    -6, 1562,     -5, 1538,    -6.8, 12.3,   .5,  .6),
        (  0, 1595,     0, 1559,      2, 1536,    -7.1, 13.0,  1.7, 2.0),
        (  7, 1592,     7, 1556,     12, 1532,    -6.4, 13.2,  1.6, 2.6),
        # The narrow seat opens into five unequal flights. Let the pale tips
        # hang low in the middle; the last one sweeps back up to the point.
        ( 15, 1586,    17, 1550,     24, 1528,    -4.3, 11.4,  2.2, 3.5),
        ( 25, 1576,    29, 1546,     38, 1525,    -1.6,  7.9,  1.3, 2.5),
        ( 36, 1564,    42, 1542,     50, 1523,      .7,  5.8,  1.7, 3.0),
        ( 49, 1552,    55, 1537,     64, 1524,     1.6,  4.1,  1.0, 1.9),
        ( 62, 1542,    67, 1533,     75, 1526,     1.4,  2.8,   .5, 1.1),
        ( 75, 1535,    77, 1531,     81, 1528,      .5,  1.8,   .0,  .0),
        ( 82, 1531.6,  82.6, 1530.1, 83, 1528.8,    .1,  1.1,   .0,  .0),
        ( 84, 1530.6,  84.1, 1529.9, 84.2, 1529.2,  .0,   .5,   .0,  .0),
    )


def _loft(rows, i, t):
    """Shape-preserving interpolation: no hooks beyond the crown or the tip."""
    def slope(a, b):
        return 2 * a * b / (a + b) if a * b > 0 else 0.

    a, b = rows[i:i + 2]
    before = rows[max(i - 1, 0)]
    after = rows[min(i + 2, len(rows) - 1)]
    s = 1 - t
    values = []
    for k in range(8):
        step = b[k] - a[k]
        start = slope(a[k] - before[k], step) if i else step
        end = slope(step, after[k] - b[k]) if i + 2 < len(rows) else step
        values.append(a[k] + t*t*(3 - 2*t)*step + t*s*(s*start - t*end))
    return values


def _profile():
    # Section ordinates and depth, divided at the little turned lip of the
    # mantle. The two skins share the rounded leading edge and the feather tips.
    return (
        (0., 0.), (.012, .20), (.044, .39), (.103, .60), (.20, .79),
        (.34, .94), (.51, 1.), (.69, .975), (.83, .90), (.93, .83),
        (.98, .775), (1., .73), (1.026, .64), (1.08, .595),
        (1.18, .566), (1.36, .537), (1.56, .48), (1.75, .406),
        (1.875, .32), (1.952, .205), (1.99, .095), (2., 0.),
    )


def _rib(rows, i, t, profile):
    a, top, b, seam, c, hem, centre, depth = _loft(rows, i, t)
    barb, feather = rows[i][-2:]
    # Asymmetric lobes. The undercut on a short feather is steeper than on
    # the next long one; the notch and the ridge run up into the same skin.
    arch = 4*t*(1 - t)
    sweep = arch * (1 + (.83 if feather >= 3. else .42)*(t - .5))
    seam -= barb * sweep
    hem -= feather * sweep
    span = (a - _ROOT[0]) / (_TIP[0] - _ROOT[0])
    seat = max(0., min(1., (20 - a) / 22))
    seat = seat * seat * (3 - 2 * seat)
    for v, h in profile:
        if v <= 1.:
            s = a + (b - a) * v
            z = top + (seam - top) * v
            dye = .61 * v
        else:
            w = v - 1.
            s = b + (c - b) * w
            z = seam + (hem - seam) * w
            # Radiating cool wedges in the pale fan, tapering out before the rim.
            fold = min(1., feather / 2.5) * (sweep - .72)
            dye = .61 + .39 * (w + fold * w * (1 - w) * 1.1)
        # The buried ear pocket has a full, soft section. Outside the bow the
        # section flattens towards the fan, then turns forwards at its lower lip.
        along = (top - z) / (top - hem)
        cushion = (4 * along * (1 - along)) ** .5
        thick = depth * (h + seat * (cushion - h))
        flute = min(1., feather / 2.5) * (sweep - .6)
        thick += flute * min(v, 1.) ** 3 * h * 1.56
        curl = (1 - seat) * (1 - span) * (2.2 - 9.2 * along + 12.6 * along * along)
        q = centre + curl + seat * (1.1 - 1.9 * along)
        ink = .88 + .12 * (1 - h) if v < 1. else .69 + .15 * sweep
        yield s, z, q, thick, span, dye, ink


# Poles terminate the diagonal stations and the two UV charts together.
_ROOT = (-23., 1566., -3.2)
_TIP = (84.7, 1529.9, 0.)


def _wing(side):
    """Single watertight shell, with a split UV chart for the two sides."""
    points, faces, slots, loops, ink = [], [], [], [], []
    rows, profile = _sections(), _profile()

    def point(s, z, q, width):
        idx = len(points)
        x = 85. + s + q
        # 收在鬓发与结芯之间。映射的导数始终为正，翼根皮面不压扁或翻到对面。
        if x < 110.:
            u = (x - 55.) / 55.
            x = 87.45 + 3.3*u + 5.05*u*u + 14.2*u*u*u
        # 前、后翼共用斜向站 s。缩根时同时重排纵深，否则羽片根部的斜剖视图会翻折。
        shift = 30.6 * max(0., (49. - s) / 72.)**2
        y = 98. + 2.*s + shift - x
        points.append((side * x * .001, y * .001, z * .001))
        ink.append(width)
        return idx

    def column(i, t):
        front, back = [], []
        for s, z, q, h, u, v, width in _rib(rows, i, t, profile):
            f = point(s, z, q + h, width)
            r = f if not h else point(s, z, q - h, width)
            front.append((f, u, v * .5))
            back.append((r, u, 1 - v * .5))
        return front, back

    def pole(s, z, q, u):
        idx = point(s, z, q, .80)
        return ([(idx, u, .305)] * len(profile), [(idx, u, .695)] * len(profile))

    def bridge(left, right):
        for sign, start, end in ((1, left[0], right[0]), (-1, left[1], right[1])):
            for j, (v, _) in enumerate(profile[:-1]):
                corners = [start[j], start[j + 1], end[j + 1], end[j]]
                if start[j][0] == start[j + 1][0]:
                    corners.pop(0)
                if end[j][0] == end[j + 1][0]:
                    corners.pop()
                if sign != side:
                    # Mirror the winding, retaining the same quad diagonal.
                    corners[1:] = corners[:0:-1]
                faces.append(tuple(k for k, _, _ in corners))
                slots.append(int(v >= 1.))
                # Exchange the charts instead of mirroring the UV tangent frame.
                loops.extend((u, 1 - w if side > 0 else w) for _, u, w in corners)

    previous = pole(*_ROOT, 0.)
    for i in range(len(rows) - 1):
        # The clefts need more turns than the pocket hidden under the temples.
        steps = (0., .11, .27, .46, .64, .8, .92) if rows[i][-1] else (0., .5)
        for t in steps:
            rib = column(i, t)
            bridge(previous, rib)
            previous = rib
    tip = column(len(rows) - 2, 1.)
    bridge(previous, tip)
    bridge(tip, pole(*_TIP, 1.))
    return points, faces, slots, loops, ink


def _reflection(b, u, v, start, end, origin, slope, height):
    """A skewed, split catch of sky along the crown, in the swept UV frame."""
    m = b.math
    t = b.ramp(u, start, end, kind="LINEAR")
    travel = m("ADD", origin, m("MULTIPLY", slope, t))
    envelope = m("MULTIPLY", b.ramp(t, 0., .39), b.ramp(t, .40, 1., 1., 0.))
    edge = m("SUBTRACT", m("MULTIPLY", height, envelope), m("ABSOLUTE", m("SUBTRACT", v, travel)))
    return b.ramp(edge, 0., .011)


def _pigment(toon, bl, mat, pale):
    nt = bl.tree(mat)
    g = nt.nodes["TOON"].inputs
    if bl.source(g["Base"]) is not None:
        return
    b = toon.Builder(nt)
    u, y, _ = b.sep(b.uv())
    m = b.math
    # Both faces see the same leading-edge pigment. It continues around the
    # actual edge, not on a second, offset surface that can detach or flicker.
    v = m("MULTIPLY", 2., m("MINIMUM", y, m("SUBTRACT", 1., y)))
    if pale:
        # A thin violet occlusion line is cut into the join, not around each barb.
        v = b.ramp(v, .61, 1., kind="LINEAR")
        base = ((0., "4E5274"), (.044, "AAADC8"), (.21, "C8CCE1"),
                (.57, "DFE2F3"), (.87, "F0F1FB"), (1., "F7F6FF"))
        shade = ((0., "383D62"), (.044, "868BAF"), (.225, "A6ABCA"),
                 (.63, "C9CDE6"), (1., "E4E6F7"))
        b.link(toon.color_ramp(nt, v, base), g["Base"])
        b.link(toon.color_ramp(nt, v, shade), g["Shade"])
        return

    base = ((0., "7F9DE0"), (.034, "647BC2"), (.084, "404975"),
            (.26, "49507D"), (.50, "414771"), (.59, "454977"), (.61, "242A4B"))
    shade = ((0., "586CAD"), (.045, "404B79"), (.13, "31375D"),
             (.45, "363B60"), (.59, "353A5C"), (.61, "1F2240"))
    glint = _reflection(b, u, v, .39, .74, .039, .077, .047)
    chip = _reflection(b, u, v, .424, .55, .116, .056, .018)
    tip = _reflection(b, u, v, .72, .982, .03, .087, .045)
    flare = m("MAXIMUM", glint, chip)
    cobalt = b.mix(flare, toon.color_ramp(nt, v, base), toon.lin("6C8ACB"))
    b.link(b.mix(tip, cobalt, toon.lin("809ADA")), g["Base"])
    b.link(b.mix(m("MAXIMUM", flare, tip), toon.color_ramp(nt, v, shade), toon.lin("536BAD")), g["Shade"])


def build(ctx):
    """Attach the indigo mantle and milk-blue fan to the head as one shell per ear."""
    from common import bl, toon

    mantle = toon.toon("tide_fin_indigo", "434A71", "2B3050", threshold=.08, cast=.76,
                       spec=.16, spec_col="88A7DF", spec_size=.977, rim=.65,
                       tones=toon.Tones(half=(.25, .62), deep=(.36, (.66, .67, .82)), hug=.18))
    fan = toon.toon("tide_fin_porcelain", "E5EBFA", "B7BDD4", threshold=.03, cast=.67,
                    rim=.44, tones=toon.Tones(half=(.24, .70), deep=(.2, (.78, .78, .92)), hug=.23))
    _pigment(toon, bl, mantle, False)
    _pigment(toon, bl, fan, True)
    for side, suffix in ((1, "L"), (-1, "R")):
        points, faces, slots, loops, ink = _wing(side)
        ctx.mesh("tide_fin_wing." + suffix, points, faces, [mantle, fan], weights="head",
                 uv=loops, mat_idx=slots, outline=.00175, line="171A34", thick_w=ink,
                 normals="keep", smooth=True, fine=1, crease=0.)
