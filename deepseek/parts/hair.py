"""DeepSeek 发型的发源、悬挂及色层。着色依赖每一把发束真正的弧长、宽度和主切向。"""
from __future__ import annotations


def _toward_camera(points):
    import numpy as np
    return np.zeros_like(points) + (0., -1., 0.)


def guides(ctx):
    from common import groom, hairlock
    builder = hairlock.Build(ctx)
    front = groom.Suspension("wisps", hairlock.Swing(.128,.071,.46,.61,.007),
                             (1.490,1.552), 1.552, "first_below", .048)
    train = groom.Suspension("undercurrent", hairlock.Swing(.081,.060,.51,.80,.014),
                             (1.450,1.536), 1.536, "first_below", .059)
    style = hairlock.Style(facing=_toward_camera, bend=.117, under=.25, tw_tip=.19)
    return groom.GuideSet(builder, style, "both", .32, 80, units_per_m=1000., smooth_width=True,
                          suspension=lambda name: front if name.startswith("side") else train)


# 浸染起止弧长比例、作用至末梢的长度（米）、饱和度、亮面与阴面。
_WASH = {
    "midnight": (.50, .94, .21, .18, "#6C8CC0", "#455884"),
    "deep":     (.61, .97, .19, .22, "#5C78A8", "#414C7E"),
    "tide":     (.31, .83, .40, .84, "#8DBBDF", "#7199C5"),
    "surf":     (.16, .76, .39, .91, "#98CDE8", "#7AA5CC"),
    "temple":   (.49, .94, .10, .53, "#82A9D4", "#50689C"),
    "glacier":  (.16, .72, .21, .89, "#9ED9EF", "#6F9BCE"),
    "veil":     (.62, .96, .06, .25, "#909FCD", "#6977A2"),
}


def _glaze(kind):
    """染色和反射分开：颜色沿束长晕开，亮处仅在转面的一小条脊线上加强。"""
    from common import hairlook, bl
    low, high, reach, strength, lit, shade = _WASH[kind]
    m = hairlook.material("R2_WASH_" + kind, threshold=.144, cast=.63, rim=.79, anisotropic=True)
    tree = m.node_tree
    net = hairlook.Net(tree)
    ports = tree.nodes["TOON"].inputs

    def source(name):
        return hairlook.Val(net, ports[name].links[0].from_socket)

    length, seed, end = net.sep(net.attr("ha", "Vector"))
    lateral, run, _ = net.sep(net.uv("HL"))
    # HL 沿截面绕行一周：外侧 0→1，背侧 1→2。翻面后颜色仍在同一根上。
    face = net.step(lateral, 1.025, .975)
    across = 1. - net.abs(lateral - 1.)
    wave = source("Wave")
    crest = .29 + .32*seed + (run - .5)*(.39 - .62*seed) + .064*(wave - .5)
    distance = net.abs(across - crest)
    belly = net.step(distance, .53, .095)
    ridge = net.step(distance, .17, .025) * net.step(end, .001, .017)
    sweep = net.step(length, low + .085*(seed - .5), high + .045*(seed - .5))
    terminal = net.step(end, reach*(.88 + .24*seed), .012)
    # 长卷有钴蓝的中段和水蓝的末段；不对整片先滤色再提亮。
    wave_lock = kind in ("tide", "surf", "glacier")
    open_side = (.85 + .15*face) * (.74 + .26*belly)
    ice = sweep * strength * (.26 + .74*terminal) * open_side
    if kind in ("midnight", "veil", "temple"):
        # Broken curved ribbon across the crown, pinned to the draft, not a camera UV.
        mx, my, mz = net.sep(net.attr("rest", "Vector"))
        plane = net.step(my, .012, -.047) * net.step(net.abs(mx), .087, .033)
        arc = 1.637 - 1.55*mx*mx + .008*(seed-.5) + .006*(wave-.5)
        stripe = net.step(net.abs(mz-arc), .0093, .0036)
        shard = net.step(net.abs(across-.45+.072*wave), .51, .22)
        gleam = plane * stripe * shard * (.26+.74*belly)
    if wave_lock:
        current = net.step(length, low*.63, high) * (.38 + .62*belly)
        current = current * (.28 if kind == "tide" else .42)
    for key, colour in (("Base", lit), ("Shade", shade)):
        pigment = source(key)
        if wave_lock:
            pigment = net.mix(current, pigment, "#637FBA" if key == "Base" else "#405789")
        elif kind == "deep":
            pigment = net.mix(.19, pigment, "#283365" if key == "Base" else "#222850")
        dye = net.mix(ice, pigment, colour)
        if kind in ("midnight", "veil", "temple"):
            dye = net.mix(.56*gleam, dye, "#93BBE6" if key == "Base" else "#7391CA")
        # 沿发流的小面积水光保留原画笔的疏密，不把整段回弯染成色块。
        if wave_lock or kind == "temple":
            glaze = ridge * (.36 + .64*wave) * ice
            dye = net.mix(.33*glaze, dye, "#BCE0F7" if key == "Base" else "#84A6D2")
        net.put(ports[key], dye)

    # 保留共享材质的受光方向、牙形断笔和各向异性。打散横贯发冠的亮环，
    # 减轻背发的第二反射瓣，让暗面留在翻折的芯部。透眉仍由原生窗口控制。
    if kind in ("veil", "midnight", "temple"):
        net.put(ports["Ring"], source("Ring") * (.27 + .73*belly))
        tip = {"veil": .56, "midnight": .21, "temple": .42}[kind]
        net.put(ports["Tip"], source("Tip") * tip)
    peak = {"deep": .26, "midnight": .44, "veil": .68, "temple": .49, "glacier": .53}.get(kind, .40)
    bl.put(ports["Spec"], peak)
    net.put(ports["Spec2"], peak * (.09 + .25*ridge))
    net.put(ports["SpecColor"], net.mix(ice, "#759AD0", "#ACD5EF"))
    net.put(ports["SpecShade"], net.mix(ice, "#52679A", "#7398C6"))
    m["pool_length_mm"] = 1000. * reach
    return m


def _palette(bag):
    for prefix, grade in (("cheek_ice", "glacier"), ("cheek_soft", "temple"),
                          ("sea_inner", "deep"), ("sea_ice", "surf"), ("sea_glaze", "surf"),
                          ("sea_", "tide"), ("bangs", "veil"), ("shell_under", "deep")):
        if bag.startswith(prefix):
            return grade
    return "midnight"


def _width(name):
    if name.startswith(("spray", "shell_under")):
        return .0004
    if name.startswith(("sea_fine", "sea_glaze", "bangs_lace")):
        return .00046
    if name.startswith("sea"):
        return .00078
    if name.startswith(("cheek", "fountain")):
        return .00063
    return .00051


def _temple_sweep(builder):
    """Comb the free cheek and temple panels back as one fan above the cheekbone."""
    import numpy as np
    from common.catmull import smoothstep as ease

    # Leave centre bangs and nape anchors fixed. A shared transition keeps the
    # underlap beneath the leading wing from closing the eye again in profile.
    for name in ("shell_sides", "cheek_soft", "bangs_lobes"):
        for points in builder.bags[name].points:
            x, y, z = points.T
            ax = np.abs(x)
            side = ease(.048, .066, ax) * ease(-.009, -.050, y)
            sweep = .0158 * side * ease(1.527, 1.564, z) * ease(1.623, 1.583, z)
            y += sweep
            x += np.sign(x) * .27 * sweep * ease(.092, .060, ax)


def build(ctx):
    from common import hairlook, hairlock
    from . import crown, falls, tendrils
    g = guides(ctx)
    crown.compose(g, ctx)
    falls.compose(g)
    tendrils.compose(g)
    b = g.builder
    _temple_sweep(b)
    b.renorm()
    pigments = {}
    hairlook.ink(hairlock.INK)
    for name, group in b.bags.items():
        if not group.points:
            continue
        grade = _palette(name)
        if grade not in pigments:
            pigments[grade] = _glaze(grade)
        group.flush(ctx, "tide_" + name, pigments[grade], _width(name))
        ob = ctx.objs[-1]
        ob["guide_count"] = len(group.points)
        ob["paint_zone"] = grade
        ob["strand_family"] = name
        print("COMBED", name, len(group.points), group.size, grade, flush=True)
