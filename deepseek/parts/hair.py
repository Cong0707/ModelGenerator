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


# 浸染的长轴起讫、触及端部的最大弧长，及亮暗两块底色。
_WASH = {
    "midnight": (.52,.93,.22,.14,"#7793C4","#4C608F"),
    "deep": (.62,.98,.21,.17,"#657EAD","#445380"),
    "tide": (.40,.85,.28,.72,"#83B3D6","#6386B4"),
    "surf": (.18,.81,.27,.84,"#9DD6EE","#749FD1"),
    "temple": (.54,.94,.092,.42,"#7CA2D0","#566B9B"),
    "glacier": (.205,.81,.192,.78,"#9DDBEB","#729DD1"),
    "veil": (.67,.977,.056,.24,"#A7AFD8","#737EA8"),
}


def _glaze(kind):
    """保留两张发流笔触的明暗起伏，再按同一根发束的首尾行程压染。"""
    from common import hairlook, bl
    low, high, reach, strength, lit, shade = _WASH[kind]
    m = hairlook.material("R2_WASH_" + kind, threshold=.144, cast=.63, rim=.79, anisotropic=True)
    tree = m.node_tree
    net = hairlook.Net(tree)
    ports = tree.nodes["TOON"].inputs
    length, seed, end = net.sep(net.attr("ha", "Vector"))
    lateral, _, _ = net.sep(net.uv("HL"))
    facing = net.step(lateral, 1.05, .95)
    centre = net.step(net.abs(lateral-.49), .55, .24)
    ramp = net.step(length, low+.072*seed, high+.036*(seed-.5))
    terminal = net.step(end, reach*(.88+.24*seed), .008)
    ice = ramp * terminal * strength * (.67+.33*facing) * (.74+.26*centre)
    if kind in ("surf","tide"):
        ice = net.sat(ice * (1.08 + .46*(1.-facing)) + .144*ramp)
    for key, colour in (("Base",lit), ("Shade",shade)):
        feed = ports[key]
        pigment = hairlook.Val(net, feed.links[0].from_socket)
        # 谷底、倒面继续透出深色；边缘不能像彩色灯管。
        if kind in ("midnight", "tide", "surf", "deep"):
            tint = "#718AC4" if key == "Base" else "#5F72A6"
            pigment = net.mix(.23 if kind == "midnight" else .28, pigment, tint)
        milky = net.mix(.66, pigment, colour, "SCREEN")
        sea = net.mix(.48, milky, colour)
        if kind == "deep":
            pigment = net.mix(.33, pigment, "#6C78A4", "MULTIPLY")
        dye = net.mix(ice, pigment, sea)
        if kind in ("surf", "tide"):
            soft = net.step(length, .20, .81) * (.35 + .65*centre)
            # 背光侧的底色由实物切向和布面位置变化，保持大卷内缘可读。
            dye = net.mix(.20*soft, dye, "#87ACDC" if key == "Base" else "#7486B6", "SCREEN")
        net.put(feed, dye)
    if kind == "midnight":
        tip = ports["Tip"]
        net.put(tip, hairlook.Val(net,tip.links[0].from_socket) * .22)
    peak = {"deep":.40, "temple":.77, "glacier":.85, "veil":.81}.get(kind,.69)
    bl.put(ports["Spec"], peak)
    bl.put(ports["Spec2"], .47*peak)
    net.put(ports["SpecColor"], net.mix(ice, "#7AA3DC", "#B1DAF3"))
    net.put(ports["SpecShade"], net.mix(ice, "#4F6497", "#719CC9"))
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


def build(ctx):
    from common import hairlook, hairlock
    from . import crown, falls, tendrils
    g = guides(ctx)
    crown.compose(g, ctx)
    falls.compose(g)
    tendrils.compose(g)
    b = g.builder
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
