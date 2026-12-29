"""生产规格的公共基准。由少量设计选择生成可独立编辑的分区，每次调用都构造新容器。"""
from __future__ import annotations

from .design import swatch
from .expression_menu import menu


def finishes(config):
    """Expand a precedence-ordered outline recipe; millimetres in, metres out."""
    options = dict(config)
    ink = options.pop("finish", {})
    dense = ("tight", "inner", "mid", "front", "fringe", "wisp", "cap")
    strokes = [("hair_fringe", 3), ("hair_tight", 2.5), *ink.get("hair_strokes", ())]
    strokes.extend((("hair_front", 1.5), ("hair", 8)))
    strokes.extend((part, 0) for part in ("head", "hand", "nail", "ear", "neck"))
    strokes.extend(ink.get("strokes", ()))
    defaults = dict(SUBDIVIDED=tuple("hair_"+code for code in "bmisx"), CREASE=48,
                    SOFT=("hair", *ink.get("soft", ()), "head", "hand", "nail", "skin"),
                    DENSE=(*ink.get("dense", ()), *("hair_"+name for name in dense), "neck"),
                    SHELL_NAMES=ink.get("transparent", ()), SHELL_SUFFIXES=ink.get("suffixes", ()),
                    PUSH=tuple((name, mm/1000.) for name, mm in strokes))
    return {**defaults, **options}


def manicure(art):
    """同一关节辅助骨与皮肤画笔，甲床、月牙、自由缘可独立换色。"""
    rim = dict(RimScale=.55, RimDepth=.16)
    joints = ((.0027, .0006, 82.), (.0012, .0008, 90.), (.0004, .0004, 60.))
    grain = (-.03, -.17, -.20)
    materials = dict(continuous_wrist=True, KNOB=joints, grain_tint=grain,
                     skin_tones=dict(rim, SSS=.36, Term=.15), nail_tones=dict(SSS=.25, Term=0., **rim),
                     nail_base=swatch(248, 207, 196), nail_shade=(.84, .63, .59),
                     nail_sheen=(1., .955, .925, 1.), skin_outline=.0014, nail_outline=.0009)
    bed = art.get("bed", (swatch(246, 193, 182), swatch(248, 205, 194), swatch(237, 170, 158)))
    edge = art.get("edge", (swatch(251, 224, 216), swatch(242, 179, 167), swatch(250, 227, 216)))
    nail = dict(zip(("bed", "centre", "edge", "moon", "smile", "tip"), (*bed, *edge), strict=True))
    nail["light"] = art.get("light", swatch(255, 246, 241))
    cool = (.950, .985, 1.03)
    cloth = (.6, 1., 1.05)
    marks = dict(rose=swatch(246, 186, 176), deep=swatch(217, 132, 116), ink=swatch(154, 78, 61),
                 fold=swatch(207, 138, 122), cool=cool, pale=(1., 1.012, 1.), undertone=(.3, 1., -1.2),
                 cuff_tint=cloth, ink_seed=5, nail=nail)
    return materials, marks


def needlework(threads):
    """双层刺绣的共享珠光、针距与背光衰减。彩绣只在需要它时展开。"""
    pearl = (swatch(140, 84, 56), swatch(222, 162, 118), swatch(255, 239, 220))
    occlusion, braid = (.80, 1.06, 1.10), (.90, .75, .60)
    result = dict(SPAN=.0045, SEAM=swatch(220, 200, 192), OCC_TINT=occlusion, BRAID_TINT=braid)
    # A neutral spool is sufficient for unpainted pieces; the painter supplies
    # independent shadow, body and ridge swatches for additional threads.
    for name in ("GOLD", "GOLDW", "SILK", "SILKD", "CREAM", "BEAD", "WHITE"):
        result[name] = threads.get(name, pearl)
    for name in ("IVORY", "IVORY_S"):
        if name in threads:
            result[name] = list(zip((0., .30, .60, .90, 1.35), threads[name], strict=True))
        else:
            result[name] = list(zip((0., .60, 1.35), reversed(result["WHITE"]), strict=True))
    return result


def enamel():
    relief, thread, gloss = (.88, 1., 1.07), (1.05, .92, .76), (1., .80, .50)
    return dict(RELIEF_TINT=relief, THREAD_TINT=thread, GLAZE=swatch(255, 226, 194),
                ROUGHNESS=.36, GLOSS_TINT=gloss)


def painted_silk(card):
    """按布种组织角色色样；由画师选择是否展开贴图染料。"""
    lanes = {
        "black": "black_hollow black_mid black_gloss",
        "weft": "weft_base weft_top weft_glint",
        "leaf": "leaf_base leaf_top leaf_glint",
        "silk": "silk_light silk_shade lit_thread lit_edge deep_thread deep_edge hem_line",
        "lit": "dark_mid ink_second ink_third ink_last cool_edge inner_seam",
        "shadow": "dark_shadow shade_second shade_third shade_tail shade_edge shade_deep",
        "trim": "dark_thread lining cord",
    }
    dyes = {"paper": swatch(255, 255, 255)}
    for group, names in lanes.items():
        dyes.update(zip(names.split(), card[group], strict=True))
    return dyes


def garment(layers):
    """根据衣片前缀派生左右锚点，保留不对称座深。传入已展开衣片时不改写。"""
    prefix = layers.get("body", {}).get("upper_prefix")
    if prefix:
        arms = {name: {s: prefix+name+"_"+s for s in "LR"} for name in ("upperarm", "forearm")}
        layers["body"] = dict(names=dict(arms, torso=prefix+"torso", lower_torso=prefix+"lower_torso"))
        layers["hands_v8"] = dict(forearm_prefix=prefix+"forearm_", **layers.get("hands_v8", {}))
    shoulders = layers.get("shoulders_v8", {})
    if "seat" in shoulders.get("gather", {}):
        gather = dict(shoulders["gather"])
        pin, drop = gather.pop("mounts")
        cloth = gather.pop("cloth")
        for side, depth in zip("LR", gather.pop("seat"), strict=True):
            suffix = "." + side
            roots = (pin+suffix, drop+suffix)
            gather[side] = dict(cloth=(cloth+suffix,), seat=depth,
                                rigid=(roots[0], roots[0]+"_solid", roots[1], roots[1]+"_gem"))
        layers["shoulders_v8"] = dict(shoulders, gather=gather)
    form = layers.get("form_v8", {})
    if "drape" in form:
        drape = dict(form["drape"])
        stops, depths = drape["draw"]
        if len(stops) == 2:
            # Symmetric half-gauge end clearances keep the pressed seam off the edge.
            a, b = stops
            step = round((b-a)/(len(depths)-1))
            mid = (a+b)/2
            z = (a, *(mid + step*(i-(len(depths)-1)/2) for i in range(1, len(depths)-1)), b)
            drape["draw"] = z, depths
            layers["form_v8"] = dict(form, drape=drape)


def rosette(sketch):
    """A turned rim, a fluted band and a small central dome. Blank modulation means a plain lathe."""
    def circular(points):
        for ring in points:
            yield (*ring, *((0.,)*(6-len(ring))))

    bands = list(circular(sketch["rim"]))
    valley, trough = sketch["valleys"]
    channels = zip(sketch["petals"], sketch["flute"], strict=True)
    for i, (point, height) in enumerate(channels):
        shade = valley if i < 2 else trough if i < 4 else 0.
        bands.append((*point, sketch["scallop"] if i == 0 else 0., height, shade))
    bands.extend(circular(sketch["dome"]))
    return dict(wave=sketch["wave"], pole=sketch["pole"], bands=tuple(bands))


def expand(layers, *, everyday):
    """Build manufacturing defaults from independent drawing and garment choices."""
    garment(layers)
    top = layers.get("top_geo", {})
    if "petals" in top.get("relief", {}):
        layers["top_geo"] = dict(top, relief=rosette(top["relief"]))
    layers["rig"] = finishes(layers.get("rig", {}))
    layers["expressions"] = menu(layers.get("expressions", {}))
    layers.setdefault("raise_psd", {"enabled": False})
    nails = dict(layers.get("hands", {}))
    enamel_marks = nails.pop("polish", {})
    hand, marks = manicure(enamel_marks)
    layers["hands"] = {**hand, **nails}
    layers["hands_tex"] = {**marks, **layers.get("hands_tex", {})}
    if not everyday or "stitch" in layers:
        layers["stitch"] = needlework(layers.get("stitch", {}))
        layers["costume_fx"] = {**enamel(), **layers.get("costume_fx", {})}
    if "top_tex" in layers:
        layers["top_tex"] = painted_silk(layers["top_tex"])
