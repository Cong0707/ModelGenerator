"""将入口的色卡和工艺参数展开为材质、发束所需的有序分区；无宿主依赖。"""


def _locks(art):
    """发帽半轴与净空取自量体。围绕放发线布置密度、体积和脱离头壳的过渡带。"""
    y, z = art["center_yz_mm"]
    side, temple = art["side_mm"]
    front, back = art["depth_mm"]
    drop = art["release_mm"]
    blend = art["normal_blend_mm"]
    hanging = ("mid", "inner", "front", "wisp")
    if art.get("long"):
        hanging = ("back", *hanging, "fly_f")
    clearance = None
    if skirt := art.get("clearance"):
        start, step = skirt["levels_mm"]
        a, b = zip(*skirt["radii_mm"], strict=True)
        clearance = dict(z=tuple((start + step * i) / 1000 for i in range(len(a))),
                         a=tuple(x / 1000 for x in a), b=tuple(x / 1000 for x in b),
                         top=skirt["top_mm"] / 1000, front=skirt["front_mm"] / 1000)
    return dict(C0=(0., y / 1000, z / 1000), HA=side / 1000, HL=temple / 1000,
                HBF=front / 1000, HBB=back / 1000, HC=art["rise_mm"] / 1000, INK=art["INK"],
                bed=art.get("bed", ()), hanging=hanging, clear_front=("front",), clearance=clearance,
                crown_z=art["crown_mm"] / 1000, mw_z=(blend / 1000, (blend + 100) / 1000),
                density_z=((drop - 50) / 1000, (drop + 40) / 1000),
                body_z=((drop - 60) / 1000, (drop + 60) / 1000), free_z=(drop / 1000, (drop - 120) / 1000),
                widen_x=(.55, .90), widen_z=(.100, .060), axis_y=.030)


def _hair(art):
    # 暗阶可在暗端多分一级；明暗两条曲线均以半调作为未连接时的底色。
    light = (0., .20, .36, .50, .62, .80, 1.)
    shade = (0., .15, .32, .50, .66, .85, 1.) if len(art["SHD"]) == 7 else (0., .12, .22, *light[2:])
    sockets = {"Base": (1, 1, 1, 1)}
    sockets.update((key, (*rgb, 1)) for key, rgb in art["sockets"].items())
    tips = art.get("gradient", (art["sockets"]["TipLit"], art["sockets"]["TipShade"]))
    result = dict(LIT=tuple(zip(light, art["LIT"], strict=True)), SHD=tuple(zip(shade, art["SHD"], strict=True)),
                  MAT_BASE=art["LIT"][light.index(.5)], MAT_SHADE=art.get("MAT_SHADE", art["SHD"][shade.index(.5)]),
                  MAT_SPEC=art["spec"][0], MAT_SPEC_SHADE=art["spec"][1], MAT_PASS=art["pass"],
                  MAT_LINE=art["line"][0], MAT_LINE_LIT=art["line"][1], TIPS=art["TIPS"],
                  TIP_GRADIENT_M=art.get("tip_length", 0.), TIP_GRADIENT_W=art.get("tip_weight", 1.),
                  TIP_GRADIENT_LIT=(*tips[0], 1.), TIP_GRADIENT_SHD=(*tips[1], 1.), RING=(.405, .235), FLAT=.80,
                  sockets=sockets, transmission={k: (*rgb, 1.) for k, rgb in art["transmission"].items()})
    if stroke := art.get("anisotropy"):
        dye = "dye" in stroke
        grade = dict(strength=stroke["strength"], dye=dye)
        for key in ("halo", "sheen"):
            pair = stroke[key]
            grade[key + "_root"], grade[key + "_tip"] = (pair, pair) if isinstance(pair, str) else pair
        for key in (("groove", "dye", "tip", "edge") if dye else ("groove", "edge")):
            grade[key + "_lit"], grade[key + "_shd"] = stroke[key]
        grade["depth_lit"] = stroke["depth_lit"]
        result["anisotropy"] = grade
    return result


def _surface(values):
    """强度可独立覆盖，也可与纹理尺寸（毫米）、指数或颜色一起指定。"""
    dimensions = {"thread": ("pitch",), "slub": ("slub_w", "slub_l"), "grain": ("grain_size",),
                  "mottle": ("mottle_size",), "crumple": ("crumple_size",)}
    paired = {"ambient": "amb_lum", "fuzz": "fuzz_pow", "spec": "spec_color"}
    changes = {}
    for name, value in values.items():
        if isinstance(value, tuple) and name in dimensions:
            changes[name], *sizes = value
            for key, mm in zip(dimensions[name], sizes, strict=True):
                changes[key] = mm / 1000
        elif isinstance(value, tuple) and name in paired:
            changes[name], changes[paired[name]] = value
        else:
            changes[name] = value
    return changes


def _profiles(art):
    # 色卡、底布、肤质、派生织物依次装入。使用方按插入顺序继承，不能提前展平。
    def bands(name):
        near, base, peak = art["bands"][name]
        return dict(near_tint=(*near, 1), base_tint=(*base, 1), peak_tint=(*peak, 1))

    profiles = {name: ((), bands(name)) for name in ("WHITE", "BLACK", "RICH")}
    pitch = art.get("linen_pitch_mm", .60)
    linen = _surface(dict(thread=(.052, pitch), slub=(.027, 2 * pitch, 40), mottle=(.028, 65), hue=.80,
                          crumple=(.15, 50 * pitch), relief=.36, drop=.40, form=1., soft=.040,
                          half_width=.42, half_mix=.80, half_soft=.21, deep_scale=.25,
                          ambient=(.60, .9), occ=1., fuzz=(.055, 1.5), trans=.30, pen=.034))
    profiles["LINEN"] = (("WHITE",), linen)
    skin = _surface(dict(half_width=0., mottle=(.012, 22), hue=.6, form=1., soft=.028, sss=1.,
                         term=.25, ambient=(.30, .55), occ=.75, pen=.040))
    profiles["skin"] = ((), {**bands("skin"), **skin})
    for name, (parents, fields) in art.get("PROFILES", {}).items():
        profiles[name] = (parents, _surface(fields))
    return profiles


def _silk(options):
    # 同类保色丝光共用掠射角响应，染色和两瓣光强仍逐片给定。
    wide, peak = options.get("dye", (None, None))
    settings = dict(wide=wide)
    if peak is not None:
        settings["peak"] = peak
    settings["broad"], settings["narrow"] = options["lobes"]
    if options.get("keep") == "rich":
        settings.update(shade=.40, thread=.40, wave=.09, band=.40, keep="rich",
                        a_wide=(.42, .55), a_narrow=(.17, .26), edge=(.26, .80))
    settings.update((k, v) for k, v in options.items() if k not in ("dye", "lobes"))
    return settings


def _toon(art):
    palette = {}
    for name, colors in art["PAL"].items():
        if isinstance(colors, str):
            palette[name] = colors
        else:
            suffixes = ("", "_s", "_hi") if len(colors) == 3 else ("", "_s")
            for suffix, color in zip(suffixes, colors, strict=True):
                palette[name + suffix] = color
    # 前缀只命中首项；不按织物名或颜色重排。
    matter = art.get("MATTER", [(("skin", "nail"), "skin")])
    silk = [(names, _silk(options)) for names, options in art.get("SILK", ())]
    gloss = [(name, amount, rough, dye or art["GLOSS_COLOR"])
             for names, amount, rough, dye in art.get("GLOSS", ()) for name in names]
    illuminant = art.get("illuminant", "#FFFFFF")
    return dict(PAL=palette, INKMAP={"line": palette["line"], **art["INKMAP"]}, INK=.80,
                SKIN_EDGE=(.60, art["SKIN_EDGE"], .050),
                CLOTH=dict(half=(.30, .62), contact=.85, deep=(.85, art["cloth_shadow"])),
                KEY_COLOR=illuminant, SHADE_COLOR=illuminant, RIM_COLOR=art["RIM_COLOR"], SPEC_COLOR=illuminant,
                GLOSS_COLOR=art["GLOSS_COLOR"], SILK_WIDE=art["silk_dye"][0], SILK_PEAK=art["silk_dye"][1],
                SHADE_TINT=(*art["SHADE_TINT"], 1), DEEP_TINT=(*art["DEEP_TINT"], 1),
                TERM_TINT=(*art["TERM_TINT"], 1), TRANS_TINT=(*art["TRANS_TINT"], 1),
                SHADE_MULT=art["SHADE_MULT"], DROP_RANGE=(1.05, .10), DROP_TINT=(*art["DROP_TINT"], 1.),
                METAL_BASE=art["METAL_BASE"], METAL_SHADE=art["METAL_SHADE"], METAL_TONES=dict(half=(.20, .55)),
                GOLD=art["GOLD"], PROFILES=_profiles(art), MATTER=matter, SILK=silk, GLOSS=gloss)


def expand(layers, *, everyday):
    """发束包络、染色和织物独立选用；换装、切换面部工艺不改色卡。"""
    for name, build in (("toon", _toon), ("hairlook", _hair), ("hairlock", _locks)):
        if art := layers.get(name):
            layers[name] = build(art)
