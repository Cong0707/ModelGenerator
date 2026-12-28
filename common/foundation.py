"""同一骨架与原生头脸之上的日常装、量体装工作台。"""
from __future__ import annotations

from . import design
from .controls import Params


def profile(label: str, controls: Params):
    return dict(label=label, version="M6", pose="standard", controls=controls, everyday=True,
                portrait="volumetric", references={}, acceptance=dict(expressions=23),
                head=dict(center=(0., -.02, 1.56)), height=controls.height,
                camera=dict(center=(0., 0., .91), span=1.98, portrait=(0., -.026, 1.554), detail=.358),
                parts=("基础发型", "运动打底" if controls.outfit == "underwear" else "短袖与短裤", "赤足"))


def _layers(base, patch):
    result = dict(base)
    for k, val in patch.items():
        old = result.get(k)
        result[k] = _layers(old, val) if isinstance(old, dict) and isinstance(val, dict) else val
    return result


def prepare(spec, recipe_layers, controls):
    """先应用共用量体，再叠加画师和衣装差量；绑定前不导入有宿主依赖的制作模块。"""
    from . import anatomy, hand_rest, portrait_rest
    simple = spec.get("everyday", False) or controls.outfit == "underwear"
    human = anatomy.standing_figure()
    base = dict(human, rig=anatomy.RIG, hands_geo=hand_rest.DATA, top_geo=anatomy.TOP_GEO)
    if spec["portrait"] == "volumetric":
        base.update(portrait_rest.OPTICS)
    layers = _layers(base, recipe_layers)
    layers["head"] = _layers(portrait_rest.sections(layers["rig"]), layers["head"])
    layers["head"]["terminal_fraction"] = .50
    if simple:
        # 不让礼服的跟随件、袖口束紧和鞋筒压痕进入净体。
        layers.update(human)
        layers.pop("last_fit", None)
        spec["acceptance"] = dict(expressions=23)
        spec["height"] = controls.height
        spec["camera"] = profile(spec["label"], controls)["camera"]
    layers["hands"] = dict(layers["hands"], continuous_wrist=True)
    layers["basics"] = _layers(design.CLOTH_SWATCHES, layers.get("basics", {}))
    spec.update(parameters=layers, controls=controls, foundation=simple)


def complete(p):
    """Close the same body and put the base layer on it, including inside every dress."""
    from . import shoulders_v8, neck_v8, form_v8, legs_v8, seams, pelvis, feet, basics, cervical
    spec = design.current()
    rest = tuple(p.ctx.objs)
    if shoulders_v8.__name__ not in p.done:
        p.shape(shoulders_v8, rest)
    if neck_v8.__name__ not in p.done:
        p.neck(rest)
    for module in (form_v8, legs_v8):
        if module.__name__ not in p.done:
            p.shape(module, rest)
    p.adjust(seams, rest)
    p.layer("body", p.adjust, pelvis, tuple(p.ctx.objs))
    p.layer("body", p.add, feet)
    p.run(cervical.fuse, p.ctx)
    for tailor in p.tailors:
        p.run(tailor, p.ctx)
    p.layer("base", p.run, basics.build, p.ctx, "underwear")
    if spec.get("everyday") and spec["controls"].outfit == "full":
        p.layer("outer", p.run, basics.build, p.ctx, "full")
    p.refine_wrists(tuple(p.ctx.objs))


def present(p, rig, menu, pose):
    import bpy
    from . import host, toon
    from .placement import stance
    stance(rig, thigh=(.043, -.060, -.997), shin=(0., 0., -1.),
           upper=(.355, .055, -.933), fore=(.29, -.204, -.936), palm=(.21, -.218, -.953),
           portrait_center=(0., .004, 1.585), portrait_scale=1.36 if pose == "standard" else 1.37)
    host.stage(design.current())
    toon.pixel(bpy.context.scene)


def layered_hair(p):
    """Load the guide-based hairstyle only after the active recipe is bound."""
    if p.controls.hair:
        from . import layered_hair as part
        p.hair(part)
