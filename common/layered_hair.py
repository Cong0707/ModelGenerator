"""按角色导轨放样分层发片。冠部、发流和随动链只实现一次。"""
from __future__ import annotations

from common import design, runtime

if runtime.NATIVE:
    import numpy as np

    from common import hairlock, hairlook, kinds, rig


def _roots(work: hairlock.Build, recipe: dict) -> None:
    """沿分缝起一圈埋根的宽片，绕开耳轮，在枕部逐渐放长。"""
    x, y = np.asarray(recipe["part_mm"]) * .001
    seam = np.array((x, y - hairlock.C0[1], 0.0))
    s = np.linspace(0., 1., 12)
    for azimuth, reach, radius in recipe["fan"]:
        angle = np.radians(azimuth + np.sign(azimuth) * (9 * s - 5) * (1 - s))
        polar = np.radians(reach * s)
        path = hairlock.C0 + np.column_stack((
            hairlock.HA * np.sin(angle) * np.sin(polar),
            -np.where(np.cos(angle) > 0, hairlock.HBF, hairlock.HBB) * np.cos(angle) * np.sin(polar),
            hairlock.HC * np.cos(polar),
        )) + seam * (1 - s[:, None]) ** 2
        surface = hairlock.on_hull(path)
        # 根端沉入净头，弧顶在分缝下展开，避免底发从头皮上悬空起步。
        depth = .008 + .014 * (1 - s) ** 4 + .007 * s ** 7
        path = surface - hairlock.hull_n(surface) * depth[:, None]
        width = ((0, .006), (.21, .012), (.53, radius * .00094),
                 (.78, radius * .001), (.90, radius * .00078), (1, 0.))
        work.lock("cap", path, width, .25, "wide", 40, hairlock.Style(
            facing=hairlock.hull_n, k=10., tone=.28, line=.15, span=(0., .34),
        ))


def _cheek(points: kinds.F64) -> kinds.F64:
    """从包额的曲面向鬓角过渡，露出贴耳短片的斜面。"""
    n = hairlock.hull_n(points)
    turn = hairlock.ss(*design.value("hairstyle", "cheek_turn_m"), points[:, 2])[:, None]
    leaf = np.column_stack((np.sign(points[:, 0]) * .68, np.full(len(points), -.73), np.zeros(len(points))))
    return hairlock.unit(n * (1 - turn) + leaf * turn)


def _back(points: kinds.F64) -> kinds.F64:
    return hairlock.body_n(points, ax=.52)


def _guide(stations: tuple, gather: tuple | None) -> kinds.F64:
    """母片、自由梢和骨链在同一静置空间取样；梳起量在冠部归零。"""
    rows = np.array(stations, float)
    if gather:
        top, bottom, rise, back = gather
        fall = hairlock.ss(top, bottom, rows[:, 2])
        rows[:, 1] += back * fall
        rows[:, 2] += rise * fall
    rows[:, :4] *= .001  # 位置和半宽转为米；自由梢只有位置三列。
    return rows


def _chains(work: hairlock.Build, recipe: dict, guides: dict) -> dict:
    """只给耳后至后颈的短尾分配摆动，鬓角及眉上层固定在头骨上。"""
    holds = {}
    rigid = recipe["rigid_m"]
    swing = hairlock.Swing(*recipe["swing"])
    for name, family in recipe["chains"].items():
        path = guides[family[0]][:, :3]
        arc = hairlock.way(path)
        start = np.interp(rigid[1], path[::-1, 2], arc[::-1]) / arc[-1]
        work.chain(name, path, 4, swing, "hair", t0=float(start))
        for member in family:
            holds[member] = name, rigid
    return holds


def _main_locks(work: hairlock.Build, recipe: dict, gather: dict) -> dict:
    layers = recipe["layers"]
    normals = {"back": _back, "cheek": _cheek, "hull": hairlock.hull_n}
    guides = {
        label: _guide(stations, gather.get(bag))
        for region, bag, *_ in layers
        for label, stations in recipe[region].items()
    }
    holds = _chains(work, recipe, guides)
    for region, bag, cut, rings, thickness, tone, direction in layers:
        facing = normals[direction]
        for label in recipe[region]:
            rows = guides[label]
            points = rows[:, :3]
            arc = hairlock.way(points)
            t = arc / arc[-1]
            width = list(zip(t, rows[:, 3], strict=True))
            turn = list(zip(t, np.radians(rows[:, 4]), strict=True))
            chain, rigid = holds.get(label, (None, None))
            back = region in ("lining", "mantle")
            bed = region in ("undertop", "underfringe")
            pigment = ((0, tone + .18), (.22, tone), (.68, tone), (1., tone + .04))
            k = ((0, 10.), (.5, 9.), (.8, 6.), (1., 2.)) if back else 9.
            style = hairlock.Style(
                chains=chain, rigid=rigid, steady=True, facing=facing, twist=turn, k=k,
                tone=pigment, under=.18 if bed else .49 if back else .32, hold=.93,
                line=.13 if bed else .87, tw_root=.22, tw_tip=.17,
                span=(0., 1. if chain else .35), melt=(0., .012 if back else .004),
            )
            work.named[label] = work.lock(bag, points, width, thickness, cut, rings, style)
    return holds


def _surface(work: hairlock.Build, lock: hairlock.Lock, at: kinds.F64, across: float) -> tuple[kinds.F64, kinds.F64]:
    """在母片真实上表面量取靠接点及外法向；跟随已放样的弓高和扭转。"""
    outer = work.points(lock)[:-1].reshape(*lock.rows(), 3)[:, :lock.sec.upper]
    xs = lock.sec.x[:lock.sec.upper]
    j = int(np.searchsorted(xs, across))
    f = (across - xs[j - 1]) / (xs[j] - xs[j - 1])
    rail = outer[:, j - 1] * (1 - f) + outer[:, j] * f
    normal = hairlock.unit(np.cross(outer[:, j] - outer[:, j - 1], np.gradient(rail, axis=0)))
    return hairlock.read(at, lock.share[:-1], rail), hairlock.unit(hairlock.read(at, lock.share[:-1], normal))


def _slips(work: hairlock.Build, recipe: dict, holds: dict, gather: dict) -> None:
    """破开的薄缕先贴母片行走，再从边脊挑出；尖梢有独立的弧线。"""
    for parent, a, b, side, half_width, free in recipe["slips"]:
        source = work.named[parent]
        surface, normal = _surface(work, source, np.linspace(a, b, 6), side)
        root = surface + normal * np.linspace(-.00085, .0011, 6)[:, None]
        points = np.vstack((root, _guide(free, gather.get(source.bag))))
        chain, rigid = holds.get(parent, (None, None))
        width = half_width * .001
        back = source.bag == "mid"
        facing = _back if back else _cheek if source.bag == "front" else hairlock.hull_n
        style = hairlock.Style(
            chains=chain, rigid=rigid, steady=True, facing=facing, hold=.88,
            k=6., twist=((0., 0.), (.52, -.12 * side), (1., .35 * side)),
            tone=.015, under=.20, line=.58, tw_root=.35, tw_tip=.25,
            span=(a * .5, 1. if chain else .35), melt=(.004, .014 if back else .005),
        )
        profile = ((0., width * .12), (.25, width * .61), (.52, width), (.8, width * .58), (1., 0.))
        work.lock("wisp", points, profile, .43, "leaf" if half_width > 3 else "hairline", 54 if back else 42, style)


def build(ctx: rig.Ctx) -> None:
    """在共用头骨上生成冠发、眉上偏分、短鬓和枕后层次。"""
    recipe = design.section("hairstyle")
    gather = recipe["gather"] if design.current()["controls"].outfit == "underwear" else {}
    work = hairlock.Build(ctx)
    _roots(work, recipe)
    holds = _main_locks(work, recipe, gather)
    _slips(work, recipe, holds, gather)
    work.renorm()
    silk = hairlook.material("HAIR_Silk", threshold=.13, cast=.72, rim=.66, anisotropic=True)
    fine = hairlook.material("HAIR_Filament", threshold=.11, cast=.50, rim=.50, fine=True)
    for bag, name, outline in recipe["outlines"]:
        work.bags[bag].flush(ctx, name, fine if bag == "wisp" else silk, outline)
