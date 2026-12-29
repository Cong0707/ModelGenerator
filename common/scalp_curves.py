"""由邻接环和角度控制弧恢复头皮分缝。仅展开配方，不载入造型或渲染环境。"""


def _turn(i, speed, change):
    """连续 i 个角步的总转角；相邻两步的转角差恒定。"""
    return i * speed + (i * (i - 1) // 2) * change


def _sweep(start, steps, speed, change=0, grid=None):
    for i in range(1, steps + 1):
        # 始终相对原点求值，避免将分度误差累积到下一个角步。
        angle = start + _turn(i, speed, change)
        yield angle if grid is None else grid * round(angle / grid)


def _track(knots, arcs):
    """手绘拐点之间可续画等速/恒加速弧，也可引用母弧并逐渐张开。"""
    values = []
    for knot in knots:
        if isinstance(knot, str):
            values.extend(arcs[knot])
        elif not isinstance(knot, tuple):
            values.append(knot)
        elif isinstance(knot[0], str):
            name, bias, speed, change = knot
            for i, angle in enumerate(arcs[name]):
                values.append(round(angle + bias + _turn(i, speed, change), 10))
        else:
            values.extend(_sweep(values[-1], *knot))
    return values


def _crest(default_peak, offsets, reach, height, peak=None):
    middle = default_peak if peak is None else peak
    stops = (0, 1) if len(offsets) == 2 else (0, middle, 1)
    return list(zip(stops, offsets, strict=True)), reach, height


def expand(layers, *, everyday):
    """贴绘发界独立于衣装。只替换当前层，保留可重复使用的原始配方。"""
    source = layers.get("hairskin")
    if not source or "ring" not in source:
        return

    skin = dict(source)
    arcs = {}
    for key, knots in skin.pop("arcs", {}).items():
        arcs[key] = _track(knots, arcs)
    closing = skin.pop("closing_seam")
    forks = skin.pop("forks", {})
    peaks = skin.pop("crests", {})
    default_peak = skin.pop("crest_at", .5)
    lines, depths, chain = {}, {}, []
    for side, blend_mm, bands in skin.pop("ring"):
        for lock, name, depth, down, azimuth, elevation in bands:
            angles = zip(_track(azimuth, arcs), _track(elevation, arcs), strict=True)
            # 后中线两侧共用 +180°；分叉延长段已按真实左右方向标定。
            guide = [(a if a == 180 else side * a, e) for a, e in angles]
            lines[name] = (guide, *forks[name]) if down is None else (guide, down)
            depths[name] = depth
            chain.append((lock, name, blend_mm / 1000))

    # 首尾同缝异名。让右界始终取下一带的左界，连无悬发的带也参与缝合。
    first = next(iter(lines))
    lines[closing] = lines[first]
    strips = []
    for (lock, left, length), right in zip(chain, tuple(lines)[1:], strict=True):
        row = (lock, left, right, length)
        if left in peaks:
            row += (tuple(_crest(default_peak, *peak) for peak in peaks[left]),)
        strips.append(row)
    skin.update(LINES=lines, STRIPS=strips, MIDDLE=(first, closing), DEEP={closing: depths[first], **depths})
    layers["hairskin"] = skin
