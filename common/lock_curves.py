"""将埋根扇、根梢弦和独立的弓高、收放、回转样条展开为发片导轨。"""


def _spline(poles, t):
    """端点夹紧的均匀 B 样条；控制杆不足四根时自然退为二次、线性或常数。"""
    if not poles:
        raise ValueError("发束控制曲线不能为空")
    if t >= 1:
        return poles[-1]
    degree = min(3, len(poles) - 1)
    spans = len(poles) - degree
    u = t * spans
    span = int(u)
    local = list(poles[span:span + degree + 1])
    # de Boor：只取当前跨距内的控制杆；首尾重复节点将端点锁在根和梢上。
    for order in range(degree, 0, -1):
        for j in range(order):
            lo = max(0, span + j + 1 - order)
            hi = min(spans, span + j + 1)
            f = (u - lo) / (hi - lo)
            local[j] += (local[j + 1] - local[j]) * f
    return local[0]


def _guide(spec, previous, hem):
    """数字给独立导轨站数，名称给同组已梳好的母束；镜像反转横向与转角。"""
    if isinstance(spec, str):  # 不需要偏分时，直接填写镜像母束名。
        return tuple((-x, y, z, w, -r) for x, y, z, w, r in previous[spec])
    source, root, tip, widths, turns, bows = spec
    parent = previous[source] if isinstance(source, str) else None
    count = len(parent) if parent else source
    if not parent:
        tip = (*tip[:2], tip[2]+hem)
    if not isinstance(count, int) or not 2 <= count <= 256 or not turns or not widths:
        raise ValueError("发束需要2 至 256 个站、半宽及回转控制杆")
    taper = (*widths, 0)
    arcs = [(a, b, (0, *bow, 0)) for a, b, bow in zip(root, tip, bows, strict=True)]
    rows = []
    for i in range(count):
        t = i / (count - 1)
        # 先在画稿单位（毫米、度）上定站，后续放样以定站后的实长作参数。
        x, y, z = (round(a + (b - a) * t + _spline(bow, t)) for a, b, bow in arcs)
        width = round(_spline(taper, t))
        turn = round(_spline(turns, t))
        if parent:
            px, py, pz, pw, pr = parent[i]
            x, y, z = x - px, y + py, z + pz
            width, turn = width + pw, turn - pr
        rows.append((x, y, z, max(0, width), turn))
    return tuple(rows)


def expand(layers, *, everyday):
    """只展开选择导轨工艺的发型；不改原配方，重复装配也不会叠加偏移。"""
    style = layers.get("hairstyle")
    if not style or "combs" not in style:
        return
    result = dict(style)
    if "root_fan" in result:
        fan = result.pop("root_fan")
        right = [(-az, reach, radius) for az, reach, radius, _ in reversed(fan)]
        left = [(az + da, reach + dp, radius + dr)
                for az, reach, radius, (da, dp, dr) in fan]
        result["fan"] = (*right, *left)
    # Anchor lengths to cutting lines rather than editing every strand.
    lines = result.pop("hem_mm", {})
    seams = {"underfringe": "fringe", "lining": "mantle"}
    hems = {}
    for region, comb in result.pop("combs").items():
        hem = lines.get(region, lines.get(seams.get(region), 0.))
        guides = {}
        for label, spec in comb.items():
            guides[label] = _guide(spec, guides, hem)
            hems[label] = hem
        result[region] = guides
    if lines:
        result["slips"] = tuple((owner, a, b, side, width, tuple((x, y, z + hems[owner]) for x, y, z in points))
                                for owner, a, b, side, width, points in result["slips"])
    layers["hairstyle"] = result
