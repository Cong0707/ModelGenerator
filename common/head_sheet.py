"""Orthographic head contact sheet; all tiles are original render files."""
from .plates import page, text, proof


def assemble(raw, folder):
    if folder.resolve() != folder:
        raise ValueError("非法输出目录")
    folder.mkdir(exist_ok=True, parents=True)
    views = (("head_front", "正面"), ("head_side", "纯侧面"), ("head_back", "背面"),
             ("head_top", "顶视"), ("head_three", "前斜 38°"), ("head_rear", "后斜 137°"),
             ("ear_front", "耳轮与耳屏 · 前侧"), ("ear_back", "耳后与颅底 · 后侧"))
    tile, gap = 846, 14
    image, pen = page("头颅与耳廓    /    无发", "六向正交  ·  原生头壳    /    右下两格为耳部微距",
                      (tile + gap) * 4 + gap, 92 + (tile + 72) * 2)
    for i, (src, title) in enumerate(views):
        x, y = gap + i % 4 * (tile + gap), 89 + i // 4 * (tile + 72)
        pen.text((x+tile//2, y+23), title, font=text(31,True), fill=(22,63,72), anchor="mm")
        image.paste(proof(raw/(src+".png"), (tile,tile)), (x, y+54))
    target = folder/"bald_head_turnaround.png"
    image.save(target)
    return target.as_posix()


def stress(raw, folder):
    import json
    rows = json.loads((raw / "photographs.json").read_text(encoding="utf8"))
    results = []
    for filename, title, group in (("head_neck_stress", "肩颈衔接 · 两组指定比例", rows[:2]),
                                   ("head_neck_limits", "肩颈衔接 · 复合参数边界", rows[2:])):
        gap, side, band = 12, 842, 76
        image, pen = page(title, "无发 · 同姿态    /    正面、纯侧、背面", 3*(side+gap)+gap,
                          86 + (side + gap + band)*len(group))
        for row, shot in enumerate(group):
            y = 86 + (side+gap+band)*row
            params = shot["controls"]
            desc = (f'{shot["label"]}    /    {params["height"]:.2f} m     头部 ×{params["head_ratio"]:.2f}'
                    f'     颈长 {params["neck_length"]:+.2f}     颈细 {params["neck_slim"]:+.2f}')
            pen.text((gap+8, y+13), desc, font=text(32,True), fill=(29,66,73))
            for col, view in enumerate(shot["views"]):
                image.paste(proof(raw / view["file"], (side,side)), (gap + col*(side+gap), y+band))
        dest = folder / (filename + ".png")
        image.save(dest)
        results.append(dest.as_posix())
    return results
