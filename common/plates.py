"""Print sheets for direct art direction. No image scores, pass thresholds or synthetic inputs."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont


@lru_cache(maxsize=32)
def text(size,bold=False):
    fonts = ("msyhbd.ttc" if bold else "msyh.ttc", "msyh.ttc", "simhei.ttf",
             "NotoSansCJK-Regular.ttc", "SourceHanSansSC-Regular.otf")
    for font in fonts:
        try:
            return ImageFont.truetype(font, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def proof(filename,size):
    with Image.open(filename) as src:
        image=src.convert("RGBA")
        paper=Image.new("RGBA",image.size,"white")
        paper.alpha_composite(image)
    paper.thumbnail(size,Image.Resampling.LANCZOS)
    return paper.convert("RGB")


def page(title,sub,w,h):
    img=Image.new("RGB",(w,h),(240,242,244))
    pen=ImageDraw.Draw(img)
    pen.rectangle((0,0,w,74),fill=(21,33,44))
    pen.text((24,13),title,font=text(32,True),fill="white")
    pen.text((w-20,22),sub,font=text(21),anchor="ra",fill=(195,218,225))
    return img,pen


def make(name,folder,compare=False,expressions=False):
    views=(("front","正面"),("side","侧面"),("back","背面"),("three_quarter","前斜 3/4"))
    own=folder/"renders"
    rows=[("统一生产内核 · 独立装配",own)]
    if compare:
        rows.insert(0,("指定参照 · 只读",folder/"reference"))
    img,pen=page(name+"    /    全身", "正交相机     /     EEVEE",2320,80+832*len(rows))
    for j,(label,root) in enumerate(rows):
        top=80+j*832
        for i,(key,view) in enumerate(views):
            x=10+576*i
            pen.text((x+5,top+8),label+"   ·   "+view,font=text(20,True),fill=(41,69,75))
            img.paste(proof(root/(key+".png"),(566,772)),(x,top+49))
    img.save(folder/"turnaround.png")
    img,pen=page(name+"    /    眼口与侧颜", "正面  /  前斜 34°  /  侧颜 66°", 2610,82+916*len(rows))
    for j,(label,root) in enumerate(rows):
        y=82+916*j
        pen.text((16,y+5),label,font=text(22,True),fill=(34,74,78))
        for i,key in enumerate(("portrait", "portrait_quarter", "portrait_side")):
            img.paste(proof(root/(key+".png"),(854,854)),(10+i*866,y+48))
    img.save(folder/"portrait.png")
    result=["turnaround.png","portrait.png"]
    if expressions:
        frames=json.loads((own/"photographs.json").read_text(encoding="utf8"))["expressions"]
        img,pen=page(name+"    /    表情", "原生菜单     ·     末格回到首项",1680,1396)
        for i,frame in enumerate(frames):
            x=280*(i%6);y=86+326*(i//6)
            img.paste(proof(own/frame["file"],(272,272)),(x+4,y))
            mark="复位" if i+1==len(frames) else f"{i+1:02d}"
            pen.text((x+140,y+294),mark+"  "+frame["label"].split()[0],font=text(20,True),anchor="mm",fill=(34,74,78))
        img.save(folder/"expressions.png")
        result.append("expressions.png")
    return result


_INK = (27, 58, 68)
_TEAL = (26, 111, 115)
_GRID = (225, 233, 234)
_SHAPES = {"round": "圆润", "standard": "标准", "long": "瘦长"}
_TONES = {"porcelain": "冷白", "warm": "暖白", "natural": "自然暖黄", "tan": "小麦", "original": "原设"}
_AXES = {
    "neck_length": "颈长", "neck_slim": "颈部纤细度", "shoulder_width": "肩宽", "shoulder_slope": "肩斜度",
    "ribcage_width": "胸廓宽度", "waist_height": "腰线高度", "leg_ratio": "腿躯比",
    "pelvis_tilt": "骨盆前倾", "chest_posture": "胸椎与展肩", "weight": "整体体量",
    "bust_size": "上胸围度", "bust_perk": "上胸重心", "waist_cinch": "收腰程度", "hip_width": "骨盆横宽",
    "glute_fullness": "臀部纵深", "thigh_fullness": "大腿围度", "calf_shape": "小腿轮廓", "arm_softness": "手臂软组织厚度",
    "head_ratio": "头部比例", "height": "站高", "face_shape": "脸型", "jaw_sharpness": "下颌收窄度",
    "midface_ratio": "中庭长度", "cheek_fullness": "脸颊饱满度", "eye_size": "眼睛大小",
    "eye_aspect": "眼裂高宽比", "eye_spacing": "眼距", "eye_tilt": "眼尾方向", "skin_tone": "肤色",
    "skull_width": "颅宽", "skull_depth": "枕部纵深", "skull_roundness": "颅顶圆度",
    "ear_size": "耳廓尺寸", "ear_flare": "耳轮外展角",
}
_DIRECTIONS = {
    "shoulder_slope": ("溜肩", "平肩"), "waist_height": ("下移", "上移"),
    "bust_perk": ("下移", "上移"), "waist_cinch": ("偏直", "收紧"), "eye_tilt": ("下垂", "上挑"),
}
_BODY_SIZE = (1080, 1120)
_TRIPLE_SIZE = (1760, 1120)
_FACE_SIZE = (1284, 640)
_GAP, _BAND, _TOP = 12, 68, 86


def _signed(value):
    return f"{value:+g}" if value else "0"


def _shape(value):
    return _SHAPES[value] if isinstance(value, str) else _signed(value)


def _save(image, destination):
    image.save(destination)
    return destination.as_posix()


def _mark_y(record, mark):
    return round(_BODY_SIZE[1] * (.5 + (record["center"][2] - mark / 10) / record["span"]))


def _figure_tile(raw, record, shot, *, back=False):
    """Keep the original camera frames pixel-for-pixel, with the ruler behind them."""
    tile = Image.new("RGB", _TRIPLE_SIZE if back else _BODY_SIZE, "white")
    pen = ImageDraw.Draw(tile)
    for mark in range(19):
        y = _mark_y(record, mark)
        color = _TEAL if mark == 0 else _GRID if mark % 5 else (199, 215, 217)
        pen.line((0, y, tile.width - 1, y), fill=color, width=3 if not mark else 2)
    views = [("front", 2), ("side", 682)]
    if back:
        views.append(("back", 1078))
    for key, dx in views:
        with Image.open(raw / shot[key]["file"]) as src:
            rgba = src.convert("RGBA")
            tile.paste(rgba, (dx, 0), rgba)
    return tile


def _figure_page(raw, folder, record):
    tile, h = _BODY_SIZE
    gutter, left, top = _GAP, 135, 141
    width = left + (tile + gutter) * 3
    page_h = top + (h + gutter) * 3
    image, pen = page("02    /    站高 × 体型", "固定正交机位    ·    正面 / 侧面    ·    每格 10 cm    ·    站高不计头发", width, page_h)
    for row in range(3):
        y = top + row * (h + gutter)
        pen.rounded_rectangle((8, y + 5, left - 14, y + 105), radius=10, fill=_INK)
        pen.text((60, y + 17), ("纤细", "标准", "丰润")[row], fill="white", font=text(31,True), anchor="ma")
        pen.text((60, y + 59), ("−1", "0", "+1")[row], fill=(170,225,218), font=text(28), anchor="ma")
        for mark in range(0, 17, 2):
            pen.text((left - 17, y + _mark_y(record, mark)), f"{10 * mark}", anchor="rm", fill=_TEAL, font=text(25))
    for shot in record["body"]:
        i, j = shot["row"], shot["col"]
        x, y = left + j * (tile + gutter), top + i * (h + gutter)
        if i == 0:
            pen.text((x + tile // 2, 101), f'{shot["controls"]["height"]:.2f} m', anchor="mm",
                     fill=_INK, font=text(38, True))
        image.paste(_figure_tile(raw, record, shot), (x, y))
    return [_save(image, folder / "body_params_matrix.png")]


def _face_page(raw, folder, record):
    tile, gap, band = 622, 10, 66
    image, pen = page("03    /    五官、轮廓与肤色", "前三行：单项调整    ·    末列：组合    /    第四行：同一光照下的肤色",
                      (tile + gap) * 4 + gap, (tile + band + gap) * 4 + 84)
    for frame in record["faces"]:
        i, j = frame["row"], frame["col"]
        p = frame["controls"]
        x, y = gap + j * (tile + gap), 84 + i * (tile + band + gap)
        size, distance = p["eye_size"], p["eye_spacing"]
        shape, tone = _shape(p["face_shape"]), _TONES[p["skin_tone"]]
        title = (f"眼睛大小    × {size:.2f}", f"眼距    × {distance:.2f}", "脸型    /    " + shape,
                 "肤色    /    " + tone)[i]
        mix = j == 3 and i < 3
        if mix:
            title = f"眼 {size:.2f}    距 {distance:.2f}    {shape}  ·  {tone}"
        pen.rectangle((x,y,x+tile-1,y+band), fill=_TEAL if mix else _INK)
        pen.text((x+tile//2, y+band//2-1), title, fill="white", font=text(28,True),anchor="mm")
        image.paste(proof(raw / frame["photo"]["file"], (tile,tile)), (x,y+band))
    return [_save(image, folder / "face_params_matrix.png")]


def _axis_title(shot, index=None):
    axis = shot["axis"]
    value = shot["controls"][axis]
    if axis == "height":
        label = f"{value:.2f} m"
    elif axis in ("head_ratio", "eye_size", "eye_aspect", "eye_spacing"):
        label = f"× {value:.2f}"
    elif axis == "face_shape":
        label = _shape(value)
    elif axis == "skin_tone":
        label = _TONES[value]
    else:
        label = _signed(value)
        if value and axis in _DIRECTIONS:
            low, high = _DIRECTIONS[axis]
            label += "  " + (high if value > 0 else low)
    if index is None:
        index = shot["row"]
    return f'{index + 1:02d}    {_AXES[axis]}    /    {label}'


def _caption(pen, x, y, width, label, accent=False):
    pen.rectangle((x, y, x + width - 1, y + _BAND - 1), fill=_TEAL if accent else _INK)
    font = text(34, True)
    left, _, right, _ = pen.textbbox((0, 0), label, font=font)
    if right - left > width - 32:
        font = text(max(16, 34 * (width - 32) // (right - left)), True)
    pen.text((x + width // 2, y + _BAND // 2), label, fill="white", font=font, anchor="mm")


def _face_tile(raw, shot, edge=640):
    tile = Image.new("RGB", (2 * edge + 4, edge), _GRID)
    for key, dx in (("front", 0), ("side", edge + 4)):
        tile.paste(proof(raw / shot[key]["file"], (edge, edge)), (dx, 0))
    return tile


_MEASUREMENTS = (
    (0, 4, "颈部与肩线", "measurements_neck_shoulders.png"),
    (4, 7, "胸廓、腰线与腿长", "measurements_frame.png"),
    (7, 10, "姿态与体型", "measurements_posture.png"),
    (10, 14, "躯干与胯宽", "measurements_torso.png"),
    (14, 18, "臀部与四肢", "measurements_limbs.png"),
    (18, 20, "头部比例与站高", "measurements_proportions.png"),
)
_FACE_DETAILS = (
    (0, 4, "脸型与面颊", "face_details_contour.png"),
    (4, 8, "眼部形态", "face_details_eyes.png"),
    (8, 10, "肤色对照", "face_details_tones.png"),
    (10, 13, "颅形", "face_details_skull.png"),
    (13, 15, "耳部形态", "face_details_ears.png"),
)


def _axis_pages(raw, folder, record, key):
    """Each full-size pair feeds its detail page and one fixed-ratio overview tile."""
    faces = key == "face_details"
    if faces:
        groups, size, small, columns, rows = _FACE_DETAILS, _FACE_SIZE, (642, 320), 2, 8
        number, label, filename = "06", "头脸与肤色", "face_details.png"
        note = "两组肤色以自然暖黄为共同参照"
    else:
        groups, size, small, columns, rows = _MEASUREMENTS, _BODY_SIZE, (405, 420), 3, 7
        number, label, filename = "04", "单项量体", "measurements_matrix.png"
        note = "横线间隔 10 cm    ·    站高不计头发"
    sub = "每格左正面、右侧面    ·    青色为对照档    ·    " + note
    dx, dy = small[0] + _GAP, small[1] + _BAND + _GAP
    block = 3 * dx + 2 * _GAP
    overview, index = page(f"{number}    /    {label}    ·    总览", sub, columns * block - _GAP, _TOP + rows * dy)
    for col in range(1, columns):
        x = col * block - _GAP // 2
        index.line((x, _TOP, x, overview.height - _GAP), fill=_INK, width=3)
    # A triplet of space remains in both grids; use it to locate the native-resolution pages.
    x, y = _GAP + (columns - 1) * block, _TOP + (rows - 1) * dy
    width = 3 * dx - _GAP
    _caption(index, x, y, width, "高清分图索引    /    同目录")
    frames = {(s["row"], s["col"]): s for s in record[key]}
    w, h = size
    details = []
    for i, (start, stop, title, path) in enumerate(groups):
        line_y = y + _BAND + round((i + .5) * small[1] / len(groups))
        index.text((x + 24, line_y), f"{start + 1:02d}–{stop:02d}    {title}", fill=_INK, font=text(30, True), anchor="lm")
        index.text((x + width - 24, line_y), path, fill=_TEAL, font=text(26), anchor="rm")
        heading = f"{number}    /    {title}    ·    {start + 1:02d}–{stop:02d}"
        image, pen = page(heading, sub, _GAP + 3 * (w + _GAP), _TOP + (stop - start) * (h + _BAND + _GAP))
        for row in range(start, stop):
            for col in range(3):
                shot = frames[row, col]
                caption = _axis_title(shot)
                accent = shot["controls"]["skin_tone"] == "natural" if shot["axis"] == "skin_tone" else col == 1
                tile = _face_tile(raw, shot) if faces else _figure_tile(raw, record, shot)
                px, py = _GAP + col * (w + _GAP), _TOP + (row - start) * (h + _BAND + _GAP)
                _caption(pen, px, py, w, caption, accent)
                image.paste(tile, (px, py + _BAND))
                px, py = _GAP + (row // rows) * block + col * dx, _TOP + (row % rows) * dy
                _caption(index, px, py, small[0], caption, accent)
                overview.paste(tile.resize(small, Image.Resampling.LANCZOS), (px, py + _BAND))
        details.append(_save(image, folder / path))
        image.close()
    return [_save(overview, folder / filename), *details]


def _preset_pages(raw, folder, record, key):
    styles = key == "styles"
    if styles:
        cols, (w, h) = 3, _TRIPLE_SIZE
        title, views, filename = "07    /    六组体型", "正面、侧面、背面", "archetype_6_matrix.png"
        heads, head_pen = page("08    /    六组正脸", "与三视图按编号对应    ·    正面原图",
                               _GAP + cols * (640 + _GAP), _TOP + 2 * (640 + _BAND + _GAP))
    else:
        cols, (w, h) = 4, _BODY_SIZE
        title, views, filename = "05    /    体型组合", "正面、侧面", "archetype_matrix.png"
    image, pen = page(title, f"每格从左到右：{views}    ·    固定正交机位    ·    横线间隔 10 cm",
                      _GAP + cols * (w + _GAP), _TOP + 2 * (h + _BAND + _GAP))
    for shot in record[key]:
        row, col = shot["row"], shot["col"]
        x, y = _GAP + col * (w + _GAP), _TOP + row * (h + _BAND + _GAP)
        label = f'{cols * row + col + 1:02d}    {shot["label"]}'
        _caption(pen, x, y, w, label + f'    /    {shot["controls"]["height"]:.2f} m    ·    {shot["measures"]["heads"]:.2f} 头身')
        image.paste(_figure_tile(raw, record, shot, back=styles), (x, y + _BAND))
        if styles:
            x, y = _GAP + col * (640 + _GAP), _TOP + row * (640 + _BAND + _GAP)
            _caption(head_pen, x, y, 640, label)
            heads.paste(proof(raw / shot["head"]["file"], (640, 640)), (x, y + _BAND))
    paths = [_save(image, folder / filename)]
    if styles:
        paths.append(_save(heads, folder / "archetype_faces.png"))
    return paths


def _curve_page(raw, folder, record):
    """The first ten triplets occupy two columns, then three face triplets span the page."""
    body = ("weight", "pelvis_tilt", "bust_size", "waist_cinch", "hip_width",
            "glute_fullness", "thigh_fullness", "arm_softness", "neck_length", "shoulder_slope")
    face = ("midface_ratio", "eye_aspect", "eye_tilt")
    frames = {(s["axis"], s["col"]): s for group in ("measurements", "face_details") for s in record[group]}
    w, h = _BODY_SIZE[0] // 2, _BODY_SIZE[1] // 2
    block = 3 * (w + _GAP) + 2 * _GAP
    width = 2 * block - _GAP
    face_width = (width - _GAP) // 3 - _GAP
    edge = (face_width - 4) // 2
    half = len(body) // 2
    top = _TOP + half * (h + _BAND + _GAP) + _GAP
    image, pen = page("09    /    重点单项    ·    体态与五官",
                      "每格左正面、右侧面    ·    青色为对照档    ·    全身横线间隔 10 cm",
                      width, top + len(face) * (edge + _BAND + _GAP))
    pen.line((width // 2, _TOP, width // 2, top - 2 * _GAP), fill=_INK, width=3)
    for i, axis in enumerate(body + face):
        for col in range(3):
            shot = frames[axis, col]
            if i < len(body):
                x = _GAP + (i // half) * block + col * (w + _GAP)
                y = _TOP + (i % half) * (h + _BAND + _GAP)
                tile = _figure_tile(raw, record, shot).resize((w, h), Image.Resampling.LANCZOS)
            else:
                x = _GAP + col * (face_width + _GAP)
                y = top + (i - len(body)) * (edge + _BAND + _GAP)
                tile = _face_tile(raw, shot, edge)
            _caption(pen, x, y, tile.width, _axis_title(shot, i), col == 1)
            image.paste(tile, (x, y + _BAND))
    return _save(image, folder / "curve_slices_matrix.png")


_GROUPS = ("body", "faces", "measurements", "archetypes", "styles", "face_details")


def _output_folder(folder):
    if folder.resolve() != folder:
        raise ValueError("禁止重定向图版输出目录")
    folder.mkdir(exist_ok=True, parents=True)


def preview_group(raw, folder, record, key):
    """Write only the completed group; other groups and the saved turntable may not exist yet."""
    _output_folder(folder)
    if key == "body":
        return _figure_page(raw, folder, record)
    if key == "faces":
        return _face_page(raw, folder, record)
    if key in ("archetypes", "styles"):
        return _preset_pages(raw, folder, record, key)
    if key in ("measurements", "face_details"):
        paths = _axis_pages(raw, folder, record, key)
        if key == "face_details":
            paths.append(_curve_page(raw, folder, record))
        return paths
    raise ValueError(f"未知摄影组：{key}")


def inside_page(name, folder, destination):
    """Pair complete camera frames by view, never by the changing outline of the outfit."""
    destination = Path(destination)
    if destination.resolve() != destination:
        raise ValueError("禁止重定向衣内对照图")
    destination.parent.mkdir(exist_ok=True, parents=True)
    views = (("front", "正面"), ("side", "侧面"), ("back", "背面"))
    rows = (("renders", "完整常服"), ("inside", "隐藏外装 · 运动打底"))
    sizes = []
    for root, _ in rows:
        for key, _ in views:
            with Image.open(folder / root / (key + ".png")) as src:
                sizes.append(src.size)
    h = min(height for _, height in sizes)
    w = max(round(width * h / height) for width, height in sizes)
    image, pen = page(f"{name}    /    常服与衣内打底", "同一工程    ·    同列同机位    /    正面、侧面、背面",
                      _GAP + 3 * (w + _GAP), _TOP + 2 * (h + _BAND + _GAP))
    for row, (root, label) in enumerate(rows):
        y = _TOP + row * (h + _BAND + _GAP)
        for col, (key, view) in enumerate(views):
            x = _GAP + col * (w + _GAP)
            _caption(pen, x, y, w, label + "    /    " + view, row == 1)
            frame = proof(folder / root / (key + ".png"), (w, h))
            image.paste(frame, (x + (w - frame.width) // 2, y + _BAND))
    return _save(image, destination)


def matrix_pages(out, folder):
    _output_folder(folder)
    raw = out / "matrix_frames"
    record = json.loads((raw / "photographs.json").read_text(encoding="utf8"))
    image, pen = page("01    /    基础体    ·    运动打底", "原生工程重开    /    正交相机    ·    赤足站姿", 2848, 1114)
    for i, (key, name) in enumerate((("front", "正面"), ("side", "侧面"), ("back", "背面"),
                                     ("three_quarter", "前斜 3/4"))):
        x = 12 + 709 * i
        pen.text((x + 348, 104), name, font=text(28, True), anchor="mm", fill=_INK)
        image.paste(proof(out / "renders" / (key + ".png"), (697, 968)), (x, 139))
    paths = [_save(image, folder / "undress_turnaround.png")]
    image.close()
    for key in _GROUPS:
        paths.extend(preview_group(raw, folder, record, key))
    return paths
