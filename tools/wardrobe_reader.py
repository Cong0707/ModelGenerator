"""正视单人全身立绘 → 可粘贴的外装量体或运动层色样。离线，不读取或改写角色。

python -B -I tools/wardrobe_reader.py --front FRONT.png --out OUT
python -B -I tools/wardrobe_reader.py --front KIT.png --kit --out OTHER

只处理近似正交、直立、头顶到鞋底可见的单幅图。遮挡处可在原图尺寸上标白色
分区（黑底或透明底）。--skirt-mask 应标整条可见裙，--pin-mask 每件一个连通域。
定位框留出分色边界；坐标按 EXIF 校正后原图像素，左上原点，右、下界不含。
"""

import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from pprint import pformat

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as ndi


def raster(path, *, mask=False):
    with Image.open(path) as src:
        if getattr(src, "n_frames", 1) != 1 or src.width * src.height > 16_000_000:
            raise ValueError(f"只接受单帧、至多 1600 万像素的图像：{path}")
        image = ImageOps.exif_transpose(src)
        rgba = image.convert("RGBA")
        if mask:
            alpha = np.asarray(rgba.getchannel("A"))
            return alpha >= 128 if alpha.min() < 128 else np.asarray(rgba.convert("L")) >= 128
        profile = image.info.get("icc_profile")
        if profile:
            try:
                from PIL import ImageCms
            except ImportError as error:
                raise ValueError("请先将带色彩配置的图片转换为 sRGB") from error
            try:
                rgb = image if image.mode in ("L", "CMYK", "RGB") else rgba.convert("RGB")
                color = ImageCms.profileToProfile(rgb, BytesIO(profile), ImageCms.createProfile("sRGB"),
                                                 outputMode="RGB")
                color.putalpha(rgba.getchannel("A"))
                rgba = color
            except (ImageCms.PyCMSError, OSError, ValueError, TypeError) as error:
                raise ValueError(f"无法转换色彩配置，请先导出 sRGB：{path}") from error
        return np.asarray(rgba)


def bounds(mask):
    x = np.flatnonzero(mask.any(axis=0))
    y = np.flatnonzero(mask.any(axis=1))
    if not x.size:
        raise ValueError("空前景或空分区，无法确定像素边界")
    return int(x[0]), int(y[0]), int(x[-1] + 1), int(y[-1] + 1)


def border(array):
    return np.concatenate((array[0], array[-1], array[1:-1, 0], array[1:-1, -1]))


def components(mask, minimum):
    labels, count = ndi.label(mask, np.ones((3, 3), bool))
    if count > 100_000:
        raise ValueError("分区过于破碎，请清理背景或标注连通遮罩")
    sizes = np.bincount(labels.ravel())
    for i, region in enumerate(ndi.find_objects(labels), 1):
        if sizes[i] >= minimum:
            y, x = region
            yield x.start, y.start, labels[region] == i


def foreground(rgba, manual):
    """Keep background gaps, including enclosed ones, unless there is material evidence."""
    alpha = rgba[:, :, 3]
    if manual is not None:
        return manual & (alpha >= 128), "人工前景 ∩ 可见像素"
    if np.mean(border(alpha) < 128) > .4:
        raw, method = alpha >= 128, "透明底，alpha ≥ 128"
    else:
        rgb = rgba[:, :, :3]
        rim = border(rgb).astype(np.int16)
        bg = np.median(rim, axis=0).astype(np.int16)
        noise = np.percentile(np.abs(rim - bg).max(axis=1), 75)
        if noise > 16:
            raise ValueError("边缘不是稳定的纯色底，请用 --front-mask 标注人物")

        def distance(color):
            delta = np.zeros(alpha.shape, np.int16)
            for c in range(3):
                np.maximum(delta, np.abs(rgb[:, :, c].astype(np.int16) - color[c]), out=delta)
            return delta

        delta = distance(bg)
        support = alpha >= 128
        method = "边界中位"
        # A matte around a different paper colour has a second, rectangular rim.
        # Demand evidence on all four sides; never treat a person's bounding box as paper.
        inside = support & (delta > max(2, noise + 2))
        if inside.any():
            l, t, r, b = bounds(inside)
            if l and t and r < alpha.shape[1] and b < len(alpha) and inside[t:b, l:r].mean() > .90:
                paper = rgb[t:b, l:r]
                inner = np.median(border(paper), axis=0).astype(np.int16)
                sides = (paper[0], paper[-1], paper[:, 0], paper[:, -1])
                if all((np.abs(side - inner).max(axis=1) <= 2).mean() > .90 for side in sides):
                    bg, method = inner, "外框内四边一致的纸底"
                    delta = distance(bg)
                    support[:t] = support[b:] = False
                    support[:, :l] = support[:, r:] = False
                    noise = np.percentile(border(delta[t:b, l:r]), 75)
        threshold = max(8, int(noise) + 6)
        raw = support & (delta > threshold)
        method += f" RGB {bg.tolist()}，至少一通道相差 > {threshold}"
        # Only restore enclosed islands with evidence of a different material.
        # Exact paper-colour gaps (including between locks) and alpha holes stay out.
        holes = ndi.binary_fill_holes(raw) & ~raw & support
        if holes.any():
            labels, count = ndi.label(holes)
            area = np.bincount(labels.ravel())
            different = np.bincount(labels[delta > noise + 2], minlength=count + 1)
            keep = different > area / 2
            keep[0] = False
            recovered = keep[labels]
            raw |= recovered
            method += f"，按底噪复核封闭浅色区，恢复 {int(recovered.sum())}px"
    labels, count = ndi.label(raw, np.ones((3, 3), bool))
    if not count:
        raise ValueError("未找到可见前景，请检查背景或 --front-mask")
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    main = int(areas.argmax())
    if np.count_nonzero(areas > .35 * areas[main]) > 1:
        raise ValueError("多个大块前景，请裁成单人或提供 --front-mask")
    return labels == main, method + "，取最大连通域"


def color_cells(pixels):
    r, g, b = (pixels.astype(np.int32) >> 4).T
    return r * 256 + g * 16 + b


def mode_color(pixels):
    """Anchor a colour family at the most frequent coarse sRGB cell, not an overall average."""
    index = color_cells(pixels)
    return np.median(pixels[index == np.bincount(index).argmax()], axis=0).astype(np.int16)


def family(pixels, seed):
    delta = pixels.astype(np.int16) - seed
    # Similarly tinted highlights and shadows may vary widely along the neutral axis.
    chroma = np.maximum(np.ptp(pixels, axis=-1), np.ptp(seed))
    return np.ptp(delta, axis=-1) <= np.maximum(36, chroma * .70)


def bands(rgb, zone, count, manual):
    """Fit 1-D luminance clusters. Every reported colour has a witness pixel in this zone."""
    y, x = np.nonzero(zone)
    pixels = rgb[y, x]
    if len(pixels) < 24:
        return []
    if not manual:
        keep = family(pixels, mode_color(pixels))
        if keep.mean() < .18 or keep.sum() < 24:
            return []
        pixels, y, x = pixels[keep], y[keep], x[keep]
    light = np.rint(pixels @ np.array([.2126, .7152, .0722])).astype(int)
    hist = np.bincount(light, minlength=256)
    levels = np.arange(256)
    centers = np.array([float(hist.argmax())])
    for _ in range(count - 1):
        distance = np.abs(levels[:, None] - centers).min(axis=1)
        new = int(np.argmax(hist * distance ** 2))
        if not hist[new] or distance[new] < 4:
            break
        centers = np.sort(np.append(centers, new))
        for _ in range(24):
            group = np.abs(levels[:, None] - centers).argmin(axis=1)
            weights = np.bincount(group, weights=hist, minlength=len(centers))
            refined = np.bincount(group, weights=hist * levels, minlength=len(centers)) / weights.clip(1)
            if np.allclose(centers, refined):
                break
            centers = refined[weights > 0]
    group = np.abs(levels[:, None] - centers).argmin(axis=1)[light]
    samples = []
    for i in range(len(centers)):
        ids = np.flatnonzero(group == i)
        if len(ids) < max(6, len(light) * (.012 if count == 2 else .02)):
            continue
        median = np.median(pixels[ids], axis=0)
        j = ids[np.sum((pixels[ids] - median) ** 2, axis=1).argmin()]
        samples.append(dict(srgb="#%02X%02X%02X" % tuple(pixels[j]), x=int(x[j]), y=int(y[j]),
                            luma=int(light[j]), pixels=len(ids)))
    return samples


def central_spans(mask, axis=None):
    """Half-open horizontal runs. Do not bridge dark gaps, arms, trailing hair or a tail."""
    spans = np.zeros((len(mask), 2), dtype=int)
    for y, row in enumerate(mask):
        runs = np.flatnonzero(np.diff(row, prepend=False, append=False)).reshape(-1, 2)
        if not len(runs):
            continue
        if axis is None:
            spans[y] = runs[(runs[:, 1] - runs[:, 0]).argmax()]
        else:
            hit = runs[(runs[:, 0] <= axis) & (axis < runs[:, 1])]
            if len(hit):
                spans[y] = hit[0]
    return spans.T


def centerline(mask, top, height):
    # Vote with head and torso runs, never with the full x bounding box.
    left, right = central_spans(mask[top + height // 20:top + height // 2])
    widths = right - left
    usable = (widths > height * .035) & (widths < height * .33)
    if not usable.any():
        usable = widths > 0
    if not usable.any():
        raise ValueError("无法得到中轴，请标注 --axis-x")
    return float(np.median((left[usable] + right[usable]) / 2))


def skirt_from_mask(mask, axis, height):
    x0, _, x1, _ = bounds(mask)
    occupancy = mask.sum(axis=1)
    valid = np.flatnonzero(occupancy >= max(4, occupancy.max() * .15))
    if not len(valid) or not x0 < axis < x1:
        return None
    waist, hem = int(valid[0]), int(valid[-1] + 1)
    if hem - waist < .04 * height or (valid.size / (hem - waist)) < .72:
        return None
    ys = valid[valid >= waist + (hem - waist) * 2 // 3]
    lower = mask[ys]
    left = lower.argmax(axis=1)
    right = mask.shape[1] - lower[:, ::-1].argmax(axis=1)
    i = int((right - left).argmax())
    if not left[i] < axis < right[i]:
        return None
    return waist, hem, int(ys[i]), int(left[i]), int(right[i])


def auto_skirt(rgb, mask, spans, axis, top, height):
    """Require a continuous flare, bilateral retreat and a supported lower edge."""
    left, right = spans
    k = max(1, round(height * .004))
    # Short side is only a rejection test. Width always comes from two observed edges.
    supported = np.maximum(0, 2 * np.minimum(axis - left, right - axis))
    width = ndi.median_filter(supported, size=2 * k + 1)
    head = width[top + round(.04 * height):top + round(.16 * height)]
    torso = width[top + round(.19 * height):top + round(.39 * height)]
    if not .04 < np.median(head) / height < .39 or np.mean(torso >= .055 * height) < .70:
        return None
    rows = np.arange(top + round(.40 * height), top + round(.94 * height))
    drop = width[rows - 2 * k] - width[rows + 2 * k]
    candidates = rows[(width[rows - 2 * k] >= height * .17) & (drop > height * .035)]
    if not len(candidates):
        return None
    # A colour seam at the narrow part helps locate the waist of a straight-sided bodice.
    radius = max(2, round(.032 * height))
    middle = rgb[:, max(0, int(axis) - radius):int(axis) + radius]
    tone = np.median(middle, axis=1)
    seam = np.abs(tone - np.roll(tone, 1, axis=0)).max(axis=1)
    loss = width[candidates - 2 * k] - width[candidates + 2 * k]
    for hem in candidates[np.argsort(-loss, kind="stable")]:
        hem = int(hem)
        # Refine to the largest actual edge change, not the filter window centre.
        window = slice(hem - 2 * k, hem + 2 * k + 1)
        hem += int(np.argmin(np.diff(width[window]))) + 1 - 2 * k
        start, end = top + round(.26 * height), min(top + round(.53 * height), hem - round(.07 * height))
        if end <= start:
            continue
        pre = slice(hem - 6 * k, hem - k)
        reach = float(np.median(width[pre]))
        if reach < .17 * height or np.median(right[pre] - left[pre]) > 1.32 * reach:
            continue
        # A fork between trouser legs also loses the centre run but not both outer edges.
        after = slice(hem + 2 * k, hem + 8 * k)
        strips = (slice(round(axis - .45 * reach), round(axis - .34 * reach)),
                  slice(round(axis + .34 * reach), round(axis + .45 * reach)))
        if any(mask[after, strip].mean() > .44 for strip in strips):
            continue
        possible = np.arange(start, end)
        possible = possible[(width[possible] > .055 * height) & (width[possible] < reach * .76)]
        if not len(possible):
            continue
        low = np.percentile(width[possible], 12)
        narrow = possible[width[possible] <= low + .009 * height]
        # Only a nearby seam counts: this rejects neckline and hip colour breaks.
        nearby = possible[(width[possible] <= low + .028 * height) &
                          (np.abs(possible - narrow[-1]) <= .065 * height)]
        peak = int(nearby[seam[nearby].argmax()])
        waist = peak if seam[peak] >= 16 else int(narrow[-1])
        body = width[waist:hem]
        third = max(1, len(body) // 3)
        if (np.mean(body > low * .70) < .92 or
                np.median(body[-third:]) < 1.16 * np.median(body[:third])):
            continue
        ys = np.arange(hem - third, hem)
        size = right[ys] - left[ys]
        valid = (size <= 1.24 * width[ys]) & (size <= reach * 1.24) & (size >= reach * .82)
        if valid.sum() < max(2, third // 5):
            continue
        # Choose a broad, stable, real row; a single stray point never defines the hem.
        target = np.percentile(size[valid], 96)
        y = int(ys[valid][np.argmin(np.abs(size[valid] - target))])
        return waist, hem, y, int(left[y]), int(right[y])
    return None


class Reader:
    def __init__(self, args):
        self.args = args
        rgba = raster(args.front)
        self.rgb = rgba[:, :, :3]
        self.masks = {}
        self.boxes = {key: getattr(args, key + "_box") for key in ("sleeve", "pin")}
        for key in ("front", "top", "skirt", "bottom", "trim", "sleeve", "pin"):
            path = getattr(args, key + "_mask")
            if path is not None:
                mask = raster(path, mask=True)
                if mask.shape != rgba.shape[:2] or not mask.any():
                    raise ValueError(f"--{key}-mask 必须与原图同尺寸且非空")
                self.masks[key] = mask
        self.fg, self.background = foreground(rgba, self.masks.get("front"))
        h, w = self.fg.shape
        x0, self.top, x1, self.sole = bounds(self.fg)
        self.H = self.sole - self.top
        area = int(self.fg.sum())
        if self.H < max(96, h * .15) or area < max(512, .003 * h * w, .018 * self.H ** 2):
            raise ValueError("前景过小，无法稳定量体，请裁去留白并使用高分辨率原图")
        if area > h * w * .94:
            raise ValueError("前景几乎占满画布，请检查背景和 --front-mask")
        for key, mask in self.masks.items():
            if (mask & self.fg).sum() < max(4, .5 * mask.sum()):
                raise ValueError(f"--{key}-mask 与可见人物重叠不足，请检查遮罩或补 --front-mask")
            mask &= self.fg
        other = "bottom" if args.kit else "skirt"
        if "top" in self.masks and other in self.masks and (self.masks["top"] & self.masks[other]).any():
            raise ValueError(f"--top-mask 与 --{other}-mask 不能重复标记同一可见像素")
        for key, boxes in self.boxes.items():
            if boxes and key in self.masks:
                raise ValueError(f"--{key}-mask 与 --{key}-box 请二选一")
            for x, y, r, b in boxes:
                if not (0 <= x <= r - 3 and r <= w and 0 <= y <= b - 3 and b <= h):
                    raise ValueError(f"--{key}-box 必须在原图内且至少 3×3 像素")
                if not self.fg[y:b, x:r].any():
                    raise ValueError(f"--{key}-box 未覆盖前景")
        self.axis = args.axis_x if args.axis_x is not None else centerline(self.fg, self.top, self.H)
        if not x0 < self.axis < x1:
            raise ValueError("中轴必须落在前景左右边界之间")
        self.left, self.right = central_spans(self.fg, self.axis)
        self.xx = np.arange(w)[None, :] + .5 - self.axis
        self.yy = (np.arange(h)[:, None] + .5 - self.top) / self.H
        self.core = (self.xx >= (self.left - self.axis)[:, None]) & (self.xx < (self.right - self.axis)[:, None])
        self.clear = ndi.binary_erosion(self.fg) & (rgba[:, :, 3] >= 240)
        # Use only this image: frequent head colours alone are not a hair mask. A path
        # back to the head is stronger evidence than similarity to the torso palette.
        head = self.clear & (self.yy < .165)
        hist = np.bincount(color_cells(self.rgb[head]), minlength=4096).reshape(16, 16, 16)
        common = ndi.uniform_filter(hist.astype(float), size=3, mode="constant").ravel() * 27
        self.head_like = np.zeros_like(self.fg)
        region = self.fg & (self.yy < .62)
        self.head_like[region] = common[color_cells(self.rgb[region])] > max(8, .035 * head.sum())
        self.hanging = ndi.binary_propagation(head & self.head_like, mask=self.head_like,
                                              structure=np.ones((3, 3), bool))
        self.assisted = bool(self.masks or any(self.boxes.values()) or args.axis_x is not None)
        self.mode = "assisted" if self.assisted else "auto"
        self.parameter = "ART_BASICS" if args.kit else "ART_FLAT"
        self.values, self.evidence, self.missing, self.notes = {}, {}, {}, []
        self.overlay = Image.new("RGB", (w, h), "gainsboro")
        layer = Image.fromarray(rgba)
        self.overlay.paste(layer, mask=layer.getchannel("A"))
        self.pen = ImageDraw.Draw(self.overlay)
        self.stroke = max(1, round(self.H / 700))
        self.line((self.axis, self.top, self.axis, self.sole), "axis", "cyan")
        if not self.top or self.sole == h:
            self.notes.append("前景触及图像上下边界；标尺仅覆盖可见部分，请核实头顶、鞋底是否完整。")

    def line(self, xy, text, color):
        self.pen.line(xy, fill=color, width=self.stroke)
        self.pen.text(xy[:2], text, fill=color, stroke_width=1, stroke_fill="black")

    def record(self, key, value, method, confidence, **facts):
        parent, dot, leaf = key.partition(".")
        if dot:
            self.values.setdefault(parent, {})[leaf] = value
        else:
            self.values[key] = value
        self.evidence[key] = dict(method=method, confidence=confidence, **facts)

    def palette(self, name, region):
        manual = name in self.masks
        zone = region & self.clear
        # A full skirt mask includes its decorative border geometrically, not chromatically.
        for key in ("pin", "trim", "top", "skirt", "bottom"):
            if key != name and key in self.masks and (key == "pin" or name != "trim"):
                zone &= ~self.masks[key]
        samples = bands(self.rgb, zone, 2 if self.args.kit else 3, manual)
        key = name if self.args.kit else "tones." + name
        reason = "可见分区或独立色阶不足；可标注 --" + name + "-mask"
        if not samples:
            self.missing[key] = reason
            if self.args.kit:
                self.missing[key + "_shadow"] = reason
            return
        source = "人工分区" if manual else "自动分区（可见候选）"
        confidence = "较高" if manual else "中"
        facts = dict(region_px=int(zone.sum()), box=bounds(zone), samples=samples)
        separated = all(b["luma"] - a["luma"] >= 6 for a, b in zip(samples, samples[1:]))
        if self.args.kit:
            use_pair = len(samples) == 2 and separated and samples[-1]["pixels"] >= .18 * zone.sum()
            main = samples[-1] if use_pair else max(samples, key=lambda item: item["pixels"])
            self.record(key, main["srgb"], source + "，主色", confidence, **facts)
            if use_pair:
                self.record(key + "_shadow", samples[0]["srgb"], source + "，暗色", confidence, **facts)
            else:
                self.missing[key + "_shadow"] = "未测到独立、占比足够的暗阶"
        elif len(samples) == 3 and separated:
            self.record(key, tuple(s["srgb"] for s in samples), source + "，暗中亮", confidence, **facts)
        else:
            self.missing[key] = reason + "。可见色样：" + " / ".join(s["srgb"] for s in samples)
        for s in samples:
            x, y = s["x"], s["y"]
            self.pen.ellipse((x - 4, y - 4, x + 4, y + 4), outline="lime", width=self.stroke)
        self.pen.text((samples[0]["x"] + 5, samples[0]["y"]), name, fill="lime", stroke_width=1, stroke_fill="black")

    def athletic(self):
        """Find two clothing bands separated from the exposed leg/face colour in this image."""
        zones = {name: np.zeros_like(self.fg) for name in ("top", "bottom")}
        legs = self.clear & (abs(self.xx) < self.H * .115) & (self.yy > .56) & (self.yy < .76)
        if legs.sum() >= 32 and not all(name in self.masks for name in zones):
            reference = mode_color(self.rgb[legs])
            core = self.clear & self.core & (abs(self.xx) < .06 * self.H)
            skin = np.zeros_like(core)
            skin[core] = np.abs(self.rgb[core].astype(np.int16) - reference).max(axis=1) < 36
            # Require independent support for the rejection colour above the garment.
            head = core & (self.yy < .18)
            if (head & skin).sum() > max(8, .03 * head.sum()):
                cloth = core & ~skin
                ratio = cloth.sum(axis=1) / core.sum(axis=1).clip(1)
                present = ndi.median_filter(ratio, size=2 * max(1, round(.005 * self.H)) + 1) > .55
                present &= (self.yy[:, 0] >= .16) & (self.yy[:, 0] < .56)
                edges = np.flatnonzero(np.diff(present, prepend=False, append=False)).reshape(-1, 2)
                for name, low, high in (("top", .16, .36), ("bottom", .36, .56)):
                    runs = [(int(a), int(b)) for a, b in edges if .024 <= (b - a) / self.H <= .22
                            and low < ((a + b) / 2 - self.top) / self.H < high]
                    if runs:
                        a, b = max(runs, key=lambda run: run[1] - run[0])
                        # Decide vertical extent on the torso, then include lateral cloth
                        # shadows of the same hue, never taking the surrounding hair/arms.
                        band = cloth[a:b]
                        if not band.any():
                            continue
                        probe = band & (abs(self.xx) < .035 * self.H)
                        seed = mode_color(self.rgb[a:b][probe if probe.sum() >= 24 else band])
                        sides = self.clear[a:b] & (abs(self.xx) < .104 * self.H) & ~self.head_like[a:b]
                        visible = band | sides
                        colors = self.rgb[a:b][visible]
                        delta = colors.astype(np.int16) - seed
                        # Side pixels may supply shadows, not replace the torso colour
                        # with a much lighter highlight, trim, or hair of the same hue.
                        keep = family(colors, seed) & (delta.max(axis=1) <= 24) & (delta.min(axis=1) >= -112)
                        zones[name][a:b][visible] = keep
                if not all(zone.any() for zone in zones.values()):
                    self.notes.append("未分清两条运动衣带；请核对可见肤色间隔或分别标上下装。")
        for name, zone in zones.items():
            self.palette(name, self.masks.get(name, zone))

    def trim(self, skirt, waist, hem):
        """Look for transverse material changes on both sides, not a single stripe or a leg."""
        region = skirt & self.clear & ~self.hanging
        result = np.zeros_like(region)
        if region.sum() < 48:
            return result
        delta = self.rgb[region].astype(np.int16) - mode_color(self.rgb[region])
        diff = np.zeros_like(region)
        diff[region] = (np.ptp(delta, axis=1) >= 45) | (np.abs(delta.mean(axis=1)) > 70)
        # A pale or dark border may share its colour with hair. Only reject a connected run.
        diff &= ~self.hanging
        depth = max(2, min(round((hem - waist) * .32), round(self.H * .083)))
        for rows in (slice(hem - depth, hem), slice(waist, waist + depth // 2)):
            count = region[rows].sum(axis=1)
            strip = diff[rows]
            left = (strip & (self.xx < 0)).sum(axis=1)
            right = strip.sum(axis=1) - left
            broad = (count > self.H * .07) & (np.minimum(left, right) >= .135 * count)
            if rows.stop == hem and broad.mean() >= .85:
                # Contrast can fill the entire bottom strip on a pale, multi-tier
                # flounce. Require a material break relative to the inner field,
                # not an arbitrary fill fraction. Exclude the central front slit.
                edge = np.zeros_like(region)
                edge[hem - max(3, depth // 2):hem] = True
                edge &= diff & (abs(self.xx) > .018*self.H) & (abs(self.xx) < .093*self.H)
                if all((edge & side).sum() > .00035*self.H**2 for side in (self.xx < 0, self.xx > 0)):
                    return edge
            if 1 < broad.sum() < .85 * len(broad):
                result[rows] = strip & broad[:, None]
                break
        return result

    def hem_transition(self, fit):
        """Two separated leg runs can reappear above side drapes or trailing ribbons.
        Use observed centre-face colours as a hypothesis, never an assumed skin tone.
        Reject it on long skirts, low contrast, or the absence of a paired transition.
        """
        waist, hem, _, left, right = fit
        if hem - waist > .45 * self.H:
            return fit
        face = self.clear & (self.yy > .090) & (self.yy < .156) & (abs(self.xx) < .025 * self.H)
        if face.sum() < 24:
            return fit
        tone = mode_color(self.rgb[face])
        lo = max(waist+1, hem-round(.095*self.H))
        hi = min(len(self.fg), hem + round(.055*self.H))
        delta = self.rgb[lo:hi].astype(np.int16) - tone
        same = (np.ptp(delta, axis=2) < 19) & (np.abs(delta).max(axis=2) < 37) & self.clear[lo:hi]
        # The two lateral strips must change from fabric to a matching material.
        # A single highlight in the skirt panel cannot supply this vote.
        side = (abs(self.xx) >= .017*self.H) & (abs(self.xx) <= .081*self.H)
        shares = [(same & side & gate).sum(1)/self.H for gate in (self.xx < 0, self.xx > 0)]
        signal = np.minimum(*shares)
        radius = max(2, round(.008*self.H))
        for i in range(radius, hem - lo - radius):
            if signal[i] < .026 or signal[i-radius:i].mean() > .012:
                continue
            if signal[i:i+radius].mean() < .031 or np.mean(signal[i:] > .025) < .46:
                continue
            edge = lo+i
            rows = np.arange(edge-(edge-waist)//3, edge)
            span = self.right[rows] - self.left[rows]
            drift = abs(self.right[rows] + self.left[rows] - 2*self.axis)
            keep = (span > .4*(right-left)) & (span <= 1.1*(right-left)) & (drift < .22*span)
            if keep.sum() < radius:
                continue
            k = np.argmin(abs(span[keep] - np.percentile(span[keep], 90)))
            at = int(rows[keep][k])
            self.notes.append(f"两侧独立露腿色带早于最外轮廓 {hem-edge}px，取主裙可见投影，复核侧垂片。")
            return waist, edge, at, int(self.left[at]), int(self.right[at])
        return fit

    def separate_hem(self, fit, skirt, trim):
        """If a bilateral border ends before the silhouette, check for visible cloth below it."""
        waist, hem, _, left, right = fit
        rows = np.flatnonzero(trim.any(axis=1))
        if not len(rows) or rows[-1] <= hem - (hem - waist) / 3:
            return fit
        edge = int(rows[-1] + 1)
        if hem - edge < .008 * self.H:
            return fit
        body = self.rgb[skirt & self.clear & ~trim]
        below = skirt[edge:hem] & self.clear[edge:hem]
        if len(body) < 24 or not below.any():
            return fit
        seed = mode_color(body)
        pixels = self.rgb[edge:hem][below]
        fabric = family(pixels, seed) & (np.abs(pixels - seed).max(axis=1) < 72)
        if fabric.mean() > .38:
            return fit
        ys = np.arange(edge - (edge - waist) // 3, edge)
        widths = self.right[ys] - self.left[ys]
        drift = np.abs(self.right[ys] + self.left[ys] - 2 * self.axis)
        keep = (drift < .21 * widths) & (widths > .72 * (right - left)) & (widths < 1.15 * (right - left))
        if keep.sum() < 3:
            return fit
        line = int(ys[keep][np.argmin(abs(widths[keep] - np.percentile(widths[keep], 93)))])
        self.notes.append(f"双侧饰带下方主布色中断，未将余下 {hem - edge}px 轮廓计入裙摆，请核实落饰。")
        return waist, edge, line, int(self.left[line]), int(self.right[line])

    def upper_only(self):
        """Without a waist seam, require a supported upper band and two separate lower legs."""
        empty = np.zeros_like(self.fg)
        legs = self.fg & (self.yy > .58) & (self.yy < .91) & (abs(self.xx) < .145 * self.H)
        left = (legs & (self.xx < 0)).sum(axis=1)
        right = legs.sum(axis=1) - left
        split = (np.minimum(left, right) > .012 * self.H) & (self.left == self.right)
        if split.sum() < .04 * self.H and (np.minimum(left, right) > .018 * self.H).sum() < .18 * self.H:
            return empty
        band = self.core & self.clear & (abs(self.xx) < .075 * self.H) & (self.yy > .18) & (self.yy < .36)
        cloth = band & ~self.hanging
        distinct = cloth & ~self.head_like
        if cloth.sum() < .005 * self.H ** 2 or distinct.sum() < .25 * band.sum():
            return empty
        # Follow the actual shirt colour to the sides/hem; do not invent extra levels
        # when the visible material is flat or contains only a single shadow tone.
        seed = mode_color(self.rgb[distinct])
        near = self.clear & (abs(self.xx) < .14 * self.H) & (self.yy > .15) & (self.yy < .49)
        colors = self.rgb[near]
        same = np.zeros_like(near)
        same[near] = (family(colors, seed) & (np.abs(colors - seed).max(axis=1) < 74)
                      & (np.ptp(colors.astype(np.int16) - seed, axis=1) < 24))
        cloth |= ndi.binary_propagation(cloth & same, mask=same & ~self.hanging)
        self.notes.append("未测裙装；仅选取不同于头区的躯干色带，不由其下缘推腰位。")
        return cloth

    def tiered_skirt(self, fit):
        """Refine an accepted flare only: buried waist, front panel, main field, border.
        Both halves must independently support three persistent material changes.
        A mere trouser fork or bright patch must never create a skirt fit.
        """
        waist, hem, line, left, right = fit
        k = max(2, round(.008 * self.H))
        radius = max(2, round(.032 * self.H))
        mid = int(self.axis)
        if mid < radius or mid + radius > self.rgb.shape[1]:
            return None
        start = self.top + round(.26 * self.H)
        stop = min(self.sole - k, hem + round(.095 * self.H))
        # Follow the broad curtain until the centre splits and both legs persist.
        width = self.right - self.left
        legs = self.fg[hem:stop] & (abs(self.xx) < .145 * self.H)
        side = [np.sum(legs & region, axis=1) for region in (self.xx < 0, self.xx > 0)]
        fork = (width[hem:stop] == 0) & (np.minimum(*side) > .012 * self.H)
        gaps = np.flatnonzero(np.diff(fork, prepend=False, append=False)).reshape(-1, 2)
        edge = next((hem + int(a) for a, b in gaps if b - a >= k), None)
        if edge is None or edge - waist < 8 * k:
            return None
        if edge > hem and np.mean(width[hem:edge] > 0) < .9:
            return None
        strip = self.rgb[:edge, mid-radius:mid+radius].reshape(edge, 2, radius, 3)
        tones = np.median(strip, axis=2)
        # Traverse the same central material upwards from the original narrow
        # cross-section. Smooth short ink lines, not the position of the seam.
        seed = np.median(tones[waist:waist+k], axis=0)
        delta = np.abs(tones - seed).max(axis=2)
        near = ndi.median_filter((delta < 56).all(axis=1), size=k | 1)
        runs = np.flatnonzero(np.diff(near, prepend=False, append=False)).reshape(-1, 2)
        panel = next(((int(a), int(b)) for a, b in runs if start <= a < waist - k and waist + k < b < edge - 4*k), None)
        if not panel:
            return None
        belt, split = panel
        if np.mean(width[belt:waist] > 2 * radius) < .92:
            return None
        # The lower border must be separately visible beneath the second fabric.
        field = np.median(tones[split+k:edge-2*k], axis=0)
        changed = (np.abs(tones - field).max(axis=2) > 56).all(axis=1)
        runs = np.flatnonzero(np.diff(ndi.median_filter(changed, size=k | 1),
                                      prepend=False, append=False)).reshape(-1, 2)
        border_y = next((int(a) for a, b in runs if a > split + 2*k and b >= edge - k and b-a >= k), None)
        if border_y is None or edge - border_y < 2 * k:
            return None
        for y in (belt, split, border_y):
            # Offset both windows to allow a curved edge to cross the two halves at
            # slightly different rows, still requiring contrast on each side.
            before = np.median(tones[y-2*k:y-k], axis=0)
            after = np.median(tones[y+k:y+2*k], axis=0)
            if np.any(np.abs(after - before).max(axis=1) < 56):
                return None
        # Recompute the broad witness on the full lower third (including trim).
        rows = np.arange(edge - (edge - belt) // 3, edge)
        drift = np.abs(self.right[rows] + self.left[rows] - 2 * self.axis)
        # The provisional fit can end partway down a curved hem. Use paired
        # support over the refined range, not that cropped width, as the scale.
        supported = width[rows] - drift
        paired = width[rows] <= 1.24 * supported
        if paired.sum() < max(k, len(rows) // 5):
            return None
        reach = np.percentile(supported[paired], 75)
        good = rows[paired & (width[rows] >= .82 * reach) & (width[rows] <= 1.24 * reach)]
        if len(good) < max(k, len(rows) // 5):
            return None
        line = int(good[np.argmin(abs(width[good] - np.percentile(width[good], 96)))])
        self.notes.append(f"双侧中央布色分层：腰口 y={belt}，前叠片至 y={split}，"
                          f"主裙至 y={border_y}，饰边至两腿分开 y={edge}；只量可见投影。")
        return (belt, edge, line, int(self.left[line]), int(self.right[line])), split, border_y

    def outfit(self):
        manual = "skirt" in self.masks
        if manual:
            fit = skirt_from_mask(self.masks["skirt"], self.axis, self.H)
        else:
            fit = auto_skirt(self.rgb, self.fg, (self.left, self.right), self.axis, self.top, self.H)
            if fit:
                fit = self.hem_transition(fit)
        tiers = self.tiered_skirt(fit) if fit and not self.assisted else None
        if tiers:
            fit, split, border_y = tiers
        upper = lower = trim = np.zeros_like(self.fg)
        if fit:
            waist, hem, line, left, right = fit
            lower = self.core & (abs(self.xx) < .45 * (right - left))
            lower[:waist] = False
            lower[hem:] = False
            if tiers:
                trim = lower.copy()
                trim[:border_y] = False
                lower[:split] = False
            elif "trim" not in self.masks:
                trim = self.trim(self.masks.get("skirt", lower), waist, hem)
                if not manual:
                    waist, hem, line, left, right = self.separate_hem(fit, lower, trim)
                    lower[hem:] = False
            method = "人工整裙遮罩" if manual else "自动连续扩摆及双侧收束"
            confidence = "较高" if manual else "中"
            self.record("waist_z", round((self.sole - waist) / self.H, 6), method, confidence, y=waist)
            self.record("skirt_length", round((hem - waist) / self.H, 6), method, confidence,
                        y0=waist, y1=hem)
            self.record("hem_width", round((right - left) / self.H, 6), method, confidence,
                        y=line, x0=left, x1=right)
            if tiers:
                self.evidence["skirt_length"].update(panel_end_y=split, border_start_y=border_y,
                    method="连续扩摆、双侧布色转折与下方分腿交叉复核")
                radius = round(.032 * self.H)
                for y, name in ((split, "panel"), (border_y, "border")):
                    self.line((self.axis - radius, y, self.axis + radius, y), name, "gold")
            self.line((left, waist, right, waist), "waist", "gold")
            self.line((left, line, right, line), "width", "gold")
            self.line((self.axis, waist, self.axis, hem), "length", "gold")
            upper = self.core & (abs(self.xx) < .073 * self.H) & (self.yy >= .18) & ~self.hanging
            upper[max(0, waist - round(.008 * self.H)):] = False
        else:
            for key in ("waist_z", "skirt_length", "hem_width"):
                self.missing[key] = "未确认完整腰口和双侧裙摆，勿将裤口或尾饰当裙摆；可标整裙 --skirt-mask"
            if "top" not in self.masks:
                upper = self.upper_only()
        upper = self.masks.get("top", upper)
        lower = self.masks.get("skirt", lower)
        trim = self.masks.get("trim", trim)
        if tiers:
            # A head-colour path may flood every pale fold, so keep the central
            # bodice for swatching. Retain the stricter mask for accessory search.
            bodice = self.core & (abs(self.xx) < .073 * self.H) & (self.yy >= .18)
            bodice[max(0, waist - round(.008 * self.H)):] = False
            self.palette("top", bodice)
        else:
            self.palette("top", upper)
        cloth = lower if manual else lower & ~self.hanging
        self.palette("skirt", cloth & ~trim)
        self.palette("trim", trim)
        self.sleeves(upper, waist if tiers else None)
        self.mounts(upper, lower)

    def selected(self, name, observations=None):
        if name in self.masks:
            return self.masks[name]
        result = np.zeros_like(self.fg)
        for x0, y0, x1, y1 in self.boxes[name]:
            self.pen.rectangle((x0, y0, x1 - 1, y1 - 1), outline="orange", width=self.stroke)
            view = self.rgb[y0:y1, x0:x1]
            fg = self.fg[y0:y1, x0:x1]
            h, w = fg.shape
            # A box specifies where to search, not the diameter or area. Prefer an isolated
            # silhouette, then try material contrast against the visible rim of the box.
            # Existing front-view segmentation can be selected without cutting it
            # at the box. A diagonal cuff or a cluster on a busy panel may have no
            # closed foreground contour inside the box even with ample free space.
            if observations is not None:
                candidates = []
                for plane in observations:
                    if not plane[y0:y1, x0:x1].any():
                        continue
                    for x, y, patch in components(plane, 12):
                        ph, pw = patch.shape
                        if max(x, x0) >= min(x+pw, x1) or max(y, y0) >= min(y+ph, y1):
                            continue
                        if name == "pin":
                            if not (x0 < x and y0 < y and x+pw < x1 and y+ph < y1):
                                continue
                            if not (.35 < pw / ph < 2.8 and patch.mean() > .24):
                                continue
                            score = patch.sum()
                            qx, qy = x+pw/2, y+ph/2
                        else:
                            if min(ph, pw) < .012*self.H:
                                continue
                            dt = ndi.distance_transform_edt(np.pad(patch, 1))
                            i, j = np.unravel_index(dt.argmax(), dt.shape)
                            score, qx, qy = dt[i, j]**2, x+j-1, y+i-1
                        if x0 <= qx < x1 and y0 <= qy < y1:
                            dist = math.hypot((qx-x0)/w-.5, (qy-y0)/h-.5)
                            candidates.append((score / (1+6*dist), x, y, patch))
                if candidates:
                    _, x, y, patch = max(candidates, key=lambda c: c[0])
                    result[y:y+patch.shape[0], x:x+patch.shape[1]] |= patch
                    continue
            choices = [fg]
            rim = border(view)[border(fg)]
            if len(rim) >= 4:
                diff = np.abs(view.astype(np.int16) - mode_color(rim)).max(axis=2)
                choices.append(fg & (diff >= 32))
            for candidate in choices:
                hits = []
                for x, y, patch in components(candidate, 6):
                    ph, pw = patch.shape
                    closed_x, closed_y = x > 0 and x + pw < w, y > 0 and y + ph < h
                    # Never let the short dimension of a clipped search window set the diameter.
                    across = (closed_x and pw <= ph) or (closed_y and ph <= pw)
                    if (closed_x and closed_y) or (name == "sleeve" and across):
                        d = math.hypot((x + pw / 2) / w - .5, (y + ph / 2) / h - .5)
                        hits.append((patch.sum() / (1 + 12 * d), x, y, patch))
                if hits:
                    _, x, y, patch = max(hits, key=lambda item: item[0])
                    result[y0 + y:y0 + y + patch.shape[0], x0 + x:x0 + x + patch.shape[1]] |= patch
                    break
            else:
                self.notes.append(f"{name} 框 {(x0, y0, x1, y1)} 内未见独立边界，请改用遮罩。")
        return result

    def sleeve_materials(self, upper, waist=None):
        # A separately observed waistband supplies a fabric witness even when the
        # head palette leaks into the bodice. Test the proximal arms independently
        # of the cuffs and hands; do not extend the sample through the skirt.
        if waist is not None:
            k = max(2, round(.008 * self.H))
            rows = slice(waist - 4*k, waist - k)
            core = self.clear[rows] & self.core[rows] & (abs(self.xx) < .032 * self.H)
            if core.sum() >= 24:
                seed = mode_color(self.rgb[rows][core])
                side = self.fg & (abs(self.xx) > .062 * self.H) & (self.yy > .18) & (self.yy < .355)
                same = np.zeros_like(side)
                same[side] = np.abs(self.rgb[side] - seed).max(axis=1) < 40
                yield ndi.binary_fill_holes(same) & side
        # Compare two independent hypotheses: same fabric as the bodice, or a colour
        # represented on both lateral arms. Long hair must not provide either vote.
        search = self.fg & (self.yy < .47)
        arms = search & (self.yy > .15) & (abs(self.xx) > .075 * self.H)
        # The front silhouette often fuses upper arms into the bodice. A core
        # exclusion here would discard the sleeves and leave only bare wrists.
        arms &= ~self.core | (self.yy < .37) | (abs(self.xx) > .12 * self.H)
        if not upper.any() or not arms.any():
            return
        sample = upper & self.clear & ~self.hanging
        seeds = [mode_color(self.rgb[sample])] if sample.sum() >= 24 else []
        detached = arms & self.clear & (~self.core | (self.yy < .36))
        # Long strands and bare forearms can also form a symmetric pair. Check
        # direct head-palette support even when ink breaks pixel connectivity.
        head = self.rgb[self.clear & (self.yy < .15)]
        torso = self.rgb[sample]
        votes = []
        for side in (self.xx < 0, self.xx > 0):
            cells = color_cells(self.rgb[detached & side])
            votes.append(np.bincount(cells, minlength=4096))
        both = np.minimum(*votes)
        colors = self.rgb[detached]
        cells = color_cells(colors)
        for cell in np.argsort(-both):
            if both[cell] < 12 or len(seeds) >= 9:
                break
            candidate = mode_color(colors[cells == cell])
            if all(np.max(np.abs(seed - candidate)) > 32 for seed in seeds):
                seeds.append(candidate)
        colors = self.rgb[search]
        for seed in seeds:
            if len(head):
                match = np.max(np.abs(head.astype(np.int16) - seed), axis=1) <= 24
                linked = (np.max(np.abs(torso.astype(np.int16) - seed), axis=1) <= 28).mean() if len(torso) else 0.
                if match.mean() > .045 and linked < 1.8 * match.mean():
                    continue
            material = np.zeros_like(search)
            material[search] = family(colors, seed) & (np.abs(colors - seed).max(axis=1) < 72)
            # Test connectivity *within this material*. A hair-coloured, independently
            # outlined sleeve must survive even if its hue occurs frequently on the head.
            rooted = ndi.binary_propagation(material & (self.yy < .145), mask=material,
                                            structure=np.ones((3, 3), bool))
            cloth = material & ~rooted & arms
            # A puff may meet a same-coloured cuff or shoulder cape. Restrict
            # the upper search to the actual arm area to avoid one long merged
            # component being mistaken for a full-length drape.
            yield ndi.binary_fill_holes(cloth) & arms
            proximal = cloth & (self.yy < .355)
            yield ndi.binary_fill_holes(proximal) & arms
            if len(torso) and (np.abs(torso - seed).max(axis=1) < 36).mean() >= .2:
                joined = self.fg & (abs(self.xx) > .062 * self.H) & (self.yy > .16) & (self.yy < .36)
                yield ndi.binary_fill_holes(material & ~rooted & joined) & joined

    def sections(self, region, manual):
        sections = []
        for x, y, patch in components(region, 12):
            h, w = patch.shape
            if not manual:
                if min(h, w) < .023 * self.H or h > .27 * self.H:
                    continue
                # A crop of the skirt flank, open into the lower skirt, is not a sleeve.
                if (self.yy[y + h - 1, 0] > .46 and self.core[y:y + h, x:x + w][patch].mean() > .65):
                    continue
            dt = ndi.distance_transform_edt(np.pad(patch, 1))
            i, j = np.unravel_index(dt.argmax(), dt.shape)
            d = min(float(2 * dt[i, j]), float(min(h, w)))
            if d >= 3 and (manual or .023 * self.H <= d <= .15 * self.H):
                cx, cy = int(x + j - 1), int(y + i - 1)
                sections.append(dict(x=cx, y=cy, diameter_px=round(d, 4),
                                     center_srgb="#%02X%02X%02X" % tuple(self.rgb[cy, cx])))
        return sections

    def sleeves(self, upper, waist=None):
        manual = "sleeve" in self.masks or bool(self.boxes["sleeve"])
        if manual:
            groups = list(self.sleeve_materials(upper)) if self.boxes["sleeve"] else None
            sections = self.sections(self.selected("sleeve", groups), True)
        else:
            pairs = []
            for region in self.sleeve_materials(upper, waist):
                items = self.sections(region, False)
                if waist is not None:
                    items = [s for s in items if s["y"] < waist]
                pairs.extend((a, b) for a in items for b in items if a["x"] < self.axis < b["x"]
                             and abs(a["y"] - b["y"]) <= .065 * self.H
                             and abs(a["x"] + b["x"] - 2 * self.axis) <= .095 * self.H
                             and .67 < a["diameter_px"] / b["diameter_px"] < 1.5)
            sections = max(pairs, key=lambda pair: sum(s["diameter_px"] for s in pair), default=[])
        if sections:
            value = float(np.median([s["diameter_px"] for s in sections]))
            source = "人工分区/框选" if manual else "自动双侧同色袖候选"
            self.record("sleeve_diameter", round(value / self.H, 6), source + "，可见内切直径中位",
                        "中" if manual else "低", sections=sections)
            for s in sections:
                x, y, r = s["x"], s["y"], s["diameter_px"] / 2
                self.pen.ellipse((x - r, y - r, x + r, y + r), outline="deepskyblue", width=self.stroke)
        else:
            self.missing["sleeve_diameter"] = "未确认袖片的独立横截面；可标 --sleeve-mask 或 --sleeve-box"

    def accent_planes(self, upper, skirt):
        # Work separately on the total contrast and the high-chroma core. A fine
        # metal edge can touch a much larger light fold without belonging to it.
        contrast, chromatic = np.zeros_like(self.fg), np.zeros_like(self.fg)
        for area in (upper, skirt & (self.yy < .58)):
            sample = area & self.clear
            if sample.sum() < 24:
                continue
            colors = self.rgb[sample].astype(np.int16)
            delta = colors - mode_color(colors)
            hue_shift = np.ptp(delta, axis=1)
            contrast[sample] |= (hue_shift >= 62) | (np.abs(delta.mean(axis=1)) > 85)
            chromatic[sample] |= (hue_shift >= 50) & (np.ptp(colors, axis=1) > 54)
        yield contrast
        yield ndi.binary_opening(chromatic, iterations=max(1, round(.001 * self.H)))

    def pin_centers(self, pieces, support, manual):
        for x, y, patch in components(pieces, 6 if manual else max(10, self.H ** 2 * .00005)):
            h, w = patch.shape
            if not manual:
                if not (.51 <= w / h <= 1.95 and patch.mean() >= .31 and max(h, w) <= self.H * .068):
                    continue
                # Contrast must persist against a ring of real fabric outside the antialiasing.
                k = max(1, round(self.H * .002))
                if x < k or y < k or x + w + k > self.fg.shape[1] or y + h + k > self.fg.shape[0]:
                    continue
                around = np.s_[y - k:y + h + k, x - k:x + w + k]
                pad = np.pad(patch, k)
                ring = ndi.binary_dilation(pad, iterations=k) & ~pad
                valid = support[around]
                if valid[ring].mean() < .89:
                    continue
                colors = self.rgb[around]
                contrast = abs(np.median(colors[pad], axis=0) - np.median(colors[ring & valid], axis=0))
                if contrast.max() < 36:
                    continue
            rows, cols = np.nonzero(patch)
            yield float(y + rows.mean() + .5), float(x + cols.mean() + .5), len(rows)

    def mounts(self, upper, skirt):
        manual = "pin" in self.masks or bool(self.boxes["pin"])
        support = (upper | skirt) & self.clear
        if manual:
            groups = list(self.accent_planes(upper, skirt)) if self.boxes["pin"] else None
            found = list(self.pin_centers(self.selected("pin", groups), support, True))
        else:
            found = []
            candidates = [item for plane in self.accent_planes(upper, skirt)
                          for item in self.pin_centers(plane, support, False)]
            for y, x, area in sorted(candidates, key=lambda item: -item[2]):
                if any(math.hypot(x - u, y - v) <= math.sqrt(n / math.pi) for v, u, n in found):
                    continue
                found.append((y, x, area))
            pairs = [(y, x, n) for y, x, n in found if any(
                (u - self.axis) * (x - self.axis) < 0 and abs(y - v) < .032 * self.H
                and abs(x + u - 2 * self.axis) < .04 * self.H and .5 < n / m < 2
                for v, u, m in found)]
            if pairs:
                self.notes.append("检测到外观近似对称的独立色块，左右分别量取，未镜像补点。")
                found = [item for item in found if item in pairs or item[2] > .0002 * self.H ** 2]
            if len(found) > 12:
                self.notes.append("重复小色块过多，可能是纹样；未自动登记挂点。")
                found = []
        for i, (y, x, area) in enumerate(sorted(found), 1):
            name = f"pin_{i:02d}"
            r = math.sqrt(area / math.pi)
            value = tuple(round(a / self.H, 6) for a in (x - self.axis, self.sole - y, r))
            source = "人工分区/框选" if manual else "自动闭合对比色块，可能是印花"
            self.record("mounts." + name, value, source + "，质心与等面积半径", "中" if manual else "低",
                        x=x, y=y, area_px=area)
            self.pen.ellipse((x - r, y - r, x + r, y + r), outline="magenta", width=self.stroke)
            self.line((x, y, x + r, y), name, "magenta")
        if not found:
            self.missing["mounts"] = "未确认独立饰品；可在任意位置标 --pin-mask 或 --pin-box"

    def results(self):
        if self.args.kit:
            self.athletic()
        else:
            self.outfit()
        section = "basics" if self.args.kit else "flat"
        axis = "人工指定" if self.args.axis_x is not None else "头身主截段中点中位"
        frame = dict(image_px=self.overlay.size, top=self.top, sole=self.sole, height=self.H,
                     axis_x=self.axis, axis_method=axis, foreground=self.background)
        report = dict(mode=self.mode, parameter=self.parameter, values=self.values, frame=frame,
                      front=str(self.args.front), masks={key: str(getattr(self.args, key + "_mask"))
                                                       for key in self.masks}, boxes=self.boxes,
                      evidence=self.evidence, missing=self.missing, notes=self.notes)
        lines = ["# 正视衣装测量", "", f"<!-- measure: {self.mode} -->", "",
                 "人工辅助（整份不得算作自动来源）" if self.assisted else "仅用原图自动测量，需人工核对候选。",
                 "", f'将下段粘贴到 `character.py` 顶层，在 `parameters()` 显式登记 `"{section}": {self.parameter},`。',
                 "已有同名表时只合并实测键，保留其他键（特别是 `cut`）、子项及原有绑定。空表无需粘贴。",
                 "", "```python", self.parameter + " = " + pformat(self.values, width=94, sort_dicts=False),
                 "```", "", "## 读数与限制", "",
                 f"- {self.background}；可见高 {self.H}px，顶边 {self.top}、底边 {self.sole}，中轴 x={self.axis:g}（{axis}）。",
                 "- 原点在左上，框右下不含；像素中心加半格。可见总高为 1，鞋底 z=0，顶端 z=1，画面右侧 x 为正。",
                 "- 只量正面投影，不推测遮挡、深度、固有色或未测裁口。非正交、弯腰、截断、头饰及长发会影响标尺。",
                 "- 颜色为 sRGB 原图实采（无配置按 sRGB），剔除前景边缘和半透明像素。按区内亮度分组，取靠近组中位的实像素。",
                 "- 置信度是可见性和分区依据的定性等级，不是概率。`measurements.json` 逐项给出像素证据及辅助输入。",
                 "- `overlay.png`：青线为中轴，绿圈为候选采样点。"]
        if not self.args.kit:
            lines += ["- 金线为腰位、腰至主摆下缘投影长度与下三分之一的宽截面；不计离散尾饰。蓝圈为可见袖片最大内切圆。",
                      "- 紫圈为挂点 (x, z, r)，r 是可见面积的等效圆半径；自动仅搜前胸及腰旁，印花、亮斑可能误识，需逐个复核。",
                      "- 橙框为人工定位窗，不是尺寸。三段色按暗、中、亮排列。"]
        lines += ["", "## 已测", ""]
        lines += [f'- `{key}`：{item["method"]}（{item["confidence"]}）' for key, item in self.evidence.items()] or ["- 无"]
        lines += ["", "## 缺测与复核", ""]
        lines += ([f"- `{key}`：{reason}" for key, reason in self.missing.items()] +
                  ["- " + note for note in self.notes]) or ["- 未列出缺项；仍须对照原图复核。"]
        return report, "\n".join(lines) + "\n"


def run(args):
    if args.kit and (args.skirt_mask or args.trim_mask or args.sleeve_mask or args.pin_mask or
                     args.sleeve_box or args.pin_box):
        raise ValueError("--kit 只接受前景、上衣、下装遮罩与中轴辅助")
    if not args.kit and args.bottom_mask:
        raise ValueError("--bottom-mask 仅用于 --kit")
    if args.out.exists() and not args.out.is_dir():
        raise ValueError(f"--out 需要文件夹，拒绝改写文件：{args.out}")
    targets = [args.out / name for name in ("plate.md", "measurements.json", "overlay.png")]
    for target in targets:
        if target.exists() or target.is_symlink():
            raise ValueError(f"拒绝覆盖已有文件或链接，请换输出目录：{target}")
    reader = Reader(args)
    report, plate = reader.results()
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    png = BytesIO()
    reader.overlay.save(png, format="PNG")
    args.out.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also rejects races, aliases and hard links to any input/source.
    for target, content in zip(targets, (plate.encode(), data.encode(), png.getvalue())):
        with target.open("xb") as stream:
            stream.write(content)
    print(f"{reader.mode} {reader.parameter}: {len(reader.evidence)} measured, "
          f"{len(reader.missing)} missing; {targets[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--front", required=True, type=Path, help="单幅、透明底或纯色底全身图")
    parser.add_argument("--out", required=True, type=Path, help="输出文件夹；不覆盖已有工单")
    parser.add_argument("--kit", action="store_true", help="只提取运动层上下装主色和暗色")
    parser.add_argument("--axis-x", type=float, help="人工校正的中轴，原图横向像素")
    for key, label in (("front", "完整前景"), ("top", "上衣"), ("skirt", "整裙"), ("trim", "滚边"),
                       ("bottom", "运动下装（仅 --kit）"), ("sleeve", "袖片"), ("pin", "饰品")):
        parser.add_argument(f"--{key}-mask", type=Path, help=label + "同尺寸遮罩；有透明底取 alpha，否则取灰度 ≥ 128")
    for key in ("sleeve", "pin"):
        parser.add_argument(f"--{key}-box", type=int, nargs=4, action="append", default=[],
                            metavar=("X0", "Y0", "X1", "Y1"), help="可重复；每框一件，保留边界外余量")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, Image.DecompressionBombError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
