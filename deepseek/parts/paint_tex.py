"""Two cuts of the same skirt. UV.v grows towards the floor, hence PNG row 0 is the hem.

Single atlas: sRGB warp + reserved yarn coverage in A; one linear relief plate.
Metric needlework lives only in the three embroidered patches, not a full-float canvas.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from . import embroidery, skirt

if TYPE_CHECKING:
    import bpy


_WIDTH, _HEIGHT = 6144, 5760
# First row, number of rows, finished arc and average drop in mm, light / shade.
# Both horizontal edges of the satin are the rear centre. Guard rows isolate the
# two UV charts for cubic filtering without changing the artist-facing UVs.
_CUTS = {
    "satin":   (32, 2112, 2430., 771., "#6279AF", "#455787"),
    "brocade": (2208, 3520, 890., 690., "#3E4066", "#2A2D51"),
}
_SPAN = 4.5


def _byte(a):
    return np.clip(a + .5, 0., 255.).astype(np.uint8)


def _welt(rgb, relief, distance, run):
    """Pressed edge and a slightly sunk, interrupted row of backstitches."""
    q = distance - 4.2
    phase = run * (2*np.pi / 3.375) + .27 * np.sin(run * (2*np.pi / 27.))
    stitch = np.exp(-(q/.38)**2) * np.clip(1.4 + 2.4*np.cos(phase), 0., 1.)
    flute = np.exp(-(q/1.05)**2)
    ridge = np.exp(-((distance - 2.)/1.36)**2)
    lift = .085*ridge - .12*flute + .16*stitch - .14*np.exp(-distance/1.1)
    rgb *= (1. + lift)[..., None]
    relief += .18*ridge - .105*flute + .14*stitch


def _gold(rgb, relief, metal, signed, along, radius, pixel, cover):
    """Cross-section of a laid double twist: a warm flank and a pale crest."""
    t = np.clip(signed/radius, -1., 1.)
    dome = np.sqrt(1. - t*t)
    a = np.clip((radius - np.abs(signed))/pixel + .5, 0., 1.) * cover
    ply = np.sin(along * (2*np.pi/1.35) + 2.65*t)
    glint = 6. * np.cos(along*(2*np.pi/54.)) + 4.6*ply + 26.*(dome-.78) + 13.*t
    for i, tint in enumerate((218., 184., 158.)):
        rgb[..., i] += (tint + glint - rgb[..., i]) * a
    relief += a * (.2 + .30*radius*dome + .035*ply - relief)
    np.maximum(metal, a, out=metal)


@lru_cache(maxsize=2)
def _dye_chart(kind):
    """低频染色沿纸样的褶脊走。只采一次物理褶深，不逐像素重算裙撑。"""
    blue = kind == "satin"
    u, v = np.meshgrid(np.linspace(0., 1., 769 if blue else 385), np.linspace(0., 1., 161))
    if blue:
        a = (u-.5)*skirt.TAU
        z = skirt.WAIST - v*(skirt.WAIST-skirt.Bell.hem(a))
        depth = skirt._fold(a, z)
    else:
        # 两侧共享一幅织锦，只染共通的缓褶。斜拉出的独立回折仍由几何受光。
        f, r = skirt.Bell.front(v), np.pi-skirt.Bell.rear(v)
        angle = f + (r-f)*u
        depth = np.zeros_like(u)
        for a in (angle, -angle):
            z = (1.-v)*(skirt.WAIST-.0025) + v*skirt._outer_tip(a)
            depth += .5*(skirt._fold(a, z) + .65*skirt._swag(a, z))
    # 起伏较缓的一侧晕开，谷底压色；不把其它衣物的投影烘进织物。
    slope = np.gradient(depth, axis=1)*(depth.shape[1]-1)*1000./_CUTS[kind][2]
    tint = .143*np.tanh(depth/.012) + .051*np.tanh(slope/.35)
    if blue:
        # 跨过后中缝时，导数也要从同一圈经线的两侧取样。
        tint[:, 0] = tint[:, -1] = .5*(tint[:, 0]+tint[:, -1])
    return tint.astype(np.float32)


def _dye(kind, u, rise):
    chart = _dye_chart(kind)

    def span(t, count):
        q = np.clip(t, 0., 1.) * (count-1)
        i = np.minimum(q.astype(np.int32), count-2)
        return i, q-i.astype(np.float32)

    i, a = span(u, chart.shape[1])
    j, b = span(1.-rise, chart.shape[0])
    lo = chart[j, i]*(1.-a) + chart[j, i+1]*a
    hi = chart[j+1, i]*(1.-a) + chart[j+1, i+1]*a
    return lo*(1.-b) + hi*b


def _brush(kind, u, rise):
    """主褶上收笔的窄亮面与透色暗面，随经纱弯折，不靠镜头或光源定位。"""
    pool = _dye(kind, u, rise)
    if kind == "satin":
        # 中心软绉往两侧腰缝收。两次转折长度、角度和虚实不同。
        a = (u-.5)*skirt.TAU
        arc = np.sqrt(a*a+.00045)
        for y, pitch, width, ink in ((.215, .44, .030, .114), (.36, .34, .021, .072)):
            band = (rise-y-pitch*arc+.021*a)/width
            weight = np.clip((.525-arc)/.27, 0., 1.)
            pool += ink*weight*(.52*np.exp(-((band+.82)/1.14)**2) - np.exp(-((band-.25)/.70)**2))
    else:
        # 两条襟边压住长暗折；向侧摆发散时，分出一笔短的反光。
        t = 1.-rise
        for root, slip, end, width, ink in ((.110, -.054, .19, .016, .130),
                                           (.175, .092, .37, .029, .085),
                                           (.516, -.115, .08, .022, .098),
                                           (.747, .062, .30, .031, .122),
                                           (.902, .051, .12, .017, .096)):
            lane = root + slip*t + .014*np.sin(4.*t+root*5.)
            d = (u-lane)/(width*(.47+t))
            brush = .65*np.exp(-((d+.86)/1.07)**2) - np.exp(-((d-.45)/.70)**2)
            pool += ink*brush*np.clip((t-end)*5., 0., 1.)
    return pool


def _band(kind, x, y):
    """Dye the hanging cloth in small strips, in global (unbroken) coordinates."""
    _, rows, arc, drop, light, _ = _CUTS[kind]
    blue = kind == "satin"
    u, rise = x / arc, y / drop
    a = u * (2*np.pi)
    # Low-amplitude bias in the warp. The large moving pleats and their shadows
    # belong to the actual cloth; do not paint cast shadows of the apron here.
    turn = a * (19. if blue else 7.) + .38*np.sin(3*a) + .24*np.sin(6*rise + 4*a)
    fold = np.cos(turn) - .26*np.cos(2.*turn + .48)
    gather = np.sin(3.*turn + 1.32*np.sin(a*5.) + 3.*rise)
    pool = _brush(kind, u, rise)
    pool += .027*np.sin(3*a + 2*rise) + .031*fold + .024*gather*rise**3
    pool += .054*(.45-rise) - .049*rise**7 + .005*np.sin(8.*turn + 32.*rise)
    tint = np.asarray(tuple(bytes.fromhex(light[1:])), dtype=np.float32)
    rgb = (1. + pool[..., None]) * tint
    rgb[..., 2] += 2.4*np.sin(a*5. - 3.*rise)
    relief = .045*fold + .071*gather*rise**4
    metal = np.zeros_like(relief)
    px, py = arc / _WIDTH, drop / rows
    if blue:
        # Half a repeat at both ends: no doubled stripe at the rear join.
        pitch = arc / 106.
        d = (x % pitch) - pitch*.5
        warp = np.clip((.74 - np.abs(d))/px + .5, 0., 1.)
        highlight = warp * (.78 + .06*fold + .37*pool - .13*rise)
        rgb += highlight[..., None] * np.array((68., 77., 70.), np.float32)
        relief += .073*warp - .038*np.exp(-((d-1.)/.56)**2)
        centre = np.minimum(x, arc - x)
        # Underlap the actual .55 / .37 rad windows by several mm. The front and
        # back centre lines are inside continuous courses, not two painted halves.
        cover = np.clip(np.maximum(151.-centre, centre-(arc*.5-221.)) / 2., 0., 1.)
        signed, along, thick = y-31., x, 1.60
    else:
        # The cut becomes narrower towards the waist. Compensate both the turn-
        # under and the width of the vertical welt, not the position of the vine.
        edge = np.minimum(x, arc - x)
        ratio = 1. + 1.37*np.maximum((y-38.)/(drop-38.), 0.)**1.6
        inward = edge/ratio
        _welt(rgb, relief, inward, y)
        across = 1.26/.81
        long = (inward - 12.5) * across
        # One mitred rail runs up the slit. Only the narrow companion dies into it.
        signed = np.minimum(y-31., long)
        along = np.where(y-31. < long, x, y)
        thick, cover = 1.26, 1.
        vertical = np.where(y-31. < long, py, px*across/ratio)
        _gold(rgb, relief, metal, signed, along, thick, vertical, cover)
        cover = np.clip((long-.50)/px, 0., 1.)
    if y[0, 0] < 44.:
        _welt(rgb, relief, y, x)
        if blue:
            _gold(rgb, relief, metal, signed, along, thick, py, cover)
        _gold(rgb, relief, metal, y-38., x, .53 if blue else .50, py, cover)
    return rgb, relief, metal


def _embroider(pic, height, kind):
    from scipy.ndimage import gaussian_filter

    _, rows, _, drop, *_ = _CUTS[kind]
    for ix, s in embroidery.borders(kind, _WIDTH, rows, drop):
        # Sheet.rgb is already premultiplied by yarn coverage. A second multiply
        # eats the fine tapered ends. Offset only the tiny shadow, never its mask.
        view = (slice(0, s.h), ix)
        patch = pic[view]
        yarn, raised = s.a[::-1], s.hs[::-1] * 1000.
        near = gaussian_filter(raised, (.64*rows/drop, .00064/s.dx), mode="nearest")
        shadow = np.roll(near, (-round(.50*rows/drop), round(.00034/s.dx)), (0, 1))
        shade = (1. - .29*np.minimum(1., 1.6*shadow + near)) * (1. - yarn)
        for i in range(3):
            patch[..., i] = _byte(patch[..., i] * shade + 255.*s.rgb[::-1, :, i])
        patch[..., 3] = _byte(patch[..., 3] * (1. - yarn))
        pic[view] = patch
        height[view] = _byte(height[view] + (raised - .08*near) * (255. / _SPAN))


def _atlas():
    colour = np.empty((_HEIGHT, _WIDTH, 4), dtype=np.uint8)
    bump = np.empty((_HEIGHT, _WIDTH), dtype=np.uint8)
    for kind, (top, rows, arc, drop, *_) in _CUTS.items():
        x = (np.arange(_WIDTH, dtype=np.float32)[None, :] + .5) * (arc / _WIDTH)
        hem = top + rows
        for j in range(0, rows, 64):
            k = min(j + 64, rows)
            y = (np.arange(j, k, dtype=np.float32)[:, None] + .5) * (drop / rows)
            rgb, relief, metal = _band(kind, x, y)
            out = slice(top+j, top+k)
            colour[out, :, :3] = _byte(rgb)
            colour[out, :, 3] = _byte(255.*(1. - metal))
            bump[out] = _byte(127.5 + (255./_SPAN) * relief)
        _embroider(colour[top:hem], bump[top:hem], kind)
        for image in (colour, bump):
            # One sewn course crosses the back seam. Match its two half texels
            # as well for viewers using clamped rather than repeating samples.
            if kind == "satin":
                seam = _byte(.5*image[top:hem, 0] + .5*image[top:hem, -1])
                image[top:hem, 0] = image[top:hem, -1] = seam
            image[top-32:top] = image[top]
            image[hem:hem+32] = image[hem-1]
    return colour, bump


def _plates(directory):
    from PIL import Image
    from common import stitch

    src = stitch.sources(__file__, skirt.__file__, embroidery.__file__, stitch.__file__)
    key = hashlib.md5(src.encode()).hexdigest()[:12]
    paths = tuple(directory / f"tide_skirt_{key}_{tag}.png" for tag in ("thread", "lift"))
    if not all(p.is_file() for p in paths):
        directory.mkdir(parents=True, exist_ok=True)
        for path, image in zip(paths, _atlas(), strict=True):
            temp = path.with_suffix(f".{os.getpid()}.tmp.png")
            Image.fromarray(image).save(temp, compress_level=3)
            os.replace(temp, path)
    return tuple(str(p) for p in paths)


def material(kind: Literal["satin", "brocade"]) -> bpy.types.Material:
    """Native entry. Both panels share two packed images and use the mesh UV layer."""
    if kind not in _CUTS:
        raise ValueError(f"Unknown skirt panel: {kind!r}")
    from common.runtime import NATIVE
    if not NATIVE:
        raise RuntimeError("Skirt materials require the native authoring host")

    import bpy
    from common import bl, toon
    from common.paths import ROOT

    name = "tide_skirt_" + kind
    if existing := bl.find(bpy.data.materials, name):
        return existing
    base_path, lift_path = _plates(Path(ROOT) / "tide_skirt")
    top, rows, _, _, base, dark = _CUTS[kind]
    blue = kind == "satin"
    ratio = tuple(y/x for x, y in zip(toon.lin(base)[:3], toon.lin(dark)[:3], strict=True))
    tones = toon.Tones(half=(.17, .50), deep=(.35, (.78, .78, .92)), contact=.21, hug=.12)
    mat = toon.toon(name, base, dark, image=base_path, mult=ratio, threshold=.071,
                    cast=.76, rim=.54, tones=tones, rim_depth=.009, spec_col="#FFE9CE", spec_size=.965)
    nt = bl.tree(mat)
    b = toon.Builder(nt)
    g = nt.nodes["TOON"]
    pigment = bl.source(g.inputs["Base"])
    dyed = bl.source(g.inputs["Shade"])
    tex = pigment.node
    tex.image.alpha_mode = "CHANNEL_PACKED"
    uv = b.sep(bl.source(tex.inputs[0]))
    chart = b.xyz(uv[0], b.math("MULTIPLY_ADD", uv[1], rows / _HEIGHT, 1.-(top+rows)/_HEIGHT))
    b.link(chart, tex.inputs[0])
    # In shade the gold yarn warms towards copper rather than multiplying by blue.
    gold = b.math("SUBTRACT", 1., tex.outputs["Alpha"], clamp=True)
    copper = b.mix(1., pigment, (.49, .355, .375, 1.), "MULTIPLY")
    b.link(b.mix(gold, dyed, copper), g.inputs["Shade"])
    b.link(b.math("MULTIPLY", gold, .13), g.inputs["Spec"])
    toon.finish(mat, toon.Matter(thread=.084, pitch=.00048, grain=.014, grain_size=.00082,
                                 form=.18, soft=.029, pen=.035, occ=.23, fuzz=.022, trans=.025, relief=.43))
    toon.silk(mat, wide=None, broad=.093 if blue else .058, narrow=.067 if blue else .039,
              shade=.28, thread=.18, wave=.035, band=.075, flat=.68)
    mat["silk"] = 1
    im = bpy.data.images.load(lift_path, check_existing=True)
    bl.setup(im.colorspace_settings, name="Non-Color")
    lift = b.n("ShaderNodeTexImage", image=im, interpolation="Cubic")
    b.link(chart, lift.inputs[0])
    bump = b.n("ShaderNodeBump")
    pixel = b.math("MULTIPLY", b.n("ShaderNodeCameraData").outputs["View Distance"], b.prop("pxk"))
    b.link(b.ramp(pixel, .00042, .00195, .29, .072), bump.inputs["Strength"])
    b.set(bump.inputs["Distance"], _SPAN*.001)
    b.link(lift.outputs[0], bump.inputs["Height"])
    b.link(bump.outputs["Normal"], g.inputs["Normal"])
    return mat
