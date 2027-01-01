"""Directional skin shadow in rest-face UV; the asymmetric painting never flips."""
from __future__ import annotations

from itertools import pairwise
import math
from pathlib import Path
from typing import TYPE_CHECKING, Final

from common.design import value
from common.kinds import U8
from common.paths import ROOT

import numpy as np

if TYPE_CHECKING:
    from common import toon

    import bpy

TEX: Final[str] = (Path(ROOT) / "face" / "tex").as_posix()
SIZE: Final[int] = 512
# (height from EYE_Z, half width), mm in head.uv_u space. This is the *inset*
# shadow contour, not the silhouette. Round the cheek, tuck under it into the jaw,
# and extend past both poles so a clamped lookup cannot create a horizontal seam.
_CONTOUR: Final = value("skin_v8", "contour")
# Fractions of a half turn. Offset the soft transition slightly away from the
# centreline at 90 degrees; the little triangle on the nose is already painted.
SOFT: Final = value("skin_v8", "soft")


def threshold_map(bounds: tuple[float, float, float, float]) -> U8:
    """Twice the far-side turn threshold. 1 on the midline, ~.32 at the inset.

    Measure signed Euclidean distance to the nearest point of the cheek/jaw
    polyline, then normalise by the medial distance on each scanline. PNG row
    zero is at the top of the portrait. Mirror pixels, not the face painting.
    """
    x0, y0, x1, y1 = bounds
    if x1 <= 0 or x0 != -x1 or y0 >= y1:
        raise ValueError("脸部阴影画布须以中线对称，且具有正宽高")
    if len(_CONTOUR) < 2 or any(a[0] >= b[0] for a, b in pairwise(_CONTOUR)):
        raise ValueError("脸部阴影轮廓至少有两个点，且高度须严格递增")
    if any(width <= (x1 - x0) / (2 * SIZE) for _, width in _CONTOUR):
        raise ValueError("脸部阴影轮廓半宽须超过中心像素")
    x = (np.arange(SIZE // 2) + 0.5) * ((x1 - x0) / SIZE)
    y = y1 - (np.arange(SIZE)[:, None] + 0.5) * ((y1 - y0) / SIZE)
    d2 = np.full((SIZE, SIZE // 2), np.inf)
    for (v0, u0), (v1, u1) in pairwise(_CONTOUR):
        dx, dy = u1 - u0, v1 - v0
        t = np.clip(((x - u0) * dx + (y - v0) * dy) / (dx * dx + dy * dy), 0, 1)
        d2 = np.minimum(d2, (x - u0 - t * dx) ** 2 + (y - v0 - t * dy) ** 2)
    levels, widths = zip(*_CONTOUR)
    d = np.sqrt(d2) * np.sign(np.interp(y, levels, widths) - x)
    half = np.rint(255 * np.clip(0.32 + 0.68 * d / d[:, :1], 0.095, 1)).astype(np.uint8)
    grey = np.concatenate((half[:, ::-1], half), axis=1)
    return np.repeat(grey[..., None], 3, axis=2)


def skin_lut(ratio: tuple[float, float, float]) -> U8:
    """Linear RGB multipliers, lit to shade. Hold red longer across the terminator;
    endpoints are the untouched painting and the configured shadow hue.
    """
    t = np.linspace(0.0, 1.0, 256)[:, None]
    loss = t + t * (1 - t) * np.asarray(value("skin_v8", "loss"))
    row = 1.0 - loss * (1.0 - np.asarray(ratio))
    return np.rint(255 * np.clip(row[None], 0, 1)).astype(np.uint8)


def textures() -> tuple[str, str]:
    """Deterministic offline bake; use the same atomic writer as FACE/GLOW."""
    from common import face, facedraw

    return (
        face.save_png(f"{TEX}/face_sdf_{SIZE}.png", threshold_map(facedraw.FULL)),
        face.save_png(f"{TEX}/skin_lut.png", skin_lut(facedraw.RATIO)),
    )


def _output_group() -> bpy.types.ShaderNodeTree:
    """Keep the key/shade tints and level, but do not evaluate N.L again.

    Other parts (including ears) still use OpusToonFace. The portrait stage has
    a separate fringe shadow; do not add a second fringe or geometric nose plane.
    """
    from common import toon
    from common.bl import find, plug, shader_group

    import bpy

    name = "OpusSkinSDF"
    if isinstance(old := find(bpy.data.node_groups, name), bpy.types.ShaderNodeTree):
        return old
    group = shader_group(name)
    _ = plug(group, "Base", "NodeSocketColor")
    _ = plug(group, "Skin Tint", "NodeSocketColor")
    _ = plug(group, "Shadow", "NodeSocketFloat")
    _ = plug(group, "Shader", "NodeSocketShader", "OUTPUT")
    _ = plug(group, "Lit", "NodeSocketFloat", "OUTPUT")
    b = toon.Builder(group)
    src = b.n("NodeGroupInput").outputs
    dst = b.n("NodeGroupOutput").inputs

    def tint(prefix: str) -> toon.Socket:
        return b.xyz(b.prop(prefix + "_r"), b.prop(prefix + "_g"), b.prop(prefix + "_b"))

    light = b.mix(src["Shadow"], tint("key"), tint("shade"))
    pigment = b.mix(1.0, src["Base"], src["Skin Tint"], "MULTIPLY")
    em = b.n("ShaderNodeEmission")
    b.link(b.mix(1.0, pigment, light, "MULTIPLY", clamp=True), em.inputs[0])
    b.link(b.math("MINIMUM", b.prop("level"), 1.0, clamp=True), em.inputs[1])
    b.link(em.outputs[0], dst["Shader"])
    b.link(b.math("SUBTRACT", 1.0, src["Shadow"]), dst["Lit"])
    return group


def _nose_turn(b, axes, pigment, nib):
    """Draw a tapered mark on the measured tip, separate from its glint and the hull."""
    from common import toon

    width, above, below, contour, wash, sheen = nib
    ms = b.math
    view = b.n("ShaderNodeNewGeometry").outputs["Incoming"]
    facing = b.vector_math("DOT_PRODUCT", axes.outputs["X"], view, out=1)
    tilt = ms("ABSOLUTE", facing)
    # Keep the frontal drawing quiet. At profile the actual silhouette replaces the ink.
    gain = ms("MULTIPLY", b.ramp(tilt, .12, .54), b.ramp(tilt, .74, .91, 1., 0.))
    x, z, front_mask = b.sep(b.attr("nose_frame"))
    distance = ms("ABSOLUTE", x)
    x = ms("MULTIPLY", x, ms("SIGN", facing))

    # A soft plane only on the receding wall. The shoulder catches a small warm glint.
    drift = ms("SUBTRACT", x, ms("MULTIPLY", .82, z))
    edge = ms("ADD", 1.48, ms("MULTIPLY", .52, ms("MAXIMUM", z, 0.)))
    side = ms("DIVIDE", ms("ABSOLUTE", drift), edge)
    shade = ms("MULTIPLY", b.ramp(side, .06, 1.21, 1., 0.), b.ramp(z, -.55, 1.28))
    shade = ms("MULTIPLY", shade, b.ramp(z, 1.5, 7.9, .235, 0.))
    base = b.mix(ms("MULTIPLY", gain, shade), pigment, toon.lin(wash))
    u = ms("DIVIDE", ms("ADD", drift, 1.45), .75)
    h = ms("DIVIDE", ms("SUBTRACT", z, .60), 1.27)
    glint = b.ramp(ms("ADD", ms("MULTIPLY", u, u), ms("MULTIPLY", h, h)), .01, 1.5, .62, 0.)
    base = b.mix(ms("MULTIPLY", gain, glint), base, toon.lin(sheen))

    # A short curved, tapered stroke rather than two straight sides meeting in a V.
    up = ms("MAXIMUM", z, 0.)
    down = ms("MAXIMUM", ms("SUBTRACT", 0., z), 0.)
    phase = ms("ADD", ms("DIVIDE", up, above), ms("DIVIDE", down, below))
    bend = ms("MULTIPLY", .32, ms("MULTIPLY", z, z))
    offset = ms("ADD", .05, ms("ADD", bend, ms("MULTIPLY", .12, up)))
    radius = ms("MULTIPLY", width, b.ramp(phase, .03, 1., 1., 0., kind="LINEAR"))
    gap = ms("SUBTRACT", ms("ABSOLUTE", ms("SUBTRACT", x, offset)), radius)
    point = ms("MULTIPLY", b.ramp(gap, -.14, .15, 1., 0.), b.ramp(phase, .72, 1., .84, 0.))
    # Fade the frontal stipple into the hook instead of painting two marks.
    stroke = b.ramp(distance, .045, .33, .61, 0.)
    stroke = ms("MULTIPLY", stroke, b.ramp(z, -2.24, -1.07))
    stroke = ms("MULTIPLY", stroke, b.ramp(z, -1.04, -.39, 1., 0.))
    front = ms("MULTIPLY", stroke, b.ramp(tilt, .12, .54, 1., 0.))
    strength = toon.named(ms("ADD", front, ms("MULTIPLY", gain, point)), "NOSE_TURN")
    pen = b.mix(strength, base, toon.lin(contour))
    return b.mix(front_mask, pigment, pen)

def connect(nt: bpy.types.ShaderNodeTree, g: bpy.types.Node, paint: toon.Socket, mask: toon.Socket) -> None:
    """Drive the material from the bound OpusHead and TOON_KEY, including after reload."""
    from common import toon
    from common.bl import setup

    import bpy

    b = toon.Builder(nt)
    ms, vs = b.math, b.vector_math

    def sample(name: str, path: str, uv: toon.Socket) -> toon.Socket:
        image = bpy.data.images.load(path, check_existing=False)
        image.colorspace_settings.name = "Non-Color"
        image.pack()
        tex = b.n("ShaderNodeTexImage", image=image, interpolation="Linear", extension="EXTEND")
        tex.name = tex.label = name
        b.link(uv, tex.inputs[0])
        return tex.outputs[0]

    sdf_path, lut_path = textures()
    uv = nt.nodes["FACE_UV0"].outputs[0]  # fixed mesh UV; never the camera-leaning paint UV
    sdf = sample("FACE_SDF", sdf_path, uv)
    axes = b.group(toon.head_axes())
    axes.name = "V8_HEAD_AXES"
    light = toon.named(toon.towards_light(nt), "V8_TOON_KEY")  # +Z points *towards* the source
    sx = toon.named(vs("DOT_PRODUCT", axes.outputs["X"], light, out=1), "V8_DOT_X")
    front = toon.named(vs("DOT_PRODUCT", axes.outputs["Front"], light, out=1), "V8_DOT_FRONT")
    # atan2 of the horizontal projection is elevation independent. Fade to clean
    # light at either pole, where a tiny change of azimuth would otherwise flip sides.
    horizontal = vs("LENGTH", b.xyz(sx, front), out=1)
    angle = ms("ARCTAN2", ms("ABSOLUTE", sx), front)
    turn = toon.named(ms("MULTIPLY", ms("DIVIDE", angle, math.pi), b.ramp(horizontal, 0.02, 0.18)), "V8_TURN")
    # On the near side use 1 - far. Both meet at 0.5 on the centreline. The
    # symmetric map is never flipped together with the asymmetric brows or lips.
    same = ms("GREATER_THAN", ms("MULTIPLY", ms("SUBTRACT", b.sep(uv)[0], 0.5), sx), 0.0)
    threshold = ms("ADD", ms("MULTIPLY", sdf, 0.5), ms("MULTIPLY", same, ms("SUBTRACT", 1.0, sdf)))
    shadow = toon.named(b.ramp(ms("SUBTRACT", turn, threshold), *SOFT), "V8_SDF_SHADOW")
    # A mirrored face UV cannot define light on the back of a closed skull.
    # The continuous weight goes to one at the occiput on both sides of the seam.
    cap = b.n("ShaderNodeAttribute", attribute_name="vault").outputs["Fac"]
    normal = b.n("ShaderNodeNewGeometry").outputs["Normal"]
    falloff = b.ramp(vs("DOT_PRODUCT", normal, light, out=1), -.28, .58, 1., 0.)
    shadow = ms("ADD", shadow, ms("MULTIPLY", cap, ms("SUBTRACT", falloff, shadow)), clamp=True)
    lut = sample("SKIN_LUT", lut_path, b.xyz(shadow, 0.5))
    # Retain the independent FACE alpha protections for brow ink and painted glints.
    ink = ms("MULTIPLY", mask, ms("SUBTRACT", 1., cap))
    protected = b.mix(ms("MULTIPLY", ink, 0.55), lut, (1, 1, 1, 1))
    _ = setup(g, node_tree=_output_group())
    if nib := value("face", "nose_turn", None):
        paint = _nose_turn(b, axes, paint, nib)
    # Ignore UV wrap at the nape; no stray lashes or brows on the scalp.
    b.link(b.mix(cap, paint, toon.lin(value("facedraw", "skin")[0])), g.inputs["Base"])
    b.link(protected, g.inputs["Skin Tint"])
    b.link(shadow, g.inputs["Shadow"])
