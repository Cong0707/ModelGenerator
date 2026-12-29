"""Skin and makeup atlas, plus shared vector brushes for the physical iris.

Coordinates are millimetres in the face plane (+x is the subject’s left), except
for EYE_Z in metres. Bind the recipe before importing this module.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Final, Literal, overload

from common.design import current, section, value
from common.drawing import skia
from common.kinds import F64, U8, Row

import numpy as np

# a point of the drawing in mm, or a pair of numbers along a stroke
type Place = tuple[float, float]
type Line = F64 | Sequence[Row]
# place, colour and opacity in a gradient
type Stop = tuple[float, str] | tuple[float, str, float]
type Box = tuple[float, float, float, float]
type Tint = tuple[float, float, float]
# path, uint8 array (H,W,4) or skia image
type Picture = str | U8 | skia.Image

# x0,y0,x1,y1 in mm covered by the whole texture (square)
FULL: Final[Box] = value("facedraw", "FULL")
REGIONS: Final[dict[str, Box]] = {
    "full": FULL,
    "eyes": (-72.0, -22.0, 72.0, 42.0),
    "eye_l": (6.0, -19.0, 72.0, 19.0),
    "eye_r": (-72.0, -19.0, -6.0, 19.0),
    "brow_eye_l": (6.0, -19.0, 72.0, 34.0),
    "brow_eye_r": (-72.0, -19.0, -6.0, 34.0),
    "mouth": (-20.0, -66.0, 20.0, -40.0),
}

def _linear(h: str) -> list[float]:
    return [
        (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
        for v in (int(h[i : i + 2], 16) / 255 for i in (1, 3, 5))
    ]

def _ratio(light: str, shade: str) -> Tint:
    r, g, b = (y / x for x, y in zip(_linear(light), _linear(shade)))
    return r, g, b

# Compensate foreshortening of the socket makeup in profile.
SIDE: Final[tuple[float, float, float, float, float]] = (48.0, 0.15, 0.46, 0.60, 0.92)

@dataclass(slots=True)
class State:
    """One expression shared by the makeup, layered eyes and oral rig.

    blink, wide, squint, tear: 0..1; _l, _r: her left and right side; gaze_x, gaze_y: -1..1, gaze_xl, gaze_xr: further
    turn of one eye; mouth: name in MOUTHS, {name: weight} or a ready vector; open: how far it speaks; iris_reflection:
    picture that lies on the iris"""

    blink: float = 0.0
    blink_l: float = 0.0
    blink_r: float = 0.0
    wide: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    brow_raise: float = 0.0
    brow_raise_l: float = 0.0
    brow_raise_r: float = 0.0
    brow_angle: float = 0.0
    mouth: str | Row | Mapping[str, float] = "neutral"
    open: float = 0.0
    blush: float = 0.48
    eye_glow: float = 0.0
    gaze_xl: float = 0.0
    gaze_xr: float = 0.0
    mouth_turn: float = 0.0
    mouth_skew: float = 0.0
    iris_reflection: Picture | None = None
    reflection: float = 1.0
    reflection_size: float = 1.0
    reflection_y: float = 0.0
    tear: float = 0.0
    squint: float = 0.0
    highlight: float = 1.0
    highlight_size: float = 1.18
    pupil: float = 1.0
    nose: float = 1.0
    facet: float = 0.8
    facet_side: float = 1.0
    puff: float = 0.0  # pressure in a pursed cheek, 0..1

    def shut(self, side: int) -> float:
        """how far the lid of one eye is down"""
        return max(self.blink, self.blink_l if side > 0 else self.blink_r)

# ------------------------------------------------------------------ vector tools
def paint_color(h: str, a: float = 1.0) -> skia.Color4f:
    h = h.lstrip("#")
    return skia.Color4f(
        int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, float(max(0.0, min(1.0, a)))
    )

def mix(a: str, b: str, t: float) -> str:
    a, b = a.lstrip("#"), b.lstrip("#")
    return "#" + "".join(f"{round(int(a[i : i + 2], 16) * (1 - t) + int(b[i : i + 2], 16) * t):02X}" for i in (0, 2, 4))

def xy(x: float, y: float) -> F64:
    return np.array([x, y], float)

def _polar(radius: float, angle: float) -> Place:
    return radius * math.cos(angle), radius * math.sin(angle)

def _seg(line: Line, closed: bool = False) -> list[tuple[F64, F64, F64, F64]]:
    """centripetal Catmull-Rom through the points of a line -> cubic Bezier segments"""
    p: F64 = np.asarray(line, float)
    n = len(p)
    out: list[tuple[F64, F64, F64, F64]] = []
    if n == 2:
        return [(p[0], p[0] + (p[1] - p[0]) / 3, p[1] - (p[1] - p[0]) / 3, p[1])]
    for i in range(n if closed else n - 1):
        p1, p2 = p[i], p[(i + 1) % n]
        p0 = p[(i - 1) % n] if (closed or i > 0) else 2 * p1 - p2
        p3 = p[(i + 2) % n] if (closed or i < n - 2) else 2 * p2 - p1
        d1, d2, d3 = [max(1e-6, math.sqrt(math.hypot(*v))) for v in (p1 - p0, p2 - p1, p3 - p2)]
        b1 = (d1 * d1 * p2 - d2 * d2 * p0 + (2 * d1 * d1 + 3 * d1 * d2 + d2 * d2) * p1) / (3 * d1 * (d1 + d2))
        b2 = (d3 * d3 * p1 - d2 * d2 * p3 + (2 * d3 * d3 + 3 * d3 * d2 + d2 * d2) * p2) / (3 * d3 * (d3 + d2))
        out.append((p1, b1, b2, p2))
    return out

def _curve(p: skia.Path, b: F64, c: F64, d: F64) -> None:
    _ = p.cubicTo(float(b[0]), float(b[1]), float(c[0]), float(c[1]), float(d[0]), float(d[1]))

def shape(*pieces: Line, close: bool = True) -> skia.Path:
    """closed outline of smooth pieces that meet in corners"""
    p = skia.Path()
    first = True
    for ps in pieces:
        for a, b, c, d in _seg(ps):
            if first:
                _ = p.moveTo(float(a[0]), float(a[1]))
                first = False
            _curve(p, b, c, d)
    if close:
        _ = p.close()
    return p

def blob(line: Line) -> skia.Path:
    p = skia.Path()
    s = _seg(line, True)
    _ = p.moveTo(float(s[0][0][0]), float(s[0][0][1]))
    for _, b, c, d in s:
        _curve(p, b, c, d)
    _ = p.close()
    return p

def sample(line: Line, n: int) -> F64:
    """n points along the smooth curve through a line, even arc length"""
    u: F64 = np.linspace(0, 1, 17)[:, None]
    qs = [
        ((1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * b + 3 * (1 - u) * u * u * c + u**3 * d)[:-1]
        for a, b, c, d in _seg(line)
    ]
    q: F64 = np.concatenate([*qs, np.asarray(line[-1], float)[None]])
    ls: F64 = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    s: F64 = np.linspace(0, float(ls[-1]), n)
    return np.stack([np.interp(s, ls, q[:, 0]), np.interp(s, ls, q[:, 1])], 1)

def normals(q: F64) -> F64:
    ts: F64 = np.gradient(q, axis=0)
    ts /= np.hypot(*ts.T)[:, None] + 1e-9
    return np.stack([-ts[:, 1], ts[:, 0]], 1)

def taper(line: Line, w: Sequence[Place] | float, n: int = 28, bias: float = 0.0) -> skia.Path:
    """brush stroke along a line. w: list of (u,width) keys or a constant (then pointed at both ends)"""
    q = sample(line, n)
    u: F64 = np.linspace(0, 1, n)
    ws: F64 = (
        w * np.sin(np.pi * u) ** 0.6
        if isinstance(w, (int, float))
        else np.interp(u, [k for k, _ in w], [v for _, v in w])
    )
    ns = normals(q)
    return shape(q + ns * (ws * (0.5 + bias))[:, None], (q - ns * (ws * (0.5 - bias))[:, None])[::-1])

def ell(cx: float, cy: float, rx: float, ry: float) -> skia.Path:
    p = skia.Path()
    _ = p.addOval(skia.Rect.MakeLTRB(cx - rx, cy - ry, cx + rx, cy + ry))
    return p

def ink(
    color: str,
    a: float = 1.0,
    blur: float = 0.0,
    mode: skia.BlendMode | None = None,
    stroke: float | None = None,
    shader: skia.Shader | None = None,
) -> skia.Paint:
    p = skia.Paint(AntiAlias=True, Color4f=paint_color(color, a), Dither=True)
    if blur:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    if mode:
        p.setBlendMode(mode)
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
        p.setStrokeCap(skia.Paint.kRound_Cap)
        p.setStrokeJoin(skia.Paint.kRound_Join)
    if shader:
        p.setShader(shader)
        p.setAlphaf(max(0.0, min(1.0, a)))
    return p

def _paints(stops: Sequence[Stop]) -> list[int]:
    return [paint_color(q[1], q[2] if len(q) > 2 else 1).toColor() for q in stops]

def lin(p0: Row, p1: Row, stops: Sequence[Stop]) -> skia.Shader:
    return skia.GradientShader.MakeLinear(
        points=[skia.Point(float(p0[0]), float(p0[1])), skia.Point(float(p1[0]), float(p1[1]))],
        colors=_paints(stops),
        positions=[c[0] for c in stops],
    )

def rad(c: Row, r: float, stops: Sequence[Stop], sx: float = 1.0, sy: float = 1.0) -> skia.Shader:
    m = skia.Matrix()
    x, y = float(c[0]), float(c[1])
    _ = m.setScale(sx, sy, x, y)
    return skia.GradientShader.MakeRadial(
        center=skia.Point(x, y),
        radius=r,
        colors=_paints(stops),
        positions=[q[0] for q in stops],
        localMatrix=m,
    )

MUL: Final[skia.BlendMode] = skia.BlendMode.kMultiply
SCR: Final[skia.BlendMode] = skia.BlendMode.kScreen
ADD: Final[skia.BlendMode] = skia.BlendMode.kPlus

# The optical meshes and makeup use the same placement. No alternate eyelid drawings.
PORTRAIT_REVISION: Final[str] = value("facedraw", "revision")


def configure() -> None:
    """Resolve skin and makeup from a fresh recipe after binding the design."""
    global SKIN, SKIN_S, RATIO, SCALP, BROW, FROWN, _STYLE
    global EYE_X, EYE_Z, EYE_DY, EYE_S, MOUTH_Y, FEATURE_DY
    global _LIDS, _LID_X, _LID_DY, _LID_HALF
    data = section("facedraw")
    SKIN, SKIN_S = data["skin"]
    RATIO = _ratio(SKIN, SKIN_S)
    EYE_X, EYE_Z, EYE_DY, EYE_S = data["placement"]
    MOUTH_Y, FEATURE_DY = data["mouth_y"], data["feature_dy"]
    _STYLE = data["style"]
    SCALP = _STYLE["scalp"]
    BROW, FROWN = _STYLE["brow"]["arch"], _STYLE["brow"]["pressed"]
    eye = section("face_v8")
    _LIDS = eye["lids_mm"]
    _LID_X = (eye["lid_x"] * 1000. - EYE_X) / EYE_S
    _LID_DY = ((eye["eye_z"] - EYE_Z) * 1000. - EYE_DY) / EYE_S
    _LID_HALF = eye["eye_half"] * 1000. / EYE_S


def paint_settings() -> tuple:
    """The cache follows makeup, the physical socket and the lip bed, not a character ID."""
    return (FULL, SKIN, SKIN_S, EYE_X, EYE_Z, EYE_DY, EYE_S, MOUTH_Y, FEATURE_DY, _STYLE,
            _LIDS, _LID_X, _LID_DY, _LID_HALF, value("oralmotion_v8", "rest_seam"))


def _rng(k: int) -> np.random.Generator:
    return np.random.default_rng(k)

_IM: Final[dict[str, skia.Image]] = {}

def load_rgba(im: Picture) -> skia.Image:
    """path, numpy uint8 array (H,W,4) or skia image"""
    if isinstance(im, skia.Image):
        return im
    if isinstance(im, np.ndarray):
        return skia.Image.fromarray(np.ascontiguousarray(im), colorType=skia.kRGBA_8888_ColorType)
    if im not in _IM:
        if len(_IM) > 8:
            _IM.clear()
        _IM[im] = skia.Image.open(im)
    return _IM[im]

def _sparkle(x: float, y: float, w: float, h: float) -> skia.Path:
    """Four cusps with scooped sides, in the same space as the glints on the cornea."""
    tips = [xy(0, h), xy(w, 0), xy(0, -h), xy(-w, 0)]
    centre = xy(x, y)
    return shape(*([centre + a, centre + (a + b) * 0.22, centre + b]
                   for a, b in zip(tips, tips[1:] + tips[:1])))


def _closure(s: State, side: int) -> tuple[float, float]:
    """Blink, squint, widen and look up or down on one continuous scale."""
    b = s.shut(side)
    b += .30 * s.squint * (1 - b)
    gy = s.gaze_y
    return b, min(1., max(-1., b - s.wide*(1-b) - (.10 if gy > 0 else .22)*gy*(1-b)))


def lids(s: State) -> tuple[float, float]:
    """Left and right closure for shot metadata: -1 wide open, 0 calm, 1 closed."""
    return round(float(_closure(s, 1)[1]), 4), round(float(_closure(s, -1)[1]), 4)


# ------------------------------------------------------------------ brow, nose, mouth, blush
def frown(s: State) -> float:
    return max(0.0, min(1.0, -s.brow_angle))

def draw_brow(cv: skia.Canvas, s: State, side: int) -> skia.Path:
    t = frown(s)
    brush = _STYLE["brow"]
    p = np.array(BROW) * (1 - t) + np.array(FROWN) * t
    r = s.brow_raise + (s.brow_raise_l if side > 0 else s.brow_raise_r) + 0.55 * s.wide
    b = s.shut(side)
    a = math.radians(9 * max(0.0, s.brow_angle))
    m = xy(-1.0, 23.8)
    u = np.linspace(0, 1, len(p))
    q = (p - m) @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) + m
    q[:, 1] += 5.0 * r * (1 - 0.45 * u) - (1.0 + (3.4 + 3.2 * u) * t) * b - 1.1 * s.squint
    lift, bend = brush["lift"]
    q[:, 1] += lift - bend * (2 * u - 1.) ** 2
    w = brush["widths"]
    width, colour, opacity, blur = brush["shadow"]
    brow = taper(q, w, 44)
    wash = brow if width == 1 else taper(q, [(k, v * width) for k, v in w], 44)
    cv.drawPath(wash, ink(colour, opacity, blur=blur))
    if "gradient" in brush:
        cv.drawPath(brow, ink("#000000", shader=lin(q[0], q[-1], brush["gradient"])))
        return brow
    edge, fill, hair = brush["stroke"]
    cv.drawPath(brow, ink(edge, 0.95, blur=0.05))
    cv.drawPath(taper(q, [(k, max(0, v - 0.80)) for k, v in w], 44), ink(fill, 0.95, blur=0.07))
    cv.drawPath(
        taper(
            line=sample(q + np.stack([u * 0, 0.72 * np.sin(np.pi * np.clip(u * 1.02, 0, 1)) ** 0.6], 1), 40)[3:],
            w=[(0, 0), (0.25, 0.30), (0.6, 0.30), (1, 0.05)],
            n=44,
        ),
        ink(hair, 0.35),
    )
    return brow


def _tear_track(cv: skia.Canvas, s: State, side: int) -> None:
    """A bead on the lower cheek, anchored to the socket in local millimetres."""
    wet = min(1., max(0., s.tear))
    if not wet:
        return
    tear = _STYLE["cheek_tear"]
    # The tear meniscus follows the actual lower lid, in eye-local millimetres.
    t = np.linspace(0., .72, 6)
    heights = np.interp(t, _LIDS["knots"], _LIDS["lower"]) / EYE_S + _LID_DY
    rim = np.column_stack((_LID_X + t * _LID_HALF, heights - .45))
    x, y = rim[-2]
    distance = 5.7 if side < 0 else .75
    cv.drawPath(taper(rim, 1.6*wet, 26), ink(tear["film"], .77, blur=.28))
    cv.drawPath(taper(rim + xy(0., .17), .9*wet, 26), ink(tear["edge"], .98))
    # The far bead is still gathering while the other has started to move.
    run = max(0., (wet-.40)/.60) * distance
    if run > .1:
        track = np.array([(x-.6,y+1.1), (x-.3,y), (x+.1,y-.62*run), (x-.32,y-run-1.)])
        cv.drawPath(taper(track, 2.2, 32), ink(tear["trail"], .73, blur=.36))
        cv.drawPath(taper(track + xy(-.65,0), .48, 32), ink("#FFFFFF", .9))
    y -= run
    radius = .54 + 1.78*wet
    cv.drawPath(ell(x, y-.22, radius, radius*1.18), ink(tear["shadow"], .52*wet, blur=.26))
    cv.drawPath(ell(x, y, .94*radius, 1.08*radius), ink(tear["drop"], .92))
    cv.drawPath(ell(x, y-.29, .81*radius, .65*radius), ink(tear["light"], .94))
    cv.drawPath(ell(x-.38, y+radius*.46, .59*radius, .28*radius), ink("#FFFFFF"))

def _lid_light(cv: skia.Canvas) -> None:
    light = _STYLE["lid_light"]
    half_width, tilt, bow, lower, upper = light["arc"]
    # A short peach crescent under the lid, in eye-local millimetres.
    t = np.linspace(-0.67, 0.90, 28)
    z = tilt*t + bow*t*t - lower*(1.-t*t)**(.62+.12*t)*(1.-.08*t)
    path = np.column_stack((half_width*t, z - 1.78))
    fade = [(0., 0.), (.30, .90), (.55, 1.15), (.82, .54), (1., 0.)]
    cv.drawPath(taper(path - xy(0, 1.20), fade, 40), ink(light["wash"], .24, blur=.64))
    cv.drawPath(taper(path, fade, 40), ink(light["light"], .26, blur=.52))
    cv.drawPath(taper(path[7:16], [(0., 0.), (.58, .38), (1., 0.)], 24), ink(light["glint"], .49, blur=.13))
    # Warm lid undertone below the ink, tapered at the lacrimal corner.
    t = np.linspace(-.96, .99, 48)
    arch = tilt*t + bow*t*t + upper*(1.-t*t)**(.57+.13*t)*(1.+.04*t)
    sweep = np.column_stack((half_width*t, arch + 1.72 + .93*t))
    cv.drawPath(taper(sweep, [(0., .1), (.4, 2.4), (.8, 3.1), (1., .6)], 64),
                ink(light["undertone"], .25, blur=1.05))


def draw_socket(cv: skia.Canvas, s: State) -> None:
    """two dry brush marks under the inner end of the brow and the tender shade of the eye socket"""
    r = s.brow_raise + 0.55 * s.wide
    brush = _STYLE["brow"]
    cv.drawPath(
        taper([(-21.5, 12.0), (-16.0, 17.4), (-8.0, 20.0), (2.0, 20.6)], [(0, 0), (0.35, 5.0), (0.7, 3.4), (1, 0)], 30),
        ink(brush["socket"], 0.34, blur=1.6),
    )
    if "marks" not in brush:
        return  # keep the delicate arch free of the extra brow marks
    k = max(0.0, 1 - frown(s) * 1.4)
    for p, w, al in (
        ([(-13.4, 16.6), (-9.0, 18.4), (-2.6, 18.7)], 1.0, 0.34),
        ([(-14.6, 15.4), (-12.0, 16.4), (-9.0, 16.8)], 0.42, 0.18),
    ):
        cv.drawPath(
            taper([(x, y + 3.8 * r) for x, y in p], [(0, 0.10), (0.35, w), (1, 0)], 18),
            ink(brush["marks"], al * k, blur=0.14),
        )

NOSE: Final[Place] = (-0.3, -25.2)

def facet(s: State) -> skia.Path:
    x, y = NOSE
    nose = _STYLE["nose"]
    sd = -1 if nose["mirror"] and s.facet_side < 0 else 1
    return blob_c([(x + sd * dx, y + dy) for dx, dy in nose["facet"]])

def blob_c(corners: Line) -> skia.Path:
    """polygon with slightly rounded corners and nearly straight sides"""
    ps: F64 = np.asarray(corners, float)
    n = len(ps)
    p = skia.Path()
    for i in range(n):
        a, b, c = ps[i - 1], ps[i], ps[(i + 1) % n]
        u = b + (a - b) * 0.13
        v = b + (c - b) * 0.13
        _ = (p.moveTo if i == 0 else p.lineTo)(float(u[0]), float(u[1]))
        _ = p.quadTo(float(b[0]), float(b[1]), float(v[0]), float(v[1]))
    _ = p.close()
    return p

def draw_nose(cv: skia.Canvas, s: State) -> None:
    k = s.nose
    x, y = NOSE
    if k <= 0:
        return
    nose = _STYLE["nose"]
    dx, dy, rx, ry, color, opacity, blur = nose["base"]
    cv.drawPath(ell(x + dx, y + dy, rx, ry), ink(color, opacity * k, blur=blur))
    if "shadow" in nose:
        shadow = blob_c([(x + dx, y + dy) for dx, dy in nose["shadow"]])
        cv.drawPath(shadow, ink(nose["shadow_ink"], .49 * k, blur=.15))
    for dx, dy, rx, ry, color, opacity, blur in nose.get("lights", ()):
        cv.drawPath(ell(x + dx, y + dy, rx, ry), ink(color, opacity * (k * s.facet), blur=blur))
    if "ridge" not in nose:
        return
    plane, line, shadow = nose["ridge"]
    cv.drawPath(facet(s), ink(plane, 0.62 * k * s.facet, blur=0.18))
    cv.drawPath(
        taper(
            line=[(x - 0.05, y + 3.2), (x, y + 0.2), (x + 0.05, y - 3.0)],
            w=[(0, 0), (0.30, 0.36), (0.70, 0.52), (0.92, 0.40), (1, 0.08)],
            n=20,
        ),
        ink(line, 0.92 * k),
    )
    cv.drawPath(ell(x + 2.2, y - 4.0, 2.4, 0.60), ink(shadow, 0.30 * k, blur=0.55))

# half width, corner height, middle height, opening, roundness of the lower edge, lip tint
MOUTHS: Final[dict[str, tuple[float, float, float, float, float, float]]] = {
    "neutral": (9.0, -1.05, 0.30, 0.0, 0.55, 1.0),
    "pout": (5.6, -0.5, 0.32, 0.0, 0.7, 1.10),
    "gasp": (5.7, -0.6, 4.4, 10.8, 1.0, 0.8),
    "faint": (8.9, 0.85, -0.10, 0.0, 0.60, 1.0),
    "smile": (10.2, 2.10, -0.55, 0.0, 0.62, 1.0),
    "open": (7.0, -1.05, 0.62, 2.5, 0.50, 0.8),
    "ah": (5.2, -0.25, 0.95, 5.0, 0.92, 0.6),
    "sad": (7.6, -1.7, 0.5, 0.0, 0.55, 1.0),
    "cocky": (9.6, 1.75, -0.45, 0.0, 0.60, 1.0),
    "grin": (11.4, 2.60, -0.55, 4.2, 0.80, 0.8),
    "laugh": (10.2, 2.20, 0.10, 8.6, 0.92, 0.7),
    "shout": (8.6, 0.10, 1.30, 9.0, 0.88, 0.7),
    "blow": (2.7, -0.10, 0.75, 1.9, 0.95, 1.5),
}

def mouth_vec(m: str | Row | Mapping[str, float]) -> F64:
    """name, {name: weight} or a ready vector"""
    if isinstance(m, str):
        return np.array(MOUTHS[m], float)
    if isinstance(m, Mapping):
        w = sum(m.values()) or 1
        total: F64 = np.zeros(6)
        for k, v in m.items():
            total = total + np.array(MOUTHS[k], float) * v
        return total / w
    return np.asarray(m, float)

def _lip_makeup(cv: skia.Canvas, s: State, bed: Mapping) -> None:
    """Soft pigment around the physical rest curve. No seam, teeth or oral fill."""
    from common.expression_menu import rest_curve

    lips = _STYLE.get("lips")
    if not lips:
        return
    _, _, _, opening, _, tint = mouth_vec(s.mouth)
    if opening + 3. * s.open > .25:
        return
    x, z = rest_curve(np.linspace(-1., 1., 45), bed, s.mouth_skew)
    arc = np.column_stack((x, MOUTH_Y + z))
    cv.drawPath(taper(arc, 1.54, 72), ink(lips["wash"], .19*tint, blur=.63))
    if "lower" in lips:
        cv.drawPath(taper(arc[8:-8] - xy(0, 1.40), 1.46, 44), ink(lips["lower"], .18*tint, blur=.61))
    if "gloss" in lips:
        cv.drawPath(taper(arc[16:28] - xy(0, 1.30), .51, 32), ink(lips["gloss"], .71*tint, blur=.22))
    if "chin" in lips:
        yy = arc[len(arc) // 2, 1] - 3.9
        cv.drawPath(
            taper([(-3.7, yy + 0.35), (0, yy - 0.10), (3.7, yy + 0.35)], [(0, 0), (0.5, 1.25), (1, 0)], 20),
            ink(lips["chin"], 0.44, blur=0.45),
        )
    if "dimples" in lips and bed["rise"] > 1.2:
        for sg, corner in ((-1, arc[0]), (1, arc[-1])):
            line = [corner + xy(sg * dx, dy) for dx, dy in ((.1, .55), (.75, .15), (.85, -.7))]
            cv.drawPath(taper(line, [(0, 0), (.5, .30), (1, 0)], 10), ink(lips["dimples"], .50))

def draw_blush(cv: skia.Canvas, s: State) -> None:
    """a wide band of peach right under the eyes; from .55 on a real blush with hatching"""
    b = max(0.0, min(1.0, s.blush))
    if b <= 0:
        return
    cheek = _STYLE["blush"]
    if "bridge" in cheek and b > 0.72:
        x, y, rx, ry, color = cheek["bridge"]
        cv.drawPath(ell(x, y, rx, ry), ink(color, .29 * ((b - .72) / .28), blur=5.4))
    cx, cy = cheek["centre"]
    sx, oy = cheek.get("transform", (1., 0.))
    dx, dy, dr, dh = cheek.get("swell", (0., 0., 0., 0.))
    start, span, opacity, hatch, width, blur = cheek["hatch"]
    for sg in (-1, 1):
        swell = max(0., min(1., s.puff)) * (1. if sg > 0 else .35)
        x = sg * (cx + dx * swell) * sx
        y = cy + dy * swell + cheek.get("squint", 0.) * s.squint + oy
        radius = cheek["radius"] + dr * swell
        wash = rad((x, y), radius, cheek["stops"], sy=cheek["aspect"] + dh * swell)
        paint = ink("#000000", b ** cheek["power"], shader=wash)
        if "bounds" in cheek:
            rx, ry = cheek["bounds"]
            cv.drawRect(skia.Rect.MakeLTRB(x - rx, y - ry, x + rx, y + ry), paint)
        else:
            cv.drawPath(ell(x, y, radius, radius), paint)
        if b > start:
            for offset, height in cheek["marks"]:
                u = x + offset
                if height:
                    v = y + sg * offset * .10
                    path = taper([(u - 1.08, v - height), (u + 1.08, v + height)], width, 10)
                else:
                    path = taper([(u - 1.5, y - 5.9), (u, y - 3.), (u + 1.7, y - .1)], width, 12)
                cv.drawPath(path, ink(hatch, opacity * (b - start) / span, blur=blur))
        if swell > 0 and "bounce" in cheek:
            cv.drawPath(ell(x, y - 6.8, 8.8, 3.5), ink(cheek["bounce"], .57 * swell, blur=2.9))


def draw_tone(cv: skia.Canvas) -> None:
    """the forehead rests in the shade of the hair: a slow turn of tone, warm above, clear at the chin"""
    cv.drawRect(
        skia.Rect.MakeLTRB(-99, -30, 99, 99),
        ink(
            color="#000000",
            a=1.0,
            mode=MUL,
            shader=lin((0, 46), (0, -24), _STYLE["forehead"]),
        ),
    )

# ------------------------------------------------------------------ hairline: the scalp under the hair takes the colour of the hair roots
HAIRLINE: Final[list[Place]] = [
    (0, 77.5),
    (14, 79.5),
    (28, 79.0),
    (41, 75.5),
    (52, 68.5),
    (60, 58.0),
    (66, 45.0),
    (70.5, 32.0),
    (75, 21.0),
    (84, 15.0),
    (97, 13.0),
]

def draw_scalp(cv: skia.Canvas, mc: skia.Canvas) -> None:
    r = _rng(9)
    p = sample(HAIRLINE, 140)
    m = np.concatenate([p[::-1] * xy(-1, 1), p[1:]])
    cv.drawPath(shape(m, [m[-1], (99, 99), (0, 99.5), (-99, 99), m[0]]), ink(SCALP))
    mc.drawPath(shape(m, [m[-1], (99, 99), (0, 99.5), (-99, 99), m[0]]), ink("#4A4A4A"))
    for i in range(1, len(m) - 1):  # fine roots break the edge
        a = m[i]
        n = np.array([m[i + 1][1] - m[i - 1][1], -(m[i + 1][0] - m[i - 1][0])])
        n = n / (np.hypot(*n) + 1e-9)
        ls = (1.2 + 3.4 * r.random() ** 2) * (1 - 0.62 * min(1, max(0, (abs(a[0]) - 64) / 8)))
        q = a + n * ls + np.array([(r.random() - 0.5) * 1.2, 0])
        cv.drawPath(taper([a - n * 1.6, (a + q) / 2, q], [(0, 1.1), (0.4, 0.7), (1, 0)], 7), ink(SCALP, 0.9))
        mc.drawPath(taper([a - n * 1.6, (a + q) / 2, q], [(0, 1.1), (0.4, 0.7), (1, 0)], 7), ink("#4A4A4A", 0.9))

# ------------------------------------------------------------------ whole face
def area(region: str | Box | None) -> Box:
    """a region of the drawing by its name in REGIONS or in mm, None for the whole face"""
    if region is None:
        return FULL
    if isinstance(region, str):
        if region == "mouth":
            y = MOUTH_Y + FEATURE_DY
            return (-20.0, y - 17.0, 20.0, y + 9.0)
        if region in ("eye_l", "eye_r", "brow_eye_l", "brow_eye_r", "eyes"):
            x0, _, x1, _ = REGIONS[region]
            # Cover the physical rim, lower-lid wash and raised brow without dummy eye templates.
            low = _LID_DY + min(_LIDS["lower"]) / EYE_S
            top = max(30., _LID_DY + (max(_LIDS["upper"]) + max(_LIDS["brush"])) / EYE_S)
            if not region.startswith("eye_"):
                top = max(top, max(y for _, y in BROW) + _STYLE["brow"]["lift"][0])
            return x0, EYE_DY + EYE_S * low - 4., x1, EYE_DY + EYE_S * top + 4.
        return REGIONS[region]
    x0, y0, x1, y1 = map(float, region)
    return x0, y0, x1, y1

@overload
def draw_face(
    s: State, px: int, region: str | Box | None = None, with_glow: Literal[False] = False,
    *, lip_bed: Mapping | None = None,
) -> U8: ...

@overload
def draw_face(
    s: State, px: int, region: str | Box | None, with_glow: Literal[True],
    *, lip_bed: Mapping | None = None,
) -> tuple[U8, U8]: ...

def draw_face(
    s: State, px: int, region: str | Box | None = None, with_glow: bool = False,
    *, lip_bed: Mapping | None = None,
) -> U8 | tuple[U8, U8]:
    """Paint one state. region: name in REGIONS or (x0,y0,x1,y1) in mm; px = width in pixels. Returns uint8 (H,W,4),
    and the emission picture (H,W,3) when with_glow. lip_bed only adds soft rest makeup."""
    x0, y0, x1, y1 = area(region)
    k = px / (x1 - x0)
    w, h = int(px), round((y1 - y0) * k)
    info = skia.ImageInfo.Make(w, h, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)

    def surf(bg: skia.Color4f) -> tuple[skia.Surface, skia.Canvas]:
        if (su := skia.Surface.MakeRaster(info)) is None:
            raise MemoryError(f"no canvas of {w} x {h} pixels")
        cv = su.getCanvas()
        cv.clear(bg)
        cv.scale(k, -k)
        cv.translate(-x0, -y1)
        return su, cv

    def eye(cv: skia.Canvas, sd: int) -> None:
        _ = cv.save()
        cv.translate(EYE_X * sd, EYE_DY)
        cv.scale(sd * EYE_S, EYE_S)

    def arr(su: skia.Surface) -> U8:
        a = np.empty((h, w, 4), np.uint8)
        _ = su.readPixels(info, a, w * 4, 0, 0)
        return a

    su, cv = surf(paint_color(SKIN))
    mk, mc = surf(paint_color("#000000"))
    if current()["controls"].hair and y1 > 12 and (y1 > 60 or max(abs(x0), abs(x1)) > 66):
        draw_scalp(cv, mc)
    draw_tone(cv)
    _ = cv.save()
    cv.translate(0, FEATURE_DY)
    draw_blush(cv, s)
    draw_nose(cv, s)
    if lip_bed is not None:
        _lip_makeup(cv, s, lip_bed)
    cv.restore()
    _ = mc.save()
    mc.translate(0, FEATURE_DY)
    mc.drawPath(facet(s), ink("#FFFFFF", 0.95 * s.facet * min(1.0, s.nose), blur=0.18))
    mc.drawPath(
        blob(
            [
                (-11.5, MOUTH_Y + 3),
                (0, MOUTH_Y + 2.4),
                (11.5, MOUTH_Y + 3),
                (9, MOUTH_Y - 9),
                (0, MOUTH_Y - 11),
                (-9, MOUTH_Y - 9),
            ]
        ),
        ink("#FFFFFF", 0.5 if mouth_vec(s.mouth)[3] + s.open * 3 > 0.6 else 0.12, blur=1.0),
    )
    mc.restore()
    for sd in (-1, 1):
        eye(cv, sd)
        eye(mc, sd)
        draw_socket(cv, s)
        bp = draw_brow(cv, s, sd)
        mc.drawPath(bp, ink("#FFFFFF", 0.97, blur=0.10))
        if "lid_light" in _STYLE and s.shut(sd) < .72:
            _lid_light(cv)
        if "cheek_tear" in _STYLE:
            _tear_track(cv, s, sd)
        cv.restore()
        mc.restore()
    out = arr(su)
    out[..., 3] = arr(mk)[..., 0]
    if not with_glow:
        return out
    # The glow tile stays in the atlas contract. Reflections belong to the optical meshes.
    return out, np.zeros((h, w, 3), np.uint8)

# ------------------------------------------------------------------ ear drawing: (backwards, up) in mm, region 40 x 60 mm
def draw_ear(px: int = 800) -> skia.Image:
    ear = _STYLE["ear"]
    k = px / 40
    w, h = int(px), int(px * 1.5)
    su = skia.Surface(w, h)
    cv = su.getCanvas()
    cv.clear(paint_color(SKIN))
    cv.scale(k, -k)
    cv.translate(8, -30)
    bowl: list[Place] = [
        (17.9, 18.0),
        (14, 18.6),
        (10.2, 17.0),
        (6.6, 11.9),
        (4.9, 6.2),
        (5.4, 1.9),
        (7.1, -1.4),
        (6.7, -5.7),
        (4.2, -8.1),
        (2.7, -12.0),
        (3.6, -14.6),
        (6.6, -13.8),
        (10.2, -12.0),
        (13.6, -11.3),
        (17.2, -8.8),
        (20.6, -4.2),
        (22.4, 2.2),
        (22.4, 8.1),
        (21.4, 13.2),
    ]
    cv.drawPath(
        taper([(1, 6), (3, 14), (9, 20.4), (16, 21.8), (22, 17.5)], [(0, 0), (0.5, 2.6), (1, 0)], 30),
        ink(ear["rim"], 0.7, blur=0.6),
    )
    b = blob(bowl)
    cv.drawPath(b, ink(ear["bowl"]))
    _ = cv.save()
    cv.clipPath(b, skia.ClipOp.kIntersect, True)
    cv.drawPath(
        blob([(5, 4), (9, 5.6), (14, 4.6), (17.4, 1.0), (18.2, -3.4), (15, -9.2), (8, -12), (3, -14), (2, -6)]),
        ink(ear["canal"], 0.53),
    )
    cv.drawPath(
        blob(
            [
                (7.4, 7.0),
                (11.2, 9.7),
                (15.4, 10.8),
                (19.4, 7.8),
                (21.0, 3.6),
                (20.6, -1.0),
                (18.4, -3.2),
                (17.9, 1.0),
                (15.5, 4.5),
                (12.1, 5.9),
            ]
        ),
        ink(ear["helix"]),
    )
    cv.restore()
    cv.drawPath(
        taper(
            line=[(7.4, 7.0), (12.1, 5.9), (15.5, 4.5), (17.9, 1.0), (18.5, -3.2)],
            w=[(0, 0.12), (0.4, 0.42), (1, 0.06)],
            n=30,
        ),
        ink(ear["stroke"], 0.54),
    )
    cv.drawPath(taper(bowl[1:12], [(0, 0.12), (0.25, 0.33), (0.6, 0.36), (1, 0.25)], 60), ink(ear["inner"], 0.60))
    cv.drawPath(taper([*bowl[10:], bowl[0]], [(0, 0.34), (0.4, 0.32), (0.8, 0.20), (1, 0)], 50), ink(ear["outer"], 0.51))
    cv.drawPath(taper([(7.3, -1.2), (9.6, -3.2)], 0.36, 10), ink(ear["stroke"], 0.43))
    cv.drawPath(taper([(13.2, 17.4), (12.4, 14.6)], 0.5, 10), ink(ear["crease"], 0.48))
    return su.makeImageSnapshot()

def sun16(px: int = 1024, rays: int = 24, color: str | None = None, core: str | None = None) -> U8:
    """ready-made iris reflection: a sun with `rays` rays, RGBA uint8. Pass it as iris_reflection."""
    sun = _STYLE["sun"]
    color = sun["ray"] if color is None else color
    core = sun["core"] if core is None else core
    su = skia.Surface(px, px)
    cv = su.getCanvas()
    cv.clear(skia.Color4f(0, 0, 0, 0))
    cv.translate(px / 2, px / 2)
    cv.scale(px / 2, -px / 2)

    cv.drawPath(
        ell(0, 0, 0.98, 0.98),
        ink("#000000", shader=rad((0, 0), 0.98, sun["halo"])),
    )
    for i in range(rays):
        a = 2 * math.pi * i / rays + math.pi / 2
        ls = 0.95 if i % 2 == 0 else 0.68
        w = 0.115
        cv.drawPath(
            blob(
                [
                    _polar(0.22, a),
                    _polar(0.38, a - w),
                    _polar(ls * 0.70, a - w * 0.40),
                    _polar(ls, a),
                    _polar(ls * 0.70, a + w * 0.40),
                    _polar(0.38, a + w),
                ]
            ),
            ink("#000000", shader=rad((0, 0), ls, [(0, sun["flare"]), (0.40, color), (1, sun["tip"])])),
        )
    cv.drawPath(ell(0, 0, 0.40, 0.40), ink(sun["disc"], 0.75, blur=0.06, mode=SCR))
    cv.drawPath(
        ell(0, 0, 0.25, 0.25), ink("#000000", shader=rad((0, 0), 0.26, [(0, sun["centre"]), (0.55, core), (1, sun["ring"])]))
    )
    a = np.empty((px, px, 4), np.uint8)
    _ = su.readPixels(skia.ImageInfo.Make(px, px, skia.kRGBA_8888_ColorType, skia.kUnpremul_AlphaType), a, px * 4, 0, 0)
    return a

# Consumers may bind a landmark by importing it directly. Resolve before exposing the module.
configure()
