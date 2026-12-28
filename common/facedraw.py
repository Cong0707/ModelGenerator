"""Production portrait painter: the same eye contours drive ink and sculpted lashes.

Coordinates are millimetres in the face plane (+x is the subject’s left), except
for EYE_Z in metres. Bind the recipe before importing this module.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Final, Literal, final, overload

from common.design import current, section, value, volumetric
from common.drawing import skia
from common.kinds import F64, U8, Row

import numpy as np

# a point of the drawing in mm, or a pair of numbers along a stroke
type Place = tuple[float, float]
type Line = F64 | Sequence[Row]
# place, colour and opacity in a gradient
type Stop = tuple[float, str] | tuple[float, str, float]
# closure of the lids -> the line drawn for it
type Drawings = dict[float, list[Place]]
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

KEEP: Final[Tint] = (0.80, 0.71, 0.72)  # the same factor for the eyes
# and for brows and lashes (mask above .9): in the shade they sink deeper than the skin
KEEP_BROW: Final[Tint] = (0.43, 0.37, 0.54)
# At profile the projection broadens the opening while foreshortening the lash wing.
SIDE: Final[tuple[float, float, float, float, float]] = (48.0, 0.15, 0.46, 0.60, 0.92)

@dataclass(slots=True)
class State:
    """Everything the drawn face shows at one moment; the defaults are her calm face.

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

@dataclass(slots=True)
class Lids:
    """The curves of one eye, in eye space.

    closure: -1 wide open .. 0 calm .. 1 closed; margin, top: lower and upper edge of the lash band; wedge: its outer
    corner; lower: lower lid; crease: fold above the band; gap: what is seen of the ball; iris: its middle; lash, low:
    painted lashes and the ink on the lower lid, once they are drawn"""

    closure: float
    margin: F64
    top: F64
    wedge: F64
    lower: F64
    crease: F64
    gap: skia.Path
    iris: Place
    lash: skia.Path = field(default_factory=skia.Path)
    low: skia.Path = field(default_factory=skia.Path)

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

def morph(keys: Mapping[float, Line | Row], c: float) -> F64:
    """keys: {closure: array}; smooth interpolation between the key drawings"""
    xs = sorted(keys)
    ks: list[F64] = [np.asarray(keys[x], float) for x in xs]
    c = min(max(c, xs[0]), xs[-1])
    i = min(max(0, sum(x <= c for x in xs) - 1), len(xs) - 2)
    h = xs[i + 1] - xs[i]
    t = (c - xs[i]) / h

    def tan(j: int) -> F64:
        if j == 0:
            return (ks[1] - ks[0]) / (xs[1] - xs[0])
        if j == len(xs) - 1:
            return (ks[-1] - ks[-2]) / (xs[-1] - xs[-2])
        a = (ks[j] - ks[j - 1]) / (xs[j] - xs[j - 1])
        b = (ks[j + 1] - ks[j]) / (xs[j + 1] - xs[j])
        return np.where(a * b > 0, 2 * a * b / (a + b + 1e-12), 0)  # monotone: never overshoots a drawing

    m0, m1 = tan(i) * h, tan(i + 1) * h
    return (
        ks[i] * (2 * t**3 - 3 * t * t + 1)
        + m0 * (t**3 - 2 * t * t + t)
        + ks[i + 1] * (3 * t * t - 2 * t**3)
        + m1 * (t**3 - t * t)
    )

@final
@dataclass(frozen=True, slots=True)
class Lash:
    """A single lash. x: its root on the upper edge (calm eye); depth below that edge; flow: +1 outwards, -1 inwards;
    keys: per key drawing the direction at the tip in degrees and the length"""

    x: float
    depth: float
    width: float
    flow: int
    keys: dict[float, Place]

# Expose evaluated landmarks to geometry and materials, not raw recipe control points.
@dataclass(frozen=True, slots=True)
class PaintSettings:
    skin: tuple[str, str]
    iris: Place
    placement: tuple[float, float, float, float]
    mouth_y: float
    shaping: tuple[float, float, float, float]
    contours: tuple[Drawings, Drawings, Drawings, Drawings, Drawings]
    lashes: list[Lash]
    style: dict
    feature_dy: float = 0.0


def paint_settings() -> PaintSettings:
    """Include live overrides as well as all pigments and effects in the atlas signature."""
    return PaintSettings(
        skin=(SKIN, SKIN_S), iris=(IRIS_A, IRIS_B), placement=(EYE_X, EYE_Z, EYE_DY, EYE_S),
        mouth_y=MOUTH_Y, feature_dy=FEATURE_DY, style=_STYLE,
        shaping=(EYE_TOP_SCALE, EYE_LOWER_DROP, EYE_CORNER_LIFT, EYE_WIDTH_SCALE),
        contours=(MARGIN, TOP, WEDGE, LOWER, CREASE), lashes=LASH,
    )


def apply_paint_settings(p: PaintSettings) -> None:
    global SKIN, SKIN_S, RATIO, IRIS_A, IRIS_B, INK, SCALP, BROW, FROWN, _STYLE
    global EYE_X, EYE_Z, EYE_DY, EYE_S, EYE_TOP_SCALE, EYE_LOWER_DROP, EYE_CORNER_LIFT, EYE_WIDTH_SCALE
    global MARGIN, TOP, WEDGE, LOWER, CREASE, LASH, MOUTH_Y, FEATURE_DY
    SKIN, SKIN_S = p.skin
    RATIO = _ratio(SKIN, SKIN_S)
    IRIS_A, IRIS_B = p.iris
    EYE_X, EYE_Z, EYE_DY, EYE_S = p.placement
    MOUTH_Y, FEATURE_DY = p.mouth_y, p.feature_dy
    EYE_TOP_SCALE, EYE_LOWER_DROP, EYE_CORNER_LIFT, EYE_WIDTH_SCALE = p.shaping
    MARGIN, TOP, WEDGE, LOWER, CREASE = p.contours
    LASH = p.lashes
    _STYLE = p.style
    INK, SCALP = _STYLE["ink"], _STYLE["scalp"]
    BROW, FROWN = _STYLE["brow"]["arch"], _STYLE["brow"]["pressed"]
    _PIC.clear()


PORTRAIT_REVISION: Final[str] = value("facedraw", "revision")


def configure() -> None:
    """Resolve per-eye drawings once, always starting from unmodified source coordinates."""
    data = section("facedraw")

    def drawing(name: str) -> Drawings:
        keys = data["contours"][name]
        result = {key: list(line) for key, line in keys.items()}
        for sx, up, down in data["aperture"]:
            for key, line in result.items():
                result[key] = [(x * sx, y * (up if y > 0 else down)) for x, y in line]
        return result

    root, depth, width, length = data["lash_scale"]
    lashes = [
        Lash(x * root, d * depth, w * width, direction,
             {key: (angle, size * length) for key, (angle, size) in keys.items()})
        for x, d, w, direction, keys in data["lashes"]
    ]
    apply_paint_settings(PaintSettings(
        skin=data["skin"], iris=data["iris"], placement=data["placement"],
        mouth_y=data["mouth_y"], feature_dy=data["feature_dy"], shaping=data["shaping"],
        contours=(drawing("margin"), drawing("top"), drawing("wedge"), drawing("lower"), drawing("crease")),
        lashes=lashes, style=data["style"],
    ))


def flow(a0: float, a1: float, c: float) -> float:
    """direction of a single lash at its foot: along the band; the more the lid shuts the straighter it stands out"""
    t = max(0.0, min(1.0, (c - 0.45) / 0.55))
    follow = _STYLE["lids"]["follow"]
    return a0 + ((a1 - a0 + 180) % 360 - 180) * follow * t * t * (3 - 2 * t)

FADE: Final[tuple[Place, Place]] = (
    (-18.6, -2.6),
    (-13.4, -1.0),
)  # where the white melts into the skin towards the nose

def lash_curve(foot: F64, a0: float, a1: float, length: float, w: float, n: int) -> tuple[F64, F64, F64]:
    """Centreline, normals and full widths, shared by the painted stroke and its 3-D leaf."""
    u: F64 = np.linspace(0, 1, n)
    if _STYLE["lids"]["arc"]:
        # Integrate a constant turn exactly. A short and a long leaf form one fork; their
        # endpoints must not drift when the paint and the mesh sample different counts.
        turn = math.radians(a1 - a0)
        mid = math.radians(a0) + turn * u * 0.5
        chord = u if abs(turn) < 1e-8 else 2 * np.sin(turn * u * 0.5) / turn
        p = foot + np.stack([np.cos(mid), np.sin(mid)], 1) * (length * chord)[:, None]
        an = math.radians(a0) + turn * u
        ws = w * (1 - u) ** 1.12 * np.clip(u / 0.25, 0, 1) ** 0.65
    else:
        an = np.radians(a0 + (a1 - a0) * u**1.15)
        st = length / (n - 1)
        p = foot + np.concatenate(
            [np.zeros((1, 2)), np.cumsum(np.stack([np.cos(an[:-1]), np.sin(an[:-1])], 1) * st, 0)]
        )
        ws = w * (1 - u) ** 0.80 * (0.55 + 0.45 * np.cos(np.pi * u * 0.5)) * np.clip(u / 0.34, 0, 1) ** 0.7
    return p, np.stack([-np.sin(an), np.cos(an)], 1), ws

def lash(foot: F64, a0: float, a1: float, length: float, w: float, n: int = 14) -> skia.Path:
    """A hair that leaves the band along its flow and turns up at the tip."""
    p, ns, ws = lash_curve(foot, a0, a1, length, w, n)
    return shape(p + ns * ws[:, None] / 2, (p - ns * ws[:, None] / 2)[::-1])

# ------------------------------------------------------------------ iris (drawn once per look in a unit circle, then replayed at any size)
_PIC: Final[dict[tuple[int, float, float, float, float], skia.Picture]] = {}

def _rng(k: int) -> np.random.Generator:
    return np.random.default_rng(k)

def iris_picture(side: int, glow: float, pupil: float, detail: float, tall: float = 1.0) -> skia.Picture:
    key = (side, round(glow, 3), round(pupil, 3), detail, round(tall, 3))
    if key in _PIC:
        return _PIC[key]
    if len(_PIC) > 40:
        _PIC.clear()
    rec = skia.PictureRecorder()
    PAINTER.iris(rec.beginRecording(skia.Rect.MakeLTRB(-1.2, -1.2, 1.2, 1.2)), side, glow, pupil, detail, tall)
    _PIC[key] = rec.finishRecordingAsPicture()
    return _PIC[key]

def _iris(side: int) -> dict:
    """A single palette at 0 serves both eyes; otherwise pigments are side-specific."""
    palettes = _STYLE["irises"]
    return palettes[0] if 0 in palettes else palettes[1 if side > 0 else -1]


def _caustic(cv: skia.Canvas, side: int, detail: float) -> None:
    """Broken refracted arc inside the lower iris. Its light comes from the same side in both eyes."""
    tint, light, glint = _iris(side)["caustic"]
    _ = cv.save()
    cv.scale(side, 1)
    # A coloured pool, a tilted rim and two unequal facets, rather than a white patch.
    cv.drawPath(ell(-0.05, -0.64, 0.69, 0.29), ink(tint, 0.53, blur=0.085))
    arc = [(-0.83, -0.29), (-0.55, -0.60), (-0.24, -0.74), (0.14, -0.77), (0.53, -0.65), (0.83, -0.31)]
    cv.drawPath(taper(arc, [(0, 0), (0.30, 0.17), (0.65, 0.25), (1, 0)]), ink(light, 0.49, blur=0.043))
    shard = blob([(-0.32, -0.74), (-0.19, -0.59), (0.09, -0.54), (0.22, -0.66), (0.04, -0.79), (-0.21, -0.82)])
    cv.drawPath(shard, ink(light, 0.86, blur=0.015))
    cv.drawPath(ell(-0.13, -0.69, 0.115, 0.061), ink(glint, 0.60, blur=0.016))
    cv.drawPath(taper([(0.22, -0.76), (0.35, -0.69), (0.41, -0.54)], 0.083), ink(light, 0.90, blur=0.01))
    if detail > 0:
        for x, y, size in ((-0.58, -0.21, 0.043), (-0.49, -0.33, 0.025), (0.66, -0.38, 0.038)):
            cv.drawPath(ell(x, y, size, size), ink(light, 0.87 * detail, blur=0.006))
    cv.restore()

def _almond(x: float, y: float, w: float, h: float) -> skia.Path:
    """A softly pointed dark almond rather than a blurred vertical oval."""
    tip, base = (x, y + h), (x, y - h)
    return shape(
        [tip, (x - 0.77 * w, y + 0.64 * h), (x - w, y), (x - 0.67 * w, y - 0.65 * h), base],
        [base, (x + 0.67 * w, y - 0.65 * h), (x + w, y), (x + 0.77 * w, y + 0.64 * h), tip],
    )

def draw_disc(cv: skia.Canvas, side: int, g: float, pupil: float, detail: float, tall: float = 1.0) -> None:
    """A smoky dome above, a bright hill behind the pupil and a pale fan on the floor of the eye."""
    paint = _iris(side)
    eye = _STYLE["eye"]
    dome, floor = paint["dome"], paint["floor"]
    fibre, ring, pupil_ink = paint["fibres"], paint["rim"], paint["pupil"]

    disc = ell(0, 0, 1, 1)
    d = math.radians

    cv.clipPath(disc, skia.ClipOp.kIntersect, True)
    cv.drawPath(
        disc,
        ink(
            color="#000000",
            shader=lin(
                p0=(0, 1),
                p1=(0, -0.30),
                stops=list(zip((0, 0.28, 0.58, 0.80, 1), dome, strict=True)),
            ),
        ),
    )
    if "window" in paint:
        # Window light reflected on the cool upper cap, behind the pupil and the two glints.
        _ = cv.save()
        cv.scale(side, 1)
        sheen = paint["window"]
        glass = [(-0.86, 0.21), (-0.59, 0.44), (-0.20, 0.51), (0.22, 0.43), (0.56, 0.29)]
        cv.drawPath(taper(glass, [(0, 0), (0.28, 0.25), (0.67, 0.12), (1, 0)]),
                    ink(sheen, 0.31, blur=0.054, mode=SCR))
        cv.drawPath(taper(glass[:3], 0.038), ink(sheen, 0.47, blur=0.012, mode=SCR))
        cv.restore()
    else:
        for sg in (-1, 1):
            # two breaths of sky in the dark half
            cv.drawPath(ell(0.37 * sg, 0.41, 0.125, 0.10), ink(paint["sky"], 0.46, blur=0.050, mode=SCR))
    hill: list[Place] = [
        (-1.2, -0.44),
        (-0.80, -0.14),
        (-0.42, 0.05),
        (0, 0.115),
        (0.42, 0.05),
        (0.80, -0.14),
        (1.2, -0.44),
    ]
    honey = shape(hill, [(1.2, -0.44), (1.2, -1.2)], [(1.2, -1.2), (-1.2, -1.2)], [(-1.2, -1.2), (-1.2, -0.44)])
    cv.drawPath(honey, ink(paint["horizon"], 0.75, blur=0.055))
    cv.drawPath(
        honey,
        ink(
            color="#000000",
            blur=0.010,
            shader=lin(
                p0=(0, 0.115),
                p1=(0, -1),
                stops=list(zip((0, 0.14, 0.42, 0.72, 1), floor, strict=True)),
            ),
        ),
    )
    _ = cv.save()
    cv.clipPath(honey, skia.ClipOp.kIntersect, True)
    cv.drawPath(ell(0.40 * -side, -0.30, 0.30, 0.22), ink(paint["pool"], 0.34, blur=0.10))
    if detail > 0:  # hardly visible fibres: only a close-up finds them
        r = _rng(11 if side > 0 else 23)
        n = 64
        for i in range(n):
            a = math.pi + math.pi * (i + 0.8 * r.random()) / n
            low = max(0.0, -math.sin(a))
            lt = i % 2 == 0
            r0 = 0.40 + 0.12 * r.random()
            r1 = r0 + 0.16 + 0.30 * r.random()
            w = 0.007 + 0.010 * r.random()
            wob = 0.05 * (r.random() - 0.5)
            cv.drawPath(
                taper(
                    line=[_polar(r0, a), _polar((r0 + r1) / 2, a + wob), _polar(min(r1, 0.93), a + wob * 0.4)],
                    w=[(0, 0), (0.3, w), (1, 0)],
                    n=7,
                ),
                ink(
                    color=mix(fibre[0], fibre[1], low**0.8) if lt else mix(fibre[2], fibre[3], low),
                    a=(0.20 if lt else 0.13) * detail,
                    blur=0.004,
                ),
            )
    if "caustic" in paint:
        _caustic(cv, side, detail)
    else:
        shell, lobe, seam, bead, glint = paint["shell"]
        # a small shell of light on the floor of the eye, three soft lobes
        cv.drawPath(ell(0, -0.69, 0.33, 0.24), ink(shell, 0.62, blur=0.075))
        for a0, h, al in ((-107, 0.36, 0.66), (-73, 0.36, 0.66), (-90, 0.43, 0.74)):
            a = d(a0)
            e = d(23) / 2
            cv.drawPath(
                blob(
                    [
                        _polar(0.92, a - e * 0.85),
                        _polar(0.92 - h * 0.55, a - e),
                        _polar(0.92 - h, a),
                        _polar(0.92 - h * 0.55, a + e),
                        _polar(0.92, a + e * 0.85),
                    ]
                ),
                ink(lobe, al, blur=0.020),
            )
        for a0 in (-99, -81):
            a = d(a0)
            cv.drawPath(
                taper([_polar(0.90, a), _polar(0.76, a), _polar(0.64, a * 0.985)], [(0, 0.010), (0.5, 0.016), (1, 0)], 10),
                ink(seam, 0.40, blur=0.008),
            )
        if detail > 0:
            for sg in (-1, 1):  # two small beads left and right of the pupil
                for x, y, q in ((0.53, -0.16, 0.040), (0.49, -0.34, 0.032)):
                    cv.drawPath(ell(sg * x, y, q, q), ink(bead, 0.42 * detail, blur=0.010))
                    cv.drawPath(
                        ell(sg * x - 0.010, y + 0.012, q * 0.55, q * 0.55), ink(glint, 0.62 * detail, blur=0.008)
                    )
    cv.restore()
    # Two overlapping rims, wider above than below.
    q = skia.Path()
    _ = q.addPath(disc)
    dy, rx, ry, opacity = eye["ring"]
    _ = q.addPath(ell(0, dy, rx, ry))
    q.setFillType(skia.PathFillType.kEvenOdd)
    cv.drawPath(q, ink(ring[0], opacity, blur=0.026))
    q = skia.Path()
    _ = q.addPath(disc)
    _ = q.addPath(ell(0, -0.075, 0.75, 0.80))
    q.setFillType(skia.PathFillType.kEvenOdd)
    cv.drawPath(q, ink(ring[1], 0.26, blur=0.06))
    px, py, pw, ph = 0, -0.03, eye["pupil_x"] * pupil, 0.340 * pupil * tall
    pupil_path = (_almond if eye["almond"] else ell)(px, py, pw, ph)
    w_ = min(1.0, (tall - 1.0) / 0.18)
    cv.drawPath(ell(px, py, pw * 1.12, ph * 1.08), ink(paint["pupil_edge"], 0.55, blur=0.034))
    cv.drawPath(
        pupil_path,
        ink(
            color="#000000",
            blur=0.010,
            shader=lin(
                p0=(0, py + ph),
                p1=(0, py - ph),
                stops=list(zip((0, 0.30, 0.62, 1), pupil_ink, strict=True)),
            ),
        ),
    )
    _ = cv.save()
    clip = pupil_path if eye["almond"] else ell(px, py, pw * 1.02, ph * 1.02)
    cv.clipPath(clip, skia.ClipOp.kIntersect, True)
    cv.drawPath(ell(px + 0.030, py - 0.02, pw * 0.66, ph * 0.60), ink(paint["reflex"][0], 0.18 + 0.40 * w_, blur=0.045))
    cv.drawPath(ell(px + 0.105, py + 0.030, pw * 0.46, ph * 0.36), ink(paint["reflex"][1], 0.08 + 0.74 * w_, blur=0.034))
    cv.restore()
    if "pupil_glint" in paint:
        _ = cv.save()
        cv.clipPath(honey, skia.ClipOp.kIntersect, True)
        cv.drawPath(ell(px + pw + 0.055, py + 0.035, 0.075, 0.085), ink(paint["pupil_glint"], 0.20 + 0.58 * w_, blur=0.030))
        cv.restore()
    if g > 0:
        glow, bloom = paint["glow"], paint["bloom"]
        cv.drawPath(
            disc,
            ink(
                color="#000000",
                a=g,
                mode=ADD,
                shader=rad(
                    c=(0, -0.05),
                    r=1.04,
                    stops=[
                        (0, glow[0], 0.95), (0.45, glow[1], 0.80),
                        (0.80, glow[2], 0.45), (1, glow[3], 0.10),
                    ],
                ),
            ),
        )
        cv.drawPath(
            disc,
            ink(
                color="#000000",
                a=g,
                mode=SCR,
                shader=rad(
                    c=(0, -0.05),
                    r=0.98,
                    stops=[(0, bloom[0], 0.90), (0.22, bloom[1], 0.66), (0.60, bloom[2], 0.34), (1, bloom[3], 0)],
                ),
            ),
        )
        for i in range(24):
            a = 2 * math.pi * (i + 0.5) / 24
            cv.drawPath(
                taper(
                    line=[_polar(0.27, a), _polar(0.55, a), _polar(0.92 if i % 2 else 0.76, a)],
                    w=[(0, 0.015), (0.28, 0.060), (1, 0)],
                    n=10,
                ),
                ink(paint["rays"], 0.62 * g, blur=0.010, mode=SCR),
            )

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

def iris_size(s: State, side: int = 0) -> Place:
    k = 1 - 0.09 * s.wide
    a = IRIS_A * k * (1 - 0.07 * abs(s.gaze_x))
    b = IRIS_B * k * (1 - 0.04 * abs(s.gaze_y))
    if side:
        fx, fy = _iris(side)["scale"]
        a, b = a * fx, b * fy
    return a, b

def lid_y(margin: F64, x: float) -> float:
    """height of the lid edge above x"""
    q = sample(margin, 60)
    return float(np.interp(x, q[:, 0], q[:, 1]))

LIGHT: Final[float] = 0.55  # strength of the lights of the eye in the emission picture

def _sparkle(x: float, y: float, w: float, h: float) -> skia.Path:
    """Four cusps with scooped sides, in the same space as the glints on the cornea."""
    tips = [xy(0, h), xy(w, 0), xy(0, -h), xy(-w, 0)]
    centre = xy(x, y)
    return shape(*([centre + a, centre + (a + b) * 0.22, centre + b]
                   for a, b in zip(tips, tips[1:] + tips[:1])))

def _paired_glints(
    cv: skia.Canvas, cx: float, cy: float, s: State, side: int, margin: F64, strength: float,
) -> None:
    """Use the same occlusion and clearances for the colour picture and the emission picture."""
    a, b = iris_size(s, side)
    eye = _STYLE["eye"]
    warm, specular, fleck, centre, tip = eye["catch"]
    q = s.highlight_size
    if q <= 0 or strength <= 0:
        return

    def visible(distance: float) -> float:
        v = min(1.0, max(0.0, distance / (0.62 * q)))
        return strength * v * v * (3 - 2 * v)

    # A round catchlight at the head of the pupil. Fade on contact with the lid;
    # following a half-blink all the way down would paint a white dot over the pupil.
    x = cx - 0.16 * a * side
    y = cy + 0.54 * b
    key = visible(lid_y(margin, x) - y - 0.45 * q)
    cv.drawPath(ell(x, y, 1.40 * q, 1.33 * q), ink(warm, 0.32 * key, blur=0.42, mode=SCR))
    cv.drawPath(ell(x, y, 0.90 * q, 0.94 * q), ink(specular, key, blur=0.035))
    cv.drawPath(ell(x + 1.76 * q * side, y + 0.60 * q, 0.30 * q, 0.30 * q), ink(fleck, 0.96 * key))

    # Keep even the innermost cusp off a dilated pupil; the soft halo fits inside the same radius.
    sx, sy = cx + 0.52 * a * side, cy + 0.13 * b
    w = min(2.02 * q, 0.43 * a, (0.52 - eye["pupil_x"] * s.pupil) * a - 0.50)
    star = visible(lid_y(margin, sx) - sy + 0.12 * q)
    if w <= 0 or star <= 0:
        return
    h = min(2.65 * q, 1.48 * w)
    glow = _iris(side)["halo"]
    halo = rad((sx, sy), w, [(0, centre), (0.52, glow, 0.45), (1, glow, 0)], sy=h / w)
    cv.drawPath(ell(sx, sy, w, h), ink("#000000", star, mode=SCR, shader=halo))
    glint = _sparkle if eye["glints"] == "star" else ell
    cv.drawPath(glint(sx, sy, w, h), ink(tip, star))

def lights(
    cv: skia.Canvas,
    cx: float,
    cy: float,
    s: State,
    side: int,
    margin: F64,
    k: float = 1.0,
    al: float = 0.0,
    part: int = 3,
) -> None:
    """1: key reflections; a composited picture displaces them. 2: wet glints that cross the iris rim."""
    a, _ = iris_size(s, side)
    h = s.highlight * k
    hm = h * (1 - 0.92 * al)
    eye = _STYLE["eye"]
    if h > 0 and part & 1:
        if eye["glints"] != "single":
            _paired_glints(cv, cx, cy, s, side, margin, hm)
        else:
            q = s.highlight_size
            x = cx + 0.10 * side
            y = min(cy + 3.8, lid_y(margin, x) - 0.85 - 0.86 * q)
            cv.drawPath(ell(x, y, 1.35 * q, 1.35 * q), ink(eye["catch"][0], 0.26 * hm, blur=0.45, mode=SCR))
            cv.drawPath(ell(x, y, 0.86 * q, 0.88 * q), ink(eye["catch"][1], 0.98 * hm, blur=0.05))
    if h > 0 and part & 2:
        for sg in (-1, 1):
            r_ = sg * side > 0
            ls, w = eye["rim_glints"][0 if r_ else 1]
            t_ = -0.10 if r_ else 0.02
            x, y = cx + sg * (a - 1.25), cy - 3.1
            cv.drawPath(ell(x, y, ls * 1.15, w * 1.3), ink("#FFFFFF", 0.26 * hm, blur=0.30))
            cv.drawPath(
                blob(
                    [
                        (x - ls * sg * side, y - t_ * ls),
                        (x - ls * 0.5 * sg * side, y + w * 0.86 - t_ * ls * 0.5),
                        (x + ls * 0.5 * sg * side, y + w * 0.86 + t_ * ls * 0.5),
                        (x + ls * sg * side, y + t_ * ls),
                        (x + ls * 0.5 * sg * side, y - w * 0.86 + t_ * ls * 0.5),
                        (x - ls * 0.5 * sg * side, y - w * 0.86 - t_ * ls * 0.5),
                    ]
                ),
                ink("#FFFFFF", 0.97 * hm, blur=0.06),
            )

def draw_lights(cv: skia.Canvas, cx: float, cy: float, s: State, side: int, margin: F64, k: float) -> None:
    lights(
        cv=cv,
        cx=cx,
        cy=cy,
        s=s,
        side=side,
        margin=margin,
        k=k,
        al=max(0.0, min(1.0, s.reflection)) if s.iris_reflection is not None else 0.0,
        part=3,
    )

def draw_iris(cv: skia.Canvas, cx: float, cy: float, s: State, side: int, margin: F64, detail: float) -> None:
    """iris with everything that lies on it. cv in eye space."""
    a, b = iris_size(s, side)
    disc = ell(cx, cy, a, b)
    g = max(0.0, min(1.0, s.eye_glow))
    cub = skia.SamplingOptions(skia.CubicResampler.Mitchell())
    _ = cv.save()
    cv.clipPath(disc, skia.ClipOp.kIntersect, True)
    _ = cv.save()
    cv.translate(cx, cy)
    cv.scale(a, b)
    cv.drawPicture(iris_picture(side, g, s.pupil, detail, 1 + 0.20 * s.wide))
    cv.restore()
    o = max(0.22, min(1.0, (margin[5][1] - (-10.5)) / 13.5))
    eye = _STYLE["eye"]
    sh = (1 - 0.97 * g) * eye["lid_shadow"]
    cv.drawPath(taper(margin, [(0, 1.8 * o), (0.5, 2.5 * o), (1, 2.3 * o)], 30, bias=-0.5), ink(eye["sharp"], 0.55 * sh))
    cv.drawPath(
        taper(margin, [(0, 3 * o), (0.5, 4.4 * o), (1, 3.8 * o)], 30, bias=-0.5), ink(eye["soft"], 0.18 * sh, blur=0.8)
    )
    cv.drawPath(ell(cx, cy, a - 0.16, b - 0.16), ink(eye["rim"], 0.80 * (1 - 0.45 * g), stroke=0.36, blur=0.07))
    im = s.iris_reflection
    al = max(0.0, min(1.0, s.reflection))
    # composited reflection (sun, skyline ...): screen for light, a little normal paint for its own darks
    if im is not None and al > 0:
        picture = load_rgba(im)
        q = a * 0.84 * s.reflection_size
        rc = skia.Rect.MakeLTRB(-q, -q, q, q)
        _ = cv.save()
        cv.translate(cx, cy + s.reflection_y * b)
        cv.scale(side, -1)
        for md, k in ((skia.BlendMode.kSrcOver, 0.92), (SCR, 0.30)):
            p = skia.Paint(AntiAlias=True, Alphaf=k * al)
            p.setBlendMode(md)
            cv.drawImageRect(picture, rc, cub, p)
        cv.restore()
    lights(cv, cx, cy, s, side, margin, 1.0, al if im is not None else 0.0, 1)
    t = s.tear
    if t > 0:
        cv.drawPath(
            taper(
                line=[
                    (cx - a * 0.72, cy - b * 0.55),
                    (cx - a * 0.3, cy - b * 0.78),
                    (cx + a * 0.3, cy - b * 0.80),
                    (cx + a * 0.72, cy - b * 0.52),
                ],
                w=[(0, 0), (0.3, 1.0), (0.7, 1.0), (1, 0)],
                n=24,
            ),
            ink("#FFFFFF", 0.50 * t, blur=0.25),
        )
        cv.drawPath(ell(cx + 3.0 * side, cy - 6.0, 1.0 * t, 0.75 * t), ink("#FFFFFF", 0.85 * t))
    cv.restore()
    lights(cv, cx, cy, s, side, margin, 1.0, al if im is not None else 0.0, 2)

# ------------------------------------------------------------------ eye
def eye_pose(s: State, side: int) -> Lids:
    """closure of this eye after blink, surprise, squint and gaze -> all key-drawing curves"""
    b = s.shut(side)
    b = b + 0.30 * s.squint * (1 - b)
    gy = s.gaze_y
    c = min(1.0, max(-1.0, b - s.wide * (1 - b) - (0.10 if gy > 0 else 0.22) * gy * (1 - b)))
    m, t, w, l_, cr = (np.array(morph(k, c), dtype=float, copy=True) for k in (MARGIN, TOP, WEDGE, LOWER, CREASE))
    if EYE_WIDTH_SCALE != 1.0 or EYE_TOP_SCALE != 1.0 or EYE_LOWER_DROP != 1.0 or EYE_CORNER_LIFT != 0.0:
        opened = 1.0 - min(1.0, max(0.0, c))
        for a_ in (m, t, w, cr):
            a_[:, 0] *= EYE_WIDTH_SCALE
            pos = a_[:, 1] > 0
            a_[pos, 1] *= 1.0 + (EYE_TOP_SCALE - 1.0) * opened
            a_[:, 1] += EYE_CORNER_LIFT * opened * np.clip((a_[:, 0] - 5.0) / 25.0, 0.0, 1.0) ** 1.4
        l_[:, 0] *= EYE_WIDTH_SCALE
        neg = l_[:, 1] < 0
        l_[neg, 1] *= 1.0 + (EYE_LOWER_DROP - 1.0) * opened
        l_[:, 1] += 0.45 * EYE_CORNER_LIFT * opened * np.clip((l_[:, 0] - 5.0) / 25.0, 0.0, 1.0) ** 1.4
    cr = cr - xy(0, 2.6 * min(1.0, max(0.0, -s.brow_angle)) * (1 - b))  # the pressed brow pushes the fold down
    # Lowering the brow can also release the lower lid; keep the outer corner attached.
    gl = _STYLE["eye"]["frown_release"] * frown(s) * max(0.0, 1 - 2 * b) * (1 - s.squint)
    if gl > 0:
        l_ = l_ * (1 - gl) + np.asarray(LOWER[-1], float) * gl
        w = w.copy()
        w[1] = l_[0]
    if s.squint > 0:
        l_ = l_ + np.array([0, 1.8 * s.squint * (1 - b)]) * np.sin(np.linspace(0, np.pi, len(l_)))[:, None]
    iris_y = 2.8 * gy + _iris(side)["offset_y"]
    return Lids(
        closure=c,
        margin=m,
        top=t,
        wedge=w,
        lower=l_,
        crease=cr,
        gap=shape(m, [m[-1], w[0], w[1]], l_),
        iris=(5.0 * (s.gaze_x + (s.gaze_xl if side > 0 else s.gaze_xr)) * side, iris_y),
    )

def lids(s: State) -> tuple[float, float]:
    """closure of her left and right eye, -1 wide open .. 0 calm .. 1 closed: what the lashes with body
    (the local lash generator) follow"""
    return round(float(eye_pose(s, 1).closure), 4), round(float(eye_pose(s, -1).closure), 4)

def draw_ball(cv: skia.Canvas, s: State, side: int, e: Lids, detail: float) -> None:
    """eyeball and iris inside the lids"""
    c, ms, l_ = e.closure, e.margin, e.lower
    if c > 0.985:
        return
    cx, cy = e.iris
    _ = cv.save()
    cv.clipPath(e.gap, skia.ClipOp.kIntersect, True)
    _ = cv.saveLayer()
    eye = _STYLE["eye"]
    whites = eye["whites"]
    cv.drawPath(e.gap, ink("#000000", shader=lin((0, 6), (0, -10), whites)))
    q = sample(ms, 40)
    u = np.linspace(0, 1, 40)
    k = max(0.0, min(1.0, (c - 0.30) / 0.25))
    dp = np.interp(u, [0, 0.30, 0.62, 1], [1.6, 3.1, 3.6, 4.4]) * (1 - 0.25 * k)
    dp *= eye["depth"]
    lo = q - np.stack([u * 0, dp], 1)
    # crisp shade of the lid, cool
    cv.drawPath(shape(q[::3], [q[-1], lo[-1]], lo[::-1][::3], [lo[0], q[0]]), ink(eye["shadow"], 0.92))
    cv.drawPath(taper(ms, [(0, 2.0), (0.5, 3.0), (1, 3.0)], 30, bias=-0.5), ink(eye["smoke"], 0.36, blur=0.8))
    cv.drawPath(taper(l_, [(0, 0), (0.35, 1.1), (0.7, 0.8), (1, 0)], 30), ink(eye["lower"], 0.7, blur=0.45))
    m = skia.Paint()
    m.setBlendMode(skia.BlendMode.kDstIn)
    m.setShader(lin(*FADE, [(0, "#000000", 0), (0.22, "#000000", 0.10), (0.72, "#000000", 0.85), (1, "#000000", 1)]))
    cv.drawPaint(m)
    cv.restore()  # towards the nose the white melts into the skin
    a, bs = iris_size(s, side)
    cv.drawPath(ell(cx, cy, a + 0.40, bs + 0.40), ink(eye["occlusion"], 0.30, blur=0.45))
    PAINTER.eye(cv, cx, cy, s, side, ms, detail)
    # rosy water line on the lower lid
    cv.drawPath(
        taper(l_, [(0, 0), (0.22, 0.40), (0.52, 0.30), (0.74, 0), (1, 0)], 30, bias=0.2),
        ink(eye["waterline"], 0.46, blur=0.10),
    )
    t = min(1.0, s.tear)
    if t > 0:  # water on the lower lid: a clear body, a bright upper edge, a bead at the outer corner
        q = sample(l_, 60)
        u = np.linspace(0, 1, 45)
        w = (1.9 * t) * np.sin(np.pi * np.clip(u * 1.02, 0, 1)) ** 0.6
        body = q[5:50] + np.stack([u * 0, w * 0.5], 1)
        cv.drawPath(taper(body, [(k, v) for k, v in zip(u[::4], w[::4])], 45), ink(eye["film"], 0.46 * min(1, 1.5 * t)))
        cv.drawPath(
            taper(q[7:48] + np.stack([u[2:43] * 0, w[2:43] * 0.96], 1), [(0, 0), (0.2, 0.42), (0.6, 0.34), (1, 0)], 40),
            ink("#FFFFFF", 0.95 * min(1, 1.5 * t)),
        )
        cv.drawPath(taper(q[14:40] + xy(0, 0.42), [(0, 0), (0.5, 0.30), (1, 0)], 24), ink("#FFFFFF", 0.70 * t))
        b = q[8] + xy(-1.2, 1.25 * t)
        cv.drawPath(ell(b[0], b[1], 1.55 * t, 1.25 * t), ink(eye["drop"], 0.75 * min(1, 1.5 * t)))
        cv.drawPath(ell(b[0] - 0.35, b[1] + 0.35, 0.62 * t, 0.46 * t), ink("#FFFFFF", 0.98))
        cv.drawPath(
            taper(
                line=[b + xy(-1.2 * t, -0.5 * t), b + xy(0, -1.05 * t), b + xy(1.2 * t, -0.4 * t)],
                w=[(0, 0), (0.5, 0.22), (1, 0)],
                n=10,
            ),
            ink(eye["edge"], 0.60 * t),
        )
    cv.restore()

def band(m: F64, t: F64, ws: F64, c: float) -> tuple[skia.Path, list[skia.Path]]:
    """outline of the lash band and the list of single lashes, from the margin, top and wedge of the lids at the
    closure c"""
    b = shape(t[:10], t[9:], [t[-1], ws[4], ws[3], ws[2], ws[1]], [ws[1], ws[0], m[-1]], m[::-1])
    fl: list[skia.Path] = []
    t0 = sample(TOP[0], 120)
    tk = sample(t, 120)
    tg: F64 = np.degrees(np.unwrap(np.arctan2(*np.gradient(tk, axis=0).T[::-1])))
    for hair in LASH:
        i = int(np.argmin(np.abs(t0[:, 0] - hair.x)))
        r = (t[5][1] - m[5][1]) / (TOP[0][5][1] - MARGIN[0][5][1])
        a1, ls = morph(hair.keys, c)
        a = tk[i] + xy(math.sin(math.radians(tg[i])), -math.cos(math.radians(tg[i]))) * hair.depth * r
        if ls > 0.5:
            a0 = tg[i] + (0 if hair.flow > 0 else 180)
            a1 = a0 + (a1 - a0 + 180) % 360 - 180
            fl.append(lash(a, flow(a0, a1, c), a1, ls, hair.width * min(1.0, ls / 4.5)))
    if c > 0.90 and _STYLE["lids"]["seal"]:
        k = min(1.0, (c - 0.90) / 0.08)
        # no pinhole where the lids meet at the outer corner
        fl.append(ell(m[-1][0] - 0.5, m[-1][1] + 0.30, 1.5 * k, 0.70 * k))
    return b, fl

def draw_lids(cv: skia.Canvas, e: Lids, detail: float) -> skia.Path:
    """everything round the ball; notes the ink on the lower lid in e.low and returns the lashes"""
    c, ms, t, ws, l_, cr = e.closure, e.margin, e.top, e.wedge, e.lower, e.crease
    lids = _STYLE["lids"]
    op = 1 - max(0.0, min(1.0, (c - 0.72) / 0.28))
    tip = t[-1]
    lc = (cr[3] + t[5]) / 2
    lh = abs(cr[3][1] - t[5][1]) * 0.5 + 2.0
    _ = cv.save()
    cv.clipPath(
        shape(cr, [cr[-1], (t[-4] + cr[-1]) / 2, t[-4]], t[::-1][3:], [t[0], (t[0] + cr[0]) / 2, cr[0]]),
        skia.ClipOp.kIntersect,
        True,
    )
    cv.drawPaint(
        ink(
            color="#000000",
            a=0.50,
            shader=rad(
                c=(lc[0] - 1.0, lc[1] - 0.4),
                r=21,
                stops=lids["base"],
                sx=1.0,
                sy=max(0.22, lh / 21),
            ),
        )
    )
    cv.restore()  # lid between crease and lashes
    # warm outer corner
    cv.drawPath(
        taper([ws[1] + xy(0.6, -0.9), ws[2] + xy(2.2, -1.4), ws[3] + xy(4.6, -2.0)], [(0, 0), (0.5, 2.6), (1, 0)], 20),
        ink(lids["corner"], 0.26, blur=1.2),
    )
    # the fold: a fine dark line and, over its inner half, a lighter one that runs beside it
    cq = sample(cr, 40)
    fold = lids["fold"]
    cv.drawPath(
        taper(cr + xy(0, 0.34), [(0, 0), (0.12, 0.30), (0.40, 0.80), (0.70, 0.50), (1, 0)], 34),
        ink(lids["wash"], 0.60 * fold, blur=0.08),
    )
    cv.drawPath(taper(cq[1:37], [(0, 0), (0.22, 0.38), (0.55, 0.44), (0.85, 0.24), (1, 0)], 36),
                ink(lids["crease"], 0.90 * fold))
    cv.drawPath(
        taper(
            line=cq[2:25] + np.stack([np.zeros(23), np.interp(np.linspace(0, 1, 23), [0, 1], [1.5, 0.85])], 1),
            w=[(0, 0), (0.45, 0.26), (1, 0)],
            n=24,
        ),
        ink(lids["crease_edge"], 0.62 * fold),
    )
    k = 0.30 + 0.70 * op
    # lower lid: a breath of ink where the iris stands on it, then loose small lashes with air between them
    q = sample(l_, 60)
    low = taper(q[13:38], [(0, 0), (0.20, 0.26), (0.50, 0.34), (0.80, 0.24), (1, 0)], 26)
    e.low = low
    cv.drawPath(low, ink(lids["rim"], 0.80 * op))
    cv.drawPath(
        taper(q[4:46] - xy(0, 0.75), [(0, 0), (0.30, 0.34), (0.72, 0), (1, 0)], 30), ink(lids["tint"], 0.45 * k, blur=0.12)
    )
    if "crescent" in lids and op > 0.02:
        # A crescent of reflected skin light below the lower lashes, following the squint.
        cv.drawPath(taper(q[6:40] - xy(0, 1.8), 0.85, 22), ink(lids["crescent"][0], 0.64 * op, blur=0.30))
        cv.drawPath(taper(q[9:36] - xy(0, 2.65), 0.35, 22), ink(lids["crescent"][1], 0.33 * op, blur=0.28))
    if op > 0.02:
        for j, dx, dy, w in (
            (4, 1.55, -0.95, 0.34),
            (9, 1.25, -1.40, 0.42),
            (15, 0.85, -1.65, 0.44),
            (21, 0.30, -1.55, 0.40),
            (28, -0.25, -1.25, 0.32),
        ):
            sx, sy, sw, ox, oy = lids["ticks"]
            dx, dy, w = sx * dx, sy * dy, sw * w
            p = q[j] + xy(ox, oy)
            cv.drawPath(
                taper(
                    line=[p, p + xy(dx * 0.30, dy * 0.30), p + xy(dx * 0.70, dy * 0.70), p + xy(dx, dy)],
                    w=[(0, w * 1.05), (0.30, w * 0.92), (0.65, w * 0.50), (1, 0)],
                    n=12,
                ),
                ink(lids["tick"], 0.92 * op),
            )
    bd, fl = band(ms, t, ws, c)
    allp = skia.Path(bd)
    for f in fl:
        allp = skia.Op(allp, f, skia.PathOp.kUnion_PathOp) or allp
    x0, x1 = ms[0][0] - 1, tip[0]
    cv.drawPath(
        allp,
        ink(
            color="#000000",
            shader=lin(
                p0=(x0, 0),
                p1=(x1, 0),
                stops=lids["band"],
            ),
        ),
    )
    _ = cv.save()
    cv.clipPath(allp, skia.ClipOp.kIntersect, True)
    mc = ms[-1]
    # rust-brown corner
    cv.drawPath(
        shape(
            [mc + xy(-0.2, 0.6), ws[0] + xy(0.40, 0), ws[1]],
            [ws[1], ws[2], ws[3], ws[4]],
            [
                ws[4],
                ws[4] * 0.55 + mc * 0.45 + xy(0.1, 1.0),
                ws[4] * 0.25 + mc * 0.75 + xy(0.1, 0.8),
                mc + xy(-0.2, 0.6),
            ],
        ),
        ink(
            color="#000000",
            a=0.94 * op,
            blur=0.10,
            shader=lin(
                p0=mc + xy(3.6, 2.6),
                p1=ws[1],
                stops=lids["wing"],
            ),
        ),
    )
    if detail > 0:  # quiet strands along the flow, which parts in the middle of the lid
        r = _rng(3)
        m = sample(ms, 100)
        tp = sample(t, 100)
        for i in range(46):
            u = 0.03 + 0.95 * (i + 0.9 * r.random()) / 46
            j = int(u * 99)
            fw = 1 if u > 0.36 else -1
            q = min(99, max(0, j + fw * int(12 + 14 * r.random())))
            v0 = 0.05 + 0.70 * r.random()
            v1 = min(1.02, v0 + 0.12 + 0.30 * r.random())
            a = m[j] * (1 - v0) + tp[j] * v0
            b = m[q] * (1 - v1) + tp[q] * v1
            col, al = lids["strands"][i % len(lids["strands"])]
            cv.drawPath(
                taper(
                    line=[a, (a + b) / 2 + xy(0.10 * fw, 0.10), b],
                    w=[(0, 0), (0.35, 0.14 + 0.34 * r.random()), (1, 0)],
                    n=12,
                ),
                ink(col, al * detail),
            )
        # a soft sheen on the thickest part of the band
        for u0, u1, v, w, al in (
            (0.30, 0.42, 0.58, 0.55, 0.40),
            (0.44, 0.54, 0.66, 0.70, 0.46),
            (0.56, 0.61, 0.60, 0.42, 0.34),
        ):
            a = m[int(u0 * 99)] * (1 - v) + tp[int(u0 * 99)] * v
            b = m[int(u1 * 99)] * (1 - v) + tp[int(u1 * 99)] * v
            cv.drawPath(
                taper([a, (a + b) / 2 + xy(0, 0.16), b], [(0, 0), (0.4, w), (1, 0)], 12),
                ink(lids["silk"], al * 0.55 * detail, blur=0.16),
            )
    mt = (ms[5] + t[5]) / 2 + xy(1.2, 0.55)
    hh = max(0.2, (t[5][1] - ms[5][1]) * 0.26)
    cv.drawPath(ell(mt[0], mt[1], 4.6, hh), ink(lids["sheen"], 0.40 * op, blur=0.75))
    # one soft sheen on the thickest part
    cv.drawPath(ell(mt[0] + 0.6, mt[1] + 0.25, 2.0, hh * 0.6), ink(lids["lustre"], 0.28 * op, blur=0.45))
    cv.drawPath(taper(ms, [(0, 0.1), (0.2, 0.55), (0.8, 0.55), (1, 0.2)], 40, bias=0.5), ink(lids["stroke"], 0.85))
    cv.restore()
    return allp

def draw_eye(cv: skia.Canvas, s: State, side: int, detail: float = 1.0) -> Lids:
    e = eye_pose(s, side)
    draw_ball(cv, s, side, e, detail)
    e.lash = PAINTER.lids(cv, e, detail)
    return e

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
    x, y, distance = tear["origin"][side]
    rim = np.array(tear["rim"])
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

def draw_mouth(cv: skia.Canvas, s: State) -> None:
    k = s.mouth_skew
    if not k:
        _mouth(cv, s)
        return
    _ = cv.save()
    cv.translate(0.9 * k, MOUTH_Y + 0.35 * abs(k))
    cv.concat(skia.Matrix.MakeAll(1, 0, 0, 0.17 * k, 1, 0, 0, 0, 1))
    cv.translate(0, -MOUTH_Y)
    _mouth(cv, s)
    cv.restore()

def _lip_arc(cv: skia.Canvas, tint: float) -> None:
    """A continuous closed bow with a separate gloss pass."""
    lips = _STYLE["lips"]
    width, offset, rise, edge = lips["arc"]
    t = np.linspace(-1., 1., 45)
    arc = np.column_stack((width*t, MOUTH_Y + offset + rise*t*t + edge*t**4))
    cv.drawPath(taper(arc, 1.54, 72), ink(lips["wash"], .19*tint, blur=.63))
    cv.drawPath(taper(arc, lips["widths"], 76), ink("#000000", shader=lin(arc[0], arc[-1], lips["gradient"]), blur=.13))
    cv.drawPath(taper(arc[8:-8] - xy(0,1.40),1.46,44),ink(lips["lower"],.18*tint,blur=.61))
    cv.drawPath(taper(arc[16:28] - xy(0,1.30),.51,32),ink(lips["gloss"],.71*tint,blur=.22))


def _mouth(cv: skia.Canvas, s: State) -> None:
    lips = _STYLE["lips"]
    w, cor, mid, op, lw, tint = mouth_vec(s.mouth)
    a = max(0.0, s.open)
    op = op + a * (3.2 + 0.55 * op + max(0, cor) * 1.3)
    w = w * (1 - 0.10 * min(1, a))
    y = MOUTH_Y
    up = np.array(
        [
            (-w, cor),
            (-w * 0.62, cor * 0.42 + mid * 0.55),
            (-w * 0.24, mid),
            (0, mid - 0.16),
            (w * 0.24, mid),
            (w * 0.62, cor * 0.42 + mid * 0.55),
            (w, cor),
        ]
    ) + xy(0, y)
    if op < 0.25:  # closed: dark corners, the middle stays a rose breath
        if "arc" in lips:
            _lip_arc(cv, tint)
            return
        wash, line, corner = lips["outline"]
        cv.drawPath(
            taper(up + xy(0, 0.10), [(0, 0), (0.2, 1.0), (0.5, 1.25), (0.8, 1.0), (1, 0)], 40),
            ink(wash, 0.62 * tint, blur=0.22),
        )
        q = sample(up, 60)
        cv.drawPath(
            taper(
                line=q,
                w=[
                    (0, 0.20),
                    (0.05, 0.50),
                    (0.22, 0.40),
                    (0.38, 0.20),
                    (0.5, 0.14),
                    (0.62, 0.20),
                    (0.78, 0.40),
                    (0.95, 0.50),
                    (1, 0.20),
                ],
                n=50,
            ),
            ink(line, 0.55),
        )
        cv.drawPath(taper(q[:22], [(0, 0.12), (0.16, 0.50), (0.50, 0.40), (1, 0)], 24), ink(corner, 0.92))
        cv.drawPath(taper(q[38:], [(0, 0), (0.50, 0.40), (0.84, 0.50), (1, 0.12)], 24), ink(corner, 0.92))
    else:  # open: thin upper line, soft dark inside, a hint of tongue
        f = min(1.0, op / 1.2)
        up = np.array(
            [(-w, cor), (-w * 0.60, cor * 0.36 + mid * 0.74), (0, mid), (w * 0.60, cor * 0.36 + mid * 0.74), (w, cor)]
        ) + xy(0, y)
        k = 0.62 + 0.30 * (lw - 0.55)
        lo = np.array(
            [
                (w, cor),
                (w * k * 1.12, cor * 0.42 + mid - op * 0.62),
                (w * 0.46, mid - op * 0.98),
                (0, mid - op * 1.06),
                (-w * 0.46, mid - op * 0.98),
                (-w * k * 1.12, cor * 0.42 + mid - op * 0.62),
                (-w, cor),
            ]
        ) + xy(0, y)
        g = shape(up, lo)
        q = max(-1.0, min(1.0, s.mouth_turn))
        sg = 1 if q >= 0 else -1
        q = abs(q)
        hh = op / 2.5
        bb = 1.85 - 3.15 * hh

        def placed(line: list[Place]) -> F64:
            return np.array([(sg * x * w, bb + v * hh) for x, v in line]) + xy(0, y)

        # three-quarter view: level lower edge, long point towards the camera, blunt far corner on +x (mirrored for
        # the other side)
        if q > 0:
            u_ = placed([(-1.04, 0), (-0.62, 1.60), (-0.04, 3.15), (0.62, 3.22), (1.0, 2.35)])
            b_ = placed(
                [(1.0, 2.35), (0.95, 0.10), (0.60, -0.12), (0.10, -0.15), (-0.40, -0.12), (-0.80, -0.06), (-1.04, 0)]
            )
            if sg < 0:
                u_ = u_[::-1]
                b_ = b_[::-1]
            up = up * (1 - q) + u_ * q
            lo = lo * (1 - q) + b_ * q
            g = shape(up, lo)
        cv.drawPath(taper(lo[1:-1], [(0, 0), (0.5, 1.5), (1, 0)], 40, bias=0.5), ink(lips["shade"], 0.60 * tint, blur=0.30))
        _ = cv.save()
        cv.clipPath(g, skia.ClipOp.kIntersect, True)
        if "cavity" in lips:
            cv.drawPath(g, ink("#000000", shader=lin((0, y + mid), (0, y + mid - op), lips["cavity"])))
            cv.drawPath(ell(0, y + mid - op, w * 0.75, op * 0.43), ink(lips["tongue"], 0.88 * (1 - q)))
        else:
            base, shadow, tongue, gloss = lips["interior"]
            cv.drawPath(g, ink(base))
            cv.drawPath(shape(up + xy(0, 0.4), lo + xy(0, op * 0.50)), ink(shadow, 0.80))
            cv.drawPath(ell(0, y + mid - op * 1.10, w * 0.56, max(0.45, op * 0.42)), ink(tongue, 0.96 * (1 - q)))
            cv.drawPath(ell(0, y + mid - op * 0.98, w * 0.30, op * 0.14), ink(gloss, 0.60 * (1 - q), blur=0.25))
        if q > 0:
            far = placed(
                [(-0.86, 0.18), (-0.42, 1.35), (0.12, 1.80), (0.46, 1.62), (0.60, 0.80), (0.52, 0.10), (-0.10, 0.02)]
            )
            cv.drawPath(blob(far), ink(lips["turned"], 0.98 * q, blur=0.05))
        if q > 0.3 and op > 1.4:
            cv.drawPath(
                blob(placed([(-0.18, 2.62), (0.06, 3.02), (0.58, 3.02), (0.70, 2.70), (0.60, 2.18), (0.08, 2.12)])),
                ink(lips["side_teeth"], 0.96 * min(1.0, (op - 1.4) / 0.8)),
            )
        elif cor <= 1.0 and op > 1.4 and mid <= lips.get("hide_teeth_above", math.inf):
            h = 0.72 * min(1.0, (op - 1.4) / 0.8)
            t_ = up + xy(0, -0.12)
            # upper teeth
            cv.drawPath(
                shape(
                    t_[1:-1],
                    [t_[-2], t_[-2] - xy(0.5, 0.62 * h)],
                    (t_[1:-1] * xy(0.94, 1) - xy(0, 0.95 * h))[::-1],
                    [t_[1] + xy(0.5, -0.62 * h), t_[1]],
                ),
                ink(lips["upper_teeth"], 0.85 * h),
            )
        if cor > 1.0 and op > 2.2:
            h = min(1.0, (op - 2.2) / 1.6)
            cv.drawPath(
                shape(
                    up + xy(0, 0.3),
                    [
                        up[-1] + xy(0, 0.3),
                        (w * 0.66, y + cor * 0.44 + mid - op * 0.12),
                        (0, y + mid - op * 0.24 * h),
                        (-w * 0.66, y + cor * 0.44 + mid - op * 0.12),
                        up[0] + xy(0, 0.3),
                    ],
                ),
                ink(lips["smiling_teeth"], 0.96 * h),
            )
        cv.restore()
        cv.drawPath(
            taper(lo, [(0, 0.10), (0.14, 0.30), (0.5, 0.22), (0.86, 0.30), (1, 0.10)], 50), ink(lips["lower_line"], 0.80 * f)
        )
        cv.drawPath(
            taper(up, [(0, 0.12), (0.10, 0.52), (0.5, 0.42), (0.90, 0.52), (1, 0.12)], 50), ink(lips["upper_line"], 0.95)
        )
    yy = y + mid - max(op * 1.05, 0) - 3.9
    # shadow below the lip
    cv.drawPath(
        taper([(-3.7, yy + 0.35), (0, yy - 0.10), (3.7, yy + 0.35)], [(0, 0), (0.5, 1.25), (1, 0)], 20),
        ink(lips["chin"], 0.44, blur=0.45),
    )
    if cor > 1.2:  # small lift marks beside a smile
        for sg in (-1, 1):
            cv.drawPath(
                taper(
                    line=[
                        (sg * (w + 0.1), y + cor + 0.55),
                        (sg * (w + 0.75), y + cor + 0.15),
                        (sg * (w + 0.85), y + cor - 0.7),
                    ],
                    w=[(0, 0), (0.5, 0.30), (1, 0)],
                    n=10,
                ),
                ink(lips["dimples"], 0.50),
            )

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
        if volumetric():
            if region == "mouth":
                y = MOUTH_Y + FEATURE_DY
                return (-20.0, y - 17.0, 20.0, y + 9.0)
            if region in ("eye_l", "eye_r", "brow_eye_l", "brow_eye_r", "eyes"):
                # Key drawings are mappings, not single arrays. Include their complete envelope.
                x0, _, x1, _ = REGIONS[region]
                ys = [y for keys in (MARGIN, TOP, WEDGE, LOWER, CREASE) for line in keys.values() for _, y in line]
                top = max(30., max(ys))
                if not region.startswith("eye_"):
                    top = max(top, max(y for _, y in BROW) + _STYLE["brow"]["lift"][0])
                return x0, EYE_DY + EYE_S * min(ys) - 4., x1, EYE_DY + EYE_S * top + 4.
        return REGIONS[region]
    x0, y0, x1, y1 = map(float, region)
    return x0, y0, x1, y1

@overload
def draw_face(
    s: State, px: int, region: str | Box | None = None, with_glow: Literal[False] = False, detail: float = 1.0,
    *, physical_mouth: bool = False,
) -> U8: ...

@overload
def draw_face(
    s: State, px: int, region: str | Box | None, with_glow: Literal[True], detail: float = 1.0,
    *, physical_mouth: bool = False,
) -> tuple[U8, U8]: ...

def draw_face(
    s: State, px: int, region: str | Box | None = None, with_glow: bool = False, detail: float = 1.0,
    *, physical_mouth: bool = False,
) -> U8 | tuple[U8, U8]:
    """Paint one state. region: name in REGIONS or (x0,y0,x1,y1) in mm; px = width in pixels. Returns uint8 (H,W,4),
    and the emission picture (H,W,3) when with_glow."""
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
    sculpted = volumetric()
    _ = cv.save()
    cv.translate(0, FEATURE_DY)
    draw_blush(cv, s)
    draw_nose(cv, s)
    if not (sculpted and physical_mouth):
        draw_mouth(cv, s)
    cv.restore()
    white = ink("#FFFFFF")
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
    poses: dict[int, Lids] = {}
    for sd in (-1, 1):
        eye(cv, sd)
        eye(mc, sd)
        draw_socket(cv, s)
        bp = draw_brow(cv, s, sd)
        mc.drawPath(bp, ink("#FFFFFF", 0.97, blur=0.10))
        if sculpted:
            # The geometry owns the eyeball, pupil and emission. Only paint the skin here.
            if "lid_light" in _STYLE and (not physical_mouth or s.shut(sd) < .72):
                _lid_light(cv)
            if "cheek_tear" in _STYLE:
                _tear_track(cv, s, sd)
        else:
            e = draw_eye(cv, s, sd, detail)
            poses[sd] = e
            if e.closure < 0.985:
                _ = mc.saveLayer()
                mc.drawPath(e.gap, ink("#CCCCCC"))
                q = skia.Paint()
                q.setBlendMode(skia.BlendMode.kDstIn)
                q.setShader(lin(*FADE, [(0, "#000000", 0), (0.72, "#000000", 0.85), (1, "#000000", 1)]))
                mc.drawPaint(q)
                mc.restore()
            mc.drawPath(e.lash, white)
        cv.restore()
        mc.restore()
    out = arr(su)
    out[..., 3] = arr(mk)[..., 0]
    if not with_glow:
        return out
    g = max(0.0, min(1.0, s.eye_glow))
    gl = np.zeros((h, w, 3), np.uint8)
    if not poses:
        return out, gl
    # they give way to the glow from inside step by step, never from one frame to the next
    if g < 1 and s.highlight > 0:
        gu, gc = surf(paint_color("#000000"))
        n_ = 0
        for sd in (-1, 1):
            e = poses[sd]
            if e.closure >= 0.985:
                continue
            n_ += 1
            eye(gc, sd)
            gc.clipPath(e.gap, skia.ClipOp.kIntersect, True)
            draw_lights(gc, *e.iris, s, sd, e.margin, LIGHT * (1 - g))
            q = ink("#000000")
            gc.drawPath(e.low, q)
            gc.drawPath(e.lash, q)
            gc.restore()
        if n_:
            gl = arr(gu)[..., :3].copy()
    if g > 0:
        gu, gc = surf(paint_color("#000000"))
        for sd in (-1, 1):
            e = poses[sd]
            if e.closure >= 0.985:
                continue
            eye(gc, sd)
            gc.clipPath(e.gap, skia.ClipOp.kIntersect, True)
            PAINTER.eye(gc, *e.iris, s, sd, e.margin, detail)
            q = ink("#000000")
            gc.drawPath(e.low, q)
            gc.drawPath(e.lash, q)
            gc.restore()
        a = arr(gu)[..., :3].astype(np.float32) / 255
        lum = a @ np.array([0.35, 0.5, 0.15], np.float32)
        # dark rim and lashes stay dark, apply the colour response only to emissive areas
        gl = np.maximum(
            gl,
            (
                np.clip(
                    a ** np.array(_STYLE["eye"]["emission_power"], np.float32) * np.clip(lum * 1.55 - 0.16, 0, 1)[..., None] * g, 0, 1
                )
                * 255
                + 0.5
            ).astype(np.uint8),
        )
    return out, gl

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

@final
@dataclass(slots=True)
class Painter:
    """Replaceable drawing passes for detail shots, in eye-local coordinates."""

    iris: Callable[[skia.Canvas, int, float, float, float, float], None]
    eye: Callable[[skia.Canvas, float, float, State, int, F64, float], None]
    lids: Callable[[skia.Canvas, Lids, float], skia.Path]

PAINTER: Final[Painter] = Painter(iris=draw_disc, eye=draw_iris, lids=draw_lids)

# Consumers may bind a landmark by importing it directly. Resolve before exposing the module.
configure()
