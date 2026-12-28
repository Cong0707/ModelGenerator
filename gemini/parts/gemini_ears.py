from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini V7 ears: original-cut-out curved wing ears with layered plush interior.

    The fitted outline keeps the V6 height span (Z 1.64298..1.74300, below the ahoge)
    and the same packed 2K atlas, materials, object count and crown-rooted depth.
    V7g seats that complete ear 16mm inward and 15mm lower in rest space (final rest
    Z 1.62798..1.72800), so its lower root stays behind the crown instead of leaving a
    background hole under the ear.  The shell outline
    is now fitted row-by-row to the transparent design cut-outs head_fin_L/R with two
    smooth Chebyshev curves per side (R fitted to the slightly asymmetric original R
    cut-out), then compensated 0.8mm outward for Catmull-Clark/alpha-threshold shrink.
    The front silhouette is a horizontal-slice height field: both ends taper to a
    point, the lower tail narrows in depth too (no folded rings), and the visible rim
    rolls roundly.  The blush lining is shifted to the outer/right chamber; the four
    scalloped plush fan sheets fill the lower/left chamber, staying inside the lens.
    The fan sheets trim only their innermost lower tail (u<0: squeeze .25, lift .02 t)
    so they clear the crown volume; all other points stay as fitted.  All parts keep
    exact head weights and one packed 2048² sRGB atlas (unchanged).
    Axes: +X=.L, front=-Y, Z up, metres.
    """

    import math
    from pathlib import Path

    from common import toon
    from common.rig import Ctx

    from PIL import Image, ImageDraw, ImageFilter
    import bpy
    import numpy as np

    # ---------------------------------------------------------------------------
    # Geometry envelope (character-left; mirror X for right)
    # ---------------------------------------------------------------------------
    # V7 ear outline, fitted to the original transparent design cut-outs head_fin_L/R.
    # t runs from the lower tail (0) to the tip (1); both bounds are smooth Chebyshev
    # curves in rest-pose metres.  Height/top stay at V6 values (no global H change).
    TARGET_Z_BASE = 1.64298
    TARGET_Z_TIP = 1.74300
    OUTWARD_BIAS = 0.0008  # compensate Catmull-Clark/alpha-threshold inward shrink of the rolled rim
    # Lead P0 (pilotD ear-bottom see-through gap): seat the complete ear 16 mm inward
    # and 15 mm lower in rest space.  Pure translation leaves the local part silhouette
    # (and therefore local equal-height IoU) unchanged while burying the lower root
    # behind the crown/buns so no background shows between ear and hair.
    INSTALL_INWARD = 0.016
    INSTALL_DROP = -0.015
    # L ear (fitted to head_fin_L) and R ear (fitted to the horizontally mirrored head_fin_R);
    # the original right cut-out is slightly different, so each side matches its own design.
    TARGET_XL_CHEB = (
        0.0961924730226, 0.00183008420681, 0.0231168410010, 0.0102056545541,
        -0.00225452846209, -0.00472928716400, -0.00123188154358, 0.00143774414743,
        0.000993388801651, -0.000402395585836, -0.000578987390936, 0.000236058810835,
        0.000563842796196, 0.000121699084699, -0.000324130505964, -0.000197040205676,
        0.000179753887842, 0.000263442101672, -0.0000573081036482, -0.000196234694847,
        -0.0000450387274257,
    )
    TARGET_XR_CHEB = (
        0.123537537705, 0.00799601954291, -0.00513824620591, 0.000215258742394,
        -0.000736244676512, -0.000130409406643, -0.000389264890978, 0.000214932621920,
        -0.0000425397482150, 0.0000562414391164, 0.0000388293094677, -0.000100099212930,
        -0.000119449062893, -0.0000716402956969, -0.0000863517444939, -0.0000178057106370,
        0.000121100298691, -0.0000894941487741, 0.0000438012740368, -0.0000725384364562,
        -0.000100299068665,
    )
    TARGET_XL_CHEB_R = (
        0.0970124343364, 0.00125630664439, 0.0229036894245, 0.0103871051203,
        -0.00211219532746, -0.00485277134117, -0.00136133298558, 0.00147421204476,
        0.00113384219057, -0.000381888409213, -0.000741473503282, 0.0000714436074055,
        0.000552147923712, 0.000153989279487, -0.000329513210269, -0.000239211699511,
        0.000164149248848, 0.000309913225722, 0.00000591791091653, -0.000181772938883,
        -0.000103714214728,
    )
    TARGET_XR_CHEB_R = (
        0.123888133875, 0.00840791421910, -0.00530329842473, 0.000333396985672,
        -0.000611918533388, -0.000224929794048, -0.000196977607632, 0.000134510222852,
        0.0000270649834020, 0.0000385627629026, 0.0000504453483667, -0.0000777557241623,
        -0.000177498697927, -0.0000602370563589, -0.000161904823923, 0.0000495536667230,
        0.0000561270861893, 0.0000329719789960, 0.000111789782056, -0.0000599879179709,
        0.0000173784916655,
    )
    ROOT_Y = -0.009
    RIM_TILT = 0.25

    from common.paths import ROOT
    ATLAS_DIR = Path(ROOT) / "atlas"
    ATLAS_FILE = ATLAS_DIR / "gemini_ear_atlas_v6_2048.png"
    ATLAS_SIZE = 2048

    # Atlas rectangles in UV space: (u0, u1, v0, v1).  Pixel placement mirrors these.
    OUTER_RECT = (0.0, 0.625, 0.345, 1.0)
    INNER_RECT = (0.64, 1.0, 0.345, 1.0)
    FLUFF_RECT = (0.0, 1.0, 0.0, 0.315)

    # name, shading, width factor, lateral shift, bottom t, root rise, top base, lift lo, lift hi, lobes (u, width, height)
    # Disjoint lift intervals guarantee the four fur tiers never cross one another.
    _FAN_LAYERS = (
        ("back", "back", 0.98, -0.065, 0.145, 0.050, 0.555, 0.00195, 0.00350,
         ((-0.66, 0.230, 0.045), (-0.22, 0.250, 0.060), (0.24, 0.250, 0.066), (0.68, 0.220, 0.045))),
        ("mid", "front", 0.90, -0.050, 0.160, 0.046, 0.480, 0.00375, 0.00540,
         ((-0.73, 0.180, 0.032), (-0.37, 0.210, 0.050), (0.02, 0.220, 0.060), (0.41, 0.210, 0.054), (0.77, 0.180, 0.036))),
        ("front", "front", 0.78, -0.035, 0.172, 0.040, 0.375, 0.00565, 0.00735,
         ((-0.64, 0.220, 0.036), (-0.20, 0.250, 0.052), (0.24, 0.250, 0.058), (0.66, 0.220, 0.038))),
        ("accent", "front", 0.55, -0.030, 0.180, 0.038, 0.345, 0.00760, 0.00935,
         ((-0.56, 0.200, 0.036), (-0.20, 0.230, 0.060), (0.18, 0.230, 0.070), (0.52, 0.200, 0.038))),
    )


    # ---------------------------------------------------------------------------
    # Small numeric helpers
    # ---------------------------------------------------------------------------
    def _ss(a: float, b: float, x: float | np.ndarray) -> float | np.ndarray:
        t = np.clip((x - a) / (b - a), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)


    def _hex(h: str) -> np.ndarray:
        h = h.lstrip("#")
        return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


    def _mix(a: np.ndarray, b: np.ndarray, t: float | np.ndarray) -> np.ndarray:
        w = np.asarray(t, dtype=np.float32)
        if w.ndim:
            w = w[..., None]
        return a * (1.0 - w) + b * w


    def _gradient(x: np.ndarray, stops: tuple[tuple[float, str], ...]) -> np.ndarray:
        """1-D colour stops evaluated on a coordinate array, float RGB 0..255."""
        p = np.array([a for a, _ in stops], dtype=np.float32)
        c = np.stack([_hex(h) for _, h in stops])
        return np.stack([np.interp(x, p, c[:, k]) for k in range(3)], axis=-1).astype(np.float32)


    def _cloud(w: int, h: int, rng: np.random.Generator, nx: int = 28, ny: int = 30) -> np.ndarray:
        a = rng.standard_normal((ny, nx)).astype(np.float32)
        a = (a - a.min()) / max(1.0e-5, float(np.ptp(a))) * 255.0
        im = Image.fromarray(a.astype(np.uint8), "L").resize((w, h), Image.Resampling.BICUBIC)
        return np.asarray(im, dtype=np.float32) / 127.5 - 1.0


    def _stroke(draw: ImageDraw.ImageDraw, rng: np.random.Generator, x0: float, y0: float,
                x1: float, y1: float, amp: float, rgb: tuple[int, int, int], alpha: int, width: int,
                steps: int = 12) -> None:
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        pts: list[tuple[float, float]] = []
        for k in range(steps + 1):
            s = k / steps
            bend = math.sin(math.pi * s) * math.sin(2.15 * math.pi * s + phase)
            pts.append((x0 + (x1 - x0) * s + amp * bend, y0 + (y1 - y0) * s))
        draw.line(pts, fill=(*rgb, alpha), width=max(1, int(width)), joint="curve")


    # ---------------------------------------------------------------------------
    # Packed 2K ear atlas: soft blue-violet plush / blush lining / ivory fur
    # ---------------------------------------------------------------------------
    def _outer_panel(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
        u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        v = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]  # top row = ear tip
        vert = _gradient(v[:, 0], [
            (0.00, "#6F9DF1"), (0.20, "#76ADF7"), (0.40, "#88A1F6"),
            (0.60, "#9A90F4"), (0.78, "#A980EF"),
            (0.92, "#B373EA"), (1.00, "#BE80ED"),
        ])[:, None, :]
        horiz = _gradient(u[0], [
            (0.0, "#7889ED"), (0.20, "#73ACF8"), (0.46, "#86A1F6"),
            (0.70, "#A4A6F8"), (0.86, "#C8C4FD"), (1.0, "#897CE6"),
        ])[None, :, :]
        c = _mix(vert, horiz, 0.37)
        # Soft plush sheen along the outer ridge + cool bounce in the inner bowl.
        sheen = np.exp(-((u - (0.84 - 0.30 * v)) / 0.090) ** 2) * (0.38 + 0.62 * _ss(0.06, 0.58, v))
        sheen *= 0.60 + 0.40 * _ss(0.06, 0.30, 1.0 - v)
        c += sheen[..., None] * np.array([27.0, 25.0, 21.0], dtype=np.float32)
        cool = np.exp(-((u - 0.20) / 0.24) ** 2) * np.exp(-((v - 0.62) / 0.28) ** 2)
        c += cool[..., None] * np.array([2.0, 9.0, 10.0], dtype=np.float32)
        c += _cloud(w, h, rng, 18, 24)[..., None] * np.array([4.0, 4.2, 3.6], dtype=np.float32)
        wave = np.sin(2.0 * math.pi * (0.92 * u + 0.58 * v) + 0.7 * np.sin(2.0 * math.pi * (0.40 * u - 0.28 * v)))
        c += wave[..., None] * np.array([1.6, 1.3, 1.9], dtype=np.float32)
        base = Image.fromarray(np.clip(c, 0.0, 255.0).astype(np.uint8), "RGB").convert("RGBA")
        # Controlled, lengthwise plush nap: fewer and much softer fibres than V6a,
        # no criss-cross scratches dominating the blue-violet field.
        soft = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ds = ImageDraw.Draw(soft)
        for _ in range(64):
            x0 = rng.uniform(-.03, 1.03) * w
            dx = rng.uniform(-.035, .035) * w
            y0 = rng.uniform(-.02, .72) * h
            y1 = min(1.02 * h, y0 + rng.uniform(.15, .36) * h)
            rgb = (210, 216, 255) if rng.random() < .58 else (98, 106, 206)
            _stroke(ds, rng, x0, y0, x0 + dx, y1, rng.uniform(2, 8), rgb, int(rng.uniform(7, 16)), int(rng.integers(5, 10)))
        soft = soft.filter(ImageFilter.GaussianBlur(2.6))
        base = Image.alpha_composite(base, soft)
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(overlay)
        lights = [(224, 228, 255), (198, 217, 255), (228, 216, 255)]
        shades = [(91, 99, 187), (108, 90, 190), (97, 115, 200)]
        for _ in range(260):
            x0 = rng.uniform(-.03, 1.03) * w
            dx = rng.uniform(-.026, .026) * w
            y0 = rng.uniform(-.01, .74) * h
            y1 = min(1.02 * h, y0 + rng.uniform(.08, .23) * h)
            rgb = lights[int(rng.integers(0, len(lights)))]
            _stroke(dr, rng, x0, y0, x0 + dx, y1, rng.uniform(1.5, 7), rgb, int(rng.uniform(8, 24)), int(rng.integers(1, 3)))
        for _ in range(130):
            x0 = rng.uniform(-.03, 1.03) * w
            dx = rng.uniform(-.024, .024) * w
            y0 = rng.uniform(.0, .76) * h
            y1 = min(1.02 * h, y0 + rng.uniform(.07, .20) * h)
            rgb = shades[int(rng.integers(0, len(shades)))]
            _stroke(dr, rng, x0, y0, x0 + dx, y1, rng.uniform(1.5, 6), rgb, int(rng.uniform(7, 19)), int(rng.integers(1, 3)))
        overlay = overlay.filter(ImageFilter.GaussianBlur(0.75))
        c = np.asarray(Image.alpha_composite(base, overlay).convert("RGB"), dtype=np.float32).copy()
        edge = np.minimum(u, 1.0 - u)
        rim = np.exp(-(edge / 0.027) ** 2) * (0.56 + 0.20 * v) + np.exp(-((1.0 - v) / 0.032) ** 2) * 0.40
        c = _mix(c, _hex("#4B4895")[None, None, :], np.clip(rim, 0.0, 0.68))
        bright = np.exp(-((edge - 0.060) / 0.024) ** 2) * 0.13 * (0.4 + 0.6 * v)
        c = _mix(c, _hex("#D8D8FF")[None, None, :], bright)
        return np.clip(c, 0.0, 255.0).astype(np.uint8)


    def _inner_panel(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
        u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        v = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
        vert = _gradient(v[:, 0], [
            (0.00, "#D58DB6"), (0.15, "#F2A2B6"), (0.38, "#FFB8BD"),
            (0.60, "#FFCFCA"), (0.80, "#FDB1B9"), (1.00, "#F699AF"),
        ])[:, None, :]
        horiz = _gradient(u[0], [
            (0.0, "#E391B3"), (0.24, "#F6B3C1"), (0.50, "#FFDAD0"),
            (0.76, "#F8AEBD"), (1.0, "#EC94AF"),
        ])[None, :, :]
        c = _mix(vert, horiz, 0.24) + np.array([8.0, 8.0, 6.0], dtype=np.float32)
        glow = np.exp(-((u - 0.47) / 0.32) ** 2) * np.exp(-((v - 0.53) / 0.33) ** 2)
        c = _mix(c, _hex("#FFE8DB")[None, None, :], 0.55 * glow)
        edge = np.minimum(u, 1.0 - u)
        shadow = np.exp(-(edge / 0.105) ** 2) * (0.35 + 0.35 * v + 0.25 * np.exp(-(edge / 0.035) ** 2))
        c = _mix(c, _hex("#B96590")[None, None, :], 0.72 * shadow)
        fold = np.exp(-((u - 0.80 + 0.30 * v) / 0.105) ** 2) * (0.25 + 0.55 * _ss(0.20, 0.85, v))
        c = _mix(c, _hex("#B86EA9")[None, None, :], 0.30 * fold)
        ridge = np.exp(-((u - 0.63 + 0.26 * v) / 0.070) ** 2) * np.exp(-((v - 0.62) / 0.28) ** 2)
        c = _mix(c, _hex("#FFE8DC")[None, None, :], 0.25 * ridge)
        root_sh = np.exp(-((v - 0.06) / 0.15) ** 2) * (0.55 + 0.45 * (1.0 - np.abs(2.0 * u - 1.0)))
        c = _mix(c, _hex("#BC84B7")[None, None, :], 0.30 * root_sh)
        c += _cloud(w, h, rng, 16, 26)[..., None] * np.array([4.2, 3.5, 3.8], dtype=np.float32)
        base = Image.fromarray(np.clip(c, 0.0, 255.0).astype(np.uint8), "RGB").convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(overlay)
        for _ in range(300):
            x0 = rng.uniform(-.05, 1.05) * w
            x1 = x0 + rng.uniform(-.04, .04) * w
            y0 = rng.uniform(-.02, .78) * h
            y1 = min(1.02 * h, y0 + rng.uniform(.08, .24) * h)
            _stroke(dr, rng, x0, y0, x1, y1, rng.uniform(1.5, 8), (255, 226, 213), int(rng.uniform(9, 27)), int(rng.integers(1, 3)))
        for _ in range(210):
            x0 = rng.uniform(-.05, 1.05) * w
            x1 = x0 + rng.uniform(-.04, .04) * w
            y0 = rng.uniform(0.0, .80) * h
            y1 = min(1.02 * h, y0 + rng.uniform(.07, .22) * h)
            _stroke(dr, rng, x0, y0, x1, y1, rng.uniform(1.5, 8), (193, 110, 148), int(rng.uniform(8, 23)), int(rng.integers(1, 3)))
        overlay = overlay.filter(ImageFilter.GaussianBlur(0.8))
        c = np.asarray(Image.alpha_composite(base, overlay).convert("RGB"), dtype=np.float32)
        return np.clip(c, 0.0, 255.0).astype(np.uint8)


    def _lobe_field(us: np.ndarray, lobes: tuple[tuple[float, float, float], ...]) -> np.ndarray:
        """Max-combined lobe envelope (0 in valleys, 1 at the tallest lobe crest)."""
        field = np.zeros_like(us, dtype=float)
        for centre, width, height in lobes:
            field = np.maximum(field, height * np.exp(-((us - centre) / width) ** 2))
        return field / max(1.0e-8, float(field.max()))


    def _fluff_tile(w: int, h: int, rng: np.random.Generator, lobes: tuple[tuple[float, float, float], ...],
                    tone: tuple[float, float, float]) -> np.ndarray:
        """One layer-specific ivory fur tile: white crest, periwinkle/rose valleys."""
        un = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        uu = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        v = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
        lf = _lobe_field(uu, lobes).astype(np.float32)
        groove = np.clip(1.0 - lf, 0.0, 1.0) ** 1.1
        vert = _gradient(v[:, 0], [
            (0.00, "#DCC4DA"), (0.08, "#EFD8E2"), (0.18, "#FAE6EA"),
            (0.34, "#FFF3F1"), (0.56, "#FFFBF8"), (0.80, "#FFFFFF"), (1.00, "#FFFFFF"),
        ])[:, None, :]
        c = np.broadcast_to(vert, (h, w, 3)).astype(np.float32).copy()
        c = _mix(c, _hex("#B99CD8")[None, None, :], 0.55 * groove ** 1.10 * (0.45 + 0.55 * (1.0 - v)))
        c = _mix(c, _hex("#E5A8C7")[None, None, :], 0.16 * groove * (1.0 - v))
        c = _mix(c, _hex("#FFFFFF")[None, None, :], 0.34 * lf ** 1.8 * _ss(0.08, 0.55, v))
        x = 2.0 * math.pi * un
        phase = 2.0 * math.pi * v
        fib = np.zeros((h, w), dtype=np.float32)
        total = 0.0
        for n, a, m, k, phi in ((4, .75, 1.2, 0.3, 0.2), (7, 1.0, 1.6, 0.4, 1.1),
                                (11, .95, 2.1, 0.7, 2.4), (17, .86, 2.5, 0.8, 0.8),
                                (24, .72, 2.9, 1.0, 2.0), (34, .58, 3.3, 1.3, 0.3),
                                (47, .44, 3.7, 1.5, 1.6), (64, .31, 4.1, 1.7, 2.8),
                                (86, .20, 4.6, 1.9, 0.9)):
            fib += a * np.sin(n * x + m * np.sin(phase + phi) + k * phase)
            total += a
        fib /= total
        c += fib[..., None] * np.array([16.0, 13.0, 15.5], dtype=np.float32)
        c += _cloud(w, h, rng, 22, 20)[..., None] * np.array([4.2, 3.5, 4.0], dtype=np.float32)
        base = Image.fromarray(np.clip(c, 0.0, 255.0).astype(np.uint8), "RGB").convert("RGBA")
        soft = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ds = ImageDraw.Draw(soft)
        for _ in range(55):
            x0 = rng.uniform(-.04, 1.04) * w
            dx = rng.uniform(-.05, .05) * w
            y0 = rng.uniform(-.05, .76) * h
            y1 = min(1.03 * h, y0 + rng.uniform(.20, .52) * h)
            if rng.random() < .66:
                rgb, alpha = (255, 250, 248), int(rng.uniform(10, 23))
            else:
                rgb, alpha = (187, 158, 196), int(rng.uniform(8, 19))
            _stroke(ds, rng, x0, y0, x0 + dx, y1, rng.uniform(3, 13), rgb, alpha, int(rng.integers(4, 9)))
        soft = soft.filter(ImageFilter.GaussianBlur(2.0))
        base = Image.alpha_composite(base, soft)
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(overlay)
        for _ in range(250):
            x0 = rng.uniform(-.04, 1.04) * w
            dx = rng.uniform(-.045, .045) * w
            y0 = rng.uniform(-.05, .78) * h
            y1 = min(1.03 * h, y0 + rng.uniform(.15, .46) * h)
            _stroke(dr, rng, x0, y0, x0 + dx, y1, rng.uniform(1.5, 12), (255, 250, 248), int(rng.uniform(16, 56)), int(rng.integers(1, 4)))
        for _ in range(150):
            x0 = rng.uniform(-.04, 1.04) * w
            dx = rng.uniform(-.045, .045) * w
            y0 = rng.uniform(-.03, .80) * h
            y1 = min(1.03 * h, y0 + rng.uniform(.11, .38) * h)
            rgb = (155, 127, 177) if rng.random() < .55 else (189, 147, 184)
            _stroke(dr, rng, x0, y0, x0 + dx, y1, rng.uniform(1.5, 10), rgb, int(rng.uniform(12, 35)), int(rng.integers(1, 3)))
        overlay = overlay.filter(ImageFilter.GaussianBlur(0.65))
        c = np.asarray(Image.alpha_composite(base, overlay).convert("RGB"), dtype=np.float32)
        c *= np.array(tone, dtype=np.float32)[None, None, :]
        return np.clip(c, 0.0, 255.0).astype(np.uint8)


    def _fluff_panel(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
        """Four tile columns in the bottom strip, one lock pattern per fur tier."""
        tiles = len(_FAN_LAYERS)
        tile_w = w // tiles
        tones = ((0.92, 0.91, 0.99), (0.96, 0.94, 0.985), (1.00, 0.965, 0.98), (1.00, 0.985, 0.975))
        out = np.empty((h, w, 3), dtype=np.uint8)
        for idx, layer in enumerate(_FAN_LAYERS):
            lobes = layer[-1]
            out[:, idx * tile_w:(idx + 1) * tile_w] = _fluff_tile(tile_w, h, rng, lobes, tones[idx])
        return out

    def _write_atlas() -> Path:
        """Generate a deterministic 2048² sRGB PNG in the V6 ears work folder."""
        ATLAS_DIR.mkdir(parents=True, exist_ok=True)
        size = ATLAS_SIZE
        rng = np.random.default_rng(20261227)
        canvas = np.empty((size, size, 3), dtype=np.uint8)
        canvas[:] = np.array([69, 66, 124], dtype=np.uint8)
        panel_h = round((OUTER_RECT[3] - OUTER_RECT[2]) * size)
        outer_w = round((OUTER_RECT[1] - OUTER_RECT[0]) * size)
        inner_x = round(INNER_RECT[0] * size)
        inner_w = size - inner_x
        canvas[:panel_h, :outer_w] = _outer_panel(outer_w, panel_h, rng)
        canvas[:panel_h, inner_x:] = _inner_panel(inner_w, panel_h, rng)
        fluff_h = round((FLUFF_RECT[3] - FLUFF_RECT[2]) * size)
        canvas[size - fluff_h:, :] = _fluff_panel(size, fluff_h, rng)
        im = Image.fromarray(canvas, "RGB")
        im.save(ATLAS_FILE, format="PNG", compress_level=6)
        return ATLAS_FILE


    # ---------------------------------------------------------------------------
    # Materials: one packed atlas, four shading domains
    # ---------------------------------------------------------------------------
    def _materials() -> tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material, bpy.types.Material]:
        path = _write_atlas()
        img = bpy.data.images.load(str(path), check_existing=True)
        if tuple(img.size) != (ATLAS_SIZE, ATLAS_SIZE):
            img.reload()
        img.colorspace_settings.name = "sRGB"
        if img.packed_file is None:
            img.pack()
        if img.packed_file is None or tuple(img.size) != (ATLAS_SIZE, ATLAS_SIZE):
            raise RuntimeError("GEMINI EAR V6: 2K atlas must be loaded and packed")
        shell = toon.toon(
            "GEMINI_EAR_V6_SHELL", "#90A1F2", mult=(0.74, 0.69, 0.89), threshold=0.10,
            spec=0.19, spec_col="#ECE9FF", spec_size=0.74, cast=0.82, rim=0.48,
            image=str(path), rim_depth=0.060,
        )
        lining = toon.toon(
            "GEMINI_EAR_V6_INNER", "#F7B6C5", mult=(0.80, 0.69, 0.81), threshold=0.09,
            spec=0.055, spec_col="#FFF0F4", spec_size=0.62, cast=0.46, rim=0.24,
            image=str(path), rim_depth=0.060,
        )
        fluff = toon.toon(
            "GEMINI_EAR_V6_FLUFF", "#FFF3EF", mult=(0.78, 0.73, 0.89), threshold=0.08,
            spec=0.12, spec_col="#FFFFFF", spec_size=0.78, cast=0.56, rim=0.42,
            image=str(path), rim_depth=0.060,
        )
        fluff_back = toon.toon(
            "GEMINI_EAR_V6_FLUFF_BACK", "#E8D4E8", mult=(0.74, 0.68, 0.88), threshold=0.08,
            spec=0.075, spec_col="#F2E9FF", spec_size=0.72, cast=0.50, rim=0.28,
            image=str(path), rim_depth=0.060,
        )
        return shell, lining, fluff, fluff_back


    # ---------------------------------------------------------------------------
    # Thick triangular shell: open root buried in hair, rounded rims, concave bowl
    # ---------------------------------------------------------------------------
    def _target_bounds(t: float | np.ndarray, side: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Left/right silhouette magnitudes (rest-pose metres) for the requested ear."""
        tt=np.asarray(t,dtype=float)
        u=2.0*np.clip(tt,0.0,1.0)-1.0
        cl=np.asarray(TARGET_XL_CHEB if side>=0.0 else TARGET_XL_CHEB_R,dtype=float)
        cr=np.asarray(TARGET_XR_CHEB if side>=0.0 else TARGET_XR_CHEB_R,dtype=float)
        xl=np.polynomial.chebyshev.chebval(u,cl)-OUTWARD_BIAS
        xr=np.polynomial.chebyshev.chebval(u,cr)+OUTWARD_BIAS
        return xl,xr


    def _rim_radius(t: float | np.ndarray) -> np.ndarray:
        t=np.asarray(t,dtype=float)
        return 0.00015+0.0040*np.clip(np.sin(math.pi*np.clip(t,0.0,1.0)),0.0,1.0)**0.55


    def _ear_axis(side: float, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Centre x/y/z and hollow half width for leaf station t (0=tail, 1=tip)."""
        t=np.asarray(t,dtype=float)
        xl,xr=_target_bounds(t,side)
        xc=0.5*(xl+xr)-INSTALL_INWARD
        zc=TARGET_Z_BASE+(TARGET_Z_TIP-TARGET_Z_BASE)*t+INSTALL_DROP
        yc=ROOT_Y-0.0075*np.sin(math.pi*t)+0.0085*t
        w=np.maximum(0.00022,0.5*(xr-xl)-_rim_radius(t))
        _=side  # callers apply side to X uniformly
        return xc,yc,zc,w


    def _ear_radii(t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t=np.asarray(t,dtype=float)
        d=0.0140*(0.42+0.58*np.sin(math.pi*np.clip(t*0.92+0.05,0.0,1.0))**0.70)
        d*=1.0-0.86*_ss(0.80,1.0,t)
        # The pointed tail narrows in both width and depth; keeping the old full bowl
        # depth there made the first subdivided rings fold back into each other.
        d*=0.06+0.94*_ss(0.0,0.14,t)
        return _rim_radius(t),d,0.70*d


    def _ear_lateral(t: float | np.ndarray, q: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Signed across-distance (purely horizontal slices), and X/Z unit frame."""
        t=np.asarray(t,dtype=float)
        q=np.asarray(q,dtype=float)
        _xc,_yc,_zc,w=_ear_axis(1.0,t)
        return q*w,np.ones_like(t+0.0*q),np.zeros_like(t+0.0*q)


    def _ear_xyz(side: float, t: float | np.ndarray, q: float | np.ndarray, *, back: bool = False,
                 lift: float = 0.0) -> np.ndarray:
        """Analytic shell surface.  front=-Y; lift moves towards the camera."""
        t=np.asarray(t,dtype=float)
        q=np.asarray(q,dtype=float)
        xc,yc,zc,_w=_ear_axis(side,t)
        u,ca,sa=_ear_lateral(t,q)
        r,d,b=_ear_radii(t)
        prof=(1.0-np.clip(np.abs(q),0.0,1.0)**1.9)**1.12
        if back:
            y=yc+1.1*r+b*prof+RIM_TILT*u-lift
        else:
            y=yc-0.9*r+d*prof+RIM_TILT*u-lift
        x=side*xc+side*ca*u
        z=zc+sa*u
        return np.stack(np.broadcast_arrays(x,y,z),axis=-1)

    def _shell_ring(side: float, t: float, n_front: int, n_back: int, n_arc: int) -> tuple[np.ndarray, np.ndarray]:
        """Closed loop around one station: front bowl, rolled rims, convex back."""
        xc,yc,zc,_w=_ear_axis(side,t)
        r,_d,_b=_ear_radii(t)
        y_mid=yc+0.1*r
        qf=np.linspace(-1.0,1.0,n_front)
        qb=np.linspace(1.0,-1.0,n_back)
        pts: list[np.ndarray]=[]
        uv: list[tuple[float,float]]=[]
        u0,u1,v0,v1=OUTER_RECT
        vv=v0+(v1-v0)*t
        for q in qf:
            pts.append(_ear_xyz(side,t,float(q)))
            uv.append((u0+(u1-u0)*(0.5+0.5*float(q)),vv))
        u_edge,_,_=_ear_lateral(t,1.0)
        for phi in np.linspace(0.0,math.pi,n_arc+2)[1:-1]:
            u=float(u_edge)+r*math.sin(float(phi))
            pts.append(np.array([side*(xc+u),y_mid-r*math.cos(float(phi))+RIM_TILT*u,zc]))
            uv.append((u1-0.0015,vv))
        for q in qb:
            pts.append(_ear_xyz(side,t,float(q),back=True))
            uv.append((u0+(u1-u0)*(0.5+0.5*float(q)),vv))
        u_in,_,_=_ear_lateral(t,-1.0)
        for psi in np.linspace(0.0,math.pi,n_arc+2)[1:-1]:
            u=float(u_in)-r*math.sin(float(psi))
            pts.append(np.array([side*(xc+u),y_mid+r*math.cos(float(psi))+RIM_TILT*u,zc]))
            uv.append((u0+0.0015,vv))
        return np.asarray(pts,dtype=float),np.asarray(uv,dtype=float)

    def _make_shell(ctx: Ctx, side: float, label: str, mat: bpy.types.Material) -> bpy.types.Object:
        n_front, n_back, n_arc = 27, 17, 5
        n_rows = 38
        ts = np.linspace(0.0, 1.0, n_rows + 1)[:-1]
        rows: list[np.ndarray] = []
        uvs: list[np.ndarray] = []
        for t in ts:
            p, uv = _shell_ring(side, float(t), n_front, n_back, n_arc)
            rows.append(p)
            uvs.append(uv)
        loop = len(rows[0])
        xc_tip, yc_tip, zc_tip, _w_tip = _ear_axis(side, 1.0)
        apex = np.array([side * float(xc_tip), float(yc_tip) - 0.0010, float(zc_tip)])
        u0, u1, _v0, v1 = OUTER_RECT
        # Root stays open and is buried deep inside the crown/buns: no cap fan can fold.
        verts = np.vstack([*rows, apex[None, :]])
        uv_all = np.vstack([*uvs, np.array([[(u0 + u1) * 0.5, v1]])])
        apex_i = len(verts) - 1
        faces: list[tuple[int, ...]] = []
        for i in range(len(rows) - 1):
            for j in range(loop):
                j1 = (j + 1) % loop
                a, b = i * loop + j, i * loop + j1
                c, d = (i + 1) * loop + j1, (i + 1) * loop + j
                faces.append((a, b, c, d))
        last = (len(rows) - 1) * loop
        for j in range(loop):
            j1 = (j + 1) % loop
            faces.append((last + j, last + j1, apex_i))
        return ctx.mesh(
            name=f"gh_ear_{label}_shell", v=verts, fs=faces, mats=mat, weights="head",
            uv=uv_all, outline=0.0, fine=1, normals="auto", crease=None,
        )


    # ---------------------------------------------------------------------------
    # Pink lining leaf (single smooth height field, front normals on both ears)
    # ---------------------------------------------------------------------------
    def _lining_spec(sf: float) -> tuple[float, float, float]:
        """Return (t, half-width, centre) of the blush lining at parameter s=0..1."""
        t0, t1 = 0.150, 0.900
        t = t0 + (t1 - t0) * sf
        shape = max(0.0, math.sin(math.pi * sf ** 0.56)) ** 0.60
        q_half = max(0.0009, 0.54 * shape * (1.0 - 0.05 * sf))
        q_center = 0.280 + 0.180 * sf - 0.020 * sf * sf
        return t, q_half, q_center

    def _lining_xyz(side: float, sf: float, rf: float) -> np.ndarray:
        t, q_half, q_center = _lining_spec(sf)
        q = q_center + rf * q_half
        lift = 0.00060 + 0.00085 * max(0.0, 1.0 - rf * rf) ** 1.15
        return _ear_xyz(side, t, q, back=False, lift=lift)


    def _make_lining(ctx: Ctx, side: float, label: str, mat: bpy.types.Material) -> bpy.types.Object:
        n_s, n_r = 35, 31
        ss = np.linspace(0.0, 1.0, n_s)
        rs = np.linspace(-1.0, 1.0, n_r)
        u0, u1, v0, v1 = INNER_RECT
        verts: list[np.ndarray] = []
        uvs: list[tuple[float, float]] = []
        for s in ss:
            sf = float(s)
            for r in rs:
                rf = float(r)
                verts.append(_lining_xyz(side, sf, rf))
                uvs.append((u0 + (u1 - u0) * (0.5 + 0.5 * rf), v0 + (v1 - v0) * sf))
        cols = n_r
        faces: list[tuple[int, ...]] = []
        for i in range(n_s - 1):
            for j in range(cols - 1):
                a = i * cols + j
                if side < 0.0:
                    faces.append((a, a + cols, a + cols + 1, a + 1))
                else:
                    faces.append((a, a + 1, a + cols + 1, a + cols))
        return ctx.mesh(
            name=f"gh_ear_{label}_lining", v=np.asarray(verts, dtype=float), fs=faces, mats=mat,
            weights="head", uv=np.asarray(uvs, dtype=float), outline=0.0, fine=1,
            normals="keep", crease=None,
        )


    # ---------------------------------------------------------------------------
    # Four nested scalloped fan sheets: single height fields, no crossing petals
    # ---------------------------------------------------------------------------
    # Local P0 follow-up: extra lift of only the innermost lower tail of the fur
    # sheets (u<0), so it stays outside the crown volume.  Zero leaves V7g unchanged.
    FUR_INNER_TAIL_LIFT = 0.020  # only the u<0 lower tail: clears crown×fur_L_back/mid
    FUR_INNER_TAIL_POWER = 2.5
    # Asymmetric trim of only the inner (u<0) side of each fan toward its centre;
    # the outer edge and the whole shell/lining geometry are untouched.
    FUR_INNER_SQUEEZE = 0.25
    def _fan_qwidth(t: np.ndarray) -> np.ndarray:
        ramp = np.clip((t - 0.24) / 0.50, 0.0, 1.0)
        return 0.76 - 0.45 * ramp ** 1.35


    def _fan_qcenter(t: np.ndarray, shift: float) -> np.ndarray:
        return -0.065 + 0.090 * t + shift


    def _fan_top(u: np.ndarray, top_base: float, lobes: tuple[tuple[float, float, float], ...]) -> np.ndarray:
        top = np.full_like(u, top_base, dtype=float) - 0.026 * u * u
        top += max(height for _c, _w, height in lobes) * _lobe_field(u, lobes)
        return top


    def _make_fluff_sheet(ctx: Ctx, side: float, label: str, mats: dict[str, bpy.types.Material]) -> list[bpy.types.Object]:
        """Each fan is a single scalloped, puffed height-field sheet; tiers occupy
        disjoint depth intervals and never share or cross triangles."""
        n_u, n_v = 65, 29
        us = np.linspace(-1.0, 1.0, n_u)
        vs = np.linspace(0.0, 1.0, n_v)
        u0, u1, v0, v1 = FLUFF_RECT
        tile_uv = (u1 - u0) / len(_FAN_LAYERS)
        made: list[bpy.types.Object] = []
        for idx, (name, shade, width_gain, shift, t_bottom, root_rise, top_base, lift_lo, lift_hi, lobes) in enumerate(_FAN_LAYERS):
            # The inner half of the base is hidden under the crown; lifting that edge
            # keeps the fur sheet out of the hair volume while the outer half reaches root.
            t_bot = t_bottom + root_rise * (np.abs(us) ** 1.8) + 0.035 * np.clip(-us, 0.0, 1.0) ** 1.5
            t_bot = t_bot + FUR_INNER_TAIL_LIFT * np.clip(-us, 0.0, 1.0) ** FUR_INNER_TAIL_POWER
            t_top = _fan_top(us, top_base, lobes)
            lobe_field = _lobe_field(us, lobes) ** 0.80
            tu0 = u0 + idx * tile_uv
            verts: list[np.ndarray] = []
            uvs: list[tuple[float, float]] = []
            for v in vs:
                vf = float(v)
                t = t_bot + (t_top - t_bot) * vf
                us_q = us + FUR_INNER_SQUEEZE * np.clip(-us, 0.0, 1.0)
                q = _fan_qcenter(t, shift) + us_q * width_gain * _fan_qwidth(t)
                env = (math.sin(math.pi * vf) ** 0.72) if 0.0 < vf < 1.0 else 0.0
                ridge = 0.18 + 0.82 * lobe_field * (0.72 + 0.28 * math.sin(math.pi * vf) ** 0.6)
                lift = lift_lo + (lift_hi - lift_lo) * env * ridge
                for i in range(n_u):
                    tt, qq = float(t[i]), float(q[i])
                    verts.append(_ear_xyz(side, tt, qq, back=False, lift=float(lift[i])))
                    uvs.append((tu0 + tile_uv * (0.006 + 0.988 * (0.5 + 0.5 * float(us[i]))),
                                v0 + (v1 - v0) * (0.006 + 0.988 * vf)))
            faces: list[tuple[int, ...]] = []
            for iv in range(n_v - 1):
                for iu in range(n_u - 1):
                    a = iv * n_u + iu
                    if side < 0.0:
                        faces.append((a, a + n_u, a + n_u + 1, a + 1))
                    else:
                        faces.append((a, a + 1, a + n_u + 1, a + n_u))
            made.append(ctx.mesh(
                name=f"gh_fur_{label}_fan_{name}", v=np.asarray(verts, dtype=float), fs=faces,
                mats=mats[shade], weights="head", uv=np.asarray(uvs, dtype=float), outline=0.0,
                fine=0, normals="keep", crease=None,
            ))
        return made


    # ---------------------------------------------------------------------------
    # Entry point kept compatible with gemini.parts.gemini
    # ---------------------------------------------------------------------------
    def build(ctx: Ctx) -> None:
        shell_mat, lining_mat, fluff_mat, fluff_back_mat = _materials()
        fluff_mats = {"front": fluff_mat, "back": fluff_back_mat}
        names: list[str] = []
        for side, label in ((1.0, "L"), (-1.0, "R")):
            names.append(_make_shell(ctx, side, label, shell_mat).name)
            names.append(_make_lining(ctx, side, label, lining_mat).name)
            names.extend(o.name for o in _make_fluff_sheet(ctx, side, label, fluff_mats))
        stats = {
            "objects": names,
            "atlas": str(ATLAS_FILE),
            "atlas_size": [ATLAS_SIZE, ATLAS_SIZE],
            "atlas_packed": bool(bpy.data.images.load(str(ATLAS_FILE), check_existing=True).packed_file),
            "shell": "open-rooted thick triangle, rounded rolled rim, concave front, convex back",
            "fur_layers": ["fan_back", "fan_mid", "fan_front", "fan_accent"],
            "weights": "head",
        }
        if hasattr(ctx, "gemini_manifest"):
            ctx.gemini_manifest.setdefault("parts", {})["ears"] = stats
        ctx.ears_v6_stats = stats


    __all__ = ["build"]
