from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """猫耳的左右轮廓各自定形，壳、衬与四扇共用一组支承深度。"""

    import math
    from pathlib import Path

    from common import design, mesh_io, ornament as metal, toon
    from common.catmull import smoothstep as _ss
    from common.paths import ROOT
    from common.rig import CREASE, SOFT, Ctx

    from PIL import Image, ImageDraw, ImageFilter
    import bpy
    import numpy as np

    # 原画左右略有差别。切比雪夫曲线定中心，左右共用同一把横向裁尺。
    OUTWARD_BIAS = .0008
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


    def _plush(c, rng, bleed, limit, passes):
        """每遍绒毛先共用一张透明片再模糊、叠色。位置、择色、抖幅、浓度及相位依次取样。"""
        h, w = c.shape[:2]
        base = Image.fromarray(np.clip(c, 0., 255.).astype(np.uint8), "RGB").convert("RGBA")
        for blur, batches in passes:
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            for count, drift, start, length, ink, bend, opacity, width in batches:
                for _ in range(count):
                    x = rng.uniform(-bleed, 1.+bleed)*w
                    dx = rng.uniform(-drift, drift)*w
                    y = rng.uniform(*start)*h
                    end = min(limit*h, y + rng.uniform(*length)*h)
                    color = ink() if callable(ink) else ink
                    amp = rng.uniform(*bend)
                    if opacity is None:
                        # 柔绒的每种颜色自带独立浓度，其余笔触在选色后再抽样。
                        color, alpha = color
                    else:
                        alpha = int(rng.uniform(*opacity))
                    _stroke(draw, rng, x, y, x+dx, end, amp, color, alpha, int(rng.integers(*width)))
            base = Image.alpha_composite(base, overlay.filter(ImageFilter.GaussianBlur(blur)))
        return np.asarray(base.convert("RGB"), dtype=np.float32)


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
        lights = [(224, 228, 255), (198, 217, 255), (228, 216, 255)]
        shades = [(91, 99, 187), (108, 90, 190), (97, 115, 200)]
        c = _plush(c, rng, .03, 1.02, (
            (2.6, [(64, .035, (-.02, .72), (.15, .36),
                    lambda: (210, 216, 255) if rng.random() < .58 else (98, 106, 206), (2, 8), (7, 16), (5, 10))]),
            (.75, [(260, .026, (-.01, .74), (.08, .23), lambda: lights[int(rng.integers(0, len(lights)))],
                    (1.5, 7), (8, 24), (1, 3)),
                   (130, .024, (0., .76), (.07, .20), lambda: shades[int(rng.integers(0, len(shades)))],
                    (1.5, 6), (7, 19), (1, 3))]),
        ))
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
        c = _plush(c, rng, .05, 1.02, (
            (.8, [(300, .04, (-.02, .78), (.08, .24), (255, 226, 213), (1.5, 8), (9, 27), (1, 3)),
                  (210, .04, (0., .80), (.07, .22), (193, 110, 148), (1.5, 8), (8, 23), (1, 3))]),
        ))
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

        def undercoat():
            if rng.random() < .66:
                return (255, 250, 248), int(rng.uniform(10, 23))
            return (187, 158, 196), int(rng.uniform(8, 19))

        c = _plush(c, rng, .04, 1.03, (
            (2., [(55, .05, (-.05, .76), (.20, .52), undercoat, (3, 13), None, (4, 9))]),
            (.65, [(250, .045, (-.05, .78), (.15, .46), (255, 250, 248), (1.5, 12), (16, 56), (1, 4)),
                   (150, .045, (-.03, .80), (.11, .38),
                    lambda: (155, 127, 177) if rng.random() < .55 else (189, 147, 184), (1.5, 10), (12, 35), (1, 3))]),
        ))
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


    _ROWS = 38


    def _section(side, t):
        """水平截面：中心线、半宽、卷边半径和碗深，单位米。"""
        s = 2.*t-1.
        def contour(left, right):
            return (np.polynomial.chebyshev.chebval(s, left) - OUTWARD_BIAS,
                    np.polynomial.chebyshev.chebval(s, right) + OUTWARD_BIAS)

        a, b = contour(TARGET_XL_CHEB, TARGET_XR_CHEB)
        lo, hi = (a, b) if side > 0 else contour(TARGET_XL_CHEB_R, TARGET_XR_CHEB_R)
        x = .5*(lo+hi) - .016
        y = ROOT_Y - .0075*np.sin(math.pi*t) + .0085*t
        z = 1.62798 + .10002*t
        rim = .00015 + .004*np.clip(np.sin(math.pi*t), 0., 1.)**.55
        width = np.maximum(.00022, .5*(b-a) - rim)
        depth = .014*(.42 + .58*np.sin(math.pi*(.92*t+.05))**.70)
        depth *= 1. - .86*_ss(.80, 1., t)
        depth *= .06 + .94*_ss(0., .14, t)
        return x, y, z, width, rim, depth


    def _surface(side, section, q, lift=0., *, back=False):
        x, y, z, half, rim, depth = section
        u = q*half
        bowl = (1.-np.clip(np.abs(q), 0., 1.)**1.9)**1.12
        y = y + 1.1*rim + .70*depth*bowl if back else y - .9*rim + depth*bowl
        return np.stack(np.broadcast_arrays(side*(x+u), y + RIM_TILT*u - lift, z), axis=-1)


    class _Blank:
        """保留未受力时的折线，成网时再把同一组边交给已安装的几何。"""
        def __init__(self, v, faces, uv):
            draft = v.reshape(-1, 3).astype(np.float32)
            self.faces, self.uv = faces, uv
            self.ridges = metal.pattern_ridges(draft, faces, CREASE)
            p = draft.astype(float)*1000.
            x, y, z = p.T
            width = np.abs(x)
            x[:] = np.sign(x)*(1.06*width - 5.4 + 2.*_ss(1714., 1640., z)*_ss(69., 104., width))
            y *= .84
            z[:] = 1622.5 + 1.125*(z-1628.)
            self.mm = (.001*p).astype(np.float32).astype(float)*1000.

        def mount(self, ctx, name, p, mat, fine, normals):
            obj = ctx.mesh(name=name, v=.001*p, fs=self.faces, mats=mat, weights="head",
                           uv=self.uv, outline=0., fine=fine, normals=normals, crease=0.)
            if self.ridges and not any(key in name.lower() for key in SOFT):
                me = obj.data
                marks = np.array([tuple(sorted(e.vertices)) in self.ridges for e in me.edges], np.float32)
                if np.count_nonzero(marks) != len(self.ridges):
                    raise ValueError(f"{name} 折线与成网边序不符")
                field = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", "FLOAT", "EDGE")
                field.data.foreach_set("value", .85*marks)
            return obj


    def _shell(side):
        # 开根不加盖；前碗 27 列，后壳 17 列，各用 5 列滚边相连，保留独立顶点。
        t = np.linspace(0., 1., _ROWS+1)[:-1, None]
        section = _section(side, t)
        x, y, z, half, rim, _ = section
        a = np.linspace(0., math.pi, 7)[1:-1]
        def roll(sign):
            u = sign*(half + rim*np.sin(a))
            depth = y + .1*rim - sign*rim*np.cos(a) + RIM_TILT*u
            return np.stack(np.broadcast_arrays(side*(x+u), depth, z), axis=-1)

        front, back = np.linspace(-1., 1., 27), np.linspace(1., -1., 17)
        rows = np.concatenate((_surface(side, section, front), roll(1),
                               _surface(side, section, back, back=True), roll(-1)), axis=1)
        tx, ty, tz, *_ = _section(side, 1.)
        v = np.vstack((rows.reshape(-1, 3), (side*tx, ty-.001, tz)))
        u0, u1, v0, v1 = OUTER_RECT
        u = np.r_[u0+(u1-u0)*(.5+.5*front), np.full(len(a), u1-.0015),
                  u0+(u1-u0)*(.5+.5*back), np.full(len(a), u0+.0015)]
        uv = np.stack(np.broadcast_arrays(u, v0+(v1-v0)*t), axis=-1)
        uv = np.vstack((uv.reshape(-1, 2), ((u0+u1)*.5, v1)))
        cols = rows.shape[1]
        fs = metal.bands(_ROWS, cols)
        last = len(v)-1-cols
        fs.extend((last+j, last+(j+1)%cols, len(v)-1) for j in range(cols))
        return _Blank(v, fs, uv)


    def _sheet(side, t, q, lift, u, v):
        xyz = _surface(side, _section(side, t), q, lift)
        uv = np.stack(np.broadcast_arrays(u, v), axis=-1).reshape(-1, 2)
        return _Blank(xyz, metal.bands(*xyz.shape[:2], ring=False, reverse=side < 0), uv)


    def _panels(side, label, materials):
        shell, lining, front, back = materials
        yield f"gh_ear_{label}_shell", _shell(side), shell, 1, "auto"
        s = np.linspace(0., 1., 35)[:, None]
        r = np.linspace(-1., 1., 31)
        shape = np.maximum(0., np.sin(math.pi*s**.56))**.60
        half = np.maximum(.0009, .54*shape*(1.-.05*s))
        q = .280 + .180*s - .020*s*s + r*half
        lift = .00060 + .00085*np.maximum(0., 1.-r*r)**1.15
        u0, u1, v0, v1 = INNER_RECT
        panel = _sheet(side, .150+.750*s, q, lift, u0+(u1-u0)*(.5+.5*r), v0+(v1-v0)*s)
        yield f"gh_ear_{label}_lining", panel, lining, 1, "keep"

        # 四个扇面沿自身叶冠起伏。仅内侧贴近冠根的短尾抬高并横向收束。
        u = np.linspace(-1., 1., 65)
        v = np.linspace(0., 1., 29)[:, None]
        u0, u1, v0, v1 = FLUFF_RECT
        tile = (u1-u0)/len(_FAN_LAYERS)
        inner = np.clip(-u, 0., 1.)
        wave = np.sin(math.pi*v)
        wave[-1] = 0.
        for i, (name, shade, gain, shift, base, rise, crest, lo, hi, lobes) in enumerate(_FAN_LAYERS):
            field = _lobe_field(u, lobes)
            start = base + rise*np.abs(u)**1.8 + .035*inner**1.5 + .020*inner**2.5
            end = crest - .026*u*u + max(h for _, _, h in lobes)*field
            t = start + (end-start)*v
            span = .76 - .45*np.clip((t-.24)/.50, 0., 1.)**1.35
            q = -.065 + .090*t + shift + (u+.25*inner)*gain*span
            ridge = .18 + .82*field**.80*(.72+.28*wave**.6)
            lift = lo + (hi-lo)*wave**.72*ridge
            panel = _sheet(side, t, q, lift, u0 + i*tile + tile*(.006+.988*(.5+.5*u)),
                           v0+(v1-v0)*(.006+.988*v))
            yield f"gh_fur_{label}_fan_{name}", panel, back if shade == "back" else front, 0, "keep"


    def _roll_depth(rows, support, clearance):
        """按逐环前向运距求滚边场。端部受发髻制约，微小的环间交叉也约束相邻两环。"""
        h = rows[:, 0, 2]
        inner = np.abs(rows[:, :, 0]).min(axis=1)
        width = np.ptp(rows[:, :, 0], axis=1)
        if np.any(width <= 0.) or np.any(np.diff(h) <= 0.) or np.any(np.ptp(rows[:, :, 2], axis=1)):
            raise ValueError("耳壳横环必须等高且逐次上升")

        def weights(x, z):
            dx = np.abs(x) - np.interp(z, h, inner)
            span = np.interp(z, h, width)
            roll = 1. - _ss(0., 20. + .32*span, dx - 4.)
            curl = (1. - (1.-np.clip(dx/span, 0., 1.))**2.4)*_ss(0., 1., 1.-(z-h[0])/18.)
            return roll, curl

        def limits(row):
            # 映射为法向净空后再限制掠射角；只有最近的前表面可以承重。
            cap = np.full(len(row), 100.)
            for j, (x, y, z) in enumerate(row):
                for tree in support:
                    hit, normal, _, _ = tree.ray_cast((x, -200., z), (0., 1., 0.))
                    if hit is not None:
                        cap[j] = min(cap[j], hit.y-y-clearance/max(.12, abs(normal.y)))
            return cap

        roll, curl = weights(rows[:, :, 0], rows[:, :, 2])
        raw = np.array([limits(row) for row in rows])
        foot = min(19., np.min(raw.min(axis=1) + 1.36*(h-h[0])))
        outer = curl[0] > .1
        turn = np.clip(np.min((raw[0, outer]-foot)/curl[0, outer]), 0., 6.)
        cap = raw - turn*curl
        bound = np.min(np.where(roll > .01, cap/np.maximum(roll, .01), 100.), axis=1)
        bound = np.minimum(bound, 19.*(1.-_ss(0., 35., h-h[0])))
        bound[0] = min(foot, bound[0])

        constraints = []
        for i in range(len(h)-1):
            for t in (.2, .4, .6, .8):
                a, b = (1.-t)*roll[i], t*roll[i+1]
                cap = limits((1.-t)*rows[i] + t*rows[i+1]) - turn*((1.-t)*curl[i] + t*curl[i+1])
                for j in np.flatnonzero((a+b > .01) & (a*bound[i] + b*bound[i+1] > cap)):
                    constraints.append((i, a[j], b[j], cap[j]))

        # 二阶差分抑制环间折角；每一步都投影回支承半空间。
        q = bound.copy()
        for _ in range(100):
            d = q[2:] + q[:-2] - 2.*q[1:-1]
            grad = q - bound
            grad[2:] += 2.*d
            grad[:-2] += 2.*d
            grad[1:-1] -= 4.*d
            q = np.minimum(bound, q - .029*grad)
            q[0] = bound[0]
            for i, a, b, limit in constraints:
                excess = a*q[i] + b*q[i+1] - limit
                if excess > 0.:
                    k = excess/(a*a+b*b)
                    q[i] -= k*a
                    q[i+1] -= k*b
        if not np.all(np.isfinite(q)) or np.max(np.abs(q)) > .25*(h[-1]-h[0]):
            raise ValueError("发束超出耳根可用行程")

        def depth(points):
            x, _, z = points.T
            w, u = weights(x, z)
            return w*np.interp(z, h, q, right=0.) + u*turn
        return depth


    def _seat(panels, supports, roots):
        # 耳壳及附着层一次求解。仅当真实三角面穿入时，才让远处前发参与约束。
        shell = panels[0][1].mm[:-1].reshape(_ROWS, -1, 3)
        indices = [metal.triangles(piece.faces) for _, piece, *_ in panels]
        active = list(roots)
        for gap in (.20, .32, .50):
            depth = _roll_depth(shell, active, gap)
            pending, hits = [], set()
            for (_, piece, *_), triangles in zip(panels, indices, strict=True):
                p = piece.mm.copy()
                p[:, 1] += depth(p)
                tree = mesh_io.surface_tree(p, triangles)
                hits.update(k for k, obstacle in supports.items() if tree.overlap(obstacle))
                pending.append(p)
            if not hits:
                return pending
            active.extend(t for k, t in supports.items() if k in hits and t not in active)
        raise ValueError(f"耳座与支承面相交：{sorted(hits)}")


    def build(ctx: Ctx):
        """发根定形后读取头壳与发束，先拟合两边全部裁片，再各生成一次。"""
        prefixes = tuple(design.current()["hair_prefixes"])
        supports = {o.name: metal.support([o.data], scale=1000.) for o in ctx.objs
                    if o.type == "MESH" and (o.name == "head" or o.name.startswith(prefixes))}
        roots = [supports[k] for k in ("head", "gh_crown", "gh_buns")]
        mats = _materials()
        plans = {}
        for side, label in ((1, "L"), (-1, "R")):
            panels = list(_panels(side, label, mats))
            plans[label] = panels, _seat(panels, supports, roots)

        shifts, margins = {}, {}
        for label, (panels, posed) in plans.items():
            for i, ((name, piece, mat, fine, normals), p) in enumerate(zip(panels, posed, strict=True)):
                obj = piece.mount(ctx, name, p, mat, fine, normals)
                xyz = mesh_io.positions(obj.data)*1000.
                tree = mesh_io.surface_tree(xyz, mesh_io.triangles(obj.data))
                hits = {k: len(h) for k, surface in supports.items() if (h := tree.overlap(surface))}
                if hits:
                    raise ValueError(f"{name} 成网后与支承面相交：{hits}")
                shifts[name] = round(float(np.max(np.abs(xyz[:, 1]-piece.mm[:, 1]))), 4)
                if i == 0:
                    rings = xyz[:-1].reshape(_ROWS, -1, 3)
                    margins[label] = [round(min(t.find_nearest(x)[3] for x in row for t in roots), 4)
                                      for row in rings]
        return {"objects": list(shifts), "atlas": str(ATLAS_FILE), "atlas_size": [ATLAS_SIZE]*2,
                "tested_against": list(supports), "ring_min_vertex_gap_mm": margins,
                "max_abs_y_change_mm": shifts}
