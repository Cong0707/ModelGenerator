from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    from common import toon
    from common.rig import Ctx
    from common import cloth_pattern as pattern, cloth_trim, top_cloth, top_relief
    from .gemini_accessories import star
    from common.body import CLOTH_CLEARANCE, surface, weights
    from common.top_geo import Folds, Groove, Mesh, gnorm, ss, unit
    from common.kinds import F64, Bools, Ints

    import bpy
    import numpy as np

    type Palette = dict[str, bpy.types.Material]

    def _materials() -> Palette:
        soft = toon.Tones(half=(.28, .56), contact=.54, deep=(.38, (.68, .60, .82)))

        def satin(name: str, light: str, shadow: str) -> bpy.types.Material:
            return toon.toon("gm_top_" + name, light, shadow, tones=soft, cast=.72,
                             rim=.42, rim_depth=.012, spec=.028, spec_col="#B6AFE4")

        indigo = satin("midnight", "#333069", "#201C49")
        purple = satin("orchid", "#A465DA", "#603C97")
        # Low, broad satin lobes on the halter; a narrower lilac flash at the waist.
        # Keep the ivory and the welt matte, even where they share the same mesh.
        _ = toon.silk(indigo, wide="#65599E", peak="#ADA0FD", broad=.48, narrow=.34,
                      shade=.46, thread=.25, wave=.052, band=.25, flat=.52, edge=(.23, .82))
        _ = toon.silk(purple, wide="#D996F8", peak="#F0C8FF", broad=.52, narrow=.23,
                      shade=.47, thread=.08, wave=.06, band=.27, flat=.42, edge=(.16, .84))
        return {
            "indigo": indigo,
            "lining": satin("ink", "#393265", "#241D43"),
            "white": satin("ivory", "#FFF8F2", "#D6C6E4"),
            "purple": purple,
            "blue": satin("sky", "#99B5FC", "#7468BE"),
            "gold": toon.gold("gm_top_champagne", stops=[
                (.00, "#855244"), (.29, "#D0926F"), (.46, "#FFD6B4"), (.52, "#FFFAE8"),
                (.62, "#F9D0AA"), (.82, "#AD7261"), (1., "#FFF4DC")]),
        }

    # Distances in metres stay constant across the shallow underarm and the high collar.
    WELT = (0., .00065, .0011, .00155, .0022, .00285, .0034, .0040, .00445, .00495)

    def _sew(ctx: Ctx, name: str, mats: Palette, main: str, p: F64, d: F64, *, closed: bool = True,
             thick: float = .00145, line: float = .0013, piping: F64 | None = None,
             facing: tuple[str, Bools] | None = None, normals: F64 | None = None,
             seam: Ints | None = None, seat: tuple[float, float, float, float] | None = None) -> None:
        """One rounded, lined shell. Both gilt thread and turn-back belong to its net.

        ``d`` measures inwards from the bound edges. ``piping`` is distance from
        an additional line of gold, measured in half-widths. ``facing`` pairs
        an optional facing colour with its vertex mask.
        """
        q = abs(d - .0022) / .00135
        if piping is not None:
            q = np.minimum(q, piping)
        # Two couched yarns, a rolled foot and running pick stitches. The relief
        # belongs to the cut piece itself, so it shares all the fabric weights.
        cut = pattern.Panel(p, closed, equal_turn=False, epsilon=1e-9)
        threads = (top_cloth.Couched(.0022, .00245, .00058),
                   top_cloth.Couched(.00445, .00106, .00028))
        rise = cut.hem((.0048, .00032), threads, distance=d, piping=(q, 2., .00056),
                       stitches=(48 if closed else 12, .00025, .00445, .00155))
        palette = [mats[main], mats["lining"], mats["gold"]]
        field = 0
        if facing is not None:
            colour, mask = facing
            palette.append(mats[colour])
            field = np.where(cut.cells(mask.astype(float)) > .49, 3, 0)
        outer = np.where(cut.cells(q) <= 1., 2, field)
        shell, dye = cut.sew(thick, rise, outer, 1, 1, normals=normals)
        roll = shell.rep(.32 + .68 * ss(.9, 1.9, q))
        shares = {name: np.where(w > .002, w, 0.) for name, w in weights(shell.v).items()}
        faces, uv = shell.f, shell.u
        if seam is not None:
            faces, uv, dye = cut.open_seam(shell, dye, seam, welt=1)
        vertices = shell.v
        if seat is not None:
            # Pull both plies of the centre tip into the clasp after measuring UV and weights.
            # This narrow region is inside the fixed part of the shoulder yoke. Use the
            # same rounded rest coordinates as the fitted garment, in millimetres.
            low, high, depth, drop = seat
            mm = vertices.astype(np.float32).astype(float) * 1000.
            amount = ss(low, high, mm[:, 2])
            mm[:, 1] += depth * amount
            mm[:, 2] -= drop * amount
            vertices = mm * .001
        garment = Mesh().add(vertices, faces, shares, uv, dye, ts=roll)
        _ = garment.out(ctx, "gm_top_" + name, palette, outline=line, taper=True, line="#291F45", fine=1)

    def _sash_edges(a: F64) -> tuple[F64, F64]:
        # High in front: the drop is on the *bottom peak*, not in the middle of a belt.
        c, s = np.cos(a), abs(np.sin(a))
        bottom = np.where(c >= 0, 1.202 - .061 * s, 1.141 + .009 * c**2)
        top = np.where(c >= 0, 1.242 - .055 * s, 1.187 + .019 * c**2)
        return bottom, top

    def _bodice(ctx: Ctx, mats: Palette) -> None:
        # Two columns either side of the centre line spread apart only inside
        # the window. Extra stations support the gilded welt and princess seams.
        dart = .817
        half = np.r_[.007, .020, .034, .048, .065, np.linspace(.091, dart - .05, 17),
                     dart + np.array([-.027, -.014, 0, .014, .027]),
                     pattern.stations((dart + .05, 2.12, 2.62, np.pi), (25, 22, 10))]
        a = np.r_[-half[::-1], half[:-1]]
        angle = abs(a)
        # Leave the same side windows above the sash and the same back panel.
        lo = _sash_edges(a)[1] - .004 + .025 * ss(.69, 1.51, angle) * ss(2.64, 1.64, angle)
        front = 1.425 - .151 * ss(.51, 1.28, angle)
        back = 1.427 - .153 * ss(.46, 1.25, np.pi - angle)
        hi = np.maximum(front, back)
        z = pattern.matched_edges(lo, hi, WELT, .006, 58)
        # Extra rows either side of the tightest turn keep the rolled rim from
        # folding over the adjacent binding when subdivided.
        j = int(np.argmin(abs(z[:, len(half)] - 1.329)))
        z = np.insert(z, [j, j + 1], .5 * (z[j - 1:j + 1] + z[j:j + 2]), axis=0)
        cut = len(half) - 1
        z += (z[:, cut, None] - z) * ss(.68, .085, angle) * ss(1.244, 1.259, z)
        rows = np.flatnonzero((z[:, cut] > 1.251) & (z[:, cut] < 1.395))
        seam = rows[:-1] * len(a) + cut
        foot, apex = z[rows[0], cut], z[rows[-1], cut]
        # The torso widens at the middle; compensate in angle to keep a tapered
        # lower V and gently bowed shoulder lines in frontal projection.
        spread = np.interp(z, [foot, 1.276, 1.306, 1.329, 1.355, 1.378, apex],
                            [0., .187, .354, .486, .328, .158, 0.])
        a = a + np.sign(a) * spread * np.clip((.767 - angle) / (.767 - .065), 0., 1.)
        angle = abs(a)
        # Lift the outer velvet around the aperture to seat the ivory panel
        # underneath, without reducing the shared skin clearance on either piece.
        surround = ss(.715, .54, angle) * ss(1.239, 1.248, z) * ss(1.423, apex, z)
        folds = Folds([Groove(1.248, .008, .00115, .084, .008, -.01, sl=.44),
                       Groove(1.251, .007, .00088, .058, .015, -.01, sl=-.29),
                       Groove(1.397, .007, .00110, .079, .014, -.01, sl=.28),
                       Groove(1.228, .009, .00095, .074, .125, .175, sl=-.36)])
        # Tension fans run from the seam at the throat and the lower clasp.
        # Smoothly relax them before the inset and before the back lacing.
        arc = angle * .096
        tension = Folds([Groove(1.250, .0068, .00165, .119, .057, .026, sl=.32),
                         Groove(1.259, .0048, .00110, .096, .044, .015, sl=.46),
                         Groove(1.395, .0046, .00116, .072, .012, -.025, sl=.23),
                         Groove(1.382, .0064, .00096, .076, .025, -.025, sl=-.15)])
        tension_height = tension.disp(z, arc) * ss(.52, .73, angle) * ss(1.41, 1.10, angle)
        relief = .0032 * surround + folds.disp(z, angle * .091) + tension_height
        p = surface(a, z, CLOTH_CLEARANCE + relief)
        # Do not interpolate normals across the open space.
        n = unit(p - surface(a, z))
        around = np.where((z >= foot - .006) & (z <= apex), abs(angle - spread - .034) / .014, 2.)
        piping = np.minimum(abs(angle - dart) / .014, around)
        d = np.minimum(z - lo, hi - z)
        _sew(ctx, "halter", mats, "indigo", p, d, piping=piping, seam=seam, normals=n, line=.00084)

    def _lozenge(ctx: Ctx, mats: Palette) -> None:
        # A separate bias-cut lining, caught beneath the rim on all four sides.
        # Its four corners stay sharp without poles or collapsed terminal rows.
        stations = pattern.matched_edges(0., 1., (0., .012, .025, .038, .055, .074), .10, 17)
        u, v = np.meshgrid(stations, stations)
        a = .616 * (u - v)
        z = 1.248 + .081 * (u + v) - .003 * u * v
        d = .088 * np.minimum.reduce([u, v, 1 - u, 1 - v])
        bias = Folds([Groove(1.279, .005, .0015, .055, .006, -.03, sl=.44),
                      Groove(1.272, .0038, .00092, .043, .001, -.03, sl=.36),
                      Groove(1.373, .0045, .00125, .050, .011, -.03, sl=-.30)])
        tucks = bias.disp(z, np.abs(a) * .10) * ss(.002, .014, d)
        p = surface(a, z, CLOTH_CLEARANCE + tucks)
        _sew(ctx=ctx, name="lozenge", mats=mats, main="white", p=p, d=d, closed=False, thick=.0010,
             line=.00020, facing=("indigo", d < .001), seat=(1393., 1407., .58, 1.64))

    def _collar(ctx: Ctx, mats: Palette) -> None:
        # Two little turned corners open into a V at the chin. The lower edge dips
        # to catch the front yoke but climbs off the exposed shoulder line.
        h = np.r_[.048, .074, .106, .138, .174, np.linspace(.23, np.pi, 41)]
        a = np.r_[h, 2 * np.pi - h[-2::-1]]
        angle = np.minimum(a, 2 * np.pi - a)
        lo = 1.416 + .018 * np.sin(a)**2 + .006 * np.maximum(0, -np.cos(a))**2
        hi = 1.462 - .026 * np.exp(-(angle / .57)**1.16)
        z = pattern.matched_edges(lo, hi, WELT, .006, 9)
        t = (z - lo) / (hi - lo)
        # Loft a free-standing neckband between the foot of the collar and the neck.
        # Using a clamped body normal above the last neck ring folds the lining back
        # into itself where the shoulder slope abruptly ends.
        radial = np.stack((np.sin(a), -np.cos(a), np.zeros_like(a)), axis=-1)
        opening = ss(.85, .15, angle)[:, None]
        base = surface(a, lo) + (.0135 + .0025 * opening) * radial
        neck = surface(a, 1.44) + (.0075 + .0035 * opening) * radial
        slope = t + .21*t*(1-t)
        arc = base + slope[..., None]*(neck-base)
        p = np.stack((arc[..., 0], arc[..., 1], z), axis=-1)
        folds = .00065 * top_relief.ridge(t + .09 * np.sin(3 * a), .26, .37)
        flare = .0023 * (1 - ss(.0, .50, t)) + .00085 * ss(.7, 1., t)
        p += gnorm(p) * (folds + flare)[..., None]
        d = np.minimum(hi - z, (angle - h[0]) * .038)
        _sew(ctx, "collar", mats, "indigo", p, d, closed=False, thick=.0016, line=.00092)

    def _peplum(a: F64, z: F64) -> F64:
        # At rest the rolls of the two bias returns are continuous with the
        # sash over each hip. The centre clasp and rear ties do not move.
        return .028 * np.sin(a)**3 * ss(1.179, 1.116, z)


    def _sash(ctx: Ctx, mats: Palette) -> None:
        a = np.linspace(-np.pi, np.pi, 192, endpoint=False)
        lo, hi = _sash_edges(a)
        z = pattern.matched_edges(lo, hi, WELT, .006, 18)
        t = (z - lo) / (hi - lo)
        # Only the upper binding wraps over the bodice. Ease the lower binding back
        # towards the torso, drawing a shallow pair of diagonal folds into the pin.
        p = surface(a, z, CLOTH_CLEARANCE + .0008)
        fold = top_relief.ridge(t + .30 * abs(a), .83, .26) * ss(1.1, .08, abs(a))
        ripple = np.sin(np.pi*t) * ss(1.60, 1.03, abs(a))
        pleat = top_relief.ridge(t - .29*abs(a), .24, .33) - .61*top_relief.ridge(t - .29*abs(a), .41, .25)
        ease = .0037 * ss(.67, .96, t) + .00064 * np.sin(np.pi * t) + .0011 * fold + .00135*ripple*pleat
        p += gnorm(p, True) * ease[..., None]
        p[..., 0] += _peplum(a, z)
        d = np.minimum(z - lo, hi - z)
        _sew(ctx=ctx, name="sash", mats=mats, main="purple", p=p, d=d, thick=.00175, line=.0010,
             facing=("blue", (z - lo < .005) & (abs(a) < 1.05)))

    def _bias_wings(ctx: Ctx, mats: Palette) -> None:
        """The pair of indigo returns between the chevron and the open waist.

        The navel remains visible. The widening central opening is cut on the
        bias, rather than simulated by narrowing the underlying torso.
        """
        u = pattern.matched_edges(0., 1., (0., .007, .015, .025, .037, .048, .063), .08, 48)
        v = np.linspace(0., 1., 39)[:, None]
        for sign, label in ((1, "L"), (-1, "R")):
            q = u if sign > 0 else u[::-1]
            opening = .152 + .925*(1. - v)**1.06
            a = sign * (opening + (1.98 - opening)*q)
            lo = 1.087 + .013 * ss(.08, .97, q)
            hi = _sash_edges(a)[0] - .00365
            z = (1. - v)*lo + v*hi
            grain = np.sin(np.pi*v) * np.sin(3.5*np.pi*q - .68*v)
            flare = (1.-v)**1.7 * (.009 + .004*ss(.36, .0, q))
            p = surface(a, z, CLOTH_CLEARANCE + flare + .00125*grain)
            # Allow the bias-cut wing to spring free of the skin towards the hip.
            # Width grows over the three measured sections, not at the navel.
            free = ss(1.170, 1.108, z)
            p[..., 0] += _peplum(a, z)
            p[..., 1] -= .006 * np.cos(a) * free
            d = np.minimum(np.minimum(z-lo, hi-z), np.minimum(q, 1.-q)*.103)
            _sew(ctx, "bias_" + label, mats, "indigo", p, d, closed=False, thick=.00135,
                 line=.00060, facing=("blue", (q < .061) & (z < 1.150)))


    def back_anchors() -> tuple[F64, F64]:
        """Upper and lower eyelet centres for the separate bow, in rest space."""
        return surface(np.pi, 1.227, .0090), surface(np.pi, 1.175, .0105)

    def _bail(eyes: Mesh, upper: F64, lower: F64) -> None:
        # Lay a rounded oval bail on the chord between the two actual star tips.
        # On the inclined chest, a fixed offset leaves it floating in profile.
        x = np.array([1., 0., 0.])
        y = unit(upper - lower)
        depth = unit(np.cross(x, y))
        h = .5 * np.linalg.norm(upper - lower) - .0013
        width = min(.00415, .94 * float(h))
        gauge = min(.0010, .34 * width**2 / h)
        loop = cloth_trim.Oval(width, h, 36)
        verts, faces, uv = loop.wire(.5 * (upper + lower), x, y, depth, gauge, 12)
        _ = eyes.add(verts, faces, weights(verts), uv)

    def _hardware(ctx: Ctx, mats: Palette) -> None:
        # Shared faceted star settings, each rigid on its nearest torso support.
        tips: list[F64] = []
        for name, z, r, lift, bone in (
            ("throat", 1.386, .0235, .0119, "chest"),
            ("heart", 1.324, .0315, .0091, "chest"),
            ("clasp", 1.244, .0175, .0131, "chest"),
            ("drop", 1.194, .0235, .0099, "spine"),
        ):
            p, n = surface(0., z, lift), pattern.normal_at(surface, 0., z, .005, .002)
            _ = star(ctx=ctx, name="gm_top_" + name, center=p, radius=r, bone=bone,
                     normal=n, gold_only=name == "clasp")
            up = unit(np.cross(n, [1., 0., 0.]))
            tips.append(p + (r if len(tips) % 2 else -r) * up)

        for side, a in (("L", .817), ("R", -.817)):
            z = float(_sash_edges(np.asarray(a))[1]) + .011
            _ = star(ctx=ctx, name="gm_top_dart." + side, center=surface(a, z, .0100), radius=.0062, bone="chest",
                     normal=pattern.normal_at(surface, a, z, .005, .002), gold_only=True)

        eyes = Mesh()
        for p in back_anchors():
            n = pattern.normal_at(surface, np.pi, p[2], .005, .002)
            cloth_trim.eyelet(eyes, p, n, .0049, .00110, 32, 12, weights, rigid=False)
        _bail(eyes, tips[0], tips[1])
        _bail(eyes, tips[2], tips[3])
        _ = eyes.out(ctx, "gm_top_eyelets", mats["gold"], outline=.0006, fine=1)

    def build(ctx: Ctx) -> None:
        mats = _materials()
        _bodice(ctx, mats)
        _lozenge(ctx, mats)
        _collar(ctx, mats)
        _sash(ctx, mats)
        _bias_wings(ctx, mats)
        _hardware(ctx, mats)
