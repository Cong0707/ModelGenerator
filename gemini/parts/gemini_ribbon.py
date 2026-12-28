from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini: lacing on the halter, folded bow and mitred ties (+Y is out)."""

    from common import toon
    from common.rig import Ctx
    from common import top_relief
    from common.body import CLOTH_CLEARANCE, surface, weights
    from .gemini_top import back_anchors
    from common.top_geo import ss
    from common.kinds import F64, Ints

    import bpy
    import numpy as np
    from numpy import pi, sin


    type Fabrics = tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material]

    def _cut(cols: int, rows: int) -> tuple[F64, F64]:
        q, t = np.meshgrid(np.linspace(-1., 1., cols + 1), np.linspace(0., 1., rows + 1))
        return q, t

    def _sew(ctx: Ctx, name: str, mats: Fabrics, p: F64, depth: float | F64, dye: Ints, *,
             face: int = 1, line: float = .00044, fitted: bool = False) -> None:
        """Keep the gold thread in the cloth net. No separate outlined trim sheets.

        The two tie surfaces are offset along their own normals. For a folded wing,
        use two profiles sharing the same XZ cut, so the lining cannot invert where
        the pleats narrow at the knot.
        """
        ns = None if fitted else np.broadcast_to(np.array((0., 1., 0.)), p.shape)
        cloth = top_relief.cloth(p, depth, out=face, ns=ns, c=1, ring=(90,) if fitted else ())
        ids = np.zeros(len(cloth.m), int)
        ids[cloth.m == 0] = dye.ravel()
        # Use the same deformation field as the halter, including the soft sash transition.
        binding = [(bone, np.flatnonzero(w > 0), w[w > 0]) for bone, w in weights(cloth.v).items() if np.any(w > 0)]
        _ = ctx.mesh(name="gm_ribbon_" + name, v=cloth.v, fs=cloth.f, mats=mats, weights=binding,
                     uv=cloth.u, mat_idx=ids, outline=line, line="#2A214E", fine=1, crease=0, normals="keep")

    def _lace(ctx: Ctx, mats: Fabrics, upper: F64, lower: F64) -> None:
        # Width is sampled in angular columns, not a straight chord across the back.
        q, t = _cut(10, 56)
        z = 1.312 + (upper[2] - .019 - 1.312)*t
        outer = CLOTH_CLEARANCE + .0036 + .0051*ss(1.229, 1.206, z)
        dye = np.zeros_like(t[:-1, :-1], dtype=int)
        dye[:, (1, -2)] = 2
        for s, label in ((1, "L"), (-1, "R")):
            # A short bridge at the crossover, not an extra gap over the whole back.
            mid = s*(.75 - 1.11*t - .075*sin(pi*t))
            bridge = .0032*ss(.24, .10, abs(mid)) if s > 0 else 0.
            a = pi - mid - .088*q
            p = surface(a, z, outer + bridge + .00045*(1-q*q))
            _sew(ctx, "cross_" + label, mats, p, .00115, dye, fitted=True, line=.00031)

        q, t = _cut(12, 24)
        z = upper[2] + (lower[2] - upper[2])*t
        p = surface(pi - .077*q, z, CLOTH_CLEARANCE + .0087 + .0003*(1-q*q))
        dye = np.zeros_like(t[:-1, :-1], dtype=int)
        dye[:, 5:7] = 2
        _sew(ctx, "rail", mats, p, .00125, dye, line=.00028, fitted=True)

    def _width(dz: F64) -> F64:
        return .0127 + .0022*(dz/.017)**2

    def _knot(ctx: Ctx, mats: Fabrics, c: F64) -> None:
        # Rolled band over the pinched ends. The gold four-point is woven through
        # the centre, not a single polygon in front of the body.
        q, t = _cut(36, 44)
        h = 1-2*t
        dz = h*(.018 - .0015*q**6)
        x = q*_width(dz)
        fullness = np.sqrt((1-.93*q**4)*(1-.87*h**4))
        y = .020 + .014*fullness + .0009*sin(2*pi*t + .7*q)
        p = c + np.stack((x, y, dz), -1)
        star = (abs(q)/.68)**.62 + (abs(h)/.74)**.62
        dye = np.where(((abs(q) > .79) & (abs(q) < .91)) | (star < 1.), 2, 0)
        _sew(ctx, "knot", mats, p, .028*fullness, dye[:-1, :-1], line=.00034)

    def _wing(ctx: Ctx, mats: Fabrics, c: F64, s: int, label: str) -> None:
        # A narrow pinched throat, one broad roll and two subsidiary pleats that
        # open into a rounded outer fold. Profile thickness falls to the free edge.
        q, t = _cut(36, 32)
        spread = ss(.0, .84, t)
        height = .009 + .020*spread - .003*ss(.83, 1., t)
        dz = q*height + (.011 + .0015*s)*t - .002*sin(pi*t)
        x = _width(dz)*(1-t) + (.079 - .006*q**4)*t + .00095
        depth = .0026 + .019*sin(pi*t)**.84 * (1 - .88*q**4)
        valley = np.exp(-((q - .16 + .25*t)/.22)**2)
        fold = .004*sin(pi*t) * (1. - .52*t) * (sin(2*pi*q + .6*t) - 1.15*valley)
        y = .020 + .5*depth + fold + .0025*sin(pi*t) - .006*t*t + .003*q*t
        p = c + np.stack((s*x, y, dz), -1)
        dye = np.ones_like(t[:-1, :-1], dtype=int)
        dye[:, (1, -2)] = 2
        dye[-2:, :] = 0
        _sew(ctx, "loop_" + label, mats, p, depth, dye, face=s, line=.00052)

    def _tail(ctx: Ctx, mats: Fabrics, c: F64, s: int, label: str) -> None:
        q, t = _cut(24, 40)
        width = .004 + .009*ss(0., .45, t) - .0025*ss(.68, 1., t)
        x = .010 + .036*t + .017*sin(pi*t)**2 + q*width
        y = .0076 - .006*ss(.1, .53, t) + .010*ss(.51, 1., t) + .0025*t*(1-q*q)
        dz = -.008 - (.076 + .003*s)*t + .011*(1-abs(q))*t**5 + .005*q*t
        p = c + np.stack((s*x, y, dz), -1)
        dye = np.zeros_like(t[:-1, :-1], dtype=int)
        dye[:, (1, -2)] = 2
        dye[-2, :] = 2
        _sew(ctx, "tail_" + label, mats, p, .0018, dye, face=s, line=.00042)

    def build(ctx: Ctx) -> None:
        indigo = toon.toon("gm_ribbon_indigo", "#4C4B99", "#29285E", spec=.10, spec_col="#BFCBFF", rim=.40)
        violet = toon.toon("gm_ribbon_violet", "#A56BE0", "#65429B", spec=.10, spec_col="#E7D8FF", rim=.42)
        gold = toon.gold("gm_ribbon_gold", stops=[(0., "#93614E"), (.35, "#D6A176"), (.52, "#FFF0CC"),
                                                   (.75, "#D89B73"), (1., "#FFF6D8")])
        mats = (indigo, violet, gold)
        upper, lower = back_anchors()
        c = .5*(upper + lower)
        _lace(ctx, mats, upper, lower)
        _knot(ctx, mats, c)
        for s, label in ((1, "L"), (-1, "R")):
            _wing(ctx, mats, c, s, label)
            _tail(ctx, mats, c, s, label)
