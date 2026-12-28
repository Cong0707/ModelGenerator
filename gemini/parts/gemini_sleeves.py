from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    from typing import Final

    from common import toon
    from common.rig import Bone, Ctx
    from common import top_cloth, top_relief
    from .gemini_accessories import star
    from common.body import CLOTH_CLEARANCE
    from common.top_geo import ss, unit
    from common.bl import driver, fill
    from common.kinds import F64, Ints

    import bpy
    import numpy as np


    NAVY: Final[int] = 0
    PEARL: Final[int] = 1
    LILAC: Final[int] = 2
    IRIS: Final[int] = 3
    BLUE: Final[int] = 4
    INK: Final[int] = 5
    GOLD: Final[int] = 6
    EASE: Final[float] = CLOTH_CLEARANCE
    type Palette = list[bpy.types.Material]

    def _materials() -> Palette:
        soft = toon.Tones(half=(.22, .60), contact=.28, deep=(.32, (.68, .60, .82)))
        colours = (
            ("midnight", "#3C3C84", "#292653"),
            ("ivory", "#FFF9F4", "#E2D5ED"),
            ("lilac", "#CFADEB", "#9576BA"),
            ("iris", "#9967D8", "#6640A5"),
            ("periwinkle", "#96C5FF", "#666EBF"),
            ("ink", "#423D80", "#2E285C"),
        )
        mats = [toon.toon("gm_sleeve_" + label, day, dusk, cast=.71, rim=.48,
                          tones=soft, rim_depth=.012) for label, day, dusk in colours]
        mats.append(toon.gold("gm_sleeve_champagne", stops=[
            (.00, "#A56748"), (.32, "#D29C72"), (.46, "#FFD4A1"),
            (.52, "#FFF8DE"), (.60, "#FFE3BD"), (.82, "#D9A077"), (1., "#FFF5D5")]))
        _ = toon.silk(mats[NAVY], wide="#6E62AE", peak="#B9BDFF", broad=.55, narrow=.30, shade=.44,
                      thread=.22, wave=.056, band=.26, flat=.51, edge=(.23, .78))
        _ = toon.silk(mats[PEARL], wide=None, peak="#FFF7FC", broad=.36, narrow=.23, shade=.36,
                      thread=.12, wave=.065, band=.22, flat=.55, edge=(.23, .83))
        return mats

    def _frame(axis: F64) -> tuple[F64, F64]:
        """A stable circular frame whose front direction stays on the camera side."""
        a = unit(np.asarray(axis, float))
        seed = np.broadcast_to(np.array((0.0, -1.0, 0.0)), a.shape)
        across = unit(np.cross(a, seed))
        # BASE arm axes never approach -Y, but keep a fallback for a folded display arm.
        bad = np.linalg.norm(across, axis=-1, keepdims=True) < 1.0e-5
        if np.any(bad):
            fallback = np.broadcast_to(np.array((1.0, 0.0, 0.0)), a.shape)
            across = np.where(bad, unit(np.cross(a, fallback)), across)
        return unit(np.cross(across, a)), across

    def _sew(
        ctx: Ctx,
        name: str,
        bone: str,
        mats: Palette,
        points: F64,
        dye: Ints,
        lining: int,
        line: float,
        *,
        tuck: F64 | None = None,
    ) -> None:
        """Both plies and the rolled hem share a single BASE bone and dart.

        Splitting the sleeve at the elbow avoids interpolating opposing bone
        rotations across a short strip, which used to turn the tube inside out.
        """
        # Integrate the length along each radial rather than stretching the
        # embroidery when extra support rings are inserted on the chevron.
        rows, cols = points.shape[:2]
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=2)
        dist = np.vstack([np.zeros(cols), np.cumsum(lengths, axis=0)])
        drop = dist / np.maximum(dist[-1], 1.e-8)
        axial = np.column_stack((drop, drop[:, 0]))
        turn = np.broadcast_to(np.linspace(0., 1., cols + 1), (rows, cols + 1))
        uv = np.stack((turn, axial), axis=-1)
        edge = np.minimum(dist, dist[-1] - dist)
        raised = top_cloth.lip(edge, .0045, .00046) + top_cloth.cord(edge-.0021, .0031, .00054)
        if name.startswith("gm_bell_"):
            # Use the actual seam row, so the seam keeps the same height in
            # both the hanging and the folded, driver-controlled position.
            stripe = np.argmax(dye == GOLD, axis=0)
            middle = dist[stripe+1, np.arange(cols)]
            raised += top_cloth.cord(dist-middle, .005, .00112)
            raised += top_cloth.cord(dist-middle+.004, .0022, .00051)
        cloth = top_relief.cloth(points, .00155, cu=True, uv=uv, up=raised, c=1)
        ids = np.where(cloth.m == 1, lining, PEARL if lining == LILAC else NAVY)
        outer = np.broadcast_to(dye, (len(points)-1, points.shape[1])).ravel()
        ids[cloth.m == 0] = outer
        obj = ctx.mesh(
            name=name,
            v=cloth.v,
            fs=cloth.f,
            mats=mats,
            weights=bone,
            uv=cloth.u,
            mat_idx=ids,
            outline=line,
            line="#362654",
            fine=1,
            crease=0,
            normals="keep",
        )
        if tuck is not None:
            _press(ctx, obj, cloth.v + cloth.rep(tuck), bone[-1])

    def _press(ctx: Ctx, obj: bpy.types.Object, xyz: F64, side: str) -> None:
        """Close a bias dart as the elbow flexes. Both cuts live in BASE space.

        If A and B are the arm lengths and d is the shoulder-to-wrist span,
        tan(flex/2) = sqrt(((A+B)^2-d^2)/(d^2-(A-B)^2)). A round sleeve of
        radius r must withdraw by r*tan(flex/2) on the inside of the bend.
        The driver uses just bone heads and simple expressions, not a pose ID.
        """
        _ = obj.shape_key_add(name="Basis", from_mix=False)
        key = obj.shape_key_add(name="Elbow ease." + side, from_mix=False)
        fill(key.data, "co", np.asarray(xyz, np.float32).ravel())

        def bind(rig: bpy.types.Object) -> None:
            a, b = (rig.data.bones[prefix + side].length for prefix in ("upperarm.", "forearm."))
            dr = driver(key, "value")
            var = dr.variables.new()
            var.name = "span"
            var.type = "LOC_DIFF"
            for target, bone in zip(var.targets, ("upperarm.", "hand."), strict=True):
                target.id = rig
                target.bone_target = bone + side
                target.transform_space = "WORLD_SPACE"
            dr.expression = (f"min(1,max(0,(sqrt(max(0,{(a+b)**2:.10f}-span*span)/"
                             f"max(0.0001,span*span-{(a-b)**2:.10f}))-0.17)/2.23))")

        ctx.after.append(bind)

    def _dart(s: int, theta: F64, fore: bool) -> tuple[F64, F64]:
        """Mirrored pattern coordinates: zero at the front, positive outboard.

        The two arms lead with different seams. The underarm notches allow
        for the roll between the biceps and the pronated forearm. The eased
        side of the opening provides the extra cloth over the elbow cap.
        """
        angle = (.68 if fore else 1.31) if s > 0 else (-1.39 if fore else -.66)
        bend = np.cos(theta - angle)
        notch = .5 * (bend + np.sqrt(bend*bend + .024))
        outside = notch - bend
        start = .011 + .004 * ss(-.34, 1., -np.sin(theta))
        draw = .125 * notch - .092 * outside**2
        return start, draw

    def _ring(axis: F64, s: int, theta: F64) -> F64:
        front, across = _frame(axis)
        return np.cos(theta)[..., None] * front - s * np.sin(theta)[..., None] * across

    def _gather(ctx: Ctx, s: int, upper: Bone, mats: Palette) -> None:
        """Gathered armlet: turned lavender edge, two compressed bias folds."""
        shoulder, elbow = np.asarray(upper.head, float), np.asarray(upper.tail, float)
        axis = unit(elbow - shoulder)
        theta = -s * np.arange(112)[None, :] * (2.*np.pi / 112)
        u = np.linspace(0., 1., 59)[:, None]
        edge, draw = _dart(s, theta, False)
        start = .625 * np.linalg.norm(elbow - shoulder)
        d = (1.-u) * start + u * edge
        radial = _ring(axis, s, theta)
        crown = 1. - ss(.02, .18, u)
        pinch = np.sin(np.pi * u)
        crease = (.5 + .5 * np.cos(6.*theta + 2.8*u + .4*np.sin(3.*theta)))**3
        r = .043 + EASE + .009*crown + .010*pinch + .003*ss(.45, 1., 1.-u)
        r = r - (.007*pinch + .003*crown) * crease
        r += .0018 * np.sin(10.*theta + u) * crown + .0015 * np.sin(14.*u - 3.*theta) * pinch
        # The shoulder cut has a slightly gathered scallop; the narrow
        # valley underneath is the drawstring casing, not a painted shadow.
        scallop = np.cos(8.*theta+.45*np.sin(5.*theta))
        d += .0034*scallop*crown
        r += .0042*crown*(.7+.3*scallop) - .0020*np.exp(-((u-.19)/.047)**2)
        r += .0031*np.sin(8.*theta+.38*np.sin(3.*theta)+1.7*u)*pinch**2
        points = elbow - d[..., None]*axis + r[..., None]*radial
        dye = np.where(u[:-1] < .15, LILAC, np.where(u[:-1] < .17, GOLD, PEARL))
        _sew(ctx, "gm_gather." + upper.name[-1], upper.name, mats, points, dye, LILAC, .00115,
             tuck=-(draw*u)[..., None]*axis)

    def _bell(ctx: Ctx, s: int, upper: Bone, fore: Bone, mats: Palette) -> None:
        """A bias-cut bell with an open wrist, deep fan pleats and a pointed facing."""
        elbow, wrist = np.asarray(fore.head, float), np.asarray(fore.tail, float)
        axis = unit(wrist - elbow)
        length = np.linalg.norm(wrist - elbow)
        theta = -s * np.arange(128)[None, :] * (2.*np.pi / 128)
        radial = _ring(axis, s, theta)
        edge, draw = _dart(s, theta, True)
        # Sew along the chevron rather than assigning jagged bands after lofting.
        point = np.abs(np.sin(theta + .24))
        seam = .445 + .30 * point
        facing = np.array([0., .007, .014, .021, .024])[:, None]
        u = np.concatenate((np.linspace(0., seam, 37, endpoint=False).reshape(-1, theta.size),
                            seam.reshape(1, -1) + facing,
                            np.linspace(seam + .029, .969, 28).reshape(-1, theta.size),
                            np.broadcast_to(np.array([.979,.986,.991,.997,1.])[:, None], (5,theta.size))),
                           axis=0).reshape(-1, theta.size)
        hem = length * (.60 + .305 * ss(.05, 1., point))
        d = (1.-u)*edge + u*hem
        # Broad cloth ridges, narrow shaded valleys. The crease travels across
        # the panel instead of cutting complete horizontal grooves around it.
        drape = .5 + .5 * np.cos(theta + 2.44)
        # Open the forward/outboard gusset into the illustrated wide bell.
        # At a raised wrist the cut folds back along the elbow dart.
        outside = ss(-.13, .91, np.sin(theta))
        width = .078 + .013 * np.cos(theta - .78) + .049 * drape**5
        gain = .20*u + .80*ss(.05, 1.10, u)
        valley = (.5 + .5*np.cos(5.*theta + 1.6*u + .42*np.sin(3.*theta)))**3
        r = .050 + gain * (width - .050)
        r += (.004*np.sin(3.*theta - 2.*u) - .012*valley) * np.sin(.8*np.pi*u)
        r += .002 * np.sin(13.*u + 2.2*np.cos(theta)) * np.sin(np.pi*u)**2
        scallop = np.cos(7.*theta+.38*np.sin(3.*theta)+.64*u)
        fluting = ss(.59, 1., u) * (.20 + .80*drape)
        r += .0092*fluting*scallop + .0028*np.sin(9.*theta + 2.64*u)*np.sin(np.pi*u)**2
        d += .0057 * fluting * scallop
        gusset = (.043*outside**1.15+.007) * ss(.14, 1., u)
        r += gusset
        points = elbow + d[..., None]*axis + r[..., None]*radial
        # The rising forearm rolls the outer lip away from the palm. The long
        # underfold fans down and outward while the short facing retreats.
        turn = (.5 + .5*np.cos(theta - 1.51))**2
        relax = u * (.018*drape**5 - .075*turn)
        tuck = (draw*(1. - u) + relax)[..., None]*axis
        # Release the extra bias only on the hanging side opposite the
        # elbow notch; a rolled-in forearm keeps this fold compressed.
        fan = ss(.10, 1., u) * drape**4 * np.clip(-draw/.092, 0., 1.)**2
        tuck += (length*fan - 1.18*gusset)[..., None] * radial
        dye = np.where(u[:-1] < seam, NAVY, np.where(u[:-1] < seam+.024, GOLD, PEARL))
        # Narrow cobalt seam between the ivory panel and the iris bias binding.
        dye[-10:-9] = INK
        dye[-8:-3] = IRIS
        dye[-3:] = GOLD
        _sew(ctx, "gm_bell_cloth." + fore.name[-1], fore.name, mats, points, dye, LILAC, .00155,
             tuck=tuck)

        # The two brooch parts share the same rigid motion as the gauze.
        ua = unit(elbow - np.asarray(upper.head, float))
        angle = -.17 if s > 0 else .57
        normal = _ring(ua, s, np.asarray(angle))
        root, _ = _dart(s, np.asarray(angle), False)
        pin = elbow - (.030 + root)*ua + .061*normal
        _ = star(ctx, "gm_upper_pin." + upper.name[-1], pin, .016, upper.name, normal=normal, gold_only=True)
        _ = star(ctx, "gm_upper_drop." + upper.name[-1], pin + .025*ua, .007, upper.name, normal=normal)

    def _cuff(ctx: Ctx, s: int, fore: Bone, mats: Palette) -> None:
        """The fluted pearl lining ends before the hand flexion crease."""
        elbow, wrist = np.asarray(fore.head, float), np.asarray(fore.tail, float)
        axis = unit(wrist - elbow)
        theta = -s * np.arange(112)[None, :] * (2.*np.pi / 112)
        radial = _ring(axis, s, theta)
        u = np.linspace(0., 1., 53)[:, None]
        flare = ss(.70, 1., u)
        wave = np.cos(11.*theta + .53*np.sin(3.*theta) - 1.6*u)
        radius = .031 + EASE + .0025*u + (.009 + .0062*wave)*flare
        t = .525 + .369*u + .014*flare*wave
        points = elbow + t[..., None]*(wrist-elbow) + radius[..., None]*radial
        dye = np.where((u[:-1] >= .64) & (u[:-1] < .69), BLUE, PEARL)
        _sew(ctx, "gm_wrist." + fore.name[-1], fore.name, mats, points, dye, LILAC, .00105)
        normal = _ring(axis, s, np.asarray(-.31 if s > 0 else .49))
        pin = elbow + .774*(wrist-elbow) + .0465*normal
        _ = star(ctx, "gm_wrist_star." + fore.name[-1], pin, .015, fore.name, normal=normal)

    def build(ctx: Ctx) -> None:
        mats = _materials()
        bones = {b.name: b for b in ctx.bones}
        for side, s in (("L", 1), ("R", -1)):
            upper, fore = bones["upperarm."+side], bones["forearm."+side]
            _gather(ctx, s, upper, mats)
            _bell(ctx, s, upper, fore, mats)
            _cuff(ctx, s, fore, mats)

    def drape(rig: bpy.types.Object) -> None:
        """Verify that the posed rig still exposes only the BASE sleeve drivers."""
        required = ("upperarm.L", "upperarm.R", "forearm.L", "forearm.R", "hand.L", "hand.R")
        missing = [name for name in required if rig.pose.bones.get(name) is None]
        if missing:
            raise RuntimeError("Gemini sleeve BASE bones missing: " + ", ".join(missing))
