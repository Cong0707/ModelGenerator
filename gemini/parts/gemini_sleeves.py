from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    from typing import Final

    from common import cloth_pattern, sleeve_cut as cut, toon, top_cloth
    from common.rig import Bone, Ctx
    from .gemini_accessories import star
    from common.body import CLOTH_CLEARANCE
    from common.top_geo import ss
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

    def _sew(ctx: Ctx, name: str, bone: str, mats: Palette, points: F64, dye: Ints, line: float,
             *, tuck: F64 | None = None, stripe: Ints | None = None) -> None:
        """Both plies and the rolled hem share a single BASE bone and dart.

        Splitting the sleeve at the elbow avoids interpolating opposing bone
        rotations across a short strip, which used to turn the tube inside out.
        """
        panel = cloth_pattern.Panel(points, True, equal_turn=True, epsilon=1.e-8)
        raised = panel.hem((.0045, .00046), (top_cloth.Couched(.0021, .0031, .00054),))
        if stripe is not None:
            # The binding follows the physical seam on each radial, including its extra support rows.
            d = panel.length - panel.length[stripe, np.arange(points.shape[1])]
            raised += top_cloth.cord(d, .005, .00112)
            raised += top_cloth.cord(d + .004, .0022, .00051)
        cloth, ids = panel.sew(.00155, raised, dye, LILAC, PEARL)
        obj = ctx.mesh(name=name, v=cloth.v, fs=cloth.f, mats=mats, weights=bone, uv=cloth.u, mat_idx=ids,
                       outline=line, line="#362654", fine=1, crease=0, normals="keep")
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
        start = .011 + .004 * ss(-.34, 1., -np.sin(theta))
        return start, cut.elbow_draw(theta, angle, softness=.024, intake=.125, release=.092)

    def _gather(ctx: Ctx, s: int, upper: Bone, mats: Palette) -> None:
        """Gathered armlet: turned lavender edge, two compressed bias folds."""
        shoulder, elbow = np.asarray(upper.head, float), np.asarray(upper.tail, float)
        frame = cut.Section.straight(elbow, elbow - shoulder, s)
        theta = cut.turns(112, s)
        u = np.linspace(0., 1., 59)[:, None]
        edge, draw = _dart(s, theta, False)
        start = .625 * np.linalg.norm(elbow - shoulder)
        d = (1.-u) * start + u * edge
        crown = 1. - ss(.02, .18, u)
        pinch = np.sin(np.pi * u)
        crease = cut.flutes(theta, u, 6, 2.8, (3, .4), power=3)
        r = .043 + EASE + .009*crown + .010*pinch + .003*ss(.45, 1., 1.-u)
        r = r - (.007*pinch + .003*crown) * crease
        r += .0018 * np.sin(10.*theta + u) * crown + .0015 * np.sin(14.*u - 3.*theta) * pinch
        # The shoulder cut has a slightly gathered scallop; the narrow
        # valley underneath is the drawstring casing, not a painted shadow.
        scallop = cut.flutes(theta, 0., 8, 0., (5, .45))
        d += .0034*scallop*crown
        r += .0042*crown*(.7+.3*scallop) - .0020*np.exp(-((u-.19)/.047)**2)
        r += .0031*np.sin(8.*theta+.38*np.sin(3.*theta)+1.7*u)*pinch**2
        points = frame.point(theta, r, run=-d)
        dye = np.where(u[:-1] < .15, LILAC, np.where(u[:-1] < .17, GOLD, PEARL))
        _sew(ctx, "gm_gather." + upper.name[-1], upper.name, mats, points, dye, .00115,
             tuck=-(draw*u)[..., None]*frame.axis)

    def _bell(ctx: Ctx, s: int, upper: Bone, fore: Bone, mats: Palette) -> None:
        """A bias-cut bell with an open wrist, deep fan pleats and a pointed facing."""
        elbow, wrist = np.asarray(fore.head, float), np.asarray(fore.tail, float)
        frame = cut.Section.straight(elbow, wrist - elbow, s)
        length = np.linalg.norm(wrist - elbow)
        theta = cut.turns(128, s)
        edge, draw = _dart(s, theta, True)
        # Sew along the chevron rather than assigning jagged bands after lofting.
        point = np.abs(np.sin(theta + .24))
        seam = .445 + .30 * point
        facing = tuple(seam[0] + off for off in (0., .007, .014, .021, .024, .029))
        u = cloth_pattern.stations((0., *facing, .969, .979, .986, .991, .997, 1.), {0: 37, len(facing): 27})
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
        valley = cut.flutes(theta, u, 5, 1.6, (3, .42), power=3)
        r = .050 + gain * (width - .050)
        r += (.004*np.sin(3.*theta - 2.*u) - .012*valley) * np.sin(.8*np.pi*u)
        r += .002 * np.sin(13.*u + 2.2*np.cos(theta)) * np.sin(np.pi*u)**2
        scallop = cut.flutes(theta, u, 7, .64, (3, .38))
        fluting = ss(.59, 1., u) * (.20 + .80*drape)
        r += .0092*fluting*scallop + .0028*np.sin(9.*theta + 2.64*u)*np.sin(np.pi*u)**2
        d += .0057 * fluting * scallop
        gusset = (.043*outside**1.15+.007) * ss(.14, 1., u)
        r += gusset
        points = frame.point(theta, r, run=d)
        # The rising forearm rolls the outer lip away from the palm. The long
        # underfold fans down and outward while the short facing retreats.
        turn = (.5 + .5*np.cos(theta - 1.51))**2
        relax = u * (.018*drape**5 - .075*turn)
        tuck = (draw*(1. - u) + relax)[..., None]*frame.axis
        # Release the extra bias only on the hanging side opposite the
        # elbow notch; a rolled-in forearm keeps this fold compressed.
        fan = ss(.10, 1., u) * drape**4 * np.clip(-draw/.092, 0., 1.)**2
        tuck += (length*fan - 1.18*gusset)[..., None] * frame.radial(theta)
        dye = np.where(u[:-1] < seam, NAVY, np.where(u[:-1] < seam+.024, GOLD, PEARL))
        # Narrow cobalt seam between the ivory panel and the iris bias binding.
        dye[-10:-9] = INK
        dye[-8:-3] = IRIS
        dye[-3:] = GOLD
        _sew(ctx, "gm_bell_cloth." + fore.name[-1], fore.name, mats, points, dye, .00155,
             tuck=tuck, stripe=np.argmax(u[:-1] >= seam, axis=0) + 1)

        # The two brooch parts share the same rigid motion as the gauze.
        mount = cut.Section.straight(elbow, elbow - np.asarray(upper.head, float), s)
        angle = np.asarray(-.17 if s > 0 else .57)
        normal = mount.radial(angle)
        root, _ = _dart(s, angle, False)
        pin = mount.point(angle, .061, run=-(.030 + root))
        _ = star(ctx, "gm_upper_pin." + upper.name[-1], pin, .016, upper.name, normal=normal, gold_only=True)
        _ = star(ctx, "gm_upper_drop." + upper.name[-1], pin + .025*mount.axis, .007, upper.name, normal=normal)

    def _cuff(ctx: Ctx, s: int, fore: Bone, mats: Palette) -> None:
        """The fluted pearl lining ends before the hand flexion crease."""
        elbow, wrist = np.asarray(fore.head, float), np.asarray(fore.tail, float)
        frame = cut.Section.straight(elbow, wrist - elbow, s, fractional=True)
        theta = cut.turns(112, s)
        u = np.linspace(0., 1., 53)[:, None]
        flare = ss(.70, 1., u)
        wave = cut.flutes(theta, u, 11, -1.6, (3, .53))
        radius = .031 + EASE + .0025*u + (.009 + .0062*wave)*flare
        t = .525 + .369*u + .014*flare*wave
        points = frame.point(theta, radius, run=t)
        dye = np.where((u[:-1] >= .64) & (u[:-1] < .69), BLUE, PEARL)
        _sew(ctx, "gm_wrist." + fore.name[-1], fore.name, mats, points, dye, .00105)
        angle = np.asarray(-.31 if s > 0 else .49)
        normal = frame.radial(angle)
        pin = frame.point(angle, .0465, run=.774)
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
