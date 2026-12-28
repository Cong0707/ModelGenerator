from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini V6/V7 star ornaments, the hairpin backing clip and dangling ear jewellery.

    V7 (jewelB) touches ONLY the head hairpin star set: the main star pose/size/shape, the two
    secondary stars and the compact spring clip.  ``star()``, ``jewels_v6.py`` craft and every
    non-head jewel (earrings, all shared chest / sleeve / skirt / shoe stars) are unchanged.

    ``star(ctx, name, center, radius, bone, normal=(0, -1, 0), gold_only=False, aspect=1.0,
    power=DEFAULT_POWER, roll=0.0)`` is the single shared four-point star builder used by the hairpin,
    the chest / sleeve stars and the ear pendants.  It keeps the V5 call signature and the
    ``(rim, core)`` return pair (``rim`` = gold body named ``name``; ``core`` = crystal
    ``name + "_gem"`` or solid gold ``name + "_solid"``).  Geometry and the procedural 2K
    texture live in :mod:`gemini.parts.jewels_v6`.

    Every star has a two-layer polished gold setting (outer halo + beaded inner bezel), four
    inner claws and a multi-level faceted crystal.  The star outline is a concave superellipse
    sampled uniformly by arc length; every concave arc carries 24 / 20 / 16 segments for
    large / medium / small stars.  Coordinates are rest-space metres (+X = .L, front = -Y)."""

    from . import jewels_v6 as jv
    from common import toon
    from common.rig import Ctx

    import numpy as np

    # V7 head-star fit (jewelB).  Rest-space metres (+X = .L, front = -Y); the head bone pose
    # (uniform x1.161) brings the group onto the head.  Fit against design/references/parts/
    # headdress_star.png by projected-silhouette IoU (asymmetric main only, subs = v1-safe size):
    # 0.5271 -> 0.810.  ``HAIRPIN_CENTER.y`` is the 'home depth': the whole set is translated along
    # +Y until the clip backs onto the V7 hair surface (dense gap 0.5-1.5 mm); x/z stay at the
    # alignment-fit values, so the front projection, local IoU and global centre are unchanged.
    HAIRPIN_CENTER = np.array([0.10182, -0.06520, 1.62126], dtype=float)
    HAIRPIN_NORMAL = (0.38, -0.90, -0.10)
    HAIRPIN_RADIUS = 0.03779
    HAIRPIN_ASPECT = 1.24972
    HAIRPIN_POWER = 2.704
    HAIRPIN_ROLL = -0.07931
    # Main head star only: radial harmonic warp r(phi) *= 1 + sum_k (c_k cos k phi + d_k sin k phi),
    # k = 2,3,4 (order c2,d2,c3,d3,c4,d4).  It reproduces the hand-drawn arm-length asymmetry of
    # headdress_star.png (longer down/left arms, shorter up/right arms) while keeping the star
    # simply connected; rim & crystal are warped together, UVs untouched, so facets, double bevel,
    # claws, beads and crystal core keep the shared jewels_v6 craft.  Range s in [0.76, 1.20].  Claws stay safe for aspect <= 1.40 / power >= 1.8.
    HAIRPIN_HARMONICS = (0.02267, -0.11168, -0.01312, 0.06445, 0.06130, -0.03331)

    # Secondary stars in the rolled local frame of the main star:
    # (U, V, N, radius, aspect, power, roll).  The left one hangs at the lower-left edge and is
    # pinned by the slim gold mount bar that shows in the design gap; the right one sits behind
    # the lower-right arm with only its lower tips peeking out, as drawn.
    SUB_LEFT = (-0.02752, -0.02179, -0.0039, 0.01691, 0.9881, 2.948, 0.15205)
    SUB_RIGHT = (0.01449, -0.02620, -0.00365, 0.01099, 1.3857, 2.677, 0.36173)

    # V7 compact spring clip (fr-local metres).  Every part is a closed shell separated by GAP;
    # the whole clip stays inside the main star silhouette from the front, side and q34 views.
    CLIP_LEAF_HW = 0.0026
    CLIP_BARREL_V = 0.00460
    CLIP_BARREL_N = -0.00400
    CLIP_BARREL_R = 0.00090
    CLIP_PIN_R = 0.00065
    CLIP_COIL_TUBE = 0.00026
    CLIP_COIL_PITCH = 0.00070

    GOLD_STOPS = [
        (0.00, "#6B3828"), (0.14, "#9E5C40"), (0.26, "#C8845A"), (0.38, "#E3AC7C"),
        (0.47, "#F5C998"), (0.55, "#FFE2B8"), (0.63, "#F3C291"), (0.76, "#CE9168"),
        (0.88, "#8C5039"), (1.00, "#F4C99B"),
    ]
    POLISH_STOPS = [
        (0.00, "#7A4330"), (0.12, "#B67653"), (0.26, "#E3AD82"), (0.38, "#FBD3A6"),
        (0.46, "#FFE8C6"), (0.52, "#FFFFFF"), (0.60, "#FFDDB4"), (0.74, "#D29870"),
        (0.86, "#9B5F45"), (1.00, "#FFE8C0"),
    ]
    DEEP_STOPS = [
        (0.00, "#3A1D15"), (0.22, "#6A3A27"), (0.44, "#9E6042"), (0.58, "#D39464"),
        (0.78, "#7A4632"), (1.00, "#B87C58"),
    ]

    def _pack_star_texture() -> int:
        """Make sure the 2K crystal texture is really embedded, not only referenced."""
        mat = toon.bl.find(toon.bpy.data.materials, "GEMINI_STAR_CRYSTAL")
        if mat is None or mat.node_tree is None:
            raise RuntimeError("star crystal material was not created")
        packed = 0
        for node in mat.node_tree.nodes:
            img = getattr(node, "image", None)
            if img is None:
                continue
            if img.packed_file is None:
                img.pack()
            if img.packed_file is None or int(img.packed_file.size) <= 0:
                raise RuntimeError(f"star iris texture failed to pack: {img.name}")
            packed += 1
        if packed == 0:
            raise RuntimeError("star crystal material has no image texture node")
        return packed


    def _materials():
        gold = toon.gold("GEMINI_ACCESSORY_GOLD", stops=GOLD_STOPS, rim=0.78)
        polish = toon.gold("GEMINI_JEWEL_GOLD_POLISH", stops=POLISH_STOPS, rim=0.86)
        deep = toon.gold("GEMINI_JEWEL_GOLD_DEEP", stops=DEEP_STOPS, rim=0.45)
        tex = jv.ensure_iris_texture()
        crystal = toon.toon(
            "GEMINI_STAR_CRYSTAL", base="#A98EFF", shade="#3E2CAE", spec=0.10, spec_col="#FFFFFF",
            spec_size=0.82, cast=0.24, glow=0.012, rim=0.15, image=str(tex), mult=(0.68, 0.56, 0.92),
        )
        _ = _pack_star_texture()
        crystal_back = toon.toon(
            "GEMINI_STAR_CRYSTAL_BACK", base="#6C58C8", shade="#33236F", spec=0.20,
            spec_col="#D8CCFF", spec_size=0.76, cast=0.30, glow=0.06, rim=0.32,
        )
        pearl = toon.toon(
            "GEMINI_JEWEL_PEARL", base="#FFE2F4", shade="#CF82C2", spec=0.46, spec_col="#FFFFFF",
            spec_size=0.70, cast=0.48, glow=0.08, rim=0.68,
        )
        return gold, polish, deep, crystal, crystal_back, pearl


    def _emit_star(ctx, name, geo, bone, gold_only, gold, polish, deep, crystal, crystal_back):
        rv, rf, rmi, ruv = geo["rim"]
        rim = ctx.mesh(name=name, v=rv, fs=rf, mats=[gold, polish, deep], weights=bone, uv=ruv,
                       mat_idx=rmi, outline=0.0, fine=0, normals="auto")
        cv, cf, cmi, cuv = geo["core"]
        if gold_only:
            core = ctx.mesh(name=name + "_solid", v=cv, fs=cf, mats=[gold, polish, deep], weights=bone,
                            uv=cuv, mat_idx=cmi, outline=0.0, fine=0, normals="auto", smooth=False)
        else:
            core = ctx.mesh(name=name + "_gem", v=cv, fs=cf, mats=[crystal, crystal_back], weights=bone,
                            uv=cuv, mat_idx=cmi, outline=0.0, fine=0, normals="auto", smooth=False)
        return rim, core


    def star(ctx, name, center, radius, bone, normal=(0, -1, 0), gold_only=False, aspect=1.0,
             power=jv.DEFAULT_POWER, roll=0.0):
        """Emit one oriented four-point star and return the ``(rim, core)`` object pair.

        ``radius`` is the horizontal half-extent.  ``aspect`` scales the vertical arms, ``roll``
        rotates the star counter-clockwise in its own plane and ``normal`` orients the plane.
        The V5 positional / keyword signature is unchanged; the new keywords are optional."""
        if radius <= 0.0:
            raise ValueError("star radius must be positive")
        gold, polish, deep, crystal, crystal_back, _pearl = _materials()
        geo = jv.build_star(center, radius, normal=normal, aspect=aspect, power=power, roll=roll,
                            gold_only=gold_only)
        return _emit_star(ctx, name, geo, bone, gold_only, gold, polish, deep, crystal, crystal_back)


    def _earrings(ctx: Ctx, mats) -> None:
        gold, polish, deep, _crystal, _back, pearl = mats
        golds = [gold, polish, deep]
        for side, label in ((1.0, "L"), (-1.0, "R")):
            chain = jv.earring_chain(side)
            _ = ctx.mesh(name=f"gh_earring_{label}_chain", v=chain[0], fs=chain[1], mats=golds,
                         weights="head", uv=chain[3], mat_idx=chain[2], outline=0.0, fine=0, normals="auto")
            pv, pf, puv = jv.earring_pearl(side)
            _ = ctx.mesh(name=f"gh_earring_{label}_pearl", v=pv, fs=pf, mats=pearl, weights="head",
                         uv=puv, outline=0.0, fine=0, normals="auto")
            lay = jv.earring_layout(side)
            _ = star(ctx, f"gh_earring_{label}_star", lay["star_center"], lay["star_radius"], "head",
                     normal=lay["star_normal"], gold_only=False, aspect=lay["star_aspect"],
                     power=lay["star_power"], roll=lay["star_roll"])


    def _part(v, f, mat):
        """Wrap a raw (verts, faces) primitive as a material-tagged part record."""
        verts = np.asarray(v, dtype=float)
        faces = [tuple(int(i) for i in face) for face in f]
        return verts, faces, np.full(len(faces), int(mat), dtype=np.int32), np.zeros((len(verts), 2), dtype=float)


    def _pin_tube(points, radius, sides=8):
        """Round gold bar through fr-local points (closed by ``tube_path`` caps)."""
        verts, faces = jv.tube_path(points, radius, sides=sides, caps=True)[:2]
        return _part(verts, faces, jv.POLISH)


    def _hairpin_clip_parts(fr: jv.PinFrame):
        """V7 compact two-leaf spring clip: 5.5 x 19.0 x 4.5 mm, hidden behind the main star.

        It replaces the long V6 barrette for the head star only: same real parts (two spring
        leaves, hinge barrel, coil spring, release lever + knob, three gripping teeth, two
        rivets, two sub-star mount pins) but slimmed down and tucked directly behind the star.
        All parts are separate closed shells with positive GAP and no mutual contact."""
        patch = jv.GAP
        parts = []
        # two spring leaves (thin parallelogram plates with bevelled rims)
        parts.append(jv.rounded_plate(fr, -0.0015, -0.0030, CLIP_LEAF_HW, 0.0058, 0.0018,
                                      -0.00180, -0.00300, bevel=0.00022))
        parts.append(jv.rounded_plate(fr, -0.0015, -0.0031, 0.0024, 0.0058, 0.0016,
                                      -0.00440, -0.00560, bevel=0.00022))
        # hinge barrel above the leaf tops
        v_bar, n_bar, r_bar = CLIP_BARREL_V, CLIP_BARREL_N, CLIP_BARREL_R
        barrel = [fr.pt(-0.0040, v_bar, n_bar), fr.pt(0.0010, v_bar, n_bar)]
        parts.append(_pin_tube(barrel, r_bar, sides=14))
        # release lever (left of the coil) with a round knob
        tab_v0 = v_bar + r_bar + patch + 0.00150
        parts.append(jv.rounded_plate(fr, -0.0026, tab_v0, 0.0012, 0.0015, 0.0009,
                                      -0.00420, -0.00340, bevel=0.00018))
        knob_v = tab_v0 + 0.00150 + patch + 0.00075
        parts.append(jv._sphere_part(fr.pt(-0.0026, knob_v, -0.00380),
                                     (0.00080, 0.00080, 0.00075), (fr.ux, fr.vx, fr.n),
                                     nseg=10, nring=5, mat=jv.POLISH))
        # spring coil wound round the barrel (clear of the leaf top by > 0.3 mm)
        coil_r = r_bar + CLIP_COIL_TUBE + patch
        cv, cf = jv.helix_tube(fr.pt(0.0006, v_bar, n_bar), fr.ux, coil_r, CLIP_COIL_TUBE,
                               turns=2.2, pitch=CLIP_COIL_PITCH, steps=40, sides=6)
        parts.append(_part(cv, cf, jv.POLISH))
        # three gripping teeth floating GAP in front of the bottom leaf
        for vv in (-0.0065, -0.0040, -0.0015):
            parts.append(jv._sphere_part(fr.pt(-0.0015, vv, -0.00440 + patch + 0.00055),
                                         (0.0016, 0.00075, 0.00055), (fr.ux, fr.vx, fr.n),
                                         nseg=8, nring=4, mat=jv.POLISH))
        # two rivet buttons on the back of the top leaf
        for vv in (0.0010, -0.0078):
            parts.append(jv._sphere_part(fr.pt(-0.0015, vv, -0.00300 - patch - 0.00045),
                                         (0.00045, 0.00045, 0.00045), (fr.ux, fr.vx, fr.n),
                                         nseg=8, nring=4, mat=jv.POLISH))
        # slim mount pins to the two secondary stars, routed behind the main star back planes
        rp = CLIP_PIN_R
        sub_l = SUB_LEFT
        sub_r = SUB_RIGHT
        t_l = max(0.0022, 0.14 * sub_l[3])
        t_r = max(0.0022, 0.14 * sub_r[3])
        n_end_l = sub_l[2] - 0.270 * t_l - patch - rp
        n_end_r = sub_r[2] - 0.270 * t_r - patch - rp
        # the first two points stay flush with the leaf-back clearance plane while still over
        # the leaf footprint; the bar only rises towards the star back plane after leaving it
        leaf_clear = -0.00560 - patch - rp
        parts.append(_pin_tube([fr.pt(-0.0020, -0.0075, leaf_clear),
                                fr.pt(-0.0026, -0.0105, leaf_clear),
                                fr.pt(-0.0100, -0.0148, n_end_l - 0.00010),
                                fr.pt(-0.0200, -0.0168, n_end_l),
                                fr.pt(sub_l[0], sub_l[1], n_end_l)], rp))
        parts.append(_pin_tube([fr.pt(0.0002, -0.0062, leaf_clear),
                                fr.pt(0.0008, -0.0092, leaf_clear),
                                fr.pt(0.0030, -0.0115, n_end_r - 0.00040),
                                fr.pt(0.0065, -0.0150, n_end_r),
                                fr.pt(0.0105, -0.0200, n_end_r),
                                fr.pt(sub_r[0], sub_r[1], n_end_r)], rp))
        return parts


    def _hairpin_clip(fr: jv.PinFrame):
        """Merged V7 compact clip mesh record."""
        return jv.merge_parts(_hairpin_clip_parts(fr))


    def _warp_head_star(geo, center, radius, normal, roll, harmonics):
        """In-plane radial harmonic warp of one star's rim + core vertices (head star only)."""
        u, v, n = jv.frame(normal)
        cs, sn = float(np.cos(roll)), float(np.sin(roll))
        ux = u * cs - v * sn
        vx = u * sn + v * cs
        c2, d2, c3, d3, c4, d4 = harmonics
        c0 = np.asarray(center, dtype=float)
        for key in ("rim", "core"):
            vs, fs, mi, uv = geo[key]
            d = np.asarray(vs, dtype=float) - c0
            a = (d @ ux) / radius
            b = (d @ vx) / radius
            phi = np.arctan2(b, a)
            s = (1.0 + c2 * np.cos(2.0 * phi) + d2 * np.sin(2.0 * phi) + c3 * np.cos(3.0 * phi)
                 + d3 * np.sin(3.0 * phi) + c4 * np.cos(4.0 * phi) + d4 * np.sin(4.0 * phi))
            dn = d @ n
            vs2 = c0 + radius * ((a * s)[:, None] * ux + (b * s)[:, None] * vx) + dn[:, None] * n
            geo[key] = (vs2, fs, mi, uv)
        return geo


    def _head_star(ctx, name, gold, polish, deep, crystal, crystal_back):
        """Main head hairpin star: shared build_star craft + head-only harmonic warp."""
        geo = jv.build_star(HAIRPIN_CENTER, HAIRPIN_RADIUS, normal=HAIRPIN_NORMAL, aspect=HAIRPIN_ASPECT,
                            power=HAIRPIN_POWER, roll=HAIRPIN_ROLL, gold_only=False)
        geo = _warp_head_star(geo, HAIRPIN_CENTER, HAIRPIN_RADIUS, HAIRPIN_NORMAL, HAIRPIN_ROLL,
                              HAIRPIN_HARMONICS)
        return _emit_star(ctx, name, geo, "head", False, gold, polish, deep, crystal, crystal_back)

    def build(ctx: Ctx) -> None:
        mats = _materials()
        gold, polish, deep, _crystal, _back, _pearl = mats
        center = HAIRPIN_CENTER.copy()
        _ = _head_star(ctx, "gh_star_hairpin", gold, polish, deep, _crystal, _back)
        fr = jv.PinFrame.make(center, HAIRPIN_NORMAL, HAIRPIN_ROLL)
        for name, sub in (("gh_star_hairpin_small", SUB_LEFT), ("gh_star_hairpin_small_r", SUB_RIGHT)):
            u, v, n, sr, sasp, spow, sroll = sub
            _ = star(ctx, name, fr.pt(u, v, n), sr, "head", normal=HAIRPIN_NORMAL,
                     gold_only=False, aspect=sasp, power=spow, roll=sroll)
        clip = _hairpin_clip(fr)
        _ = ctx.mesh(name="gh_hairpin_clip", v=clip[0], fs=clip[1], mats=[gold, polish, deep],
                     weights="head", uv=clip[3], mat_idx=clip[2], outline=0.0, fine=0, normals="auto")
        _earrings(ctx, mats)
