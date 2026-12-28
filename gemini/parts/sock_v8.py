from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """V8 / task sock36: layered slouch socks and refitted upper-edge ankle jewelry.

    fit(ctx, objects) is appended after all V8 deformation and before ctx.finish().
    It is also safe on the frozen R35 file with ctx=None: only the rest coordinates
    of gem_legwarmer_L/R and the paired gem_ankle_* ornaments are changed in
    memory.  The existing sock mesh topology (63 x 192), vertex order, vertex
    groups, UV layer, material slots, custom attributes (rest/rn), modifiers and
    all other objects are kept intact, so ctx.mesh_w skin bindings stay valid.
    No object is added/removed/hidden and no file is written here.
    """

    import math
    import numpy as np

    _TAU = 2.0 * math.pi
    _COLS = 192
    _ROW_TOTAL = 63

    # R35 locked skin (shoulders34 keeps sk_leg z <= .425 unchanged): ankle/leg
    # centreline and radial envelope measured from gem_foot_skin + sk_leg.
    _ZT = np.array([
        .1170, .1246, .1322, .1399, .1475, .1551, .1628, .1704, .1780, .1856,
        .1933, .2009, .2085, .2161, .2238, .2314, .2390, .2466, .2543, .2695,
        .2848, .3000, .3151, .3302, .3453, .3605, .3756, .3907, .4058, .4209])
    _CX = np.array([
        .0471, .0468, .0465, .0463, .0460, .0458, .0455, .0453, .0452, .0452,
        .0451, .0450, .0449, .0448, .0448, .0447, .0446, .0446, .0446, .0446,
        .0446, .0446, .0447, .0448, .0451, .0457, .0465, .0476, .0492, .0511])
    _CY = np.array([
        .0235, .0261, .0282, .0303, .0324, .0345, .0365, .0385, .0392, .0399,
        .0405, .0412, .0418, .0425, .0431, .0438, .0444, .0445, .0445, .0445,
        .0445, .0445, .0442, .0435, .0426, .0408, .0382, .0352, .0319, .0288])
    _ER = np.array([
        .0293, .0290, .0287, .02835, .0280, .02765, .0273, .0270, .02735, .02765,
        .0280, .0283, .02865, .0290, .0293, .02965, .02995, .03005, .0301, .0301,
        .0302, .0303, .0319, .0330, .0337, .0340, .0341, .0342, .0344, .0346])

    # Body ease above the bare skin envelope (metres).  A tuck under the ribbed
    # cuff, then descending slouch bellies and a broad lower flare that widens
    # toward the shoe mouth; the hem itself tucks back in to clear the buckles,
    # strap and upper exactly like the R35 hem did.
    _EZ = np.array([.1035, .1120, .1220, .1300, .1420, .1520, .1650, .1800, .2000,
                    .2180, .2350, .2520, .2700, .2900, .3100, .3300, .3420, .3490, .3500])
    _EE = np.array([.0172, .0175, .0215, .0240, .0236, .0228, .0210, .0194, .0172,
                    .0156, .0144, .0134, .0125, .0116, .0110, .0101, .0103, .0109, .0112])

    _Z_CUFF0 = .3500
    _Z_BODY_TOP = .3488
    _Z_LIN_END = .3665

    _OUT_L = np.array([.66, -.751, 0.0])
    _OUT_L = _OUT_L / np.linalg.norm(_OUT_L)


    def _ss(e0, e1, x):
        t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)


    def _wrap(a):
        return np.arctan2(np.sin(a), np.cos(a))


    def _centre(z):
        z = np.asarray(z, dtype=float)
        cx = np.interp(z, _ZT, _CX)
        cy = np.interp(z, _ZT, _CY)
        lo = z < _ZT[0]
        cx = np.where(lo, _CX[0] - .0395 * (z - _ZT[0]), cx)
        cy = np.where(lo, _CY[0] + .3421 * (z - _ZT[0]), cy)
        return cx, cy


    def _skinE(z):
        return np.interp(z, _ZT, _ER)


    def _z_hem(alpha, sd):
        # Gentle unequal-height arc fitted to the R35 clearances: raised over the
        # instep (+6.6 mm vs the inner side), ~.1095 over the heel, min .10485.
        return (.10827 + .00115 * np.cos(alpha) - .00100 * np.sin(alpha) - .00222 * np.cos(2.0 * alpha)
                + .00155 * np.sin(4.0 * alpha + .70) + .00100 * np.cos(3.0 * alpha - 1.35)
                + .00075 * np.sin(5.0 * alpha + 1.60)
                + .00330 * np.exp(-(_wrap(alpha + .55) / .42) ** 2))


    def _z_top(alpha, sd):
        return .4010 + .0030 * np.cos(alpha - 1.95 + sd * .12) + .0012 * np.cos(2.0 * alpha + .55 - sd * .10)


    def _cuff_ease(alpha, z, sd):
        e = .0118 + (.0095 - .0118) * _ss(_Z_CUFF0, .405, z)
        return e + .00035 * np.cos(alpha - .50) + .00025 * np.cos(2.0 * alpha + 1.0 + sd * .30)


    def _body_ease(alpha, z, sd):
        e = np.interp(z, _EZ, _EE)
        # main slouch bellies: crest tilted around the calf (higher outer/back) and
        # localised on that side, so the silhouette is asymmetric, not stacked rings
        lobes = (
            # z0,    amp,   tilt,  crest_phase, az_phase, pw,   w_up,  w_dn
            (.3130, .0064, .0160, .30, .22, 1.05, .0150, .0250),   # A upper roll under cuff
            (.2470, .0128, .0170, .55, .43, 1.35, .0190, .0300),   # B outer-back belly
            (.1720, .0142, .0140, .18, .17, 1.20, .0210, .0320),   # C big lower drape
            (.1280, .0058, .0060, .10, .24, .90, .0100, .0160),    # D hem-side swell
        )
        for z0, amp, tilt, ph_c, ph_a, pw, wu, wd in lobes:
            crest = z0 + tilt * np.cos(alpha - ph_c - sd * .10)
            dz = z - crest
            sig = np.where(dz < 0.0, wu, wd)
            prof = .80 * np.exp(-(dz / sig) ** 2) + .20 * np.exp(-(dz / (.56 * sig)) ** 2)
            w = (.5 + .5 * np.cos(alpha - ph_a - sd * .08)) ** pw
            e = e + amp * w * prof
        # Front-panel diagonal swags: three broad folds with opposite tilts so their
        # crests cross like a loose twist, plus one narrow crossing ridge.  These
        # bring back the strong shaded folds on the camera-facing front of the sock.
        front_lobes = (
            # z0,    amp,   tilt,  crest_phase, az_phase, pw,   w_up,  w_dn
            (.2900, .0084, .0220, -.25, -1.25, 1.60, .0125, .0180),   # F1 upper swag
            (.2350, .0112, .0240, -2.30, -1.55, 1.45, .0135, .0200),  # F2 mid swag (opposite tilt)
            (.1580, .0118, .0220, -.55, -1.20, 1.35, .0140, .0220),   # F3 lower swag
            (.1900, .0052, .0260, -1.30, -1.50, 2.00, .0060, .0085),  # F5 narrow crossing ridge
            (.2650, .0048, .0180, -1.35, -1.45, 1.80, .0080, .0115),  # F6 narrow counter-swag
        )
        for z0, amp, tilt, ph_c, ph_a, pw, wu, wd in front_lobes:
            crest = z0 + tilt * np.cos(alpha - ph_c - sd * .10)
            dz = z - crest
            sig = np.where(dz < 0.0, wu, wd)
            prof = .80 * np.exp(-(dz / sig) ** 2) + .20 * np.exp(-(dz / (.56 * sig)) ** 2)
            w = (.5 + .5 * np.cos(alpha - ph_a - sd * .08)) ** pw
            e = e + amp * w * prof
        # tucked shadows below each hanging belly (layered overhang)
        creases = (
            (.2810, -.0038, .0150, .30, .22, 1.00, .0100),
            (.2070, -.0050, .0160, .55, .43, 1.35, .0110),
            (.1470, -.0044, .0130, .18, .17, 1.15, .0110),
            (.2620, -.0076, .0240, -.25, -1.25, 1.60, .0072),
            (.2040, -.0082, .0240, -2.30, -1.55, 1.45, .0076),
            (.1320, -.0062, .0200, -.55, -1.20, 1.35, .0070),
            (.1860, -.0055, .0220, -1.30, -1.40, 1.70, .0066),
        )
        for z0, amp, tilt, ph_c, ph_a, pw, wd in creases:
            crest = z0 + tilt * np.cos(alpha - ph_c - sd * .10)
            dz = z - crest
            w = (.5 + .5 * np.cos(alpha - ph_a - sd * .08)) ** pw
            e = e + amp * w * np.exp(-(dz / wd) ** 2)
        # softer secondary folds on the front/inner quarter
        minor = (
            (.2920, .0028, .0100, 2.90, -2.10, 2.00, .0120, .0180),
            (.2220, .0034, .0100, 2.60, -2.35, 2.10, .0120, .0160),
            (.1560, .0028, .0080, 2.70, -2.20, 2.00, .0110, .0160),
        )
        for z0, amp, tilt, ph_c, ph_a, pw, wu, wd in minor:
            crest = z0 + tilt * np.cos(alpha - ph_c + sd * .12)
            dz = z - crest
            sig = np.where(dz < 0.0, wu, wd)
            w = (.5 + .5 * np.cos(alpha - ph_a - sd * .06)) ** pw
            e = e + amp * w * np.exp(-(dz / sig) ** 2)
        # periodic cloth waviness
        e = e + .00055 * np.cos(3.0 * alpha + sd * .8 + 7.0 * (z - .2)) + .00035 * np.cos(5.0 * alpha - sd * .4 - 11.0 * z)
        # heel relief: pull the lower flare forward over the heel-bow zone
        relief = .0056 * np.exp(-(_wrap(alpha - (math.pi / 2.0) - sd * .10) / .40) ** 2) * _ss(.205, .112, z)
        e = e - relief
        return np.maximum(e, .0088)


    def _ring(alpha, z, rho, cx, cy, sd):
        x = sd * (cx + rho * np.cos(alpha))
        y = cy + rho * np.sin(alpha)
        return np.column_stack((x, y, np.broadcast_to(z, x.shape)))


    def _build_side(side, sd):
        """New rest positions for the existing 63 x 192 sock vertex grid.

        Row roles are identical to R35: 0 hem return, 1..44 sock body, 45..55 ribbed
        cuff outer wall, 56 rolled lip, 57..62 inner lining.  UV, material rows and
        vertex weights therefore remain untouched.
        """
        alpha = (math.pi / 2.0) + np.arange(_COLS, dtype=float) * (_TAU / _COLS)
        zh = _z_hem(alpha, sd)
        zt = _z_top(alpha, sd)
        pts = []
        # row 0: hem inner return
        z0 = zh + .0022
        cx, cy = _centre(z0)
        rho_h = _skinE(zh) + _body_ease(alpha, zh, sd)
        pts.append(_ring(alpha, z0, rho_h - .0022, cx, cy, sd))
        # rows 1..44: body, hem outer edge -> body top
        for r in range(1, 45):
            s = (r - 1) / 43.0
            z = zh + (_Z_BODY_TOP - zh) * s
            cx, cy = _centre(z)
            rho = _skinE(z) + _body_ease(alpha, z, sd)
            pts.append(_ring(alpha, z, rho, cx, cy, sd))
        # rows 45..55: cuff outer wall
        for r in range(45, 56):
            t = (r - 45) / 10.0
            z = _Z_CUFF0 + (zt - _Z_CUFF0) * t
            cx, cy = _centre(z)
            rho = _skinE(z) + _cuff_ease(alpha, z, sd)
            pts.append(_ring(alpha, z, rho, cx, cy, sd))
        # row 56: rolled lip (outer top -> inner top)
        cx, cy = _centre(zt)
        rho_out = _skinE(zt) + _cuff_ease(alpha, zt, sd)
        rho_in = _skinE(zt) + .0046
        frac = .42
        pts.append(_ring(alpha, zt + .00050, rho_out + (rho_in - rho_out) * frac, cx, cy, sd))
        # row 57: inner top edge (first lining row)
        z_in0 = zt - .00045
        cx, cy = _centre(z_in0)
        rho = _skinE(z_in0) + .0046
        pts.append(_ring(alpha, z_in0, rho, cx, cy, sd))
        # rows 58..62: lining descending inside the cuff
        for frac in (.2, .4, .6, .8, 1.0):
            z = z_in0 + (_Z_LIN_END - z_in0) * frac
            cx, cy = _centre(z)
            rho = _skinE(z) + .0046 + .00045 * frac
            pts.append(_ring(alpha, z, rho, cx, cy, sd))
        V = np.asarray(pts).reshape(-1, 3)
        if V.shape[0] != _ROW_TOTAL * _COLS:
            raise RuntimeError("sock_v8 internal row count mismatch")
        return V, alpha


    def _morph_sock(obj, side, sd):
        me = obj.data
        nv = len(me.vertices)
        if nv % _COLS != 0 or nv // _COLS != _ROW_TOTAL:
            raise RuntimeError(
                "sock_v8 expects the R35 sock grid (%d rows x %d cols); got %d vertices on %s" % (
                    _ROW_TOTAL, _COLS, nv, obj.name))
        V, alpha = _build_side(side, sd)
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.update()
        # keep the painted sock material's 'rest' attribute synced to new cloth rest
        # geometry and refresh the cached rest normal; attribute count/names unchanged
        a = me.attributes.get("rest")
        if a is not None:
            a.data.foreach_set("vector", V.astype(np.float32).ravel())
        an = me.attributes.get("rn")
        if an is not None:
            rn = np.empty(nv * 3, dtype=np.float32)
            me.vertices.foreach_get("normal", rn)
            an.data.foreach_set("vector", rn)
        me.update()
        # outer wall rows for ornament fitting: hem outer (row 1) .. cuff top (row 55)
        return V[1 * _COLS:56 * _COLS], alpha


    def _refit_ankle(objs, side, sd, outer, alpha):
        out = _OUT_L.copy()
        if sd < 0:
            out[0] = -out[0]
        a_or = math.atan2(out[1], sd * out[0])
        proj_sock = outer[:, 0] * out[0] + outer[:, 1] * out[1]
        a_pts = (math.pi / 2.0) + (np.arange(outer.shape[0]) % _COLS) * (_TAU / _COLS)
        keep = np.abs(_wrap(a_pts - a_or)) <= .47
        proj_sock = proj_sock[keep]
        z_sock = outer[keep, 2]

        def env(zlo, zhi):
            m = (z_sock >= zlo - .0015) & (z_sock <= zhi + .0015)
            return float(np.max(proj_sock[m]))

        names = [f"gem_ankle_{side}", f"gem_ankle_{side}_gem",
                 f"gem_ankle_{side}_pendant", f"gem_ankle_{side}_pendant_gem"] + \
                [f"gem_ankle_{side}_chain_{i}" for i in range(4)]
        vv = {}
        for nm in names:
            o = objs.get(nm)
            if o is None:
                continue
            me = o.data
            co = np.empty(len(me.vertices) * 3, dtype=np.float32)
            me.vertices.foreach_get('co', co)
            vv[nm] = co.reshape(-1, 3).astype(float)
        gap = .00075

        def shift_group(members, target_gap=gap):
            zlo = min(float(vv[n][:, 2].min()) for n in members)
            zhi = max(float(vv[n][:, 2].max()) for n in members)
            e = env(zlo, zhi)
            pmin = min(float(np.min(v[:, 0] * out[0] + v[:, 1] * out[1])) for v in (vv[n] for n in members))
            delta = e + target_gap - pmin
            for n in members:
                vv[n][:, 0] += out[0] * delta
                vv[n][:, 1] += out[1] * delta
            return delta, zlo, zhi, e

        star_members = [n for n in (f"gem_ankle_{side}", f"gem_ankle_{side}_gem") if n in vv]
        pend_members = [n for n in (f"gem_ankle_{side}_pendant", f"gem_ankle_{side}_pendant_gem") if n in vv]
        if star_members:
            shift_group(star_members)
        # all four links move as one rigid group: original interlock is preserved,
        # and the innermost vertex of the whole chain clears the local sock envelope
        chain_members = [n for n in (f"gem_ankle_{side}_chain_{i}" for i in range(4)) if n in vv]
        if chain_members:
            shift_group(chain_members)
        if pend_members:
            shift_group(pend_members)
        for nm in names:
            if nm in vv:
                me = objs[nm].data
                me.vertices.foreach_set("co", vv[nm].astype(np.float32).ravel())
                me.update()


    def fit(ctx, objects):
        """Refit the two slouch socks and their paired ankle-chain ornaments.

        ctx is accepted for build-pipeline compatibility (may be None); objects is
        an iterable of Blender objects (or names) already in the scene.  Topology,
        UVs, materials, weights, modifiers and attributes are preserved.
        """
        objs = {}
        for o in objects:
            if o is not None and hasattr(o, "name"):
                objs[o.name] = o
        for side, sd in (("L", 1.0), ("R", -1.0)):
            s = objs.get("gem_legwarmer_" + side)
            if s is None:
                continue
            outer, alpha = _morph_sock(s, side, sd)
            _refit_ankle(objs, side, sd, outer, alpha)
        return None
