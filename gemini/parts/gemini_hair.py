from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini • V6. Rest-space guides; hairlock owns the loft, UVs and attributes.

    Guide rows are (lateral distance, depth, height, half-width) in millimetres.
    The two silhouettes are designed independently. +X is .L (screen right).
    """

    import math

    from common import hairlock, hairlook

    import numpy as np
    from scipy.interpolate import PchipInterpolator


    def _length_dye(mat, warmth, *, deep, tip, from_t, to_t, reach, rise, top, strength=0.88):
        """Pigment a lock by strand position while keeping the painted ramp alive.

        ha.x is the lock's share of the whole groom (root..tip), ha.y a stable seed per
        lock and ha.z the arc length still left to the tip (clamped to 30 cm).

        * deep: a *multiplier* colour pair (lit, shade).  The original painted ramp is
          multiplied by it, so blue-violet depth grows without flattening the strokes,
          wedges and glints that live underneath.
        * tip: a pastel bias mixed in only when the lock is both far along (rise..top)
          and within its final arc-length window (reach), so short fringe locks never
          turn pink from the middle down; long waves open the sakura zone only near
          their ends.  Both limits are staggered by the per-lock seed.
        """
        if mat.get("gemini_length_dye"):
            return mat
        net = hairlook.Net(mat.node_tree)
        inputs = mat.node_tree.nodes["TOON"].inputs
        length, seed, remaining = net.sep(net.attr("ha", "Vector"))
        violet = net.m("MINIMUM", net.m("MULTIPLY", net.step(length, from_t, to_t),
                                       net.m("ADD", 0.70, net.m("MULTIPLY", seed, 0.30))), 1.0)
        deep_f = net.m("MULTIPLY", violet, strength)
        rose = net.step(length, net.m("ADD", rise, net.m("MULTIPLY", seed, 0.055)),
                        net.m("ADD", top, net.m("MULTIPLY", net.m("SUBTRACT", seed, 0.5), 0.045)))
        rose = net.m("MULTIPLY", rose, net.step(remaining, net.m("ADD", reach, net.m("MULTIPLY", seed, 0.022)), 0.020))
        rose = net.m("MINIMUM", net.m("MULTIPLY", rose, net.m("MULTIPLY", warmth,
                      net.m("ADD", 0.68, net.m("MULTIPLY", seed, 0.24)))), 1.0)
        for channel, m_deep, c_tip in (("Base", deep[0], tip[0]), ("Shade", deep[1], tip[1])):
            socket = inputs[channel]
            original = hairlook.Val(net, socket.links[0].from_socket)
            deepened = net.mix(deep_f, original, net.mix(1.0, original, m_deep, "MULTIPLY"))
            net.put(socket, net.mix(rose, deepened, net.mix(0.74, original, c_tip)))
        tint = net.m("MINIMUM", net.m("ADD", rose, net.m("MULTIPLY", deep_f, 0.16)), 1.0)
        net.put(inputs["SpecColor"], net.mix(tint, "#CDEAFF", "#F0D4F0"))
        net.put(inputs["SpecShade"], net.mix(tint, "#A7BDFA", "#D8A6E4"))
        mat["gemini_length_dye"] = True
        return mat


    def _materials():
        # Blue-violet roots through periwinkle lights to cool lilac glints.  The depth
        # and the sakura tips are applied by _length_dye as multiplier / pastel bias,
        # so the painted ramp (stroke contrast, wedges, glints) stays underneath.
        # body: fringe, crown, buns, curls, ahoge.  Deep blue-violet throughout;
        # only the last ~2 cm of a lock carries a dusty lilac-sakura tint.
        body = _length_dye(hairlook.material("GEMINI_HAIR_BODY", cast=0.72, anisotropic=True), 0.50,
                           deep=("#727BDD", "#5159C2"), tip=("#D6A6E6", "#BD94DA"),
                           from_t=0.20, to_t=0.62, reach=0.024, rise=0.82, top=0.990, strength=0.72)
        # wave: the violet-into-sakura long waves
        wave = _length_dye(hairlook.material("GEMINI_HAIR_WAVE", cast=0.61, anisotropic=True), 1.035,
                           deep=("#6B76DF", "#4E56C2"), tip=("#EEB3FA", "#D997F1"),
                           from_t=0.20, to_t=0.64, reach=0.49, rise=0.48, top=0.85, strength=0.44)
        # petal: outer waves, glints and the face-frame locks
        petal = _length_dye(hairlook.material("GEMINI_HAIR_PETAL", cast=0.60, anisotropic=True), 1.09,
                            deep=("#736CE0", "#544EC2"), tip=("#F6ACF8", "#E49BEC"),
                            from_t=0.18, to_t=0.62, reach=0.53, rise=0.43, top=0.83, strength=0.41)
        for mat, spec, spec2 in ((body, 0.85, 0.62), (wave, 0.92, 0.85), (petal, 1.00, 0.95)):
            inputs = mat.node_tree.nodes["TOON"].inputs
            hairlook.bl.put(inputs["Spec"], spec)
            hairlook.bl.put(inputs["Spec2"], spec2)
        return body, wave, petal


    def _front(ps):
        # Keep the full projected width through a tight turn in the XZ plane.
        return np.zeros_like(ps) - (0.0, 1.0, 0.0)


    def _back(ps):
        # Face the outer layer towards the back, gradually turning the flanks.
        facing = np.zeros_like(ps)
        facing[:, 0] = 0.46 * np.tanh(ps[:, 0] / 0.125)
        facing[:, 1] = 1.0
        return hairlock.unit(facing)


    # Soft locks peel off over the same nape as the long sheets. A fork inherits
    # its parent chain instead of pinning a second root somewhere in mid-air.
    _FRONT_SWING = hairlock.Swing(stiff=0.095, damp=0.075, grav=0.60, wind=0.66, radius=0.014)
    _BACK_SWING = hairlock.Swing(stiff=0.065, damp=0.055, grav=0.51, wind=1.08, radius=0.018)
    _RELEASE = (1.365, 1.551)


    class _Groom:
        def __init__(self, ctx):
            self.builder = hairlock.Build(ctx)

        def _chain(self, name, p, nodes):
            # All roots stay inside the hair mass. Spend the moving links below
            # the head hold, not at the parting; reserve extra samples for turns.
            front = name.startswith("hair_s")
            path = hairlock.dense(p)
            root = np.flatnonzero(path[:, 2] < _RELEASE[1])[0]
            self.builder.chain(name, p, nodes, _FRONT_SWING if front else _BACK_SWING,
                               "hair_s" if front else "hair_b", t0=root / (len(path) - 1), dens=0.045)

        def _drape(self, lock, chain):
            """Keep the head release and redirect only part of this lock's chain share."""
            bag = self.builder.bags[lock.bag]
            _, m = lock.rows()
            z = np.r_[np.repeat(lock.line[:-1, 2], m), lock.line[-1, 2]]
            base = bag.size - len(z)
            # The head share was assigned by Style.rigid. Keep a little chest
            # and hip support as in the rest groom, never wipe another lock or
            # a mask. This also handles branches which have no head group at all.
            support = 0.24 if chain.startswith("hair_s") else 0.14
            tether = np.zeros(len(z))
            for bone, chunks in bag.weights.items():
                if not bone.startswith(chain + "."):
                    continue
                ids, share = chunks[-1]
                if ids[0] >= base:
                    tether[ids - base] += support * share
                    chunks[-1] = (ids, (1 - support) * share)
            upper = hairlock.ss(0.980, 1.265, z)
            for bone, share in (("chest", upper), ("hips", 1.0 - upper)):
                w = tether * share
                ids = np.flatnonzero(w > 0.0)
                if len(ids):
                    bag.weights.setdefault(bone, []).append((base + ids, w[ids]))

        def lock(self, bag, side, rows, *, sec="both", h=0.46, n=80, roll=0.0,
                 face=_front, tone=0.0, drape=None, nodes=0, span=None, arch=0.0,
                 wob=0.0, melt=None, under=0.20, line=1.0, hold=1.0):
            q = np.asarray(rows, float) / 1000.0
            p = q[:, :3].copy()
            p[:, 0] *= side
            if nodes:
                self._chain(drape, p, nodes)
            distance = hairlock.way(p)
            # Smooth both edges. A linear width ramp leaves a crease at each
            # widening, even if the centreline is perfectly continuous.
            width = PchipInterpolator(distance / distance[-1], q[:, 3])
            t = np.linspace(0.0, 1.0, n)
            widths = list(zip(t, width(t)))
            twist = side * roll if isinstance(roll, (float, int)) else [(u, side * a) for u, a in roll]
            style = hairlock.Style(
                facing=face, twist=twist, k=arch, bend=0.105, tone=tone, under=under,
                chains=drape, rigid=_RELEASE if drape else None, steady=bool(drape), span=span,
                wob=wob, melt=melt, line=line, hold=hold,
            )
            lock = self.builder.lock(bag, p, widths, h=h, sec=sec, n=n, style=style)
            if drape:
                self._drape(lock, drape)

        def emit(self, ctx):
            self.builder.renorm()
            body, violet, petal = _materials()
            for name, bag in self.builder.bags.items():
                mat = body
                if name in {"waves_back", "waves_side", "waves_silk"}:
                    mat = violet
                elif name in {"waves_outer", "waves_glints", "face_locks", "fringe_light"}:
                    mat = petal
                bag.flush(ctx, "gh_" + name, mat, 0.0)


    def _fan(g, side):
        """Crossed nape, two low S-shaped falls and a lifted, broken outer fan."""
        left = side > 0
        prefix = "hair_bL" if left else "hair_bR"
        rise = 1 if left else -1

        def strand(layer, branch, rows, roll, *, nodes=0, fine=False, tone=0.0, face=_front):
            start = 0.20 if nodes else (0.36 if rows[0][2] > 1300 else 0.52)
            g.lock("waves_" + layer, side, rows, roll=roll, face=face, h=0.54 if fine else 0.37,
                   sec="thin" if fine else "both", n=68 if fine else (130 if nodes else 98),
                   tone=tone, drape=prefix + str(branch), nodes=nodes, span=(start, 1.0))

        # Two separate planes through the nape. The short petal never closes
        # the V over the tie. Its partner takes a full second bend past the waist.
        strand("back", 0, [
            (-34,114,1642,3), (-42,128,1560,20), (-30,151+rise*10,1492,27),
            (5,189+rise*19,1414,33), (81,242+rise*15,1340,37), (143,294,1291,31),
            (160,331,1233,23), (137,360,1188,15), (106,366,1165+rise*13,8),
            (87,353,1140+rise*13,4), (92,339,1118+rise*13,0),
        ], [(0,0.04), (0.53,-0.31), (0.84,0.29), (1,0.47)], nodes=12, face=_back, tone=-0.08)
        strand("back", 1, [
            (12,123,1635,3), (15,121,1568,20), (17,137,1473,31), (50,166,1381,36),
            (113,213,1292,39), (170,263,1212,41), (165,314,1126,36), (129,362,1041,30),
            (148,397,964,26), (205,406,908+rise*27,20), (218,394,864+rise*27,12),
            (202,368,834+rise*27,6), (175,343,837+rise*27,0),
        ], [(0,0.09), (0.4,0.34), (0.74,-0.30), (1,0.35)], nodes=18, face=_back, tone=-0.055)
        # Near and far sheets breathe in opposite directions through the S.
        # The inner ends clear the train in depth, not by cutting the tips short.
        strand("side", 2, [
            (46,108,1634,3), (49,114,1560,23), (61,119,1454,34), (91,147,1372,39),
            (148,171,1280,48), (222,205,1205,47), (244,244,1132,40), (218,276,1051,34),
            (207,288,983,36), (251,285,901+rise*13,32), (305,275,844+rise*18,22),
            (306,292,795+rise*18,16), (272,320,773+rise*18,9), (238,339,791+rise*18,0),
        ], [(0,-0.12), (0.42,-0.32), (0.72,0.36), (1,-0.36)], nodes=19, tone=0.045)
        strand("side", 3, [
            (70,82,1636,3), (89,93,1553,18), (107,117,1465,28), (151,147,1376,37),
            (218,173,1296,40), (289,197,1240,36), (316,215,1176,32), (297,230,1110,34),
            (304,244,1040,38), (357,261,970+rise*18,31), (371,276,913+rise*17,22),
            (343,276,875+rise*17,12), (310,262,874+rise*17,6), (286,245,897+rise*17,0),
        ], [(0,0.07), (0.44,-0.39), (0.68,0.32), (1,-0.36)], nodes=18, tone=-0.04)
        strand("outer", 4, [
            (61,101,1635,3), (76,121,1557,20), (94,161,1451,32), (149,218,1341,43),
            (239,286,1264,45), (300,354,1180,42), (292,406,1098,37), (281,428,1038,35),
            (313,453,971,41), (390,456,894+rise*17,34), (403,443,826+rise*18,26),
            (366,412,775+rise*18,16), (325,374,776+rise*18,8), (308,349,798+rise*18,0),
        ], [(0,0.12), (0.34,0.32), (0.57,-0.24), (0.85,0.28), (1,0.53)],
               nodes=20, face=_back, tone=-0.095)

        # The upper break is high on the open-hand side and hooked low on the
        # gesture side. Its flyaways share the same bones as the lifted lock.
        if left:
            strand("outer", 5, [
                (80,66,1634,3), (92,81,1551,18), (115,116,1471,25), (148,149,1394,29),
                (203,187,1316,33), (280,215,1267,26), (351,221,1272,17), (405,216,1296,12),
                (450,211,1290,9), (468,217,1257,7), (453,234,1229,4), (427,249,1226,0),
            ], -0.15, nodes=14, tone=-0.13)
            strand("outer", 3, [
                (107,117,1465,3), (143,150,1369,19), (202,188,1250,28), (303,217,1180,32),
                (397,224,1150,22), (461,238,1154,14), (492,261,1185,8), (486,277,1218,3),
                (468,280,1229,0),
            ], -0.31, tone=-0.16)
            # Outer low arch: leave a teardrop of daylight inside its return.
            strand("outer", 3, [
                (218,173,1296,3), (269,195,1236,21), (340,233,1181,32), (447,279,1118,38),
                (489,310,1033,37), (469,341,960,31), (416,339,925,20), (376,318,946,12),
                (369,294,979,5), (386,277,1000,0),
            ], [(0,0.03), (0.61,0.42), (1,-0.23)], tone=-0.15)
            strand("side", 4, [
                (149,218,1341,4), (225,258,1257,27), (321,308,1198,34), (389,356,1135,31),
                (396,380,1071,23), (362,381,1035,14), (323,371,1032,7), (300,356,1050,0),
            ], 0.22, face=_back)
            strand("outer", 4, [
                (292,406,1098,4), (289,358,1011,21), (343,330,928,30), (410,336,867,27),
                (429,362,797,18), (397,386,751,12), (355,390,745,6), (332,379,762,0),
            ], -0.29, tone=-0.11)
        else:
            strand("outer", 5, [
                (77,68,1638,3), (93,86,1555,18), (105,116,1461,26), (157,163,1349,34),
                (235,196,1248,32), (304,211,1213,23), (365,215,1193,19), (402,228,1145,15),
                (387,240,1097,11), (350,252,1077,6), (323,265,1085,0),
            ], -0.21, nodes=14, tone=-0.10)
            strand("side", 4, [
                (149,218,1341,4), (212,264,1266,27), (281,331,1212,33), (359,397,1161,29),
                (415,438,1085,31), (408,446,1015,25), (368,425,969,15), (323,389,974,0),
            ], 0.35, face=_back, tone=-0.12)
            strand("outer", 3, [
                (107,117,1465,4), (159,161,1301,22), (223,208,1184,36), (316,258,1119,40),
                (408,305,1092,33), (469,332,1033,32), (462,341,964,28), (419,329,916,23),
                (412,314,876,14), (437,304,853,7), (459,294,875,0),
            ], [(0,0.10), (0.42,-0.25), (0.70,0.33), (1,0.42)], tone=-0.12)
            strand("outer", 3, [
                (218,173,1296,3), (252,207,1163,22), (257,238,1040,31), (304,246,947,34),
                (370,256,876,28), (449,270,844,21), (493,293,861,13), (510,309,901,6),
                (492,323,925,0),
            ], -0.16, tone=-0.15)
            strand("outer", 4, [
                (292,406,1098,4), (333,382,1000,22), (397,375,942,30), (425,389,874,21),
                (405,401,815,14), (371,412,804,6), (353,416,819,0),
            ], 0.31, face=_back, tone=-0.10)

        # A short open curl across the far ridge breaks the long edge seen in
        # profile. A lighter inner slip continues the fall past the shoulder.
        strand("side", 4, [
            (76,121,1557,3), (97,163,1442,20), (147,217,1348,31), (216,302,1305,34),
            (256,388,1252,31), (260,416,1192,24), (234,385,1147,17), (201,334,1149+rise*10,8),
            (176,299,1177+rise*10,0),
        ], -0.46, face=_back, tone=-0.14)
        strand("outer", 2, [
            (222,205,1205,2), (213,193,1126,17), (247,206,1042,21), (291,243,968,16),
            (291,272,914+rise*9,10), (270,291,884+rise*9,5), (237,302,893+rise*9,0),
        ], 0.31, tone=-0.11)
        # Turn the fold out into profile; broad faces that all point at the
        # back would read as parallel wires from the side.
        strand("side", 4, [
            (239,286,1264,3), (256,319,1199,19), (267,303,1128,33),
            (274,292,1058,38), (293,335,983,31), (324,390,919+rise*21,28),
            (341,398,870+rise*21,17), (340,372,842+rise*21,9),
            (328,337,849+rise*21,0),
        ], [(0,-0.20), (0.41,-0.80), (0.77,-0.65), (1,-0.16)], face=_back, tone=0.025)
        # A fine edge over the inside wave turns out of the large lock before
        # the second curl. Let it swing with branch 1, not the distant outer fan.
        strand("silk", 1, [
            (170,263,1212,1), (151,324,1147,6), (105,355,1091,6), (104,393,1029,5),
            (139,420,995+rise*18,3), (176,430,993+rise*18,0),
        ], 0.14, fine=True, tone=-0.11, face=_back)
        for i, (branch, rows) in enumerate(_SILKS[side]):
            strand("silk" if i < 3 else "glints", branch, rows, 0.09, fine=True, tone=-0.12)


    # (parent branch, guide); each fine ribbon leaves a point on its parent.
    _SILKS = {
        1: (
            (5, [(92,81,1551,1), (122,113,1487,4), (187,150,1434,4), (225,178,1384,3),
                 (214,197,1342,3), (194,210,1332,0)]),
            (5, [(115,116,1471,1), (159,142,1424,5), (249,173,1372,5), (293,204,1328,4),
                 (285,231,1298,3), (250,253,1285,0)]),
            (5, [(148,149,1394,1), (224,167,1351,5), (302,187,1337,6), (351,199,1305,4),
                 (355,211,1260,3), (328,221,1246,0)]),
            (5, [(280,215,1267,2), (349,200,1288,4), (418,197,1311,3), (464,201,1288,2),
                 (469,210,1257,2), (449,219,1240,0)]),
            (3, [(303,217,1180,1), (408,227,1143,5), (487,255,1101,4), (519,284,1042,4),
                 (505,313,985,3), (460,338,962,0)]),
            (3, [(447,279,1118,1), (480,311,1001,5), (505,340,937,5), (484,355,895,3),
                 (445,353,884,2), (424,338,905,0)]),
            (3, [(416,339,925,2), (459,332,889,7), (464,326,846,6), (443,321,826,4),
                 (421,318,835,0)]),
            (4, [(410,336,867,1), (449,329,829,6), (437,348,781,5), (402,372,750,4),
                 (408,390,719,2), (429,395,724,0)]),
            (4, [(313,453,971,2), (373,475,933,6), (390,507,869,5), (368,511,819,3),
                 (331,492,810,2), (315,469,823,0)]),
        ),
        -1: (
            (5, [(93,86,1555,1), (123,117,1454,4), (175,135,1402,4), (187,150,1361,3),
                 (168,170,1320,0)]),
            (5, [(105,116,1461,1), (143,145,1394,5), (218,188,1344,6),
                 (270,217,1302,5), (276,230,1267,3), (252,241,1241,0)]),
            (5, [(235,196,1248,2), (283,185,1224,6), (330,177,1242,5), (335,184,1279,4),
                 (315,194,1293,0)]),
            (5, [(304,211,1213,1), (354,210,1229,5), (406,223,1203,4), (416,230,1165,3),
                 (392,247,1137,0)]),
            (5, [(157,163,1349,1), (211,153,1311,4), (288,139,1304,6),
                 (320,150,1321,5), (315,174,1349,3), (285,191,1359,0)]),
            (4, [(281,331,1212,2), (325,299,1168,7), (337,274,1123,8), (310,261,1084,5),
                 (270,251,1091,0)]),
            (3, [(316,258,1119,2), (368,248,1122,5), (428,258,1101,4), (453,283,1054,3),
                 (433,313,1020,0)]),
            (3, [(408,305,1092,2), (469,340,1062,5), (504,370,988,4), (486,389,926,3),
                 (432,381,904,0)]),
            (3, [(304,246,947,2), (350,280,883,7), (401,309,836,5), (415,338,787,4),
                 (400,364,754,3), (377,381,752,0)]),
            (4, [(281,428,1038,1), (329,463,921,6), (359,496,851,5), (343,507,786,4),
                 (307,489,753,3), (282,452,765,0)]),
        ),
    }


    def _fluff(g, side):
        """V6 upper cascade: four soft layers leave the crown behind the ear, swell
        gently beside the shoulder, then turn back into the waist-out fan.  Every new
        lock hangs on an existing hair_b* chain (no new chain, no replaced binding) and
        its last centimetres melt into single hairs.  Deliberately restrained: the main
        volume still rises from the bare waist, not from the head."""
        prefix = "hair_bL" if side > 0 else "hair_bR"

        def wave(bag, branch, rows, *, h=0.30, arch=4.2, n=110, tone=0.0, roll=0.0,
                 wob=0.11, melt=(0.0, 0.060)):
            g.lock(bag, side, rows, h=h, arch=arch, n=n, sec="both", roll=roll, wob=wob,
                   tone=tone, drape=prefix + str(branch), span=(0.06, 1.0), melt=melt)

        # 1. side veil: cups the shoulder from behind the temple and hooks back in at
        #    z=1.20, bridging the face locks and the low outer fan
        wave("waves_side", 3, [
            (84, 26, 1608, 4), (93, 43, 1558, 15), (108, 63, 1508, 20), (133, 86, 1460, 24),
            (166, 108, 1412, 25), (195, 125, 1362, 23), (202, 139, 1312, 18), (186, 146, 1268, 12),
            (166, 143, 1236, 7), (158, 134, 1214, 3), (162, 123, 1199, 0),
        ], h=0.31, arch=4.6, tone=0.015, roll=[(0, 0.04), (0.42, 0.26), (0.72, -0.18), (1, 0.32)])
        # 2. back-crown layer swelling out behind the ear; fills the dark gap between
        #    the straight nape sheet and the shoulder waves in the back view
        wave("waves_back", 2, [
            (56, 102, 1610, 4), (62, 122, 1556, 15), (76, 141, 1502, 21), (102, 163, 1452, 24),
            (138, 181, 1398, 26), (170, 192, 1340, 25), (178, 196, 1285, 21), (160, 200, 1240, 15),
            (135, 200, 1209, 8), (121, 194, 1191, 3), (125, 184, 1181, 0),
        ], h=0.30, arch=4.0, tone=-0.02, roll=[(0, -0.05), (0.46, -0.24), (0.76, 0.20), (1, -0.28)])
        # 3. slim shoulder tendril crossing the outer fan at another depth
        wave("waves_outer", 4, [
            (78, 88, 1615, 3), (87, 104, 1566, 11), (104, 125, 1514, 15), (134, 148, 1466, 17),
            (170, 168, 1424, 18), (208, 180, 1386, 16), (236, 186, 1344, 12), (244, 191, 1304, 9),
            (230, 193, 1272, 5.5), (208, 190, 1256, 2.6), (196, 184, 1254, 0),
        ], h=0.28, arch=4.8, tone=-0.035, roll=[(0, 0.06), (0.5, 0.30), (0.8, -0.22), (1, 0.38)],
             wob=0.13)
        # 4. inner nape fullness just behind the neck
        wave("waves_back", 2, [
            (38, 108, 1612, 3), (42, 126, 1560, 12), (53, 148, 1508, 17), (74, 168, 1458, 20),
            (100, 183, 1408, 21), (122, 195, 1358, 20), (126, 201, 1314, 16), (112, 203, 1278, 11),
            (94, 198, 1250, 6), (86, 190, 1236, 3), (90, 182, 1230, 0),
        ], h=0.29, arch=3.8, tone=-0.045, roll=[(0, 0.03), (0.5, 0.24), (0.82, -0.18), (1, 0.30)])
        # 5. one airy thread per side riding the new mass, on the parent chain of the
        #    wave it floats over (branch 4) and without a chain of its own
        wave("waves_glints", 4, [
            (88, 62, 1602, 1.5), (98, 80, 1556, 4.2), (114, 101, 1510, 5.2), (140, 122, 1468, 5.5),
            (170, 136, 1432, 5.0), (196, 144, 1402, 4.2), (210, 151, 1372, 3.2), (206, 160, 1346, 2.2),
            (192, 167, 1328, 1.2), (182, 171, 1320, 0),
        ], h=0.42, arch=0.0, tone=-0.11, n=74, wob=0.0, melt=(0.0, 0.045))


    def _inner(g, side):
        """V7 inner volume, round 2 (P0): layered curls inside the existing outer fan.

        Front-inner, three per side, deliberately different in length / tip / colour:
          FI1  petal (bright)   wide curl, falls from behind the shoulder to the hip and
                                ends in one big outward-up flick (tip z ~0.983);
          FI2  wave (violet)    slimmer, shorter: ends downward-out at z ~1.038;
          FI3  petal            medium, ends in a small inward scroll at z ~1.016.
        Back-inner:
          BI1  petal  falls behind the back from the shoulder-blade mass to hip level and
                      tucks its tip DOWN at z ~0.926 among the outer curls;
          BI2  wave   lower swing, tip down at z ~0.906 (nudged +6 mm out on -X for tail);
          BI4  petal  (+X only) slimmer asymmetric layer, root hidden inside the BI1/BI2
                      mass at z 1.20, ends straight down at z ~0.892.
        Glints (petal threads, melt): G1 +X flick over FI1; G3m -X thread following FI2
        down to z ~1.006; G4 +X back thread ending down at z ~0.882 (replaces the old
        upward needles that read as floating comb teeth behind the bow in profile).
        Roots of every lock are extended up into the shoulder / back hair mass so no
        tapered end starts in mid-air.  All locks hang on existing hair_b* chains
        (branch 2/3 front, 1/2 back); no new chain, no new bone.  Front curls keep
        |x| >= 0.15 m and y >= 0.08 m at z 1.0-1.3 so the bare waist measurement band,
        its stars and the chest star are not covered.  The -X FI1/FI3 lower rows sink
        behind sk_swallow.R in the display S pose (+y ramp); +X side has no swallowtail.
        """
        prefix = "hair_bL" if side > 0 else "hair_bR"
        opposite = "hair_bR" if side > 0 else "hair_bL"

        def curl(bag, branch, rows, roll, *, h=0.31, arch=3.8, tone=-0.03, n=104, wob=0.11,
                 melt=(0.0, 0.055), side_=None):
            g.lock(bag, side if side_ is None else side_, rows, h=h, arch=arch, n=n, sec="both",
                   roll=roll, wob=wob, tone=tone, drape=(prefix if side_ is None else opposite) + str(branch),
                   span=(0.20, 1.0), melt=melt)

        def glint(sgn, branch, rows, *, tone=-0.12):
            g.lock("waves_glints", sgn, rows, h=0.44, arch=1.2, n=72, sec="thin", roll=0.06, wob=0.0,
                   tone=tone, drape=("hair_bL" if sgn > 0 else "hair_bR") + str(branch),
                   span=(0.20, 1.0), melt=(0.0, 0.040))

        # ---------------------------------------------------------------- front-inner curls
        fi1 = [(124, 86, 1432, 1.5), (132, 90, 1396, 4.5), (140, 93, 1352, 9), (148, 95, 1312, 13.5),
               (150, 102, 1262, 16), (152, 110, 1215, 18), (158, 116, 1160, 19.5), (166, 120, 1100, 20),
               (178, 123, 1040, 20), (196, 124, 990, 18.5), (220, 122, 952, 15.5), (246, 116, 932, 11.5),
               (270, 106, 934, 8), (284, 95, 950, 5), (284, 86, 968, 3), (274, 82, 983, 0)]
        fi2 = [(136, 90, 1424, 1.5), (144, 94, 1384, 4), (150, 98, 1340, 8.5), (152, 102, 1300, 9.5),
               (158, 108, 1258, 12.5), (170, 114, 1215, 15), (186, 118, 1172, 16), (204, 118, 1135, 15),
               (222, 114, 1108, 12.5), (242, 106, 1090, 9), (258, 98, 1078, 6.5), (270, 90, 1066, 4),
               (280, 82, 1052, 2.2), (284, 76, 1038, 0)]
        fi3 = [(150, 110, 1300, 1.5), (158, 114, 1258, 4.5), (164, 118, 1218, 8.5), (170, 122, 1165, 11),
               (180, 124, 1122, 13), (196, 122, 1078, 15), (216, 118, 1038, 15), (240, 112, 1006, 13.5),
               (264, 102, 988, 10.5), (284, 92, 982, 7), (294, 84, 996, 4.2), (288, 76, 1016, 0)]
        roll1 = [(0, .06), (.30, .28), (.55, .14), (.78, -.26), (.92, -.10), (1, .30)]
        roll2 = [(0, .04), (.35, .24), (.62, -.18), (.85, .20), (1, .30)]
        roll3 = [(0, -.04), (.32, -.24), (.60, .20), (.84, -.18), (1, -.28)]
        dy1 = (0, 0, 0, 0, 0, 0, 0, 15, 50, 70, 70, 70, 70, 70, 70, 70)
        dy3 = (0, 0, 0, 0, 15, 45, 70, 75, 75, 75, 75, 75)
        if side < 0:
            fi1 = [(x + 5, y + dy1[k] - 2, z - 5, w) for k, (x, y, z, w) in enumerate(fi1)]
            fi2 = [(x + 4, y - 2, z - 2, w) for x, y, z, w in fi2]
            fi3 = [(x + 5, y + dy3[k] - 2, z + 1, w) for k, (x, y, z, w) in enumerate(fi3)]
        curl("waves_outer", 2, fi1, roll1, h=0.305, tone=0.020, n=106)
        curl("waves_side", 2, fi2, roll2, h=0.29, tone=0.035, n=100)
        curl("waves_outer", 3, fi3, roll3, h=0.295, tone=-0.035, n=100)

        # ---------------------------------------------------------------- back-inner layers
        bi1 = [(48, 198, 1432, 1.5), (54, 202, 1398, 4), (60, 205, 1380, 5.5), (68, 214, 1320, 10),
               (80, 222, 1255, 14), (96, 228, 1190, 16), (116, 232, 1128, 16.5), (140, 232, 1078, 15),
               (166, 226, 1040, 12.5), (192, 216, 1000, 9.5), (214, 204, 966, 6.5), (230, 190, 940, 3.6),
               (232, 180, 926, 0)]
        bi2 = [(78, 205, 1268, 1.5), (86, 211, 1230, 4.5), (88, 218, 1208, 7.5), (94, 225, 1160, 10),
               (106, 232, 1104, 13), (126, 236, 1048, 15), (150, 234, 996, 15), (178, 226, 955, 13.5),
               (208, 214, 930, 10.5), (236, 198, 928, 7.5), (254, 186, 930, 4.5), (256, 176, 918, 2.4),
               (248, 168, 906, 0)]
        if side < 0:
            bi2 = [(x + 6, y - 6, z - 4, w) for x, y, z, w in bi2]
        # Lift the inner falls into the lateral fan above the flared hip. This is
        # part of the rest spline, so the same arc follows the rig in both poses.
        def swept(path, reach):
            return [(x + reach * math.exp(-((z - 1140.) / 121.)**2), y, z, w)
                    for x, y, z, w in path]

        bi1, bi2 = swept(bi1, 49.), swept(bi2, 55.)
        curl("waves_outer", 1, bi1, [(0, .08), (.28, -.24), (.55, .22), (.80, -.20), (1, -.30)],
             h=0.32, arch=4.0, tone=-0.010, n=102)
        curl("waves_back", 2, bi2, [(0, -.06), (.30, .24), (.58, -.22), (.82, .20), (1, .30)],
             h=0.31, arch=3.8, tone=0.010, n=98)

        # ---------------------------------------------------------------- bright glints
        if side > 0:
            g1 = [(140, 88, 1396, 1.0), (150, 92, 1348, 2.6), (160, 98, 1290, 3.6), (168, 108, 1220, 4.4),
                  (182, 113, 1134, 4.8), (204, 116, 1068, 4.6), (232, 112, 1012, 4.2), (258, 102, 968, 3.6),
                  (282, 92, 942, 3.0), (298, 82, 946, 2.0), (300, 74, 966, 0.8), (288, 70, 980, 0)]
            glint(1, 2, g1, tone=-0.13)
            # asymmetric +X back layer: root hidden inside BI1/BI2 at z 1.20, straight down
            bi4 = [(84, 226, 1200, 1.5), (92, 231, 1160, 4.5), (102, 234, 1120, 8), (116, 234, 1078, 10.5),
                   (138, 230, 1034, 11.5), (166, 222, 994, 11), (196, 210, 958, 9.5), (224, 196, 930, 7),
                   (246, 182, 912, 4.5), (258, 172, 902, 2.2), (256, 164, 892, 0)]
            g4 = [(62, 204, 1400, 1.0), (72, 214, 1344, 2.4), (86, 222, 1282, 3.4), (104, 228, 1216, 4.0),
                  (128, 230, 1150, 4.0), (156, 226, 1088, 3.8), (186, 216, 1034, 3.4), (214, 202, 980, 3.0),
                  (238, 186, 938, 2.4), (256, 170, 908, 1.6), (260, 160, 892, 0.6), (252, 154, 882, 0)]
            bi4, g4 = swept(bi4, 52.), swept(g4, 31.)
            curl("waves_outer", 1, bi4, [(0, .05), (.30, .26), (.60, -.20), (.86, .18), (1, .26)],
                 h=0.29, arch=3.6, tone=-0.02, n=96)
            glint(1, 1, g4, tone=-0.12)
        else:
            # -X thread follows the violet inner curl down (shorter, ends at z ~1.006)
            g3m = [(-160, 92, 1384, 1.0), (-172, 98, 1330, 2.6), (-190, 106, 1260, 3.6), (-212, 110, 1190, 4.0),
                   (-236, 106, 1118, 3.8), (-258, 98, 1070, 3.4), (-276, 90, 1034, 2.8), (-288, 84, 1018, 1.6),
                   (-294, 78, 1006, 0)]
            glint(-1, 2, [(-x, y, z, w) for x, y, z, w in g3m], tone=-0.125)


    def _crown(g):
        # Let each overlapping crown leaf turn *into* a long lock behind the
        # ear. A row of equally long, exposed nape points reads as a saw cut.
        for side in (-1, 1):
            for j, (theta, join) in enumerate((
                (61, (83, 83, 1541)), (82, (90, 98, 1508)),
                (102, (82, 115, 1460)), (122, (70, 135, 1451)),
                (143, (46, 144, 1471)), (164, (20, 143, 1486)),
            )):
                rows = []
                for elev, width in ((91, 3), (75, 12), (57, 19), (36, 23),
                                    (17, 24), (0, 24), (-10, 23)):
                    e = math.radians(elev)
                    a = math.radians(theta + (5.0 - j) * math.cos(e))
                    reach = math.cos(e) * (1.0 + 0.009 * math.sin(1.6 * j + side))
                    x = 94 * math.sin(a) * reach
                    y = 13.0 - (118 if theta > 90 else 100) * math.cos(a) * reach
                    z = 1595 + 113 * math.sin(e)
                    # Roll rearwards over several stations rather than making a
                    # sharp bend at the ear: the inside edge must not fold over.
                    y += (12 if j < 3 else 4) * max(0.0, (17 - elev) / 27) ** 2
                    rows.append((x, y, z, width))
                tx, ty, tz = join
                rows.extend([(x * 1.02, y + (18 if j < 3 else 6), 1552, 19),
                             ((x + tx) / 2, (y + ty) / 2 + 9, (1552 + tz) / 2, 11),
                             (tx, ty, tz + 4 * side, 0)])
                g.lock("crown", side, rows, h=0.34, sec="wide", n=63,
                       face=hairlock.hull_n, span=(0.0, 0.50), tone=0.024 * (j % 3))
        g.lock("crown", 1, [(-6,-40,1695,2), (-4,-20,1701,14), (0,9,1705,18), (7,51,1701,19),
                            (6,96,1679,23), (2,125,1635,24), (-4,132,1570,20),
                            (-9,138,1518,12), (3,148,1479,0)],
               sec="wide", face=hairlock.hull_n, h=0.32, n=61, span=(0.0, 0.48))


    def _fringe(g):
        """V7 fringe (round 2, lead P0 on pilot_views/face):

          * Roots of every leaf now start as a point (width 0) at z 1.704, tucked under the
            crown cap - no flat-cut root strip shows at the top-left of the head.
          * U0/U1/U2p/U3p + -X twins (wide, under): full-forehead curtain; tips shortened to
            z 1.590-1.599 so they hide behind the main arcs and no longer add petals.
          * A1-A4 + twins (blade, tip melt 0.020): the curved main locks that shape the lower
            edge.  A1 sweeps left across the centre (tip z 1.576); A2 now bows to x=24 and
            returns to x=10, widened so the two white slits at +-12..17 mm (z 1.60-1.63)
            are closed; A3 bows .049 -> .032 (z 1.583); A4 sweeps out and flicks (z 1.596).
          * B1-B4 (slim arcs): tips shortened to z 1.601-1.606 (hidden above the A arcs) so
            the bottom edge carries fewer solid triangular petals.
          * F2/F3/F4/F6 + one crossing pair X1/X2 (fringe_fine): the +X temple babies were
            removed (they ran into the moved-in ear and the +Y-shifted small star).  X1/X2
            are two fine asymmetric curves with tapered, translucent ends.

        +X outer leaves (U3p, U2p, A4p, B3p) still pass behind the star hairpin family;
        outer rows at z 1.66-1.69 pass forward of the ear shells.
        """
        def leaf(rows, *, bag="fringe", sec="blade", h=0.185, arch=3.2, roll=0.0, tone=-0.02,
                 n=84, wob=0.02, under=0.16, line=1.0, side=1, melt=None):
            q = [[r[0] * side, r[1], r[2], r[3]] for r in rows]
            soft_roll = (roll * 0.40 if isinstance(roll, (int, float))
                         else [(t, v * 0.40) for t, v in roll])
            g.lock(bag, 1, q, n=n, sec=sec, face=hairlock.hull_n, roll=soft_roll, arch=arch,
                   h=h, span=(0.0, 0.50), tone=tone, wob=wob, under=under, line=line, melt=melt)

        def mirror(rows):
            return [(-r[0], r[1], r[2], r[3]) for r in rows]

        # ---------------------------------------------------------------- under curtain (wide)
        u0 = [(0, 3, 1704, 0), (1, -14, 1702, 10.5), (1, -36, 1685, 14.5), (1, -58, 1663, 15.0),
              (0, -78, 1639, 13.5), (-2, -90, 1614, 10.8), (-3, -94, 1602, 6.4), (-3, -92, 1594, 2.8),
              (-2, -90, 1590, 0)]
        u1 = [(2, 3, 1704, 0), (6, -15, 1701, 11.5), (15, -38, 1683, 15.5), (24, -60, 1661, 16.5),
              (32, -78, 1638, 15.5), (37, -89, 1614, 13), (35, -93, 1602, 9.4), (30, -94, 1594, 4.8),
              (27, -92, 1590, 0)]
        u2 = [(4, 3, 1704, 0), (14, -13, 1701, 10.5), (28, -33, 1684, 14), (41, -53, 1662, 15),
              (51, -71, 1639, 14.5), (56, -84, 1617, 12), (53, -91, 1604, 8.5), (47, -92, 1597, 5.0),
              (43, -91, 1592, 0)]
        u2p = [(4, 3, 1704, 0), (14, -13, 1701, 10.5), (28, -33, 1684, 14), (40, -52, 1662, 14.5),
               (49, -60, 1639, 13.5), (53, -64, 1617, 10.4), (50, -67, 1606, 6.8), (45, -69, 1600, 4.0),
               (43, -69, 1595, 0)]
        u3 = [(6, 4, 1704, 0), (20, -10, 1700, 10.5), (40, -33, 1684, 13), (54, -46, 1664, 14),
              (66, -58, 1643, 13.5), (73, -68, 1624, 11), (73, -72, 1609, 7), (68, -76, 1602, 4.0),
              (64, -75, 1598, 0)]
        u3p = [(6, 4, 1704, 0), (20, -10, 1700, 10.5), (38, -34, 1684, 13), (54, -46, 1664, 14),
               (66, -52, 1643, 13.5), (73, -55, 1624, 11), (73, -57, 1610, 7), (68, -59, 1603, 4.0),
               (64, -59, 1599, 0)]
        u_rolls = ([(0, .03), (.5, .10), (.82, -.06), (1, -.20)],
                   [(0, -.02), (.5, -.12), (.82, .08), (1, .22)],
                   [(0, .02), (.5, .14), (.82, -.08), (1, -.24)])
        leaf(u0, sec="wide", h=0.225, arch=3.0, roll=[(0, .02), (.5, .08), (.82, -.06), (1, -.16)],
             tone=0.04, n=80, wob=0.015, under=0.14)
        leaf(mirror([(x + 1, y, z, w * .96) for x, y, z, w in u0]), sec="wide", h=0.225, arch=3.0,
             roll=[(0, -.02), (.5, -.08), (.82, .06), (1, .16)], tone=0.04, n=80, wob=0.015, under=0.14)
        for plus, minus, roll in ((u1, mirror(u1), u_rolls[0]), (u2p, mirror(u2), u_rolls[1]),
                                  (u3p, mirror(u3), u_rolls[2])):
            leaf(plus, sec="wide", h=0.235, arch=3.4, roll=roll, tone=0.035, n=88, wob=0.018, under=0.14)
            leaf(minus, sec="wide", h=0.235, arch=3.4, roll=[(t, v * 0.92) for t, v in roll],
                 tone=0.035, n=88, wob=0.018, under=0.14)

        # ---------------------------------------------------------------- curved main locks
        a1 = [(1, 3, 1704, 0), (3, -16, 1702, 8.5), (6, -40, 1685, 12.5), (5, -63, 1663, 13.0),
              (-1, -82, 1638, 11.5), (-10, -93, 1614, 8.2), (-18, -97, 1594, 4.4), (-22, -95, 1581, 1.6),
              (-21, -93, 1576, 0)]
        a2 = [(4, 3, 1704, 0), (10, -15, 1702, 8.5), (18, -38, 1685, 12.0), (23, -60, 1663, 12.5),
              (24, -79, 1639, 12.5), (21, -92, 1616, 10.2), (16, -97, 1596, 6.4), (12, -96, 1582, 2.0),
              (10, -93, 1577, 0)]
        a3 = [(6, 3, 1704, 0), (15, -14, 1701, 7.4), (30, -35, 1684, 10), (43, -55, 1662, 10.6),
              (49, -75, 1638, 10), (48, -88, 1616, 7.8), (43, -94, 1600, 4.4), (36, -95, 1589, 1.5),
              (32, -92, 1583, 0)]
        a4 = [(8, 4, 1704, 0), (22, -11, 1701, 7.0), (40, -31, 1685, 9.0), (56, -48, 1664, 9.8),
              (68, -62, 1641, 9.2), (75, -71, 1620, 7.4), (76, -76, 1606, 4.4), (71, -75, 1599, 1.5),
              (65, -70, 1596, 0)]
        a4p = [(8, 4, 1704, 0), (22, -11, 1701, 7.0), (40, -32, 1685, 9.0), (56, -49, 1664, 9.6),
               (68, -53, 1641, 9.2), (75, -57, 1620, 7.2), (76, -58, 1606, 4.2), (71, -58, 1599, 1.4),
               (65, -56, 1596, 0)]
        a_items = ((a1, mirror(a1), [(0, 0), (.42, .16), (.78, -.12), (1, -.30)], -0.020),
                   (a2, mirror(a2), [(0, .01), (.42, .18), (.78, -.12), (1, -.28)], -0.012),
                   (a3, mirror(a3), [(0, -.01), (.42, -.16), (.78, .12), (1, .28)], -0.024),
                   (a4p, mirror(a4), [(0, .01), (.42, .15), (.78, -.11), (1, -.28)], -0.030))
        tip_melt = (0.0, 0.020)
        for plus, minus, roll, tone in a_items:
            leaf(plus, sec="blade", h=0.175, arch=3.2, roll=roll, tone=tone, n=84, wob=0.020,
                 melt=tip_melt)
            leaf(minus, sec="blade", h=0.175, arch=3.2, roll=[(t, v * 0.90) for t, v in roll],
                 tone=tone, n=84, wob=0.020, melt=tip_melt)

        # ---------------------------------------------------------------- slim interleaved arcs
        b1 = [(2, 2, 1704, 0), (4, -18, 1701, 5.4), (8, -42, 1684, 7.5), (9, -66, 1660, 8.0),
              (6, -85, 1636, 7.0), (2, -94, 1620, 4.8), (-1, -96, 1610, 2.6), (-2, -95, 1603, 0)]
        b2 = [(6, 2, 1704, 0), (16, -14, 1701, 4.8), (25, -37, 1684, 6.2), (30, -61, 1661, 6.2),
              (30, -82, 1637, 5.6), (27, -93, 1622, 4.2), (24, -96, 1611, 2.6), (22, -95, 1604, 0)]
        b3 = [(8, 3, 1704, 0), (24, -10, 1701, 4.6), (42, -29, 1684, 5.8), (57, -47, 1663, 5.8),
              (65, -65, 1640, 5.4), (66, -78, 1622, 4.0), (62, -83, 1612, 2.6), (59, -84, 1605, 0)]
        b3p = [(8, 3, 1704, 0), (24, -10, 1701, 4.6), (41, -30, 1684, 5.8), (57, -47, 1663, 5.8),
               (65, -54, 1640, 5.4), (66, -56, 1622, 4.0), (63, -57, 1612, 2.6), (61, -58, 1606, 0)]
        b4 = [(-4, 2, 1704, 0), (-6, -18, 1701, 4.2), (-4, -42, 1684, 5.4), (2, -65, 1661, 5.4),
              (7, -84, 1638, 4.8), (9, -94, 1622, 3.4), (8, -96, 1610, 2.2), (7, -95, 1601, 0)]
        for plus, minus, roll, tone in ((b1, mirror(b1), .05, -0.040), (b2, mirror(b2), .07, -0.030),
                                        (b3p, mirror(b3), .08, -0.034)):
            leaf(plus, sec="blade", h=0.155, arch=2.8, roll=roll, tone=tone, n=76, wob=0.022)
            leaf(minus, sec="blade", h=0.155, arch=2.8, roll=-roll, tone=tone, n=76, wob=0.022)
        leaf(b4, sec="blade", h=0.150, arch=2.8, roll=-.06, tone=-0.040, n=72, wob=0.022)

        # ---------------------------------------------------------------- needle wisps
        wisps = [
            # -X temple baby (the +X twin was removed: the +Y-shifted small star and the
            # moved-in ear leave no clear lane on that side)
            [(-36, 16, 1702, .9), (-45, 4, 1686, 1.2), (-54, -20, 1666, 1.6), (-64, -33, 1645, 1.7),
             (-75, -43, 1626, 1.3), (-86, -49, 1612, .7), (-92, -50, 1604, 0)],
            # two long needle strands reaching between the brows (tips z 1.582 / 1.584)
            [(2, -30, 1688, .7), (6, -52, 1670, 1.1), (9, -72, 1650, 1.4), (10, -90, 1626, 1.3),
             (8, -99, 1606, 1.0), (4, -101, 1592, .6), (0, -100, 1582, 0)],
            [(-3, -28, 1688, .7), (-6, -50, 1670, 1.1), (-10, -70, 1650, 1.3), (-13, -88, 1628, 1.2),
             (-13, -98, 1608, .9), (-11, -101, 1594, .5), (-8, -100, 1584, 0)],
            # -X short flank wisp
            [(-58, -6, 1674, .8), (-66, -22, 1654, 1.0), (-76, -36, 1634, 1.1), (-86, -47, 1616, .8),
             (-93, -51, 1606, 0)],
        ]
        for i, rows in enumerate(wisps):
            leaf(rows, bag="fringe_fine", sec="hairline", h=0.36, arch=0.4, roll=0.0,
                 tone=-0.05 - 0.01 * (i % 2), n=52, wob=0.0, under=0.10)

        # ---------------------------------------------------------------- crossing light arcs
        # Two fine flyaways turn at different heights, tapering before the brow.
        # Offset the strands in depth to avoid a welded X over the forehead.
        light_x = [
            [(11, -61, 1678, 0), (19, -71, 1664, .46), (22, -79, 1650, .78), (20, -87, 1637, .93),
             (14, -95, 1624, .88), (5, -99, 1613, .68), (-5, -101, 1603, .59), (-14, -100, 1595, .42),
             (-20, -98, 1589, .23), (-23, -96, 1585, 0)],
            [(-16, -63, 1678, 0), (-21, -72, 1664, .55), (-23, -80, 1651, .79), (-20, -87, 1639, .83),
             (-12, -93, 1626, .93), (-3, -97, 1614, .65), (7, -98, 1606, .48), (14, -97, 1599, .32),
             (19, -95, 1593, .16), (21, -93, 1589, 0)],
        ]
        for rows in light_x:
            leaf(rows, bag="fringe_light", sec="thin", h=0.38, arch=0.6, roll=.06, tone=0.085,
                 n=60, wob=0.0, under=0.06, line=0.46, melt=(0.0, 0.032))


    def _temple(g, side):
        """Cheek wings and the front shoulder fall: each lock tapers from a broad,
        rolled root to a needle, the long fall breathes through two gentle S bends."""
        # One cheek-hugging C. The folded face and the short return leave it
        # at different heights, so even in profile the ends do not form a comb.
        g.lock("curls", side, [
            (7,-21,1702,3), (40,-29,1689,14), (65,-31,1662,19),
            (81,-42,1626,22), (85,-47,1592,20), (79,-54,1568,16.5),
            (69,-59,1546,11.5), (58,-62,1528,6.8), (49,-62,1519,3.0),
            (44,-61,1516,0),
        ], face=hairlock.hull_n, sec="wide", h=0.31, n=86, arch=5.0, span=(0.0, 0.65),
           roll=[(0,0.0), (0.5,side*0.14), (1,side*-0.22)], wob=0.07, tone=-0.02)
        g.lock("curls", side, [
            (33,-37,1686,2), (50,-45,1661,9), (62,-61,1636,13),
            (70,-65,1608,13), (74,-64,1584,10.5), (70,-63,1564,7.5),
            (60,-62,1550,4.0), (48,-61,1543,1.6), (41,-61,1542+2*side,0),
        ], face=hairlock.hull_n, sec="leaf", h=0.27, n=72, arch=6.0, span=(0.04, 0.57),
           wob=0.08, tone=-0.05)
        # A fine lock traces the outer contour of the cheek wing and stops short.
        g.lock("curls", side, [
            (79,-46,1624,1), (90,-54,1596,4.2), (91,-62,1568,5.0),
            (82,-68,1542,4.4), (68,-69,1522,3.0), (54,-68,1513,1.6), (43,-67,1512,0),
        ], face=hairlock.hull_n, sec="thin", n=56, h=0.38, arch=3.0, span=(0.2, 0.59), tone=-0.08)
        # Small outward hooks behind the temple: the loose wisps of the illustration.
        g.lock("curls", side, [
            (90,-13,1621,2), (101,-23,1589,5), (113,-23,1554,4),
            (119,-25,1536,2.8), (119,-28,1524,1.5), (114,-31,1516,0),
        ], h=0.40, n=46, sec="thin", tone=-0.06)
        g.lock("curls", side, [
            (86,-28,1632,1), (99,-33,1610,3.0), (110,-35,1590,2.7),
            (119,-34,1572,1.9), (126,-31,1560,1.0), (130,-28,1555,0),
        ], h=0.42, n=42, sec="thin", tone=-0.09)
        # The shoulder fall is a separate, lightly rolled lock. Widths are spent
        # from 55% of the arc so its last third is a soft, tapered S-shaped tail.
        chain = "hair_sL" if side > 0 else "hair_sR"
        rows = [(88,-18,1602,3.5), (86,-36,1560,13), (88,-51,1518,14.5),
                (84,-58,1474,13.5), (72,-61,1436,12.5), (64,-66,1400,12),
                (70,-75,1364,13), (86,-86,1335,13.5), (102,-94,1303,12)]
        if side > 0:
            rows.extend([(120,-101,1272,9.2), (128,-103,1242,6.2), (120,-101,1218,3.8),
                         (102,-97,1206,2.0), (86,-94,1208,0)])
        else:
            rows.extend([(108,-100,1276,8.8), (118,-102,1251,5.8), (110,-101,1228,3.5),
                         (93,-97,1215,1.8), (78,-95,1218,0)])
        g.lock("face_locks", side, rows, n=100, h=0.42, arch=3.2, wob=0.07,
               roll=[(0,0.12), (0.36,0.46), (0.6,0.28), (0.81,0.56), (1,0.12)],
               tone=[(0,0.02), (0.5,0.0), (0.82,-0.035), (1,-0.06)],
               drape=chain, nodes=12, span=(0.20, 0.77))
        # Fine companion ribbons peel off the main fall at different heights;
        # they share the same chain and never add a second root on the forehead.
        g.lock("face_locks", side, [
            (82,-55,1499,2), (90,-67,1462,2.8), (100,-81,1428,3.0),
            (108,-94,1395,2.6), (116,-102,1362,1.9), (124,-101,1334,1.1),
            (129,-97,1318,0),
        ], n=60, h=0.50, sec="thin", tone=-0.09, drape=chain, span=(0.25, 0.67))
        g.lock("face_locks", side, [
            (72,-61,1436,1.5), (83,-67,1404,2.2), (95,-77,1374,2.3),
            (102,-86,1344,1.8), (105,-90,1318,1.0), (101,-90,1298,0),
        ], n=52, h=0.48, sec="thin", tone=-0.11, drape=chain, span=(0.30, 0.70))


    def _bud(g, side):
        # Diagonal seed inside overlapping, alternately turned petals. The
        # furthest petal wraps the back rather than outlining a flat rosette.
        def bud(rows, h, roll=0.0, *, fine=False, back=False, tone=0.0):
            g.lock("buns", side, rows, h=h, roll=roll, n=49 if fine else 61,
                   span=(0.15, 0.55), sec="thin" if fine else "both",
                   face=_back if back else _front, tone=tone)

        bud([(77,16,1608,3), (88,13,1623,13), (98,18,1639,14),
             (107,24,1646,8), (116,34,1643,0)], 0.64, 0.27, tone=0.03)
        bud([(89,35,1591,3), (100,35,1602,18), (110,35,1619,27),
             (116,36,1638,24), (114,42,1651,13), (108,48,1657,0)], 1.08, -0.16)
        bud([(89,28,1613,2), (99,26,1639,12), (117,26,1653,14),
             (138,30,1645,13), (148,39,1626,9), (142,49,1609,4), (126,58,1604,0)],
            0.68, [(0,-0.23), (0.50,0.35), (1,0.68)], tone=-0.055)
        bud([(99,26,1642,2), (114,14,1636,8), (127,9,1621,12),
             (123,14,1604,13), (107,25,1594,10), (94,40,1597,6), (85,48,1609,0)],
            0.73, [(0,0.23), (0.6,-0.39), (1,-0.68)], tone=-0.07)
        bud([(126,20,1603,2), (116,11,1609,8), (105,11,1623,10),
             (105,14,1637,9), (115,18,1646,6), (128,24,1646,0)], 0.61, 0.36, tone=0.02)
        bud([(91,41,1644,3), (104,55,1647,10), (123,62,1637,15),
             (132,65,1619,13), (127,59,1601,10), (113,46,1590,5), (96,36,1595,0)],
            0.75, -0.29, back=True, tone=-0.05)
        bud([(102,43,1590,2), (91,57,1606,10), (97,66,1623,12),
             (115,68,1630,8), (132,62,1623,4), (137,54,1613,0)],
            0.63, 0.27, back=True)
        bud([(92,25,1637,1), (103,17,1662,3.5), (130,17,1669,3.4),
             (151,30,1654,2.8), (158,46,1629,1.8), (144,58,1610,0)], 0.57, fine=True, tone=-0.10)
        if side < 0:
            bud([(97,29,1620,2), (104,19,1603,7), (120,12,1590,7),
                 (141,8,1587,5), (155,9,1595,3), (158,14,1608,0)], 0.55, 0.08, tone=-0.07)
        else:
            bud([(118,15,1634,1), (137,14,1625,5), (146,18,1607,5),
                 (138,28,1589,3), (116,46,1586,0)], 0.62, fine=True, tone=-0.09)


    def build(ctx) -> None:
        g = _Groom(ctx)
        for side in (-1, 1):
            _fan(g, side)
            _fluff(g, side)
            _temple(g, side)
            _bud(g, side)
            _inner(g, side)
        _crown(g)
        _fringe(g)
        g.lock("ahoge", 1, [(-8,-21,1701,2), (-12,-26,1717,7), (-9,-29,1736,7),
                            (6,-31,1750,5), (24,-31,1754,3), (39,-29,1748,2), (44,-27,1740,0)],
               h=0.44, n=42, span=(0.0, 0.50))
        g.emit(ctx)


    def attach_v8_portrait(ctx, head, objects):
        """After hair, ears and jewellery exist, before Ctx.finish: one production and preview path."""
        from . import envelope_v8, fringe_v8, drops_v8, earseat_v8, pins_v8

        widths = envelope_v8.fit(objects)
        fittings = {"ears": earseat_v8.fit(objects)}
        fittings["pins"] = pins_v8.fit(objects)
        fittings["drops"] = drops_v8.fit(ctx, head, objects)
        shadow, stats = fringe_v8.install(ctx, head, objects)
        return shadow, {"widths_mm": widths, "fringe": stats, "fittings": fittings}
