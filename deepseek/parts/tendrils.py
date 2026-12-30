"""Temple fans and the two cold-tipped locks over the shoulders.

All rails use unscaled head millimetres and half-widths. The signed side is
applied by GuideSet, including to the roll, not to the control rows here.
"""


def _temple(g, side):
    # The ear is covered from *beside* as well as in front. These backs turn
    # edge-on in portrait; the narrow gap above the jaw is left to the curl.
    g.lock("cheek_base", side, [
        (55, -11, 1660, 4), (72, -6, 1640, 11), (82, 1, 1616, 15),
        (86, 10, 1592, 17), (87, 13, 1569, 17), (86, 11, 1552, 15),
        (80, 3, 1538, 10), (72, -9, 1526, 5), (65, -22, 1519, 0),
    ], sec="both", arch=12, roll=((0, 1.16), (.45, 1.58), (.71, 1.46), (1, .74)),
           h=.30, tone=.21, under=.32, line=.66, span=(.12, .86))
    g.lock("cheek_base", side, [
        (50, -25, 1663, 3), (69, -26, 1644, 11), (81, -24, 1619, 15),
        (86, -20, 1596, 17), (87, -15, 1574, 17), (85, -14, 1557, 15),
        (78, -17, 1542, 11), (68, -22, 1533, 7), (57, -31, 1529, 3),
        (52, -35, 1530, 0),
    ], sec="both", arch=14, roll=((0, .93), (.38, 1.20), (.64, 1.35), (1, .52)),
           h=.34, tone=.13, under=.29, line=.72, span=(.08, .93))

    # The return closest to the jaw is behind the two higher cusps. Move
    # the break, not the whole fringe, to offset the two sides of the face.
    low = 2 if side > 0 else -1.5
    g.lock("cheek_soft", side, [
        (49, -32, 1663, 4), (64, -41, 1642, 10), (76, -42, 1619, 14),
        (82, -35, 1595, 15.6), (83, -26, 1573, 16), (81, -28, 1556, 15),
        (73, -35, 1541, 12), (62, -43, 1529 + low, 7.4),
        (53, -47.2, 1520 + low, 3.6), (44, -50, 1517.1 + low, 1.8),
        (36 + 1.5*side, -54, 1520.6 + low, 0),
    ], sec="wide", n=94, h=.36, arch=((0, 12), (.53, 16), (1, 21)),
           roll=((0, .68), (.36, 1.02), (.63, 1.06), (.84, .60), (1, -.18)),
           tone=.08, line=.88, span=(.10, 1))

    # Broad folded wing. The concave edge at the temple must clear even
    # the long temporal lash. Weight moves to the turn *below* the eye.
    g.lock("cheek_soft", side, [
        (42, -39, 1669, 3), (54, -50, 1652, 9.4), (65, -54, 1633, 13.7),
        (73, -53, 1610, 15.4), (77.5, -43, 1590, 15.7), (78, -36, 1572, 15),
        (75, -38.5, 1557, 14.6), (67, -45, 1545, 11.6),
        (57, -52, 1535, 8.5), (47, -56, 1530, 4.3),
        (39, -57, 1530.4, 1.95), (33.6, -57.5, 1534 - 1.25 * side, 0),
    ], sec="blade", n=106, h=((0, .24), (.52, .36), (.79, .30), (1, .17)),
           arch=((0, 11), (.54, 17), (.8, 20), (1, 9)),
           roll=((0, .56), (.35, .82), (.60, .78), (.79, .69), (.91, .18), (1, -.23)),
           tone=.01, under=.28, line=.94, tw_tip=.11, span=(.05, 1))

    # Narrower inner leaf meets the bangs, bends out around the ink, then
    # advances towards the camera as it tapers across the cheek.
    g.lock("cheek_soft", side, [
        (35, -42, 1673, 2.5), (46, -56, 1657, 6.7), (56, -62, 1638, 9.3),
        (64, -63, 1616, 10), (69, -55, 1597, 9), (72, -44.7, 1582, 8.2),
        (71, -40, 1569, 7.4), (65.8, -43, 1558, 6.3),
        (57, -50, 1549, 4.7), (48, -55, 1544, 2.2),
        (44 + side, -56, 1543, .7), (41.5 + side, -56.3, 1544, 0),
    ], sec="blade", n=90, h=.29, arch=14,
           roll=((0, .49), (.36, .66), (.61, .49), (.74, .52), (.9, .25), (1, -.12)),
           tone=.02, line=.82, tw_tip=.10, span=(.03, 1))

    # The loop round the ear breaks the outer silhouette only briefly. Its
    # point travels back under the lowest leaf instead of ending at the ear.
    outward = 2.8 if side < 0 else 0
    g.lock("cheek_base", side, [
        (72, -29, 1633, 1), (83, -28, 1612, 2.3), (90, -26, 1593, 2.4),
        (93 + outward, -23, 1574, 2.1), (93 + outward, -22, 1558, 1.8),
        (88 + outward, -24, 1545, 1.55), (80, -30, 1537, 1.1),
        (71, -37, 1533 + low, 0),
    ], sec="leaf", h=.41, n=68, arch=18, roll=((0, 1.1), (.52, .57), (1, .22)),
           tone=.05, line=.53, span=(.20, .96))
    if side < 0:
        # A small split visible only on the viewer's left, above the ice.
        g.lock("cheek_soft", side, [
            (82, -29, 1575, 1), (83, -30, 1557, 2.8), (79, -34, 1543, 3.1),
            (69, -40, 1530, 2.7), (55, -48, 1521, 2.1), (43, -52, 1518, 1.3),
            (35, -55, 1520, .55), (31, -56, 1525, 0),
        ], sec="leaf", n=66, h=.29, roll=((0, 1.2), (.5, .67), (1, -.34)),
               tone=.08, line=.53, span=(.41, 1))


def _neckline(rows):
    """在耳下先垂直下降，越过锁骨才攀到胸片前面。主链、侧枝共用一张前后裁线。"""
    from common.hairlock import ss1
    def section(x,y,z,w):
        open_out = ss1(1550.,1480.,z)
        return_in = ss1(1483.,1390.,z)
        cheek = ss1(1565.,1493.,z) * (1. - .51*return_in)
        along = y + 46.4*cheek
        # 微细内侧纤维从脸下飘过，不能与耳根一起向颈柱内嵌。
        spare = ss1(56.,32.,x) * ss1(1530.,1490.,z)
        along -= 14.5*spare
        across = x + open_out*(10.1 - 5.25*return_in)
        return across, along, z, w
    return [section(*point) for point in rows]


def _shoulder(g, side):
    def lay(bag, sign, rows, **options):
        return g.lock(bag, sign, _neckline(rows), **options)
    chain = "side.L" if side > 0 else "side.R"
    left = side < 0  # viewer's left

    # The long undercurl drives the entire family. Its axis passes forward
    # of the collar, then travels in depth as the tip folds back on itself.
    stem = [
        (85.5, -20, 1591, 2.4), (76, -18, 1571, 9.4), (74, -25, 1551, 11.2),
        (72, -40, 1529, 12), (67, -63, 1508, 11.5), (58, -84, 1487, 10),
    ]
    return_left = [
        (52, -95, 1468, 9.4), (51, -104, 1451, 8.4), (54, -108, 1434, 7),
        (60, -112, 1413, 6.8), (71, -115, 1401, 6.5), (82, -116, 1398, 5),
        (90, -115, 1401, 2.9), (93, -113, 1406, 1.2), (93, -110, 1410, 0),
    ]
    return_right = [
        (53, -96, 1467, 10), (55, -105, 1448, 9), (65, -110, 1433, 7.3),
        (76, -113, 1421, 6.9), (79, -115, 1411, 6.7), (76, -116, 1402, 5),
        (69, -115, 1397, 3.3), (62, -113, 1397, 1.8), (57, -111, 1400, 0),
    ]
    lay("cheek_ice", side, stem + (return_left if left else return_right),
           drape=chain, nodes=9, sec="both", n=124, span=(.16, 1),
           h=((0, .38), (.42, .35), (.74, .27), (1, .23)),
           arch=((0, 12), (.38, 18), (.69, 26), (.9, 14), (1, 8)),
           roll=((0, 1.24), (.24, .74), (.49, .23), (.68, -.63), (.85, .34), (1, .73)),
           tone=.08, line=.87, tw_tip=.13)

    # The face of the S crosses the stem rather than tracing a parallel
    # outline. Separate turnovers keep the left opening tall and the right
    # one narrow, with the blue edges exchanging foreground and background.
    ribbon = [
        (76.8, -18, 1574, 1.2), (78, -29, 1552, 6.7), (75, -45, 1530, 9.5),
        (69, -71, 1509, 10.6), (60, -91, 1488, 10.3),
    ]
    curl_left = [
        (54, -104, 1472, 9.6), (54, -112, 1459, 8.6), (61, -118, 1447, 7),
        (73, -119, 1439, 5.1), (84, -117, 1438, 3), (91, -113, 1441, 1.2),
        (94, -111, 1445, 0),
    ]
    curl_right = [
        (57, -104, 1469, 9.4), (60, -113, 1453, 8.5), (69, -118, 1441, 6.7),
        (80, -119, 1433, 4.8), (87, -118, 1426, 3), (89, -117, 1418, 2.1),
        (86, -116, 1412, 1.2), (79, -114, 1410, 0),
    ]
    lay("cheek_ice", side, ribbon + (curl_left if left else curl_right),
           drape=chain, sec="blade", n=114, span=(.20, 1),
           h=((0, .30), (.39, .36), (.75, .31), (1, .19)),
           arch=((0, 15), (.48, 19), (.79, 28), (1, 11)),
           roll=((0, 1.03), (.28, .79), (.56, .20), (.76, -.25), (.92, .28), (1, .74)),
           tone=.0, under=.22, line=.69, tw_tip=.14)

    # Two small departures seen against the darker back hair, one inward
    # at jaw height and one outside the neck. Both leave the obscured root.
    lay("cheek_ice", side, [
        (74, -24, 1554, 1.3), (70, -34, 1538, 4), (64, -53, 1521, 4.35),
        (54, -67, 1507, 3.4), (43, -77, 1498, 2.2), (35, -82, 1495, .95),
        (30 + 2 * side, -84, 1496, 0),
    ], drape=chain, sec="leaf", n=68, span=(.32, .95), line=.56,
           arch=21, h=.29, roll=((0, .84), (.52, .46), (1, .10)), tone=.10)
    lay("cheek_ice", side, [
        (83.5, -16, 1561, .9), (83, -30, 1539, 2), (86, -49, 1517, 2.3),
        (85, -68, 1499, 2.3), (79, -82, 1487, 2.1), (69, -91, 1479, 1.55),
        (59, -96, 1475, .8), (54, -98, 1474, 0),
    ], drape=chain, sec="leaf", n=74, span=(.25, .93), line=.47,
           arch=14, h=.34, roll=((0, 1.27), (.53, .51), (1, -.26)), tone=.11)

    # One thread peels from the inside edge and swings past the first
    # turnover. Its tip stays distinct from the broader lower return.
    inside = [
        (69, -44, 1530, .8), (62, -69, 1508, 1.45), (51, -89, 1487, 1.37),
        (43, -105, 1469, 1.15), (42, -114, 1454, 1.05),
    ]
    loop_left = [
        (48, -119, 1441, 1.28), (61, -120, 1431, 1.35), (76, -118, 1428, 1.1),
        (89, -113, 1432, .7), (95, -110, 1439, 0),
    ]
    loop_right = [
        (49, -119, 1443, 1.31), (62, -121, 1436, 1.85), (75, -121, 1430, 2.35),
        (83, -120, 1421, 2.15), (84, -119, 1409, 1.6), (79, -118, 1400, 1.2),
        (69, -117, 1394, .7), (62, -115, 1395, 0),
    ]
    lay("cheek_ice", side, inside + (loop_left if left else loop_right),
           drape=chain, sec="hairline", n=98, h=.31, line=.42, span=(.31, 1),
           arch=20, roll=((0, .60), (.44, -.23), (.75, .14), (1, .57)))

    if left:
        lay("cheek_ice", side, [
            (74, -58, 1521, .7), (67, -80, 1499, 1.4), (63, -99, 1480, 1.45),
            (65, -109, 1466, 1.1), (72, -114, 1453, .91), (82, -115, 1443, .65),
            (90, -113, 1441, 0),
        ], drape=chain, sec="hairline", n=66, h=.27, line=.42, span=(.36, 1),
               roll=((0, .78), (.6, .15), (1, -.42)))
    lay("cheek_ice", side, [
        (53, -95, 1467, .75), (50, -105, 1447, 1.20), (52, -112, 1428, 1.12),
        (59, -116, 1406, 1.06), (71, -117, 1395, .89), (84, -116, 1393, .77),
        (94, -113, 1398, .64), (98, -109, 1406, .44), (97, -106, 1413, 0),
    ] if left else [
        (56.5, -96.5, 1465, .75), (65, -108, 1446, 1.15), (78, -114, 1435, 1.1),
        (90, -116, 1425, 1.03), (94, -115, 1415, 1.19), (92, -114, 1404, 1.36),
        (85, -112, 1397, 1.23), (76, -110, 1395, .84), (69, -109, 1398, 0),
    ], drape=chain, sec="hairline", n=84, h=.30, line=.44, span=(.55, 1),
           roll=((0, -.28), (.48, .42), (1, -.16)))


def compose(g):
    """Add rigid cheek wings and one shared suspension per shoulder."""
    for side in (-1, 1):
        _temple(g, side)
        _shoulder(g, side)
    # 鼓腮的颊峰比静息状态更靠前。将这一小段内弯梢推向镜头，
    # 不挪发根、眼角或整束发丝，不削减表情的动态幅度。
    from common.hairlock import ss
    for leaf in g.builder.bags["cheek_soft"].points:
        x, y, z = leaf.T
        tip = ss(.055,.041,abs(x)) * ss(1.508,1.524,z) * ss(1.549,1.536,z)
        y -= .00226 * tip
