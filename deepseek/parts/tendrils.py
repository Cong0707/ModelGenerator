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

    # Ease the back feather behind the ear. It descends furthest on the
    # left, and on the right it folds higher against the back of the fan.
    left = side < 0
    low = [
        (63, -43, 1529, 7.7), (52, -49, 1519, 4.9), (42, -54, 1515, 3.2),
        (34, -57, 1515.5, 1.45), (28.5, -59, 1520.5, 0),
    ] if left else [
        (65, -43, 1532, 9.2), (58, -49, 1523, 6.6), (50, -53, 1519, 4.4),
        (42, -55, 1517, 1.9), (36, -58, 1518, 0),
    ]
    g.lock("cheek_soft", side, [
        (49, -32, 1663, 4), (64, -41, 1642, 10), (76, -42, 1619, 14),
        (82, -35, 1595, 15.4), (85, -28, 1573, 15), (84, -29, 1557, 14.8),
        (77, -35, 1543, 12.6),
    ] + low, sec="wide", n=94, h=.31, arch=((0, 12), (.53, 17), (1, 22)),
        roll=((0, .68), (.36, 1.02), (.64, .98), (.85, .43), (1, -.19)),
        tone=((0, .18), (.64, .16), (.87, .04), (1, -.056)), line=.85, span=(.10, 1))

    # Keep width beyond the cheekbone; the outer edge makes the large
    # convex sweep, the inner edge unwinds into a narrow flick below it.
    wing = [
        (69, -49, 1542, 12.2), (58, -54, 1534, 9.4), (47, -59, 1530, 5.7),
        (39, -61, 1530, 2.65), (33.5, -62, 1532, 1.04), (30.5, -63, 1536, 0),
    ] if left else [
        (70, -48, 1546, 12.8), (61, -54, 1537, 9.7), (51, -58, 1531, 6.5),
        (42, -61, 1529, 3.4), (35, -62, 1529, 1.49), (30, -63, 1532, 0),
    ]
    g.lock("cheek_soft", side, [
        (42, -39, 1669, 3), (54, -50, 1652, 9.4), (66, -53, 1633, 12.7),
        (75, -52, 1611, 14.6), (80, -44, 1591, 15.3), (81, -39, 1573, 16.1),
        (78, -42, 1558, 15.8),
    ] + wing, sec="blade", n=106, h=((0, .23), (.52, .31), (.79, .28), (1, .15)),
        arch=((0, 11), (.54, 17), (.8, 23), (1, 9)),
        roll=((0, .56), (.35, .85), (.60, .74), (.79, .58), (.93, .07), (1, -.37)),
        tone=((0, .11), (.56, .035), (.83, -.047), (1, -.014)),
        under=.28, line=.91, tw_tip=.11, span=(.05, 1))

    # The leading leaf sits outside the lash line and turns forward under
    # it. Its apex and the full wing do not share a tangent at the cheek.
    cheek = [
        (65, -49, 1557, 7.8), (55, -55, 1549, 5.3), (46, -60, 1545, 3.1),
        (39, -62, 1544, 1.02), (35, -63, 1545.5, 0),
    ] if left else [
        (66, -49, 1558, 7), (58, -54, 1551, 4.6), (51, -58, 1546, 2.8),
        (45, -60, 1544, 1.28), (40, -61, 1543.5, 0),
    ]
    g.lock("cheek_soft", side, [
        (35, -42, 1673, 2.5), (46, -56, 1657, 6.7), (57, -62, 1638, 9.3),
        (66, -62, 1616, 10), (71, -54, 1597, 9.3), (73, -48, 1581, 9.2),
        (72, -46, 1569, 8.7),
    ] + cheek, sec="blade", n=90, h=.26, arch=15,
        roll=((0, .49), (.36, .73), (.61, .59), (.74, .46), (.90, .18), (1, -.23)),
        tone=.034, line=.84, tw_tip=.10, span=(.03, .94))

    # A separated contour curls around the temple without crossing the
    # white ear ties. Only the left side has a second cheek-side split.
    outward = 2.3 if left else 0
    g.lock("cheek_base", side, [
        (72, -29, 1633, 1), (84, -31, 1611, 2.1), (91, -31, 1590, 2),
        (94 + outward, -30, 1571, 1.7), (94 + outward, -29, 1556, 1.55),
        (90 + outward, -31, 1544, 1.32), (82, -37, 1536, 1.03),
        (73, -44, 1534 + side, 0),
    ], sec="leaf", h=.36, n=68, arch=18, roll=((0, 1.1), (.52, .57), (1, .22)),
        tone=.05, line=.53, span=(.20, .96))
    if left:
        g.lock("cheek_soft", side, [
            (85, -29, 1575, .8), (86, -32, 1557, 2.1), (80, -38, 1542, 2.4),
            (69, -46, 1531, 2), (57, -54, 1523, 1.64), (47, -58, 1521, 1.1),
            (38, -60, 1523, .61), (34, -61, 1527, 0),
        ], sec="leaf", n=66, h=.28, roll=((0, 1.2), (.5, .67), (1, -.34)),
            tone=.063, line=.58, span=(.41, 1))


def _shoulder(g, side):
    """Two different return strokes, both hung from the existing side chain.

    Coordinates are the actual unscaled rails, not a second silhouette warped
    after lofting. Depth increases as the locks clear the neck and drops back
    at their tips; the inner thread passes in front of the bow, not through it.
    """
    left = side < 0
    chain = "side.R" if left else "side.L"

    def lay(rows, **style):
        return g.lock("cheek_ice", side, rows, drape=chain, **style)

    # The lower return emerges from behind the main wave. On the left it
    # opens outward; on the right the turned edge curls back toward the bib.
    stem = [
        (85.5, -20, 1591, 2.4), (77, -17, 1570, 9), (75, -21, 1549, 11.5),
        (77, -25, 1527, 12.2), (74, -32, 1507, 11), (67, -45, 1487, 9.6),
        (61, -59, 1469, 8.7), (60, -71, 1454, 7.8),
    ]
    lower = [
        (64, -79, 1441, 6.4), (65, -84, 1430, 6), (70, -86, 1421, 5.8),
        (79, -86, 1416, 4.6), (87, -84, 1416, 2.9), (92, -81, 1420, 1.3),
        (94, -78, 1425, 0),
    ] if left else [
        (64, -79, 1442, 6.5), (73, -84, 1434, 6.9), (78, -86, 1426, 6.1),
        (77, -86, 1419, 4.8), (71, -85, 1415, 3), (65, -83, 1415, 1.6),
        (60, -80, 1419, 0),
    ]
    lay(stem + lower, nodes=9, sec="both", n=124, span=(.14, 1),
        h=((0, .36), (.42, .32), (.74, .28), (1, .16)),
        arch=((0, 12), (.38, 18), (.69, 26), (.9, 14), (1, 8)),
        roll=((0, 1.24), (.25, .79), (.50, .12), (.67, -.61), (.83, .37), (1, .94)),
        tone=((0, .21), (.37, .09), (.68, .15), (.94, .04), (1, -.04)),
        line=.84, tw_tip=.105)

    # A second, shallower S. Thin the broad face as it rolls over the dark
    # stem: the sliver of indigo in the crook is part of the silhouette.
    ribbon = [
        (77, -18, 1574, 1.2), (78, -27, 1552, 6.2), (77, -32, 1531, 8.8),
        (72, -39, 1512, 10.2), (65, -49, 1496, 10.4),
    ]
    breaker = [
        (59, -61, 1480, 10.1), (56, -73, 1466, 9.3), (58, -82, 1455, 8),
        (66, -87, 1446, 6.5), (77, -88, 1442, 4.3), (86, -86, 1442, 2.3),
        (93, -82, 1447, 0),
    ] if left else [
        (60, -61, 1480, 9.1), (58, -73, 1465, 9.5), (61, -84, 1451, 8.7),
        (71, -90, 1441, 6.6), (82, -93, 1436, 4.4), (88, -92, 1430, 3),
        (87, -90, 1423, 1.7), (81, -87, 1419, 0),
    ]
    lay(ribbon + breaker, sec="blade", n=114, span=(.17, 1),
        h=((0, .31), (.38, .35), (.73, .28), (1, .15)),
        arch=((0, 15), (.48, 21), (.79, 26), (1, 11)),
        roll=((0, .98), (.31, .74), (.55, .12), (.72, -.31), (.9, .39), (1, .85)),
        tone=((0, .16), (.34, .07), (.63, -.06), (.83, -.02), (1, .035)),
        under=.24, line=.75, tw_tip=.115)

    # Short cheek-side split and the free loop traced against the long hair.
    lay([
        (74, -24, 1554, 1.3), (72, -30, 1539, 3.3), (67, -34, 1521, 4.5),
        (59, -38, 1508, 3.7), (49, -41, 1500, 2.3), (42, -45, 1497, 1),
        (36 + 2*side, -50, 1497, 0),
    ], sec="leaf", n=68, span=(.26, .84), line=.55,
        arch=19, h=.25, roll=((0, .84), (.52, .46), (1, .05)), tone=.10)
    lay([
        (83, -16, 1561, .9), (85, -22, 1542, 1.7), (89, -27, 1521, 1.9),
        (89, -36, 1501, 1.8), (83, -46, 1487, 1.6), (73, -55, 1478, 1.2),
        (66, -60, 1474, .68), (61, -63, 1473, 0),
    ], sec="leaf", n=74, span=(.19, .89), line=.48,
        arch=14, h=.31, roll=((0, 1.27), (.53, .51), (1, -.26)), tone=.11)

    # A thin crossing hair, then a second exit behind the bottom of the hook.
    inside = [
        (70, -36, 1517, .55), (64, -49, 1500, 1.33), (55, -63, 1483, 1.4),
        (51, -76, 1469, 1.16), (50, -85, 1457, 1.03),
    ]
    crossing = [
        (53, -91, 1446, 1.04), (63, -93, 1437, 1.17), (77, -93, 1433, 1.18),
        (88, -90, 1436, .72), (94, -86, 1443, 0),
    ] if left else [
        (52, -91, 1449, 1.1), (61, -95, 1444, 1.45), (76, -97, 1440, 1.79),
        (86, -97, 1432, 1.53), (87, -95, 1422, .95), (80, -92, 1415, .68),
        (72, -89, 1414, 0),
    ]
    lay(inside + crossing, sec="hairline", n=98, h=.28, line=.47, span=(.29, 1),
        arch=18, roll=((0, .56), (.44, -.22), (.75, .11), (1, .62)))
    if left:
        lay([
            (72, -38, 1513, .63), (67, -53, 1494, 1.23), (68, -65, 1476, 1.28),
            (75, -77, 1461, .98), (83, -81, 1451, .72), (91, -83, 1446, 0),
        ], sec="hairline", n=66, h=.27, line=.45, span=(.36, 1),
            roll=((0, .78), (.6, .15), (1, -.42)))
    lay([
        (62, -70, 1455, .66), (60, -81, 1439, 1.06), (65, -87, 1424, 1.14),
        (75, -89, 1414, 1.04), (85, -88, 1412, .86), (94, -84, 1417, .67),
        (97, -81, 1426, .49), (95, -78, 1432, 0),
    ] if left else [
        (60, -70, 1467, .64), (67, -81, 1454, 1.03), (81, -88, 1444, 1.22),
        (91, -90, 1435, 1.04), (94, -89, 1426, 1.12), (91, -87, 1418, 1.22),
        (83, -84, 1413, 1.03), (75, -82, 1413, .62), (69, -80, 1417, 0),
    ], sec="hairline", n=84, h=.28, line=.47, span=(.48, 1),
        roll=((0, -.28), (.48, .42), (1, -.16)))


def compose(g):
    """Add rigid cheek wings and one shared suspension per shoulder."""
    for side in (-1, 1):
        _temple(g, side)
        _shoulder(g, side)
