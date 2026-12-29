"""Star mantle, pendant locks and cheek returns on the authored hair cages.

Guides are in millimetres; skin contacts and the stored cage are in metres.
Every key is (bank, lock within that half, sign of X); omit sign to mirror.
"""
from __future__ import annotations

import numpy as np

from common import strand_math as strand
from common.catmull import smoothstep as ss
from common.runtime import NATIVE

if NATIVE:
    from common import groom, hair_dye, mesh_io, placement
    from common.hairlock import way


# Original bag order: right (-X) then left (+X). The outer return is asymmetric.
_BANKS = {
    "back": ("gh_waves_back", 5, 5),
    "side": ("gh_waves_side", 7, 7),
    "outer": ("gh_waves_outer", 10, 11),
    "silk": ("gh_waves_silk", 4, 4),
    "glints": ("gh_waves_glints", 9, 9),
    "locks": ("gh_face_locks", 3, 3),
}

# Outward, depth and height keys along the released arc; then roll in radians.
_FOLDS = {
    "back": (
        ((0, 12, 4, -8, -11), (0, 8, 32, 21, 12), (0, 0, 3, -5, 6), .21),
        ((0, 5, -16, 24, 30, 7), (0, 13, 19, -10, 18, 20), (0, 0, 0, 6, 1, -7), -.36),
        ((0, 9, 17, 10, 4), (0, -4, 14, 44, 31), (0, 0, -7, -13, -4), .36),
        ((0, -7, -17, -9, 2), (0, 23, 36, 23, 14), (0, 0, 2, 9, 2), -.21),
        ((0, -4, -23, 2, 10), (0, 32, 46, 34, 20), (0, 1, -9, -22, -16), .55),
    ),
    "side": (
        ((0, 12, -5, -16, 30, 22), (0, 12, -5, 9, 25, 24), (0, 2, -8, 6, 15, 6), .31),
        ((0, 5, 15, 4, 14, 6), (0, -22, -24, -34, 1, 10), (0, 0, 7, 0, -18, -7), -.24),
        ((0, -2, 11, 5, -8), (0, 30, 37, 18, -14), (0, 1, -6, -14, -10), .52),
        ((0, -17, -12, 2, 12), (0, 23, 7, 8, -16), (0, 8, 10, -1, -14), -.34),
        ((0, -10, 2, 11, 31), (0, -25, -5, 42, 39), (0, 5, -4, -15, 11), -.21),
        ((0, -8, 15, 16, 4), (0, -15, -23, 5, 9), (0, 0, 7, 3, -11), .61),
        ((0, 21, 23, 2, 16), (0, 30, 51, 36, 23), (0, 0, 0, -8, 2), -.60),
    ),
    "outer": (
        ((0, -12, -6, -5, 30, 20), (0, -12, -26, 8, 37, 32), (0, 8, 1, -6, 16, 10), -.30),
        ((0, 1, 2, 9, 16), (0, -33, -39, -24, -22), (0, 5, 16, 14, 6), .21),
        ((0, -12, 4, 14, 5), (0, 26, 8, 16, 47), (0, 4, 1, -9, 4), -.40),
        ((0, -13, 8, 21, 22), (0, -27, -21, -2, 13), (0, 5, 5, -6, 20), .33),
        ((0, 11, 36, 15, -2), (0, -15, 1, 14, 24), (0, 0, 4, -7, 11), -.44),
        ((0, 0, -25, -6, 13), (0, 11, -12, -28, -10), (0, 5, 8, 4, -4), .46),
        ((0, 10, 16, 19, 4), (0, -8, -14, 1, 11), (0, 3, 3, 6, 7), .39),
        ((0, 0, -32, 2, 22, 11), (0, 21, 22, 17, 34, 54), (0, 0, -3, -9, -2, 6), .55),
        ((0, -8, -5, 12, 8), (0, 31, 57, 54, 33), (0, 6, 7, 9, 15), -.47),
        ((0, -8, -18, 20, -12), (0, -12, -28, 14, 38), (0, 6, -10, -16, 6), .42),
        ((0, 0, 22, 20, -2), (0, 10, 6, 51, 52), (0, 0, 5, -16, 6), -.43),
    ),
    "locks": (
        ((0, -3, -6, -9, -1), (0, -1, -1, 1, 2), (0, 0, 2, 8, 12), .17),
        ((0, 6, 5, -1, -6), (0, 0, -1, 3, 4), (0, -1, -6, -9, -17), -.13),
        ((0, -1, 1, 9, 10), (0, -5, -13, -17, -16), (0, 0, -2, -11, -20), .24),
    ),
}

# Depth trim on the released arc, paired right/left. None means no depth trim.
_DEPTH = {
    "back": (
        ((20, 5, 0, 14, 9, 3), (10, 28, 44, 28, 10, 0)),
        ((8, -5, 11, 24, 13, 2), (-44, -4, 6, 4, -5, -8)),
        ((-2, 8, 17, 10, -1, 2), (-6, 13, 30, 15, -26, -21)),
        ((9, 27, 23, 12, 2, -1), (-24, -38, -18, -17, -3, 3)),
        ((-8, -13, -16, -27, -40, -26), (-21, -23, -23, -27, -35, -24)),
    ),
    "side": (
        ((19, 15, 0, -6, 6, 10), (-22, -4, 37, 19, 10, 4)),
        ((21, 0, -18, 14, -41, -30), (-43, -49, -23, 20, -16, -1)),
        ((103, 87, 40, 16, 8, 9), (96, 80, 43, 22, 24, 46)),
        ((53, 62, 35, 35, 60, 58), (51, 33, 19, 21, 53, 69)),
        ((-14, 31, 47, 7, 4, 16), (-94, -14, 88, 27, -22, -25)),
        ((1, -4, -8, -19, -26, -16), (-15, -32, -31, -30, -28, -13)),
        ((0, -13, -16, -19, -7, 1), (-16, -35, -23, -8, -2, 2)),
    ),
    "outer": (
        ((-29, 71, 82, 34, 29, 31), (-19, 48, 33, -33, -28, -12)),
        ((-82, -8, -22, -53, -44, -40), (-25, 14, 14, -17, -14, -4)),
        ((-43, -6, 13, -6, -5, -3), (55, 11, 27, 76, 50, 19)),
        ((-18, -31, -52, -33, -13, 0), (21, 26, 19, 0, 9, 30)),
        ((8, 18, 16, -4, -13, -12), (-47, -36, 4, 38, 23, 6)),
        ((-24, -19, -37, -48, -40, -17), (-22, -24, -19, -22, -29, -41)),
        ((-6, -13, -16, -11, 4, 16), (7, 21, 23, 8, 14, 35)),
        ((13, 8, -10, -33, -56, -42), (-6, -4, -2, -1, 0, 0)),
        ((14, 11, -5, -36, -25, 8), (4, 2, -2, -7, -7, -3)),
        ((-34, -6, -30, -61, -51, -23), (-3, 9, 1, -17, -9, 0)),
        (None, (10, 14, 20, 29, 40, 52)),
    ),
    "silk": (
        ((42, 37, 17, 5, 0, -1), (33, 27, 12, 4, 0, -1)),
        ((4, 8, 6, -18, -5, 35), (4, 12, 18, 4, -16, -17)),
        ((3, 13, 25, 30, 26, 10), (-1, 3, 12, 20, 15, 4)),
        ((0, 17, 25, 19, 10, 3), (15, 18, 2, 2, 1, 2)),
    ),
    "glints": (
        ((7, -8, -18, -10, -4, 1), (42, 42, 18, 10, 2, 0)),
        ((23, 14, -7, -9, -5, 0), (-71, -62, -32, -16, -16, -21)),
        ((-45, -32, 2, 29, 31, 31), (5, 13, 22, 27, 23, 14)),
        ((0, 0, 0, -1, -3, -4), (18, 21, 0, -4, -4, -1)),
        ((0, 0, 0, 2, 5, 8), None),
        ((19, 10, -4, -7, -4, 0), (16, 14, 7, 1, 0, 0)),
        ((-1, -6, -15, -28, -33, -16), (1, 7, 14, 16, 6, 0)),
        ((0, 8, 17, 23, 27, 21), (-4, -4, -1, 3, 12, 16)),
        ((-6, -5, -3, -1, -1, -1), (15, 5, -2, -12, 18, 17)),
    ),
}

# A branch carries the motion of its parent at the actual fork point.
_FORKS = {
    "side": {2: ("outer", 0), 4: ("outer", 0)},
    "back": {4: ("outer", 9)},
    "outer": {3: ("side", 1), 4: ("outer", 0), 5: ("side", 0),
              8: ("side", 6), 10: ("outer", 9)},
    "silk": {0: ("back", 1), 3: ("outer", 1)},
    "glints": {0: ("outer", 1), 8: ("side", 6)},
}
_WISPS = {
    -1: {1: ("outer", 1), 2: ("side", 2), 3: ("outer", 2), 4: ("outer", 2),
         5: ("outer", 3), 6: ("outer", 0)},
    1: {1: ("outer", 2), 2: ("outer", 3), 3: ("outer", 3), 4: ("outer", 4),
        5: ("outer", 0), 7: ("outer", 7), 8: ("outer", 9)},
}

# Shoulder ridges: roll, expansion, envelope, optional outward/depth/height tracks.
_NAPE_X = (0, -17, -32, -22, -8, -1)
_NAPE_Y = (0, 8, 32, 38, 12, -6)
_RETURN_X = (0, 4, 12, 6, -24, -14)
_SHOULDER = {
    ("back", 0, -1): (-.20, 0., "free", _NAPE_X, _NAPE_Y, (0, -6, -13, -5, -4, -9)),
    ("back", 0, 1): (-.20, 0., "free", _NAPE_X, _NAPE_Y, (0, -12, -19, -22, -19, -15)),
    ("back", 1): (0., 0., "upper", (-12, -25, -18, -6, 0, 0)),
    ("side", 0): (-.21, .13, "free"),
    ("side", 1): (.24, .10, "upper", None, (2, 10, 16, -8, 0, 0)),
    ("side", 3, -1): (.35, .20, "free", _RETURN_X, (0, 37, 28, 4, -18, -12), (0, 6, -2, -9, -15, -9)),
    ("side", 3, 1): (.35, .20, "free", _RETURN_X, (0, 48, 9, 0, -9, -30), (0, 14, 10, 25, 20, -5)),
    ("side", 4, 1): (0., 0., "full", None, (0, 50, 17, 3, 0, 0)),
    ("side", 5): (-.21, .13, "free"),
    ("outer", 0): (.32, .13, "upper", None, (-9, -17, -11, 1, 0, 0)),
    ("outer", 1, 1): (-.43, .16, "free", None, (0, 23, 46, 69, 49, 13), (0, 1, 5, 19, 13, 0)),
    ("outer", 6): (-.54, .31, "free", (0, 19, 35, 46, 47, 36),
                   (0, 29, 62, 92, 74, 18), (0, 12, 7, -7, -29, -33)),
    ("silk", 1): (0., 0., "free", (0, 8, 26, 23, 10, -3), (0, -16, -43, -42, -18, 4)),
}

# Ring number and displacement in rest space. Empty tracks still fair their rails.
_RAILS = {
    ("back", 0, -1): (
        (19, 0, 0, 0), (34, 4, 20, 0), (49, 16, 26, -4), (59, 27, 30, -17), (74, 15, 16, -15), (91, 0, 0, 0),
    ),
    ("back", 0, 1): (
        (17, 0, 0, 0), (35, 9, 37, -3), (48, 14, 49, -4), (59, 2, 35, -2), (72, -17, 4, -8), (90, -6, 1, 0),
        (105, 0, 0, 0),
    ),
    ("back", 1, -1): ((0, 0, 0, 0), (16, 1, 0, 0), (24, 7, 0, 0), (34, 5, 0, 0), (46, 0, 0, 0),),
    ("back", 1, 1): (
        (58, 0, 0, 0), (76, 11, 3, 0), (86, 28, 4, 0), (98, 28, 4, 0), (111, 30, 4, -4), (129, 35, 1, -5),
    ),
    ("back", 2, -1): (
        (6, 0, 0, 0), (23, 8, 9, -2), (41, 4, -7, -2), (57, -3, -8, 0), (70, -5, 3, 0), (109, 0, 0, 0),
    ),
    ("back", 2, 1): (
        (6, 0, 0, 0), (23, -8, 9, -2), (41, -9, -6, -2), (57, -24, 9, 0), (70, -21, 13, -5), (109, 2, -8, -4),
    ),
    ("back", 3, -1): (
        (6, 0, 0, 0), (27, -6, 21, -4), (47, -1, 32, -4), (60, 5, 41, -9), (81, -12, 37, -8),
        (109, -20, 38, -8),
    ),
    ("back", 3, 1): (
        (6, 0, 0, 0), (27, 6, 23, -1), (47, 1, 32, -3), (60, -5, 38, -5), (81, 12, 33, -5), (109, 18, 26, -6),
    ),
    ("back", 4, -1): (),
    ("back", 4, 1): (
        (12, 0, 0, 0), (28, -15, 10, 0), (43, -47, 24, -3), (54, -60, 31, -6), (70, -61, 36, -9),
        (97, -63, 44, -10),
    ),
    ("side", 0, -1): ((63, 0, 0, 0), (78, 8, -4, 1), (94, 32, 5, -1), (108, 21, 4, -8), (129, -2, 0, -6),),
    ("side", 0, 1): (
        (57, 0, 0, 0), (69, 15, 9, -3), (76, 40, 13, 1), (83, 51, 15, 2), (95, 20, 12, 0), (109, 9, 3, -5),
        (129, 3, 1, -3),
    ),
    ("side", 1, -1): (
        (71, 0, 0, 0), (84, 20, 18, -1), (94, 33, 47, -3), (109, 39, 45, -4), (129, 21, 35, -6),
    ),
    ("side", 1, 1): (
        (66, 0, 0, 0), (76, 5, 4, 2), (88, 23, 2, 0), (103, 25, 2, -3), (118, 21, 4, -6), (129, 21, 4, -2),
    ),
    ("side", 2, -1): ((57, 0, 0, 0), (74, -11, 0, 2), (89, -12, 0, 7), (97, -9, 0, 4),),
    ("side", 3, -1): (
        (0, 0, 0, 0), (11, -8, 41, -2), (18, -17, 49, -3), (27, -12, 38, -3), (42, 0, 5, 1), (58, 0, 0, 0),
    ),
    ("side", 3, 1): (
        (0, 0, 0, 0), (11, 8, 42, -1), (18, 18, 49, -4), (27, 11, 36, -4), (40, 0, 5, 1), (58, 0, 0, 0),
    ),
    ("side", 4, -1): (
        (22, 0, 0, 0), (40, -41, -13, 1), (57, -43, -21, -3), (75, -37, -17, -4), (97, -24, -8, -5),
    ),
    ("side", 4, 1): (
        (14, 0, 0, 0), (32, 24, -4, 1), (44, 56, 6, -1), (58, 63, 14, -8), (81, 51, 9, -13), (97, 42, 5, -16),
    ),
    ("side", 5, -1): (),
    ("side", 5, 1): (),
    ("outer", 0, -1): (
        (7, 0, 0, 0), (19, -7, 20, -1), (30, -9, 23, -4), (46, 0, 4, -2), (57, 0, 0, 0), (70, 0, 0, 0),
        (83, 33, 5, 0), (96, 70, -5, -4), (109, 46, -3, -7), (129, 26, 0, -4),
    ),
    ("outer", 0, 1): (
        (7, 0, 0, 0), (19, 7, 21, -2), (30, 9, 25, -2), (46, 0, 3, -1), (57, 0, 0, 0), (73, 0, 11, 0),
        (84, -27, 22, -1), (99, -51, 22, -4), (110, -40, 18, -4), (129, -18, 9, -5),
    ),
    ("outer", 1, -1): ((15, 0, 0, 0), (25, 3, -11, 0), (33, 4, -14, -1), (44, -4, -14, -3), (59, 0, 0, 0),),
    ("outer", 1, 1): ((8, 0, 0, 0), (21, -4, -16, 1), (36, -3, -10, 0), (49, -1, -5, 0), (59, 0, 0, 0),),
    ("outer", 2, -1): ((0, 0, 0, 0), (19, -5, 8, 1), (38, 0, 0, 0),),
    ("outer", 2, 1): ((0, 0, 0, 0), (9, 6, -7, 2), (20, 11, 12, 2), (31, 5, 10, -1), (43, 0, 0, 0),),
    ("outer", 3, -1): (
        (18, 0, 0, 0), (29, -13, -21, 0), (44, -38, -6, -2), (55, -24, 2, 0), (69, -5, 0, -1), (97, 0, 0, 0),
    ),
    ("outer", 3, 1): ((38, 0, 0, 0), (53, 7, 4, 10), (66, 22, 0, 8), (80, 13, 5, 3), (97, 5, 6, 2),),
    ("outer", 4, -1): (
        (0, 0, 0, 0), (17, -7, 18, -6), (35, -9, 51, -5), (54, -8, 63, -5), (72, 7, 43, -2), (97, 12, 28, -2),
    ),
    ("outer", 4, 1): (
        (0, 0, 0, 0), (13, 28, -15, 2), (24, 57, -33, 0), (41, 37, -31, 0), (60, 14, -11, 0),
        (82, 13, -4, -1), (97, 12, 0, -2),
    ),
    ("outer", 5, -1): ((16, 0, 0, 0), (32, 6, 7, 0), (46, 0, 2, -1), (62, 0, 0, -1), (97, 0, 0, 0),),
    ("outer", 7, -1): (),
    ("outer", 7, 1): ((38, 0, 0, 0), (54, -3, 1, -1), (75, -3, 0, -1), (105, -5, 0, 0),),
    ("outer", 8, -1): ((12, 0, 0, 0), (39, -3, 13, -3), (51, -3, 8, -3), (66, -2, 4, 0), (99, 0, 0, 0),),
    ("outer", 9, -1): ((30, 0, 0, 0), (51, 15, 3, 0), (66, 18, 5, -5), (78, 9, 9, -3), (101, 9, 10, -4),),
    ("silk", 1, -1): ((0, 0, 0, 0), (15, 3, 12, 1), (32, -3, 19, -3), (57, -1, 13, -2), (67, 0, 0, 1),),
    ("silk", 1, 1): ((0, 0, 0, 0), (17, -3, -5, 1), (42, 6, -13, -2), (67, 4, -5, -2),),
    ("glints", 2, 1): ((0, 0, 0, 0), (20, 7, 1, 3), (31, 14, 0, 2), (51, 25, -4, -4), (67, 20, -4, -1),),
    ("glints", 3, 1): ((0, 21, 4, 8), (26, 40, 1, 0), (50, 29, -3, -3), (67, 19, 0, -4),),
    ("glints", 4, 1): ((0, 36, -28, 1), (22, 27, -11, 1), (53, 11, -5, 0), (67, 9, 0, 0),),
    ("glints", 5, -1): ((0, -6, -4, -2), (18, -18, -2, -2), (38, -7, 2, 2), (67, 0, 0, 0),),
    ("glints", 5, 1): (
        (0, -10, 15, 0), (17, -41, 1, -10), (31, -45, -1, -11), (47, -37, -2, -5), (67, -29, 3, 1),
    ),
    ("glints", 6, -1): ((0, 0, 0, 0), (13, 36, 2, 0), (26, 52, 0, -7), (47, 28, 0, -6), (67, 21, 0, 0),),
    ("glints", 8, 1): (
        (12, 0, 0, 0), (32, 12, -18, 2), (46, 14, -19, 2), (61, 12, -18, -1), (71, 11, -18, -2),
    ),
}
_BROAD = {("outer", 7, 1), ("outer", 8, -1), ("outer", 2, -1), ("outer", 7, -1), ("back", 4, 1)}

# Vertical support (entry, crest, fall, end), then reach, depth and two gains.
_VOLUME = {
    ("back", 2, -1): ((1570, 1510, 1450, 1370), (0,  12, .02, .28)),
    ("back", 2, 1): ((1570, 1510, 1450, 1370), (0,   0, .03, .22)),
    ("back", 0, -1): ((1570, 1510, 1450, 1360), (0,   0, .00, .09)),
    ("back", 0, 1): ((1570, 1510, 1450, 1350), (0, -16, .02, .12)),
    ("outer", 0, -1): ((1560, 1500, 1450, 1345), (0,  -4, .00, .18)),
    ("outer", 0, 1): ((1560, 1500, 1450, 1345), (0,  -1, .00, .20)),
    ("back", 3): ((1560, 1500, 1440, 1325), (0,  -5, .07, .22)),
    ("side", 5, -1): ((1540, 1470, 1370, 1265), (0,  -3, .09, .30)),
    ("side", 5, 1): ((1540, 1470, 1370, 1265), (0, -10, .10, .39)),
    ("side", 6, -1): ((1290, 1190, 1130, 1025), (0,  -7, .09, .32)),
    ("side", 6, 1): ((1290, 1190, 1130, 1025), (0,  -5, .11, .34)),
    ("outer", 7, -1): ((1400, 1230, 1120,  991), (25, -28, .42, .58)),
    ("outer", 7, 1): ((1400, 1230, 1120,  991), (25,  -9, .42, .54)),
    ("outer", 10, 1): ((1340, 1210, 1170, 1020), (23,  0, .08, .12)),
    ("back", 1): ((1335, 1170, 1100,  975), (39, -6, .20, .20)),
    ("silk", 0): ((1335, 1170, 1130,  975), (39, -6, .05, .02)),
    ("back", 4): ((1340, 1130, 1070,  975), (40,  2, .42, .32)),
    ("outer", 9): ((1340, 1210, 1130, 1000), (24,  0, .30, .20)),
    ("side", 0): ((1370, 1210, 1110,  985), (11,  2, .10, .07)),
}

# Front pattern in the posed chest frame: xyz, half width, half depth, rake.
_DRAPES = (
    (
        (84,-33,1572,2,1,.57), (81.8,-38.5,1550,5.5,2,.52), (79,-39,1534,7.5,2.9,.56),
        (74.3,-40,1514,11.3,3.7,.57), (70,-38,1491,14,4.4,.45), (70,-34,1462,14.8,4.8,.29),
        (66,-27,1437,14.5,5.2,.26), (58,-32,1417,14,5.1,.28), (51,-54,1390,13.2,5.2,.30),
        (50,-68,1362,13.7,5.4,.36), (55,-80,1338,13.2,5.3,.46), (66,-91,1311,12.5,5.,.65),
        (79,-82,1285,11,4.4,1.), (87,-67,1260,8.7,3.8,1.23), (89,-60,1243,6.3,3.1,1.27),
        (86,-65,1230,4.3,2.3,1.2), (78,-73,1224,2.2,1.4,.88), (69,-82,1227,0,0,.67),
    ),
    (
        (85.8,-29,1468,.75,.34,.33), (84.5,-20,1442,1.86,1.02,.36), (76,-14,1423,2.4,1.1,.36),
        (68.5,-8,1413,2.45,1.17,.44), (65.5,-39,1394,2.6,1.24,.44), (68,-62,1364,2.7,1.3,.51),
        (76,-68,1338,2.35,1.1,.78), (86,-63,1310,1.6,.8,1.14), (90,-52,1288,.85,.5,1.34),
        (92,-49,1277,0,0,1.48),
    ),
    (
        (39,-46,1400,1.,.51,.25), (36,-58,1382,1.6,.85,.34), (34,-73,1356,1.7,.94,.35),
        (42,-87,1333,1.6,.82,.3), (54,-100,1311,1.36,.72,.44), (64,-104,1282,.91,.56,.83),
        (74,-86,1266,0,0,1.),
    ),
)
_RIMS = {
    11: ((1., .915, .55, .06, -.46, -.86, -1., -.68, -.25, .19, .63),
         (0., -.47, -.86, -1., -.81, -.44, 0., .63, .97, .92, .55)),
    6: ((1., .5, -.5, -1., -.33, .33), (0., -.88, -.88, 0., .94, .94)),
}

# Per-channel lit, warm and pearl pigments. Apply the rear bounce over the glaze.
_GLAZE = (
    ("Base", "#9592F4", "#FCB8FF", "#A9D6FF", None),
    ("Shade", "#7775D4", "#D68BED", "#7EAEF5", None),
    ("SpecColor", "#D0D8FF", "#F8D6FF", "#C7F1FF", None),
    ("SpecShade", "#AEB2EF", "#EBABF9", "#A2D9FF", None),
)
_SKY = (
    ("Base", "#9391EB", "#F1A0FF", "#B0CCFE", .48),
    ("Shade", "#969BFA", "#F39DFF", "#B0CEFF", .63),
    ("SpecColor", "#B1C0FF", "#F9C7FF", "#C6E1FF", .22),
    ("SpecShade", "#98ACF6", "#E0A3FA", "#BEDAFF", .47),
)


class _Bank:
    """Views stay attached to the same millimetre array through all guide edits."""

    def __init__(self, obj):
        me = obj.data
        if me.users != 1 or me.shape_keys:
            raise ValueError(f"Expected a private, unkeyed hair cage: {obj.name}")
        self.obj = obj
        self.xyz = mesh_io.vertex_field(me, "co").reshape(-1, 3)
        self.ha = np.empty_like(self.xyz)
        me.attributes["ha"].data.foreach_get("vector", self.ha.ravel())
        self.sections = tuple(groom.iter_sections(self.ha))
        self.mm = self.xyz.astype(float)*1000.
        self.locks = [(self.mm[a:b-1].reshape(-1, m, 3), self.mm[b-1]) for a, b, m in self.sections]


def _release(key, rings, tip, support):
    """From the held root to the loose tip. Child forks read the displaced guide."""
    layer, j, side = key
    front = layer == "locks"
    p = np.vstack((rings.mean(axis=1), tip))
    arc = way(p)
    top = np.r_[rings[:, :, 2].max(axis=1), tip[2]]
    hold, feather = (1350., 66.) if front else (1412., 110.)
    start = np.searchsorted(-np.minimum.accumulate(top), -hold)
    if start >= len(p)-2:
        return None
    d = arc - arc[start]
    t = np.maximum(d, 0.) / d[-1]
    release = ss(hold, hold-feather, top)
    x, y, z = p.T
    q = p.copy()
    if not front:
        # Counter the spread added by the back chains; let the tips open again.
        reach = 89. if side > 0 else 68.
        q[:, 0] -= side*ss(141., 423., abs(x))*(reach + 24.*ss(1225., 1040., z) - 50.*ss(940., 742., z))
        q[:, 1] += 19.*ss(240., 440., y)*ss(1340., 920., z)
        q[:, 2] += 6.*ss(935., 723., z)
    if layer in _FOLDS:
        *fold, twist = _FOLDS[layer][j]
    else:
        fold = ((0, -4, 1, 11, 14), (0, 3, 11, 10, 6), (0, 1, -5, -3, 4))
        twist = .14 if j % 2 else -.13
    q += strand.hermite(np.asarray(fold).T, t)*(side, 1., 1.)
    q = p + release[:, None]*(q-p)
    if support is not None and top[0] < hold-6.:
        anchor = strand.carried_root(p[0], *support)
        reach = np.clip(.60*arc[-1], 106., 194.)
        q += (anchor-q[0])*ss(reach, 0., arc)[:, None]
        if layer == "glints" and side == 1 and j in (2, 3, 4):
            q[:, 0] += (11., 19., 13.)[j-2]*ss(96., 0., arc)
    depth = None if front else _DEPTH[layer][j][side > 0]
    if depth:
        ramp = ss(0., min(105., arc[-1]*.36), arc) if support is not None else 1.
        q[:, 1] += release*ramp*strand.hermite(depth, t)
    if key == ("outer", 7, -1):
        turn = ss(0., 58., d)*ss(141., 55., d)
        q[:, 0] -= 13.*turn
        q[:, 1] += 5.*turn
    if key == ("outer", 10, 1):
        q -= ss(86., 0., arc)[:, None]*(5., 2., 0.)

    upper = ss(1040., 1190., z)
    if key[:2] == ("back", 1):
        q[:, 1] -= release*upper*(19. if side > 0 else 9.)
    roll, volume, envelope, *tracks = _SHOULDER.get(key, _SHOULDER.get(key[:2], (0., 0., "free")))
    if tracks:
        weight = {"upper": release*upper, "free": release, "full": 1.}[envelope]
        for axis, track in enumerate(tracks):
            if track:
                q[:, axis] += (side if axis == 0 else 1.)*weight*strand.hermite(track, t)

    # Regress displacements in physical length, never the positions of the tips.
    smooth = strand.smooth_rails(q-p, arc, 8. if front else 18.) - (q-p)
    smooth -= ss(68., 0., arc)[:, None]*smooth[0]
    smooth -= ss(68., 0., arc[-1]-arc)[:, None]*smooth[-1]
    if start:
        smooth *= ss(0., 35., d)[:, None]
    q += smooth
    angle = side*twist*np.sin(t[:-1]*np.pi*.92)*release[:-1]
    angle += side*roll*upper[:-1]*release[:-1]
    r = strand.transported(rings, p, q, roll=angle, epsilon=1.e-5)
    width = 1. if front else (1.09 if layer in ("silk", "glints") else .96)
    scale = 1. + (width + volume*upper[:-1] - 1.)*release[:-1]
    free = top[:-1] < hold
    rings[free] = (q[:-1, None] + r*scale[:, None, None])[free]
    tip[:] = q[-1]
    return p, q


def _guides(banks):
    locks, paths = {}, {}
    for layer, bank in banks.items():
        _, right, left = _BANKS[layer]
        if len(bank.locks) != right+left or any(m not in _RIMS for _, _, m in bank.sections):
            raise ValueError(f"Unexpected lock layout: {bank.obj.name}")
        for i, lock in enumerate(bank.locks):
            key = (layer, i, -1) if i < right else (layer, i-right, 1)
            locks[key] = lock

    def bend(key):
        if key not in paths:
            layer, j, side = key
            parent = _FORKS.get(layer, {}).get(j)
            if layer == "glints":
                parent = _WISPS[side].get(j, parent)
            support = bend((*parent, side)) if parent else None
            paths[key] = _release(key, *locks[key], support)
        return paths[key]

    for key in locks:
        bend(key)
    return locks


def _comb(key, rings, tip):
    """Ease through the shoulder, then settle every edge rail into the waist fan."""
    stops = _RAILS.get(key)
    volume = _VOLUME.get(key, _VOLUME.get(key[:2]))
    if stops is None and not volume:
        return
    p = np.vstack((rings.mean(axis=1), tip))
    q = p.copy()
    if stops:
        arc = way(p)
        curve = np.asarray(stops, float)
        q += strand.hermite(curve[:, 1:], arc, knots=arc[curve[:, 0].astype(int)], flat_ends=True)
    if volume:
        (top, crest, fall, end), (reach, depth, wide, thick) = volume
        amount = ss(top, crest, q[:, 2])*ss(end, fall, q[:, 2])
        q += amount[:, None]*(-np.sign(q[-1, 0])*reach, depth, 0.)
    r = strand.transported(rings, p, q)
    if key == ("outer", 7, 1):
        # Relieve the inside of this hook without clipping the final vertex.
        u = np.arange(len(rings))
        r *= (1. - .18*ss(47., 61., u)*ss(83., 67., u))[:, None, None]
    if volume:
        r *= 1. + amount[:-1, None, None]*(wide, thick, wide)
    rings[:] = q[:-1, None] + r
    tip[:] = q[-1]
    if stops is not None:
        u = np.arange(len(p), dtype=float)
        rails = np.concatenate((rings, np.broadcast_to(tip, (1, rings.shape[1], 3))))
        smoothed = strand.smooth_rails(rails, u, 3.9 if key in _BROAD else 2.5)
        weight = ss(0., 5., u)*ss(0., 5., u[-1]-u)*ss(1580., 1440., p[:, 2])
        rings += weight[:-1, None, None]*(smoothed[:-1]-rings)


def _root_contact(rows, keys, refine, surfaces, radius, bun):
    """Keep only the covered lip off the skull. Both ear cages bound the fit."""
    sign = 1. if rows[0, :, 0].mean() > 0. else -1.

    def offset(trees, axis):
        arc = way(rows.mean(axis=1))
        lift = strand.ray_lift(rows, trees, axis, rows[:, :, 2].min(axis=1) >= 1.42,
                                reach=.22, gap=.0005, grazing=.38, passes=8,
                                refine=refine, spread=(arc, .011, .85))
        return lift[:, None, None]*axis

    def temple(span):
        edge = radius - (.0075 if bun else .0045)
        inner = 1. - ss(0., span, abs(rows[:, :, 0])-edge)
        rows[:] += offset((surfaces["head"],), np.array([sign, 0., 0.]))*inner[:, :, None]

    if "head" in keys:
        temple(.014)
    near = {name.split(":")[0] for name in keys if name != "head"}
    if near:
        ears = [tree for name, tree in surfaces.items() if name.split(":")[0] in near]
        if bun:
            rows += offset(ears, np.array([0., 0., 1.]))
        else:
            back = np.array([-.268*sign, 1., 0.])
            rows += offset(ears, back/np.linalg.norm(back))
            if "head" in keys:
                temple(.011)


def _roots(head, meshes, side):
    skull = mesh_io.positions(head.data)
    radius = np.max(abs(skull[:, 0]))
    surfaces = {"head": mesh_io.surface_tree(skull, mesh_io.triangles(head.data))}
    for name in ("ear.L", "ear.R", *(n for n in meshes if n.startswith("gh_earring_"))):
        me = meshes[name].data
        faces = mesh_io.triangles(me)
        surfaces[name] = mesh_io.surface_tree(mesh_io.positions(me), faces)
        if name.startswith("ear.") and me.attributes.get("flat"):
            surfaces[name + ":flat"] = mesh_io.surface_tree(mesh_io.positions(me, "flat"), faces)

    # The side cage needs its actual warped quad diagonals for collision queries.
    # No other long bank has to go through the host before its final write.
    groom.write_mesh(side.obj.data, side.xyz, rest=False, rn=False)
    buns = _Bank(meshes["gh_buns"])
    reports = {}
    for bank in (buns, side):
        def adjust(rows, keys, refine):
            _root_contact(rows, keys, refine, surfaces, radius, bank is buns)

        xyz = bank.xyz.astype(float)
        q, report = strand.clear_sections(xyz, mesh_io.triangles(bank.obj.data), bank.sections,
                                          surfaces, adjust, fixed=xyz[:, 2] < 1.42, passes=3)
        moved = np.any(q != xyz, axis=1)
        report["max_change_mm"] = round(float(np.linalg.norm(q-xyz, axis=1).max())*1000., 4)
        report["lowest_edit_mm"] = round(float(xyz[moved, 2].min())*1000., 3) if moved.any() else None
        reports[bank.obj.name] = report
        bank.xyz = q
    if reports[buns.obj.name]["moved"]:
        groom.write_mesh(buns.obj.data, buns.xyz)
    return reports


def _rest_front(ctx, head, bank):
    """Undo only the scale inherited by each point in the standard pose.

    Use the same fitted bone pivots as frame_head and the seated chain falloff
    in the pose. Chest and hip shares are stationary in this coordinate frame.
    """
    bone = next(b for b in ctx.bones if b.name == "head")
    scale, pivot = placement.head_draft(head.data, bone.head, bone.tail)
    shares = {b.name: 1. - ss(0., .200, 1.535-b.head[2])
              for b in ctx.chain_bones() if b.name.startswith("hair_s")}
    total = np.zeros((len(bank.mm), 2))
    for name, ids, weights in next(s.weights for s in ctx.mesh_w if s.o == bank.obj):
        # Never silently treat a missing chain link as stationary chest weight.
        share = shares[name] if name.startswith("hair_s") else float(name == "head")
        total[ids] += np.asarray(weights)[:, None]*(1., share)
    if np.any(total[:, 0] <= 0.):
        raise ValueError("Unweighted face lock")
    frac = total[:, 1:] / total[:, :1]
    stretch = (scale-1.)*frac
    return (bank.mm + stretch*(np.asarray(pivot)*1000.)) / (1. + stretch)


def _front_locks(bank, surface):
    """Draft directly into the existing rings: the old paths only guide dye and skin."""
    patterns = {}
    for i, (rings, tip) in enumerate(bank.locks):
        k, side = i % len(_DRAPES), -1. if i < len(_DRAPES) else 1.
        # Share the undraped pattern, never the side-specific contact solution.
        key = k, rings.shape
        if key not in patterns:
            keys = np.asarray(_DRAPES[k], float)
            arc = way(keys[:, :3])
            t = np.linspace(0., arc[-1], len(rings)+1)
            x, y, z, width, depth, rake = strand.hermite(keys, t, knots=arc).T
            dx, dz = np.gradient(x), np.gradient(z)
            length = np.hypot(dx, dz)
            u, v = np.asarray(_RIMS[rings.shape[1]], float)
            w = width[:, None]*u
            patterns[key] = (x[:, None], y[:, None], z[:, None], rake[:, None],
                             (-dz/length)[:, None]*w, (dx/length)[:, None]*w, depth[:, None]*v)
        x, y, z, rake, across, rise, belly = patterns[key]
        xx = x + side*across
        zz = z + side*rise
        yy = y + rake*(xx-x) + belly
        p = np.stack((xx*side, yy, zz), axis=-1)

        # Seat each section as a whole against the final yoke and bodice.
        height = p[:, :, 2].mean(axis=1)
        gap = 5.4 + .65*ss(1258., 1226., height)
        delta = strand.seat_depth(p, surface, height <= 1427., gap,
                                  origin=-235., catch=60., retreat=80., pad=18., steps=11)
        center = p[:, :, 1].mean(axis=1)
        p[:, :, 1] += (strand.fair(center + delta*ss(1424., 1412., height), 9)-center)[:, None]
        if k == 1:
            turn = ss(1385., 1397., height)*ss(1443., 1429., height)
            p += (strand.fair(p, 9)-p)*turn[:, None, None]
            height = p[:, :, 2].mean(axis=1)
            lead = ss(1406., 1399., height)*ss(1385., 1397., height)
            p[:, :, 0] += side*.8*lead[:, None]
            p[:, :, 1] -= .6*lead[:, None]
        rings[:] = p[:-1]
        tip[:] = p[-1, 0]


def _underlock(r, side):
    # A thin return passes between the fringe and cheek, fading into the longer cut.
    g = np.array([[0, 64., -35., .8, .5], [3, 66., -34., 1.4, .63],
                  [7, 68., -34., 2.4, .8], [11, 70., -35.4, 3.6, .93],
                  [16, 72., -37.85, 4., .84], [21, 72., -37.8, 4.9, 1.3],
                  [25, 74., -35., 9.8, 1.75], [30, 71., -37., 13.8, 1.9]])
    u, v = np.asarray(_RIMS[6], float)
    t = np.arange(len(r))
    cx, cy, w, d = (strand.fair(np.interp(t, g[:, 0], col), 4) for col in g.T[1:])
    fade = (1.-ss(22., 31., t))[:, None]
    dx = w[:, None]*(u*side)
    r[:, :, 0] += ((cx[:, None]+dx)*side - r[:, :, 0])*fade
    r[:, :, 1] += (cy[:, None]+.73*dx+d[:, None]*v - r[:, :, 1])*fade
    r += (strand.fair(r, 6)-r)*(ss(17., 23., t)*ss(38., 31., t))[:, None, None]


def _temple(r, side, lift):
    x, y, z = np.moveaxis(r, 2, 0)
    if side < 0.:
        sweep = ss(69., 87., -x)*ss(1580., 1608., z)*ss(1648., 1620., z)
        y -= lift[:, None] + 20.*sweep
        return
    # Keep the spring seat, carrying the inner lip tangentially past the next leaf.
    mask = ss(70., 76., x)*ss(1605., 1617., z)*ss(1640., 1629., z)
    y -= lift[:, None]*(1.-.94*mask)
    weight = ss(1558., 1588., z)*ss(1653., 1633., z)
    right, left = x.max(axis=1)[:, None], x.min(axis=1)[:, None]
    span = right - left
    limit = np.interp(z, [1575,1585,1595,1605,1615,1625,1635,1649],
                      [79.,78.,77.3,74.8,72.5,69.8,67.,64.])
    dx = (right-x)*weight*np.clip((limit-left)/span, 0., .75)
    y += dx*(np.ptp(y, axis=1)[:, None]/span)
    x += dx
    y -= .65*ss(1581., 1593., z)*ss(1613., 1604., z)
    y += 1.4*ss(1610., 1619., z)*ss(1633., 1628., z)*ss(71., 77., x)


def _cheek_volume(r, tip, k):
    z = r[:, :, 2].mean(axis=1)
    if k < 2:
        a, b, c, d, passes = ((1594., 1576., 1542., 1555., 12), (1584., 1576., 1556., 1564., 4))[k]
        r += (strand.fair(r, passes)-r)*(ss(a, b, z)*ss(c, d, z))[:, None, None]
    # Thicken about the two edge chords without changing the frontal outline.
    j, depth = (3, .5) if k == 2 else (8, 2.2)
    y = r[:, :, 1]
    chord = np.concatenate((np.linspace(y[:, 0], y[:, j], j+1, axis=1),
                            np.linspace(y[:, j], y[:, 0], r.shape[1]-j+1, axis=1)[:, 1:-1]), axis=1)
    fall = ss(1540., 1508., z)[:, None]
    y += .27*fall*(y-chord)
    y += depth*fall
    tip[1] += depth*ss(1540., 1508., tip[2])


def _curls(bank, crown, fringe):
    if len(bank.locks) != 10:
        raise ValueError("Expected five cheek returns per side")
    for i, (r, tip) in enumerate(bank.locks):
        k, side = i % 5, -1. if i < 5 else 1.
        if k <= 2:
            _cheek_volume(r, tip, k)
        if k == 2:
            _underlock(r, side)
            continue
        axis = np.array([side, 0., 0.] if k >= 3 else [0., -1., 0.])
        obstacles = (crown,) if k >= 3 else (crown, fringe)
        lift = strand.ray_lift(r, obstacles, axis, r[:, :, 2].max(axis=1) >= 1567.,
                               reach=175., gap=.52, grazing=.28, passes=20)
        lift = strand.fair(lift, 2)
        if k >= 3:
            r += lift[:, None, None]*axis
            if i == 9:
                crest = ss(1590., 1612., r[:, :, 2])
                r[:, :, 0] += 3.8*crest
                r[:, :, 1] += 1.2*crest
        elif k == 0:
            _temple(r, side, lift)
        else:
            z = r.mean(axis=1)[:, 2]
            if side > 0.:
                ripple = 18.*ss(1639., 1680., z)
            else:
                ripple = np.interp(z, [1550,1575,1610,1630,1640,1650,1660,1670,1680,1690],
                                   [0.,1.8,2.2,2.2,3.3,7.,12.,16.,18.,20.])
            r[:, :, 1] -= np.maximum(lift, strand.fair(ripple, 2))[:, None]
            if side < 0.:
                r[:, :, 1] -= 4.*ss(1573., 1598., z)[:, None]*ss(1642., 1624., z)[:, None]


def _glaze(bank, front):
    """Bake the shoulder and tip colours on the released arc, before final seating."""
    z0, z = bank.xyz[:, 2], bank.mm[:, 2]
    u, seed, remaining = bank.ha.T
    warm = ss(.39+.15*seed, .96, u)
    pearl = .46*ss(1390., 1130., z)*ss(940., 1230., z)
    pearl *= .44 + .56*np.sin(8.*u + seed*7.)**2
    cover = ss(1.406, 1.252, z0)*(.22 + .24*warm)
    if front:
        warm = ss(.162, .018, remaining)
        cover *= .69*ss(1.35, 1.28, z0)
    else:
        arc = ss(1.406, 1.282, z0)*ss(1000., 1210., z)
        slope = np.clip((bank.mm[:, 1]-125.)/220., 0., 1.)
        glint = .5 + .5*np.sin(9.*u + 7.*seed - 1.4*slope)
        rim = np.empty(len(u), np.float32)
        bank.obj.data.attributes["ph"].data.foreach_get("value", rim)
        ridge = ss(1.2, .17, abs(rim))
        pearl = np.clip(pearl + arc*(.12 + .35*ridge)*glint, 0., .78)
        warm = warm + arc*(1.-warm)*(.12 + .29*(1.-glint) + .13*(1.-ridge))
        cover += arc*(.13 + .085*ridge + .035*slope)
    held = z0 >= (1.35 if front else 1.42)
    data = np.column_stack((cover, warm, pearl))
    data[held] = 0.
    hair_dye.point_field(bank.obj.data, "v8_wave", data)
    return held


def _sky_field(mesh):
    # Only the two cap meshes need the position-dependent bounce attribute.
    _, y, z = (1000.*mesh_io.vertex_field(mesh, "co").reshape(-1, 3)).T
    u, seed, _ = mesh_io.positions(mesh, "ha").astype(np.float32).T
    rose = ss(1320.-80.*seed, 890.+120.*seed, z)
    hue = ss(920., 1160., z)*ss(1590., 1210., z)
    cool = hue*(.13+.24*np.cos(9.*u+8.*seed)**2)
    mass = .91 + .07*np.sin(7.*u - 16.*seed)
    mass *= .93*ss(-15., 56., y)
    hair_dye.point_field(mesh, "v8_sky", np.column_stack((mass, rose, cool)))


def _colour(layer, mode):
    if mode == "cap":
        bloom, rose, cool = layer.field("v8_sky")
    else:
        cover, rose, cool = layer.field("v8_wave")
        layer.wash(cover, rose, _GLAZE, cool=cool)
        if mode == "front":
            return
        _, seed, remaining = layer.field("ha")
        bloom = .86 + .08*seed
        rose = layer.net.max(rose, .78*layer.net.step(remaining, .40, .08))
        cool = cool*.62
    layer.wash(bloom, rose, _SKY, cool=cool)
    layer.damp(bloom, (("CastScale", .48), ("DeepScale", .43)))


def fit(ctx, head, objects, part_crown):
    """After the portrait and costume, before binding. Never move a support mesh."""
    if not NATIVE:
        raise RuntimeError("Draping hair requires the native host")
    meshes = {o.name: o for o in objects if o.type == "MESH"}
    banks = {layer: _Bank(meshes[name]) for layer, (name, _, _) in _BANKS.items()}
    curls = _Bank(meshes["gh_curls"])
    if any(bank.obj.data.attributes.get("v8_wave") for bank in banks.values()):
        raise ValueError("The hair cages have already been dressed")
    locks = _guides(banks)
    for layer, bank in banks.items():
        held = _glaze(bank, layer == "locks")
        if layer != "locks":
            # Preserve the cage precision that determines the downstream tangents.
            bank.xyz[~held] = bank.mm[~held]*.001

    contacts = _roots(head, meshes, banks["side"])
    parting = part_crown(meshes)
    for layer, bank in banks.items():
        if layer != "locks":
            bank.mm[:] = bank.xyz.astype(float)*1000.
    for key, (rings, tip) in locks.items():
        if key[0] != "locks":
            _comb(key, rings, tip)

    def surface(*names):
        return strand.joined_surface((meshes[n].data for n in names), scale=1000.)

    front = banks["locks"]
    bodice = surface("gem_body_torso", "gm_top_halter", "gm_top_lozenge", "gm_top_sash", "gm_top_collar")
    _front_locks(front, bodice)
    front.mm[:] = _rest_front(ctx, head, front)
    _curls(curls, surface("gh_crown"), surface("gh_fringe", "gh_fringe_fine", "gh_fringe_light"))
    groom.write_mesh(curls.obj.data, curls.mm*.001)

    copies = {}
    for layer, bank in banks.items():
        local = layer == "locks"
        groom.write_mesh(bank.obj.data, bank.mm*.001, rest=local, rn=local)
        mode = "front" if local else "rear"
        hair_dye.coat(bank.obj, copies, "GEMINI_HAIR_", lambda dye: _colour(dye, mode), mode=mode)
    for name in ("gh_crown", "gh_buns"):
        obj = meshes[name]
        _sky_field(obj.data)
        hair_dye.coat(obj, copies, "GEMINI_HAIR_", lambda dye: _colour(dye, "cap"), mode="cap")
    return dict(roots=contacts, parting=parting, banks={k: len(b.locks) for k, b in banks.items()},
                cheek_locks=len(curls.locks), materials=len(copies))
