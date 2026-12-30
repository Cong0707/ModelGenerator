"""Water iris and crosier. Motifs in mm, measured up from the finished hem."""
from __future__ import annotations

import numpy as np


# Shadows in the laid yarn, its body and the crest of the twist (sRGB).
_STALK = ("#A56851", "#E6BB98", "#FFE4BC")
_BLADE = ("#A86751", "#EBC29C", "#FFEAC5")
_CALYX = ("#995B49", "#DCA884", "#FFE2B4")


class _Spray:
    """Work in the plane of the cloth; reflect the lay of the stitches too."""

    def __init__(self, sheet, x, y, hand, scale=1.):
        self.sheet, self.x, self.y = sheet, x, y
        self.hand, self.scale = hand, scale

    def twig(self, width, *points, taper=.38):
        p = np.asarray(points) * (self.hand * self.scale, self.scale) + (self.x, self.y)
        self.sheet.cord(p * .001, width * self.scale * .001, _STALK, pitch=.00123,
                        lean=self.hand, taper=taper, n=6)

    def leaf(self, x, y, angle, length, width, bend, *, cup=False):
        r = .001 * self.scale
        self.sheet.satin((self.x + self.hand*x*self.scale)*.001, (self.y + y*self.scale)*.001,
                         angle if self.hand == 1 else 180. - angle, length*r, width*r,
                         _CALYX if cup else _BLADE, bend=self.hand*bend,
                         up=(1.36, .67, .56) if cup else (1.05, .86, .54),
                         lo=(1.55, .59, .45) if cup else (1.28, .92, .45),
                         vein=not cup and width > 4., phi=51 if cup else 38,
                         pitch=.00079 if cup else .0009, lift=.00069, metal=1.)

    def bud(self, x, y, radius):
        self.sheet.knot((self.x + self.hand*x*self.scale)*.001, (self.y + y*self.scale)*.001,
                        radius * self.scale * .001, _BLADE)


def _iris(s, slender):
    """The open corolla forks into scooped petals; a second one is still furled."""
    stalk, leaf = s.twig, s.leaf
    if slender:
        stalk(1.6, (47, 24), (52, 30), (55, 40), (54, 56), (57, 65))
        leaf(54, 36, 134, 14, 5, -.36, cup=True)
        leaf(55, 41, 56, 19, 6, -.29)
        leaf(54, 48, 123, 15, 5.5, -.11)
        leaf(54, 54, 69, 17, 5, -.21, cup=True)
        leaf(56, 62, 88, 13, 6.2, .18)
    else:
        stalk(1.65, (43, 22), (52, 28), (56, 36), (56, 49), (54, 59))
        leaf(55, 35, 109, 18.5, 9.3, .80, cup=True)
        leaf(56, 37, 66, 18.7, 9.4, -.84, cup=True)
        leaf(56, 43, 113, 15, 4.8, .29)
        leaf(56, 46, 61, 14, 4.4, -.26)
        leaf(55, 52, 100, 20, 9., -.31)
        s.bud(55.5, 35, 1.36)


def _scroll(s, slender):
    """From a low knot to the saddle and down again. Keep sky between the tendrils."""
    stalk, leaf = s.twig, s.leaf
    stalk(1.65, (0, 0), (16, 4), (31, 13), (46, 24), (60, 29), (82, 30),
          (105, 25), (126, 16), (146, 7), (163, 5), (178, 10), taper=.18)
    _iris(s, slender)
    # A smaller stem rising from the crevice and turning back on itself.
    stalk(1.28, (7, 1.5), (18, 9), (24, 19), (23, 31), (19, 37))
    leaf(17, 8, 117, 10, 4.3, .36)
    leaf(23, 16, 61, 13.5, 5, -.31, cup=True)
    leaf(24, 23, 136, 11.5, 4.9, .11)
    leaf(23, 30, 113, 14, 5.7, .27, cup=True)
    s.bud(15.5, 43., 1.)
    # A pair of curling barbs below the flower, against the run of the vine.
    stalk(1.06, (69, 30), (58, 28), (51, 22), (50, 15), (46, 11))
    leaf(52, 24, -110, 15., 5., .47)
    leaf(50, 16, -130, 11., 4.1, -.24)
    leaf(74, 30.4, -30, 14., 4.4, -.24)
    stalk(1.3, (80, 30), (94, 32), (105, 39), (108, 47), (105, 53),
          (98, 54), (94, 49), (96, 45), (98, 44.4), taper=.36)
    leaf(94.5, 49.5, -82, 6.5, 4.3, .81, cup=True)
    leaf(88, 30.7, 68, 12.3, 4, .44)
    leaf(97, 33.5, 11, 14.5, 5.2, -.27)
    if slender:
        stalk(1.21, (111, 23), (123, 22), (134, 25), (140, 32), (141, 40))
        leaf(128, 22.7, 95, 10., 4., .24)
        leaf(137, 27, 31, 14.2, 5., -.43, cup=True)
        leaf(140, 33, 126, 13., 4.2, -.19)
        leaf(141, 39, 85, 14, 6, -.26)
    else:
        stalk(1.29, (114, 21), (128, 23), (139, 31), (145, 35), (153, 36))
        leaf(124, 21.6, 58, 12., 4.1, .3)
        leaf(134, 26.4, 14, 13., 5., -.24)
        leaf(139, 31, 68, 13., 4.8, .28, cup=True)
        leaf(147, 35.7, 14, 14., 5.3, -.27)
    leaf(103, 25.4, -33, 13., 4.8, -.55, cup=True)
    leaf(147, 6.8, 54, 13., 3.8, -.33)
    leaf(163, 5, 40, 10., 3.3, .33)


def _brocade(sheet):
    # Each side is 890 mm flat. The two winding courses start at the mitres and
    # meet beneath a narrow bud on the outer hip; no severed repeat at a slit.
    for hand, edge in ((1, 12.5), (-1, 877.5)):
        _scroll(_Spray(sheet, edge, 38., hand), hand < 0)
        _scroll(_Spray(sheet, edge + hand * 178., 48., hand, .91), hand > 0)
        t = _Spray(sheet, edge + hand * (178. + 178. * .91), 57.1, hand)
        t.twig(1.45, (0, 0), (15, 9), (32, 12), (48, 8), (66, -4), (80, -10), (92.52, -11), taper=.11)
        t.twig(1.2, (16, 9), (23, 17), (24, 25), (21, 31))
        t.leaf(18, 11, 141, 12.5, 4., -.15)
        t.leaf(24, 21, 65, 12., 4., -.39)
        t.leaf(23, 27, 110, 17., 6., .35, cup=True)
        t.leaf(33, 11.5, -26, 15., 4.8, -.53)
        t.leaf(49, 7.6, 22, 14., 4., .28)
        t.twig(1.2, (67, -4.4), (75, -2), (78, 5), (76, 10), (71, 10), (69, 7), (71, 6))
        t.bud(71, 6, 1.35)
        t.leaf(82, -10.5, 45, 10., 3.6, .35)
    s = _Spray(sheet, 445., 46., 1)
    s.twig(1.32, (0, 0), (1, 11), (-1, 18), (0, 25))
    s.leaf(1, 11, 60, 13., 4.6, -.23)
    s.leaf(.2, 13.7, 125, 15., 5.7, .32, cup=True)
    s.leaf(-1, 20, 84, 17., 6.6, .22)


def _satin(sheet, half):
    # Shorter rear opening omits the outer branch rather than crushing the leaves.
    for hand in (-1, 1):
        s = _Spray(sheet, 0., 0., hand)
        s.twig(1.19, (0, 53), (16, 58), (37, 64), (58, 62), (74, 55), (90, 54),
               (106, 63), (121, 70), (135, 71), (149, 67), taper=.1)
        s.twig(.86, (12, 56.4), (21, 55), (29, 50), (41, 49), (48, 52), (48, 56), (44, 57))
        s.leaf(17, 58, 15, 11.5, 4.5, .41, cup=True)
        s.leaf(22, 54.5, -17, 11., 4.3, -.32)
        s.bud(44., 57., 1.23)
        s.twig(1.23, (53, 63), (63, 67), (69, 75), (70, 85))
        s.leaf(59, 64.5, 115, 12., 4.3, .39)
        s.leaf(67, 71, 40, 13., 5.4, -.29, cup=True)
        s.leaf(69, 75, 106, 12., 4.3, .14)
        s.leaf(70, 81, 84, 11., 4.1, -.35)
        s.leaf(79, 54, -38, 10., 4., -.3)
        s.twig(.93, (91, 54.6), (103, 53), (113, 57), (116, 63), (113, 70), (106, 72), (102, 68))
        s.leaf(104, 53, 23, 10., 3.2, -.34)
        s.leaf(114, 59, -22, 11., 4., -.21, cup=True)
        s.leaf(120, 70, 69, 14., 5., .29)
        s.leaf(136, 71, 42, 12., 4.2, -.29)
        if half > 170.:
            s.twig(1.15, (149, 67), (164, 57), (175, 54), (189, 55), (204, 61), (half, 62))
            s.twig(1.25, (158, 61), (164, 69), (166, 80), (164, 87))
            s.leaf(164, 68, 125, 12.5, 4.9, .47, cup=True)
            s.leaf(166, 76, 42, 14., 4.7, -.11)
            s.leaf(165, 82, 103, 14., 5.1, -.13)
            s.leaf(187, 54.5, 54, 12., 4.2, .18)
            s.bud(187, 70, 1.18)
        s.twig(1.31, (0, 40), (0, 49), (3, 56), (10, 66))
        s.leaf(1.5, 52, 120, 12., 5.7, .47, cup=True)
        s.leaf(6, 61, 61, 13., 5., -.27)
    centre = _Spray(sheet, 0., 0., 1)
    centre.twig(1.18, (0, 49), (0, 66))
    centre.leaf(0, 61, 90, 20., 7., 0.)


def borders(kind, width, rows, drop):
    """Yield only the embroidered patches, in atlas-column order even across U=0."""
    from common.stitch import Sheet

    satin = kind == "satin"
    dx = (2430. if satin else 890.) / width
    n = int((103. if satin else 124.) * rows / drop) + 1
    # Sheet takes descending physical heights. The caller reverses these rows
    # once when writing V=1 at the top of the PNG.
    ys = (np.arange(n)[::-1] + .5) * (.001 * drop / rows)
    if satin:
        for middle, half in ((width//2, 219.), (0, 149.)):
            count = int((half + 4.) / dx) + 1
            s = Sheet(2*count, n, -count*dx*.001, dx*.001, ys, seed=43+middle)
            _satin(s, half)
            yield np.arange(middle-count, middle+count) % width, s
    else:
        s = Sheet(width, n, 0., dx*.001, ys, seed=51)
        _brocade(s)
        yield slice(None), s
