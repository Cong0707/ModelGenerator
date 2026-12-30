"""Ivory maid band and pleated crown. All drafting distances are unscaled head millimetres."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy import cos, exp, pi, sin

from . import headsilk

if TYPE_CHECKING:
    from common.kinds import F64
    from common.rig import Ctx


def _arch(a: F64) -> tuple[F64, F64]:
    """Outer seat and transverse grain. Use the arch normal, not a ray from the skull."""
    s, c = sin(a), cos(a)
    x = (95. - 3.*c*c)*s
    y = 9. - 22.*c + .74*c*s*s
    z = 1582. + c*(127. + 15.*s*s)
    dx = c*(92. + 9.*s*s)
    dz = -s*(97. + 45.*s*s)
    n = np.stack((-dz, np.zeros_like(a), dx), -1)
    return np.stack((x, y, z), -1), n / np.hypot(dx, dz)[..., None]


def _band(ctx: Ctx, fabric: headsilk.Silk) -> None:
    a = np.linspace(-pi/2., pi/2., 141)[:, None]
    q = np.linspace(-1., 1., 17)[None, :]
    anchor, normal = _arch(a)
    # The bias binding sits broad across the part and narrows above the ties.
    # Its front edge is lower than the back; the facing turns under the hair.
    crown = cos(a)**2
    bulk = 5.4 + 1.55*crown + .78*sin(2.*a)**2*crown
    depth = -(4.65 + 2.68*crown)*q
    roll = .52*exp(-((q - .77)/.14)**2) - .58*q*q - 1.91*q*crown
    roll -= .46*exp(-((q - .47)/.18)**2) + .58*crown
    grid = anchor + normal*(roll - bulk*.5)[..., None]
    grid[..., 1] += depth
    piping = (.16 + .27*exp(-((q - .46)/.22)**2)) * (1. - .24*crown)
    headsilk.sew(ctx, "tide_cap_bias", fabric, grid, bulk, line=.56, direction=normal,
                 steps=8, pressed=piping)


def _frill(ctx: Ctx, fabric: headsilk.Silk) -> None:
    from common.gathers import Gathers

    # One continuous cut, tight at the ears. The broad central fans alternate
    # with short returns; angles over a right angle really turn underneath.
    cuts = np.array([6.3, 9.8, 7.2, 10.8, 6.7, 12.7, 9.3, 12.2, 7.4, 14.2,
                     8.9, 12.7, 7.2, 11.8, 8.1, 11.4, 6.3, 9.8, 6.3])
    grain = np.r_[0., np.cumsum(cuts)]
    edges = 3.075*(grain/grain[-1] - .5)
    turns = np.array([81., 99., 92., 102., 94., 87., 103., 92., 98., 104.,
                      89., 102., 96., 90., 105., 94., 99., 88., 80.])
    bias = np.array([.04, -.08, .13, -.13, .055, .14, -.071, .042, -.084, .081,
                     -.05, .075, -.13, .088, -.043, -.087, .105, -.075, .015])
    paper = Gathers(edges, 24, turns, root=26., power=.62, shear=bias, endpoint=True)
    lift = paper.smooth(np.array([.69, 1.01, .82, 1.06, .85, 1.13, .96, 1.16, .88, 1.12,
                                  .89, 1.10, .86, 1.13, .87, 1.08, .82, .99, .68]))
    release = np.r_[0., .045, np.linspace(.12, .88, 13), .925, .961, .985, 1.]

    def section(t: float, a: F64, ridge: F64) -> tuple[F64, F64]:
        # At the seam the cloth is pressed nearly flat. A travelling secondary
        # flute softens before the hem; it never breaks the upper silhouette.
        top = cos(a)**2
        drop = (.73 + .27*ridge)*(14.2 + 9.6*top)*lift
        h = t*drop - 1.73 + .24*exp(-((t - .95)/.047)**2)
        swell = (.95 + .09*sin(8.*a + .2))*(5.6 + 2.47*top)
        bloom = (2.*ridge - 1.)*(.10 + .90*t**.85)*swell
        flute = sin(4*pi*paper.grain + a - .89*t)*sin(pi*t)*(1. - t)
        depth = .32 + 3.15*t - bloom + 1.48*flute + .87*sin(4.2*a)*t
        return h, depth

    def place(a: F64, h: F64, depth: F64) -> F64:
        seat, n = _arch(a)
        points = seat + n*h[:, None]
        points[:, 1] += depth
        return points

    pleats = paper.loft(release, section, place)
    grid = pleats.points.transpose(1, 0, 2)
    # A valley projects wider as the cloth opens. Draft the dart in grain
    # coordinates: a broad foot pressed into the binding, then a fine tip.
    # On the reverse it is the other half of the very same fold that recedes.
    t = release[None, :]
    phase = paper.grain[:, None]

    def tuck(grain: F64) -> F64:
        centre = np.floor(grain + .5)
        reach = .84 + .12*sin(2.63*centre + .72)
        drift = .041*sin(3.5*centre + .36)*sin(pi*t)
        distance = grain - centre - drift
        width = .019 + (.191 + .028*cos(1.57*centre))*(1. - t)**1.38
        shadow = exp(-(abs(distance)/width)**2.6) * np.clip((reach - t)*4.9, 0., 1.)
        # A shallower crease on the flank dies away before the high turn.
        flank = .26 + .036*sin(2.1*phase) - .12*t
        glint = exp(-((distance - flank)/.074)**2 - ((t - .24)/.28)**2)
        return .96*shadow + .38*glint + .09*(1. - t)**3

    headsilk.sew(ctx, "tide_cap_frill", fabric, grid, .74, reverse=True,
                 line=.61, pressed=tuck(phase), under=tuck(phase + .5))


def build(ctx: Ctx) -> None:
    pearl, blue = headsilk.fabrics()
    _band(ctx, pearl)
    _frill(ctx, pearl)
    headsilk.ties(ctx, pearl, blue)
