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
    # Extend the facing towards the back comb, leaving the front hairline
    # fixed. The added breadth carries the rearward lean of the standing lace.
    depth = -(4.65 + 2.68*crown)*q + (1.4 + 1.25*crown)*(1. - q)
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
    cuts = np.array([6.2, 8.6, 7.4, 11.7, 8.1, 13.1, 10.8, 8.7, 14.6,
                     8.9, 12.8, 9.1, 11.6, 7.7, 10.3, 8.8, 6.1])
    grain = np.r_[0., np.cumsum(cuts)]
    edges = 3.075*(grain/grain[-1] - .5)
    turns = np.array([77., 94., 85., 101., 95., 100., 90., 98., 103.,
                      89., 99., 94., 101., 84., 96., 93., 78.])
    bias = np.array([.03, -.11, .09, -.15, .08, .12, -.14, -.06, .12,
                     -.13, .06, -.09, .12, -.07, .12, -.08, .02])
    paper = Gathers(edges, 24, turns, root=23., power=.68, shear=bias, endpoint=True)
    lift = paper.smooth(np.array([.68, .98, .86, 1.08, .87, 1.12, 1.02, .90, 1.13,
                                  .92, 1.10, .96, 1.14, .86, 1.03, .92, .67]))
    # Open the returns in depth as well as height. Two neighbouring fans
    # should not always face the same way, even where they share a crest.
    lean = paper.smooth(np.array([.0, .6, -.2, 1.2, -.4, 1., -.8, .5, 1.6,
                                  .2, -.9, .6, 1.3, -.1, .7, .3, .0]))
    release = np.r_[0., .045, np.linspace(.12, .88, 13), .925, .961, .985, 1.]

    def section(t: float, a: F64, ridge: F64) -> tuple[F64, F64]:
        # At the seam the cloth is pressed nearly flat. A travelling secondary
        # flute softens before the hem; it never breaks the upper silhouette.
        top = cos(a)**2
        drop = (.78 + .22*ridge)*(15.9 + 9.9*top)*lift
        h = t*drop - 1.42 + .15*exp(-((t - .93)/.08)**2)
        h += 1.07*exp(-top/.058)*(1. - t)**3
        # The lip starts to turn back before the high edge. The narrow foot
        # still fits between both edges of the bias strip at the ear knot.
        swell = (1. + .09*sin(7.*a + .2))*(8.2 + 3.64*top)*lift**.55
        bloom = (2.*ridge - 1.)*(.058 + .942*t**.93)*swell
        flute = sin(4*pi*paper.grain + 1.3*a - 1.04*t)*sin(pi*t)*(1. - t)
        # At each end the ear knot gathers the last fan back to the seat.
        pinch = 1. - .32*exp(-top/.042)
        drift = (5.2 + 3.7*top + 2.1*lean)*t + 1.65*sin(pi*t)
        depth = .32 + pinch*(drift + 1.92*flute - bloom - 1.7*ridge*t**5)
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
        reach = .82 + .14*sin(2.63*centre + .72)
        drift = .068*sin(3.5*centre + .36)*sin(pi*t)
        distance = grain - centre - drift
        width = .014 + (.212 + .04*cos(1.57*centre))*(1. - t)**1.26
        shadow = exp(-(abs(distance)/width)**2.6) * np.clip((reach - t)*4.9, 0., 1.)
        # A shallower crease on the flank dies away before the high turn.
        flank = .32 + .042*sin(2.1*phase) - .26*t
        dart = exp(-((distance - flank)/.086)**2 - ((t - .26)/.30)**2)
        return .92*shadow + .52*dart + .11*(1. - t)**3

    hem = .72 + .16*exp(-((t - .96)/.052)**2)
    headsilk.sew(ctx, "tide_cap_frill", fabric, grid, hem, reverse=True,
                 line=.61, pressed=tuck(phase), under=tuck(phase + .5))


def build(ctx: Ctx) -> None:
    pearl, blue = headsilk.fabrics()
    _band(ctx, pearl)
    _frill(ctx, pearl)
    headsilk.ties(ctx, pearl, blue)
