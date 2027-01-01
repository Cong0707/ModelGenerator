"""Pearl hosiery: one continuous toe pocket, biased sole, heel turn and folded rib welt."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from common.catmull import smoothstep as ease
from common.legs_v8 import shin_section
from common.top_geo import gnorm, unit
from .footwear import Cut


# Heel and dorsal meridians travel independently. The toe seam runs towards the
# smaller toes; the inside waist lifts earlier than the outer bearing edge.
# lateral centre, radius, front y/z, underside or heel y/z, transverse bias
_STATIONS = (
    (47.7,  3.6, -123.6, 32.7, -123.4,  29.1,  .0),
    (47.7, 12.8, -121.7, 37.4, -121.5,  24.0,  .3),
    (48.3, 23.8, -117.2, 40.5, -116.5,  19.3, 1.8),
    (49.6, 30.5, -108.6, 42.2, -107.6,  16.7, 3.2),
    (50.4, 34.7,  -93.5, 46.1,  -91.3,  15.6, 2.6),
    (51.1, 36.4,  -75.8, 52.8,  -71.5,  15.5, 1.4),
    (51.5, 35.9,  -61.6, 58.1,  -49.0,  18.8,  .7),
    (52.8, 32.0,  -52.1, 64.6,  -30.9,  30.6,  .0),
    (52.4, 29.0,  -46.1, 74.7,   -7.2,  48.2,  .0),
    (50.7, 28.9,  -40.4, 86.4,   18.4,  57.2,  .0),
    (49.1, 29.0,  -35.5, 97.7,   40.2,  62.1,  .0),
    (48.3, 28.9,  -30.6,108.6,   52.7,  73.5,  .0),
    (48.1, 28.8,  -24.9,120.8,   55.9,  89.2,  .0),
    (48.0, 28.2,  -19.1,133.3,   52.7, 110.5,  .0),
    (48.1, 26.3,  -14.4,147.9,   48.7, 138.0,  .0),
    (48.5, 25.7,  -13.0,163.0,   47.2, 163.0,  .0),
    (48.8, 25.9,  -12.9,180.0,   47.1, 180.0,  .0),
)
_RAIL = CubicSpline(np.arange(len(_STATIONS)), _STATIONS)


def pocket(s, a):
    s, a = np.broadcast_arrays(s, a)
    axis, breadth, front, high, back, low, bias = np.moveaxis(_RAIL(s), -1, 0)
    u, v = np.sin(a), np.cos(a)
    mid = np.exp(-((s - 7.85)/1.38)**2)
    flat = ease(1., 4., s) * ease(9., 6., s)
    t = .5 - .5*v*(1. + .24*flat*u*u)
    x = axis + breadth*u*(1. + .11*flat*v*v) + 2.4*mid*np.maximum(-u, 0.)**3
    y = front + t*(back-front) + bias*u
    z = high + t*(low-high) + 3.6*mid*t*(1.-u) - 1.2*flat*u
    # 踝内外两处受力点错峰；隆起后再回到同一条胫骨轴，不挪动脚或鞋跟。
    ankle = (s - 13.85 + .31*u) / .65
    x += 1.78*u**5*np.exp(-ankle**2)
    # 脚背偏斜的短褶收进跟腱两侧，不绕整圈做成袜箍。
    flex = s - .43*u + .23*u*u
    ridge = (1.15*np.exp(-((flex-12.62)/.24)**2) - .58*np.exp(-((flex-12.99)/.20)**2)
             + .65*np.exp(-((flex-13.44)/.29)**2)) * np.maximum(v, 0.)**2
    tendon = ease(11.8, 13.4, s) * ease(15.8, 14., s) * np.maximum(-v, 0.)**4
    return np.stack((x - 5.6*tendon*u, y - ridge, z), axis=-1)


def outside(s, a, allowance):
    """Offset measured in the local normal, rather than vertically above the instep."""
    p = pocket(s, a)
    du = pocket(s, a+.001) - pocket(s, a-.001)
    dv = pocket(s+.001, a) - pocket(s-.001, a)
    return p + np.asarray(allowance)[..., None] * unit(np.cross(du, dv))


def stocking(last):
    from common.footfit import _shaft

    n = 112
    a = np.arange(n) * (2.*np.pi/n)
    # 密针绕过斜向受力褶，再用三行缓慢接回公模小腿。
    rows = np.r_[np.linspace(0., 11., 56), np.linspace(11.1, 15.5, 45)]
    instep = pocket(rows[:, None], a)
    # Project the original calf stations through the *same* lift as the naked leg.
    # Ease the extra ray-cast allowance out above the footfit core, below the cuff.
    heights = np.r_[np.arange(136., 378., 5.), 382., 385., 387., 388., 389., 390.,
                    392., 394., 399., 405., 411., 417., 422., 425., 427., 428.]
    calf = shin_section(heights, n, 1)
    calf = _shaft(last, calf.reshape(-1, 3), 1).reshape(calf.shape)
    calf = np.roll(calf, n//4, axis=1)
    z = calf[..., 2]
    rib = ease(389., 394., z)*ease(428., 426., z)
    course = np.cos(28.*a - .008*(z-390.))
    loft = (2.4 + 2.45*ease(298., 230., z) - 1.05*ease(209., 162., z)
            + .72*ease(388., 390., z) + .32*course*rib + .33*np.exp(-((z-391.)/1.15)**2))
    # 小腿渐放处的侧向张力：边缘舒展，跟腱仍收窄。
    ease_out = 1.25*ease(178., 241., z)*ease(322., 257., z)
    calf[..., 0] += (loft + ease_out*np.sin(a)**2) * np.sin(a)
    calf[..., 1] -= loft * np.cos(a)
    outer = np.concatenate((instep, calf))
    normal = gnorm(outer, cu=True)
    thick = .86 + .49*ease(387., 391., outer[..., 2])
    inner = outer - thick[..., None]*normal
    cuff = outer[-1] - .5*thick[-1, :, None]*normal[-1]
    roll = [cuff + .675*(normal[-1]*np.cos(q) + np.array([0., 0., np.sin(q)]))
            for q in np.pi*np.array([.20, .50, .80])]
    fabric = np.concatenate((outer, roll, inner[::-1]))
    # The toe-closing course and the turned welt have a denser yarn.
    kind = ((fabric[:-1, :, 2] > 389.) | (fabric[:-1, :, 1] < -121.)).astype(int)
    taper = np.r_[ease(54., 95., outer[..., 2]), np.full((3,n), .78), np.zeros((len(inner), n))]
    sock = Cut("sock_silk", "sock rib", .00150, "#5D506B")
    sock.add(fabric, kind, taper=taper)
    return sock
