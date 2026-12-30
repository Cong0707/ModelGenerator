"""Round last, saddle, welt and block heel. The open throat follows the stocking, not an ellipse."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from common.catmull import smoothstep as ease
from common.top_geo import unit
from . import hosiery
from .footwear import Cut


_ANGLE = np.arange(144)*(2.*np.pi/144)
_FOOTPRINT = CubicSpline(
    (-134., -126., -112., -91., -72., -52., -32., -12., 8., 28., 46., 56., 61.),
    ((49., 61.), (49., 60.), (49.5, 55.9), (50.4, 49.), (51., 44.6), (51.8, 40.4),
     (52.2, 36.), (50.1, 34.4), (48.7, 37.7), (48.3, 43.), (48., 50.5),
     (48., 56.3), (48., 58.)),
)
_SEAT = PchipInterpolator(
    (-137., -124., -108., -92., -70., -57., -46., -34., -17., 0., 20., 40., 64.),
    (17.9, 15.4, 13., 12.45, 12.45, 13.3, 15.8, 22.6, 35.1, 45.8, 52.3, 54.1, 55.1),
)


def _bottom(a, extra=0.):
    # Allocate extra arc to the toe fan, taper the waist, then widen for the heel seat.
    t = .5 - .5*np.cos(a)
    f = t + .55*t*(1.-t)
    y = -134. + 195.*f
    x, w = np.moveaxis(_FOOTPRINT(y), -1, 0)
    x += 2.*np.sqrt(f*(1.-f))*np.sign(np.sin(a))*w
    x += extra*np.sin(a)
    y -= extra*np.cos(a)
    return np.stack((x, y, _SEAT(y)), -1)


def _mouth(a):
    # Three registries: low tongue, medial/lateral scoop, the high backseam.
    s = 4.55 + 4.5*(1.-np.cos(a))
    u = a + .30*np.sin(2.*a) + .19*np.sin(a)
    return hosiery.outside(s, u, 3.85)


def _shell(a, t):
    a, t = np.broadcast_arrays(a, t)
    start, end = _bottom(a), _mouth(a)
    bow = np.exp(-((np.cos(a)-1.)/.29)**2)
    heel = np.maximum(-np.cos(a), 0.)**2
    mid = 1. - bow - heel
    d = end - start
    p, q = start.copy(), end.copy()
    p[..., 0] += (2.2 + 3.8*bow + 3.*heel)*np.sin(a)
    p[..., 1] += -2.1*bow + 2.4*heel
    p[..., 2] += d[..., 2]*(.43*mid + .82*bow + .33*heel)
    q[..., 0] += (2.3 + 5.2*bow + 3.*heel)*np.sin(a)
    q[..., 1] += -24.7*bow + 7.1*heel
    q[..., 2] -= d[..., 2]*(.27*mid + .065*bow + .37*heel)
    v = t[..., None]
    return (1.-v)**3*start + 3.*v*(1.-v)*((1.-v)*p + v*q) + v**3*end


def _cut(a, t):
    p = _shell(a, t)
    du = _shell(a+.0005, t) - _shell(a-.0005, t)
    dv = _shell(a, t+.0005) - _shell(a, t-.0005)
    return p, unit(np.cross(du, dv)), unit(dv)


def _upper():
    a = _ANGLE
    steps = np.r_[0., .012, .034, np.linspace(.07, .92, 19), .957, .982, 1.]
    p, n, v = _cut(a, steps[:, None])
    # A line of burnished leather turns around the mouth, meeting the recessed kidskin.
    top = p[-1] - 1.05*n[-1]
    rim = [top + 1.05*(np.cos(q)*n[-1] + np.sin(q)*v[-1])
           for q in np.pi*np.arange(1, 8)/8]
    ins = p - 2.1*n
    skin = np.concatenate((p, rim, ins[::-1]))
    roll = len(p)-2
    kind = np.zeros((len(skin), 1), dtype=int)
    kind[roll:len(p)+6] = 1
    kind[len(p)+6:-1] = 2
    kind[-1] = 1
    # Only the outside carries silhouette ink. Do not draw another line inside the collar.
    edge = np.interp(np.arange(len(skin)), (0, 2, roll, roll+4, roll+8), (.18, 1., 1., .58, 0.))
    upper = Cut("mj_upper", "kid roll suede", .00162)
    upper.add(skin, kind, annular=True, taper=edge[:, None])
    return upper


def _soles():
    a = _ANGLE
    def level(dr, dz):
        p = _bottom(a, dr)
        p[:, 2] += dz
        return p

    bed = Cut("mj_bed", "welt suede seat", .00059)
    bed.add([level(-.62, -2.56), level(.28, -2.25), level(.54, -1.05), level(.38, -.29),
             level(-.28, .15), level(-2.25, .42), level(-2.95, .70), level(-4.70, .92)],
            np.array([0, 0, 0, 0, 1, 1, 2])[:, None])
    # Forefoot contact and the heel lift share z=0. The waist springs above that plane.
    sole = Cut("mj_sole", "rubber sole welt", .00147)
    profile = ((-.63, 0., 0), (.24, .043, 0), (.71, .108, 0), (.92, .251, 1),
               (.95, .68, 1), (.91, .79, 1), (.67, .86, 2), (.42, .92, 2),
               (.47, .98, 2), (.18, 1., 2))
    tiers = []
    for dr, step, _ in profile:
        points = _bottom(a, dr)
        y = points[:, 1]
        contact = np.maximum(0., points[:, 2] - 12.65 + 3.5*ease(-48., 12., y))
        points[:, 2] = contact + step*(points[:, 2] - 2.13 - contact)
        tiers.append(points)
    sole.add(tiers, np.array([m for _, _, m in profile[:-1]])[:, None])
    return bed, sole


def _heel():
    # Squared breast, softer rounded back. A shallow neck keeps it from reading as a peg.
    a = np.arange(64)*(2.*np.pi/64)
    u, v = np.sin(a), -np.cos(a)
    norm = (np.abs(u)**4 + np.abs(v)**4)**.25
    u, v = u/norm, v/norm
    tiers = []
    # height, lateral and sagittal radii, centre of pressure, tread/stack/welt
    shape = ((0., 20.4, 18.7, 34.5, 0), (.46, 21.3, 19.5, 34.5, 0),
             (1.15, 21.6, 19.8, 34.5, 0), (4.35, 21.6, 19.8, 34.5, 0),
             (4.78, 21.3, 19.6, 34.5, 2), (5.15, 21.9, 20., 34.5, 1),
             (6.15, 22., 20.1, 34.5, 1), (18., 22.5, 20.6, 34., 1),
             (30., 23.4, 21.6, 33.5, 1), (37., 24.7, 22.9, 33., 1),
             (41., 25.9, 24.3, 32.4, 1), (43., 26.5, 24.6, 32.3, 2),
             (45., 26.8, 24.8, 32.3, 2), (47., 26.6, 24.6, 32.3, 2))
    for z, w, d, axis, _ in shape:
        x = 48.35 + u*w*(1.-.17*np.maximum(v, 0.)**3)
        y = axis + v*d*(1.-.29*np.maximum(v, 0.)*u*u)
        lift = (_SEAT(y) - 54.)*ease(30., 45., z)
        tiers.append(np.stack((x, y, z+lift), -1))
    heel = Cut("mj_heel", "rubber kid welt", .00152)
    heel.add(tiers, np.array([q[-1] for q in shape[:-1]])[:, None])
    return heel


def _cross(a, b, lift):
    """Distance b runs along the grain of the strap. Set the fastening on the outside quarter."""
    a, b, lift = np.broadcast_arrays(a, b, lift)
    side = np.abs(a)
    s = 9.32 - 1.12*(1.-np.cos(a)) + b/(12.65 + 5.9*np.sin(a)**2)
    stand = .54 + 4.16*ease(.83, 1.69, side)
    return hosiery.outside(s, a, stand + lift)


def _bridge():
    # The upper face is slightly crowned. Ease the tip width at each turned end.
    b = np.array([8.74, 8.69, 8.53, 8.12, 6.94, 4.5, 0., -4.5, -6.94, -8.12, -8.53, -8.69,
                  -8.74, -8.69, -8.53, -8.12, -6.94, -4.5, 0., 4.5, 6.94, 8.12, 8.53, 8.69])
    h = np.array([1., 1.63, 1.93, 2.05, 2.13, 2.22, 2.28, 2.22, 2.13, 2.05, 1.93, 1.63,
                  1., .44, .14, .03, 0., 0., 0., 0., 0., .03, .14, .44])
    a = np.r_[-1.93, -1.918, -1.89, -1.84, np.linspace(-1.78, 1.78, 81), 1.84, 1.89, 1.918, 1.93]
    edge = ease(1.78, 1.96, np.abs(a))[:, None]
    points = _cross(a[:, None], b*(1.-.34*edge**2), 1.+(h-1.)*(1.-.59*edge**3))
    c = Cut("mj_strap", "kid roll", .00089)
    dark = np.zeros(len(b), int)
    dark[11:] = 1
    dark[0] = 1
    c.add(points, dark)
    return c


def _stamps(group, centre, normal, tangent, long, short, raised, swatch=0, count=10):
    """Low, domed impressions. The foot of the thread is let into the leather."""
    tangent = unit(tangent)
    cross = unit(np.cross(normal, tangent))
    q = np.arange(count)*(2.*np.pi/count)
    ring = (long*np.cos(q)[:, None]*tangent[..., None, :] +
            short*np.sin(q)[:, None]*cross[..., None, :])
    tiers = [centre[..., None, :] + r*ring + z*raised*normal[..., None, :]
             for r, z in ((.78, -.46), (1., .18), (.72, .86))]
    for patch in np.stack(tiers, axis=-3).reshape(-1, 3, count, 3):
        group.add(patch, swatch)


def _stitches(group, xy, n, pitch):
    # Sample by seam length, not angle: stitches stay the same length on the short heel arc.
    delta = np.diff(xy, axis=0)
    distance = np.r_[0., np.cumsum(np.linalg.norm(delta, axis=1))]
    count = int(round(distance[-1]/pitch))
    at = (np.arange(count)+.5)*(distance[-1]/count)
    j = np.searchsorted(distance, at)-1
    t = ((at-distance[j]) / np.diff(distance)[j])[:, None]
    normal = unit((1.-t)*n[j] + t*n[j+1])
    centre = xy[j] + delta[j]*t
    _stamps(group, centre, normal, delta[j], 1.18, .205, .24, count=8)


def _seams():
    c = Cut("mj_thread", "stitch")
    a = np.linspace(0., 2.*np.pi, 601)
    # Two and a half millimetres from the rolled lip, measured on the sloped surface.
    chord = np.linalg.norm(_shell(a, 1.)-_shell(a, .96), axis=1)
    t = 1. - .04*2.35/chord
    p, n, _ = _cut(a, t)
    _stitches(c, p, n, 3.95)
    for b in (-6.84, 6.84):
        a = np.linspace(-1.53, 1.53, 295)
        p = _cross(a, b, 2.13)
        n = unit(_cross(a, b, 3.13)-p)
        _stitches(c, p, n, 3.87)
    return c


def _bezel():
    # Quarter circles joined by long and short flats. The return is hollow and bevelled
    # on both sides; all four corners bend with the strap, including the small pin.
    lock = Cut("mj_clasp", "gold welt", .00052, "#553743")
    a0 = 1.22
    def mount(x, y, height):
        return _cross(a0 + x/26., y, height)
    def frame(inset, height):
        arc = np.pi*.5*(np.arange(4)[:, None] + np.linspace(0., 1., 7))
        u, v = np.cos(arc), np.sin(arc)
        x = np.array([1, -1, -1, 1])[:, None] * 4.62 + (3.6-inset)*u
        y = np.array([1, 1, -1, -1])[:, None] * 9.15 + (3.6-inset)*v
        return mount(x.ravel(), y.ravel(), height)
    section = ((.36, 1.94), (.09, 2.17), (0., 2.53), (0., 3.74), (.19, 4.20),
               (.65, 4.45), (1.84, 4.45), (2.29, 4.15), (2.49, 3.72), (2.49, 2.5),
               (2.35, 2.15), (2.09, 1.94))
    lock.add([frame(r, h) for r, h in section], annular=True)
    # The tongue rolls over the buckle then dips into the cinched eye.
    a = np.arange(12)*np.pi/6
    bar = [mount(x, r*np.cos(a), h+r*np.sin(a))
           for x, r, h in ((-8.2,.46,4.1), (-7.44,1.02,4.49), (-5.9,.88,4.45),
                           (-2.35,.77,3.97), (-.45,.75,3.39), (.45,.66,2.3), (.69,.30,1.96))]
    lock.add(bar)
    eyes = Cut("mj_eyelets", "welt roll")
    for x in (-13.45, .46, 13.45):
        eye = [mount(x+r*np.cos(a), r*np.sin(a), d)
               for r, d in ((1.30, 2.07), (1.38, 2.34), (1.2, 2.55), (.91, 2.51), (.80, 2.35))]
        eyes.add(eye, np.array([1, 1, 0, 0])[:, None])
    return lock, eyes
