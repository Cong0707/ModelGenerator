"""Folded silk, applied braid and an oval claw-set sapphire. Local patterns are in mm."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy import cos, exp, pi, sin

from common import cloth_panels as panels, ornament
from common.runtime import NATIVE

if TYPE_CHECKING:
    from common.kinds import F64
    from common.rig import Ctx


class _Cut(NamedTuple):
    """Retain the support coordinates through both plies, including the roll."""
    xyz: F64
    a: F64 | None = None
    v: F64 | None = None


def _step(x, lo, hi):
    f = np.clip((x-lo)/(hi-lo), 0., 1.)
    return f*f*(3.-2.*f)


def _arc(grid):
    span = np.linalg.norm(np.diff(grid, axis=0), axis=2).mean(1)
    along = np.r_[0., np.cumsum(span)]
    return along / along[-1]


def _unfold(net, p, ring, steps):
    """Develop the lining backwards, then unroll the two narrow selvages separately."""
    m, n = p.shape[:2]
    run = _arc(np.concatenate((p, p[:1])) if ring else p)
    weft = _arc(p.transpose(1, 0, 2))
    count = 2*(len(run)-1)*(n-1)
    f = net.faces[:count]
    col = net.col[f].copy()
    if ring:
        col[(col == 0) & (col.max(axis=1, keepdims=True) == m-1)] = m
    u, v = run[col], weft[net.row[f]]
    charts = [np.stack((.02+.96*u, np.where(net.mat[:count, None] == 0, .45-.43*v, .49+.43*v)), -1)]
    offset = count
    for k, size in enumerate((m, m) if ring else (2*(m+n-2),)):
        rim = net.faces[offset:offset+steps*size:steps, 0]
        track = _arc(net.points[np.r_[rim, rim[:1]], None])
        along = track[np.arange(size)[:, None]+[0, 0, 1, 1]]
        across = (np.arange(steps)[:, None]+[0, 1, 1, 0])/steps
        uv = np.broadcast_arrays(.02+.96*along[:, None, :], .944+.031*k-.017*across)
        charts.append(np.stack(uv, -1).reshape(-1, 4, 2))
        offset += steps*size
    return np.concatenate(charts)


def _sew(ctx, skirt, name, textile, cut, thickness, ink, *, reverse, ring=False,
         relief=0., braid=None, pinch=None):
    """Roll one continuous selvage on a length-by-width sample, never a separate cord."""
    p = cut.xyz
    m, n = p.shape[:2]
    steps = 4 if ring else 3
    normal = panels.normals(p, ring) * (-1. if reverse else 1.)
    th = .001*np.broadcast_to(thickness, (m, n))
    top = p + normal*(.5*th)[..., None]
    display = top + normal*(.001*np.asarray(relief))[..., None]
    u, v = np.meshgrid(np.arange(m)/m, np.linspace(1., 0., n), indexing="ij")
    net = panels.Turnover(0., 0., steps, 0.).close(display, top, normal, u, v, th, 1.,
                                                     ring=ring, ends=True)
    charts = _unfold(net, p, ring, steps)
    count = 2*(m if ring else m-1)*(n-1)
    net.mat[count:] = 2
    if braid is not None:
        net.mat[:count:2] = np.where(braid.ravel(), 3, 0)
    faces = net.faces
    if reverse:
        faces, charts = faces[:, ::-1], charts[:, ::-1]
        charts[..., 0] = 1.-charts[..., 0]
    own = net.col, net.row
    if cut.a is None:
        weights = [("chest", np.arange(len(net.points)), np.ones(len(net.points)))]
    else:
        weights = skirt.weights(cut.a[own], cut.v[own])
    materials, line = textile
    edge = np.ones(len(net.points))
    if pinch is not None:
        edge -= .48*pinch[own]
    obj = ctx.mesh(name, net.points, faces, materials, weights, mat_idx=net.mat,
                   uv=charts.reshape(-1, 2), outline=ink*.001, thick_w=edge,
                   line=line, fine=1, crease=0., normals="keep")
    if NATIVE and pinch is not None:
        from common import bl
        mark = bl.layer(bl.mesh(obj), "bow_press", "FLOAT", "POINT")
        bl.fill(mark.data, "value", np.clip(pinch[own], 0., 1.).astype(np.float32))
    return display, normal


def _centre(x):
    return (x[1:, 1:]+x[1:, :-1]+x[:-1, 1:]+x[:-1, :-1])*.25


def _edge_columns():
    # Reserve two real braid courses on either side of a narrow pressed valley.
    half = np.r_[np.linspace(0., .70, 9), .774, .813, .843, .873, .914, .964, 1.]
    return np.r_[-half[:0:-1], half]


def _waist(x, h, d):
    # The clasp beds into the waistband; the lower lip clears the gathering
    # but comes back in at the outer turn where the skirt recedes.
    y = 90. + d + 21.*_step(-h, 4., 63.)*(1.-_step(abs(x), 69., 126.))
    p = np.stack((x, y, 1080.+h), -1)*.001
    return _Cut(p, np.full_like(x, pi), np.zeros_like(x))


def _loop(ctx, skirt, name, cloth, place, wing, kind):
    """One strip from inside the knot to the turning edge and all the way back.

    The upper corner is carried farther out than the lower one. The return
    flattens and dips below the front hem; the valley opens off the bias.
    """
    white, little = kind == "sash", kind == "hem"
    t, q = np.meshgrid(np.linspace(0., pi, 49 if little else 61), _edge_columns(), indexing="ij")
    gilt = None
    if little:
        # The two corners of a triangular embroidery path would alias on a
        # rectangular grid. Bend its actual pick rows through both corners,
        # leaving the lining on the same warp. Keep an uncut blue centre.
        course = t*(48./pi)
        loop, limit = _centre(course), abs(_centre(q))
        gilt = (loop < 18.) & (limit < .774) & ((limit > .35) | (loop > 12.))
        border = np.minimum(.774-abs(q), (18.-course)*.12)
        relief = np.minimum(border, np.maximum(abs(q)-.35, (course-12.)*.12))
        rise = .21*_step(relief, -.063, .092)
        # Let the blue eye swell, then taper into the returning gilt point.
        inner = .135+.285*sin(.93*pi*np.clip(course/13., 0., 1.))
        lane = np.minimum(abs(q)/.35, np.maximum(0., (.774-abs(q))/.424))
        q = q + np.sign(q)*(inner-.35)*lane
        end = _step(course, 0., 12.)*_step(course, 24., 18.)
        t += end*(.085-.21*q*q-.102*_step(abs(q), .08, .35)*_step(course, 18., 12.))
    r, front = sin(t), cos(t)
    opened = r*(1.52-.52*r)
    pinch = 4.*r*(1.-r)
    vein = (q-.13-.17*r+.10*wing*pinch)/(.21+.13*r)
    trough = exp(-vein**2)
    lower = exp(-((q+.51-.24*r)/.24)**2)
    dart = (1.28*exp(-((q+.14)/.36)**2)-2.35*trough-.92*lower)*pinch
    dye = exp(-((r-.33)/.32)**2)*(.92*trough+.42*lower)*(.81+.19*front)
    if white:
        # A high arched shoulder and a low, rounded underside. The valley
        # travels out from the throat, not parallel to the finished edge.
        w = 10.9 + (30.4+1.35*wing)*opened
        x = 8.7 + r*(111.5+.8*wing + 13.7*q*r - 4.1*q**6 + 4.*(1.-q*q))
        h = w*q + 6.8*pinch - (23.2-1.65*wing)*r**2 - 3.8*r*(1.-front)
        d = 5.1 + r*(27.5-6.1*q) + front*(5.6+25.*r-4.8*q*q*r+3.1*dart)
        d += 4.7*pinch*(1.-front) - 3.2*q*q*pinch
        scoop = exp(-((q+.23-.21*r)/.36)**2)*pinch
        d += (1.3+.81*front)*pinch*sin(5.6*q-2.3*r) + 3.8*scoop
        dye += .25*pinch*(.5+.5*cos(5.8*q-2.65*r+.26*wing)) + .19*lower*pinch
        thick, line = 1.33, 1.39
    elif little:
        w = 3.35 + 15.3*opened
        x = 2.25 + r*(30.7 - 3.7*q**6 + 2.9*q*r - .95*(1.-q*q)**5)
        h = w*q + 1.8*pinch + .59*wing*r - 1.6*r*(1.-front)
        d = 7.75 + 4.6*r + front*(1.9+6.2*r + .85*dart-.82*r*q*q) + 1.12*q*r
        thick, line = .67, .84
    else:
        w = 6.65 + 17.3*opened
        x = 4.7 + r*(53.+5.1*q*r-3.6*q**6-.78*(1.-q*q)**5)
        h = w*q + 2.75*pinch - (4.9+.63*wing)*r**2 - 2.96*r*(1.-front)
        d = 11.25 + 6.15*r + front*(3.05+10.75*r+1.56*dart-1.55*r*q*q) + 1.3*q*r
        d += 1.17*pinch*(1.-front) + 1.83*pinch*(1.-q*q)
        dye += .29*pinch*(lower+.6*trough)
        thick, line = .97, 1.03
    ridge = .13*exp(-((abs(q)-.955)/.066)**2) - .066*exp(-((abs(q)-.744)/.069)**2)
    if little:
        ridge += rise
    elif not white:
        # One fine braid follows the lower fold into the turn, leaving the
        # upper arch navy. Open the pick spacing to arc the line off the hem.
        gilt = abs(_centre(q)+.843) < .03
        ridge += .13*exp(-((q+.843)/.033)**2)
        lift = .20*pinch*_step(q, -1., -.843)*_step(q, -.24, -.843)
        h += w*lift
    _sew(ctx, skirt, name, cloth, place(wing*x, h, d), thick, line,
         reverse=wing == (-1 if white else 1), relief=ridge, braid=gilt, pinch=dye)


def _cinch(ctx, skirt, name, cloth, place, kind):
    # Full band, not a sphere: press two lips with a slightly diagonal draw.
    width, height, deep, rise, stock, line = {
        "sash": (14.3, 17.2, 14.5, 6.2, 1.36, 1.02),
        "neck": (9.7, 12.5, 8.6, 9.1, .95, .66),
        "hem":  (5.38, 6.36, 5.94, 7.36, .67, .55),
    }[kind]
    t, q = np.meshgrid(np.linspace(0., 2*pi, 44, endpoint=False), np.linspace(-1., 1., 19), indexing="ij")
    c, s = cos(t), sin(t)
    pressed = exp(-((q+.23-.36*s)/.235)**2)*(.5+.5*c)
    rib = exp(-((abs(q)-.82)/.147)**2)
    puff = 1.+.045*rib-.062*pressed+.018*sin(2.*q+3.*t)
    x = width*(q*(1.+.119*s*s-.064*s)+.08*s)
    h = height*s*puff*(1.+.34*c*c) + width*.042*q
    d = rise + deep*c*puff*(1.+.29*s*s)
    _sew(ctx, skirt, name, cloth, place(x, h, d), stock, line, ring=True,
         reverse=kind == "sash", pinch=pressed)


def _collar(front):
    # Smooth the backing in pattern space, not the ribbon itself. A button or
    # fine ruffle under the tail must not emboss its full outline through it.
    u, v = np.linspace(-.063, .063, 49), np.linspace(1.289, 1.404, 55)
    x, z = np.meshgrid(u, v, indexing="ij")
    y = front(x, z)
    backing = _bridge(-y, 32)

    def point(x, h, d):
        x, z = x*.001, 1.383+h*.001
        depth = _lookup(backing, x, z, u, v)
        return _Cut(np.stack((x, -depth-d*.001, z), -1))

    return point


def _bridge(raw, passes):
    """Fair a supporting surface across narrow recesses; never lower a high point."""
    d = raw.copy()
    for _ in range(passes):
        for side in (d, d.T):
            side[1:-1] = np.maximum(.25*side[:-2]+.50*side[1:-1]+.25*side[2:], side[1:-1])
    return d


def _lookup(field, x, y, xs, ys):
    """Bilinear value on a rectilinear chart. Same fractions for depth and weights."""
    a = np.interp(x, xs, np.arange(len(xs)))
    b = np.interp(y, ys, np.arange(len(ys)))
    i, j = np.minimum(a.astype(int), len(xs)-2), np.minimum(b.astype(int), len(ys)-2)
    a, b = a-i, b-j
    return ((1.-a)*((1.-b)*field[i, j]+b*field[i, j+1])+
            a*((1.-b)*field[i+1, j]+b*field[i+1, j+1]))


def _register(skirt, pin, tangent, out, angle, down, xs, hs, passes):
    """Invert each rib at constant heights, keeping the weights on the skirt.
    Fair the depth only: silk bridges narrow pleats in the heavier brocade.
    """
    cloth = skirt.point(angle[:, None], down[None, :]) - pin
    lengths = np.stack([np.interp(hs, row[::-1, 2], down[::-1]) for row in cloth])
    at = skirt.point(angle[:, None], lengths) - pin
    az, vs, ns = [], [], []
    for row, v in zip(at.transpose(1, 0, 2), lengths.T, strict=True):
        along = row @ tangent
        order = along.argsort()
        az.append(np.interp(xs, along[order], angle[order]))
        vs.append(np.interp(xs, along[order], v[order]))
        ns.append(np.interp(xs, along[order], (row @ out)[order]))
    return np.asarray(az).T, np.asarray(vs).T, _bridge(np.asarray(ns).T, passes)


def _opening(skirt, side):
    """Work in the tangent plane of the actual slit. The inset can be longer
    than the facing, so equal heights on the bow do NOT mean equal skirt v.
    """
    a0 = float(skirt.front(.82))*side
    pin = skirt.point(a0, .82)
    tangent = np.array([cos(a0), sin(a0), 0.])
    out = np.array([sin(a0), -cos(a0), 0.])
    angle = np.linspace(a0-.23, a0+.23, 55)
    down = np.linspace(.62, .99, 57)
    xs, hs = np.linspace(-.055, .055, 41), np.linspace(-.083, .028, 31)
    az, vs, backing = _register(skirt, pin, tangent, out, angle, down, xs, hs, 24)

    def point(x, h, d):
        # The outer corner rides up the slit. Rotate in the fitted plane
        # before looking up depth AND weights, not after attaching the bow.
        slant = .185*side
        x, h = x*cos(slant)-h*sin(slant), x*sin(slant)+h*cos(slant)
        args = x*.001, h*.001, xs, hs
        a, v = _lookup(az, *args), _lookup(vs, *args)
        base = _lookup(backing, *args)
        local = x[..., None]*tangent+h[..., None]*np.array([0., 0., 1.])
        p = pin + local*.001 + (base+d*.001)[..., None]*out
        return _Cut(p, a, v)

    return point


def _short(ctx, skirt, name, cloth, place, wing, little):
    # Short tails run behind the loop, each with its own pressed edge. The
    # inverted chevron in the skirt tie is actually cut out of both plies.
    rows = np.r_[np.linspace(0., .90, 31), .928, .943, .952, .961, .978, .991, 1.]
    t, q = np.meshgrid(rows, _edge_columns(), indexing="ij")
    if little:
        # Gather the gilt tongue into a narrow flame at the throat, wide
        # at the cut end. Its edges stay on the same two picks throughout.
        course, width = _centre(t), abs(_centre(q))
        gold = (width < .525) & (course < .90)
        blade = np.minimum(.525-abs(q), (.90-t)*6.)
        gilt = .18*_step(blade, -.05, .09)
        q -= sin(pi*q)*(.264-.174*_step(t, .32, .91))
        t -= .053*(1.-abs(q))*exp(-((t-.875)/.103)**2)
    release = 1.-exp(-6.*t)
    ripple = q-.26*t+.095*wing
    hollow = exp(-(ripple/.31)**2)*exp(-((t-.175)/.19)**2)
    roll = .72*(1.-q*q)*sin(3.3*t+.25*wing) + .43*q*sin(4.8*t)
    roll += .62*release*cos(5.*ripple-2.*t)*exp(-3.3*t)-.81*hollow
    if little:
        w = 2.46+8.2*t+1.7*t*(1.-t)
        x = 3.26 + (16.4-.69*wing)*t + w*q + 1.91*sin(pi*t)
        h = -1.4 - (57.+wing)*t + t**3*(7.3*(1.-abs(q))+2.8*q)
        d = 2.76 + .85*roll + 1.37*t*t
        stock, line = .70, .78
    else:
        # Clear the open triangle below the jewel, with the inner point
        # resting just below the scallop and the outer one kicking up.
        w = 3.21+12.48*t+.85*release
        x = 5.24+(30.65+.62*wing)*t + w*q - 1.31*sin(pi*t)
        h = -4.2-(78.3-.71*wing)*t + 7.7*q*t**2 - 1.23*(1.-q*q)*t**4
        d = 3.46 + 1.46*roll + 4.4*t**2 + .70*wing*q*t
        stripe = np.maximum(abs(q)-.843, (t-.952)*3.34)
        gold = abs(_centre(stripe)) < .031
        gilt = .14*exp(-(stripe/.033)**2)
        stock, line = .87, .81
    ridge = gilt + .12*exp(-((abs(q)-.962)/.066)**2) - .065*exp(-((t-.926)/.012)**2)
    p, normal = _sew(ctx, skirt, name, cloth, place(wing*x, h, d), stock, line,
                     reverse=wing > 0, relief=ridge, braid=gold, pinch=hollow)
    if not little:
        _iris(ctx, name+"_lys", cloth[0][3], p, normal, q[0], rows)


def _iris(ctx, name, metal, p, normal, weft, warp):
    """A lanceolate centre with two recurved petals sewn to the actual silk."""
    t, b = np.meshgrid(np.linspace(0., 1., 17), np.linspace(-1., 1., 7), indexing="ij")
    shapes, quads, charts = [], [], []
    for i, side in enumerate((-1, 0, 1)):
        if side:
            u = side*(.075+.55*t)
            v = .916 - .081*sin(.82*pi*t) - .011*t + b*(.005+.023*sin(pi*t)**.84)
            v -= .009*exp(-((t-.71)/.12)**2)
        else:
            u = (.019 + .129*sin(pi*t)**1.42)*(1.-.18*t)*b
            v = .915 - .162*t
        args = v, u, warp, weft
        xyz = np.stack([_lookup(axis, *args) for axis in p.transpose(2, 0, 1)], -1)
        n = panels.unit(np.stack([_lookup(axis, *args) for axis in normal.transpose(2, 0, 1)], -1))
        top = xyz+n*(.00023 + .00020*sin(pi*t)*(1.-b*b))[..., None]
        local = panels.normals(top)
        flip = (n*local).sum() < 0.
        # Narrow tip: reserve a shorter turn than the core of the embroidery.
        k = panels.Turnover(0., 0., 3, 0.).close(top, top, n, t, (b+1.)*.5, .00031, 1., ends=True)
        uv = _unfold(k, top, False, 3)
        shapes.append(k.points)
        quads.append((k.faces[:, ::-1] if flip else k.faces)+i*len(k.points))
        if flip:
            uv = uv[:, ::-1]
            uv[..., 0] = 1.-uv[..., 0]
        charts.append((uv+(i, 0))/(3, 1))
    xyz = np.vstack(shapes)
    w = [("chest", np.arange(len(xyz)), np.ones(len(xyz)))]
    ctx.mesh(name, xyz, np.vstack(quads), [metal], w, uv=np.vstack(charts).reshape(-1, 2),
             outline=0., normals="keep", fine=1, crease=0.)


def _stream(ctx, skirt, name, pearl, side):
    """Cut unequal streamers in physical rather than angular width. The seam
    facing the fluke opens first, then the free edge fans out.
    """
    rows = np.r_[np.linspace(0., .95, 64), .965, .976, .982, .988, .995, 1.]
    t, q = np.meshgrid(rows, _edge_columns(), indexing="ij")
    # The shorter cut lies on the side where the tail swings out. Drop the
    # inner point and turn back the corner along the diagonal bias.
    slash = 54.*q - 10.*(1.-q*q) + 5.*sin(pi*q)
    z = 1073. - (362.-39.*side)*t + slash*t*t
    fall = (1073.-z)/380.
    spread = 1.-exp(-5.8*fall)
    inner = 6.3 + 36.*spread + 105.*fall - (23.-13.*side)*fall**2
    width = 10. + 138.*t + 4.7*sin(pi*t) - 14.*_step(t, .76, .99)
    x = inner + width*.5*(1.+q) + 5.2*t**4*sin(4.7*q+.63*side)

    # Side seams, pleat depth and lengths on the bell are not mirrors.
    turn = pi - side*np.linspace(0., 1.24, 113)
    xs, hs = np.linspace(0., .277, 87), np.linspace(.590, 1.088, 113)
    fields = _register(skirt, np.zeros(3), np.array([side, 0., 0.]), np.array([0., 1., 0.]),
                       turn, np.linspace(0., .95, 81), xs, hs, 18)
    angle, down, y = (_lookup(field, x*.001, z*.001, xs, hs) for field in fields)

    # Two creases run out of the cinch. A much broader fold crosses under
    # them and rolls over at the free end, changing which edge catches light.
    pinch = exp(-((q-.20+.41*t)/.28)**2 - ((t-.16)/.19)**2)
    ridge = exp(-((q+.54-.77*t-.08*side)/(.22+.17*t))**2)
    hollow = exp(-((q-.57+.38*t)/.34)**2)
    wave = 4.8*cos(4.7*q-3.6*t+.27*side)*(1.-t) - 3.2*pinch
    wave += 6.5*ridge + 3.1*(1.-hollow) + 2.9*q*sin(5.4*t)
    roll = (6.4+5.7*sin(4.6*q+1.07*side))*t**4
    extra = 7.3 + spread*(wave + 2.3*t) + roll
    pinch += (.29*hollow+.21*ridge+.12*(1.-q*q))*_step(t, .03, .32)*(1.-.41*t)
    y = 1000.*y + extra
    y += (90.5+12.*fall+1.15*q-y)*_step(fall, .158, .035)
    p = np.stack((side*x, y, z), -1)*.001
    down *= _step(t, 0., .13)
    hem = .32*exp(-((t-.99)/.009)**2) - .18*exp(-((t-.981)/.0046)**2)
    hem += .21*exp(-((abs(q)-.952)/.065)**2) - .12*exp(-((abs(q)-.874)/.044)**2)
    _sew(ctx, skirt, name, pearl, _Cut(p, angle, down), .91+.31*spread, 1.11,
         reverse=side < 0, relief=hem, pinch=pinch)


def _hardware(ctx, name, points, faces, uv, materials, slots, ink, *, polish=False):
    w = [("chest", np.arange(len(points)), np.ones(len(points)))]
    ctx.mesh("jewel_"+name, points*.001, faces, materials, w, uv=uv, mat_idx=slots,
             outline=ink*.001, line="#3C2334", normals="keep", fine=0, smooth=polish)


def _brilliant(ctx, plane, colours):
    """Oval cabochon: a curved crown over a shallow, closed pavilion."""
    seg = 32
    radii = np.array([9.12, 12.58])
    rings = ((1., .10), (.974, 1.20), (.87, 2.45), (.73, 3.30),
             (.57, 3.94), (.41, 4.35), (.24, 4.61), (.10, 4.72))
    xyz = [plane.pt(0., 0., -1.91)]
    for i, (r, height) in enumerate(rings):
        a = (np.arange(seg) + .5*(i%2))*2.*pi/seg
        xyz.extend(plane.pt(radii[0]*r*cos(a), radii[1]*r*sin(a), height))
    xyz.append(plane.pt(0., 0., 4.75))
    faces = []
    for j in range(seg):
        a, b = j+1, 1+(j+1)%seg
        faces.append((0, b, a))
        for level in range(len(rings)-1):
            hi, lo = a+seg, b+seg
            if level%2:
                faces.extend(((a, b, lo), (lo, hi, a)))
            else:
                faces.extend(((a, b, hi), (hi, b, lo)))
            a, b = hi, lo
        faces.append((a, b, len(xyz)-1))
    points, faces = np.asarray(xyz), np.asarray(faces)
    # Grade the facets in the stone’s own axes: a deep girdle, an aqua
    # crescent along the lower bevel and a pair of small return facets.
    axes = np.stack((plane.ux, plane.vx))
    local = ((points-plane.origin) @ axes.T)/radii
    u, v = local[faces].mean(axis=1).T
    radius = np.hypot(u, v)
    slots = np.ones(len(faces), int)
    slots[v < -.19+.22*u] = 2
    slots[(v < -.62+.09*u) & (radius < .89)] = 3
    slots[(radius > .91) | ((v > .49) & (radius > .75))] = 0
    slots[(u-.22)**2 + (v-.55)**2 < .18**2] = 4
    slots[(u-.46)**2 + (v-.34)**2 < .085**2] = 3
    back = slice(None, None, 2*len(rings))
    slots[back] = 0
    uv = local[faces]*(.235, .48) + (.75, .50)
    uv[back, :, 0] = 1.-uv[back, :, 0]
    _hardware(ctx, "sapphire", points, faces, uv.reshape(-1, 2), colours, slots, .26, polish=True)


def _calyx(ctx, seat, gold):
    """Four trefoil claws. The leaf keel stands proud; the heel tucks under the lip."""
    verts, faces, uv = [], [], []
    for i in range(4):
        a = pi*.5*i
        out = cos(a)*seat.ux + sin(a)*seat.vx
        cross = -sin(a)*seat.ux + cos(a)*seat.vx
        base = seat.origin + out*(9.91 if not i%2 else 13.58) + seat.n*.54
        for stem in (-1, 0, 1):
            axis = out*cos(.89*stem) + cross*sin(.89*stem)
            width = cross*cos(.89*stem) - out*sin(.89*stem)
            reach, breadth = (2.62, 1.24) if stem == 0 else (2.08, .84)
            start = base + cross*(1.685*stem) - out*(.27*abs(stem))
            idx = len(verts)
            verts.extend([start-.95*axis, start+reach*axis,
                          start+.46*reach*axis-breadth*width, start+.46*reach*axis+breadth*width,
                          start+.38*reach*axis+1.12*seat.n, start+.43*reach*axis-.77*seat.n])
            for k, (p, q) in enumerate(((0, 2), (2, 1), (1, 3), (3, 0))):
                faces.extend(((idx+p, idx+q, idx+4), (idx+q, idx+p, idx+5)))
                tile = 3*i+stem+1
                uv.extend([(tile+.49, k+.04), (tile+.95, k+.49), (tile+.05, k+.49),
                           (tile+.95, k+.51), (tile+.49, k+.96), (tile+.05, k+.51)])
    _hardware(ctx, "trefoils", np.asarray(verts), faces, np.array(uv)/(12., 4.),
              [gold], np.zeros(len(faces), int), .32)


def _brooch(ctx, place, gold, colours):
    heights = np.array([-8., 0., 8.])
    seat = place(0.*heights, heights, 0.*heights+18.9).xyz*1000.
    tilt = np.clip((seat[2, 1]-seat[0, 1])/16., .12, .68)
    plane = ornament.Plane.rolled(seat[1], (0., -1., tilt))
    profile = ((.95,-2.3,0), (1.,-1.8,0), (1.,.08,0), (.983,.63,0),
               (.952,.94,0), (.916,.76,0), (.896,.42,0), (.874,.61,0),
               (.841,.32,0), (.828,-.33,0), (.818,-1.58,0), (.852,-2.29,0))
    outline = ornament.Lame(1.38, 1., 20, 160)
    v, f, s, _ = ornament.bezel(plane, outline, profile, 10.45, 1.)
    count = len(outline.theta)
    i, j = divmod(np.asarray(f), count)
    for axis, period in ((i, len(profile)), (j, count)):
        axis[(axis == 0) & (axis.max(axis=1, keepdims=True) == period-1)] = period
    uv = np.stack((j/count, i/len(profile)), -1).reshape(-1, 2)
    _hardware(ctx, "bezel", v, f, uv, [gold], s, .53, polish=True)
    _brilliant(ctx, plane, colours)
    _calyx(ctx, plane, gold)


def _fabrics():
    from common import bl, toon

    def bolt(tag, light, dark, shade=None):
        tones = toon.Tones(half=(.14, .48), deep=(.30, (.73, .75, .94)), contact=.21, hug=.12)
        m = toon.toon("bow_"+tag, light, dark, threshold=.07, cast=.77, rim=.52, tones=tones, rim_depth=.008)
        if shade and not m.get("bow_silk"):
            tree = bl.tree(m)
            brush = toon.Builder(tree)
            press = brush.n("ShaderNodeAttribute", attribute_name="bow_press").outputs["Fac"]
            weight = brush.ramp(press, .038, .843, 0., .92)
            for key, colour, valley in (("Base", light, shade[0]), ("Shade", dark, shade[1])):
                brush.link(brush.mix(weight, toon.lin(colour), toon.lin(valley)), tree.nodes["TOON"].inputs[key])
            pale = tag == "pearl"
            toon.finish(m, toon.Matter(thread=.094, pitch=.000435, grain=.016, grain_size=.00074,
                                        form=.215, soft=.039, pen=.025, occ=.24, fuzz=.024, trans=.046))
            toon.silk(m, wide=None if pale else "#797DA8", peak="#E8E8FF",
                      broad=.086 if pale else .18, narrow=.071 if pale else .105, shade=.41,
                      thread=.14, wave=.040, band=.072 if pale else .093, flat=.56)
            m["bow_silk"] = True
        return m

    thread = toon.gold("bow_braid", [(0.,"#9D634C"), (.28,"#CA8D6D"), (.47,"#E5B88E"),
        (.57,"#FFE2C1"), (.64,"#F5CAA4"), (.83,"#C78A69"), (1.,"#FFDFBD")], wrap=(.00063, .055))
    gold = toon.gold("jewel_vermeil", [(0.,"#845044"), (.30,"#B47854"), (.43,"#FAD1A8"),
        (.54,"#FFFBE8"), (.62,"#E5B88E"), (.82,"#AD6448"), (1.,"#FFF2D7")])
    blue = ([bolt("midnight", "#2A2C4B", "#1A1D39", ("#191A34", "#12132B")),
             bolt("lining", "#222442", "#171831"), bolt("corded", "#313052", "#191B37"), thread], "#100F28")
    pearl = ([bolt("pearl", "#FFF9FB", "#DCD2E3", ("#C7BBD1", "#AC9EBE")),
              bolt("taffeta", "#F2EAF4", "#C6BAD5"), bolt("welt", "#F8F0F7", "#CBBFD9")], "#3B3151")
    clip = ([thread, gold, gold], "#352030")
    colours = [toon.toon("jewel_"+tag, a, b, cast=.42, rim=.68, spec=.34, spec_size=.96, glow=.065)
               for tag, a, b in (("abyss", "#345493", "#1C3265"), ("sea", "#487CC2", "#36548A"),
                                 ("wave", "#62A9DE", "#466DAE"), ("ice", "#98DDF5", "#74ADD8"),
                                 ("flash", "#FFFDFF", "#D0EFFF"))]
    return blue, pearl, clip, gold, colours


def _assemble(ctx, skirt, front, fabrics):
    blue, pearl, clip, gold, colours = fabrics
    neck = _collar(front)
    for side, mark in ((1, "L"), (-1, "R")):
        _stream(ctx, skirt, "bow_sash_tail_"+mark, pearl, side)
        _loop(ctx, skirt, "bow_sash_loop_"+mark, pearl, _waist, side, "sash")
        _short(ctx, skirt, "bow_neck_tail_"+mark, blue, neck, side, False)
        _loop(ctx, skirt, "bow_neck_loop_"+mark, blue, neck, side, "neck")
        place = _opening(skirt, side)
        key = "bow_hem_"+mark
        for wing, tag in ((1, "_L"), (-1, "_R")):
            _short(ctx, skirt, key+"_tail"+tag, blue, place, wing, True)
            _loop(ctx, skirt, key+"_loop"+tag, blue, place, wing, "hem")
        _cinch(ctx, skirt, key+"_wrap", clip, place, "hem")
    _cinch(ctx, skirt, "bow_neck_wrap", blue, neck, "neck")
    _cinch(ctx, skirt, "bow_sash_wrap", pearl, _waist, "sash")
    _brooch(ctx, neck, gold, colours)


if NATIVE:
    def build(ctx: Ctx, skirt) -> None:
        from . import top

        _assemble(ctx, skirt, lambda x, z: top.front(ctx, x, z), _fabrics())
