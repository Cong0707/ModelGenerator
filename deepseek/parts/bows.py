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
    # A little extra clearance under the falling edge; pull the back of the
    # centre right down over the sash instead of lifting the entire bow.
    y = 89. + d + 17.*_step(-h, 4., 57.)*(1.-_step(abs(x), 68., 121.))
    p = np.stack((x, y, 1075.+h), -1)*.001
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
        gilt = (loop < 17.) & (limit < .774) & ((limit > .35) | (loop > 13.))
        border = np.minimum(.774-abs(q), (17.-course)*.12)
        relief = np.minimum(border, np.maximum(abs(q)-.35, (course-13.)*.12))
        rise = .18*_step(relief, -.063, .092)
        inner = .153+.206*_step(course, 0., 11.)
        lane = np.minimum(abs(q)/.35, np.maximum(0., (.774-abs(q))/.424))
        q = q + np.sign(q)*(inner-.35)*lane
        end = _step(course, 0., 13.)*_step(course, 24., 17.)
        t += end*(.059-.205*q*q-.073*_step(abs(q), .08, .35)*_step(course, 17., 13.))
    r, front = sin(t), cos(t)
    opened = r*(1.52-.52*r)
    pinch = 4.*r*(1.-r)
    vein = (q-.13-.17*r+.10*wing*pinch)/(.21+.13*r)
    trough = exp(-vein**2)
    lower = exp(-((q+.51-.24*r)/.24)**2)
    dart = (1.28*exp(-((q+.14)/.36)**2)-2.35*trough-.92*lower)*pinch
    dye = exp(-((r-.33)/.32)**2)*(.92*trough+.42*lower)*(.81+.19*front)
    if white:
        w = 11.2 + (26.6+1.4*wing)*opened
        x = 8.1 + r*(101.+wing + 15.*q*r-4.7*q**6+3.2*(1.-q*q))
        h = w*q + 4.2*pinch - (21.5-1.45*wing)*r**2 - 3.6*r*(1.-front)
        d = 2. + r*(20.1-5.3*q) + front*(4.7+21.*r-4.3*q*q*r+2.9*dart)
        d += 4.8*pinch*(1.-front) - 3.*q**2*pinch
        dye += .29*pinch*(.5+.5*cos(6.*q-3.14*r+.3*wing))
        d += (.7+.4*front)*pinch*sin(6.4*q-2.3*r)
        thick, line = 1.23, 1.39
    elif little:
        w = 3.1 + 14.5*opened
        x = 2.2 + r*(31.8 - 2.5*q**6 + 2.*q*r-.65*(1.-q*q)**5)
        h = w*q + .88*pinch + .49*wing*r - 1.4*r*(1.-front)
        d = 7.1 + 4.1*r + front*(1.63+5.9*r + .69*dart-.68*r*q*q) + .83*q*r
        thick, line = .67, .84
    else:
        w = 6.8 + 15.65*opened
        x = 4.2 + r*(46.4+4.2*q*r-2.3*q**6-.88*(1.-q*q)**6)
        h = w*q + 2.4*pinch - (1.9+.43*wing)*r**2 - 2.51*r*(1.-front)
        d = 8.93 + 4.65*r + front*(2.7+8.65*r+1.28*dart-1.22*r*q*q) + 1.31*q*r
        thick, line = .91, 1.03
    ridge = .13*exp(-((abs(q)-.955)/.066)**2) - .066*exp(-((abs(q)-.744)/.069)**2)
    if little:
        ridge += rise
    elif not white:
        gilt = abs(abs(_centre(q))-.843) < .03
        ridge += .121*exp(-((abs(q)-.843)/.033)**2)
    _sew(ctx, skirt, name, cloth, place(wing*x, h, d), thick, line,
         reverse=wing == (-1 if white else 1), relief=ridge, braid=gilt, pinch=dye)


def _cinch(ctx, skirt, name, cloth, place, kind):
    # Full band, not a sphere: press two lips with a slightly diagonal draw.
    width, height, deep, rise, stock, line = {
        "sash": (13.8, 17.5, 12.3, 2.8, 1.36, 1.02),
        "neck": (9.4, 11.5, 7.5, 8.2, .95, .66),
        "hem":  (5.15, 6.18, 5.62, 6.95, .67, .55),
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
    u, v = np.linspace(-.054, .054, 41), np.linspace(1.289, 1.402, 53)
    x, z = np.meshgrid(u, v, indexing="ij")
    y = front(x, z)
    backing = _bridge(-y, 32)

    def point(x, h, d):
        x, z = x*.001, 1.381+h*.001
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
    cloth = skirt.point(angle[:, None], down[None, :]) - pin
    xs, hs = np.linspace(-.044, .044, 33), np.linspace(-.083, .028, 31)
    # Re-register each rib against the same physical heights first.
    lengths = np.stack([np.interp(hs, row[::-1, 2], down[::-1]) for row in cloth])
    at = skirt.point(angle[:, None], lengths) - pin
    az, vs, ns = [], [], []
    for row, v in zip(at.transpose(1, 0, 2), lengths.T, strict=True):
        along = row @ tangent
        order = along.argsort()
        az.append(np.interp(xs, along[order], angle[order]))
        vs.append(np.interp(xs, along[order], v[order]))
        ns.append(np.interp(xs, along[order], (row @ out)[order]))
    backing = _bridge(np.asarray(ns).T, 24)
    az, vs = np.asarray(az).T, np.asarray(vs).T

    def point(x, h, d):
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
        # Lay both yarns and their chevron into contiguous face strips first.
        # Then draw those strips into the fork, not a jagged material mask.
        course, width = _centre(t), abs(_centre(q))
        gold = (width < .70) & (course < .90) & ((width > .525) | (course > .87))
        blade = np.minimum(.70-abs(q), (.90-t)*6.)
        relief = np.minimum(blade, np.maximum(abs(q)-.525, (t-.87)*6.))
        gilt = .16*_step(relief, -.05, .09)
        q += sin(pi*q)*(.117-.273*_step(t, .67, .89))
        t -= .053*(1.-abs(q))*exp(-((t-.875)/.103)**2)
    release = 1.-exp(-6.*t)
    ripple = q-.26*t+.095*wing
    hollow = exp(-(ripple/.31)**2)*exp(-((t-.175)/.19)**2)
    roll = .72*(1.-q*q)*sin(3.3*t+.25*wing) + .43*q*sin(4.8*t)
    roll += .62*release*cos(5.*ripple-2.*t)*exp(-3.3*t)-.81*hollow
    if little:
        w = 2.35+7.85*t+1.7*t*(1.-t)
        x = 3.14 + (14.9-.69*wing)*t + w*q + 1.66*sin(pi*t)
        h = -1.4 - (57.+wing)*t + t**3*(6.7*(1.-abs(q))+2.25*q)
        d = 2.38 + .64*roll + .62*t*t
        stock, line = .70, .78
    else:
        w = 2.87+11.3*t+.95*release
        x = 4.47+(26.3+.61*wing)*t + w*q - 2.13*sin(1.33*pi*t)
        h = -3.6-(79.3-.82*wing)*t + 6.2*q*t**2 - 1.1*(1.-q*q)*t**4
        d = 3.52 + roll + 3.75*t**2 + .63*wing*q*t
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
    """Three narrow, domed, leaf-shaped inlays over the actual short-tail net."""
    t, b = np.meshgrid(np.linspace(0., 1., 10), np.linspace(-1., 1., 5), indexing="ij")
    shapes, quads, charts = [], [], []
    for i, side in enumerate((-1, 0, 1)):
        half = .023 + .125*sin(pi*t)**.88
        if side:
            u = side*(.117+.436*t)
            v = .89 - .065*sin(.81*pi*t) + b*(.004+.015*sin(pi*t))
        else:
            u = half*b
            v = .889 - .127*t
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
    """Unfurl from a tight gathering under the knot into two long bias cuts.
    Neither tail shares a vertex with its neighbour or bridges the tail root.
    """
    rows = np.r_[np.linspace(0., .95, 64), .965, .976, .982, .988, .995, 1.]
    t, q = np.meshgrid(rows, _edge_columns(), indexing="ij")
    spread = 1.-exp(-7.4*t)
    turn = .058*sin(1.6*pi*t+.4*side)*t
    centre = .089 + .353*spread + .167*t + turn
    half = .048 + .120*(1.-exp(-3.5*t)) + .039*t
    angle = pi-side*(centre+half*q)
    # Advance the inner point below the outer. Pick an actual height on each
    # rib so a change in rear-panel length does not turn the slash inside out.
    target = 1.068-(.36+.011*side)*t + (.047*q-.009*(1.-q*q))*t**2
    aa = np.linspace(pi-.95, pi+.95, 79)
    vv = np.linspace(0., .79, 57)
    zs = skirt.point(aa[:, None], vv[None, :])[..., 2]
    levels = np.linspace(.605, 1.088, 90)
    chart = np.stack([np.interp(levels, s[::-1], vv[::-1]) for s in zs])
    down = _lookup(chart, angle, target, aa, levels)
    # Compress the two warp pleats at the throat. The broader low one rolls
    # through the diagonal and ends on the opposite bank of each ribbon.
    pinch = exp(-((q-.21+.33*t)/.26)**2 - ((t-.14)/.158)**2)
    sweep = 2.85*cos(4.64*q-3.5*t+.32*side)*(1.-t) - 2.42*pinch
    sweep += 3.65*(1.-q*q)*sin(4.*t+.29*side)+1.62*q*sin(5.4*t)
    extra = 3.25 + 2.95*spread + sweep*spread + 6.*exp(-10.*t)
    extra += 3.25*t**4*(1.+sin(3.85*q+1.32*side))
    ridge = .5+.5*cos(5.6*q+2.45*t-.31*side)
    sheen = exp(-((q+.51-.37*t-.14*side)/.21)**2)
    pinch += (.24*ridge**2+.30*sheen)*_step(t,.036,.31)*(1.-.36*t)
    extra += (2.1*ridge+1.1*sheen)*spread
    p = skirt.point(angle, down, extra*.001)
    # Only the hidden section of the top is drawn up inside the cinch.
    gathered = np.stack((side*(9.+4.3*q+142.*t), 89.+172.*t+1.3*q, 1068.-361.*t), -1)*.001
    p += (gathered-p)*_step(t, .115, 0.)[..., None]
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
    """Opposed pavilion and crown with staggered star facets; no opaque decal."""
    seg = 12
    base = np.arange(seg)*2.*pi/seg
    rings = [(1., .12, 0.), (.81, 2.29, .5), (.52, 3.37, 0.)]
    xyz = [plane.pt(0., 0., -1.91)]
    for r, height, skew in rings:
        a = base + skew*2*pi/seg
        xyz.extend(plane.pt(8.36*r*cos(a), 10.47*r*sin(a), height))
    xyz.append(plane.pt(-.76, -.39, 3.94))
    faces, slots = [], []
    for j in range(seg):
        a, b = j+1, 1+(j+1)%seg
        faces.append((0, b, a))
        slots.append(0)
        for level in (0, 1):
            hi, lo = a+seg, b+seg
            # Raise contrasting reflection planes on the upper left and in
            # the opposite lower pool. Each triangle is an actual facet.
            if level:
                faces.extend(((a, b, lo), (lo, hi, a)))
                slots.extend(((2,1,0,1,4,2,1,2,3,3,2,1)[j], (1,1,1,2,3,1,2,3,3,2,1,1)[j]))
            else:
                faces.extend(((a, b, hi), (hi, b, lo)))
                slots.extend(((1,3,1,1,2,0,0,1,2,1,0,0)[j], (0,2,1,0,4,1,1,2,3,2,1,1)[j]))
            a, b = hi, lo
        faces.append((a, b, len(xyz)-1))
        slots.append((1,1,1,1,1,2,2,3,3,2,2,1)[j])
    points, faces = np.asarray(xyz), np.asarray(faces)
    xy = (points-plane.origin) @ np.stack((plane.ux, plane.vx)).T
    uv = xy[faces]/(36., 22.) + (.74, .5)
    uv[::6, :, 0] = 1.-uv[::6, :, 0]
    _hardware(ctx, "sapphire", points, faces, uv.reshape(-1, 2), colours, np.asarray(slots), .26)


def _calyx(ctx, seat, gold):
    """Four trefoil claws. The leaf keel stands proud; the heel tucks under the lip."""
    verts, faces, uv = [], [], []
    for i in range(4):
        a = pi*.5*i
        out = cos(a)*seat.ux + sin(a)*seat.vx
        cross = -sin(a)*seat.ux + cos(a)*seat.vx
        base = seat.origin + out*(9.2 if not i%2 else 11.5) + seat.n*.61
        for stem in (-1, 0, 1):
            axis = out*cos(.89*stem) + cross*sin(.89*stem)
            width = cross*cos(.89*stem) - out*sin(.89*stem)
            reach, breadth = (3.93, 1.41) if stem == 0 else (2.93, .87)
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
    seat = place(0.*heights, heights, 0.*heights+16.4).xyz*1000.
    tilt = np.clip((seat[2, 1]-seat[0, 1])/16., .12, .68)
    plane = ornament.Plane.rolled(seat[1], (0., -1., tilt))
    profile = ((.95,-2.3,0), (1.,-1.8,0), (1.,.08,0), (.977,.57,0),
               (.932,.89,0), (.88,.79,0), (.858,.45,0), (.825,.51,0),
               (.79,.22,0), (.776,-.33,0), (.77,-1.58,0), (.818,-2.29,0))
    outline = ornament.Lame(1.25, 1., 16, 160)
    v, f, s, _ = ornament.bezel(plane, outline, profile, 10.18, 1.)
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
            weight = brush.ramp(press, .043, .904, 0., .89)
            for key, colour, valley in (("Base", light, shade[0]), ("Shade", dark, shade[1])):
                brush.link(brush.mix(weight, toon.lin(colour), toon.lin(valley)), tree.nodes["TOON"].inputs[key])
            pale = tag == "pearl"
            toon.finish(m, toon.Matter(thread=.094, pitch=.000435, grain=.016, grain_size=.00074,
                                        form=.215, soft=.039, pen=.025, occ=.24, fuzz=.024, trans=.046))
            toon.silk(m, wide=None if pale else "#8787AE", peak="#ECEBFF",
                      broad=.067 if pale else .21, narrow=.091 if pale else .19, shade=.36,
                      thread=.18, wave=.036, band=.062 if pale else .127, flat=.53)
            m["bow_silk"] = True
        return m

    thread = toon.gold("bow_braid", [(0.,"#9D634C"), (.28,"#CA8D6D"), (.47,"#E5B88E"),
        (.57,"#FFE2C1"), (.64,"#F5CAA4"), (.83,"#C78A69"), (1.,"#FFDFBD")], wrap=(.00063, .055))
    gold = toon.gold("jewel_vermeil", [(0.,"#845044"), (.30,"#B47854"), (.43,"#FAD1A8"),
        (.54,"#FFFBE8"), (.62,"#E5B88E"), (.82,"#AD6448"), (1.,"#FFF2D7")])
    blue = ([bolt("midnight", "#303154", "#191D3D", ("#181A38", "#10112A")),
             bolt("lining", "#262749", "#171730"), bolt("corded", "#353353", "#1A1C38"), thread], "#100F28")
    pearl = ([bolt("pearl", "#FFF9FB", "#D8D0E3", ("#C6BFD9", "#ACA1C3")),
              bolt("taffeta", "#EDE7F2", "#C5BDD8"), bolt("welt", "#F6EEF7", "#CBBFD9")], "#3B3151")
    clip = ([thread, gold, gold], "#352030")
    colours = [toon.toon("jewel_"+tag, a, b, cast=.47, rim=.87, spec=.45, spec_size=.94, glow=.075)
               for tag, a, b in (("abyss", "#243772", "#12214D"), ("sea", "#3E78C4", "#274782"),
                                 ("wave", "#69B5EE", "#416FB4"), ("ice", "#A9E7FF", "#699DDB"),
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
