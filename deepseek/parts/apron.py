"""The short apron: gathered between two waist holds, flat-bound over a returning flounce.

Cut dimensions are metres in the front elevation. Only the skirt owns the cross
sections, the distribution of gores, and the rig. The needle and the facing
share the very same coordinates as the pressed ground.
"""
from __future__ import annotations

import numpy as np
from numpy import cos, exp, pi, sin

from common.cloth_panels import Patch, Turnover, normals, unit
from common.gathers import Gathers
from common.runtime import NATIVE

from .whale_weave import _inlay


def _ease(a, b, x):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


class _Lay:
    """Tabulate a front projection, including the angular registration of each sample.

    The front edges of the outer gores make a step. A tensioned sheet bridges
    small flutes, but must not cut across their high points. Filter only depth,
    never a support angle. Keep the rough surface as a limit on that filtering.
    """
    def __init__(self, skirt):
        self.skirt = skirt
        angles = np.linspace(-1.35, 1.35, 271)
        grain = np.linspace(0., .90, 167)
        self.x = np.linspace(-.225, .225, 301)
        self.z = np.linspace(.573, 1.085, 257)
        a, v = np.meshgrid(angles, grain, indexing="ij")
        p = skirt.point(a, v)
        seat = _ease(1.075, 1.033, p[..., 2])
        p = skirt.point(a, v, .0036 + .009*seat)
        rows = np.empty((len(self.z), len(angles), 3))
        for i, line in enumerate(p[:, ::-1]):
            for k, values in enumerate((line[:, 0], line[:, 1], grain[::-1])):
                rows[:, i, k] = np.interp(self.z, line[:, 2], values)
        self.table = np.empty((len(self.z), len(self.x), 3))
        for j, (x, y, t) in enumerate(rows.transpose(0, 2, 1)):
            # Beyond the cut a gore can reverse its X projection.
            x = np.maximum.accumulate(x)
            for k, values in enumerate((y, angles, t)):
                self.table[j, :, k] = np.interp(self.x, x, values)
        raw = self.table[..., 0]
        laid = raw.copy()
        # Stretch across the openings and narrow skirt tucks. Let the cloth
        # bridge their hollows more freely than it can sink into their crests.
        for axis, step in ((1, 10), (0, 5), (1, 7), (0, 3), (1, 4), (0, 2), (1, 2), (1, 1)):
            f = np.arange(laid.shape[axis])
            ends = (np.take(laid, np.maximum(f-step, 0), axis=axis)
                    + np.take(laid, np.minimum(f+step, f[-1]), axis=axis))
            laid = .5*laid + .25*ends
        slack = np.where(laid < raw, .008, .002)
        self.table[..., 0] = raw + slack*np.tanh((laid-raw)/slack)
        # Slip the sheeting under the actual belt. At a window the skirt alone
        # sits too far back to carry the waist seam or clear its brocade facing.
        belt, angle, _, _ = _sash()
        front = belt[abs(angle[:, 0]) <= pi/2.]
        tracks = np.array([[np.interp(self.x, row[:, 0], row[:, k]) for k in (1, 2)]
                           for row in front.transpose(1, 0, 2)[::-1]])
        lip = np.stack([np.interp(self.z, z, y) for y, z in tracks.transpose(2, 1, 0)], 1)
        seat = lip + .0025 + .00385*_ease(.036, .067, abs(self.x))
        # As the belt ends, allow the underlying full-width gores to take
        # over before the flounce swings round the hip.
        hold = np.minimum(0., seat-self.table[..., 0])
        self.table[..., 0] += hold*_ease(1.037, 1.065, self.z[:, None])

    def place(self, x, z, lift):
        def index(value, axis):
            f = np.clip((value-axis[0])/(axis[1]-axis[0]), 0., len(axis)-1.)
            i = np.minimum(f.astype(int), len(axis)-2)
            return i, (f-i)[..., None]

        i, u = index(x, self.x)
        j, v = index(z, self.z)
        tab = self.table
        low = tab[j, i]*(1-u) + tab[j, i+1]*u
        high = tab[j+1, i]*(1-u) + tab[j+1, i+1]*u
        y, a, t = np.moveaxis(low*(1-v) + high*v, -1, 0)
        return np.stack((x, y-lift, z), -1), a, t


def _cut(u, t):
    """Bowed selvedges blend into a broad oval hem, without changing the waist pins."""
    half, radius = .151, .138
    q = np.minimum(t/.73, 1.)
    x = .073*(1-q)**3 + .121*3*q*(1-q)**2 + half*q*q*(3.-2.*q)
    z = 1.082*(1-q)**3 + 1.000*3*q*(1-q)**2 + .914*3*q*q*(1-q) + .816*q**3
    sweep = .63*np.maximum(0., (t-.73)/.27)
    x += half*(cos(sweep)-1.)
    z -= radius*sin(sweep)
    arc = pi/2.-.63
    # Spread the last diamonds radially. A plain ruled patch has two tangent
    # directions at each tip of this arc and would pinch its lining shut.
    du, dt = .134*(1.-abs(u)), .344*(1.-t)
    fan = du*dt/(du+dt+1e-8)*exp(-((du+dt)/.034)**2)
    return (x*u + half*t*t*(sin(arc*u)-u*sin(arc)) - .80*u*fan,
            z - radius*t*t*(cos(arc*u)-cos(arc)) + .74*fan)


def _inverse(x, z):
    """Recover cloth parameters, not texture-space estimates, at the needle."""
    u, t = x/.14, (1.082-z)/.397
    for _ in range(4):
        p, q = _cut(u, t)
        px, qx = _cut(u+.0001, t)
        py, qy = _cut(u, t+.0001)
        a, b, c, d = px-p, py-p, qx-q, qy-q
        k = .0001/(a*d-b*c)
        u += k*((x-p)*d-(z-q)*b)
        t += k*((z-q)*a-(x-p)*c)
    return u, 1.-t


def _press(x, z):
    """Drape between the two waist pins. Depth and thread colour share each fold."""
    drop = 1.066-z
    exposed = _ease(.001, .016, drop)
    h, tone = np.zeros_like(x), np.zeros_like(x)
    # Each span has two distinct run-outs. A broad, sloping lip ends at a
    # narrower crease, rather than repeating a dark line across the bib.
    # Drop, low point X, half span, rise, bias, breadth, roundness, relief (mm).
    for low, centre, span, rise, tilt, breadth, bend, depth in (
            (.024,  .006, .069, .023,  .005, .007, .68, 1.4),
            (.061, -.003, .086, .063, -.009, .013, .31, 2.1),
            (.125,  .004, .090, .098,  .021, .017, .53, 2.6),
            (.269, -.018, .131, .188, -.028, .044, .26, 4.6)):
        run = (x-centre)/span
        arm = np.hypot(run, .12)-.12
        arc = low - rise*(bend*arm**2 + (1.-bend)*arm) + tilt*run
        fade = _ease(1., .32, abs(run))
        width = breadth*(1.-.58*np.minimum(abs(run), 1.))
        q = (drop-arc)/width
        lip = exp(-((q+1.10)/1.32)**2)
        pinch = exp(-((q-.14)/.72)**2)
        h += depth*fade*(.71*lip - .57*pinch)
        tone += fade*(.51*pinch + .23*exp(-((q+.55)/1.21)**2))
        # A satin fold holds a thin violet return only on its slack side.
        tone += .16*fade*_ease(-.05, .21, q)*_ease(1.05, .63, q)
    # Long folds grow out of the binding; the lower bias swings across the
    # apron, releasing at the opposite hip. Guide points are in metres.
    # Start drop, length, three lateral controls, final breadth, relief (mm).
    for start, length, pin, bow, tip, spread, depth in (
            (.000, .111, -.060, -.053, -.019, .012, 2.5),
            (.000, .264, -.068, -.100, -.080, .022, 3.6),
            (.045, .305, -.108, -.134, -.010, .026, 3.4),
            (.000, .088,  .052,  .045,  .009, .009, 1.9),
            (.000, .210,  .068,  .071, -.014, .018, 3.2),
            (.000, .329,  .074,  .120,  .074, .023, 3.6),
            (.167, .222,  .118,  .090, -.044, .029, 3.9)):
        t = np.clip((drop-start)/length, 0., 1.)
        path = pin*(1.-t)**2 + 2.*bow*t*(1.-t) + tip*t*t
        d = np.sign(pin)*(x-path)/(.0045+spread*t)
        strength = _ease(1., .31, t)
        if start:
            strength *= _ease(start, start+.24*length, drop)
        crease = strength*exp(-((d+.16)/.78)**2)
        h += depth*(.69*strength*exp(-((d-1.12)/1.32)**2)-.81*crease)
        tone += .56*crease + .13*strength*exp(-((d+.52)/1.43)**2)
    # Embroidery stiffens a small area but does not flatten its surroundings.
    quiet = exp(-((x-.076)/.050)**4-((z-.759)/.043)**4)
    return (.0045*exposed*np.tanh(h/4.5)*(1.-.60*quiet),
            np.clip(tone*exposed*(1.-.64*quiet), 0., 1.))


def _edge(lay):
    """Follow the three-sided sewing line by its true spatial length."""
    side = np.linspace(.029, 1., 167)
    u = np.r_[-np.ones_like(side), np.linspace(-1., 1., 153)[1:-1], np.ones_like(side)]
    t = np.r_[side, np.ones(151), side[::-1]]
    x, z = _cut(u, t)
    p = lay.place(x, z, _press(x, z)[0])[0]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    normal = unit(np.stack((np.gradient(z), -np.gradient(x)), -1))
    scale = arc*(2*pi/arc[-1])

    def along(a):
        return tuple(np.interp(a, scale, field) for field in (x, z, *normal.T))

    return along, arc[-1]


def _flounce(lay, along):
    # Longer fans under the weight of the bib, narrower wing folds by the
    # waistband. Use unequal runs and change the lean on either side of centre.
    span = np.array([34, 45, 40, 58, 49, 61, 51, 59, 47, 69,
                     53, 58, 49, 62, 54, 57, 39, 43, 34], float)
    edges = 2*pi*np.r_[0., span.cumsum()]/span.sum()
    turns = np.array([81, 95, 91, 103, 95, 104, 97, 102, 93, 101,
                      96, 104, 97, 101, 94, 104, 97, 90, 82], float)
    n = np.arange(len(span))
    pattern = Gathers(edges, 28, turns, root=22., power=.85, endpoint=True,
                      shear=.056*sin(2.63*n+.3) + .037*np.tanh((9.-n)/2.))
    rows = np.r_[0., .04, .09, np.linspace(.16, .86, 12), .914, .956, .982, 1.]
    reach = pattern.smooth(1. + .067*cos(2.52*n+1.06))
    fullness = pattern.smooth(1. + .13*sin(2.17*n-.41))

    def section(t, a, y):
        _, z, _, nz = along(a)
        # Pin the first fold under the sash, then flare over the skirt.
        end = _ease(0., .36, np.minimum(a, 2*pi-a))
        width = (.0475 + .0165*nz**2)*reach*(.50+.50*_ease(1.048, .886, z))
        wave = (1.-(.18+.12*t)*(1.-y))*(.19+.81*end)
        sweep = -.0033 + t*width*wave
        sweep += .00044*end*exp(-((t-.956)/.046)**2)
        return sweep, y

    def place(a, inset, y):
        x, z, nx, nz = along(a)
        return np.stack((x+nx*inset, z+nz*inset, y), -1)

    pleats = pattern.loft(rows, section, place)
    x, z, ridge = pleats.points.transpose(2, 1, 0)
    t = rows[None, :]
    grain = pattern.grain[:, None]
    fold = grain-np.round(grain)
    # Leave a small lip under the welt. At the free edge a turned-up shoulder
    # curls in behind the neighbouring eye rather than cutting through it.
    slip = .0022*sin(4*pi*grain + 1.35*t)*sin(pi*t)*(1.-t)
    release = _ease(1.071, 1.031, z)
    free = _ease(0., .0065, pleats.height.T)
    # Let the crests roll towards the skirt again at the outer selvage.
    curl = .0031*_ease(.81, 1., t)*(.24+.76*ridge)
    crest = (.0014+.021*t)*fullness[:, None]*ridge
    # At the hip, the inclined skirt consumes part of the setback in depth.
    # Keep a full seam allowance behind the bib until the fold clears it.
    setback = .00261 + release*(.00042 + .00115*(1.-free))
    height = -setback + release*free*(.0034*t + crest + slip - curl)
    height += _press(x, z)[0]*(1.-free)
    p, a, v = lay.place(x, z, height)
    # The bias can bend freely between adjacent pins rather than reproducing
    # each of the foundation pleats. Preserve the first rail seated in the seam.
    for _ in range(2):
        p[1:-1, 1:] = (p[:-2, 1:]+2.*p[1:-1, 1:]+p[2:, 1:])*.25
        p[:, 2:-1] = (p[:, 1:-2]+3.*p[:, 2:-1]+p[:, 3:])*.2
    dart = exp(-(abs(fold+.047*sin(2.1*grain+1.8*t))/(.062+.153*(1.-t)**2))**2.4)
    underside = exp(-((t-.34-.21*ridge)/.195)**2)
    shadow = .69*dart*(1.-.44*t) + (.24+.22*underside)*(1.-ridge)
    shadow += .13*exp(-((t-.91)/.049)**2)
    return p, a, v, np.clip(shadow, 0., 1.)


def _binding(lay, along, length):
    # Folded bias, two couched edges and running picks on the inner foot.
    steps = int(length/.0053)
    arc, d = np.meshgrid(np.linspace(0., 2*pi, 3*steps+1),
                         np.array([-6.9, -6.45, -6., -5.4, -4.7, -3.7, -2., -1.3,
                                   -.76, -.23, .18, .54])*.001, indexing="ij")
    x, z, nx, nz = along(arc)
    x, z = x+nx*d, z+nz*d
    sewn = exp(-((d+.0054)/.00059)**2)
    cord = exp(-((d+.00076)/.0008)**2)
    pick = (.5+.5*cos(steps*arc))**2
    p, a, v = lay.place(x, z, _press(x, z)[0])
    # A projected allowance vanishes on the steep side of a waist dart.
    # Convert the sewn depth to a front offset at the local crossing angle.
    incidence = np.maximum(.60, -normals(p)[..., 1])
    p[..., 1] -= .00154/incidence + .00039*cord + .00021*pick*sewn
    return p, a, v, .52*sewn*(1.-.71*pick) + .25*exp(-((d+.002)/.00049)**2)


def _sash():
    # The widening lower selvedge covers the skirt mouth. Two pressed diagonal
    # creases pull away from the tie, leaving the centre gently convex.
    a, t = np.meshgrid(np.linspace(-pi, pi, 160, endpoint=False),
                       np.r_[0., .018, .042, .067, np.linspace(.10, .90, 13),
                             .933, .958, .982, 1.], indexing="ij")
    s, c = sin(a), cos(a)
    z = 1.104-.0383*t - .00125*c**2 + .0013*s*c*(1.-t)
    gather = exp(-((t-.37-.27*sin(2.*a+.14))/.112)**2)*s**4
    crease = exp(-((t-.71+.19*cos(3.*a+.33))/.101)**2)*(.3+.7*s**2)
    d = .0383*np.minimum(t, 1.-t)
    press = exp(-((d-.00248)/.00077)**2)
    roll = .00053*exp(-((d-.0013)/.0011)**2) - .00023*press
    bulge = .0016*sin(pi*t) - .00153*gather - .00104*crease + roll
    x = (.1059+.0118*t*t + bulge)*s
    y = -.0172 - (.0963+.0038*t*t + bulge)*c
    return np.stack((x, y, z), -1), a, np.zeros_like(t), .64*gather+.4*crease+.33*press


def _charts(net, u, v, ring, steps):
    """The two plies have opposing grain direction; give the rolls their own UV strips."""
    nc, nr = u.shape
    n = 2*(nc-int(not ring))*(nr-1)
    faces = net.faces[:n]
    i, j = net.col[faces], net.row[faces]
    a, b = u[i, j], v[i, j]
    if ring:
        a += (a.max(1, keepdims=True)-a > .5)
    charts = [np.stack((.01 + .98*a, np.where(net.mat[:n, None] == 1, .92-.44*b, .01+.44*b)), -1)]
    for k, m in enumerate((nc, nc) if ring else (2*(nc+nr-2),)):
        across = (np.arange(m)[:, None, None]+np.array([0, 0, 1, 1]))/m
        sweep = (np.arange(steps)[None, :, None]+np.array([0, 1, 1, 0]))/steps
        band = np.broadcast_arrays(.01+.98*across, .956+.031*k-.018*sweep)
        charts.append(np.stack(band, -1).reshape(-1, 4, 2))
    return np.concatenate(charts).reshape(-1, 2)


def _turn(lay, draft, thickness, *, ring=False):
    p, a, t, press = draft
    nc, nr = a.shape
    u, v = np.meshgrid(np.linspace(0., 1., nc, endpoint=not ring), np.linspace(1., 0., nr), indexing="ij")
    ns = normals(p, ring)
    if not ring and thickness >= .001:
        ns = unit(ns + np.array((0., -1.3, 0.)))
        # At a tangential corner the two outgoing boundary edges are nearly
        # parallel. Take the limit of both adjoining interior planes instead.
        ns[[0, -1], -1] = unit(ns[[1, -2], -1] + ns[[0, -1], -2])
    elif not ring:
        # The gathering stitches are closer than a ply is thick at the waist.
        # Spread the lining normal across both the grain and the tapered depth
        # so the reverse never pinches shut on a returning fold.
        for _ in range(2):
            for axis in (0, 1):
                strip = np.swapaxes(ns, 0, axis)
                ends = .65*strip[[0, -1]] + .35*strip[[1, -2]]
                strip[1:-1] = .25*(strip[:-2] + 2.*strip[1:-1] + strip[2:])
                strip[[0, -1]] = ends
        ns = unit(ns)
    steps = 3
    net = Turnover(rim=0., feather=0., steps=steps, allowance=0.).close(
        p, p, ns, u, v, thickness, 1., ring=ring, ends=True)
    uv = _charts(net, u, v, ring, steps)
    net.mat[2*(nc-int(not ring))*(nr-1):] = 2
    src = net.col, net.row
    weights = lay.skirt.weights(a[src], t[src])
    return net.points, net.faces, weights, uv, net.mat, press[src]


def _pieces(skirt):
    lay = _Lay(skirt)
    u, t = np.meshgrid(np.linspace(-1., 1., 107), np.linspace(0., 1., 138), indexing="ij")
    x, z = _cut(u, t)
    lift, dye = _press(x, z)
    p, a, v = lay.place(x, z, lift)
    ground = _turn(lay, (p, a, v, dye), .00148)
    yield "apron", ground, .00152
    cloth = Patch(p, normals(p), u, 1.-t)
    yield "whale", (*_inlay(cloth, _inverse, ground[2]), None), 0.
    along, length = _edge(lay)
    yield "frill", _turn(lay, _flounce(lay, along), .00068), .00095
    yield "facing", _turn(lay, _binding(lay, along, length), .00104), .00054
    yield "sash", _turn(lay, _sash(), .00194, ring=True), .00151


if NATIVE:
    from common import bl, toon

    def _fabric(name, light, shade, *, pressed=None, silk=0., yarn=False):
        tones = toon.Tones(half=(.17, .49), deep=(.25, (.82, .77, .92)), contact=.18, hug=.14)
        m = toon.toon("apr_"+name, light, shade, cast=.72, threshold=.067, rim=.47,
                      tones=tones, rim_depth=.006)
        if m.get("apr_finish"):
            return m
        if pressed:
            nt = bl.tree(m)
            b = toon.Builder(nt)
            pressure = b.n("ShaderNodeAttribute", attribute_name="apr_pressure").outputs["Fac"]
            amount = b.ramp(pressure, .055, .82, 0., .70 if name == "batiste" else .74)
            for key, base, deep in (("Base", light, pressed[0]), ("Shade", shade, pressed[1])):
                b.link(b.mix(amount, toon.lin(base), toon.lin(deep)), nt.nodes["TOON"].inputs[key])
        toon.finish(m, toon.Matter(thread=.34 if yarn else .075, pitch=.00051 if yarn else .00039,
                                   grain=.016, grain_size=.0008, form=.17, soft=.043, pen=.026,
                                   occ=.17, fuzz=.045, trans=.042))
        if silk:
            toon.silk(m, wide="#839CCA" if yarn else None, peak="#E6EEFF", broad=.08*silk,
                      narrow=.12*silk, shade=.33, thread=.23, wave=.028, band=.056*silk)
        m["apr_finish"] = 1
        return m


def build(ctx, skirt):
    """Fit to the installed skirt ribs. No extra chains or separate host-side assets."""
    if not NATIVE:
        return
    pearl = _fabric("batiste", "#FFF9FA", "#DDD4E5", pressed=("#D8CCDF", "#BCADC9"), silk=.38)
    lining = _fabric("lining", "#EDE6F4", "#C6BAD6", pressed=("#D1C7E1", "#B2A2C6"))
    bias = _fabric("purl", "#FFF9FC", "#D6CCDF", pressed=("#C4B7D1", "#A59CBB"), silk=.82)
    selvedge = _fabric("cord", "#EEE4F1", "#C8BDD6")
    thread = (_fabric("marine", "#454D81", "#31365E", silk=.84, yarn=True),
              _fabric("foam", "#FFFCFF", "#E6E4F1", yarn=True),
              _fabric("tide", "#343D72", "#282D59", silk=.62, yarn=True))
    for name, (p, faces, weights, uv, slots, press), width in _pieces(skirt):
        outer = bias if name in ("facing", "sash") else pearl
        dyes = thread if name == "whale" else (outer, lining, selvedge)
        obj = ctx.mesh("apr_"+name, p, faces, dyes, weights, uv=uv, mat_idx=slots,
                       outline=width, line="#403754", fine=int(name != "whale"),
                       crease=0., normals="keep")
        if press is not None:
            attr = bl.layer(bl.mesh(obj), "apr_pressure", "FLOAT", "POINT")
            bl.fill(attr.data, "value", np.clip(press, 0., 1.).astype(np.float32))
