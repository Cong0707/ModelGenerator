"""Lined bows, cut streamers and continuous gathered sleeves in bind-space metres."""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import numpy as np
    from scipy.interpolate import PchipInterpolator

    from common import cloth_pattern as pattern, design, mesh_io, ornament, ribbon_surface as ribbon
    from common import sleeve_cut as cut
    from common.top_geo import gnorm, lengths, ss, unit


    def _emit(ctx, name, mats, bind, grid, thickness, *, closed=False, dye=0, lining=0, edge=0, relief=0.):
        panel = pattern.Panel(grid, closed, equal_turn=closed, epsilon=1.e-9)
        cloth, slots = panel.sew(thickness, relief, dye, 0, edge)
        slots[cloth.m == 1] = np.broadcast_to(lining, (len(grid)-1, grid.shape[1]-1+closed)).ravel()
        weights = bind(cloth) if callable(bind) else bind
        return ctx.mesh(name=name, v=cloth.v, fs=cloth.f, mats=mats, weights=weights, mat_idx=slots,
                        uv=cloth.u, outline=.56*thickness, normals="keep", fine=1, crease=0.)


    def _trim(ctx, name, mats, bind, grid, gauge, trim):
        dye = ribbon.braid(grid, (1, -2), ground=0, thread=trim) if trim is not None else 0
        return _emit(ctx, name, mats, bind, grid, gauge, dye=dye, lining=int(len(mats)>1),
                     relief=_welt(grid, gauge) if trim is not None else 0.)


    def _welt(grid, gauge):
        q = np.linspace(-1., 1., grid.shape[1])
        return .22*gauge*np.exp(-((abs(q)-.86)/.085)**2)


    def tail(ctx, name, stations, normal, mats, bind, *, notch=0., skew=0., trim=None):
        """One free strip. Stations: (x, y, z, full width[, twist radians]).
        The V cut and signed bias are measured along the grain in metres.
        """
        p = np.asarray(stations, float)
        if (p.ndim != 2 or len(p) < 2 or p.shape[1] not in (4, 5) or not np.isfinite(p).all()
                or min(p[:, 3]) <= 0 or notch < 0):
            raise ValueError("Expected two or more XYZ stations with positive widths and optional twist")
        d = lengths(p[:, :3])
        if min(np.diff(d)) < 1.e-7 or notch + abs(skew) >= .5*d[-1]:
            raise ValueError("Coincident stations or a cut too deep for this streamer")
        n = max(25, 8*len(p)+1)
        c = ribbon.natural_path(p[:, :3], n)
        t = np.linspace(0., 1., n)[:, None]
        values = PchipInterpolator(d/d[-1], p[:, 3:])(t[:, 0])
        width = .5*values[:, :1]
        twist = values[:, 1:2] if p.shape[1] == 5 else 0.
        frame = ribbon.hanging_frame(c, unit(np.asarray(normal, float)))
        if np.any(np.linalg.norm(frame.normal, axis=1) < .99):
            raise ValueError("Streamer normal must not be parallel to the grain")
        side = frame.side*np.cos(twist) + frame.normal*np.sin(twist)
        frame = frame._replace(side=side, normal=np.cross(side, frame.forward))
        q = np.linspace(-1., 1., 21)[None, :]
        hem = ribbon.mitre(q, width, skew, notch)
        lift = width*(.105*(1-q*q) + .064*np.sin(5.6*q+3.8*t) + .058*q*np.cos(7.*t))
        advance = (hem.bias-hem.notch)*ss(max(.0, .7-1.5*(notch+abs(skew))/d[-1]), 1., t)
        grid = frame.surface(hem.across, lift, advance)
        return _trim(ctx, name, mats, bind, grid, min(.00125, .045*width.mean()), trim)


    def bow(ctx, name, center, normal, width, mats, bind, *, tails=0., roll=0., trim=None):
        """Two turned ears, a wrapped knot and optional forked drops. Width spans both ears.
        Supply [face, optional lining, ...], trim selects a braid slot; roll is clockwise in the mounting plane (radians).
        """
        if width <= 0 or tails < 0 or np.linalg.norm(normal) < 1.e-8:
            raise ValueError("A bow needs positive width, nonnegative drop and a mounting normal")
        plane = ornament.Plane.rolled(center, normal, roll)
        gauge = min(.00145, .0055*width)
        # The cloth travels out and back. The turn is deepest at midspan, with
        # two compressed folds emerging from the throat and a softer free lip.
        angle = np.linspace(0., np.pi, 41)[:, None]
        t, run = np.sin(angle), np.cos(angle)
        for sign, suffix in ((-1, "_a"), (1, "_b")):
            q = -sign*np.linspace(-1., 1., 21)[None, :]
            x = .032 + t*(.454 + .031*q - .024*q**6)
            z = q*(.057 + .155*ss(-.12, 1.03, t)) - (.061+.012*sign)*t*t
            z += (.009+.013*q)*np.sin(np.pi*t) + .015*t*run
            pleat = .017*np.sin(5.8*q+.65*t) - .022*np.exp(-((q+.13-.25*t)/.22)**2)
            h = .043 + .018*t + .025*q*t + .012*np.sin(np.pi*t)
            h += run*(.017 + .109*t*(1.-.45*q**4)) + pleat*(1.09-.62*t)
            h += .009*t*run*np.cos(3.*q+sign*.38)
            grid = plane.pt(sign*width*.5*x/x.max(), width*z, width*h)
            _trim(ctx, name+"_ear"+suffix, mats, bind, grid, gauge, trim)
            if tails:
                u = np.array((0., .30, .69, 1.))
                spread = min(.26*width, .42*tails)
                path = plane.pt(sign*(.044*width + spread*(u+.13*np.sin(np.pi*u))),
                                -.044*width-tails*u, width*(.013-.014*np.sin(4.*u)))
                w = min(width, 1.8*tails)*(.079+.135*ss(0., .88, u))
                poles = np.column_stack((path, w, sign*np.array((.1, -.13, .1, .22))))
                tail(ctx, name+"_tail"+suffix, poles, plane.n, mats, bind,
                     notch=min(.09*width, .20*tails), skew=sign*min(.027*width, .05*tails), trim=trim)
        # An open-ended binding wraps both roots. Its slightly flared hems stand proud.
        a = np.arange(32)[None, :]*(np.pi/16.)
        q = np.linspace(-1., 1., 13)[:, None]
        v = np.cos(a)*(.097+.011*q*q)
        x = q*(.073+.009*np.cos(2.*a)) + .004*np.sin(2.*a)
        h = .043 + (.066+.003*np.cos(5.*q))*np.sin(a) + .003*np.sin(4.*q+a)
        grid = plane.pt(width*x, width*v, width*h)
        return _emit(ctx, name+"_knot", mats, bind, grid, gauge, closed=True, lining=int(len(mats)>1),
                     relief=.52*gauge*ss(.64, 1., abs(q)))


    def _measure(frame, bone, vertices, t, radii):
        """Sample the actual arm envelope in sections; no dependency on ring order or vertex IDs."""
        length = np.linalg.norm(np.subtract(bone.tail, bone.head))
        if vertices is None or not t.size:
            return np.zeros_like(t), np.interp(t, (0., 1.), radii)
        rel = vertices - frame.centre
        run, x, y = rel@frame.axis/length, rel@frame.side, rel@frame.front
        stops = np.linspace(max(.0, t.min()-.05), min(1., t.max()+.05), 21)
        offsets, extents = [], []
        for d in stops:
            mask = abs(run-d) < .047
            if not mask.any():
                offsets.append(0.)
                extents.append(np.interp(d, (0., 1.), radii))
                continue
            offset = .5*(x[mask].min()+x[mask].max())
            offsets.append(offset)
            extents.append(np.hypot(x[mask]-offset, y[mask]).max())
        return tuple(PchipInterpolator(stops, values)(t) for values in (offsets, extents))


    def puff(t, start, stop, height, *, power=1.):
        """Add a rounded lobe between any two stations. Height may vary around the arm."""
        if start >= stop or power <= 0:
            raise ValueError("Expected an ordered puff interval and positive exponent")
        u = np.clip((t-start)/(stop-start), 0., 1.)
        return height*np.sin(np.pi*u)**power


    def folds(theta, progress, count, *, drift=0., warp=(0., 0.), power=None):
        """Unit longitudinal gathers. Scale by any local amplitude or puff envelope."""
        return cut.flutes(theta, progress, count, drift, warp, power=power)


    def taper(t, start, stop, delta):
        """Smooth signed change of radius; reverse the interval to work from the other end."""
        if start == stop:
            raise ValueError("Taper needs two different stations")
        return delta*ss(start, stop, t)


    def mount(grid, t, theta, station, angle):
        """Return anchor and outward normal at the nearest station and wrapped azimuth."""
        i = int(np.argmin(abs(t-station)))
        j = int(np.argmin(abs(np.sin((theta-angle)*.5))))
        return grid[i, j], gnorm(grid, True)[i, j]


    def sleeve(ctx, name, side, mats, *, rows=None, columns=64, section=None, regions=None,
               thickness=.00125, ease=None):
        """Single continuous arm tube. Stations run from shoulder (0) via elbow (1) to wrist (2).
        section(t, angle, fitted_radius, sign) -> (radius, axial_offset, face_relief) in metres.
        regions(cell_t, cell_angle, sign) -> (face_slots, lining_slots, edge_slot).
        Front is angle zero, positive towards the outside. Return (grid, t, angle) for attachments.
        """
        t = (np.linspace(0., 2., 81) if rows is None else np.asarray(rows, float))
        ease = design.value("body", "cloth_clearance") if ease is None else ease
        if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or min(np.diff(t)) <= 0
                or t[0] < 0 or t[-1] > 2 or columns < 4 or not 0 < thickness < ease):
            raise ValueError("Expected increasing stations in [0,2], at least four columns and room for lining")
        sign = {"L": 1, "R": -1}[side]
        bones = {b.name: b for b in ctx.bones}
        names = design.value("body", "names")
        objects = {ob.name: ob for ob in ctx.objs}
        upper, fore = (bones[part+"."+side] for part in ("upperarm", "forearm"))
        parts = [objects.get(names[part][side]) for part in ("upperarm", "forearm")]
        skin = [mesh_io.positions(ob.data) if ob is not None else None for ob in parts]
        t = t[:, None]
        theta = cut.turns(columns, sign)
        shoulder, elbow, wrist = (np.asarray(p, float) for p in (upper.head, fore.head, fore.tail))
        a, b = elbow-shoulder, wrist-elbow
        arm = cut.Section.straight(shoulder, a, sign)
        lower = cut.Section.straight(elbow, b, sign)
        mix = ss(.81, 1.19, t)
        axis = unit(arm.axis + mix*(lower.axis-arm.axis))
        centre = elbow + axis*np.where(t <= 1., np.linalg.norm(a), np.linalg.norm(b))*(t-1.)
        frame = cut.Section.straight(centre[:, None], axis[:, None], sign)
        r0, r1 = design.value("body", "forearm_radii")
        up = _measure(arm, upper, skin[0], t[t <= 1.], (r0, r0))
        low = _measure(lower, fore, skin[1], t[t > 1.]-1., (r0, r1))
        offset, radius = (np.concatenate((u, v))[:, None] for u, v in zip(up, low))
        # Smooth measurement jitter while retaining enough room on the inside of the bend.
        def smooth(y):
            for _ in range(4):
                y[1:-1] = .25*(y[:-2]+2*y[1:-1]+y[2:])
            return y
        centre = frame.centre + frame.side*smooth(offset)[..., None]
        frame = frame._replace(centre=centre)
        base = smooth(radius) + ease
        r, run, relief = (base, 0., 0.) if section is None else section(t, theta, base, sign)
        grid = frame.point(theta, r, run=run)
        dye, lining, edge = (0, 0, 0) if regions is None else regions(
            .5*(t[1:]+t[:-1]), theta-sign*np.pi/columns, sign)
        # Match the skin hand-off on the elbow bisector, also on the reverse and on the welt.
        def bind(cloth):
            span = 1.12*r0
            share = cloth.rep(ss(-span, span, (grid-elbow)@unit(arm.axis+lower.axis)))
            return [(bone, np.flatnonzero(w > 0), w[w > 0])
                    for bone, w in ((upper.name, 1.-share), (fore.name, share))]
        _emit(ctx, name, mats, bind, grid, thickness, closed=True, dye=dye,
              lining=lining, edge=edge, relief=relief)
        return grid, t, theta


    def sleeves(ctx, prefix, mats, **options):
        """Make a plain pair with [fabric], or supply sleeve() cut and region functions."""
        return {side: sleeve(ctx, prefix+"."+side, side, mats, **options) for side in ("L", "R")}
