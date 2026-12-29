"""Rest-space hairline: paired outlines, combed roots and an optical brow layer.

The loose silhouette supports the fittings. Only after contact is solved can the
part close over the crown; the cheek drapes then sample that finished surface.
"""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import math
    from typing import NamedTuple

    import bpy
    import numpy as np
    from mathutils import Vector
    from scipy.interpolate import CubicSpline, PchipInterpolator

    from common import bl, hairlock, hairlook, toon
    from common.catmull import smoothstep as fade
    from common.face_v8 import EYE_X, EYE_Z
    from common.groom import iter_sections, write_mesh
    from common.hair_dye import coat, point_field
    from common.mesh_io import positions
    from common.strand_math import joined_surface, smooth_rails


    class _Blade(NamedTuple):
        mark: str
        cut: str
        depth: float
        edge: tuple  # (height, inner x, outer x) in mm, signed across the part
        side: int = 1


    def _pair(mark, cut, depth, edge, offset=0.):
        return _Blade(mark, cut, depth, edge), _Blade(mark, cut, depth + offset, edge, -1)


    # The cheek rolls share a lead-in but leave the temple at different heights.
    _WING = ((1655,46,75), (1626,54,85), (1595,59,89), (1571,62.5,89), (1559,58.5,85), (1548,54.,75),
             (1541,50.6,65), (1537,45.6,53), (1535.9,40.4,40.4))
    _FOLD = ((1655,39,58), (1628,47,68), (1604,54,74), (1581,60,77), (1569,62.4,75), (1559,57.65,69),
             (1551,52.6,60.5), (1546,49.5,52), (1544.6,44.6,44.6))
    _TURN = ((1624,71,73), (1606,67,83), (1580,66,88), (1558,60,87), (1542,52,76), (1536,48,69), (1530,44,60),
             (1526,40,49), (1525,37.5,37.5))
    _LONG = ((1624,71,73), (1606,67,83), (1580,66,88), (1557,60,86), (1544,53,78), (1536,49,70), (1521,45,61),
             (1511,41,49), (1505,35,35))
    _THREAD = ((1660,6,8), (1630,16,17.6), (1610,19.8,21.1), (1592,17.2,18.8), (1588,16.2,17.5), (1582,14.9,14.9))
    _GLINT = ((1660,16,17.4), (1635,14,15.8), (1615,7,8.8), (1605,-1,1), (1600,-6,-4.5), (1597,-11,-11))

    # Mirror in bag order, not in depth. None leaves a wisp on its own guide.
    _OUTLINES = {
        "fringe": (
            *_pair("U0", "wide", 3.5, ((1660,-12,14), (1638,-12,17), (1612,-10,17), (1595,-7,12), (1583,-5,7),
                    (1575,.5,.5)), .8),
            *_pair("U1", "wide", 4.5, ((1660,7,36), (1635,12,36), (1614,11,33), (1596,11,20.4), (1586,15,15))),
            *_pair("U2", "wide", 4.3, ((1660,25,50), (1635,32,57), (1613,43,62), (1600,48,59), (1594,54,54))),
            *_pair("U3", "wide", 4., ((1660,40,63), (1636,51,70), (1610,56,76), (1596,61,72), (1587,65,65))),
            *_pair("A1", "blade", -4., ((1660,-8,16), (1633,-9,20), (1613,-7,22), (1601,-3.5,21.5),
                    (1590,-6.1,17.8), (1583,-5.75,12.4), (1577,-5.4,4.6), (1573,-6.1,-1.0), (1570,-9,-5.5),
                    (1569,-11.3,-11.3)), -3.),
            *_pair("A2", "blade", -1., ((1660,9,34), (1632,13,36), (1612,11,35.5), (1600,10.5,27.7),
                    (1589,14.35,21.), (1581,12.9,15.7), (1577,9.,10.9), (1575.5,8.1,8.1))),
            *_pair("A3", "blade", -1., ((1660,28,50), (1635,33,56), (1616,38,59), (1600,42.2,58),
                    (1592,47.2,52.3), (1588,48.7,51.), (1584.9,49.5,49.5))),
            *_pair("A4", "blade", 0., ((1660,42,60), (1636,48,69), (1610,50,73), (1592,54,71), (1581,59,67),
                    (1574,62,62))),
            *_pair("B1", "blade", 2., ((1660,0,16), (1634,0,18), (1614,-2,12), (1597,2,2))),
            *_pair("B2", "blade", 2., ((1660,20,35), (1634,22,34), (1616,21,33), (1598,23,23))),
            *_pair("B3", "blade", 2., ((1660,46,58), (1638,50,64), (1616,52,65), (1596,58,58))),
            _Blade("B4", "blade", -7.1, ((1660,-8,4), (1640,-12,9), (1622,-10,8), (1611,-6,5), (1605,-1,-1))),
        ),
        "fringe_fine": (None, *_pair("thread", "hairline", -9.1, _THREAD, -.5), None),
        "fringe_light": _pair("glint", "thin", -10.3, _GLINT, -1.),
        "curls": tuple(blade for side in (-1, 1) for blade in (
            _Blade("wing", "wide", 0., _WING, side), _Blade("fold", "leaf", -4.6, _FOLD, side),
            _Blade("return", "thin", 5., _LONG if side < 0 else _TURN, side), None, None)),
    }
    _TEMPLE = {"wing", "fold", "return"}
    _INSET = {"A3": (1.8, 1612., 1645., 1694., 1665.), "A4": (4.3, 1610., 1640., 1695., 1660.)}
    _BROW = PchipInterpolator([1500, 1538, 1570, 1600, 1622, 1640, 1660], [-69, -77, -74, -80, -82, -77, -63])
    _DOME = CubicSpline([1600, 1610, 1621, 1630, 1640, 1650, 1660, 1672, 1684, 1694, 1700],
                        [-80, -81.35, -81.95, -80.1, -75.25, -68.2, -59.1, -47.4, -35.2, -22, -10])


    def _ease(a, b, x):
        t = np.clip((x-a)/(b-a), 0., 1.)
        return t**3 * (10. + t*(6.*t - 15.))


    def _zone(x, a, b, c, d):
        return fade(a, b, x) * fade(c, d, x)


    def _volume(region, base):
        """Shape the entire peel, including the buried ring and untouched fine locks."""
        x, y, z = (base*1000.).T
        ax, side = np.abs(x), np.sign(x)
        if region.startswith("fringe"):
            peel = fade(1696., 1584., z)
            x *= .925 + .006*peel
            y *= .923 - .115*peel*fade(-48., -94., y)
            y += 1.6*peel
            y -= 7.4*_zone(z, 1608., 1632., 1684., 1650.)*np.exp(-(ax/25.)**2)
            z = 1574. + .987*(z-1574.) + peel*(3.8 - 10.6*np.exp(-(ax/15.)**2))
        elif region == "curls":
            turn = _zone(z, 1590., 1536., 1487., 1520.)
            x *= .916 - .092*turn - .063*turn*fade(70., 44., ax) + .037*fade(103., 128., ax)
            y *= .905
            y -= 6.*turn*fade(83., 45., ax)
            temple = _zone(z, 1551., 1570., 1604., 1583.)*fade(83., 64., ax)
            x += side*4.5*temple
            y += 4.8*temple
            z = 1564. + .93*(z-1564.)
        elif region == "buns":
            low = fade(1625., 1586., z)
            x *= .85 + .045*fade(1632., 1599., z)
            x += (2.8 + 5.4*fade(130., 149., ax))*low*fade(100., 123., ax)*(side > 0.)
            y = 22. + .846*(y-22.)
            z = 1612. + .88*(z-1624.) + 3.9*low
        elif region == "crown":
            x *= .943 + .039*fade(1607., 1582., z)
            y = 13. + .837*(y-13.)
            z = 1550. + .997*(z-1550.)
        elif region == "ahoge":
            x = 1.165*x - (9.3 + 2.*fade(0., -13., x))*fade(1700., 1734., z)
            y *= .887
            z = 1700. + 1.112*(z-1700.)
        else:  # join the shoulder falls without touching their lower guides
            hold = fade(1412., 1540., z)
            x *= 1. - (.13 if region == "face_locks" else .168)*hold
            y *= 1. - .08*hold
            if region == "face_locks":
                temple = _zone(z, 1547., 1564., 1625., 1601.)*fade(98., 72., ax)
                x += side*6.1*temple
                y -= 3.2*temple
            z -= hold*.08*(z-1560.)
        return np.column_stack((x, y, z))*.001


    def _comb(blade, section, rings):
        """Fit whole rails to one sagittal spline, never smooth between leaves."""
        mark, depth = blade.mark, blade.depth
        raw = rings*1000.
        station = raw[..., 2].mean(axis=1, keepdims=True)
        if mark == "return":
            # Extend only the buried lead of the low return, following its own side.
            sign = np.sign(raw[0, :, 0].mean())
            lift = _ease(1605., 1621., station)
            mid = CubicSpline([1604., 1609., 1616., 1631.], [-33.7, -38.9, -41.5, -43.5] if sign > 0.
                              else [-41.3, -43.4, -44.6, -46.])
            raw[..., 0] -= sign*6.5*lift
            raw[..., 2] += 11.*lift
            raw[..., 1] += _ease(1605., 1611., station)*(mid(station + 11.*lift) - raw[..., 1].mean(1, keepdims=True))
            rings[:] = raw*.001
            return

        weight = _ease(1605., 1626., station)
        if mark != "fold":
            weight *= _ease(1699., 1675., station)
        arc = hairlock.way(raw.mean(1)[:, [0, 2]])
        fair = smooth_rails(raw, arc, 7.5 if mark in _TEMPLE else 6., linear=False)
        x = fair[..., 0]
        z = station + (fair[..., 2] - fair[..., 2].mean(1, keepdims=True))
        if mark in _INSET:
            inset, a, b, c, d = _INSET[mark]
            x -= np.sign(x)*inset*_ease(a, b, station)*_ease(c, d, station)
        if mark == "fold":
            z += 7.5*_ease(1618., 1679., station)
            center = x.mean(1, keepdims=True)
            x = center + (x-center)*(1. - .92*_ease(1651., 1678., station))

        over = _ease(1622., 1666., station)
        y = _DOME(z) + (.0064 - .00125*over)*x*x + (8.5-5.*over)*_ease(37., 71., x)
        if mark == "wing":
            lip = .5 - .5*np.sign(x.mean())*section.x
            y += over*((.65 if blade.side < 0 else 2.5) + 14.*lip**2)
        elif mark == "fold":
            y += 4.9*_ease(1658., 1678., station)
        elif mark == "A1":
            depth *= 1. - .07*over
            if blade.side < 0:
                depth += 2.15*_ease(1630., 1675., station)
        elif mark in ("A2", "A3"):
            depth -= 1.35*over
        elif mark == "A4":
            depth += 3.6*_ease(1610., 1637., station)
        elif mark == "B3":
            depth += 4.*over
        elif mark == "B4":
            depth += 6.3*_ease(1605., 1634., station)
        if blade.side < 0 and mark in ("U3", "A4", "B3"):
            depth += 4.6*_ease(1618., 1665., station)
        fine = mark in ("thread", "glint")
        if fine:
            depth *= 1. - .28*over
        radius = .5*np.ptp(x, axis=1, keepdims=True)
        y += depth - (.20 if fine else .145)*radius*section.y
        rings += weight[..., None]*(.001*np.stack((x, y, z), axis=-1) - rings)


    def _cut(blade, base, points, ha, wd, cols):
        """Re-loft the exposed edge by distance from its first descent through the brow."""
        section = hairlock.SEC[blade.cut]
        if len(section.x) != cols:
            raise ValueError(f"{blade.mark}: expected {blade.cut} rings, got {cols} columns")
        path = np.vstack((base[:-1].reshape(-1, cols, 3).mean(1), base[-1]))*1000.
        distance, old_z = hairlock.way(path), path[:, 2]
        guide = np.asarray(blade.edge, float)
        level = guide[0, 0]
        start = np.argmax(old_z <= level)
        pair = slice(start-1, start+1)
        lead = np.interp(level, old_z[pair][::-1], distance[pair][::-1]) if start else 0.
        t = np.clip((distance-lead)/(distance[-1]-lead), 0., 1.)
        arc = hairlock.way(guide*(1., .707, .707))
        z, inner, outer = PchipInterpolator(arc/arc[-1], guide, axis=0)(t).T
        side = blade.side
        if blade.mark == "A2":
            outer += (2.18 if side < 0 else -.55)*_zone(z, 1618., 1596., 1575., 1588.)
        radius = (outer-inner)*.5
        x = side*(outer+inner)[:, None]*.5 - radius[:, None]*section.x
        h = z[:, None]
        y = _BROW(z)[:, None] + .0064*x*x
        y += 8.5*fade(42., 66., x)*fade(1576., 1603., h)
        if blade.mark in _TEMPLE:
            x += (.38 if side < 0 else -.27)*_zone(h, 1595., 1579., 1554., 1567.)*fade(78., 61., np.abs(x))
            y += 6.*fade(1560., 1532., h)*fade(72., 50., np.abs(x))
            x -= side*.74*fade(1565., 1558., h)*fade(1541., 1554., h)
            x += side*1.2*fade(1566., 1572., h)*fade(1588., 1576., h)
        else:
            travel = 2.6 if blade.mark == "U0" else (8.6 if blade.depth < 0. else 5.2)
            y += travel*(fade(1608., 1573., h)*fade(43., 15., np.abs(x)))
        thickness = .20 if blade.cut in ("thin", "hairline") else .145
        y += blade.depth - thickness*radius[:, None]*section.y
        target = np.stack((x, y, np.broadcast_to(h, x.shape)), axis=2)
        w = fade(level, level-29., old_z) if start else fade(0., .28, t)
        blend = np.r_[np.repeat(w[:-1], cols), 1.]
        points += blend[:, None]*(.001*np.vstack((target[:-1].reshape(-1, 3), target[-1, :1])) - points)
        rings = points[:-1].reshape(-1, cols, 3)
        _comb(blade, section, rings)
        # The brow probe and the wash both read the actual distance to the single tip.
        thin = 1. - fade(1.2, 7.5, radius)
        wd += blend*(np.r_[np.repeat(thin[:-1], cols), 1.] - wd)
        arc = hairlock.way(np.vstack((rings.mean(1), points[-1])))
        ha[:, 2] = np.r_[np.repeat(arc[-1]-arc[:-1], cols), 0.]


    def _hook(base, points, sections):
        """Bend the low return under the star; section bounds already describe whole islands."""
        for lo, hi, cols in sections:
            x, _, z = (base[lo:hi]*1000.).T
            if not (x.min() > 100. and z.max() < 1640. and z.min() < 1587.):
                continue
            if cols != len(hairlock.SEC["thin"].x):
                raise ValueError("Expected a fine return on the bun")
            keys = [(87.,24.,1604.,2.5), (94.,17.,1593.,5.5), (105.,12.,1585.,6.6), (117.,10.,1582.8,5.5),
                    (129.,10.,1583.8,4.4), (137.,11.,1587.,2.6), (140.,13.,1592.,1.55), (140.8,15.,1598.,0.)]
            rings = points[lo:hi-1].reshape(-1, cols, 3)
            sample = PchipInterpolator(np.linspace(0., 1., len(keys)), keys, axis=0)
            rail = sample(np.linspace(0., 1., len(rings)+1))
            line, width = rail[:, :3], rail[:-1, 3]
            dx, _, dz = np.gradient(line, axis=0)[:-1].T
            normal = np.column_stack((dz, np.zeros(len(rings)), -dx))
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            theta = np.arange(cols)*(2.*np.pi/cols)
            rim = normal[:, None]*np.cos(theta)[:, None] + np.array([0., .55, 0.])*np.sin(theta)[:, None]
            rings[:] = (line[:-1, None, :] + width[:, None, None]*rim)/1000.
            points[hi-1] = line[-1]/1000.


    def _petals(points, sections):
        """Seat opposing petals on the cleared dome without flattening the outer turns."""
        if len(sections) != 18:
            raise ValueError("Expected nine petals on each bun")
        for lo, hi, cols in sections:
            rings = points[lo:hi-1].reshape(-1, cols, 3)
            arc = hairlock.way(rings.mean(1))
            fair = smooth_rails(rings, arc, 3.4 if cols > 6 else 2.3, linear=False)
            blend = .88*_ease(0., 10., arc)*_ease(0., 10., arc[-1]-arc)
            rings += blend[:, None, None]*(fair-rings)
        x, y, z = points.T
        reach, back, up = np.abs(x), y-12., z-1600.
        seat = np.where(x > 0., 96.48, 96.15) + .33*(reach-70.)
        seat -= .003*back*back + .13*up + .002*up*up
        x[:] = np.sign(x)*3.8*np.logaddexp(reach/3.8, seat/3.8)
        y += _ease(20., 9., y)*_ease(113., 98., np.abs(x))*_ease(1598., 1620., z)


    def _support_edges(mesh, sections):
        """Fair only automatic longitudinal cutoffs; hold each seed rim uniformly."""
        crease = mesh.attributes.get("crease_edge")
        if crease is None:
            return
        edges = np.empty((len(mesh.edges), 2), np.int32)
        mesh.edges.foreach_get("vertices", edges.ravel())
        values = np.empty(len(edges), np.float32)
        crease.data.foreach_get("value", values)
        lookup = {tuple(sorted(pair)): k for k, pair in enumerate(edges)}
        for index, (lo, hi, cols) in enumerate(sections):
            if index % 9 == 1:  # support the entire second cap, not a single rim edge
                values[((edges >= lo) & (edges < lo+cols)).all(axis=1)] = .25
            rail = np.array([lookup[j, j+cols] for j in range(lo, hi-1-cols)]).reshape(-1, cols)
            source = values[rail]
            auto = np.all((source == 0.) | np.isclose(source, .85), axis=0)
            active = auto & (np.ptp(source, axis=0) > 0.)
            if np.any(active):
                # Smooth the measured Fine=1 response, not authored weights or tip fans.
                s = np.arange(len(rail), dtype=float)
                kernel = np.maximum(0., 1. - ((s[:, None]-s)/8.)**2)**3
                kernel /= kernel.sum(axis=1, keepdims=True)
                values[rail[:, active]] = np.sqrt(.1*(kernel @ (source[:, active] > 0.)))
        crease.data.foreach_set("value", values)
        mesh.update()


    def part_crown(meshes):
        """Close the part after scalp clearance, before the side rolls read the crown."""
        report = {}
        for name in ("gh_buns", "gh_crown", "gh_ahoge"):
            obj = meshes[name]
            mesh = obj.data
            if mesh.users != 1 or mesh.shape_keys or obj.get("gh_parted"):
                raise ValueError("Expected an unshared, unparted hair cage: " + name)
            base = positions(mesh)
            points = base*1000.
            sections = tuple(iter_sections(positions(mesh, "ha")))
            if name == "gh_buns":
                _petals(points, sections)
            elif name == "gh_crown":
                lo, hi, cols = sections[-1]
                rings = points[lo:hi-1].reshape(-1, cols, 3)
                mid = rings.mean(1)
                rings[..., 1] += 13.*_ease(24., -31., rings[..., 1])
                y = rings[..., 1].mean(1)
                crest = 1707.12 - .0162*np.minimum(y-2., 0.)**2
                rings[..., 2] += ((crest-mid[:, 2])*_ease(28., 2., y))[:, None]
            else:
                (lo, hi, cols), = sections
                rings = points[lo:hi-1].reshape(-1, cols, 3)
                mid = np.vstack((rings.mean(1), points[-1]))
                arc = hairlock.way(mid)
                t = arc/arc[-1]
                swing = 25.*np.sin(np.pi*t)**2 - 4.*_ease(.63, 1., t)
                rings[..., 1] += swing[:-1, None] + .70*(rings[..., 1]-mid[:-1, 1:2])
                points[-1, 1] += swing[-1]
                lead = arc[:-1, None]
                root = _ease(40., 0., lead)
                rings[..., 1] += 2.05*root + .245*lead*np.exp(-lead/15.)
                rings[..., 2] += 5.2*root
                rings[..., 0] -= .16*root*(rings[..., 0]-mid[:-1, 0:1])
            co = (points*.001).astype(np.float32)
            support = (lambda me: _support_edges(me, sections)) if name == "gh_buns" else None
            write_mesh(mesh, co, mn=hairlock.hull_n(co.astype(float)), after_update=support)
            obj["gh_parted"] = True
            report[name] = dict(moved=int(np.any(co != base, axis=1).sum()),
                                max_mm=round(float(np.linalg.norm(co-base, axis=1).max()*1000.), 4))
        return report


    # The attribute names belong to the saved material graph. Do not overwrite the
    # length dye, backface rejection or additive anisotropic highlight it sits on.
    _HAIR = "GEMINI_HAIR_"
    _WASH = "v8_lavender"
    _LINING = "v8_lining"
    _WEIGHT = "v8_fringe_transmission"
    _SWITCH = "V8_FringeEnabled"


    def _lavender(layer):
        net, slots = layer.net, layer.inputs
        cover, warm, halo = layer.field(_WASH)
        layer.wash(cover, warm, [(name, root, tip, None, .673) for name, root, tip in (
            ("Base", "#9997F2", "#FFABFC"), ("Shade", "#6858C2", "#B864CF"),
            ("SpecColor", "#CFD6FF", "#F6DBFF"), ("SpecShade", "#B4B9FA", "#E0B2F2"))])
        across = net.abs(net.abs((net.sep(net.uv("HL"))[0]-1.)*2.) - 1.)
        thin = net.attr("wd")
        rim = net.step(across, .80 - .41*thin, .971 - .18*thin)
        ink = rim*(.78 + .083*warm)*net.step(layer.field("ha")[2], .00015, .0023)
        ink = net.max(ink, net.attr(_LINING))
        net.put(slots["Line"], net.max(layer.read(slots["Line"])*(1. - .83*cover), ink*cover))
        for name, colour in (("LineColor", "#36205D"), ("LineLit", "#50347D"), ("TipLit", "#EFB0F3"),
                             ("TipShade", "#BF8AD9"), ("TipGlow", "#E4A4EB")):
            slots[name].default_value = toon.lin(colour)
        band = halo*net.step(across, .97, .44)*(1. - thin)
        net.put(slots["Ring"], layer.read(slots["Ring"])*(1.-.59*cover) + band*.68*cover)
        layer.damp(cover, (("Spec", .30), ("Spec2", .64), ("Tip", .81), ("RimScale", .46),
                           ("DeepScale", .32), ("CastScale", .29), ("Glass", .78)))
        net.put(slots["Soft"], .005 + .14*cover)
        for node in net.nt.nodes:
            if node.type == "EMISSION" and any(link.to_node.type == "ADD_SHADER" for link in node.outputs[0].links):
                strength = node.inputs[1]
                net.put(strength, layer.read(strength)*(1. - .86*cover))
                break


    # Coverage multiplier, warm ramp and tint scale. Side waves retain the deep shadow.
    _PAINT = {
        "fringe": (1., 1630., 1571., 1.), "curls": (1., 1624., 1540., 1.),
        "face_locks": (1., 1640., 1555., .48), "waves": (.52, 1640., 1555., .21),
        "cap": (.75, 1640., 1555., .24),
    }


    def _paint(mesh, region, points, lining):
        x, y, z = (points*1000.).T
        strength = fade(1370., 1505., z)
        if region == "ahoge":
            rose = .12 + .30*np.clip(x/40., 0., 1.)
        else:
            family = "cap" if region in ("buns", "crown") else region
            gain, top, tip, colour = _PAINT[family]
            strength *= gain
            rose = fade(top, tip, z)*colour
        height = 1632. - .0023*x*x + .001*x
        gleam = np.exp(-((z-height)/8.8)**2)*np.clip((28.-y)/50., 0., 1.)
        point_field(mesh, _WASH, np.column_stack((strength, rose, gleam)))
        if lining:
            # Only the two named underturns receive ink; upper lips keep their full wash.
            ink = np.zeros(len(points))
            for span in lining:
                u, h = x[span], z[span]
                recess = _zone(h, 1555., 1539., 1510., 1526.)
                recess *= np.where(u > 0., fade(1524., 1533., h), 1.)
                ink[span] = recess*np.clip((68.-np.abs(u))/17., 0., 1.)*.86
            point_field(mesh, _LINING, ink)


    def style_roots(objects):
        """Comb the emitted hair before it supports ears and ornaments. Units at the boundary: m."""
        copies, widths = {}, {}
        for obj in objects:
            if obj.type != "MESH" or not obj.name.startswith("gh_") or obj.get("gh_combed"):
                continue
            bag = obj.name[3:]
            region = "waves" if bag.startswith("waves_") else ("fringe" if bag.startswith("fringe") else bag)
            if region not in ("fringe", "curls", "waves", "face_locks", "buns", "crown", "ahoge"):
                continue
            mesh = obj.data
            if mesh.users > 1:
                mesh = obj.data = mesh.copy()
            if mesh.shape_keys:
                raise ValueError("Expected an unkeyed hair cage: " + obj.name)
            base = positions(mesh)
            points = _volume(region, base)
            lining, normals = [], None
            if bag in _OUTLINES or region in ("buns", "crown"):
                ha = positions(mesh, "ha")
                sections = tuple(iter_sections(ha))
                if bag in _OUTLINES:
                    wd = np.empty(len(points), np.float32)
                    mesh.attributes["wd"].data.foreach_get("value", wd)
                    for blade, (lo, hi, cols) in zip(_OUTLINES[bag], sections, strict=True):
                        if blade is None:
                            continue
                        span = slice(lo, hi)
                        _cut(blade, base[span], points[span], ha[span], wd[span], cols)
                        if blade.mark == "return":
                            lining.append(span)
                    point_field(mesh, "ha", ha)
                    point_field(mesh, "wd", wd)
                    normals = hairlock.hull_n(points)
                elif region == "buns":
                    _hook(base, points, sections)
                else:
                    mid = points[sections[-1][0]:]
                    turn = np.maximum(0., (.021-mid[:, 1])/.052)**3
                    mid[:, 2] -= .0058*turn
                    mid[:, 1] += .0018*turn
            elif region == "ahoge":
                points[:, 2] -= .005*_ease(1.719, 1.701, points[:, 2])
            if coat(obj, copies, _HAIR, _lavender):
                _paint(mesh, region, points, lining)
            write_mesh(mesh, points, mn=normals)
            obj["gh_combed"] = True
            widths[obj.name] = [round(1000.*float(np.ptp(xyz[:, 0])), 3) for xyz in (base, points)]
        return widths


    def _mix_clear(net, surface, opaque, amount, *, transmission):
        """A shadow mask covers clear skin; a transmission mask reveals the skin behind a lock."""
        mix = net.n("ShaderNodeMixShader")
        if transmission:
            mix.name = "V8_LocalTipMix"
        net.put(mix.inputs[0], amount)
        net.put(mix.inputs[1 if transmission else 2], opaque)
        net.put(mix.inputs[2 if transmission else 1], net.n("ShaderNodeBsdfTransparent").outputs[0])
        net.put(surface, mix.outputs[0])


    def _shadow(ctx, head, tree):
        """Transfer the soft cast to the actual forehead, below the optical layers."""
        rays = []
        samples = 43
        for radius, power in ((.048, .68), (.102, .32)):
            for i in range(samples):
                r, angle = radius*math.sqrt((i+.5)/samples), i*2.39996323
                direction = Vector((.028 + r*math.cos(angle), -1., .231 + r*math.sin(angle)))
                rays.append((direction.normalized(), power/samples))
        offset = Vector((0., -.000105, 0.))
        skin = head.data
        x, y, z = positions(skin).T
        selected = np.flatnonzero((z > 1.557) & (z < 1.632) & (np.abs(x) < .069) & (y < -.009))
        ids = {int(i): j for j, i in enumerate(selected)}
        faces = [tuple(ids[i] for i in poly.vertices) for poly in skin.polygons if all(i in ids for i in poly.vertices)]
        points = [skin.vertices[i].co + offset for i in ids]
        fade_xy = fade(0., .013, .068-np.abs(x[selected]))*fade(0., .012, -y[selected]-.010)
        weight = fade_xy*(fade(0., .011, z[selected]-1.560)*fade(0., .016, 1.630-z[selected]))
        alpha = np.zeros(len(points))
        for i in np.flatnonzero(weight):
            cover = sum(k for d, k in rays if tree.ray_cast(points[i], d, .090)[0] is not None)
            alpha[i] = .315*weight[i]*min(1., cover)
        if not faces or not np.any(alpha):
            raise ValueError("No overlap between fitted fringe and forehead")

        mat = bpy.data.materials.new("V8_HairShadow_soft")
        mat.use_nodes = True
        mat.surface_render_method = "BLENDED"
        mat.use_transparent_shadow = False
        net = hairlook.Net(mat.node_tree)
        net.nt.nodes.clear()
        mask = net.attr("fringe_alpha")
        tint = net.n("ShaderNodeEmission")
        tint.inputs[0].default_value = toon.lin("#A36887")
        _mix_clear(net, net.n("ShaderNodeOutputMaterial").inputs[0], tint.outputs[0], mask, transmission=False)
        layer = ctx.mesh("V8_HairShadow", [tuple(v) for v in points], faces, mat,
                         weights="head", outline=0., normals="keep", fine=0)
        layer.visible_shadow = False
        if hasattr(layer, "visible_raycast"):
            layer.visible_raycast = False
        point_field(layer.data, "fringe_alpha", alpha)
        return layer, dict(max_alpha=round(float(alpha.max()), 4), faces=len(faces),
                           feather_vertices=int(np.count_nonzero((alpha > .01) & (alpha < .30))),
                           skin_offset_mm=.105, rays_per_sample=len(rays))


    def _transmission(obj, tree, lid):
        mesh = obj.data
        x, y, z = positions(mesh).T
        ax = np.abs(x)
        if obj.name.startswith("gh_face_locks"):
            return (.105*fade(0., .012, .084-ax)*fade(0., .020, -y-.025)
                    *fade(0., .011, .018-np.abs(z-(lid-.006))))
        u = (ax-EYE_X)/.020
        brow = fade(0., .009, .012-np.abs(z-(EYE_Z + .031 - .004*u*u)))
        lash = fade(0., .010, .015-np.abs(z-lid))
        area = fade(0., .015, .066-ax)*fade(0., .025, -y-.036)
        area *= .24 + .76*fade(0., .013, ax-.003)
        area *= fade(0., .030, .062-positions(mesh, "ha")[:, 2])
        weight = area*np.maximum(.335*brow, .15*lash)
        # Only probe the candidates; a buried edge needs a little extra transmission.
        edge = np.empty(len(x), np.float32)
        mesh.attributes["wd"].data.foreach_get("value", edge)
        under = np.zeros(len(x))
        for i in np.flatnonzero(weight):
            hit = tree.ray_cast((float(x[i]), -.20, float(z[i])), (0., 1., 0.), .20)[0]
            if hit is not None:
                under[i] = y[i]-hit.y-.001
        return weight*(.80 + .20*edge.astype(float) + .56*fade(0., .004, under))


    def _through(layer, paint):
        """Keep the original depth test and cutouts. Real lashes can intercept the UV probe."""
        net = layer.net
        layer.mat.name = "V8_ReadThrough_" + layer.source.name
        surface = bl.shown(net.nt).inputs["Surface"]
        geo = net.n("ShaderNodeNewGeometry")
        incoming = hairlook.Val(net, geo.outputs["Incoming"])
        axes = net.n("ShaderNodeGroup", node_tree=toon.head_axes())
        front = net.dot(incoming, hairlook.Val(net, axes.outputs["Front"]))
        amount = net.attr(_WEIGHT)*net.step(front, .30, .90)
        if paint is not None:
            inward = net.scale(incoming, -1.)
            start = net.add(hairlook.Val(net, geo.outputs["Position"]), net.scale(inward, .006))
            ray = net.ray("V8_FaceProbe", start, inward, .078*net.step(amount, 0., .035),
                          (("FLOAT", "_face"), ("VECTOR", "UV")))
            skin, uv = ray.read
            tex = net.n("ShaderNodeTexImage", image=paint, extension="CLIP")
            net.put(tex.inputs[0], uv)
            ink = hairlook.Val(net, tex.outputs["Alpha"])
            amount = net.min(amount*(1. + ray.hit*skin*(1.42*ink - .82)), .53)
        switch = net.n("ShaderNodeValue", name=_SWITCH)
        amount *= hairlook.Val(net, switch.outputs[0])
        _mix_clear(net, surface, bl.fed(surface), amount, transmission=True)


    def set_fringe_enabled(layer, objects, enabled):
        """Switch the cast and local transparency together, including on a reopened model."""
        layer.hide_render = layer.hide_viewport = not enabled
        for obj in objects:
            if obj.type == "MESH" and _WEIGHT in obj.data.attributes:
                for slot in obj.material_slots:
                    mat = slot.material
                    if mat and mat.node_tree and (switch := mat.node_tree.nodes.get(_SWITCH)):
                        switch.outputs[0].default_value = float(enabled)


    def cast_fringe(ctx, head, objects):
        """One rest-space query surface for the soft cast and the per-lock transmission."""
        meshes = [o for o in objects if o.type == "MESH"]
        fringe = [o for o in meshes if o.name.split(".")[0] == "gh_fringe" or o.name.startswith("gh_fringe_")]
        if not fringe:
            raise ValueError("Expected fitted fringe meshes in head space")
        tree = joined_surface((o.data for o in fringe), scale=1.)
        shadow, stats = _shadow(ctx, head, tree)
        lid = max((v.co.z for o in meshes if o.name.startswith("head_eyeline_")
                   for v in o.data.vertices), default=EYE_Z + .015)
        paint = next((n.image for m in head.data.materials if m and m.node_tree for n in m.node_tree.nodes
                      if n.name == "FACE" and n.type == "TEX_IMAGE"), None)
        receivers = fringe + [o for o in meshes if o.name.split(".")[0] == "gh_face_locks"]
        copies, regions = {}, {}
        for obj in receivers:
            weights = _transmission(obj, tree, lid)
            count = int(np.count_nonzero(weights > 0.))
            regions[obj.name] = dict(vertices=count, max_weight=round(float(weights.max()), 4))
            if count:
                if obj.data.users > 1:
                    obj.data = obj.data.copy()
                point_field(obj.data, _WEIGHT, weights)
                coat(obj, copies, _HAIR, lambda layer: _through(layer, paint), local=True)
        if not copies:
            raise ValueError("No front hair material covers the brow or lash region")
        set_fringe_enabled(shadow, receivers, True)
        stats.update(regions=regions, lid_z_mm=round(lid*1000., 3), face_uv_probe=paint is not None,
                     materials=[m.name for m in copies.values()])
        return shadow, stats
