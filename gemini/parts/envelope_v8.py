"""Gemini V8 rest-space envelope, shared by the character builder and the isolated head stage."""
from __future__ import annotations

import numpy as np


def smooth(a, b, x):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def deform(name, points):
    x,y,z = (points*1000.).T.copy()
    ax, sign = np.abs(x), np.sign(x)
    if name.startswith("gh_fringe"):
        # Contract the peel as a volume; do not rescale or crop the picture. The base of
        # the bang follows the forehead; tips lie in a shallower shell than the crown.
        a = smooth(1696.,1584.,z)
        x *= .925 + .006*a
        y *= .923 - .115*a*smooth(-48.,-94.,y)
        y += 1.6*a
        # Return clearance to the buried roots without pushing the free fringe away from the brow.
        support = smooth(1608.,1632.,z) * smooth(1684.,1650.,z)
        y -= 7.4*support * np.exp(-(ax/25.)**2)
        z = 1574. + .987*(z-1574.)
        z += a*(3.8 - 10.6*np.exp(-(ax/15.)**2))
    elif name == "gh_buns":
        # Keep the cheek-side sweep above the side lock. Ease the right curl into a
        # broader hook, while preserving the tilted left/right petal arrangement.
        lower = smooth(1625.,1586.,z)
        x *= .85 + .045*smooth(1632.,1599.,z)
        x += (2.8 + 5.4*smooth(130.,149.,ax))*lower*smooth(100.,123.,ax)*(sign>0.)
        y = 22. + .846*(y-22.)
        z = 1612. + .88*(z-1624.) + 3.9*lower
    elif name == "gh_crown":
        x *= .943 + .039*smooth(1607.,1582.,z)
        y = 13. + .837*(y-13.)
        z = 1550. + .997*(z-1550.)
    elif name == "gh_ahoge":
        x = 1.165*x - (9.3 + 2.0*smooth(0.,-13.,x))*smooth(1700.,1734.,z)
        y *= .887
        z = 1700. + 1.112*(z-1700.)
    elif name.startswith(("gh_ear_L_", "gh_ear_R_", "gh_fur_")):
        # Narrow each ear about the attachment, preserving the original inter-tip span.
        x = sign*(1.06*ax - 5.4 + 2.0*smooth(1714.,1640.,z)*smooth(69.,104.,ax))
        y *= .84
        z = 1622.5 + 1.125*(z-1628.)
    elif name.startswith(("gh_star_hairpin", "gh_hairpin_clip")):
        x = sign*(88.4 + .88*(ax-102.))
        z = 1631. + .875*(z-1618.)
        y = -49. + .847*(y+67.)
    elif name.startswith("gh_earring_"):
        x *= .85
        z = 1547. + .89*(z-1547.)
        y *= .91
    elif name == "gh_curls":
        f = smooth(1590.,1536.,z) * smooth(1487.,1520.,z)
        x *= .916 - .092*f - .063*f*smooth(70.,44.,ax) + .037*smooth(103.,128.,ax)
        y *= .905
        y -= 6.0*f*smooth(83.,45.,ax)
        # Nest the side lock against the temple instead of obscuring the near outer canthus.
        temple = smooth(1551.,1570.,z)*smooth(1604.,1583.,z)*smooth(83.,64.,ax)
        x += sign * 4.5*temple
        y += 4.8*temple
        z = 1564. + .93*(z-1564.)
    elif name == "gh_face_locks" or name.startswith("gh_waves_"):
        # Continue smoothly into the untouched shoulder, sleeve and lower hair contact region.
        f = smooth(1412.,1540.,z)
        x *= 1.-(.13 if name == "gh_face_locks" else .168)*f
        y *= 1.-.08*f
        if name == "gh_face_locks":
            # Give the temples the same clearance as the extended cheek shelf.
            ease = smooth(1547.,1564.,z)*smooth(1625.,1601.,z)*smooth(98.,72.,ax)
            x += sign * 6.1*ease
            y -= 3.2*ease
        z -= f*.08*(z-1560.)
    elif name in ("ear.L", "ear.R"):
        x *= .914
    else:
        return None
    return np.column_stack([x,y,z])*.001


# The V7 bag contains the curtain (U), broad arcs (A) and under-folds (B),
# in pairs, then one short central fold. Rows are (z, inner x, outer x) in
# mm on the +X half; negative x means the strand has crossed the parting.
# Don't mirror depth at the crossover: one ribbon continues over the other.
_FORELOCKS = (
    # Support, entirely behind the lower arcs. Leave two open brow windows.
    ('wide', 3.5, [(1660,-12,14), (1638,-12,17), (1612,-10,17), (1595,-7,12), (1583,-5,7), (1575,.5,.5)]),
    ('wide', 4.5, [(1660,7,36), (1635,12,36), (1614,11,33), (1596,11,20.4), (1586,15,15)]),
    ('wide', 4.3, [(1660,25,50), (1635,32,57), (1613,43,62), (1600,48,59), (1594,54,54)]),
    ('wide', 4.0, [(1660,40,63), (1636,51,70), (1610,56,76), (1596,61,72), (1587,65,65)]),
    # The lower edge of A1 is a pair of long, crossed arcs; A2 frames it.
    ('blade', -4.0, [(1660,-8,16), (1633,-9,20), (1613,-7,22), (1601,-3.5,21.5),
                     (1590,-6.1,17.8), (1583,-5.75,12.4), (1577,-5.4,4.6), (1573,-6.1,-1.0),
                     (1570,-9,-5.5), (1569,-11.3,-11.3)]),
    ('blade', -1.0, [(1660,9,34), (1632,13,36), (1612,11,35.5), (1600,10.5,27.7),
                     (1589,14.35,21.), (1581,12.9,15.7), (1577,9.,10.9), (1575.5,8.1,8.1)]),
    ('blade', -1.0, [(1660,28,50), (1635,33,56), (1616,38,59), (1600,42.2,58),
                     (1592,47.2,52.3), (1588,48.7,51.), (1584.9,49.5,49.5)]),
    ('blade', 0.0, [(1660,42,60), (1636,48,69), (1610,50,73), (1592,54,71),
                    (1581,59,67), (1574,62,62)]),
    # Short inserts tuck into the continuous sheets, not down onto the brow.
    ('blade', 2.0, [(1660,0,16), (1634,0,18), (1614,-2,12), (1597,2,2)]),
    ('blade', 2.0, [(1660,20,35), (1634,22,34), (1616,21,33), (1598,23,23)]),
    ('blade', 2.0, [(1660,46,58), (1638,50,64), (1616,52,65), (1596,58,58)]),
    ('blade', -7.1, [(1660,-8,4), (1640,-12,9), (1622,-10,8), (1611,-6,5), (1605,-1,-1)]),
)

# One wide middle turn, one short inner return at the apple of the cheek,
# and a longer undercurl. The two low ends in the drawing are NOT twins.
_CHEEKS = (
    ('wide', 0., [(1655,46,75), (1626,54,85), (1595,59,89), (1571,62.5,89),
                  (1559,58.5,85), (1548,54.,75), (1541,50.6,65), (1537,45.6,53), (1535.9,40.4,40.4)]),
    ('leaf', -4.6, [(1655,39,58), (1628,47,68), (1604,54,74), (1581,60,77),
                    (1569,62.4,75), (1559,57.65,69), (1551,52.6,60.5), (1546,49.5,52), (1544.6,44.6,44.6)]),
    ('thin', 5.0, [(1624,71,73), (1606,67,83), (1580,66,88), (1558,60,87),
                   (1542,52,76), (1536,48,69), (1530,44,60), (1526,40,49), (1525,37.5,37.5)]),
)
_LONG_RETURN = [(1624,71,73), (1606,67,83), (1580,66,88), (1557,60,86),
                (1544,53,78), (1536,49,70), (1521,45,61), (1511,41,49), (1505,35,35)]
_THREAD = [(1660,6,8), (1630,16,17.6), (1610,19.8,21.1), (1592,17.2,18.8), (1588,16.2,17.5), (1582,14.9,14.9)]
_GLINT = [(1660,16,17.4), (1635,14,15.8), (1615,7,8.8), (1605,-1,1), (1600,-6,-4.5), (1597,-11,-11)]


def _guide(name, index):
    pair, reverse = divmod(index, 2)
    side = -1 if reverse else 1
    if name == 'gh_fringe':
        sec, depth, guide = _FORELOCKS[pair]
        if pair == 0 and reverse:
            depth += .8
        if pair == 4 and reverse:
            depth -= 3.0
        return side, sec, depth, guide
    if name == 'gh_fringe_light':
        return side, 'thin', -10.3 - reverse, _GLINT
    if name == 'gh_fringe_fine' and index in (1, 2):
        return (1 if index == 1 else -1), 'hairline', -8.6 - .5*index, _THREAD
    if name == 'gh_curls':
        half, leaf = divmod(index, 5)
        if leaf < 3:
            sec, depth, guide = _CHEEKS[leaf]
            if half == 0 and leaf == 2:
                guide = _LONG_RETURN
            return (1 if half else -1), sec, depth, guide
    return None


def _sweep(name, mesh, p, q):
    """Re-loft the exposed portions only, in the original rings/UVs/weights."""
    from common import hairlock
    from . import roots_v8
    from scipy.interpolate import PchipInterpolator

    # ha.y is assigned once per lock. Check the bag and its section sizes
    # rather than writing to fixed vertex offsets in a previous model.
    ha = np.empty(p.shape, np.float32)
    mesh.attributes['ha'].data.foreach_get('vector', ha.ravel())
    cuts = np.r_[0, np.flatnonzero(np.diff(ha[:, 1]))+1, len(q)]
    counts = {'gh_fringe': 23, 'gh_fringe_fine': 4, 'gh_fringe_light': 2, 'gh_curls': 10}
    if len(cuts) != counts[name]+1:
        raise ValueError('Unexpected hair bag: '+name)
    wd = np.empty(len(q), np.float32)
    mesh.attributes['wd'].data.foreach_get('value', wd)
    shell = PchipInterpolator([1500,1538,1570,1600,1622,1640,1660],
                              [-69,-77,-74,-80,-82,-77,-63])
    for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        spec = _guide(name, i)
        if spec is None:
            continue
        side, kind, depth, guide = spec
        section = hairlock.SEC[kind]
        cols = len(section.x)
        if (hi-lo-1) % cols:
            raise ValueError(f'Wrong section for {name} lock {i}')
        old = p[lo:hi-1].reshape(-1, cols, 3).mean(axis=1)*1000.
        old_z = np.r_[old[:,2], p[hi-1,2]*1000.]
        z0 = guide[0][0]
        # Preserve the buried roots exactly. Parameterize each visible sweep
        # by arc distance, so the tips can turn *across* the face, not spike down.
        start = np.argmax(old_z <= z0)
        path = np.vstack((old, p[hi-1]*1000.))
        dist = hairlock.way(path)
        start_d = np.interp(z0, old_z[start-1:start+1][::-1], dist[start-1:start+1][::-1]) if start else 0.
        t = np.clip((dist-start_d)/(dist[-1]-start_d), 0., 1.)
        g = np.asarray(guide, float)
        arc = hairlock.way(g * (1., .707, .707))
        z, inner, outer = PchipInterpolator(arc/arc[-1], g, axis=0)(t).T
        if name == "gh_fringe" and i in (10,11):
            # Let a sliver of the temple show between the wide lock and its return.
            taper = smooth(1618.,1596.,z)*smooth(1575.,1588.,z)
            outer += (2.18 if side < 0 else -.55)*taper
        radius = (outer - inner)*.5
        x = side*(outer+inner)[:,None]*.5 - radius[:,None]*section.x
        # One curved support across all neighbouring sections. They peel off
        # in depth, not as a row of flat cut-outs. +X turns under the star.
        y = shell(z)[:,None] + .0064*x*x
        y += 8.5*smooth(42.,66.,x)*smooth(1576.,1603.,z[:,None])
        if name == 'gh_curls':
            # Turn the inside lip towards the outer lashes (eyeliner stays clear).
            temple = smooth(1595.,1579.,z)*smooth(1554.,1567.,z)
            x += (.38 if side < 0 else -.27)*temple[:,None]*smooth(78.,61.,np.abs(x))
            # The lower turns are closer to the cheek in profile than the temple.
            y += 6.*smooth(1560.,1532.,z[:,None])*smooth(72.,50.,np.abs(x))
            x -= side * .74*smooth(1565.,1558.,z[:,None])*smooth(1541.,1554.,z[:,None])
            x += side * 1.2*smooth(1566.,1572.,z[:,None])*smooth(1588.,1576.,z[:,None])
        else:
            # The forward crossover otherwise eclipses the far iris in 3/4.
            pull = smooth(1608.,1573.,z[:,None])*smooth(43.,15.,np.abs(x))
            # The two U0 ends sit behind the crossover, directly above the
            # rise of the nose. Give them less travel; never recess the roots.
            travel = 8.6 if depth < 0. else 5.2
            if name == 'gh_fringe' and i < 2:
                travel = 2.6
            y += travel*pull
        thickness = .20 if kind in ('thin','hairline') else .145
        y += depth - thickness*radius[:,None]*section.y
        xyz = np.stack((x, y, np.broadcast_to(z[:,None], x.shape)), axis=2)
        rings = np.vstack((xyz[:-1].reshape(-1,3), xyz[-1,:1]))
        weight = smooth(z0, z0-29., old_z) if start else smooth(0., .28, t)
        blend = np.r_[np.repeat(weight[:-1],cols), 1.]
        q[lo:hi] += blend[:,None]*(.001*rings-q[lo:hi])
        roots_v8.comb(name, i, section, depth, q[lo:hi-1].reshape(-1, cols, 3))
        thin = 1. - smooth(1.2, 7.5, radius)
        wd[lo:hi] += blend*(np.r_[np.repeat(thin[:-1],cols),1.] - wd[lo:hi])
        # Read-through and the material measure the remaining physical arc.
        final = q[lo:hi-1].reshape(-1, cols, 3).mean(axis=1)
        length = hairlock.way(np.vstack((final, q[hi-1])))
        ha[lo:hi,2] = np.r_[np.repeat(length[-1]-length[:-1], cols), 0.]
    mesh.attributes['ha'].data.foreach_set('vector', ha.ravel())
    mesh.attributes['wd'].data.foreach_set('value', wd)
    mesh.attributes['mn'].data.foreach_set('vector', hairlock.hull_n(q).astype(np.float32).ravel())


def _turn_bun_end(mesh, p, q):
    """Balance the two small return curls, leaving the independent loops intact."""
    n = len(p)
    links = [[] for _ in range(n)]
    for edge in mesh.edges:
        i,j = edge.vertices
        links[i].append(j)
        links[j].append(i)
    seen = set()
    for a in range(n):
        if a in seen:
            continue
        ids = [a]
        seen.add(a)
        for i in ids:
            for j in links[i]:
                if j not in seen:
                    ids.append(j)
                    seen.add(j)
        P = p[ids]*1000.
        # Only the small low right-hand return under the star. No hardcoded vertex range.
        if not (P[:,0].min()>100. and P[:,2].max()<1640. and P[:,2].min()<1587.):
            continue
        # Sweep the existing six-vertex curl sections around a rising hook. Its
        # terminal point is in front of the rear locks and below the upper bun.
        from scipy.interpolate import PchipInterpolator
        order = np.asarray(sorted(ids))
        cols = 6
        if (len(order)-1)%cols:
            raise ValueError("Unexpected V7 return curl topology")
        m = (len(order)-1)//cols
        guide = np.array([[87.,24.,1604.,2.5], [94.,17.,1593.,5.5], [105.,12.,1585.,6.6],
                          [117.,10.,1582.8,5.5], [129.,10.,1583.8,4.4], [137.,11.,1587.,2.6],
                          [140.,13.,1592.,1.55], [140.8,15.,1598.,0.]])
        path = PchipInterpolator(np.linspace(0.,1.,len(guide)),guide, axis=0)
        t = np.linspace(0.,1.,m+1)
        line, width = path(t)[:,:3], path(t)[:-1,3]
        tangent = np.gradient(line, axis=0)[:-1]
        side = np.column_stack((tangent[:,2], np.zeros(m), -tangent[:,0]))
        side /= np.linalg.norm(side,axis=1,keepdims=True)
        theta = np.arange(cols)*(2.*np.pi/cols)
        cross = (side[:,None,:]*np.cos(theta)[None,:,None] +
                 np.array([0.,.55,0.])*np.sin(theta)[None,:,None])
        q[order[:-1]] = (line[:-1,None,:]+width[:,None,None]*cross).reshape(-1,3)/1000.
        q[order[-1]] = line[-1]/1000.


def fit(objects):
    from . import lavender_v8, roots_v8

    copies = {}
    changed = {}
    for obj in objects:
        if obj.type != "MESH" or obj.get("gemini_v8_envelope"):
            continue
        name = obj.name
        if not (name.startswith("gh_") or name in ("ear.L", "ear.R")):
            continue
        me = obj.data
        p = np.empty(len(me.vertices)*3, np.float32)
        me.vertices.foreach_get("co",p)
        p = p.reshape(-1,3).astype(float)
        q = deform(name,p)
        if name == "gh_buns":
            _turn_bun_end(me,p,q)
        if q is None:
            continue
        if me.users > 1:
            me = obj.data = me.copy()
        if me.shape_keys:
            raise ValueError("Unexpected morph on V8 envelope input: "+name)
        if name in ("gh_fringe", "gh_fringe_fine", "gh_fringe_light", "gh_curls"):
            _sweep(name, me, p, q)
        elif name in ("gh_crown", "gh_ahoge"):
            roots_v8.tuck(name, me, q)
        if name.startswith(("gh_fringe", "gh_waves_")) or name in (
                "gh_curls", "gh_face_locks", "gh_buns", "gh_crown", "gh_ahoge"):
            lavender_v8.apply(obj, q, copies)
        me.vertices.foreach_set("co", q.astype(np.float32).ravel())
        me.update()
        if name == "gh_buns":
            roots_v8.fair_bun(me)
        if me.attributes.get("rest"):
            me.attributes["rest"].data.foreach_set("vector",q.astype(np.float32).ravel())
        if me.attributes.get("rn"):
            n = np.empty(q.size, np.float32)
            me.vertices.foreach_get("normal",n)
            me.attributes["rn"].data.foreach_set("vector",n)
        obj["gemini_v8_envelope"] = 1
        changed[name] = [round(1000.*float(np.ptp(t[:,0])),3) for t in (p,q)]
    return changed
