"""Satin-stitch inlay. Each petal is drafted between two cubic rails, in mm."""
from __future__ import annotations

import numpy as np

from common.cloth_panels import PlyMap


def _rail(knots, t):
    """Piecewise cubic, first knot and three further knots per span."""
    q = np.asarray(knots, float)
    n = (len(q) - 1) // 3
    k = np.minimum((t*n).astype(int), n - 1)
    v = (t*n - k)[:, None]
    a, b, c, d = (q[3*k + j] for j in range(4))
    return (1-v)**3*a + 3*v*(1-v)**2*b + 3*(1-v)*v**2*c + v**3*d


def _pattern():
    # Indigo ground, pearl, blue silk in the little belly ribs and near flipper.
    # A short nonzero end at a point keeps the last pick a real quadrilateral.
    def fill(top, foot, cols, rows, dye=0, level=0.):
        s = np.linspace(0., 1., cols)
        q = np.linspace(0., 1., rows)
        lower, upper = _rail(foot, s), _rail(top, s)
        cut = lower[:, None] + (upper - lower)[:, None]*q[None, :, None]
        return cut, dye, level

    # Head and back flatten into a concave tail stock. The ventral line is
    # independently spaced; the last two columns rise almost vertically.
    yield fill([(0., 17.7), (.16, 31.4), (9.3, 41.2), (21.1, 41.2),
                (37., 41.2), (41., 21.4), (52.2, 21.4), (56.7, 21.4), (59., 24.2), (59.2, 30.)],
               [(0., 17.25), (.7, 6.25), (12.2, .36), (26.3, .36),
                (40., .36), (52.1, 5.6), (58., 14.7), (61., 19.7), (62.3, 24.1), (62.6, 30.)], 85, 32)
    for side in (-1., 1.):
        def leaf(points):
            return [(60.9 + side*x, z + side*1.9*x/9.) for x, z in points]
        yield fill(leaf([(.05, 28.2), (.04, 39.9), (6.4, 39.4), (9.4, 42.7)]),
                   leaf([(.35, 28.2), (8.1, 29.8), (10.6, 35.7), (9.56, 42.6)]), 24, 11, level=.19)
    # A separate return of white silk inside the blue bound hem.
    yield fill([(1.8, 13.6), (12.1, 15.6), (21.7, 13.3), (30.3, 9.7),
                (36.6, 7.4), (40.7, 6.6), (45.1, 6.18)],
               [(1.8, 13.2), (5.4, 5.6), (16.7, 1.9), (28., 1.9),
                (34.2, 1.9), (40.1, 3.19), (45., 5.91)], 55, 14, 1, .34)
    # Tapered running stitches just inside the pearl return.
    for x, z, end, low in ((4.4, 11.9, 32.2, 7.2), (8.1, 8.2, 28.3, 4.4)):
        yield fill([(x, z), (x+8., z+1.75), (end-7.5, low+.10), (end, low)],
                   [(x, z-.19), (x+8., z+.82), (end-7.5, low-.81), (end, low-.16)], 35, 4, 0, .68)
    yield fill([(34., 14.1), (38.6, 13.6), (44.4, 8.6), (52., 8.7)],
               [(34., 13.7), (34., 9.), (43.8, 6.), (52., 8.44)], 24, 7, 2, .76)
    for x, z, r in ((13.4, 21.1, 1.70), (25.3, 18.1, 1.02)):
        a = np.linspace(.07, np.pi-.07, 15)
        xx, zz = np.broadcast_arrays(x - r*np.cos(a[:, None]),
                                     z + r*np.sin(a[:, None])*np.linspace(-1., 1., 7))
        yield np.stack((xx, zz), -1), 1, .36
    # A bent needle of water between two pairs of feathered, unequal jets.
    yield fill([(25.4, 44.), (26.1, 48.4), (21.8, 53.4), (24.1, 54.6)],
               [(25.8, 44.), (26.9, 48.6), (29.1, 54.9), (24.4, 54.75)], 23, 7)
    for side in (-1., 1.):
        def spray(points):
            return [(25.6 + side*x, z + side*.092*x) for x, z in points]
        yield fill(spray([(1.9, 46.2), (3.8, 56.6), (9.6, 62.1), (12.4, 56.3)]),
                   spray([(2.23, 46.1), (5.5, 54.4), (10.9, 51.6), (12.51, 55.99)]), 23, 8)
        yield fill(spray([(5.3, 45.7), (7.8, 51.9), (13.4, 52.1), (14.4, 48.2)]),
                   spray([(5.67, 45.55), (8.7, 48.35), (13., 46.), (14.42, 47.8)]), 17, 6)


def _inlay(patch, inverse, weights):
    """Register every stitch (including returns) on the actual four cloth supports."""
    vertices, faces, loops, slots, height = [], [], [], [], []
    count = 0
    for island, (xz, dye, level) in enumerate(_pattern()):
        nc, nr = xz.shape[:2]
        n = nc*nr
        # Columns around an individual spray can run either way.
        dx, dz = np.gradient(xz, axis=0).transpose(2, 0, 1)
        tx, tz = np.gradient(xz, axis=1).transpose(2, 0, 1)
        if np.mean(dx*tz - dz*tx) > 0.:
            xz = xz[:, ::-1]
        cut = PlyMap((nc, nr), by_column=True)
        idx = np.arange(n).reshape(nc, nr)
        rail = np.r_[idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]]
        after = np.roll(rail, -1)
        wall = np.stack((rail, rail+n, after+n, after), 1)
        faces.extend((cut.faces + count, wall + count))
        slots.append(np.full(len(cut.faces) + len(wall), dye, int))
        grid = xz.reshape(-1, 2)
        vertices.append(grid[cut.source])
        u, v = np.meshgrid(np.linspace(0., 1., nc), np.linspace(0., 1., nr), indexing="ij")
        # Bias the rows slightly towards the tip. Satin picks change direction
        # between adjoining colours; soften them at both bound edges.
        warp = np.sin(np.pi*u)*np.sin(np.pi*v)
        pick = np.sin(2*np.pi*(.4*np.arange(nr) + (-1)**island*(1.6*u+.6*u*u)))
        h = .305 + (.093+.019*pick)*warp
        # No common Z slab: leave clearance between fill, cover and last picks.
        tier = 0 if not level else 1 if level < .5 else 2
        base = (.094, .452, .75)[tier]
        height.append(np.r_[.30*tier+h.ravel(), np.full(n, base)])
        uv = np.stack((u.ravel(), v.ravel()), -1)[cut.source]
        uv[:, 1] = np.where(cut.source == np.arange(2*n), .465*uv[:, 1], .955-.465*uv[:, 1])
        along = (np.arange(len(wall))[:, None] + np.array([0., 0., 1., 1.]))/len(wall)
        seam = np.stack((along, np.broadcast_to([.972, .996, .996, .972], along.shape)), -1)
        chart = np.concatenate((uv[cut.faces], seam))
        loops.append((.02 + .96*chart + [island % 4, island // 4])/4.)
        count += 2*n
    x, z = np.concatenate(vertices).T*.001
    u, v = inverse(.042 + x, .735 + z)
    p, normal, support, share = patch.at(u, v)
    p += normal*(.001*np.concatenate(height))[:, None]
    skin = []
    for name, idx, values in weights:
        source = np.zeros(patch.u.size)
        exterior = idx < len(source)
        source[idx[exterior]] = values[exterior]
        w = (source[support]*share).sum(1)
        take = np.flatnonzero(w > 0.)
        if len(take):
            skin.append((name, take, w[take]))
    return p, np.concatenate(faces), skin, np.concatenate(loops).reshape(-1, 2), np.concatenate(slots)
