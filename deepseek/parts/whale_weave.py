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
    yield fill([(0., 18.1), (.1, 32.), (9., 40.), (20., 40.),
                (36., 40.), (40., 16.7), (52., 16.7), (57.3, 16.7), (59.3, 20.1), (59.4, 24.)],
               [(0., 17.65), (.5, 6.4), (12., .45), (26.3, .45),
                (40., .45), (51.5, 4.), (57.6, 12.), (60.6, 16.), (62., 20.2), (62.3, 24.)], 85, 32)
    for side in (-1., 1.):
        def leaf(points):
            return [(60.85 + side*x, z + (.6 if side < 0 else -.4)*x/11.) for x, z in points]
        yield fill(leaf([(.035, 22.1), (.035, 36.2), (6.1, 34.1), (10.7, 38.7)]),
                   leaf([(.25, 22.1), (10., 23.4), (11.9, 31.), (10.86, 38.6)]), 24, 11, level=.19)
    # A separate return of white silk inside the blue bound hem.
    yield fill([(2., 16.45), (11., 20.), (21., 15.6), (30., 10.3),
                (36., 6.9), (40., 5.4), (45.4, 4.85)],
               [(2., 16.1), (4.1, 6.), (16.3, 1.8), (28., 1.8),
                (34., 1.8), (40., 2.7), (45.3, 4.58)], 55, 14, 1, .34)
    for x, z, end, low in ((3.55, 14.4, 34., 7.), (6.9, 9.8, 37., 4.1)):
        yield fill([(x, z), (x+10., z+3.35), (end-9., low-.45), (end, low)],
                   [(x, z-.24), (x+10., z+1.8), (end-9., low-1.4), (end, low-.18)], 39, 4, 2, .68)
    yield fill([(32., 15.5), (36.3, 14.7), (41., 5.5), (50., 3.2)],
               [(32., 15.1), (32., 11.4), (41.6, 1.), (50., 2.92)], 24, 7, 2, .76)
    for x, z, r in ((14.1, 22., 1.78), (24.3, 18.7, 1.03)):
        a = np.linspace(.07, np.pi-.07, 15)
        xx, zz = np.broadcast_arrays(x - r*np.cos(a[:, None]),
                                     z + r*np.sin(a[:, None])*np.linspace(-1., 1., 7))
        yield np.stack((xx, zz), -1), 1, .36
    # Long central plume and two shorter, outward-bending sprays.
    yield fill([(24.05, 41.6), (26.2, 52.), (17.9, 53.4), (22.1, 57.75)],
               [(24.4, 41.6), (25.95, 46.), (31.7, 60.), (22.35, 57.92)], 29, 9)
    for side in (-1., 1.):
        def spray(points):
            return [(24.5 + side*x, z + side*.55) for x, z in points]
        yield fill(spray([(1.42, 42.7), (3.2, 51.), (10.4, 54.3), (12., 49.7)]),
                   spray([(1.74, 42.65), (5.4, 51.), (10.6, 45.), (12., 49.27)]), 23, 8)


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
        # Pad the centre, roll the border down and alternate the silk direction.
        warp = np.sin(np.pi*u)*np.sin(np.pi*v)
        pick = np.sin(2*np.pi*(.4*np.arange(nr) + 2*u + island*.17))
        h = .31 + .085*warp + .013*pick*warp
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
    u, v = inverse(.041 + x, .742 + z)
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
