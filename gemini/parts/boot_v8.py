"""预整形专属堆袜、鞋背饰带及跟饰；鞋面与鞋底由公共鞋楦整形。"""
from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    import numpy as np

    from common.shoelast_v8 import _ease, prepare
    from .footwear import fit_bows


    def _slouch(p, side):
        # footwear._warmer loft: 192 samples per turn, starting at the back.
        # Add crossing diagonal tucks, not parallel rings. Each has a narrow
        # rolled-under lip, a wide return, and dies off on a different azimuth.
        rows = p.reshape(-1, 192, 3)
        z = rows[:, :, 2]
        a = np.linspace(-np.pi, np.pi, rows.shape[1], endpoint=False)[None, :]
        t = a * side + .075 * side
        dr = np.zeros_like(z)
        for at, lean, phase, amplitude, width in (
            (.145, -.017,  .29, .0100, .014),
            (.183,  .020, -.09, .0115, .017),
            (.224, -.021, -.34, .0120, .016),
            (.262,  .018,  .18, .0107, .016),
            (.306, -.020,  .11, .0098, .016),
        ):
            turn = t + phase
            ridge = at + lean * (.68 * np.sin(2. * turn) + .45 * np.sin(turn))
            ridge += .004 * np.cos(3. * turn + at * 32.)
            strength = .61 + .31 * np.cos(turn + at * 39.) + .08 * np.cos(3. * turn - 1.)
            h = (z - ridge) / width
            lip = np.exp(-(h / np.where(h < 0., .55, 1.05)) ** 2)
            notch = np.exp(-((h + .69) / .46) ** 2)
            dr += amplitude * strength * (lip - .36 * notch)
        # The cuff, star / chain / pendant envelope and ankle opening are fixed.
        pin = _ease(np.cos(t - .72), .60, .86) * _ease(z, .276, .298)
        dr *= _ease(z, .121, .144) * _ease(z, .349, .317) * (1. - pin)
        rows[:, :, 0] += dr * np.sin(a)
        rows[:, :, 1] -= dr * np.cos(a)


    def _heel(p, side, jewel):
        # Same continuous warp for all nine pieces on each side, down to the
        # metal boss and shank. Keep the boss close to the curved counter;
        # fan out the outer ends and cant the star so it reads in profile.
        x, y, z = p.T
        u, d, h = x - side * .048, y - .06556, z - .084
        # The gem and its metal bezel must remain affine: no wing curvature on facets.
        wing = 0. if jewel else _ease(abs(u), .004, .034)
        root = _ease(d, .0025, .008)
        x[:] = side * .048 + 1.49 * u + side * .30 * d * root
        y[:] = .06455 + 1.58 * d + root * (.0065 + .008 * wing - side * .31 * u)
        z[:] = .095 + 1.39 * h + .008 * wing * _ease(h, -.019, -.002)


    def fit(ctx, objects):
        objects = tuple(objects)
        counts = {"sock": 0, "bow": 0, "shoe": 0}
        for ob in objects:
            name = ob.name
            if ob.type != "MESH" or not name.startswith((
                "gem_legwarmer_", "gem_shoe_bow_", "gem_shoe_strap_",
                "gem_shoe_stitch_strap_", "gem_shoe_buckle_",
            )):
                continue
            mesh = ob.data
            if mesh.shape_keys or mesh.users != 1:
                raise ValueError(f"boot_v8 requires an independent rest mesh: {name}")
            p = np.empty((len(mesh.vertices), 3), dtype=np.float64)
            mesh.vertices.foreach_get("co", p.ravel())
            side = 1 if p[:, 0].mean() > 0. else -1
            if name.startswith("gem_legwarmer_"):
                _slouch(p, side)
                counts["sock"] += 1
            elif name.startswith("gem_shoe_bow_"):
                _heel(p, side, name.startswith("gem_shoe_bow_star_"))
                counts["bow"] += 1
            else:
                prepare(p)
                counts["shoe"] += 1
            mesh.vertices.foreach_set("co", p.ravel())
            mesh.update()
        counts["closed"] = fit_bows(objects)
        return counts
