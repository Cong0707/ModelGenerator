from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Gemini V8: fit the existing closed tail and its own rest chain before binding.

    The turnaround swings to character-left (+X) in both orthographic views.
    The rear view gives the leg clearance, the side view the depth of the hook.
    The seated cap, UVs, topology, 18 weighted links and skirt are not rebuilt.
    """

    from collections.abc import Mapping
    from math import pi

    import numpy as np

    from common import hairlock
    from . import gemini_tail
    from common.kinds import F64


    # Free centreline in mm, starting just outside the fixed first tail link.
    # Keep the fall inside the hair valley before sweeping behind the left train.
    _SWEEP = (
        (0, 174, 953), (1, 202, 946), (2, 226, 925), (3, 242, 892),
        (4, 254, 849), (7, 267, 803), (14, 284, 757), (31, 306, 714),
        (62, 330, 679), (103, 353, 650), (145, 372, 622), (179, 387, 589),
        (202, 394, 551), (213, 393, 512), (214, 384, 475), (209, 365, 442),
        (199, 337, 414), (186, 304, 393), (171, 272, 380), (155, 250, 369),
        (144, 240, 359), (137, 237, 348),
    )

    # The column of fur fills out immediately past the recessed lining. The
    # broad crest is at the return of the hook, not a ball on a thin stem.
    _RADII = (
        (0., 15.8), (.020, 16.6), (.033, 18.8), (.055, 30.3), (.085, 34.2),
        (.13, 36.2), (.19, 39.4), (.29, 43.2), (.405, 44.7), (.50, 48.7),
        (.62, 52.0), (.73, 56.0), (.81, 58.5), (.855, 56.), (.90, 47.),
        (.934, 35.6), (.96, 23.), (.98, 11.), (1., 0.),
    )

    # One skin: taper each swept lock back into the neighbouring coat. Stations,
    # projected side (1=X, 2=Y), length, crest lift (mm), sweep in radians.
    _LOCKS = (
        (.238, 1, .084, 8, .25), (.275, -1, .102, 10, -.20),
        (.320, 2, .090, 8, .18), (.356, 1, .108, 12, -.25),
        (.411, -1, .108, 10, .22), (.455, -2, .113, 12, -.25),
        (.483, 1, .109, 14, .32), (.537, 2, .116, 10, -.32),
        (.581, -1, .100, 10, .36), (.608, 1, .127, 15, -.35),
        (.650, -2, .115, 13, -.29), (.696, 2, .120, 16, .22),
        (.717, 1, .112, 11, .23), (.779, -1, .107, 10, -.31),
        (.812, -2, .124, 11, .29), (.838, 1, .099, 11, -.19),
        (.870, 2, .112, 12, -.25), (.911, -1, .098, 10, .25),
        (.937, 1, .088, 8, .27), (.966, -2, .078, 6, .15),
    )


    def _plume(path: F64) -> F64:
        rows, cols = gemini_tail._ROWS, gemini_tail._COLS
        field = np.zeros_like(path)
        field[:, 0] = 1.
        _, side, normal = hairlock.frame(path, field, hold=0.)
        t = np.arange(rows)[:, None] / rows
        a = np.arange(cols)[None, :] * (2*pi/cols)
        radial = normal[:-1, None] * np.cos(a)[..., None] + side[:-1, None] * np.sin(a)[..., None]
        # Smooth the radius changes independently of the parallel-transport frame.
        kernel = np.hanning(11)
        radius = hairlock.soft(hairlock.along(t[:, 0], _RADII), kernel/kernel.sum())
        radius[-5:] = hairlock.along(t[-5:, 0], _RADII)
        flow = a + .25*np.sin(t*6.) - .48*t
        gate = hairlock.ss(.12, .26, t) * (1.-hairlock.ss(.91, .99, t))
        texture = .019*np.cos(7*flow) + .012*np.sin(11*flow + 7*t) + .006*np.cos(17*flow - 5*t)
        coat = radius[:, None] * (1. + gate*texture)
        for crest, axis, length, height, drift in _LOCKS:
            i = round(crest*rows)
            k = abs(axis)-1
            direction = np.arctan2(side[i, k]*axis, normal[i, k]*axis)
            q = (t-crest)/length
            angle = a - direction - drift*q
            width = .135 + .25*np.clip(-q, 0., 1.)
            body = hairlock.ss(-1., .015, q) * (1.-hairlock.ss(0., .125, q))
            coat += height*body*np.exp((np.cos(angle)-1.)/width**2)
        return path[:-1, None] + radial * (coat[..., None]*.001)


    def fit(ctx, objects) -> dict:
        """Adjust gh_tail only. Keep its existing binding and update its matching chain."""
        parts = objects.values() if isinstance(objects, Mapping) else objects
        obj = next(o for o in parts if o.name == "gh_tail")
        mesh = obj.data
        chain = ctx.chains["gm_tail"]
        rows, cols, step = gemini_tail._ROWS, gemini_tail._COLS, gemini_tail._STEPS
        if len(mesh.vertices) != rows*cols+2 or mesh.shape_keys or mesh.users != 1:
            raise ValueError("Expected the single-user Gemini tail coat before rig binding")
        if chain.parent != "hips" or chain.pts.shape != (rows//step+1, 3):
            raise ValueError("Unexpected Gemini tail chain")
        coords = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", coords.ravel())
        rings = coords[:-2].reshape(rows, cols, 3)
        seat = rings[:step].mean(axis=1, dtype=float)
        spine = np.vstack((chain.pts[1], np.asarray(_SWEEP, float)*.001))
        path = np.vstack((seat, hairlock.dense(spine, n=rows-step+1)))
        plume = _plume(path)
        # Leave the cap and narrow throat of the funnel exactly as built.
        pinned = 8
        blend = hairlock.ss(pinned-1., 15., np.arange(step, dtype=float))[:, None, None]
        rings[:step] += blend*(plume[:step]-rings[:step])
        rings[step:] = plume[step:]
        coords[-2] = path[-1]
        mesh.vertices.foreach_set("co", coords.ravel())
        mesh.update()
        # Ctx.finish derives both the rest bones and the dynamics record from pts.
        chain.pts[2:] = path[2*step::step]
        moved = (rows-pinned)*cols + 1  # plus the tip, not the root cap
        return {"parts": {obj.name: moved}, "vertices": moved, "links": len(chain.pts)-1,
                "tip_mm": (path[-1]*1000.).round(2).tolist(),
                "max_x_mm": round(float(coords[:, 0].max())*1000., 2)}
