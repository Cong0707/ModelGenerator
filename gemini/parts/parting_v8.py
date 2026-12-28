"""R36 crown parting and bun seating, on the original rest-space lofts."""
from __future__ import annotations

import numpy as np


def _ease(a, b, x):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t**3*(10. + t*(6.*t-15.))


from common.mesh_io import positions as _xyz

def _locks(mesh):
    ha = _xyz(mesh, "ha")
    cuts = np.r_[0, np.flatnonzero(np.diff(ha[:, 1]))+1, len(ha)]
    for lo, hi in zip(cuts, cuts[1:]):
        cols = np.flatnonzero(np.diff(ha[lo:hi, 0]))[0]+1
        if (hi-lo-1) % cols:
            raise ValueError("Unexpected V8 parting section")
        yield lo, hi, cols


def _ahoge(mesh, p):
    # The original curl lay almost perfectly edge-on along the +75 view.
    # Add a second arc in depth and let it roll back towards the tip.
    (lo, hi, cols), = _locks(mesh)
    v = p[lo:hi-1].reshape(-1, cols, 3)
    mid = np.vstack((v.mean(axis=1), p[-1]))
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
    t = s / s[-1]
    swing = 25.*np.sin(np.pi*t)**2 - 4.*_ease(.63, 1., t)
    v[..., 1] += swing[:-1, None] + .70*(v[..., 1]-mid[:-1, 1:2])
    p[-1, 1] += swing[-1]
    lead = s[:-1, None]
    root = _ease(40., 0., lead)
    v[..., 1] += 2.05*root + .245*lead*np.exp(-lead/15.)
    v[..., 2] += 5.2*root
    v[..., 0] -= .16*root*(v[..., 0]-mid[:-1, 0:1])


def _crown(mesh, p):
    # Return the short forward tongue into the part instead of threading
    # the central leaf through every fringe root. Keep both ear seats fixed.
    lo, hi, cols = list(_locks(mesh))[-1]
    v = p[lo:hi-1].reshape(-1, cols, 3)
    mid = v.mean(1)
    v[..., 1] += 13.*_ease(24., -31., v[..., 1])
    y = v[..., 1].mean(1)
    crest = 1707.12 - .0162*np.minimum(y-2., 0.)**2
    v[..., 2] += ((crest-mid[:, 2])*_ease(28., 2., y))[:, None]


def _buns(mesh, p):
    # Fair along each petal, never across the diagonal seams between petals.
    locks = list(_locks(mesh))
    if len(locks) != 18:
        raise ValueError("Unexpected V8 bun petal count")
    for lo, hi, cols in locks:
        v = p[lo:hi-1].reshape(-1, cols, 3)
        mid = v.mean(1)
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
        scale = 3.4 if cols > 6 else 2.3
        w = np.exp(-.5*((s[:, None]-s)/scale)**2)*np.gradient(s)
        w /= w.sum(1, keepdims=True)
        smooth = (w @ v.reshape(len(s), -1)).reshape(v.shape)
        blend = .88*_ease(0., 10., s)*_ease(0., 10., s[-1]-s)
        v += blend[:, None, None]*(smooth-v)
    # The underturns used to run through the full crown before re-emerging.
    # Turn them over the side of the dome, leaving the outside curls free.
    x = np.abs(p[:, 0])
    y = p[:, 1] - 12.
    z = p[:, 2] - 1600.
    seat = np.where(p[:, 0] > 0., 96.48, 96.15) + .33*(x-70.)
    seat -= .003*y*y + .13*z + .002*z*z
    p[:, 0] = np.sign(p[:, 0])*3.8*np.logaddexp(x/3.8, seat/3.8)
    # Ease back from the rear edge of the ear, including the unsubdivided cage.
    p[:, 1] += (_ease(20., 9., p[:, 1])*_ease(113., 98., np.abs(p[:, 0]))
                *_ease(1598., 1620., p[:, 2]))

    # One auto-creased rim segment on an otherwise soft seed cap made its
    # first subdivided half-row kink. Support the entire rim evenly.
    crease = mesh.attributes.get("crease_edge")
    if crease is not None:
        edges = np.empty((len(mesh.edges), 2), np.int32)
        mesh.edges.foreach_get("vertices", edges.ravel())
        values = np.empty(len(edges), np.float32)
        crease.data.foreach_get("value", values)
        for index in (1, 10):
            lo, _, cols = locks[index]
            rim = ((edges >= lo) & (edges < lo+cols)).all(axis=1)
            values[rim] = .25
        crease.data.foreach_set("value", values)


def fit(ctx, objects):
    """After R35 fitting, before binding. Also accepts an unposed R35 rest mesh."""
    from common import hairlock

    stages = {"gh_crown": _crown,
              "gh_ahoge": _ahoge, "gh_buns": _buns}
    report = {}
    for obj in objects:
        if obj.name not in stages or obj.type != "MESH" or obj.get("gemini_v8_parting"):
            continue
        mesh = obj.data
        if mesh.users != 1 or mesh.shape_keys:
            raise ValueError("Expected an unshared V8 hair cage: " + obj.name)
        base = _xyz(mesh)
        p = base*1000.
        stages[obj.name](mesh, p)
        co = (p*.001).astype(np.float32)
        if not np.isfinite(co).all():
            raise ValueError("Invalid V8 parting coordinates: " + obj.name)
        mesh.vertices.foreach_set("co", co.ravel())
        mesh.update()
        if mesh.attributes.get("rest"):
            mesh.attributes["rest"].data.foreach_set("vector", co.ravel())
        if mesh.attributes.get("rn"):
            normal = np.empty_like(co)
            mesh.vertices.foreach_get("normal", normal.ravel())
            mesh.attributes["rn"].data.foreach_set("vector", normal.ravel())
        if mesh.attributes.get("mn"):
            normal = hairlock.hull_n(co.astype(float)).astype(np.float32)
            mesh.attributes["mn"].data.foreach_set("vector", normal.ravel())
        obj["gemini_v8_parting"] = 1
        report[obj.name] = {"moved": int(np.any(co != base, axis=1).sum()),
                            "max_mm": round(float(np.linalg.norm(co-base, axis=1).max()*1000.), 4)}
    return report
