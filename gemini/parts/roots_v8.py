"""Longitudinal fairing of the V8 forelocks, in millimetres on the rest cage."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


# A single sagittal rail for the visible blades AND the returned temple leaf.
# Independent splines in y produce horizontal seams wherever their order swaps.
_RAIL = CubicSpline([1600, 1610, 1621, 1630, 1640, 1650, 1660, 1672, 1684, 1694, 1700],
                    [-80, -81.35, -81.95, -80.1, -75.25, -68.2, -59.1, -47.4, -35.2, -22, -10])


def _ease(a, b, x):
    t = np.clip((x - a) / (b - a), 0., 1.)
    return t**3 * (10. + t * (6.*t - 15.))


def _fair(v, reach):
    """Smooth corresponding rails in the projected plane, not across the lock.
    Sample by distance: the V7 rings get much denser near the tips.
    """
    dxz = np.diff(v.mean(axis=1)[:, [0, 2]], axis=0)
    s = np.r_[0., np.cumsum(np.linalg.norm(dxz, axis=1))]
    weights = np.exp(-.5 * ((s[:, None]-s) / reach)**2) * np.gradient(s)
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights @ v.reshape(len(v), -1)).reshape(v.shape)


def comb(name, index, section, depth, rings):
    """Re-seat entire cross-sections *before* the root joins the forehead.
    Keep the original point order, tip, brow windows and cheek returns.
    """
    cheek = name == "gh_curls"
    leaf = cheek and index % 5 == 1
    raw = rings * 1000.
    station = raw[..., 2].mean(axis=1, keepdims=True)
    if cheek and index % 5 == 2:
        # The short undercurl starts *inside* the join. Lengthen its buried
        # lead-in, preserving the original exit tangent below the brow.
        carry = _ease(1605., 1621., station)
        side = np.sign(raw[0, :, 0].mean())
        target = raw.copy()
        target[..., 0] -= side*6.5*carry
        target[..., 2] += 11.*carry
        arc = CubicSpline([1604., 1609., 1616., 1631.],
                          [-33.7, -38.9, -41.5, -43.5] if side > 0. else
                          [-41.3, -43.4, -44.6, -46.])
        target[..., 1] += _ease(1605., 1611., station)*(
            arc(station + 11.*carry) - raw[..., 1].mean(axis=1, keepdims=True))
        rings[:] = target*.001
        return
    w = _ease(1605., 1626., station)
    if not leaf:
        w *= _ease(1699., 1675., station)
    fair = _fair(raw, 7.5 if cheek else 6.)
    x = fair[..., 0]
    if name == "gh_fringe" and index in (12, 13):
        x -= np.sign(x)*1.8*_ease(1612., 1645., station)*_ease(1694., 1665., station)
    z = station + (fair[..., 2] - fair[..., 2].mean(axis=1, keepdims=True))
    shoulder = _ease(1622., 1666., station)
    if leaf:
        # The short front return used to start below the neighbouring blade,
        # then cut straight through its full width. Lead its root up to the part.
        u = _ease(1618., 1679., station)
        z = z + 7.5*u
        center = x.mean(axis=1, keepdims=True)
        x = center + (x-center)*(1. - .92*_ease(1651., 1678., station))
    elif name == "gh_fringe" and index in (14, 15):
        x -= np.sign(x)*4.3*_ease(1610., 1640., station)*_ease(1695., 1660., station)
    radius = .5 * np.ptp(x, axis=1, keepdims=True)
    # Evolve lateral curvature with the turn over the dome; the +X flank
    # continues behind the star, preserving the original asymmetry below.
    bend = .0064 - .00125*shoulder
    y = _RAIL(z) + bend*x*x + (8.5-5.*shoulder)*_ease(37.,71.,x)
    if name == "gh_fringe":
        # B4 is an underfold, not a third lock cutting across both A1 ribbons.
        if index == 22:
            depth += 6.3*_ease(1605., 1634., station)
        if index in (8, 9):
            depth = depth*(1.-.07*shoulder)
            if index == 9:
                depth += 2.15*_ease(1630., 1675., station)
        elif index in (10, 11, 12, 13):
            depth -= 1.35*shoulder
        elif index in (14, 15):
            depth += 3.6*_ease(1610., 1637., station)
        elif index in (20, 21):
            depth += 4.*shoulder
        if index in (7, 15, 21):
            # These three overlapping roots must all stay behind the temple
            # sheet. Recessing just the top one reveals the next cut edge.
            depth += 4.6*_ease(1618., 1665., station)
    if cheek and not leaf:
        # Roll the trailing lip back into the crown. The leading lip passes
        # underneath the short return, rather than over it midway down.
        outside = (.5 - .5*np.sign(x.mean())*section.x)[None, :]
        lift = .65 if index == 0 else 2.5
        y += shoulder*(lift + 14.*outside**2)
    if leaf:
        y += 4.9*_ease(1658., 1678., station)
    if name.startswith("gh_fringe_"):
        depth = depth * (1.-.28*shoulder)
    height = .20 if name.startswith("gh_fringe_") else .145
    y += depth - height*radius*section.y
    revised = np.stack((x, y, z), axis=-1)
    rings += w[..., None] * (.001*revised - rings)


def tuck(name, mesh, q):
    """Turn the forward end of the midline crown leaf under the parting."""
    if name == "gh_crown":
        ha = np.empty(q.shape, np.float32)
        mesh.attributes["ha"].data.foreach_get("vector", ha.ravel())
        mid = ha[:, 1] == ha[-1, 1]
        turn = np.maximum(0., (.021-q[mid, 1])/.052)**3
        q[mid, 2] -= .0058*turn
        q[mid, 1] += .0018*turn
    elif name == "gh_ahoge":
        q[:, 2] -= .005*_ease(1.719, 1.701, q[:, 2])


def fair_bun(mesh):
    """Feather automatic crease cutoffs along the bun petals, never across them.
    The rest cage, ring rims, tip fans, and uniformly sharp rails stay intact.
    """
    crease = mesh.attributes.get("crease_edge")
    if crease is None:
        return
    ha = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.attributes["ha"].data.foreach_get("vector", ha.ravel())
    cuts = np.r_[0, np.flatnonzero(np.diff(ha[:, 1])) + 1, len(ha)]
    edges = np.empty((len(mesh.edges), 2), np.int32)
    mesh.edges.foreach_get("vertices", edges.ravel())
    lookup = {tuple(sorted(pair)): k for k, pair in enumerate(edges)}
    weights = np.empty(len(edges), np.float32)
    crease.data.foreach_get("value", weights)
    for lo, hi in zip(cuts, cuts[1:]):
        # ha.x is constant across a ring. Each petal ends in a single pole.
        cols = np.count_nonzero(ha[lo:hi, 0] == ha[lo, 0])
        rail = np.array([lookup[j, j+cols] for j in range(lo, hi-1-cols)]).reshape(-1, cols)
        source = weights[rail]
        # Only the 0 / .85 masks from the automatic dihedral threshold.
        # Leave hand-authored creases and an already-faired mesh alone.
        auto = np.all((source == 0.) | np.isclose(source, .85), axis=0)
        active = auto & (np.ptp(source, axis=0) > 0.)
        if not np.any(active):
            continue
        # Measured Fine=1 response is min(10*w*w, 1). Filter this actual
        # sharpness, not the stored weight: .32 and .85 are equally sharp.
        s = np.arange(len(rail), dtype=float)
        kernel = np.maximum(0., 1. - ((s[:, None]-s)/8.)**2)**3
        kernel /= kernel.sum(axis=1, keepdims=True)
        sharp = kernel @ (source[:, active] > 0.)
        weights[rail[:, active]] = np.sqrt(.1*sharp)
    crease.data.foreach_set("value", weights)
    mesh.update()
