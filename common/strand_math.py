"""Guide interpolation, section transport and contact in the caller’s coordinate system.

A section is a closed ring. The path includes one extra point for the common tip;
no operation changes indexing, winding or the longitudinal seam.
"""
from __future__ import annotations

import numpy as np

from . import mesh_io
from .catmull import smoothstep


def hermite(values, samples, *, knots=None, flat_ends=False):
    """Read scalar or vector keys. Without knots, stations are uniform on [0, 1]."""
    p = np.asarray(values, float)
    if knots is None:
        u = np.clip(samples, 0., 1.) * (len(p)-1)
        i = np.minimum(u.astype(int), len(p)-2)
        f = u - i
        m = np.gradient(p, axis=0)
    else:
        u = np.asarray(knots, float)
        if len(u) != len(p) or np.any(np.diff(u) <= 0.):
            raise ValueError("Guide stations must be strictly increasing")
        i = np.clip(np.searchsorted(u, samples)-1, 0, len(u)-2)
        h = u[i+1] - u[i]
        f = np.clip((samples-u[i])/h, 0., 1.)
        m = np.gradient(p, u, axis=0)
    if flat_ends:
        m[0] = m[-1] = 0.
    if p.ndim == 2:
        f = f[:, None]
        if knots is not None:
            h = h[:, None]
    change = p[i+1] - p[i]
    if knots is None:
        return p[i] + f*(m[i] + f*((3.-2.*f)*change + (f-2.)*m[i] + (f-1.)*m[i+1]))
    slope = ((1.-f)*m[i] - f*m[i+1])
    return p[i] + f*f*(3.-2.*f)*change + h*f*(1.-f)*slope


def fair(values, passes, *, minimum=None):
    """Diffuse along the first axis, keeping endpoints and optional lower bounds."""
    q = values.copy()
    for _ in range(passes):
        q[1:-1] = .25*q[:-2] + .5*q[1:-1] + .25*q[2:]
        if minimum is not None:
            q = np.maximum(q, minimum)
    return q


def smooth_rails(values, arc, reach, *, linear=True):
    """Local linear fit (no hooked tips), or sample-spacing-weighted Gaussian."""
    d = arc[:, None] - arc[None, :]
    weights = np.exp(-.5 * (d / reach)**2)
    if linear:
        first = (weights*d).sum(axis=1)
        second = (weights*d*d).sum(axis=1)
        weights *= second[:, None] - first[:, None]*d
    else:
        weights *= np.gradient(arc)
    total = weights.sum(axis=1, keepdims=True)
    if np.any(total <= 0.):
        raise ValueError("Insufficient rail samples in smoothing radius")
    weights /= total
    return (weights @ values.reshape(len(arc), -1)).reshape(values.shape)


def carried_root(root, before, after):
    """Project onto a parent polyline and carry the same segment fraction."""
    edge = np.diff(before, axis=0)
    along = ((root-before[:-1])*edge).sum(axis=1)
    t = np.clip(along / np.square(edge).sum(axis=1).clip(1.e-9), 0., 1.)
    near = before[:-1] + edge*t[:, None]
    i = int(np.argmin(np.linalg.norm(near-root, axis=1)))
    return after[i] + t[i]*(after[i+1]-after[i])


def transported(rings, before, after, *, roll=None, epsilon=1.e-6):
    """Rotate offsets by the shortest tangent arc, then optionally roll per row."""
    def tangents(path):
        t = np.gradient(path, axis=0)[:-1, None]
        return t / np.maximum(1.e-9, np.linalg.norm(t, axis=-1, keepdims=True))

    a, b = tangents(before), tangents(after)
    axis = np.cross(a, b)
    r = rings - before[:-1, None]
    cross = np.cross(axis, r)
    r = r + cross + np.cross(axis, cross) / np.maximum(epsilon, 1. + (a*b).sum(-1, keepdims=True))
    if roll is not None:
        angle = roll[:, None, None]
        c = np.cos(angle)
        r = r*c + np.cross(b, r)*np.sin(angle) + b*(b*r).sum(-1, keepdims=True)*(1.-c)
    return r


def joined_surface(meshes, *, scale):
    """One query surface for a group of meshes in a common local frame."""
    points, faces = [], []
    count = 0
    for mesh in meshes:
        p = mesh_io.positions(mesh)*scale
        points.append(p)
        faces.append(mesh_io.triangles(mesh) + count)
        count += len(p)
    return mesh_io.surface_tree(np.vstack(points), np.vstack(faces))


def ray_lift(rows, trees, axis, active, *, reach, gap, grazing, passes, refine=False, spread=None):
    """One lift per ring. Probe edge midpoints only for residual penetrations.

    ``spread=(arc, base, scale)`` carries the largest detour along the guide;
    overlapping supports do not accumulate. Axis is a unit vector.
    """
    need = np.zeros(len(rows))
    for i in np.flatnonzero(active):
        row = samples = rows[i]
        if refine:
            samples = np.vstack((row, .5*(row + np.roll(row, 1, axis=0))))
            if i+1 < len(rows):
                samples = np.vstack((samples, .5*(row + rows[i+1])))
        for point in samples:
            for tree in trees:
                hit, normal, _, distance = tree.ray_cast(point + reach*axis, -axis)
                if hit is not None:
                    margin = gap / max(grazing, abs(np.dot(normal, axis)))
                    need[i] = max(need[i], reach - distance + margin)
    q = need
    if spread is not None:
        arc, base, scale = spread
        width = base + scale*need.max()
        ramps = 1. - smoothstep(0., width, np.abs(arc[:, None]-arc[None, :]))
        q = np.max(ramps*need[None, :], axis=1)
    return fair(q, passes, minimum=need)


def seat_depth(rows, tree, active, gap, *, origin, catch, retreat, pad, steps):
    """Drape sections along +Y from a near plane; refine with true 3D distances."""
    offset = np.zeros(len(rows))
    for i in np.flatnonzero(active):
        row = rows[i]
        hits = ((tree.ray_cast((x, origin, z), (0., 1., 0.))[0], y) for x, y, z in row)
        limit = min((hit.y-y for hit, y in hits if hit is not None), default=None)
        if limit is None or limit > catch:
            continue
        lo, hi = min(-retreat, limit-pad), limit
        for _ in range(steps):
            mid = .5*(lo+hi)
            if any(tree.find_nearest((x, y+mid, z))[3] < gap[i] for x, y, z in row):
                hi = mid
            else:
                lo = mid
        offset[i] = lo
    return offset


def clear_sections(points, faces, sections, surfaces, adjust, *, fixed, passes):
    """Resolve only intersecting lofts. Recheck every obstacle at storage precision."""
    def contacts(xyz):
        loft = mesh_io.surface_tree(xyz, faces)
        counts, touched = {}, {}
        for name, tree in surfaces.items():
            pairs = loft.overlap(tree)
            counts[name] = len(pairs)
            if pairs:
                touched[name] = np.unique(faces[[i for i, _ in pairs]])
        return counts, touched

    sections = tuple(sections)
    before, touched = contacts(points)
    after, changed = before, set()
    q = points.copy()
    for step in range(passes):
        if not touched:
            break
        for index, (lo, hi, cols) in enumerate(sections):
            keys = {k for k, ids in touched.items() if np.any((ids >= lo) & (ids < hi))}
            if keys:
                adjust(q[lo:hi-1].reshape(-1, cols, 3), keys, step > 0)
                changed.add(index)
        q[fixed] = points[fixed]
        after, touched = contacts(q.astype(np.float32))
    if touched:
        raise ValueError(f"Unresolved section contact: {after}")
    q = q.astype(np.float32)
    moved = np.any(q != points, axis=1)
    return q, dict(before=before, after=after, locks=sorted(changed), moved=int(moved.sum()))
