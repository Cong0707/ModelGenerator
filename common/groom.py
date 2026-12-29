"""Hair guides and rest cages. Positions and offsets are in metres after guide import."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, RectBivariateSpline
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, maximum_filter, maximum_filter1d

from common.kinds import F64
from common.mesh_io import vertex_field
from common.runtime import NATIVE

if NATIVE:
    from mathutils.bvhtree import BVHTree
    from common.hairlock import (
        Build, Facing, Lock, Profile, Span, Style, Swing, Table, Tether,
        along, dense, frame, scale_profile, soft, ss, strike, unit, way,
    )
    from common.hairsheet import Ridge, relief, tab


def iter_sections(ha: F64) -> Iterator[tuple[int, int, int]]:
    """Yield [lo, hi), ring size for regular single-pole lofts, never forked sheets.

    The second channel stays constant per lock; the first is shared by a ring.
    Use attribute transitions, not a fixed row count or an object name.
    """
    if not len(ha):
        return
    bounds = np.r_[0, np.flatnonzero(np.diff(ha[:, 1])) + 1, len(ha)]
    for lo, hi in zip(bounds, bounds[1:]):
        steps = np.flatnonzero(np.diff(ha[lo:hi, 0])) + 1
        if not len(steps) or (hi - lo - 1) % steps[0] or np.any(np.diff(steps) != steps[0]) or steps[-1] != hi - lo - 1:
            raise ValueError(f"Expected uniform rings and a single tip at [{lo}, {hi})")
        yield int(lo), int(hi), int(steps[0])


def write_mesh(me, xyz, *, rest=True, rn=True, mn=None, after_update=None) -> None:
    """Write the fitted cage, preserving attribute ownership and solver precision.

    Callers handle sharing and shape keys. The optional model normals can be
    evaluated before or after rounding by the caller; rest normals come from
    the updated mesh, after any crease correction. Never create missing layers.
    """
    co = np.asarray(xyz, np.float32)
    if co.shape != (len(me.vertices), 3) or not np.isfinite(co).all():
        raise ValueError("Invalid cage coordinates")
    if mn is not None:
        mn = np.asarray(mn, np.float32)
        if mn.shape != co.shape or not np.isfinite(mn).all():
            raise ValueError("Invalid cage normals")
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    if after_update is not None:
        after_update(me)
    if rest and (field := me.attributes.get("rest")) is not None:
        field.data.foreach_set("vector", co.ravel())
    if rn and (field := me.attributes.get("rn")) is not None:
        field.data.foreach_set("vector", vertex_field(me, "normal"))
    if mn is not None and (field := me.attributes.get("mn")) is not None:
        field.data.foreach_set("vector", mn.ravel())


def height_share(line: F64, z: float, *, rule: str) -> float:
    """A sampled station, not an interpolated crossing. All rules use the full path."""
    heights = line[:, 2]
    if rule == "descent":
        peak = int(np.argmax(heights))
        below = np.minimum.accumulate(heights[peak:])
        index = peak + np.searchsorted(-below, -z)
    elif rule == "first_below":
        index = np.flatnonzero(heights < z)[0]
    elif rule == "nearest":
        index = np.argmin(np.abs(heights - z))
    else:
        raise ValueError(f"Unknown height rule: {rule}")
    return float(index) / (len(line) - 1)


def station_shares(line: F64, points: F64, *, by_arc: bool = False) -> F64:
    """Attach authored stations to the nearest sample, leaving any end constraints to the caller."""
    ix = np.array([int(((line - p) ** 2).sum(1).argmin()) for p in points])
    if by_arc:
        d = way(line)
        return d[ix] / d[-1]
    return ix / (len(line) - 1)


@dataclass(frozen=True, slots=True)
class Suspension:
    """A family of guide chains. Start height and rigid interval need not coincide."""

    group: str
    swing: Swing
    rigid: Span
    start: float
    rule: str
    density: float
    tether: Tether | None = None

    def hang(self, b: Build, name: str, path: F64, nodes: int, *, line: F64 | None = None) -> None:
        # Decide release on the authored line, before any field deforms the chain.
        guide = dense(path) if line is None else line
        start = height_share(guide, self.start, rule=self.rule)
        b.chain(name, path, nodes, self.swing, self.group, start, self.density, guide=guide)


@dataclass(frozen=True, slots=True)
class GuideSet:
    """Loft (x, y, z, half width) rows using one style and an optional chain policy.

    Keep the original width stations or sample a shape-preserving curve thereon.
    The loft still re-samples at its own curvature- and tip-dependent positions.
    A guide with nodes creates the chain; a daughter names it without new nodes.
    """

    builder: Build
    style: Style
    section: str
    thickness: Profile
    rings: int
    units_per_m: float = 1.0
    smooth_width: bool = False
    roll_gain: float = 1.0
    suspension: Callable[[str], Suspension] | None = None

    def lock(self, bag, side, rows, *, sec=None, h=None, n=None, roll=None, face=None,
             drape=None, nodes=0, arch=None, **style) -> Lock:
        stations = np.asarray(rows, float) / self.units_per_m
        points = stations[:, :3].copy()
        points[:, 0] *= side
        n = self.rings if n is None else n
        distance = way(points)
        t, w = distance / distance[-1], stations[:, 3]
        if self.smooth_width:
            profile = PchipInterpolator(t, w)
            t = np.linspace(0.0, 1.0, n)
            w = profile(t)
        if nodes and not drape:
            raise ValueError("A new guide chain needs a name")
        if drape:
            if self.suspension is None:
                raise ValueError("A suspended guide needs a chain policy")
            policy = self.suspension(drape)
            if nodes:
                policy.hang(self.builder, drape, points, nodes)
            style.update(chains=drape, rigid=policy.rigid, steady=True, tether=policy.tether)
        shape = replace(self.style, facing=self.style.facing if face is None else face,
                        twist=scale_profile(self.style.twist if roll is None else roll, side * self.roll_gain),
                        k=self.style.k if arch is None else arch, **style)
        return self.builder.lock(bag, points, list(zip(t, w)), h=self.thickness if h is None else h,
                                 sec=self.section if sec is None else sec, n=n, style=shape)

    def pair(self, bag, rows, *, roll, opposite=None, roll_ratio=-1.0, **style) -> None:
        """Share the section recipe. The second guide may retain its own contour and roll response.

        Positive ratios follow the first turn; negative ratios reverse it. Cancel the
        built-in side reversal before applying this independent signed ratio.
        """
        self.lock(bag, 1, rows, roll=roll, **style)
        counter = scale_profile(roll, -roll_ratio)
        self.lock(bag, -1, rows if opposite is None else opposite, roll=counter, **style)


def follow(b: Build, name: str, t: F64, across: F64, outward: F64) -> F64:
    """Independent offsets in the transported frame of the parent, including past its tip."""
    center, _, side, normal = b.at(name, t)
    return center + side * across[:, None] + normal * outward[:, None]


def braid(path, facing: Facing, *, strands: int, turns: float, phase: float, radii: Span,
          taper: Table, samples: int, stride: int) -> Iterator[F64]:
    """Interleave guides about a curved axis, oscillating twice in depth per cycle."""
    center = dense(path, samples)
    _, side, normal = frame(center, facing(center))
    theta = np.linspace(0, 2 * np.pi * turns, samples)
    width = along(np.linspace(0, 1, samples), taper)
    for i in range(strands):
        angle = theta + i * 2 * np.pi / strands + phase
        offsets = (side * (np.sin(angle) * radii[0] * width)[:, None],
                   normal * (np.sin(2 * angle) * radii[1] * width)[:, None])
        yield (center + offsets[0] + offsets[1])[::stride]


def radial_profile(outline_mm: F64, elevations: F64, azimuths: F64, bounds_mm: Span) -> RectBivariateSpline:
    """Periodic superellipse sections: azimuth, radius, shoulder Z, crown Z, power.

    Intersect all polar rays by bisection, keeping the authoring units until the final fit.
    """
    around, e = np.meshgrid(np.radians(azimuths), np.radians(elevations))
    shape = CubicSpline(np.radians(outline_mm[:, 0]), outline_mm[:, 1:], bc_type="periodic")
    width, shoulder, top, power = np.moveaxis(shape(around), -1, 0)
    lo, hi = (np.full(around.shape, end) for end in bounds_mm)
    for _ in range(32):
        r = (lo + hi) / 2
        x = r * np.cos(e) / width
        z = np.maximum(r * np.sin(e) - shoulder, 0) / (top - shoulder)
        inside = x**power + z**power < 1
        lo, hi = np.where(inside, r, lo), np.where(inside, hi, r)
    return RectBivariateSpline(elevations, azimuths, (lo + hi) / 2000)


class GuideCurtain:
    """Fit radial slices across several descending guides without fitting their small ripples.

    Each slice uses only the first downward crossing of a line. Frequency penalties,
    smoothing, support range and the transition back to an upper surface are independent.
    """

    def __init__(self, paths, *, axis_y: float, heights, angles, samples: int, penalties,
                 padding: float, blur: Span, steps: Span, upper, blend: Span, bounds):
        self.axis_y, self.dz = axis_y, heights[2]
        self.z, self.f = np.arange(*heights), np.radians(np.arange(*angles))
        self.steps, self.upper, self.blend, self.bounds = steps, upper, blend, bounds
        regularizer = np.diag([0, *(d for d in penalties for _ in range(2))])

        def waves(angle):
            return np.stack([1 + 0 * angle, *(fn(i * angle) for i in range(1, len(penalties) + 1)
                                             for fn in (np.cos, np.sin))], 1)

        lines = [dense(p, samples) for p in paths]
        slices = []
        for z in self.z.tolist():
            hits = []
            for p in lines:
                ix = np.flatnonzero((p[:-1, 2] >= z) & (p[1:, 2] < z))
                if len(ix):
                    a, b = p[ix[0]], p[ix[0] + 1]
                    t = (a[2] - z) / (a[2] - b[2])
                    hits.append(a * (1 - t) + b * t)
            if not hits:
                raise ValueError(f"No guides cross the measurement plane at {z}")
            f, r = self.polar(np.array(hits))
            coefficients = np.linalg.lstsq(np.concatenate([waves(f), regularizer]),
                                           np.concatenate([r, np.zeros(len(regularizer))]), rcond=None)[0]
            slices.append(waves(np.clip(self.f, f.min() - padding, f.max() + padding)) @ coefficients)
        self.grid = gaussian_filter(np.array(slices), blur, mode="nearest")

    def polar(self, points: F64) -> tuple[F64, F64]:
        x, y = points[:, 0], points[:, 1] - self.axis_y
        return np.arctan2(x, y), np.hypot(x, y)

    def radius(self, f: F64, z: F64) -> F64:
        at = [(z - self.z[0]) / self.dz, (f - self.f[0]) / (self.f[1] - self.f[0])]
        return map_coordinates(self.grid, at, order=1, mode="nearest")

    def under(self, path: F64, gap: float) -> F64:
        points = np.array(path, float)
        f, r = self.polar(points)
        z = points[:, 2]
        target = np.minimum(r, self.radius(f, z) - gap)
        k = 1 + (target / np.maximum(r, 1e-6) - 1) * ss(*self.bounds[0], z) * ss(*self.bounds[1], z)
        points[:, 0] *= k
        points[:, 1] = self.axis_y + (points[:, 1] - self.axis_y) * k
        return points

    def __call__(self, points: F64) -> tuple[F64, F64]:
        f, _ = self.polar(points)
        z = points[:, 2]
        r = self.radius(f, z)
        radial = np.stack([np.sin(f), np.cos(f), 0 * f], 1)
        tangent = np.stack([np.cos(f), -np.sin(f), 0 * f], 1)
        df, dz = self.steps
        slope_f = (self.radius(f + df, z) - self.radius(f - df, z)) / (2 * df) / r
        slope_z = (self.radius(f, z + dz) - self.radius(f, z - dz)) / (2 * dz)
        n = unit(radial - tangent * slope_f[:, None] - np.array([0, 0, 1.0]) * slope_z[:, None])
        q = radial * r[:, None]
        q[:, 1] += self.axis_y
        q[:, 2] = z
        w = ss(*self.blend, z)[:, None]
        if w.max() > 0:
            p, normal = self.upper(points)
            q = p * w + q * (1 - w)
            n = unit(normal * w + n * (1 - w))
        return q, n


def conform(b: Build, e: Lock, surface, weight: F64, lift: F64, inset, edge, *,
            from_guide: bool, flatten: float = 0.0) -> None:
    """Fit all columns of a loft, never its tip or branch faces.

    New sheets project their guide rails and update the centreline before branching.
    Finished locks instead project their current geometry without rebinding the guide.
    """
    n, m = e.rows()
    rings = b.rings(e)
    x, y, _, upper = e.sec
    t, line = e.share[:n], e.line[:n]
    depth = y[None] * e.height[:n, None] * (1 - flatten * weight[:, None])
    relief = edge(t[:, None], np.clip(x, -1, 1)[None]) if edge else 0.0
    depth = depth + lift[:, None] + relief - inset * (np.arange(m) >= upper)[None]
    base = rings
    if from_guide:
        base = line[:, None] + e.side[:n, None] * (x[None] * e.width[:n, None])[..., None]
    q, normal = surface(base.reshape(-1, 3))
    target = (q + normal * depth.reshape(-1, 1)).reshape(n, m, 3)
    w = weight[:, None, None]
    rings[:] = rings * (1 - w) + target * w
    if from_guide:
        q, normal = surface(line)
        line[:] = line * (1 - weight[:, None]) + (q + normal * lift[:, None]) * weight[:, None]


def surface(b: Build, bags, *, skip=(), keep=None, above=None, owners=None) -> BVHTree:
    """Build a ray surface of selected (bag, lock) keys in original face order.

    Optionally report a key per retained face, so nearby layers can respond to
    the very same ray without cross-layer smoothing. An altitude mask tests the
    first vertex of each face, not its centroid.
    """
    points, faces = [], []
    for name in bags:
        if name not in b.bags:
            continue
        bag = b.bags[name]
        v = np.concatenate(bag.points)
        base = len(points)
        points.extend(v.tolist())
        for f, index in zip(bag.faces, bag.owners().tolist()):
            key = name, index
            if key in skip or (keep is not None and key not in keep):
                continue
            if above is not None and v[f[0], 2] <= above:
                continue
            faces.append(tuple(base + i for i in f))
            if owners is not None:
                owners.append(key)
    return BVHTree.FromPolygons(points, faces)


def depths(tree: BVHTree, starts: F64, outward: F64, distance: float) -> F64:
    """Inward ray lengths for a line, row grid or angular grid. Missing rays stay missing."""
    rays = zip(starts.reshape(-1, 3), outward.reshape(-1, 3))
    hits = [np.nan if (d := strike(tree, p, -v, distance)) is None else d for p, v in rays]
    return np.array(hits).reshape(outward.shape[:-1])


def measured_blur(values: F64, mask: F64, sigma, floor: float) -> F64:
    """Normalize a filtered measurement by its coverage, without bleeding in unknown samples."""
    return gaussian_filter(values * mask, sigma) / np.maximum(gaussian_filter(mask, sigma), floor)


def tent(values: F64, radius: int) -> F64:
    """Symmetric triangular filter with constant extension at the terminal stations."""
    kernel = radius - np.abs(np.arange(1 - radius, radius))
    return soft(values, kernel / radius**2)


def seat_rings(rings: F64, tree: BVHTree, origin: F64, *, cast: Span, gap: float, heights: Span,
               smooth: int, outer_column: int | None = None, fade: float = 0.0, peak: int = 0) -> None:
    """Translate whole rings: follow a surface both ways, or only lift an exposed rail.

    When following, bridge missing measurements in station order. A lifted rail
    never pulls its neighbours inward or changes the section thickness.
    """
    center = rings.mean(1) if outer_column is None else rings[:, outer_column]
    v = unit(center - origin)
    offset, distance = cast
    d = offset - depths(tree, center + v * offset, v, distance) + gap
    hit = np.isfinite(d)
    z0, z1 = heights
    if outer_column is None:
        if not hit.any():
            return
        d = np.interp(np.arange(len(d)), np.flatnonzero(hit), d[hit])
        shift = tent(d, smooth) * ss(z0, z1, center[:, 2])
    else:
        d = np.where(hit, np.maximum(d, 0.0), 0.0)
        if peak:
            d = np.maximum(d, tent(d, peak))
        shift = tent(d, smooth) * ss(z0, z0 + fade, center[:, 2]) * ss(z1, z1 - fade, center[:, 2])
    rings += (v * shift[:, None])[:, None]


def limit_layers(rings: F64, tree: BVHTree, origin: F64, polar, *, gap: float, reach: float,
                 angles: Span, feather: Span, window, blur: Span) -> None:
    """Push an underlying layer inward, smoothing across the cyclic section but not past its ends."""
    points = rings.reshape(-1, 3)
    r, _, h = polar(points)
    directions = (points - origin) / r[:, None]
    active = h > angles[0]
    rays = directions[active]
    d = depths(tree, origin + rays * reach, rays, reach)
    correction = np.zeros(len(r))
    correction[active] = np.where(np.isfinite(d), np.maximum(0.0, r[active] - (reach - d - gap)), 0.0)
    mode = ("nearest", "wrap")
    field = maximum_filter(correction.reshape(rings.shape[:2]), window, mode=mode)
    h = h.reshape(field.shape)
    a, b = angles
    outside, inside = feather
    delta = (np.maximum(gaussian_filter(field, blur, mode=mode), 0)
             * ss(a - outside, a + inside, h) * ss(b + inside, b - inside, h))
    points -= directions * delta.reshape(-1, 1)


class PolarGrid:
    """A pole-centred angular map for fairing multiple layers to independent height fields."""

    def __init__(self, origin: F64, radius, *, step: float, count: int, distance: float):
        self.origin, self.step, self.count, self.distance = origin, step, count, distance
        g = np.arange(-count, count + 1) * step
        x, y = np.meshgrid(g, g, indexing="ij")
        self.angle = np.hypot(x, y)
        a, t = np.arctan2(x, -y), np.radians(self.angle)
        self.direction = np.stack([np.sin(t) * np.sin(a), -np.sin(t) * np.cos(a), np.cos(t)], -1)
        self.azimuth = np.degrees(a)
        self.elevation = 90 - self.angle
        self.radius = radius(self.elevation, self.azimuth)
        self.points = origin + self.direction * self.radius[..., None]

    def relax(self, b: Build, bags, polar, *, groups, sample, sigma, clamp, coverage) -> None:
        """One Jacobi pass. Rebuild the support only between passes, never between layers."""
        owners = []
        tree = surface(b, bags, owners=owners)
        labels = {}
        for index, (locks, _, _) in enumerate(groups, 1):
            for key in locks:
                labels.setdefault(key, index)
        delta = np.zeros(self.angle.shape)
        mask = np.zeros(self.angle.shape, int)
        for i, j in zip(*np.where(sample)):
            v = self.direction[i, j]
            _, _, face, d = tree.ray_cast((self.origin + v * self.distance).tolist(), (-v).tolist(), self.distance)
            if face is not None and d is not None:
                delta[i, j] = self.radius[i, j] - self.distance + d
                mask[i, j] = labels.get(owners[face], 0)
        for index, (locks, weight, target) in enumerate(groups, 1):
            values = np.clip(delta + target, -clamp, clamp)
            field = measured_blur(values, (mask == index) * 1.0, sigma, coverage) * weight
            for name, number in locks:
                p = b.bags[name].points[number]
                r, az, e = polar(p)
                u = (90 - e) * np.sin(np.radians(az)) / self.step + self.count
                v = -(90 - e) * np.cos(np.radians(az)) / self.step + self.count
                d = map_coordinates(field, [u, v], order=1, mode="nearest")
                p += (p - self.origin) / r[:, None] * d[:, None]


@dataclass(frozen=True, slots=True)
class Combed:
    """A layer in the stack. Height, edge rolls, relief and thickness are in millimetres."""

    name: str
    level: Profile
    left: Profile
    right: Profile
    thick: float
    fade: Span | None = None
    ridges: tuple[Ridge, ...] = ()


def stack(b: Build, order: Sequence[Combed | str], *, base, omit):
    """Yield each panel with the already fitted surface underneath it.

    Bag names insert a whole layer at that position. Keep individual face
    order, including forks. Accumulate the updated geometry only on resume.
    """
    panels = [b.named[s.name] for s in order if isinstance(s, Combed)]
    pending = {(e.bag, e.index) for e in panels}
    bags = set(base) | {e.bag for e in panels} | {k for k in order if isinstance(k, str)}
    local = {}
    for name in bags:
        bag = b.bags[name]
        offsets = np.cumsum([0, *(len(v) for v in bag.points)])
        for f, i in zip(bag.faces, bag.owners().tolist()):
            local.setdefault((name, i), []).append(tuple(int(j - offsets[i]) for j in f))

    vertices, faces = [], []

    def add(name, i):
        offset = len(vertices)
        vertices.extend(b.bags[name].points[i].tolist())
        faces.extend(tuple(j + offset for j in f) for f in local[name, i])

    for name, bag in b.bags.items():
        if name in base:
            for i in range(len(bag.points)):
                if (name, i) not in pending and (name, i) not in omit:
                    add(name, i)
    for spec in order:
        if isinstance(spec, str):
            for i in range(len(b.bags[spec].points)):
                add(spec, i)
        else:
            e = b.named[spec.name]
            yield spec, e, BVHTree.FromPolygons(vertices, faces)
            add(e.bag, e.index)


@dataclass(frozen=True, slots=True)
class EdgeRoll:
    """Reduce thickness near a narrowing tip; exclude deliberately rolled edges from lift."""

    slim_width: float
    roll_mm: Span
    margin: float
    root_length: float
    ridge_rise: Span
    ridge_fade: Span

    def profile(self, e: Lock, spec: Combed, root: Profile):
        n, _ = e.rows()
        upper = e.sec.upper
        x = np.clip(e.sec.x, -1, 1)
        t = e.share[:n]
        down = t * e.length
        height = (tab(spec.level)(t) + tab(root)(down))[:, None]
        rolled = np.zeros((n, upper))
        slim = np.clip(e.width[:n] / self.slim_width, 0, 1)
        for sign, edge in ((-1, spec.left), (1, spec.right)):
            drop = tab(edge)(t)
            border = (sign * x[:upper] > self.margin)[None]
            rolled = np.maximum(rolled, ss(*self.roll_mm, drop)[:, None] * border)
            power = 3.0 if isinstance(edge, (int, float)) else 2.0
            height = height - (drop * slim * ss(0, self.root_length, down))[:, None] * np.maximum(sign * x, 0)[None]**power
        crest = relief(spec.ridges, t[:, None], x[None])
        height += crest * (ss(*self.ridge_rise, down) * ss(*self.ridge_fade, t))[:, None]
        return height, rolled, slim


def _peak(values: F64, kernel: tuple[int, float]) -> F64:
    window, blur = kernel
    peak = maximum_filter1d(values, window, mode="nearest")
    return gaussian_filter1d(peak, blur, mode="nearest")


@dataclass(frozen=True, slots=True)
class Filament:
    """Fine strands can descend as well as rise, with a second clearance test after blending."""

    gap_mm: float
    limit_mm: float
    blur: float
    cast: Span
    distance: float
    kernel: tuple[int, float]
    min_alignment: float

    def clear(self, points, ground, origin, direction):
        center = points.mean(1)
        v = unit(center - origin)
        offset, space = self.cast
        h = depths(ground, center + v * offset, v, space)
        delta = _peak(np.where(np.isfinite(h), np.maximum(0.0, self.distance - h), 0.0), self.kernel)
        alignment = np.maximum((v * direction.mean(1)).sum(1), self.min_alignment)
        return points + direction * (delta / alignment)[:, None, None]


@dataclass(frozen=True, slots=True)
class LayerPress:
    """Project sections along a chosen vector field onto a signed height field.

    The offset solve is in mm, the support and the editable mesh are in m.
    A pass moves whole rows. Only the last pass lets edges settle independently.
    """

    origin: F64
    field_mm: Callable[[F64], F64]
    edge: EdgeRoll
    passes: int
    iterations: int
    probe_mm: float
    min_slope: float
    max_step_mm: float
    ray: float
    clearance_mm: float
    release: float
    lift_mm: float
    kernel: tuple[int, float]
    edge_mm: Span
    edge_blur: float

    def project(self, points, direction, level):
        out = points.copy()
        for _ in range(self.iterations):
            height = self.field_mm(out)
            slope = (self.field_mm(out + direction * (self.probe_mm * 0.001)) - height) / self.probe_mm
            step = (level - height) / np.maximum(slope, self.min_slope)
            out += direction * np.clip(step, -self.max_step_mm, self.max_step_mm)[..., None] * 0.001
        return out

    def measure(self, points, ground):
        radial = points - self.origin
        axes = unit(radial)
        d = depths(ground, self.origin + axes * self.ray, axes, self.ray)
        # Keep single-vector norms here: later ray casts are sensitive to rounded hits.
        r = np.array([[np.linalg.norm(p) for p in row] for row in radial])
        return (r - self.ray + d) * 1000

    def lay(self, b: Build, spec: Combed, e: Lock, ground, *, root, free, direction, blend, filament=None):
        n, m = e.rows()
        top = e.sec.upper
        grid = b.rings(e)
        end = grid[-1].mean(0)
        levels, rolled, slim = self.edge.profile(e, spec, root)
        active = ss(free, free + self.release, e.share[:n] * e.length)[:, None]
        for _ in range(self.passes):
            placed = self.project(grid, direction, levels)
            gaps = self.measure(placed[:, :top], ground)
            lift = np.where(np.isfinite(gaps), np.maximum(self.clearance_mm - gaps, 0), 0) * active
            up = _peak((np.minimum(lift, self.lift_mm) * (1 - rolled)).max(1), self.kernel)
            if filament is not None:
                center = gaps[:, top // 2]
                met = np.flatnonzero(np.isfinite(center))
                if len(met):
                    dy = np.interp(np.arange(n), met, filament.gap_mm - center[met])
                    up = gaussian_filter1d(np.clip(dy, -filament.limit_mm, filament.limit_mm),
                                           filament.blur, mode="nearest")
            levels += up[:, None]
        x = np.clip(e.sec.x, -1, 1)
        limit, reach = self.edge_mm
        for j, sign in ((0, -1), (top - 1, 1)):
            drop = np.where(np.isfinite(gaps[:, j]), gaps[:, j] + up - self.clearance_mm, 0)
            drop = np.clip(np.where(drop < reach, drop, 0), 0, limit)
            drop = gaussian_filter1d(drop, self.edge_blur, mode="nearest")
            levels -= drop[:, None] * np.maximum(sign * x, 0)[None] ** 2
        thickness = np.full(n, spec.thick) if filament is not None else spec.thick * slim
        levels -= thickness[:, None] * ((1 - np.abs(x)**3)**0.6 * (np.arange(m) >= top))[None]
        w = blend[..., None]
        result = grid * (1 - w) + self.project(grid, direction, levels) * w
        if filament is not None:
            result = filament.clear(result, ground, self.origin, direction)
        grid[:] = result
        # Carry the pole with the final ring; never shrink the guide to its mean.
        b.points(e)[n * m] += grid[-1].mean(0) - end
        return round(float(up.max()), 1)


def meridian(azimuth, elevation, *, origin=(0, 0, 0), axes=(1, 1, 1), drift=0.0, scale=1.0):
    """Point on a drifting polar guide, or a unit casting ray when no axes are supplied."""
    e = math.radians(elevation)
    a = math.radians(azimuth + drift * math.cos(e))
    r = math.cos(e) * scale
    return (origin[0] + axes[0] * math.sin(a) * r,
            origin[1] - axes[1] * math.cos(a) * r,
            origin[2] + axes[2] * math.sin(e))


def over_hull(anchors, origin, project, *, subdivisions, radius) -> F64:
    """Spherical interpolation between arbitrary chart anchors, emitting shared joins once."""
    rays = [unit(p - origin) for p in anchors]
    arcs = []
    for first, last, n in zip(rays[:-1], rays[1:], subdivisions, strict=True):
        angle = math.acos(float(np.clip(first.dot(last), -1, 1)))
        den = max(math.sin(angle), 1e-6)
        points = [origin + (first * math.sin((1 - t) * angle) + last * math.sin(t * angle)) / den * radius
                  for t in np.linspace(0, 1, n, endpoint=False).tolist()]
        arcs.extend(points)
    arcs.append(origin + rays[-1] * radius)
    return project(np.array(arcs))


@dataclass(frozen=True, slots=True)
class Parting:
    """One parting axis drives the radial groove, its fitting mask and the final crest strip."""

    axis: float
    depth: float
    width: float
    softness: float
    runout: Span

    def recess(self, x, y):
        dx = x - self.axis
        groove = np.exp(-np.sqrt(dx * dx + self.softness**2) / self.width)
        return -self.depth * groove * ss(*self.runout, y)

    def strip(self, tree, *, height, xs, ys, penalty, limit, smooth, half_width, taper, ripple, lift, relief):
        """Follow the lowest exposed row sample near the axis, then re-seat smoothed centres.

        Form the frame before re-seating so height noise cannot flip the ribbon.
        The three longitudinal rails have independent relief but share both seams.
        """
        def top(x, y):
            hit = tree.ray_cast((x, y, height), (0, 0, -1))[0]
            return None if hit is None else hit.z

        across = (self.axis + xs).tolist()
        lowest = []
        for y in ys.tolist():
            hits = [(z + abs(x - self.axis) * penalty, x, z) for x in across if (z := top(x, y)) is not None]
            if hits:
                _, x, z = min(hits)
                lowest.append((x, y, z))
        if len(lowest) < 2:
            raise ValueError("The parting needs at least two exposed stations")
        points = np.array(lowest)
        radius, sigma = smooth
        g = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
        points[:, 0] = soft(np.clip(points[:, 0], self.axis - limit, self.axis + limit), g / g.sum())
        tangent = unit(np.gradient(points, axis=0))
        up = unit(np.array([0, 0, 1.0]) - tangent * tangent[:, 2:3])
        side = np.cross(tangent, up)
        n = len(points)
        amplitude, frequency, phase = ripple
        w = half_width * along(np.linspace(0, 1, n), taper) * (1 + amplitude * np.sin(np.arange(n) * frequency + phase))
        samples = [z if (p := top(x, y)) is None else p for x, y, z in points.tolist()]
        points[:, 2] = np.array(samples) + lift
        span = side * w[:, None]
        bump = up * relief
        vertices = np.concatenate([points - span - bump, points + bump, points + span - bump])
        faces = [(i, i + n, i + n + 1, i + 1) for j in (0, n) for i in range(j, j + n - 1)]
        a, b, _, d = (vertices[i] for i in faces[0])
        if np.cross(b - a, d - a)[2] <= 0:
            faces = [f[::-1] for f in faces]
        return vertices, faces


def scatter_roots(trees, center, pole, observations, rng, *, angles, spacing, stride, jitter,
                  dip, span, widths, bend, count, reach, stand_off, layer_lift, rise, ramp):
    """Grow a seeded row over the highest of several measured surfaces.

    Undisturbed pitch comes from measured azimuth/elevation samples. Draw
    lateral jitter, dip, width, arc length and bend in that order, then stride
    only after yielding the entire guide to the caller.
    """
    azimuth = angles[0] + rng.uniform(0, spacing)
    stations = np.linspace(1, 0, count).tolist()
    while azimuth < angles[1]:
        pitch = float(np.interp(azimuth, *observations))
        tip = np.array(meridian(azimuth + rng.normal(0, jitter), pitch - rng.uniform(*dip)))
        width = rng.uniform(*widths)
        angle = math.acos(float(np.clip(tip @ pole, -1, 1))) * rng.uniform(*span)
        up = unit(pole - tip * (pole @ tip))
        side = np.cross(tip, up)
        bow = rng.normal(0, bend)
        guide = []
        for t in stations:
            ray = unit(tip * math.cos(angle * t) + up * math.sin(angle * t) + side * bow * math.sin(math.pi * t))
            hits = (strike(tree, center + ray * reach, -ray, reach) for tree in trees)
            r = reach - min(reach if d is None else d for d in hits)
            guide.append(center + ray * (r + stand_off + layer_lift + rise * min(1.0, t * ramp)))
        yield np.array(guide), width
        azimuth += spacing * rng.uniform(*stride)
