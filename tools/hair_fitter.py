"""Hair cards from measured silhouettes, tree lofting, exact export, replay and QA.
Coordinates: metres, Z up; front looks down +Y. Images are RGB, pixel origin at upper left.
This single file is distributable on its own; no data files, host, or project imports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter



import numpy as np


def _groom_ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _groom_unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-14)


def _groom_bishop(points, initial):
    """Rotation-minimizing frame. Parallel transport by the short arc on S²."""
    tangent = _groom_unit(np.gradient(points, axis=0))
    axis = np.empty_like(tangent)
    if abs(_groom_unit(initial) @ tangent[0]) > .998:
        initial = np.eye(3)[np.argmin(abs(tangent[0]))]
    axis[0] = _groom_unit(initial - tangent[0] * (initial @ tangent[0]))
    for j in range(1, len(axis)):
        a, b, u = tangent[j - 1], tangent[j], axis[j - 1]
        # Two reflections, expressed without an axis-angle singularity at zero.
        axis[j] = u - (a + b) * ((u @ b) / max(1e-12, 1.0 + a @ b))
    axis = _groom_unit(axis)
    return tangent, axis, np.cross(tangent, axis)


def _groom_envelope(guides, skull, length):
    """Filter measured sides independently; never convert missing views into observations."""
    origin, radii = skull[:3], skull[3:]
    samples = guides.get("profile") or []
    robust = guides.get("robust_fit", False)
    grid = np.linspace(-1.2, length + .2, max(56, int(30 * length)))
    # The smoothing support has physical extent, independent of image resolution.
    sigma = max(.12, min(.34, .052 * length)) / (grid[1] - grid[0])
    if robust:
        sigma = max(sigma, min(.48, .085 * length + .13) / (grid[1] - grid[0]))
    reach = int(np.ceil(3.0 * sigma))
    kernel = np.exp(-.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    curves = {}
    for key, dim in (("xmin", 0), ("xmax", 0), ("ymin", 1), ("ymax", 1),
                     ("gap_xmin", 0), ("gap_xmax", 0)):
        data = {}
        for row in samples:
            if robust and row.get(key + "_source") == "inferred":
                continue
            if row.get(key[0] + "_source") == "inferred" or row.get(key) is None:
                continue
            z = (origin[2] - float(row["z"])) / radii[2]
            value = (float(row[key]) - origin[dim]) / radii[dim]
            if np.isfinite(z) and np.isfinite(value) and -1.2 <= z <= length + .3:
                data[z] = value
        if data:
            loc, val = np.asarray(sorted(data.items())).T
            if robust and key.startswith("gap_"):
                # A gap at the crown must not get interpolated through an
                # unbroken back to a second gap half a metre below it.
                for row in samples:
                    if row.get("x_source") != "inferred" and key not in row:
                        data[(origin[2] - float(row["z"])) / radii[2]] = 0.
                loc, val = np.asarray(sorted(data.items())).T
            raw = np.interp(grid, loc, val)
            filtered = np.convolve(np.pad(raw, reach, "edge"), kernel / kernel.sum(), "valid")
            curves[key] = (filtered, loc[0], loc[-1])

    def measure(key, drop, default, weight=1.0):
        if key not in curves:
            return default
        values, lo, hi = curves[key]
        margin = max(.93, .27 * length)
        support = _groom_ramp(lo - margin, lo, drop) * _groom_ramp(hi + margin, hi, drop)
        observed = np.interp(drop, grid, values)
        return default + (observed - default) * (weight * support)

    return measure, sorted(curves)


def _groom_plan(count, style, rng):
    """Allocate actual sheets (including both sides of each binary split)."""
    forks = max(0, min(count // 3, round(.36 * (count - 24))))
    roots = count - 2 * forks
    tied = style in ("high_twins", "low_twins", "ponytail")
    fringe = min(11, 2 * (roots // 10) + 1, max(0, roots - 1))
    sides = min(3, roots // 11)
    rear = roots - fringe - 2 * sides
    nape = min(rear, max(3, round(.37 * rear))) if tied else 0
    parts = []

    def sector(zone, n, lo, hi, layer=2, side=0):
        if n < 1:
            return
        sizes = rng.uniform(.71, 1.30, n)
        if zone == "fringe":
            sizes[n // 2] = 1.72
        edges = np.r_[0., np.cumsum(sizes)] / sizes.sum()
        if zone == "fringe" and n >= 3:
            k = n // 2
            centre = .5 * (edges[k] + edges[k + 1])
            edges = np.interp(edges, [0, centre, 1], [0, .5, 1])
        if zone == "back" and n > 3:
            # An actual boundary must pass through the eventual parting.
            edges = np.interp(edges, [0., edges[n // 2], 1.], [0., .5, 1.])
        edges = lo + (hi - lo) * edges
        for j in range(n):
            parts.append(dict(zone=zone, layer=layer, side=side, index=j, size=n,
                              bounds=[float(edges[j]), float(edges[j + 1])], depth=0))

    edge = .91 if sides else 1.56
    sector("fringe", fringe, -edge, edge)
    for side in (-1, 1):
        sector("temple", sides, *sorted((side * edge, side * 1.56)), side=side)
    if tied:
        sector("nape", nape, -1., 1.)
        tails = rear - nape
        if style == "ponytail":
            sector("tail", tails, 0., 2 * np.pi)
        else:
            sector("tail", tails // 2, 0., 2 * np.pi, side=-1)
            sector("tail", tails - tails // 2, 0., 2 * np.pi, side=1)
    else:
        outer = rear if rear < 13 else round(.52 * rear)
        sector("back", outer, -1., 1.)
        sector("back", rear - outer, -1., 1., layer=1)

    # Split some second-order bunches again instead of multiplying crown roots.
    eligible = [i for i, p in enumerate(parts) if p["zone"] != "nape"]
    ranked = sorted(eligible, key=lambda i: rng.uniform() + (
        .25 if parts[i]["zone"] in ("back", "tail") else 0.))
    double = max(forks - len(ranked), min(forks // 4, len(ranked)))
    for i in range(forks - double):
        parts[ranked[-1 - i]]["depth"] = 2 if i < double else 1
    return parts


def _groom_crown(ctx, part, q, a):
    """Evaluate one angular chart of the crown and its free continuation."""
    zone, layer = part["zone"], part["layer"]
    measure, style = ctx["measure"], ctx["style"]
    fall = np.maximum(q, 0.)
    drop = 1.09 * np.where(q < 0, np.sin(q), q)
    drop *= 1. - (2 - layer) * .055 * _groom_ramp(.17, -.77, q)
    radius = np.cos(np.minimum(q, 0.))
    crown = 1.09 - (2 - layer) * .059
    span = measure("xmax", drop, 1.09 * radius, .68) - measure("xmin", drop, -1.09 * radius, .68)
    scale = _groom_ramp(-1.05, -.51, drop) * _groom_ramp(.93, .04, drop)
    rx = radius * (crown + scale * np.clip(.5 * span / np.maximum(radius, .1) - 1.09, -.04, .19))
    ry = radius * crown
    # One shared meridian drift across the boundaries of adjacent sectors.
    wisp = .083 * np.sin(q * 2.73 + .23) * _groom_ramp(.68, -.15, q)
    if zone in ("fringe", "temple"):
        angle = a + wisp * np.sin(2 * a) + ctx["parting"] * _groom_ramp(.2, -1.32, q)
        x, y = rx * np.sin(angle), -ry * np.cos(angle)
        if zone == "fringe":
            bend = _groom_ramp(-.51, .29, q)
            x += .057 * np.sin(np.pi * a / .91) * bend
            y -= .057 * bend
        else:
            side = part["side"]
            hook = _groom_ramp(.03, .72, q)
            hang = _groom_ramp(.47, 1.45, q)
            # Turn the face locks towards the viewer before the cheek hook.
            cheek = .64 + .51 * (abs(a) - .91)
            x += (side * cheek - x) * hook
            x += side * .117 * hang * np.sin(4.22 * fall + .29 * side)
            y -= .172 * hook + .48 * hang
        return np.stack((x, y, drop * -1.), axis=-1)

    angle = np.pi + (np.pi - 1.56) * a
    angle += wisp * np.sin(2 * angle) + ctx["parting"] * _groom_ramp(.2, -1.32, q)
    x, y = rx * np.sin(angle), -ry * np.cos(angle)
    if zone == "nape":
        gather = _groom_ramp(-.08, 1.02, q)
        x *= 1. - .36 * gather
        y = y * (1. - .37 * gather) + .26 * gather
        return np.stack((x, y, -drop), -1)

    length = ctx["length"]
    u = np.maximum(0., drop / length)
    loose = _groom_ramp(0., min(1.42, length * .62), drop)
    spread = _groom_ramp(.08, .85, u)
    extent, swing, turns = ctx["shape"]
    if ctx["fit_wave"]:
        # The measured outer rails already describe the broad waves. Keep
        # the phase detail, but avoid superimposing a second full excursion.
        swing *= .82
    wind = ctx["phase"] + (2 - layer) * 1.72
    wave = 2 * np.pi * turns * u + wind
    edge = part["index"] in (0, part["size"] - 1) and part["size"] >= 7
    gate = _groom_ramp(.13, .47, u) * _groom_ramp(1.06, .82, u) * loose
    wing = np.sin(12.75 * u + wind + np.sign(a) * 1.57)
    gap = (.043 + .148 * swing) * gate * (1. + .89 * wing)
    phase = wave + (2 - layer) * .72
    # Let an observed opening divide a broad curtain into two banks. Blank
    # evidence never creates a measured gap; each style has its own soft prior.
    opening = _groom_ramp(.26, .76, u)
    flank = {"straight": .0, "layered": .23, "wave": .08, "curl": .14}[style]
    # An ordered angular remap lets one bed sweep past another in projection.
    lane = a + (1. - a * a) * swing * (
        .28 * np.sin(phase + 4.11 * a) + .24 * np.sin(phase * .66 - 4.07 * a)) * loose
    lane += .082 * swing * np.sin(phase * 1.43 - 5.91 * a) * loose
    lane = .72 * lane + .28 * np.sin(lane * np.pi * .5)
    flare = (1. + extent * spread) * (1. - .23 * _groom_ramp(.76, 1.06, u))
    left = np.clip(-measure("xmin", drop, -flare, .91), .49, 6.4)
    right = np.clip(measure("xmax", drop, flare, .91), .49, 6.4)
    half = (left + right) * .5
    guess = flank * opening * half
    gap_right = measure("gap_xmax", drop, guess, .91)
    gap_left = measure("gap_xmin", drop, -guess, .91)
    # The innermost locks usually finish before the outside mass does. Soft
    # saturation avoids forcing the whole bed to turn at one disappearing tip.
    split = .68 * np.tanh(np.maximum(0., gap_right - gap_left) / (1.36 * half))
    bank = split * (.59 if layer == 2 else 1.) * loose
    lane = (1. - bank) * lane + bank * np.sign(a)
    if edge:
        lane += .49 * gap * np.sign(a)
    else:
        lane *= 1. - (.45 if ctx["fit_wave"] else .81) * gap
    sweep = (.08 + .14 * np.sin(wave * .6)) * swing * np.sin(wave) * loose
    envelope = half * (1. + swing * .29 * np.cos(wave + a * 1.84) * loose)
    inset = (2 - layer) * (.055 + .066 * spread)
    imbalance = .5 * (gap_right + gap_left) * (1. - lane * lane)
    free_x = .5 * (right - left) + half * sweep + imbalance - (envelope - inset) * lane
    # Keep a distinct anterior and posterior envelope in the lower lengths.
    back = np.clip(measure("ymax", drop, 1.18 + .65 * extent * spread, .87), .74, 5.8)
    front = np.clip(measure("ymin", drop, .23 + .12 * spread, .62), -.5, back - .34)
    depth = .68 * (back - front)
    if ctx["fit_wave"]:
        # Outside locks occupy part of the vacated posterior volume.
        depth *= 1. - .45 * _groom_ramp(.46, .88, u)
    # Share one depth field at a given world X, so projected crossovers on
    # different beds keep their front-to-back order.
    coord = (free_x - .5 * (right - left)) / half
    if ctx["fit_wave"]:
        # Smooth bounded depth outside the measured contour; extrapolating
        # a parabola here sends the outside edges through the near bed.
        coord = np.tanh(coord) / np.tanh(1.)
    free_y = back - depth * coord ** 2 - (2 - layer) * (.235 + .27 * spread)
    free_y += swing * (.72 * np.cos((wave - wind) * .8 - 2.93 * coord) + .16 * np.sin(phase))
    if edge:
        free_y -= .11 * gate
    # A shoulder surface can be supplied by the recipe instead of squeezing
    # inner sheets into fixed torso coordinates. Transport all layers together.
    if ctx["clearance"]:
        levels, offsets = np.asarray(ctx["clearance"],float).T
        z_world = ctx["skull"][2]-drop*ctx["skull"][5]
        free_y += np.interp(z_world,levels,offsets)/ctx["skull"][4]
    # Compose two transverse shears, not a single wave imposed on every tip.
    # Both are order-preserving in 3D; separate depths get separate inflections.
    air = swing * _groom_ramp(.20, .71, u)
    pulse = (wave - wind) * .88 + ctx["phase"]
    free_y += air * .72 * np.sin(1.72 * free_x + pulse)
    free_x += air * .83 * np.sin(1.85 * free_y - 1.03 * pulse)
    x += (free_x - x) * loose
    y += (free_y - y) * loose
    return np.stack((x, y, -drop), -1)


def _groom_tail(ctx, side):
    """A local bundle frame that turns away from the scalp before descending."""
    high = ctx["style"] == "high_twins"
    z = (.56 if high else -.49) if side else .32
    tie = ctx["tie"] if not side else None
    radial = _groom_unit(np.array(tie if tie is not None else [side * (.81 if high else .70), .47 if high else .73, z], dtype=float))
    skull = ctx["skull"]
    # Start just outside the actual clothed nape, not a fixed guessed sphere.
    shell = [(grid.reshape(-1, 3) - skull[:3]) / skull[3:]
             for _, _, spec, grid, _ in ctx["pieces"] if spec["zone"] == "nape"]
    support = max((float(np.max(bed @ radial)) for bed in shell), default=1.09)
    root = radial * (support + .014)
    t = np.linspace(0., 1., 241)
    length = max(1.24, ctx["length"] + root[2])
    travel = length * t
    rise = (.26 if high or not side else .11) * (1 - np.exp(-travel * 6.))
    drop = (length * t + rise[-1] * t) - root[2] - rise
    release = _groom_ramp(.0, 1.32, travel)
    bend = 1.0 - np.exp(-travel * 2.7)
    width = .012 + .10 * _groom_ramp(0., .54, travel) + .446 * _groom_ramp(.1, 1.86, travel)
    width += .15 * _groom_ramp(.39, .88, t)
    if not side:
        width *= 1.35
    scale = _groom_ramp(1.5, 5.55, length)
    phase = t * (1.38 + 1.52 * scale) * np.pi + ctx["phase"] + .38 * side
    wave = np.sin(phase) * release
    measure = ctx["measure"]
    y = root[1] + (.58 if side else .85) * bend + .25 * wave
    back = measure("ymax", drop, y + width, .78)
    adapt = _groom_ramp(.7, 2.45, travel)
    y += adapt * (np.clip(back - width, .65, 4.3) - y)
    if side:
        edge = "xmax" if side > 0 else "xmin"
        outward = abs(root[0]) + .68 * bend + .55 * _groom_ramp(.2, .73, t)
        radius = measure(edge, drop, side * (outward + width), .81) * side
        outward += adapt * (np.clip(radius - width, .96, 5.6) - outward)
        x = side * (outward + (.16 + .26 * scale) * wave + .19 * scale * np.sin(phase * 1.84) * release)
    else:
        left, right = measure("xmin", drop, -width), measure("xmax", drop, width)
        suggested = .5 * (right - left)
        desired = 1.80 - np.logaddexp(0., (1.80 - suggested) * 4.) / 4.
        width += adapt * (np.maximum(.39, desired) - width) * .83
        x = .35 * wave + .46 * (right + left) * release
        if tie is not None:
            x += root[0] * (1. - .90 * adapt)
            y -= .27 * adapt
            width *= 1. - .13 * adapt
        # Apply after fitting the width: keep the inner wall off the nape.
        floor = 1.18 + width * 1.22 + .08 * np.sin(phase) ** 2
        if tie is not None:
            floor -= .53 * np.clip(np.abs(x), 0., 1.32)
        near = _groom_ramp(.15, .94, travel) * _groom_ramp(3.36, 1.80, travel)
        y += near * np.logaddexp(0., 6 * (floor - y)) / 6.
    path = np.column_stack((x, y, -drop))
    # Carry rings on a falling, untwisted reference arc. Sideways sway is a shear,
    # not a rotation of the whole bundle through its own inside radius.
    carrier = np.column_stack((root[0] + side * .68 * bend,
                               root[1] + (.58 if side else .85) * bend, -drop))
    initial = np.array([0., 1., 0.]) if side else np.array([1., 0., 0.])
    tangent, across, normal = _groom_bishop(carrier, initial)
    # Bound the inner radius where the backbone turns tightly.
    d = np.maximum(np.linalg.norm(np.gradient(carrier, axis=0), axis=1), 1e-8)
    k = np.linalg.norm(np.gradient(tangent, axis=0), axis=1) / d
    width = width / (1. + (k * width / .79) ** 4) ** .25
    width = np.convolve(np.pad(width, 7, "edge"), np.hanning(15) / 7., "valid")
    return t, path, across, normal, width


def _groom_bundle(ctx, part, q, a):
    t, path, across, normal, width = ctx["tails"][part["side"]]
    phase = a + (.9 + part["side"] * .26) * q + .42 * np.sin(q * 6.5)
    size = np.interp(q, t, width) * (1 + .092 * np.sin(3 * a + q * 7.6))
    result = []
    for dim in range(3):
        p = np.interp(q, t, path[:, dim])
        p += size * (np.interp(q, t, across[:, dim]) * np.cos(phase)
                     - np.interp(q, t, normal[:, dim]) * np.sin(phase))
        result.append(p)
    return np.stack(result, -1)


def _groom_stations(ctx, part, rng):
    """Keep major turns editable; use more transverse rows at the tie and crown."""
    zone = part["zone"]
    mid = .5 * sum(part["bounds"])
    start = -np.pi / 2 + .004
    if zone == "tail":
        end = rng.uniform(.78, 1.) if part["index"] else 1.
        # Sample neighbours at common stations so their chords cannot cut
        # across one another inside a turn. Different tips stop at different rows.
        n = int((128 if ctx["tie"] is not None else 79) + 7 * ctx["length"])
        t = np.linspace(0., 1., min(155, n))
        stations = .66 * t + .34 * t * t
        return stations[stations <= end]
    if zone == "fringe":
        centre = abs(mid)
        end = -.027 + .23 * np.exp(-(mid / .24) ** 2) + .38 * (centre / .91) ** 3
        end += rng.uniform(-.062, .061)
    elif zone == "temple":
        rank = part["index"] if part["side"] > 0 else part["size"] - 1 - part["index"]
        end = (.62, 1.09, 2.16)[rank] * rng.uniform(.93, 1.07)
        if rank == part["size"] - 1:
            end = min(ctx["length"] * .73, max(1.73, ctx["length"] * .37))
        if ctx["temple"] is not None:
            end = min(end, float(ctx["temple"]) * (.68+.32*(rank+1)/part["size"]))
    elif zone == "nape":
        end = rng.uniform(.79, 1.00) - .13 * abs(mid)
    else:
        if part["layer"] < 2:
            start = rng.uniform(-1.08, -.68)
        cutoff = .14 if ctx["style"] == "straight" else .27
        reach = 1 - rng.uniform(.0, cutoff) * (.65 + abs(mid) * .55)
        if ctx["style"] == "straight":
            reach -= .14 * abs(mid) ** 1.6
        if ctx["style"] != "straight":
            split_end = any(k.startswith("gap_") for k in ctx["observed"])
            reach -= (.19 if part["layer"] == 2 else .08) * np.exp(-(mid / .36) ** 2) * split_end
            if not split_end: reach = min(1., reach + .11*(1.-abs(mid)))
        if part["index"] in (0, part["size"] - 1) and part["size"] >= 7:
            reach = (.68 if part["layer"] == 2 else .80) + .095 * np.sin(6 * mid + ctx["phase"])
        if part["index"] == 1 and part["layer"] == 1:
            reach = 1.
        if ctx["fit_wave"] and ctx["split_drop"] is not None:
            # Let the centre curtain finish at the observed parting. Do
            # not squeeze every remaining lock through the last tip.
            outside = _groom_ramp(.08, .68, abs(mid))
            inner_end = ctx["split_drop"] + .23 * (reach - .75)
            reach = (1. - outside) * inner_end + outside * (.42 + .58 * reach)
        end = reach * ctx["length"] / 1.09
    if zone == "back":
        step = .036 if ctx["style"] == "curl" else .055
        step = min(step, ctx["length"] / 76.)
        step = (ctx["length"] / 1.09) / np.ceil(ctx["length"] / (1.09 * step))
        return np.arange(np.ceil(start / step), np.floor(end / step + 1e-9) + 1) * step
    return np.linspace(start, end, max(30, int(14 * (end - start)) + 6))


def _groom_surface(ctx, spec, q, columns, release):
    # Sample a sheared transverse chord on the chart; preserve the axial component
    # instead of forcing every row perpendicular to the spine.
    lo, hi = spec["bounds"]
    frac = (q - q[0]) / (q[-1] - q[0])
    phase = spec["phase"]
    taper = _groom_ramp(0., .58, frac) * spec["opening"]
    if not spec["depth"]:
        t = np.clip((frac - spec["taper"]) / (1. - spec["taper"]), 0., 1.)
        taper += (.982 - spec["opening"]) * t ** 1.85
    half = .5 * (hi - lo)
    drift = (.64 * np.sin(phase + frac * 3.56) + .23 * np.sin(phase * .57 + frac * 6.3))
    center = (lo + hi) * .5 + half * taper * drift
    spread = half * (1. - taper) * .995
    station, angle = np.broadcast_arrays(q[:, None], center[:, None] + spread[:, None] * np.array([-1., 0., 1.]))
    chart = _groom_bundle if spec["zone"] == "tail" else _groom_crown
    points = chart(ctx, spec, station, angle)
    skull = ctx["skull"]
    points = points * skull[3:] + skull[:3]
    mid = (points[:, 2] + points[:, 0]) * .5
    chord = (points[:, 2] - points[:, 0]) * .5
    tangent, side, out = _groom_bishop(points[:, 1], chord[0])
    project = lambda v, w: np.sum(v * w, axis=1)
    shear = project(chord, tangent)
    radius = np.linalg.norm(chord - shear[:, None] * tangent, axis=1)
    aligned = np.unwrap(np.arctan2(project(chord, out), project(chord, side)))
    roll = spec["roll"] * np.sin(phase + frac * 3.8) * taper
    twist = aligned + roll
    cross = side * np.cos(twist[:, None]) + out * np.sin(twist[:, None])
    normal = np.cross(tangent, cross)
    axis = tangent * shear[:, None] + cross * radius[:, None]
    sag = project(points[:, 1] - mid, normal)
    # Asymmetric, migrating crest. Height follows the actual half-width.
    ridge = spec["bow"] * radius * (1. + .19 * np.cos(phase - 4.1 * frac))
    if spec["layer"] == 1:
        limit = skull[3] * (.029 + .143 * _groom_ramp(.0, .89, q))
        ridge /= (1. + (ridge / limit) ** 4) ** .25
    across = np.linspace(-1., 1., columns)
    peak = .38 * np.sin(phase - 3.7 * frac)
    camber = (sag[:, None] + ridge[:, None] * (1. + peak[:, None] * across)) * (1. - across ** 2)
    grid = mid[:, None] + across[None, :, None] * axis[:, None] + camber[:, :, None] * normal[:, None]
    if release is not None:
        # The first row is a true cut through the parent. Blend the parent's
        # downstream tangent, shear and moving crest into the newborn ribbon.
        grip = _groom_ramp(0., .39, frac)
        grid = release + grip[:, None, None] * (grid - release)
    at_hem = q[-1] * 1.09 >= ctx["length"] - .20
    if ctx["tip_turn"] and spec["zone"] == "back" and at_hem and not spec["depth"] and len(grid) >= 16:
        # Use the terminal arc parameter, not the image row: after the hook
        # the same height can intersect the lock twice. Translate each entire
        # cross section together and keep the branch release untouched.
        n = min(len(grid) // 2, max(8, round(.18 * ctx["length"] / (q[-1] - q[-2]))))
        tip = grid[-n:]
        t = np.linspace(0., 1., n)
        fall = (q[-1] - q[-n]) * 1.09 * skull[5] * ctx["tip_turn"]
        delta = tip[-1, columns // 2, :2] - tip[-3, columns // 2, :2]
        direction = _groom_unit(delta) if np.linalg.norm(delta) > 1e-8 else np.array([1., 0.])
        tip[:, :, :2] += (.52 * fall * t**2)[:, None, None] * direction
        tip[:, :, 2] += (.48 * fall * t**3)[:, None]
    return grid, twist


def _groom_branch(ctx, rng, spec, q, columns, parent=None, release=None, offset=0):
    spec = dict(spec, phase=float(rng.uniform(-np.pi, np.pi)),
                roll=float(rng.uniform(-.51, .51)), bow=float(rng.uniform(.14, .26)),
                opening=float(rng.uniform(.015, .056) if spec["depth"] else rng.uniform(.10, .21)),
                taper=float(rng.uniform(.28, .53)), start=float(q[0]), end=float(q[-1]),
                parent_column=offset if parent else None)
    if spec["zone"] == "back" and spec["index"] in (0, spec["size"] - 1):
        spec.update(opening=spec["opening"] * .75, taper=spec["taper"] + .07)
    elif spec["zone"] == "nape":
        spec.update(opening=.012, taper=.78)
    elif spec["zone"] in ("fringe", "temple"):
        spec["opening"] *= .43
        spec["taper"] += .23 if parent is None else .07
    elif parent is None:
        spec["taper"] += .12
    grid, twist = _groom_surface(ctx, spec, q, columns, release)
    fork = len(q) - 1
    if spec["depth"]:
        # There must be usable rail lengths on both sides of each opening.
        at = rng.uniform(.39, .56) if spec["depth"] == 2 else rng.uniform(.49, .68)
        fork = max(4, min(round(at * fork), len(q) - (10 if spec["depth"] == 2 else 6)))
        spec["cut"] = float(q[fork])
    name = f"h{len(ctx['pieces']) + 1:04d}"
    ctx["pieces"].append((name, parent, spec, grid[:fork + 1].copy(), twist[:fork + 1]))
    if not spec["depth"]:
        return
    lo, hi = spec["bounds"]
    half = (columns - 1) // 2
    continuing = int(rng.integers(0, 2))
    for n in (0, 1):
        extra = len(q) - fork
        stop = len(q) if n == continuing else len(q) - max(1, round(extra * rng.uniform(.12, .32)))
        branch = dict(spec, bounds=[lo + n * (hi - lo) / 2, lo + (n + 1) * (hi - lo) / 2],
                      depth=spec["depth"] - 1 if n == continuing else 0)
        branch.pop("cut", None)
        inherited = grid[fork:stop, n * half:n * half + half + 1]
        _groom_branch(ctx, rng, branch, q[fork:stop], half + 1, name, inherited, n * half)


def _groom_clear(points, skull, obstacles):
    """Apply one continuous displacement field to all columns, including shared seams."""
    p = (points - skull[:3]) / skull[3:]
    length = np.linalg.norm(p, axis=1, keepdims=True)
    p += _groom_unit(p) * (np.logaddexp(0., 80 * (1.009 - length)) / 80)
    points = p * skull[3:] + skull[:3]
    for obstacle in obstacles:
        o, r = obstacle[:3], obstacle[3:]
        delta = (points - o) / r
        if np.min(np.sum(delta * delta, axis=1)) > 1.44:
            continue
        # A directional support (rather than a nearest-point radial jump) preserves
        # continuity even for strips passing through the centre of a support.
        normal = (o - skull[:3]) / skull[3:]
        normal[2] = max(0., normal[2])
        if np.linalg.norm(normal) < .15:
            normal[1] = 1.
        normal = _groom_unit(normal * r / skull[3:])
        along = delta @ normal
        across2 = np.sum(delta * delta, axis=1) - along ** 2
        # This paraboloid majorizes the visible hemisphere with a small allowance.
        radius = max(1., .31 * min(skull[3:]) / min(r))
        support = 1.071 - .23 * across2 / (radius * radius)
        # Keep a positive fraction of the original spacing instead of snapping
        # different beds onto the same support plane.
        move = np.logaddexp(0., (support + .25 - .78 * along) * 2.8) / 2.8
        move *= _groom_ramp(-3.6, -1.10, along)
        points += move[:, None] * normal * r
    return points


def _groom_wind(points, wind):
    """A height-preserving order map for a cropped, wind-swept silhouette.
    A soft hinge transports successive rest rows past the last visible pixel
    instead of bending the hanging locks back through the image boundary.
    """
    start, turn, fall, sweep = map(float,wind)
    if not np.isfinite(wind).all() or turn <= 0 or not .08 <= fall <= 1.:
        raise ValueError("wind requires start_z, turn_length>0, fall ratio .08..1, sweep ratio")
    d = np.maximum(0., start - points[:,2])
    # Integral of 1-exp(-s/k) is C1 at the stationary join.
    advance = d + turn*np.expm1(-d/turn)
    result = points.copy()
    result[:,2] += (1.-fall)*advance
    result[:,1] += sweep*advance
    # Rotate section depth into the vertical plane as the flow turns. The
    # preceding shear alone would project a wind-swept bed as a thin line.
    beta = np.arctan2(sweep, fall) * _groom_ramp(.08*turn, 1.75*turn, d)
    spread = np.sin(beta) * (points[:,1]-turn)
    result[:,2] += spread
    return result

def _groom_meshes(ctx, obstacles):
    pieces = ctx["pieces"]
    all_points = np.concatenate([grid.reshape(-1, 3) for _, _, _, grid, _ in pieces])
    points = _groom_clear(all_points, ctx["skull"], obstacles)
    meshes, start = [], 0
    for name, parent, spec, grid, twist in pieces:
        rows, cols, _ = grid.shape
        flat = points[start:start + rows * cols]
        start += rows * cols
        if ctx["wind"] and spec["zone"] in ("back", "tail"):
            flat = _groom_wind(flat, ctx["wind"])
        grid = flat.reshape(rows, cols, 3)
        index = np.arange(rows * cols).reshape(rows, cols)
        k = index[:-1, :-1].ravel()
        faces = np.column_stack((k, k + cols, k + cols + 1, k + 1))
        params = dict(spec, style=ctx["style"], seed=ctx["seed"], parting=ctx["parting"],
                      flow_phase=ctx["phase"], shape=ctx["shape"], columns=cols,
                      profile_sides=ctx["observed"], hem_z=ctx["hem_z"])
        meshes.append(dict(id=name, parent=parent, zone=spec["zone"], layer=spec["layer"],
                           vertices=flat.tolist(), faces=faces.tolist(), rails=index.T.tolist(),
                           centers=grid[:, cols // 2].tolist(), twist=twist.tolist(),
                           widths=np.linalg.norm(grid[:, -1] - grid[:, 0], axis=1).tolist(),
                           params=params))
    return meshes


def generate_hair(guides: dict, style: str = "layered", count: int = 80, seed: int = 0,
                  options: dict | None = None) -> list[dict]:
    """Create editable open quad sheets in metres. Widths are full chords, twists radians.

    A child starts on the final parent row at params.parent_column (same order).
    The sheet count includes all branch segments. Angular bounds are radians except
    on the nape/back, where they are signed fractions of the posterior arc.
    Optional tip_turn (0..1) bends only free leaves within .2 head radii of the hem;
    shorter neighbouring leaves do not have room for the same sweep.
    """
    shapes = {"straight": [.49, .042, .83], "layered": [1.09, .174, 1.23],
              "wave": [1.50, .245, 1.59], "curl": [1.83, .293, 2.23],
              "high_twins": [1., .19, 1.42], "low_twins": [.73, .17, 1.25],
              "ponytail": [.94, .21, 1.34]}
    if style not in shapes:
        raise ValueError(f"unknown hair style: {style}")
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("count must be a positive integer")
    options = options or {}
    skull = np.asarray(guides["skull"], dtype=float)
    obstacles = [np.asarray(o, dtype=float) for o in options.get("obstacles", [])]
    for e in (skull, *obstacles):
        if e.shape != (6,) or not np.all(np.isfinite(e)) or np.any(e[3:] <= 0):
            raise ValueError("expected a finite ellipsoid with positive radii")
    hem_z = float(guides["hem_z"])
    if not np.isfinite(hem_z):
        raise ValueError("hem_z must be finite")
    length = max(.72, float((skull[2] - hem_z) / skull[5]))
    extent, swing, turns = shapes[style]
    long = float(_groom_ramp(1.36, 5.14, length))
    shape = [extent * (.52 + .48 * long), swing * (.41 + .59 * long), turns * (.57 + .43 * long)]
    wind = options.get("wind")
    if wind:
        # A bent free length is not single-valued in image rows. Keep the static
        # X envelope; solve image-space Y residuals only after transport.
        guides = dict(guides, profile=[dict(row,y_source="inferred") for row in guides.get("profile",())])
    measure, observed = _groom_envelope(guides, skull, length)
    rng = np.random.default_rng(int(seed) % (2 ** 64))
    tie = options.get("tie_direction")
    if tie is not None and (np.shape(tie)!=(3,) or not np.isfinite(tie).all() or tie[1] <= 0):
        raise ValueError("tie_direction must be a finite backward vector")
    ctx = dict(skull=skull, hem_z=hem_z, style=style, length=length, seed=int(seed), tie=tie,
               clearance=options.get("back_offset", []), wind=wind,
               temple=options.get("temple_end"),
               measure=measure, observed=observed, shape=shape, pieces=[], tails={},
               phase=float(rng.uniform(-1.8, 1.8)), parting=float(rng.uniform(-.08, .08)))
    ctx["fit_wave"] = bool(guides.get("robust_fit") and observed and style == "wave")
    ctx["tip_turn"] = float(options.get("tip_turn", 0.))
    if not 0. <= ctx["tip_turn"] <= 1.:
        raise ValueError("tip_turn must be in [0,1]")
    ctx["split_drop"] = None
    if ctx["fit_wave"] and "gap_xmin" in observed:
        u = np.linspace(.32, .94, 48)
        gap = measure("gap_xmax", length*u, 0.) - measure("gap_xmin", length*u, 0.)
        broad = gap > .85
        starts = np.flatnonzero(broad[:-2] & broad[1:-1] & broad[2:])
        if len(starts):
            ctx["split_drop"] = float(u[starts[0]])
    for spec in _groom_plan(int(count), style, rng):
        if spec["zone"] == "tail" and spec["side"] not in ctx["tails"]:
            ctx["tails"][spec["side"]] = _groom_tail(ctx, spec["side"])
        q = _groom_stations(ctx, spec, rng)
        _groom_branch(ctx, rng, spec, q, 9 if spec["depth"] else 7)
    return _groom_meshes(ctx, obstacles)


# Independent image registration and orthographic surface renderer.
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


def _projection_rgb(image):
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 8 or a.dtype != np.uint8:
        raise ValueError('Expected a nonempty HWC RGB uint8 view (at least 8x8)')
    return a


def _projection_background(rgb):
    # The modal border bin is robust to a foreground touching one edge.
    edge = np.vstack((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])).astype(np.int32)
    ids = (edge // 16) @ [256, 16, 1]
    bg = np.median(edge[ids == np.bincount(ids).argmax()], axis=0).astype(np.int16)
    distance = np.abs(edge - bg).max(axis=1)
    flat = float((distance <= 22).mean()) >= .54
    tolerance = np.clip(np.percentile(distance, 50) * 2 + 20, 24, 48)
    fg = np.abs(rgb.astype(np.int16) - bg).max(axis=2) > tolerance
    return fg, flat


def _projection_components(mask):
    labels, _ = ndi.label(mask, structure=np.ones((3, 3), bool))
    counts = np.bincount(labels.ravel())
    order = np.argsort(counts[1:])[::-1] + 1
    return labels, order, counts


def split_sheet(rgb, boxes=None):
    """Cut a horizontal front / side / back sheet at subject gaps, not equal thirds.

    Optional mutable boxes receives [left, top, right, bottom] in sheet pixels,
    right and bottom exclusive. Ambiguous/touching views need separate crops.
    """
    rgb = _projection_rgb(rgb)
    h, w = rgb.shape[:2]
    fg, flat = _projection_background(rgb)
    labels, order, counts = _projection_components(fg)
    regions = ndi.find_objects(labels)
    candidates = []
    for i in order[:24]:
        y, x = regions[i - 1]
        if (counts[i] >= .08 * counts[order[0]] and y.stop - y.start > h * .34
                and x.stop - x.start < .56 * w):
            candidates.append((x.start, y.start, x.stop, y.stop))
    subjects = sorted(candidates[:3])
    if not flat or len(subjects) != 3 or any(a[2] > b[0] for a, b in zip(subjects, subjects[1:])):
        raise ValueError('No unambiguous three-subject sheet; supply separate crops')
    lefts = [0] + [(a[2] + b[0]) // 2 for a, b in zip(subjects, subjects[1:])] + [w]
    out = {}
    for i, (name, (x0, y0, x1, y1)) in enumerate(zip(('front', 'side', 'back'), subjects)):
        pad = max(2, round((y1 - y0) * .025))
        x0, y0 = max(lefts[i], x0 - pad), max(0, y0 - pad)
        x1, y1 = min(lefts[i + 1], x1 + pad), min(h, y1 + pad)
        out[name] = rgb[y0:y1, x0:x1].copy()
        if boxes is not None:
            boxes[name] = [x0, y0, x1, y1]
    return out


def _projection_polygons(shape, polygons):
    canvas = Image.new('L', shape[::-1])
    pen = ImageDraw.Draw(canvas)
    for polygon in polygons:
        points = np.asarray(polygon, float)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError('An edit polygon requires at least three finite XY points')
        pen.polygon([tuple(p) for p in points.tolist()], fill=1)
    return np.asarray(canvas, bool)


def _projection_anchor(rgb, name, settings):
    """Propose an interior colour sample and head-sized registration window."""
    h, w = rgb.shape[:2]
    fg, flat = _projection_background(rgb)
    labels, order, _ = _projection_components(fg)
    subject = (labels == order[0]) if order.size else np.zeros((h, w), bool)
    y, x = np.nonzero(subject)
    floor = int(y.max()) if y.size else h - 1
    crown = int(y.min()) if y.size else 0
    span = floor - crown + 1
    full = (flat and name != 'top' and floor < h - 1 and y.size and span > np.ptp(x) * 1.28
            and subject[floor - int(span * .1):].sum(axis=1).max() < span * .38)
    frame = settings.get('framing', 'body' if full else 'portrait') if name != 'top' else 'top'
    if frame not in ('body', 'portrait', 'top') or ((name == 'top') != (frame == 'top')):
        raise ValueError('Unknown framing, expected body or portrait')
    if flat and y.size:
        # Inscribed disc excludes thin tips at the silhouette. The filled mask
        # is only for the anchor: all colour tests still see openings/skin.
        size = span * .09 if frame == 'body' else min(np.ptp(x) + 1, span) * .40
        size = max(2., float(size))
        crop = ndi.binary_fill_holes(subject)[:int(crown + 2.65 * size)]
        edt = ndi.distance_transform_edt(np.pad(crop, 1))[1:-1, 1:-1]
        priority = np.exp(-((np.arange(len(crop)) - crown) / size - 1.46) ** 2)
        yc, xc = np.unravel_index(np.argmax(edt * priority[:, None]), edt.shape)
        radius = float(np.clip(edt[yc, xc], .58 * size, 1.22 * size))
        sx, sy = xc, yc - (.12 if name == 'top' else .52) * radius
        support = fg
    else:
        # On a complex background prefer a local area of chromatic contrast
        # over a global foreground bounding box. Calibration remains tentative.
        yy, xx = np.ogrid[:h, :w]
        contrast = rgb.max(axis=2) - rgb.min(axis=2)
        salience = ndi.gaussian_filter(contrast.astype('f'), .03 * min(h, w))
        focus = .5 if name == 'top' else .32
        weight = np.exp(-((xx / w - .5) / .33) ** 2 - ((yy / h - focus) / .35) ** 2)
        sy, sx = np.unravel_index(np.argmax(weight * (salience + 1)), fg.shape)
        radius = min(h, w) * .21
        xc, yc = sx, sy + radius * .5
        support = np.zeros_like(fg) if flat else np.ones_like(fg)
    default_sample = [[sx, np.clip(sy, 0, h-1)]]
    points = np.rint(np.asarray(settings.get('seed_points', default_sample), float))
    if (points.ndim != 2 or not len(points) or points.shape[1] != 2 or not np.isfinite(points).all()
            or np.any(points < 0) or np.any(points >= [w, h])):
        raise ValueError('seed_points must be [column,row] pairs inside the image')
    points = points.astype(int)
    if not flat and 'seed_points' in settings:
        xc, yc = points[0][0], points[0][1] + radius * .5
    return support, flat, frame, floor, float(xc), float(yc), radius, points


def _projection_chroma(rgb):
    # Opponent coordinates: a hue angle plus radial chroma, no fixed swatches.
    r, g, b = np.moveaxis(np.asarray(rgb, dtype=np.float32), -1, 0)
    u, v = r - .5 * (g + b), .8660254 * (g - b)
    return np.arctan2(v, u), np.hypot(u, v), np.maximum(np.maximum(r, g), b)


def _projection_palette(rgb, support, points, size, settings):
    swatches = settings.get('hair_rgb')
    if swatches is not None:
        swatches = np.atleast_2d(np.asarray(swatches, float))
        if swatches.shape[1:] != (3,) or not (np.isfinite(swatches) & (swatches >= 0) & (swatches <= 255)).all():
            raise ValueError('hair_rgb must be one RGB triple or a list of triples')
        return swatches
    samples = []
    d = max(1, int(size * (.04 if 'seed_points' in settings else .20)))
    for x, y in points:
        window = np.s_[max(0, y - d):y + d + 1, max(0, x - d):x + d + 1]
        patch = rgb[window][support[window]]
        samples.append(np.median(patch, axis=0) if len(patch) else rgb[y, x])
    return np.asarray(samples)


def _projection_colors(rgb, palette, settings):
    hue, chroma, value = _projection_chroma(rgb)
    strict = np.zeros(hue.shape, bool)
    loose = strict.copy()
    drift = np.radians(float(settings.get('hue_tolerance_deg', 66)))
    for ref_h, ref_c, ref_v in zip(*_projection_chroma(palette)):
        if ref_c < 15:
            # An achromatic sample has no useful hue. Its luminance range
            # is editable and the confidence will be reduced.
            delta = np.abs(value - ref_v)
            width = float(settings.get('value_tolerance', 56))
            strict |= (chroma < 24) & (delta < width * .64)
            loose |= (chroma < 38) & (delta < width)
        else:
            angle = np.abs((hue - ref_h + np.pi) % (2 * np.pi) - np.pi)
            sat = chroma / np.maximum(value, 1.)
            saturation = ref_c / max(ref_v, 1.)
            strict |= ((angle < drift * .56) & (value >= ref_v * .66)
                       & (sat > .56 * saturation) & (chroma > ref_c * .5))
            loose |= ((angle < drift) & (value >= ref_v * (.40 if saturation > .6 else .56))
                      & (sat > .58 * saturation) & (chroma > .38 * ref_c))
    return strict, loose

def _projection_spans(row):
    return np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)


def _projection_prune(mask, cx, yc, r, cropped_stem):
    # Inspect thin bridges on a temporary eroded copy. Remove just the
    # suspect islands, preserving thin wisps elsewhere in the original.
    k = max(3, round(r * .046) | 1)
    cores, order, counts = _projection_components(ndi.minimum_filter(mask, k))
    boxes = ndi.find_objects(cores)
    reject = np.zeros(len(counts), bool)
    end = int(np.flatnonzero(mask.any(1))[-1]) if mask.any() else 0
    for i in order:
        y, x = boxes[i - 1]
        if y.start <= yc + r or counts[i] < .005 * r * r:
            continue
        dx = abs(.5 * (x.start + x.stop) - cx) / r
        horizontal = x.stop - x.start > 1.2 * (y.stop - y.start)
        if dx < .49 or (dx < 1.02 and horizontal):
            reject[i] = True
        if cropped_stem and y.start > end - 1.8 * r and y.stop > end - .10 * r:
            reject[i] |= counts[i] > .28 * r * r
    if reject.any():
        mask &= ~ndi.maximum_filter(reject[cores], k + 4)
        labels, _, sizes = _projection_components(mask)
        mask &= sizes[labels] > .005 * r * r
        if cropped_stem:
            for i, (y, x) in enumerate(ndi.find_objects(labels), 1):
                if y.start > end - .5 * r and y.stop >= end and sizes[i] < .15*r*r:
                    patch = np.s_[y, x]
                    mask[patch] &= labels[patch] != i
    return mask


def _projection_reconnect(rgb, labels, good, sizes, strong, cx, yc, r):
    """Rejoin locks separated from the crown by ink or a narrow accessory.

    Use original colour components, never dilate the output mask. Test only
    neighbours of the initial seeds: a sleeve cannot chain into a skirt.
    """
    mask = good[labels]
    if not mask.any():
        return mask
    near = ndi.maximum_filter(mask, max(3, round(.24 * r) | 1))
    contact = np.bincount(labels[near], minlength=len(sizes))
    boxes = ndi.find_objects(labels)
    value = rgb.max(axis=2)
    sample = value[mask & strong]
    if not len(sample):
        return mask
    floor = np.percentile(sample, 15)
    selected = good.copy()
    for i in np.flatnonzero((contact > .012*r*r) & (sizes > .06*r*r) & ~good):
        if i == 0:
            continue
        y, x = boxes[i - 1]
        # Detached central plaques below the jaw are usually clothing.
        if y.start > yc + r and (x.start < cx < x.stop or x.stop-x.start > 1.65*(y.stop-y.start)):
            continue
        local = labels[y, x] == i
        if np.median(value[y, x][local]) >= floor and (local & strong[y, x]).sum() >= .16*sizes[i]:
            selected[i] = True
    # Long locks may emerge again on the far side of an arm. A wider
    # search is safe only with substantial vertical overlap, a matching
    # tone and a clear continuation outside the torso, not below the hem.
    connected = selected[labels]
    bottom = np.flatnonzero(connected.any(1))[-1]
    bridge = ndi.maximum_filter(connected, max(3, round(1.25*r) | 1))
    overlap = np.bincount(labels[bridge], minlength=len(sizes))
    for i in np.flatnonzero((overlap > .25*sizes) & (sizes > .10*r*r) & ~selected):
        if i == 0:
            continue
        y, x = boxes[i - 1]
        if y.start >= bottom - .45*r or y.stop <= bottom or x.start < cx < x.stop:
            continue
        local = labels[y, x] == i
        if (local & strong[y, x]).sum() >= .65*sizes[i] and np.median(value[y, x][local]) >= floor:
            selected[i] = True
    return selected[labels]


def _projection_measure(rgb, name, cfg):
    h, w = rgb.shape[:2]
    support, flat, frame, floor, cx, yc, r, points = _projection_anchor(rgb, name, cfg)
    palette = _projection_palette(rgb, support, points, r, cfg)
    tone_cfg = cfg if flat else {'hue_tolerance_deg': 32, **cfg}
    strong, loose = _projection_colors(rgb, palette, tone_cfg)
    yy, xx = np.ogrid[:h, :w]
    issues = []
    if not flat:
        issues.append('complex_background')
        # Re-estimate the portrait scale from the observed upper colour mass.
        # For a tight crop the centre of the skull can be outside the picture.
        narrow = np.abs(xx - cx) < r * .48
        rows = np.flatnonzero((strong & narrow).sum(1) > .36 * r)
        if len(rows):
            top = int(rows[0])
            upper = strong[top:min(h, top + int(r * .8))]
            cols = np.flatnonzero(upper.mean(0) > .34)
            cols = cols[np.abs(cols - cx) < (3. if top == 0 else 1.3) * r]
            if len(cols) > 1:
                cx = float(np.median(cols))
                r = float(np.clip(np.ptp(cols) * .51, .50 * r, .6 * min(h, w)))
                yc = top + r * (.58 if top == 0 else 1.)
        if np.ptp(rgb.astype('f'), axis=(0, 1)).max() < 4:
            support[:] = False
    if np.all(_projection_chroma(palette)[1] < 15):
        issues.append('achromatic_seed')
    cx = float(cfg.get('cx', cx))
    r = float(cfg.get('head_radius_px', r))
    if not np.isfinite([cx, r]).all() or r <= 0:
        raise ValueError('Require finite axis and positive head_radius_px')
    # Trace actual 8-connected regions into the colour gradient; an isolated
    # match on a garment does not qualify as hair. Include/exclude paint is
    # evaluated before connectivity and again after the geometric trims.
    remove = _projection_polygons((h, w), cfg.get('exclude', ()))
    add = _projection_polygons((h, w), cfg.get('include', ()))
    allowed = loose & support & ~remove
    labels, order, sizes = _projection_components(allowed)
    core = ((xx - cx) / r) ** 2 + ((yy - yc + .26 * r) / r) ** 2 < 1.01
    if frame == 'portrait' and name == 'front':
        core |= (np.abs(xx - cx) > r * .51) & (np.abs(xx - cx) < 1.1 * r) & (yy < yc + r * 1.13)
    votes = np.bincount(labels[core & strong], minlength=len(sizes))
    good = (votes > .014 * r * r) & (sizes > .04 * r * r)
    if 'seed_points' in cfg:
        good[:] = False
        for x, y in points:
            good[labels[y, x]] = True
    elif order.size and not good[1:].any() and votes[1:].sum():
        good[1 + votes[1:].argmax()] = True
    good[0] = False
    mask = good[labels]
    if frame == "body" and cfg.get("reconnect", False) and "seed_points" not in cfg:
        mask = _projection_reconnect(rgb, labels, good, sizes, strong, cx, yc, r)
    if name != 'top':
        band = np.abs(xx - cx) <= .46 * r
        candidates = np.flatnonzero((mask & band).sum(axis=1) > .42 * r)
        crown = float(candidates[0]) if len(candidates) else yc - r
        if crown <= 1:
            issues.append('crown_clipped')
            crown = -.42 * r
        crown = float(cfg.get('crown_y', crown))
        if not np.isfinite(crown):
            raise ValueError('crown_y must be finite')
        # Taper the upper scalp support. Separate thin projections rising
        # above the coherent crown are not used to set the stature or skull.
        if cfg.get('trim_crown', True):
            t = (yy - crown) / r
            cap = (t >= 0) & ((t > .43) | ((xx - cx) ** 2 / r ** 2 < 2.35 * t - t ** 2 + .03))
            mask &= cap
        if frame == 'body' and cfg.get('trim_extensions', True) and mask.any():
            # A broad fan sometimes narrows to a separate, nearly constant-
            # width appendage. Flag a sustained collapse instead of making
            # this potentially unrelated extension the length constraint.
            proxy = ndi.maximum_filter1d(ndi.minimum_filter1d(mask, 3, axis=1), 3, axis=1)
            spread = np.where(proxy.any(1), w - proxy.argmax(1) - proxy[:, ::-1].argmax(1), 0)
            spread = ndi.median_filter(spread, size=max(3, int(r * .12) | 1))
            ends = np.flatnonzero(spread > .39 * spread.max())
            rows = np.flatnonzero(mask.any(axis=1))
            if len(ends) and spread.max() > 3.2 * r and rows[-1] - ends[-1] > .95 * r:
                mask[int(ends[-1] + .10 * r):] = False
                issues.append('narrow_extension_trimmed')
        if frame == 'body' and cfg.get('prune_bridges', True):
            mask = _projection_prune(mask, cx, yc, r, 'narrow_extension_trimmed' in issues)
        if 'hem_row' in cfg:
            mask &= yy <= float(cfg['hem_row'])
    else:
        crown = None
    mask = (mask | add) & ~remove
    y, x = np.nonzero(mask)
    if not len(y) or len(y) < .018 * r * r:
        issues.append('no_support')
    clipped = bool(len(y) and (y.max() >= h - 2 or ((x < 2) | (x >= w - 2)).sum() > .16 * r))
    if clipped:
        issues.append('extent_clipped')
    if not flat:
        confidence = .49
    else:
        confidence = .85 if frame == 'body' else .68
    confidence -= .12 * ('achromatic_seed' in issues) + .06 * ('narrow_extension_trimmed' in issues)
    confidence -= .06 * clipped + .07 * ('crown_clipped' in issues)
    confidence = float(cfg.get('confidence', confidence))
    if not np.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError('confidence must be between 0 and 1')
    if 'no_support' in issues:
        confidence = 0.
    metadata = dict(width=w, height=h, framing=frame, cx=cx, head_radius_px=r,
                    crown_y=crown, floor_y=floor if frame == 'body' else None,
                    top_center_y=yc if name == 'top' else None, confidence=round(confidence, 3),
                    warnings=issues, seed_points=points.tolist(), seed_rgb=palette.tolist(),
                    bbox_px=[int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)] if len(x) else None)
    return metadata, mask
def _projection_evidence(rgb, mask, view):
    """Keep editable visible intervals, colour samples and local axial flow.

    Each run stores [row, left, exclusive_right, ...]. Flow is the minor axis
    of the image structure tensor. It is *unsigned*, not a 3D root direction.
    """
    rows = np.flatnonzero(mask.any(1))
    view['mask_runs'] = [[int(y), *_projection_spans(mask[y]).ravel().tolist()] for y in rows]
    view['colors_rgb'] = []
    view['flow_px'] = []
    if not len(rows):
        return
    k = max(4, round(view['head_radius_px'] * .29))
    x0, y0, x1, y1 = view['bbox_px']
    for band in np.array_split(rows, min(5, len(rows))):
        pixels = rgb[band][mask[band]]
        view['colors_rgb'].append(dict(row=int(np.median(band)), rgb=np.median(pixels, axis=0).tolist()))
    lum = rgb.mean(axis=2, dtype=np.float32)
    gy, gx = np.gradient(ndi.gaussian_filter(lum, .9))
    valid = ndi.binary_erosion(mask)
    for y in range(y0, y1, k):
        for x in range(x0, x1, k):
            cell = np.s_[y:y+k, x:x+k]
            live = valid[cell]
            if live.sum() < max(5, .10 * k * k):
                continue
            u, v = gx[cell][live], gy[cell][live]
            a, b, c = float(u @ u), float(u @ v), float(v @ v)
            coherence = np.hypot(a-c, 2*b) / max(a+c, 1e-10)
            if coherence < .15 or a + c < live.sum():
                continue
            theta = .5 * np.arctan2(-2*b, a-c)
            iy, ix = np.nonzero(live)
            center = int(np.argmin((ix - ix.mean())**2 + (iy - iy.mean())**2))
            view['flow_px'].append(dict(x=x+int(ix[center]), y=y+int(iy[center]),
                                        dx=round(float(np.sin(theta)), 4), dy=round(float(np.cos(theta)), 4),
                                        coherence=round(float(coherence), 3)))


def _projection_profile(views, skull, samples, minimum, robust=False):
    # Merge only rows observed in a common metric coordinate system. Hidden
    # axes remain explicit priors so the generator can ignore or soften them.
    axes = {}
    for name, v in views.items():
        if name == 'top' or v['confidence'] < minimum or not v['mask_runs']:
            continue
        intervals = []
        for y, *run in v['mask_runs']:
            spans = np.array(run).reshape(-1, 2)
            spans = spans[(spans[:, 1] - spans[:, 0]) >= max(1, round(.018 * v['head_radius_px']))]
            if len(spans):
                limits = (spans[[0, -1], [0, 1]] - v['cx']) * v['mirror'] / v['scale']
                # A bounded central opening in the back view constrains a split;
                # it does not prove a 3D branch or extend through an occlusion.
                gap_left = gap_right = 0.
                if name == 'back' and len(spans) > 1:
                    left, right = spans[:-1, 1], spans[1:, 0]
                    crosses = (left < v['cx']) & (right > v['cx'])
                    if crosses.any():
                        j = int(crosses.argmax())
                        if right[j] - left[j] > .18 * v['head_radius_px']:
                            gap = (np.array([left[j], right[j]]) - v['cx']) * v['mirror'] / v['scale']
                            gap_left, gap_right = min(gap), max(gap)
                intervals.append([(v['cy']-y) / v['scale'], min(limits), max(limits), gap_left, gap_right])
        if intervals:
            axes[name] = np.array(intervals)
    if not axes:
        return []
    low = min(a[-1, 0] for a in axes.values())
    high = max(a[0, 0] for a in axes.values())
    steps = np.linspace(low, high, samples) if high > low else [low]
    radius = (high - low) * .5 / max(1, samples - 1)
    rows = []
    for level in steps:
        row = dict(z=round(float(level), 6))
        for axis, names, mid, size in [('x', ('back', 'front'), skull[0], skull[3]),
                                      ('y', ('side',), skull[1], skull[4])]:
            score, source = 0., 'inferred'
            left, right = mid - size, mid + size
            candidates = []
            for name in names:
                if name not in axes:
                    continue
                a, v = axes[name], views[name]
                hits = a[np.abs(a[:, 0] - level) <= max(.55/v['scale'], radius + 1e-8)]
                if not len(hits):
                    continue
                extent = np.median(hits[:, 1:3], axis=0)
                support = min(1., len(hits) / max(1., 2. * radius * v['scale']))
                quality = v['confidence'] * (.5 + .5 * support)
                candidates.append((extent, quality, name))
                if quality > score:
                    left, right = extent
                    score, source = quality, name
            if robust and axis == "x" and candidates:
                left, right = mid - size, mid + size
                # Front and rear often hide opposite sides. Fit each edge
                # independently, never make the two edges follow one tip.
                for dim, sign in enumerate((-1., 1.)):
                    valid = [(sign*(edge[dim]-mid), weight, name) for edge, weight, name in candidates
                             if sign*(edge[dim]-mid) > 0.]
                    if not valid:
                        row[axis + ("min" if dim == 0 else "max") + "_source"] = "inferred"
                        continue
                    radii, weights, names_used = zip(*valid)
                    # A shorter edge is a possible occlusion, not evidence
                    # that the opposite silhouette ends there as well.
                    weights = np.asarray(weights) * (np.asarray(radii) / max(radii)) ** 2
                    fitted = mid + sign * (weights @ radii) / weights.sum()
                    if dim == 0:
                        left = fitted
                    else:
                        right = fitted
                    row[axis + ("min" if dim == 0 else "max") + "_source"] = "+".join(names_used)
            row[axis+'min'], row[axis+'max'] = round(float(left), 6), round(float(right), 6)
            row[axis+'_source'], row[axis+'_confidence'] = source, round(float(score), 3)
        if 'back' in axes:
            a, v = axes['back'], views['back']
            local = a[np.abs(a[:, 0] - level) <= max(.55/v['scale'], radius + 1e-8)]
            gaps = local[local[:, 3] < 0, 3:5]
            if len(gaps) and len(gaps) >= .60 * len(local):
                gap_lo, gap_hi = np.median(gaps, axis=0)
                quality = v['confidence'] * len(gaps) / max(len(local), 2*radius*v['scale'])
                row.update(gap_xmin=round(float(gap_lo), 6), gap_xmax=round(float(gap_hi), 6),
                           gap_source='back', gap_confidence=round(float(quality), 3))
        if row['x_confidence'] or row['y_confidence']:
            rows.append(row)
    return rows


def fit_hair_views(images, height, options):
    """Fit RGB view evidence in metres. height spans ground to the coherent crown.

    Input keys may be any subset of front/side/back/top. In options['views'][name]
    edit framing ('body' or 'portrait'), head_radius_px, crown_y, hem_row, scale,
    cx, cy, mirror, confidence, hair_rgb, seed_points, include/exclude polygons,
    hue_tolerance_deg, value_tolerance, trim_crown, trim_extensions, prune_bridges,
    reconnect. Set options["robust_fit"]=False for legacy fitting. Recipes
    without this guide flag replay through their original geometry path.
    Pixel origin is upper left. 'side' faces left; use mirror=-1 for facing right.
    For 'top', cy is the Y=0 row, not a stature measurement. The skull is always
    a proportional estimate unless explicitly supplied; hair can hide its surface.
    """
    height = float(height)
    if not np.isfinite(height) or height <= 0:
        raise ValueError('height must be positive metres')
    if set(images) - {'front', 'side', 'back', 'top'}:
        raise ValueError('Only front, side, back, top are supported')
    options = options or {}
    cameras = options.get('views', {})
    robust = bool(options.get("robust_fit", True))
    views, radii = {}, []
    minimum = float(options.get('min_confidence', .30))
    if not 0 < minimum <= 1:
        raise ValueError('min_confidence must be in (0,1]')
    for name, image in images.items():
        cfg = cameras.get(name, {})
        rgb = _projection_rgb(image)
        v, mask = _projection_measure(rgb, name, {"reconnect": robust, **cfg})
        views[name] = v
        _projection_evidence(rgb, mask, v)
        if v['framing'] == 'body' and v['confidence'] >= minimum:
            px = v['floor_y'] - v['crown_y']
            if px > 0:
                radii.append(v['head_radius_px'] * height / px)
    nominal = float(options.get('head_ratio', 1./6.5)) * height * .54
    if not np.isfinite(nominal) or nominal <= 0:
        raise ValueError('head_ratio must be positive')
    outer = float(np.clip(np.median(radii), .7 * nominal, 1.35 * nominal)) if radii else nominal
    default = [0., 0., height - outer, .79 * outer, .88 * outer, outer / 1.08]
    skull = np.asarray(options.get('skull', default), float)
    if skull.shape != (6,) or not np.isfinite(skull).all() or min(skull[3:]) <= 0:
        raise ValueError('skull must contain center XYZ and positive radii XYZ in metres')
    skull = skull.tolist()
    apex = skull[2] + 1.08 * skull[5]
    hems = []
    for name, v in views.items():
        cfg = cameras.get(name, {})
        mirror = float(cfg.get('mirror', -1 if name == 'back' else 1))
        if v['framing'] == 'body':
            scale = (v['floor_y'] - v['crown_y']) / height
            origin = 'stature'
        else:
            scale = v['head_radius_px'] / (skull[5] * 1.08)
            origin = 'head_prior'
        scale = float(cfg.get('scale', scale))
        if not np.isfinite(scale) or scale <= 0 or mirror not in (-1, 1):
            raise ValueError('scale must be positive pixels/metre; mirror must be +1 or -1')
        horizontal = 1 if name == 'side' else 0
        cx = float(cfg.get('cx', v['cx'] - skull[horizontal] * mirror * scale))
        if name == 'top':
            cy = v['top_center_y'] + skull[1] * scale
        else:
            cy = v['crown_y'] + apex * scale
        cy = float(cfg.get('cy', cy))
        if not np.isfinite([cx, cy]).all():
            raise ValueError('camera origin must be finite')
        v.update(scale=scale, mirror=int(mirror), cx=cx, cy=cy,
                 scale_source='manual' if 'scale' in cfg else origin,
                 vertical_axis='Y' if name == 'top' else 'Z')
        if v['confidence'] < minimum or name == 'top' or not v['mask_runs']:
            continue
        if 'extent_clipped' not in v['warnings'] or 'hem_row' in cfg:
            hems.append(((cy - v['mask_runs'][-1][0]) / scale, name))
    hem, source = min(hems) if hems else (height * .51, 'inferred')
    if 'hem_z' in options:
        hem, source = float(options['hem_z']), 'manual'
    if not np.isfinite(hem):
        raise ValueError('hem_z must be finite')
    count = int(options.get('profile_samples', 56))
    if not 2 <= count <= 1024:
        raise ValueError('profile_samples must be 2..1024')
    return dict(height=height, skull=skull, skull_source='manual' if 'skull' in options else 'estimated',
                hem_z=float(hem), hem_source=source, views=views,
                profile=_projection_profile(views, skull, count, minimum, robust),
                robust_fit=robust, min_confidence=minimum)
def _projection_geometry(meshes):
    """Triangulate actual sheets and accumulate area-weighted vertex normals."""
    vertices, triangles, owners = [], [], []
    offset = 0
    for index, mesh in enumerate(meshes):
        v = np.asarray(mesh['vertices'], float)
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise ValueError('Expected finite XYZ mesh vertices')
        tri = []
        for face in mesh['faces']:
            if len(face) not in (3, 4) or min(face) < 0 or max(face) >= len(v):
                raise ValueError('Expected valid zero-based triangles/quads')
            tri.append((face[0], face[1], face[2]))
            if len(face) == 4:
                tri.append((face[0], face[2], face[3]))
        vertices.append(v)
        triangles.append(np.asarray(tri, dtype=np.intp).reshape(-1, 3) + offset)
        owners.extend([index] * len(tri))
        offset += len(v)
    if not owners:
        raise ValueError('At least one mesh face is required for projection')
    v = np.concatenate(vertices)
    f = np.concatenate(triangles)
    a, b, c = v[f].transpose(1, 0, 2)
    face_normals = np.cross(b-a, c-a)
    normals = np.zeros_like(v)
    for ids in f.T:
        np.add.at(normals, ids, face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-14)
    return v, f, normals, np.asarray(owners, np.int32)


def _projection_basis(name, mirror):
    horizontal = np.eye(3)[1 if name == 'side' else 0] * mirror
    vertical = np.eye(3)[1 if name == 'top' else 2]
    # Rows: right, up, toward viewer. The largest depth is the closest surface.
    return np.array([horizontal, vertical, np.cross(horizontal, vertical)])


def _projection_blockers(z, basis, camera, blockers):
    """Analytic ellipsoid depth, never pasted-in 2D masks."""
    yy, xx = np.ogrid[:z.shape[0], :z.shape[1]]
    u = (xx - camera['cx']) / camera['scale']
    v = (camera['cy'] - yy) / camera['scale']
    for item in blockers:
        ellipsoid = np.asarray(item, float)
        if ellipsoid.shape != (6,) or not np.isfinite(ellipsoid).all() or min(ellipsoid[3:]) <= 0:
            raise ValueError('Invalid occluding ellipsoid')
        x, y, d = basis @ ellipsoid[:3]
        a, b, c = np.abs(basis) @ ellipsoid[3:]
        height = 1 - ((u-x)/a)**2 - ((v-y)/b)**2
        hit = height >= 0
        z[hit] = np.maximum(z[hit], d + c * np.sqrt(height[hit]))


def _projection_raster(geometry, basis, camera, blockers):
    """Orthographic triangle z-buffer with bounded-memory pixel batches."""
    verts, faces, normals, owners = geometry
    h, w = camera['height'], camera['width']
    scale = camera['scale']
    zbuf = np.full((h, w), -np.inf)
    idbuf = np.full((h, w), -1, np.int32)
    clay = np.full((h, w), 165, np.float32)
    _projection_blockers(zbuf, basis, camera, blockers)
    xyz = verts @ basis.T
    xyz[:, 0] = camera['cx'] + xyz[:, 0] * scale
    xyz[:, 1] = camera['cy'] - xyz[:, 1] * scale
    # Shade both sides of an open sheet. Interpolate lighting with the same
    # barycentric coordinates as depth, not with the centreline of a lock.
    n = normals @ basis.T
    n[n[:, 2] < 0] *= -1
    diffuse = np.maximum(n @ [-.48, .65, .58], 0)
    highlight = np.maximum(n @ [-.27, .36, .89], 0) ** 14
    lighting = 81 + 50*n[:, 2] + 90*diffuse + 29*highlight
    pts = xyz[faces]
    low = np.maximum(0, np.ceil(pts[:, :, :2].min(1))).astype(np.int64)
    high = np.minimum([w-1, h-1], np.floor(pts[:, :, :2].max(1))).astype(np.int64)
    size = high - low + 1
    a = pts[:, 0]
    e = pts[:, 1] - a
    f = pts[:, 2] - a
    det = e[:, 0]*f[:, 1] - f[:, 0]*e[:, 1]
    keep = np.flatnonzero((size > 0).all(1) & (np.abs(det) > 1.e-9))
    if not len(keep):
        return idbuf, clay, zbuf, idbuf
    ends = np.cumsum(size[keep, 0] * size[keep, 1])
    starts = np.r_[0, ends[:-1]]
    zflat, ids, levels = zbuf.ravel(), idbuf.ravel(), clay.ravel()
    batch = 180000
    for start in range(0, int(ends[-1]), batch):
        offsets = np.arange(start, min(start+batch, int(ends[-1])))
        j = np.searchsorted(ends, offsets, side='right')
        offsets -= starts[j]
        i = keep[j]
        x = low[i, 0] + offsets % size[i, 0]
        y = low[i, 1] + offsets // size[i, 0]
        dx, dy = x - a[i, 0], y - a[i, 1]
        b = (dx * f[i, 1] - dy * f[i, 0]) / det[i]
        c = (dy * e[i, 0] - dx * e[i, 1]) / det[i]
        inside = (b >= -1e-8) & (c >= -1e-8) & (b+c <= 1+1e-8)
        pix = (y*w + x)[inside]
        i, b, c = i[inside], b[inside], c[inside]
        depth = a[i, 2] + b*e[i, 2] + c*f[i, 2]
        np.maximum.at(zflat, pix, depth)
        winner = zflat[pix] == depth
        pix, i, b, c = pix[winner], i[winner], b[winner], c[winner]
        ids[pix] = i
        l0, l1, l2 = lighting[faces[i]].T
        levels[pix] = l0 + b*(l1-l0) + c*(l2-l0)
    visible = idbuf >= 0
    # A short depth neighbourhood darkens recessed junctions, not contour ink.
    radius = min(18, max(2, round(scale * .007)))
    nearby = ndi.maximum_filter(zbuf, size=2*radius+1)
    delta = (nearby[visible] - zbuf[visible]) * scale / radius
    clay[visible] *= 1 - .22*np.clip(.5*delta, 0., 1.)
    owner = np.where(visible, owners[idbuf], -1)
    return owner, clay, zbuf, idbuf


def _projection_visible_edges(owner, depth, scale, triangle, faces):
    # Only visible patch boundaries, silhouettes and self-occlusion steps.
    # Internal diagonals of the triangulation never generate red strokes.
    visible = owner >= 0
    step = np.zeros_like(owner, bool)
    for axis in (0, 1):
        for direction in (-1, 1):
            other = np.roll(owner, direction, axis)
            z = np.roll(depth, direction, axis)
            line = (other < 0) | ((other != owner) & (depth >= z))
            # Suppress steep but continuous surface slopes. A depth jump
            # within one sheet must cross nonadjacent triangles to count.
            jump = visible & (other == owner) & (depth > z + 6./scale)
            if jump.any():
                a = faces[triangle[jump]]
                b = faces[np.roll(triangle, direction, axis)[jump]]
                line[jump] = ~(a[:, :, None] == b[:, None, :]).any(axis=(1, 2))
            rim = 0 if direction == 1 else -1
            if axis:
                line[:, rim] = False
            else:
                line[rim, :] = False
            step |= visible & line
    return step


def _projection_metrics(predicted, reference, scale):
    result = dict(iou=None, precision=None, recall=None, edge_mae_px=None, edge_p95_px=None, edge_mae_mm=None)
    if reference is None or not reference.any():
        return result
    intersection = int((predicted & reference).sum())
    result.update(iou=round(intersection / int((predicted | reference).sum()), 5),
                  precision=round(intersection / max(1, int(predicted.sum())), 5),
                  recall=round(intersection / int(reference.sum()), 5))
    # Bidirectional contour error. The crop boundary is not a true hair edge.
    a, b = [m & ~ndi.binary_erosion(m, border_value=1) for m in (predicted, reference)]
    if a.any() and b.any():
        ab = ndi.distance_transform_edt(~b)[a]
        ba = ndi.distance_transform_edt(~a)[b]
        mae = float(.5 * (ab.mean() + ba.mean()))
        result.update(edge_mae_px=round(mae, 3), edge_mae_mm=round(1000 * mae / scale, 3),
                      edge_p95_px=round(float(np.percentile(np.r_[ab, ba], 95)), 3))
    return result


def _projection_panel_camera(name, image, view, verts, size):
    mirror = view.get('mirror', -1 if name == 'back' else 1)
    basis = _projection_basis(name, mirror)
    xy = verts @ basis[:2].T
    xy[:, 1] *= -1
    low, high = xy.min(0), xy.max(0)
    if image is None:
        # Inferred views are fitted to geometry, never to another view's mask.
        size = min(4096, round(size * 1.30))
        span = high - low
        scale = .88 * size / max(float(span.max()), .001)
        w, h = np.maximum(np.ceil(span * scale + .12 * size), size * .35).astype(int)
        cx, cy = .5 * (np.array([w-1, h-1]) - (low + high)*scale)
        box = [0, 0, int(w), int(h)]
        clipped = False
    else:
        h, w = image.shape[:2]
        scale, cx, cy = (float(view[k]) for k in ('scale', 'cx', 'cy'))
        if not np.isfinite([scale, cx, cy]).all() or scale <= 0:
            raise ValueError('Invalid view calibration')
        if (view.get('height', h), view.get('width', w)) != (h, w):
            raise ValueError('The reference dimensions changed after fitting')
        low, high = low*scale + [cx, cy], high*scale + [cx, cy]
        clipped = bool((low < 0).any() or (high >= [w, h]).any())
        if view.get('bbox_px'):
            low = np.minimum(low, view['bbox_px'][:2])
            high = np.maximum(high, view['bbox_px'][2:])
            pad = max(4, round(min(max(w, h), float((high-low).max())) * .04))
            a = np.floor(low - pad).clip(0, [w-1, h-1]).astype(int)
            b = np.ceil(high + pad).clip([1, 1], [w, h]).astype(int)
            box = [*a.tolist(), *b.tolist()]
        else:
            box = [0, 0, w, h]
    x0, y0, x1, y1 = box
    camera = dict(scale=float(scale), cx=float(cx-x0), cy=float(cy-y0), mirror=int(mirror),
                  width=x1-x0, height=y1-y0)
    return basis, camera, box, clipped


def _projection_reference(view, box):
    x0, y0, x1, y1 = box
    mask = np.zeros((y1-y0, x1-x0), bool)
    for row in view.get('mask_runs', []):
        y = row[0] - y0
        if 0 <= y < len(mask):
            for a, b in zip(row[1::2], row[2::2]):
                if a < x1 and b > x0:
                    mask[y, max(0, a-x0):b-x0] = True
    return mask


def _projection_board(path, name, source, clay, lines, report, size):
    """All panels share a camera and crop, including the measured reference."""
    h, w = clay.shape
    factor = size / max(w, h)
    dims = (max(1, round(w * factor)), max(1, round(h * factor)))
    gray = Image.fromarray(np.clip(clay, 0, 255).astype('uint8')).convert('RGB')
    panels = []
    if source is not None:
        original = Image.fromarray(source)
        panels.append(('01   INPUT', original))
        panels.append(('02   VISIBLE CLAY', gray))
        base = Image.blend(original, Image.new('RGB', (w, h), 'white'), .32)
        label = '03   PROJECTED BORDERS'
    else:
        panels.append(('01   VISIBLE CLAY', gray))
        base = Image.blend(gray, Image.new('RGB', (w, h), 'white'), .46)
        label = '02   PROJECTED BORDERS'
    ink = Image.fromarray(lines.astype('uint8') * 255)
    # Stroke weights are screen-space inspection markup, not material colours.
    overlay = Image.composite(Image.new('RGB', (w, h), (210, 26, 31)), base, ink)
    panels.append((label, overlay))
    gap, margin = 8, 16
    panel_w = max(188, dims[0])
    board = Image.new('RGB', ((panel_w+gap)*len(panels) - gap + 2*margin, dims[1]+99), (247, 247, 247))
    pen = ImageDraw.Draw(board)
    title = 'INFERRED  /  NO INPUT OR SCORE'
    if source is not None:
        title = 'INPUT  /  SCALE: ' + report['scale_source'].replace('_', ' ').upper()
    pen.text((margin, 9), name.upper() + '   |   ' + title, fill=(27, 27, 27), font_size=15)
    for j, (caption, panel) in enumerate(panels):
        x = margin + j * (panel_w+gap)
        pen.text((x, 36), caption, fill=(83, 83, 83), font_size=12)
        board.paste(panel.resize(dims, Image.Resampling.LANCZOS), (x+(panel_w-dims[0])//2, 56))
    if report['iou'] is None:
        footer = 'Geometry only. No matching confidence-qualified image evidence.'
    else:
        error = report['edge_mae_px']
        score = f'{error:.2f} px' if error is not None else 'N/A'
        footer = (f"Segmentation proxy   |   IoU {report['iou']:.3f}   |   edge MAE {score}"
                  f"   |   confidence {report['confidence']:.2f}")
        if report['clipped']:
            footer += '   |   clipped'
    pen.text((margin, dims[1]+70), footer, fill=(57, 57, 57), font_size=12)
    board.save(path)


def render_hair_views(meshes, guides, images, out: Path, options):
    """Render four true surface projections; optional images do not drive visibility.

    Report distances are in original reference pixels (and equivalent mm) and
    compare only the visible silhouette against the fitted, editable mask. They
    do not measure topology or hidden hair. No input means no comparison score.
    Use options['render_size'] for panel size, ['occlude_skull'] (default True)
    and ['obstacles'] for collision ellipsoids. Extra ['occluders'] are strictly
    projection-only [cx, cy, cz, rx, ry, rz] ellipsoids; they do not move hair.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    options = options or {}
    size = int(options.get('render_size', 864))
    if not 128 <= size <= 4096:
        raise ValueError('render_size must be 128..4096')
    geometry = _projection_geometry(meshes)
    extra = options.get('occluders', guides.get('occluders'))
    projection_only = list(extra) if extra is not None else []
    obstacles = options.get('obstacles')
    blockers = list(obstacles) if obstacles is not None else []
    blockers.extend(projection_only)
    if options.get('occlude_skull', True) and guides.get('skull') is not None:
        blockers.append(guides['skull'])
    report = {}
    for name in ('back', 'front', 'side', 'top'):
        image = _projection_rgb(images[name]) if name in images else None
        view = guides.get('views', {}).get(name, {}) if image is not None else {}
        if image is not None and not {'scale', 'cx', 'cy'} <= view.keys():
            raise ValueError('Missing camera calibration for ' + name)
        basis, camera, box, clipped = _projection_panel_camera(name, image, view, geometry[0], size)
        owner, clay, depth, triangle = _projection_raster(geometry, basis, camera, blockers)
        visible = owner >= 0
        lines = _projection_visible_edges(owner, depth, camera['scale'], triangle, geometry[1])
        confidence = float(view.get('confidence', 0.))
        reference, source = None, None
        if image is not None:
            x0, y0, x1, y1 = box
            source = image[y0:y1, x0:x1]
            if confidence >= guides.get('min_confidence', .30):
                reference = _projection_reference(view, box)
        result = _projection_metrics(visible, reference, camera['scale'])
        filename = 'hair_' + name + '.png'
        result.update(source='input' if source is not None else 'inferred', file=filename,
                      confidence=confidence, crop_px=box, crop_camera=camera, clipped=clipped,
                      scale_source=view.get('scale_source', 'manual') if image is not None else 'geometry',
                      reference_warnings=list(view.get('warnings', ())),
                      comparison='segmentation_proxy' if result['iou'] is not None else None,
                      visible_pixels=int(visible.sum()), visible_meshes=int(len(np.unique(owner[visible]))),
                      projected_border_pixels=int(lines.sum()), blocker_count=len(blockers),
                      projection_only_count=len(projection_only))
        _projection_board(out / filename, name, source, clay, lines, result, size)
        # Export *pixel-grid* evidence as well as the labelled contact sheet.
        stem = "hair_" + name
        if image is None:
            overlay = np.repeat(np.clip(clay,0,255).astype(np.uint8)[...,None],3,axis=2)
            offset_x = offset_y = 0
        else:
            overlay = image.copy()
            offset_x, offset_y = box[:2]
        full = np.zeros(overlay.shape[:2],np.uint16)
        mask = np.zeros(overlay.shape[:2],np.uint8)
        section = np.s_[offset_y:offset_y+len(lines),offset_x:offset_x+lines.shape[1]]
        full[section] = (owner + 1).astype(np.uint16)
        mask[section] = lines.astype(np.uint8)*255
        overlay[mask>0] = (245,24,33)
        Image.fromarray(overlay).save(out/(stem+"_overlay.png"))
        Image.fromarray(mask).save(out/(stem+"_edges.png"))
        Image.fromarray(full).save(out/(stem+"_ids.png"))
        result.update(overlay=stem+"_overlay.png", edges=stem+"_edges.png", ids=stem+"_ids.png",
                      pixel_size=[overlay.shape[1],overlay.shape[0]])
        report[name] = result
    return report


# Surface contact and turn audit. All distances are in metres.
import math
from operator import index as _auditHair_index
from typing import NamedTuple


class _auditHair_Tri(NamedTuple):
    box: tuple
    owner: int
    face: int
    half: int
    indices: tuple
    points: tuple
    normal: tuple


def _auditHair_delta(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _auditHair_dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def _auditHair_cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])


def _auditHair_points(values, name):
    points = [tuple(map(float, p)) for p in values]
    if any(len(p) != 3 or not all(map(math.isfinite, p)) for p in points):
        raise ValueError(f"{name}: expected finite 3D points")
    return points


def _auditHair_indices(values, count, name):
    ids = tuple(map(_auditHair_index, values))
    if any(i < 0 or i >= count for i in ids):
        raise ValueError(f"{name}: vertex index out of range")
    return ids


def _auditHair_triangles(owner, mesh, points, eps, issues):
    for face, poly in enumerate(mesh["faces"]):
        ids = _auditHair_indices(poly, len(points), mesh["id"])
        if len(ids) not in (3, 4):
            raise ValueError(f"{mesh['id']}: expected triangle or quad at face {face}")
        for half in range(len(ids) - 2):
            corners = ids[0], ids[half + 1], ids[half + 2]
            a, b, c = (points[i] for i in corners)
            ab, ac = _auditHair_delta(b, a), _auditHair_delta(c, a)
            n = _auditHair_cross(ab, ac)
            size = math.hypot(*n)
            # Reject by altitude (length), not by an arbitrary area in square metres.
            if size <= eps * max(math.hypot(*ab), math.hypot(*ac), math.dist(b, c)):
                issues.append(dict(id=mesh["id"], issue="degenerate_triangle", face=face, half=half))
                continue
            box = (min(a[0], b[0], c[0]), min(a[1], b[1], c[1]), min(a[2], b[2], c[2]),
                   max(a[0], b[0], c[0]), max(a[1], b[1], c[1]), max(a[2], b[2], c[2]))
            yield _auditHair_Tri(box, owner, face, half, corners, (a, b, c),
                                 (n[0]/size, n[1]/size, n[2]/size))


def _auditHair_tree(tris):
    """Median-split AABB tree: bounds, cardinality, leaf items, left, right."""
    bounds = tuple(min(t.box[k] for t in tris) for k in range(3)) + tuple(
        max(t.box[k] for t in tris) for k in range(3, 6))
    if len(tris) <= 8:
        return bounds, len(tris), tris, None, None
    axis = max(range(3), key=lambda k: bounds[k+3] - bounds[k])
    tris.sort(key=lambda t: t.box[axis] + t.box[axis+3])
    mid = len(tris) // 2
    return bounds, len(tris), None, _auditHair_tree(tris[:mid]), _auditHair_tree(tris[mid:])


def _auditHair_candidates(tris, eps):
    """Each unordered pair is visited once, including pairs inside one sheet."""
    if not tris:
        return
    tree = _auditHair_tree(tris)
    stack = [(tree, tree)]
    while stack:
        left, right = stack.pop()
        if left is right:
            if left[2] is None:
                a, b = left[3], left[4]
                stack.extend(((a, a), (a, b), (b, b)))
                continue
        else:
            a, b = left[0], right[0]
            if (a[0] > b[3]+eps or a[1] > b[4]+eps or a[2] > b[5]+eps or
                    b[0] > a[3]+eps or b[1] > a[4]+eps or b[2] > a[5]+eps):
                continue
            if left[1] < right[1]:
                left, right = right, left
            if left[2] is None:
                stack.extend(((left[3], right), (left[4], right)))
                continue
        for i, t in enumerate(left[2]):
            a = t.box
            for u in (right[2][i+1:] if left is right else right[2]):
                b = u.box
                if (a[0] <= b[3]+eps and a[1] <= b[4]+eps and a[2] <= b[5]+eps and
                        b[0] <= a[3]+eps and b[1] <= a[4]+eps and b[2] <= a[5]+eps):
                    yield t, u


def _auditHair_collinear_rays(a, b, pivot, eps):
    # Distinct indices can describe an overlapping edge at a shared corner.
    for p in a.points:
        if p == pivot:
            continue
        u = _auditHair_delta(p, pivot)
        for q in b.points:
            if q == pivot:
                continue
            v = _auditHair_delta(q, pivot)
            if (_auditHair_dot(u, v) > 0 and math.hypot(*_auditHair_cross(u, v))
                    <= eps * max(math.hypot(*u), math.hypot(*v))):
                return True
    return False


def _auditHair_coplanar(a, b, shared, eps):
    # Project along the dominant normal. Test the inward half-spaces of BOTH
    # triangles (2D SAT), including containment and opposite winding.
    k = max(range(3), key=lambda i: abs(a.normal[i]))
    x, y = (k+1) % 3, (k+2) % 3
    boundary = False
    for t, u in ((a, b), (b, a)):
        sign = 1 if t.normal[k] > 0 else -1
        p, q, r = u.points
        for i, start in enumerate(t.points):
            end = t.points[(i+1) % 3]
            dx, dy = end[x] - start[x], end[y] - start[y]
            nx, ny = -sign*dy, sign*dx
            extent = max(nx*(p[x]-start[x]) + ny*(p[y]-start[y]),
                         nx*(q[x]-start[x]) + ny*(q[y]-start[y]),
                         nx*(r[x]-start[x]) + ny*(r[y]-start[y]))
            tol = eps * math.hypot(dx, dy)
            if extent < -tol:
                return None
            if extent <= tol:
                if shared:
                    pivot = a.points[a.indices.index(shared[0])]
                    if len(shared) > 1 or not _auditHair_collinear_rays(a, b, pivot, eps):
                        return "shared_boundary"
                boundary = True
    return "coplanar_touch" if boundary else "coplanar_overlap"


def _auditHair_cut(points, distances, direction):
    """Interval on the planes' common line, using signed edge interpolation."""
    s = [_auditHair_dot(p, direction) for p in points]
    cut = []
    for i, d in enumerate(distances):
        if d == 0:
            cut.append(s[i])
        elif d*distances[i-1] < 0:
            cut.append(s[i] + (s[i-1]-s[i]) * d / (d-distances[i-1]))
    return min(cut), max(cut)


def _auditHair_distances(points, plane, eps):
    o = plane.points[0]
    nx, ny, nz = plane.normal
    dx, dy, dz = o
    a, b, c = points
    d = nx*(a[0]-dx) + ny*(a[1]-dy) + nz*(a[2]-dz)
    e = nx*(b[0]-dx) + ny*(b[1]-dy) + nz*(b[2]-dz)
    f = nx*(c[0]-dx) + ny*(c[1]-dy) + nz*(c[2]-dz)
    if (d > eps and e > eps and f > eps) or (d < -eps and e < -eps and f < -eps):
        return None
    return (0 if abs(d) <= eps else d, 0 if abs(e) <= eps else e, 0 if abs(f) <= eps else f)


def _auditHair_crosses(a, b, da, db, direction, opposite):
    interior_a = min(da) < 0 < max(da)
    interior_b = min(db) < 0 < max(db)
    if interior_a and interior_b:
        return True
    # If the cut lies on a tessellation edge, look down that line. A real
    # crossing requires alternating rays from the two sheets. Merely testing
    # neighboring faces against the extended planes mistakes tangent creases
    # for crossings, and treating every edge as a border misses row cuts.
    x = a.normal
    y = _auditHair_cross(direction, x)
    events = []
    for label, (t, distances, interior) in enumerate(((a, da, interior_a), (b, db, interior_b))):
        if interior:
            v = _auditHair_cross(direction, t.normal)
            rays = [v, (-v[0], -v[1], -v[2])]
        elif distances.count(0) == 2:
            k = next(i for i, value in enumerate(distances) if value)
            i, j = t.indices[k-1], t.indices[k-2]
            side = opposite[t.owner][min(i, j), max(i, j)]
            if len(side) < 2:
                return False
            rays = [_auditHair_delta(q, t.points[k-1]) for q in side]
        else:
            return False
        for v in rays:
            events.append((math.atan2(_auditHair_dot(v, y), _auditHair_dot(v, x)), label))
    events.sort()
    switches = 0
    for k, (angle, label) in enumerate(events):
        previous, other = events[k-1]
        if other != label:
            if (angle-previous) % math.tau <= 1e-12:
                return False  # coincident rays: their area overlap is tested separately
            switches += 1
    return switches >= 4


def _auditHair_hit(a, b, opposite, eps):
    shared = ()
    if a.owner == b.owner:
        shared = [i for i in a.indices if i in b.indices]
        if len(shared) == 3:
            return "coplanar_overlap"
        if len(shared) == 2:
            # Two planes sharing an edge cannot also cross elsewhere. Only a
            # coplanar fold back onto the same side is a positive-area hit.
            p, q = shared
            da = (a.indices.index(q)-a.indices.index(p)) % 3
            db = (b.indices.index(q)-b.indices.index(p)) % 3
            if (da == db) != (_auditHair_dot(a.normal, b.normal) > 0):
                return "shared_boundary"
            if (not any(_auditHair_distances(a.points, b, eps)) and
                    not any(_auditHair_distances(b.points, a, eps))):
                return "coplanar_overlap"
            return "shared_boundary"
    da = _auditHair_distances(a.points, b, eps)
    if da is None:
        return None
    if shared and da.count(0) == 1 and not min(da) < 0 < max(da):
        return "shared_boundary"
    db = _auditHair_distances(b.points, a, eps)
    if db is None:
        return None
    if shared and db.count(0) == 1 and not min(db) < 0 < max(db):
        return "shared_boundary"
    if not any(da) and not any(db):
        return _auditHair_coplanar(a, b, shared, eps)
    axis = _auditHair_cross(a.normal, b.normal)
    length = math.hypot(*axis)
    if not length:
        return None
    direction = tuple(c/length for c in axis)
    lo_a, hi_a = _auditHair_cut(a.points, da, direction)
    lo_b, hi_b = _auditHair_cut(b.points, db, direction)
    span = min(hi_a, hi_b) - max(lo_a, lo_b)
    if span < -eps:
        return None
    if span <= eps:
        return "shared_boundary" if shared else "touch"
    if _auditHair_crosses(a, b, da, db, direction, opposite):
        return "crossing"
    return "edge_touch"


def _auditHair_turns(info, track, points, indices, column, threshold, eps, folds, issues,
                     parent_column=None):
    """Use all consecutive directed edges. A collapsed step is a coverage issue,
    not an excuse to hide the turn between the two remaining nonzero edges."""
    stats = info["turns"][track]
    previous = None
    if len(points) < 3:
        issues.append(dict(id=info["id"], issue="short_path", track=track, column=column))
    for i in range(len(points)-1):
        step = _auditHair_delta(points[i+1], points[i])
        length = math.hypot(*step)
        if length <= eps:
            issues.append(dict(id=info["id"], issue="collapsed_step", track=track, column=column, row=i))
            continue
        if previous is not None:
            cross = math.hypot(*_auditHair_cross(previous, step))
            angle = round(math.degrees(math.atan2(cross, _auditHair_dot(previous, step))), 12)
            stats["count"] += 1
            stats["max_deg"] = max(stats["max_deg"] or 0.0, angle)
            info["max_turn_deg"] = max(info["max_turn_deg"] or 0.0, angle)
            if angle > threshold:
                stats["over"] += 1
                info["hard_fold_count"] += 1
                folds.append(dict(id=info["id"], track=track, column=column,
                                  row=i if parent_column is None else 0,
                                  vertex=None if indices is None else indices[i],
                                  parent_column=parent_column, angle_deg=angle,
                                  incoming_m=math.hypot(*previous), outgoing_m=length))
        previous = step


def _auditHair_attachment(parent, child, data, edges, eps):
    """Match a complete contiguous *boundary* run, not just equal parent names."""
    pv, pr, _ = data[parent]
    cv, cr, _ = data[child]
    if len(cr) < 2 or len(pr) < len(cr) or any(len(r) < 2 for r in pr + cr):
        return None
    root = [r[0] for r in cr]
    if len(set(root)) != len(root):
        return None
    for first in range(len(pr)-len(cr)+1):
        end = [r[-1] for r in pr[first:first+len(cr)]]
        if any(math.dist(pv[i], cv[j]) > eps for i, j in zip(end, root)):
            continue
        if all(len(edges[owner].get((min(i, j), max(i, j)), ())) == 1
               for owner, row in ((parent, end), (child, root))
               for i, j in zip(row, row[1:])):
            return first
    return None


def _auditHair_branches(infos, data, edges, threshold, eps, folds, issues):
    by_id = {info["id"]: i for i, info in enumerate(infos)}
    labels = [{} for _ in infos]
    branches = []
    for child, info in enumerate(infos):
        parent_id = info["parent"]
        if parent_id is None:
            continue
        joint = dict(id=info["id"], parent=parent_id, verified=False, parent_columns=None)
        branches.append(joint)
        seen = {info["id"]}
        ancestor = parent_id
        while ancestor is not None and ancestor in by_id and ancestor not in seen:
            seen.add(ancestor)
            ancestor = infos[by_id[ancestor]]["parent"]
        if ancestor is not None:
            problem = "cyclic_parent" if ancestor in seen else "missing_parent"
            issues.append(dict(id=info["id"], issue=problem, parent=ancestor))
            continue
        parent = by_id[parent_id]
        first = _auditHair_attachment(parent, child, data, edges, eps)
        if first is None:
            issues.append(dict(id=info["id"], issue="unmatched_branch_root", parent=parent_id))
            continue
        pv, pr, _ = data[parent]
        cv, cr, centers = data[child]
        joint.update(verified=True, parent_columns=[first, first + len(cr)-1],
                     inter_layer=infos[parent]["layer"] != info["layer"])
        for col, r in enumerate(cr):
            p = pr[first+col]
            labels[child][r[0]] = labels[parent][p[-1]] = (parent, p[-1])
            # Matching end/root positions represent ONE pivot, not a zero step.
            _auditHair_turns(info, "joint_rail", (pv[p[-2]], cv[r[0]], cv[r[1]]),
                             (None, r[0], r[1]), col, threshold, eps, folds, issues, first+col)
        if len(centers) >= 2:
            # Use the incoming tangent at this branch, not a jump sideways
            # from the middle of a much wider parent sheet.
            mid = min(range(len(cr)), key=lambda k: math.dist(centers[0], cv[cr[k][0]]))
            p = pr[first+mid]
            incoming = _auditHair_delta(pv[p[-1]], pv[p[-2]])
            _auditHair_turns(info, "joint_ridge", (_auditHair_delta(centers[0], incoming),
                             centers[0], centers[1]), None, None, threshold, eps, folds, issues, first+mid)
        joint["hard_fold_count"] = sum(info["turns"][k]["over"] for k in ("joint_rail", "joint_ridge"))
    return branches, labels


def _auditHair_seam_contact(t, u, kind, labels, eps):
    if t.owner == u.owner or kind in ("crossing", "coplanar_overlap"):
        return False
    a, b = labels[t.owner], labels[u.owner]
    if not a or not b:
        return False
    other = {b[j] for j in u.indices if j in b}
    match = [i for i in t.indices if i in a and a[i] in other]
    if len(match) >= 2:
        return True
    if len(match) != 1 or kind == "edge_touch":
        return False
    pivot = t.points[t.indices.index(match[0])]
    return kind == "touch" or not _auditHair_collinear_rays(t, u, pivot, eps)


def _auditHair_pair(a, b, kinds):
    if a is b:
        relation = "self"
    elif a["parent"] == b["id"] or b["parent"] == a["id"]:
        relation = "parent_child"
    elif a["parent"] is not None and a["parent"] == b["parent"]:
        relation = "siblings"
    else:
        relation = "other"
    return dict(a=a["id"], b=b["id"], relation=relation, layers=[a["layer"], b["layer"]],
                count=0, engineering_count=0, seam_contacts=0, by_kind=dict.fromkeys(kinds, 0),
                examples={})


def _auditHair_collisions(tris, infos, labels, edges, eps):
    kinds = ("crossing", "coplanar_overlap", "touch", "edge_touch", "coplanar_touch")
    pairs = {}
    candidates = shared = 0
    for t, u in _auditHair_candidates(tris, eps):
        candidates += 1
        kind = _auditHair_hit(t, u, edges, eps)
        if kind is None:
            continue
        if kind == "shared_boundary":
            shared += 1
            continue
        if (t.owner, t.face, t.half) > (u.owner, u.face, u.half):
            t, u = u, t
        key = t.owner, u.owner
        if key not in pairs:
            pairs[key] = _auditHair_pair(infos[t.owner], infos[u.owner], kinds)
        pair = pairs[key]
        pair["count"] += 1
        pair["by_kind"][kind] += 1
        pair["seam_contacts"] += _auditHair_seam_contact(t, u, kind, labels, eps)
        if kind in ("crossing", "coplanar_overlap"):
            pair["engineering_count"] += 1
        sample = pair["examples"].setdefault(kind, [])
        if len(sample) < 4:
            sample.append([t.face, t.half, u.face, u.half])
    raw = dict.fromkeys(kinds, 0)
    for (i, j), pair in pairs.items():
        for kind in kinds:
            raw[kind] += pair["by_kind"][kind]
        for k in {i, j}:
            infos[k]["intersection_count"] += pair["count"]
            infos[k]["engineering_intersections"] += pair["engineering_count"]
        if i == j:
            infos[i]["self_intersections"] += pair["count"]
    result = [pairs[key] for key in sorted(pairs)]
    summary = {}
    for prefix, field in (("", "count"), ("engineering_", "engineering_count")):
        summary[prefix+"self_intersections"] = sum(p[field] for p in result if p["relation"] == "self")
        summary[prefix+"inter_layer_intersections"] = sum(
            p[field] for p in result if p["layers"][0] != p["layers"][1])
        summary[prefix+"same_layer_intersections"] = sum(
            p[field] for p in result if p["relation"] != "self" and p["layers"][0] == p["layers"][1])
        summary[prefix+"branch_intersections"] = sum(
            p[field] for p in result if p["relation"] in ("parent_child", "siblings"))
    summary.update(intersection_count=sum(raw.values()), by_kind=raw, pairs=result,
                   engineering_intersections=raw["crossing"] + raw["coplanar_overlap"],
                   contact_count=raw["touch"] + raw["edge_touch"] + raw["coplanar_touch"],
                   seam_contacts=sum(p["seam_contacts"] for p in result))
    return summary, candidates, shared


def audit_hair(meshes, threshold=28.0) -> dict:
    """Measure control sheets without mutation; indices are zero-based.

    Counts are unordered triangle pairs (quad diagonal 0--2). intersection_count
    includes touches and verified joints, excluding only ordinary shared topology
    within a sheet. engineering_intersections counts transverse cuts and positive-
    area coplanar overlaps, even at a junction. Self/same/inter-layer partition
    each total; branch_intersections is the parent-child and sibling subset.
    Pair examples are [face_a, half_a, face_b, half_b], up to four per kind;
    totals, affected sheet pairs and turns are not sampled. The engineering gate
    also requires complete inputs and no turn strictly over threshold (degrees).
    """
    threshold = float(threshold)
    if not 0 <= threshold <= 180:
        raise ValueError("threshold must be a finite angle in [0, 180] degrees")
    eps = 1e-10
    tris, infos, data, edges, issues, folds = [], [], [], [], [], []
    names = set()
    for owner, mesh in enumerate(meshes):
        name = mesh["id"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("expected unique, nonempty sheet ids")
        names.add(name)
        points = _auditHair_points(mesh["vertices"], name)
        centers = _auditHair_points(mesh.get("centers", ()), name)
        rails = [_auditHair_indices(r, len(points), name) for r in mesh.get("rails", ())]
        data.append((points, rails, centers))
        turns = {k: dict(count=0, max_deg=None, over=0)
                 for k in ("ridge", "rail", "joint_ridge", "joint_rail")}
        info = dict(id=name, parent=mesh.get("parent"), zone=mesh.get("zone", ""),
                    layer=_auditHair_index(mesh.get("layer", 0)), vertex_count=len(points),
                    rail_count=len(rails), triangle_count=sum(len(f)-2 for f in mesh["faces"]),
                    turns=turns, max_turn_deg=None, hard_fold_count=0, self_intersections=0,
                    intersection_count=0, engineering_intersections=0)
        infos.append(info)
        adjacent = {}
        edges.append(adjacent)
        for tri in _auditHair_triangles(owner, mesh, points, eps, issues):
            tris.append(tri)
            for k, q in enumerate(tri.points):
                i, j = tri.indices[k-1], tri.indices[k-2]
                adjacent.setdefault((min(i, j), max(i, j)), []).append(q)
        if not mesh["faces"]:
            issues.append(dict(id=name, issue="no_faces"))
        if not rails:
            issues.append(dict(id=name, issue="no_rails"))
        else:
            missing = len(points) - len({i for r in rails for i in r})
            if missing:
                issues.append(dict(id=name, issue="untracked_vertices", count=missing))
        # A diagonal introduced by triangulation is not a longitudinal mesh edge.
        surface_edges = {(min(i, j), max(i, j)) for f in mesh["faces"] for i, j in zip(f, f[1:]+f[:1])}
        _auditHair_turns(info, "ridge", centers, None, None, threshold, eps, folds, issues)
        for col, ids in enumerate(rails):
            path = [points[i] for i in ids]
            for k, (i, j) in enumerate(zip(ids, ids[1:])):
                if (min(i, j), max(i, j)) not in surface_edges:
                    issues.append(dict(id=name, issue="missing_rail_edge", column=col, row=k))
            _auditHair_turns(info, "rail", path, ids, col, threshold, eps, folds, issues)
    if not infos:
        issues.append(dict(issue="no_meshes"))
    branches, labels = _auditHair_branches(infos, data, edges, threshold, eps, folds, issues)
    report, candidates, shared = _auditHair_collisions(tris, infos, labels, edges, eps)
    coverage = dict(epsilon_m=eps, valid_triangles=len(tris),
                    possible_pairs=len(tris)*(len(tris)-1)//2, aabb_candidates=candidates,
                    shared_boundary_pairs=shared, issues=issues)
    peak = max((s["max_turn_deg"] for s in infos if s["max_turn_deg"] is not None), default=None)
    report.update(mesh_count=len(infos), triangle_count=sum(s["triangle_count"] for s in infos),
                  threshold_deg=threshold, max_turn_deg=peak, hard_fold_count=len(folds),
                  hard_folds=folds, branches=branches, per_mesh=infos, coverage=coverage,
                  complete=not issues, raw_passed=not issues and not folds and not report["intersection_count"],
                  passed=not issues and not folds and not report["engineering_intersections"])
    return report


def _row_transport(guide, mesh, view_name, obstacles, strength):
    """Smooth inverse-CDF registration on scanlines of the *visible* triangle union.
    Horizontal warps act on X and Y separately. No coordinate is learned from a missing view.
    """
    v = guide["views"][view_name]
    sx, cx, cy, mirror = v["scale"], v["cx"], v["cy"], v["mirror"]
    w, h = v["width"], v["height"]
    ref = _projection_reference(v, (0,0,w,h))
    basis = _projection_basis(view_name, mirror)
    owner, _, _, _ = _projection_raster(mesh, basis, v, obstacles)
    image = owner>=0
    skull = guide["skull"]
    r = max(3.,sx*skull[5])
    # Solve the 1D Monge correspondence on each horizontal slice. Weight down
    # sparse rows, tiny gaps between cards, a painted occluder, and the scalp.
    step = max(1,round(r/24.))
    rows = np.arange(0,h,step)
    cols = np.arange(0,w,step)
    support = np.zeros(len(rows))
    flow = np.zeros((len(rows),len(cols)))
    z = (cy-rows)/sx
    movable = _groom_ramp(.38,1.54,(skull[2]-z)/skull[5])
    quant = np.linspace(.015,.985,29)
    for j,y in enumerate(rows):
        if not movable[j]:
            continue
        source = np.flatnonzero(image[y])
        target = np.flatnonzero(ref[y])
        if min(len(source),len(target))<max(.10*r,4):
            continue
        if guide.get("robust_fit") and view_name in ("front", "back"):
            # A gap or an arm cannot send a quantile to the opposite bank.
            banks = []
            for sign in (-1., 1.):
                sa = source[(source - cx)*sign > 0]
                sb = target[(target - cx)*sign > 0]
                if min(len(sa), len(sb)) < max(.05*r, 3):
                    continue
                a, b = np.quantile(sa, quant), np.quantile(sb, quant)
                if abs(b[14] - a[14]) <= 1.65*r:
                    banks.append((a, b))
            if banks:
                a, b = (np.concatenate(values) for values in zip(*banks))
                span = .75*r
                flow[j] = np.interp(cols, a, span*np.tanh((b-a)/span))
                if len(banks) == 1:
                    flow[j, (cols - cx)*(a[0] - cx) < 0.] = 0.
                support[j] = .5*len(banks)
            continue
        # Robust gaps: allow a displaced side ponytail, but not an unrelated
        # garment on just one side of a nearly symmetric long hairstyle.
        a,b = np.quantile(source,quant),np.quantile(target,quant)
        widths = np.array([a[-1]-a[0], b[-1]-b[0]])
        if widths.min() < .19*widths.max():
            continue
        span = min(.75*r,.42*max(widths))
        displacement = span*np.tanh((b-a)/span)
        if abs(b[14]-a[14])>1.65*r:
            continue
        flow[j] = np.interp(cols,a,displacement)
        support[j] = (widths.min()/widths.max())**.5
    if not support.any():
        return np.zeros(len(mesh[0])), {"usable_rows":0}
    radius = max(1.1,.32*r/step)
    weights = ndi.gaussian_filter1d(support,radius,mode="nearest")
    flow = ndi.gaussian_filter(flow*support[:,None],(radius,max(1.2,.22*r/step)),mode="nearest")
    flow /= np.maximum(weights[:,None],.25)
    flow *= movable[:,None]*strength
    # Bound derivative in horizontal direction: a strip cannot swap with its
    # neighbour. Both sides of a real fork sample the identical 3D displacement.
    slope = np.diff(flow,axis=1)/step
    limited = np.c_[np.zeros(len(rows)),np.cumsum(np.clip(slope,-.40,.75)*step,axis=1)]
    limited += np.median(flow-limited,axis=1)[:,None]
    limited = ndi.gaussian_filter(limited,(.57*radius,.34*radius),mode="nearest")
    xyz = mesh[0]
    coords = np.stack(((cy-xyz[:,2]*sx)/step,(cx+(xyz@basis[0])*sx)/step))
    delta = ndi.map_coordinates(limited, coords, order=3, mode="nearest")*mirror/sx
    delta *= _groom_ramp(.36,.94,(skull[2]-xyz[:,2])/skull[5])
    # Taper over a physical head radius, not the final pixel row of a cut image.
    delta *= _groom_ramp(-2.5*radius, radius, coords[0])
    delta *= _groom_ramp(len(rows)+3.0*radius, len(rows)-radius, coords[0])
    return delta,dict(usable_rows=int(np.count_nonzero(support)), max_mm=float(np.abs(delta).max()*1000),
                      input_iou=_projection_metrics(image,ref,sx)["iou"])


def transport_cards(cards, guides, options):
    """Register a single continuous field on the measured back and side envelopes."""
    strength = float(options.get("relax", .78))
    if not 0. <= strength <= 1.:
        raise ValueError("relax must be in [0,1]")
    if not strength:
        return {}
    mesh = _projection_geometry(cards)
    points = mesh[0]
    change = np.zeros_like(points)
    blockers = list(options.get("obstacles", [])) + list(options.get("occluders", []))
    if options.get("occlude_skull",True):
        blockers.append(guides["skull"])
    result = {}
    for axis, name in enumerate(("back", "side")):
        v = guides["views"].get(name)
        if not v or v["confidence"]<guides["min_confidence"] or not v.get("mask_runs"):
            continue
        change[:,axis],result[name] = _row_transport(guides,mesh,name,blockers,strength)
    if guides.get("robust_fit"):
        v = guides["views"].get("front")
        if v and v["confidence"] >= guides["min_confidence"] and v.get("mask_runs"):
            dx, result["front"] = _row_transport(guides, mesh, "front", blockers, strength)
            if result["front"]["usable_rows"]:
                rear = guides["views"]["back"]["confidence"] if result.get("back", {}).get("usable_rows") else 0.
                change[:, 0] += (dx - change[:, 0]) * v["confidence"] / (v["confidence"] + rear)
    # Trust region on every longitudinal vertex column; shared boundary pairs
    # are still independently checked by the exact triangle and turn audit.
    offsets, triplets = 0, []
    for card in cards:
        grid = np.asarray(card["rails"]) + offsets
        if grid.shape[1]>=3:
            triplets.append(np.stack((grid[:,:-2],grid[:,1:-1],grid[:,2:]),axis=2).reshape(-1,3))
        offsets += len(card["vertices"])
    tri = np.concatenate(triplets)
    def peak(a):
        u,v,w = (points+a*change)[tri].transpose(1,0,2)
        angle = (_groom_unit(v-u)*_groom_unit(w-v)).sum(axis=1)
        return float(np.degrees(np.arccos(np.clip(angle.min(),-1.,1.))))
    before = peak(0.)
    factor = 1.
    while factor>1./64 and peak(factor)>max(before,27.1):
        factor *= .75
    if peak(factor)>max(before,27.1):
        factor=0.
    for info in result.values():
        info.update(applied_fraction=factor,base_peak_deg=before,transport_peak_deg=peak(factor))
    change *= factor
    base = 0
    for card in cards:
        n = len(card["vertices"])
        card["vertices"] = (points[base:base+n] + change[base:base+n]).tolist()
        base += n
    return result


def clearance(cards, ellipsoids):
    """Check full triangles, not just control points. Distances are in ellipsoid units."""
    if not ellipsoids:
        return []
    vertices, tris, _, owners = _projection_geometry(cards)
    def dot(a,b):
        return np.sum(a*b,axis=1)
    results = []
    for idx, row in enumerate(ellipsoids):
        c,r = np.asarray(row,float).reshape(2,3)
        if np.any(r <= 0) or not np.isfinite(row).all():
            raise ValueError("invalid obstacle")
        a,b,d = ((vertices-c)/r)[tris].transpose(1,0,2)
        # Project the origin onto the triangle plane when its barycentrics are inside.
        u,v = b-a,d-a
        aa,ab,bb = dot(u,u),dot(u,v),dot(v,v)
        ac,bc = -dot(u,a),-dot(v,a)
        det = aa*bb-ab*ab
        p = (bb*ac-ab*bc)/np.maximum(det,1e-30)
        q = (aa*bc-ab*ac)/np.maximum(det,1e-30)
        z = a + p[:,None]*u + q[:,None]*v
        best = np.where((det>1e-30)&(p>=0)&(q>=0)&(p+q<=1),dot(z,z),np.inf)
        for start,end in ((a,b),(b,d),(d,a)):
            edge = end-start
            f = np.clip(-dot(start,edge)/np.maximum(dot(edge,edge),1e-30),0.,1.)
            z = start+f[:,None]*edge
            best = np.minimum(best,dot(z,z))
        bad = best < 1.-1e-8
        results.append(dict(index=idx, ellipsoid=row, min_normalized_radius=float(np.sqrt(best.min())),
                            triangle_hits=int(bad.sum()), cards=[cards[i]["id"] for i in np.unique(owners[bad])]))
    return results


STYLES = ("straight", "layered", "wave", "curl", "high_twins", "low_twins", "ponytail")
VIEWS = ("back", "side", "front", "top")
OBJ_FILE = "hair_fitted_preview.obj"


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def _dump(path, payload, *, compact=False):
    data = json.dumps(payload, default=_jsonable, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":") if compact else None, indent=None if compact else 2)
    path.write_text(data + "\n", encoding="utf-8")


def _paint_input(path):
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        flat = Image.new("RGBA", rgba.size, "white")
        flat.alpha_composite(rgba)
        return np.array(flat.convert("RGB"))


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def write_cards(path, meshes):
    """One editable group per card, split UV seams, preserved rails. No triangulation."""
    base = 1
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# hair cards; metres; +Z up; -Y forward; CCW quads\n")
        for m in meshes:
            rails = np.asarray(m["rails"])
            p = np.asarray(m["vertices"], dtype=float)
            uv = np.zeros((len(p), 2))
            for i, rail in enumerate(rails):
                d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p[rail], axis=0), axis=1))]
                uv[rail, 0] = i / max(1, len(rails)-1)
                uv[rail, 1] = 1. - d / max(d[-1], 1e-14)
            f.write("o %s\ng %s_%s\n" % (m["id"], m["zone"], m["id"]))
            for x, y, z in p:
                f.write(f"v {x:.17g} {y:.17g} {z:.17g}\n")
            for u, v in uv:
                f.write(f"vt {u:.9g} {v:.9g}\n")
            for face in m["faces"]:
                f.write("f " + " ".join(f"{base+j}/{base+j}" for j in face) + "\n")
            base += len(p)


def read_cards(path, metadata):
    """Read our positive-index OBJ. Recompute the exact tracks on the exported points."""
    pieces, base, seen = [], 1, set()
    by_name = {m["id"]: m for m in metadata}
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            fields = line.split()
            if not fields:
                continue
            op, *values = fields
            if op == "o":
                if pieces:
                    base += len(pieces[-1]["vertices"])
                key, = values
                if key not in by_name or key in seen:
                    raise ValueError("OBJ 分片名或数量改变: " + key)
                seen.add(key)
                pieces.append(dict(by_name[key], vertices=[], faces=[]))
            elif op == "v":
                pieces[-1]["vertices"].append(list(map(float, values)))
            elif op == "f":
                idx = [int(v.split("/")[0])-base for v in values]
                if min(idx) < 0 or max(idx) >= len(pieces[-1]["vertices"]):
                    raise ValueError("OBJ 分片索引越界")
                pieces[-1]["faces"].append(idx)
    if len(pieces) != len(metadata):
        raise ValueError("OBJ 缺片")
    for m in pieces:
        if m["faces"] != by_name[m["id"]]["faces"]:
            raise ValueError("OBJ 拓扑不一致")
        grid = np.asarray(m["vertices"])[np.asarray(m["rails"]).T]
        m["centers"] = grid[:, grid.shape[1]//2].tolist()
        m["widths"] = np.linalg.norm(grid[:, -1]-grid[:, 0], axis=1).tolist()
    return pieces


def _job_text(spec):
    q, a = spec["guides"], spec["audit"]
    lines = ["发型施工单｜真实三维发片（米，Z 朝上，正面为 −Y）",
             "样式：%s；种子：%d；片数：%d。" % (spec["style"], spec["seed"], spec["count"]),
             "颅球中心与半径：" + ", ".join(f"{v:.5f}" for v in q["skull"]),
             "发梢引导高 %.4f m；依据 %s。" % (q["hem_z"], q["hem_source"]),
             "片组：" + str(dict(Counter(m["zone"] for m in spec["cards"]))),
             "顶点/四边面：%d / %d；子束 %d。" % (spec["vertices"], spec["quads"], spec["child_cards"]),
             "先按分缝和颅球放射铺冠，再按 parent 衔接子束，不要焊死发尖。",
             "各片 rails 是纵向顶点列，widths 为全宽、twist 为弧度。先调外层包络，再调内层避让。",
             "", "一、先修几何（只对静态控制网格，不能代替动画检查）",
             "审计完整：%s；工程门禁：%s；严格含接触门禁：%s。" % (a["complete"], a["passed"], a["raw_passed"]),
             "三角 %d；原始交对 %d；已验证分支接触 %d；实穿/共面重叠 %d。" % (
                 a["triangle_count"], a["intersection_count"], a["seam_contacts"], a["engineering_intersections"]),
             "超过 %.1f° 的折角 %d；最大角 %s°。" % (a["threshold_deg"], a["hard_fold_count"], a["max_turn_deg"])]
    lines.append("障碍椭球实穿三角：%s；颅球代理内部三角：%s（另列）。" % (a["obstacle_hits"],a["skull"]["triangle_hits"]))
    for collision in a["pairs"]:
        if collision["engineering_count"]:
            lines.append(f"优先错开 {collision['a']} 与 {collision['b']}：{collision['engineering_count']} 对，样例 {collision['examples']}")
    for fold in a["hard_folds"][:12]:
        lines.append("摊平这段纵列或接缝，再复审：" + str(fold))
    if a["engineering_intersections"]:
        lines.append("用审计 pairs 定位交面，在层法线方向分开，保持共根连续；重新导出复查。")
    lines += ["", "二、按视图回查（红线为投影可见边，不是原图描线）"]
    for name, metric in spec["views"].items():
        if metric["source"] == "inferred":
            lines.append(f"{name}：没有该视角底图，纯几何推断，补图后才能验收。")
        elif metric["iou"] is None:
            lines.append(f"{name}：遮挡或分割证据不足；标定 seed_points、scale、cx、cy 后重算。")
        else:
            lines.append(f"{name}：可见 {metric['visible_meshes']} 片，分割代理 IoU={metric['iou']:.4f}，边界均差 {metric['edge_mae_px']} px。")
            if metric["iou"] < .8:
                lines.append("    尚未贴合：先核对同色衣物和遮挡，再对误差最大的外缘层重排主束。")
    lines += ["", "三、审阅逐束落点／肩部让位，单位毫米，末项为末端扭转角（度）"]
    for m in spec["cards"]:
        xyz = np.asarray(m["centers"][-1]) * 1000.
        lines.append("%s ← %s | %s 层%d | 尖端 %s | 最宽 %.2f | %.1f°" % (
            m["id"], m["parent"] or "根", m["zone"], m["layer"],
            ",".join(f"{x:.1f}" for x in xyz), 1000*max(m["widths"]), math.degrees(m["twist"][-1])))
    return "\n".join(lines) + "\n"


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    images = {}
    if args.sheet:
        images.update(split_sheet(_paint_input(args.sheet)))
    for name in VIEWS:
        path = getattr(args, name+"_img")
        if path:
            images[name] = _paint_input(path)
    evidence = {k: {"pixels_sha256": _sha(im.tobytes()), "shape": list(im.shape)} for k, im in images.items()}
    if args.replay:
        if args.options or args.style or args.seed is not None or args.strands is not None or args.height is not None:
            raise ValueError("回放禁止改配方；拟合新配方请用 --options")
        locked = json.loads(args.replay.read_text(encoding="utf-8"))
        if locked["schema"] != "hair-cards/2":
            raise ValueError("不支持该配方版本")
        for name, digest in evidence.items():
            if locked["inputs"].get(name) != digest:
                raise ValueError("回放底图不一致: " + name)
        guides, options = locked["guides"], locked["options"]
        style, count, seed = (locked[k] for k in ("style", "count", "seed"))
        evidence = locked["inputs"]
    else:
        if not images:
            raise ValueError("请指定三视图、至少一张单视图或 --replay")
        options = json.loads(args.options.read_text(encoding="utf-8-sig")) if args.options else {}
        height = 1.70 if args.height is None else args.height
        guides = fit_hair_views(images, height, options)
        style = args.style or "layered"
        count = args.strands if args.strands is not None else 80
        seed = args.seed if args.seed is not None else 42
    if not 1 <= count <= 360:
        raise ValueError("分片数应在 1..360 范围内")
    generated = generate_hair(guides, style, count, seed, options)
    if len(generated) != count:
        raise ValueError("分片数量不一致")
    registration = transport_cards(generated, guides, options)
    obj = out / OBJ_FILE
    write_cards(obj, generated)
    restored = read_cards(obj, generated)
    digest = _sha(obj.read_bytes())
    if any(not np.array_equal(m["vertices"], n["vertices"]) for m, n in zip(generated, restored)):
        raise RuntimeError("几何回读不一致")
    if args.replay and digest != locked["obj_sha256"]:
        raise RuntimeError("重建文件指纹与原配方不一致，检查版本和依赖。")
    audit = audit_hair(restored, threshold=28.)
    audit["obstacles"] = clearance(restored, options.get("obstacles", ()))
    audit["obstacle_hits"] = sum(x["triangle_hits"] for x in audit["obstacles"])
    audit["skull"] = clearance(restored, [guides["skull"]])[0]
    audit["passed"] &= audit["obstacle_hits"] == 0
    audit["raw_passed"] &= audit["obstacle_hits"] == 0
    views = render_hair_views(restored, guides, images, out, options)
    cards = [{k:v for k,v in m.items() if k not in ("vertices", "faces")} for m in restored]
    payload = dict(schema="hair-cards/2", style=style, count=count, seed=seed, options=options, inputs=evidence,
                   guides=guides, child_cards=sum(bool(m["parent"]) for m in restored), cards=cards,
                   vertices=sum(len(m["vertices"]) for m in restored), quads=sum(len(m["faces"]) for m in restored),
                   registration=registration, obj=OBJ_FILE, obj_sha256=digest, audit=audit, views=views)
    _dump(out / "hair_fit.json", payload, compact=True)
    _dump(out / "hair_audit.json", audit)
    text = _job_text(payload)
    (out / "hair_report.md").write_text(text, encoding="utf-8")
    (out / "hair_work_order.txt").write_text(text, encoding="utf-8")
    _contact(out, views)
    print(json.dumps({"style":style,"cards":count,"children":payload["child_cards"],"quads":payload["quads"],
                      "folds":audit["hard_fold_count"], "peak":audit["max_turn_deg"],
                      "crossings":audit["engineering_intersections"], "raw":audit["intersection_count"],
                      "iou":{k:v["iou"] for k,v in views.items()}, "passed":audit["passed"], "sha256":digest}))
    return 2 if args.strict and not audit["passed"] else 0


def _contact(out, views):
    panels = []
    for name in VIEWS:
        with Image.open(out / views[name]["file"]) as im:
            pic = im.convert("RGB")
            pic.thumbnail((1550, 680), Image.Resampling.LANCZOS)
            panels.append(pic)
    w, h = max(p.width for p in panels), max(p.height for p in panels)
    all_views = Image.new("RGB", (2*w, 2*h), (247, 247, 247))
    for i, pic in enumerate(panels):
        all_views.paste(pic, (i%2*w, i//2*h))
    all_views.save(out / "hair_borders_on_sheet.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sheet", type=Path)
    for name in VIEWS:
        p.add_argument("--"+name+"-img", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--style", choices=STYLES)
    p.add_argument("--height", type=float, help="身高（米）")
    p.add_argument("--seed", type=int)
    p.add_argument("--strands", "--count", type=int, help="含分叉段的总片数")
    p.add_argument("--options", type=Path, help="局部相机、避让椭球、分割标尺 JSON")
    p.add_argument("--replay", type=Path, help="由 hair_fit.json 参数重建，并复查 OBJ 指纹")
    p.add_argument("--strict", action="store_true", help="工程几何门禁未通过时返回2，保留报告")
    args = p.parse_args()
    try:
        return run(args)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
