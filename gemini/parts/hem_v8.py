"""R36 skirt drape, applied once to the R35 bind meshes before Ctx.finish.

Coordinates in mm. Keep the tail vent, bloomers, chain and the two separate
plies of every skirt piece. The pinned corner of each train and its own
pendant follow the same transform; no change to the shared waist threads.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _ease(t, a, b):
    x = np.clip((t - a) / (b - a), 0., 1.)
    return x*x*(3. - 2.*x)


def _drape(name, p):
    # Local gravity field shared by the front apron and the three overlapping
    # ruffles. Leave the seam under the V and the tail-facing notch alone.
    x, y, z = p.T.copy()
    y += 10.
    a = np.arctan2(x, -y)
    radius = np.hypot(x, y)
    side = np.abs(a)
    gate = _ease(z, 1023., 967.)*_ease(side, 2.57, 1.87)
    front = _ease(side, 1.78, .28)
    # Keep a soft column of free space above the fixed under-shorts. The
    # inside lace is only a few mm away at its seam; the free lips can hang.
    depth = np.clip(1017. - z, 0., 137.)
    limit = 1. / np.hypot(np.sin(a)/(125. + .37*depth), np.cos(a)/(93. + .24*depth))
    free = _ease(radius - limit, 6., 59.)
    fall = _ease(z, 1030., 906.)
    angle = a + .045*np.sin(4.*a + .014*z)
    folds = 2.8*np.sin(7.*angle + .013*z) + 1.4*np.sin(12.*angle - .012*z)
    ripple = 4.4*np.sin(3.*a + .72) + 3.2*np.cos(6.*angle - .26) + 1.9*np.sin(10.*angle + .45)
    # The apron, upper lip and the exposed lower flounces need different
    # amounts of release. Keep their hems running at differing inclinations.
    if name == "sk_front_eclipse":
        down = 17. + 16.*fall + .70*ripple - 3.*np.sin(a*2.)
        take = 8. + 19.*front + 4.*fall - folds - 10.*_ease(z, 913., 884.)
        # Soften the sharp rise at the slit between the two
        # gold sides, leaving both strips and the diagonal inlay continuous.
        # R35 _front has 73 rows of 121 points, including both seams.
        if len(p) != 73 * 121:
            raise ValueError("Unexpected R35 front apron topology")
        u = (np.arange(len(p)) % 121) / 120.
        notch = np.maximum(0., 1. - np.abs(u - .40)/.105)
        down += 18.*notch**1.08*_ease(z, 985., 930.)
    elif name == "sk_flounce_organza":
        down = 23. + 9.*fall + ripple + 2.*np.sin(15.*angle)
        take = 10. + 8.*front - folds
    elif name == "sk_flounce_petal":
        down = 22. + 3.*fall + ripple + 3.*np.sin(12.*angle + .9)
        take = 10. + 6.*front - 1.15*folds + 4.*_ease(z, 921., 955.)
    else:
        down = 17. + ripple + 4.5*np.cos(9.*angle + .53)
        take = 11. + 5.*front - folds
    # Align the top attachment to the short illustrated skirt. Keep the
    # descending tangent at the lip without dragging the entire skirt down.
    dr = gate*free*take*.70
    p[:, 0] -= dr*np.sin(a)
    p[:, 1] += dr*np.cos(a)
    hem = (.39 if name == "sk_front_eclipse" else .24)
    # Take up the ease at the top, keep the descending lip and scallops.
    tuck = _ease(z, 1015., 948.) * _ease(side, 2.57, 1.87)
    p[:, 2] += 12.*tuck - gate*(.16 + .84*free)*down*hem
    # Dress the roll over the fitted hem while retaining the original wave and seam.
    if name == "sk_flounce_lace":
        p[:, 2] -= _ease(z, 924., 867.) * (6.8 + 4.5 * _ease(side, .55, 1.49))


def _band(p):
    # Ease the lower edge around the sides; a shallow, rounded rise at the
    # split replaces the straight horizontal cut into the white gather.
    x, y, z = p.T.copy()
    a = np.arctan2(x, -10. - y)
    side = np.abs(a)
    arc = _ease(side, .81, 1.35)*_ease(side, 2.03, 1.63)
    bottom = _ease(z, 1080., 1053.)
    rise = np.exp(-((side - 1.61)/.14)**2)
    flare = arc*bottom*(6.5 - 2.4*rise)
    p[:, 0] += flare*np.sin(a)
    p[:, 1] -= flare*np.cos(a)
    p[:, 2] -= arc*bottom*(8.8 - 6.2*rise)


def _train(p, narrow):
    # Ease the overhang inward, not across the legs. Keep the decorated
    # last few rows rigid with the stars, wire collars and bezels.
    x, y, z = p.T.copy()
    t = _ease(z, 939., 601. if narrow else 785.)
    p[:, 0] -= np.sign(x)*t*(2.2 if narrow else 3.5)
    p[:, 1] -= t*(5. if narrow else 7.)


def _update(mesh, before, p):
    # Report only actual float32 vertex changes, not sub-ulp displacements.
    coords = (p*.001).astype(np.float32)
    changed = np.flatnonzero(np.any(before != coords.astype(float)*1000., axis=1))
    if not len(changed):
        return 0
    mesh.vertices.foreach_set("co", coords.ravel())
    mesh.update()
    # A pre-bound test receiver has these already; a cold build will write
    # them from the fitted geometry in Ctx.finish. Preserve unselected wires.
    rest, rn = mesh.attributes.get("rest"), mesh.attributes.get("rn")
    if rest and rn:
        for i in changed.tolist():
            rest.data[i].vector = mesh.vertices[i].co
            rn.data[i].vector = mesh.vertices[i].normal
    return int(len(changed))


def fit(ctx, objects) -> dict:
    """Drape the existing R35 shell, preserving skin groups, UVs and slots."""
    items = objects.values() if isinstance(objects, Mapping) else objects
    parts = {}
    for o in items:
        n = o.name
        if not (n in ("sk_front_eclipse", "sk_V_band", "sk_astral_thread") or n.startswith((
                "sk_flounce_", "sk_swallow.", "sk_comet.", "sk_star_swallow.", "sk_star_comet_"))):
            continue
        mesh = o.data
        if mesh.users != 1 or mesh.shape_keys:
            raise ValueError("Expected an unshared unkeyed skirt surface: " + n)
        coords = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", coords.ravel())
        before = coords.astype(float)*1000.
        p = before.copy()
        if n == "sk_V_band":
            _band(p)
        elif n == "sk_front_eclipse" or n.startswith("sk_flounce_"):
            outside, inside = np.split(p, 2)
            rest = .5*(outside + inside)
            mid = rest.copy()
            _drape(n, mid)
            outside += mid - rest
            inside += mid - rest
        elif n == "sk_astral_thread":
            if len(p) != 108:
                raise ValueError("Unexpected R35 wire islands")
            for start in (0, 36):
                _train(p[start:start + 12], False)
                _train(p[start + 12:start + 36], True)
        else:
            _train(p, "comet" in n)
        parts[n] = _update(mesh, before, p)
    return {"parts": parts, "vertices": sum(parts.values())}
