"""Gemini V8: refit the lower mantle on the existing indexed hair lofts, in rest space."""
from __future__ import annotations

import numpy as np


# Order within each half follows _fan, _fluff, _temple and _inner in gemini_hair.
# X is the character's left. The glints and the last inner slip are asymmetric.
_BANKS = {
    "gh_waves_back": (5, 5),
    "gh_waves_side": (7, 7),
    "gh_waves_outer": (10, 11),
    "gh_waves_silk": (4, 4),
    "gh_waves_glints": (9, 9),
    "gh_face_locks": (3, 3),
}


def _ease(x, a, b):
    t = np.clip((x - a) / (b - a), 0., 1.)
    return t*t*(3. - 2.*t)


def _flow(t, keys):
    """Offsets along the released arc, with matching slopes between stations."""
    p = np.asarray(keys, float)
    u = np.clip(t, 0., 1.) * (len(p)-1)
    i = np.minimum(u.astype(int), len(p)-2)
    f = u-i
    m = np.gradient(p)
    return p[i] + f*(m[i] + f*((3.-2.*f)*(p[i+1]-p[i]) + (f-2.)*m[i] + (f-1.)*m[i+1]))


# Delta in outward reach, depth and height (mm), then roll (radians). The face
# is a separate plane. The inner folds open toward profile and curl back over the
# teardrop gaps instead of descending edge-on, parallel to the back of the sleeve.
_FOLDS = {
    "back": (
        ((0, 12, 4, -8, -11), (0, 8, 32, 21, 12), (0, 0, 3, -5, 6), .21),
        ((0, 5, -16, 24, 30, 7), (0, 13, 19, -10, 18, 20), (0, 0, 0, 6, 1, -7), -.36),
        ((0, 9, 17, 10, 4), (0, -4, 14, 44, 31), (0, 0, -7, -13, -4), .36),
        ((0, -7, -17, -9, 2), (0, 23, 36, 23, 14), (0, 0, 2, 9, 2), -.21),
        ((0, -4, -23, 2, 10), (0, 32, 46, 34, 20), (0, 1, -9, -22, -16), .55),
    ),
    "side": (
        ((0, 12, -5, -16, 30, 22), (0, 12, -5, 9, 25, 24), (0, 2, -8, 6, 15, 6), .31),
        ((0, 5, 15, 4, 14, 6), (0, -22, -24, -34, 1, 10), (0, 0, 7, 0, -18, -7), -.24),
        ((0, -2, 11, 5, -8), (0, 30, 37, 18, -14), (0, 1, -6, -14, -10), .52),
        ((0, -17, -12, 2, 12), (0, 23, 7, 8, -16), (0, 8, 10, -1, -14), -.34),
        ((0, -10, 2, 11, 31), (0, -25, -5, 42, 39), (0, 5, -4, -15, 11), -.21),
        ((0, -8, 15, 16, 4), (0, -15, -23, 5, 9), (0, 0, 7, 3, -11), .61),
        ((0, 21, 23, 2, 16), (0, 30, 51, 36, 23), (0, 0, 0, -8, 2), -.60),
    ),
    "outer": (
        ((0, -12, -6, -5, 30, 20), (0, -12, -26, 8, 37, 32), (0, 8, 1, -6, 16, 10), -.30),
        ((0, 1, 2, 9, 16), (0, -33, -39, -24, -22), (0, 5, 16, 14, 6), .21),
        ((0, -12, 4, 14, 5), (0, 26, 8, 16, 47), (0, 4, 1, -9, 4), -.40),
        ((0, -13, 8, 21, 22), (0, -27, -21, -2, 13), (0, 5, 5, -6, 20), .33),
        ((0, 11, 36, 15, -2), (0, -15, 1, 14, 24), (0, 0, 4, -7, 11), -.44),
        ((0, 0, -25, -6, 13), (0, 11, -12, -28, -10), (0, 5, 8, 4, -4), .46),
        ((0, 10, 16, 19, 4), (0, -8, -14, 1, 11), (0, 3, 3, 6, 7), .39),
        ((0, 0, -32, 2, 22, 11), (0, 21, 22, 17, 34, 54), (0, 0, -3, -9, -2, 6), .55),
        ((0, -8, -5, 12, 8), (0, 31, 57, 54, 33), (0, 6, 7, 9, 15), -.47),
        ((0, -8, -18, 20, -12), (0, -12, -28, 14, 38), (0, 6, -10, -16, 6), .42),
        ((0, 0, 22, 20, -2), (0, 10, 6, 51, 52), (0, 0, 5, -16, 6), -.43),
    ),
    "locks": (
        ((0, -3, -6, -9, -1), (0, -1, -1, 1, 2), (0, 0, 2, 8, 12), .17),
        ((0, 6, 5, -1, -6), (0, 0, -1, 3, 4), (0, -1, -6, -9, -17), -.13),
        ((0, -1, 1, 9, 10), (0, -5, -13, -17, -16), (0, 0, -2, -11, -20), .24),
    ),
}


def _unit(v):
    return v / np.maximum(1.e-9, np.linalg.norm(v, axis=-1, keepdims=True))


# Depth trim in mm at six equally spaced stations on the released arc.
# Index by (bank, lock within that half, sign of X); the two sides do not
# have the same parentage or over/under order. Zero is the default.
_PLANE = {
    ("back", 0, -1): (20, 5, 0, 14, 9, 3),
    ("back", 1, -1): (8, -5, 11, 24, 13, 2),
    ("back", 2, -1): (-2, 8, 17, 10, -1, 2),
    ("back", 3, -1): (9, 27, 23, 12, 2, -1),
    ("back", 4, -1): (-8, -13, -16, -27, -40, -26),
    ("back", 0, 1): (10, 28, 44, 28, 10, 0),
    ("back", 1, 1): (-44, -4, 6, 4, -5, -8),
    ("back", 2, 1): (-6, 13, 30, 15, -26, -21),
    ("back", 3, 1): (-24, -38, -18, -17, -3, 3),
    ("back", 4, 1): (-21, -23, -23, -27, -35, -24),
    ("side", 0, -1): (19, 15, 0, -6, 6, 10),
    ("side", 1, -1): (21, 0, -18, 14, -41, -30),
    ("side", 2, -1): (103, 87, 40, 16, 8, 9),
    ("side", 3, -1): (53, 62, 35, 35, 60, 58),
    ("side", 4, -1): (-14, 31, 47, 7, 4, 16),
    ("side", 5, -1): (1, -4, -8, -19, -26, -16),
    ("side", 6, -1): (0, -13, -16, -19, -7, 1),
    ("side", 0, 1): (-22, -4, 37, 19, 10, 4),
    ("side", 1, 1): (-43, -49, -23, 20, -16, -1),
    ("side", 2, 1): (96, 80, 43, 22, 24, 46),
    ("side", 3, 1): (51, 33, 19, 21, 53, 69),
    ("side", 4, 1): (-94, -14, 88, 27, -22, -25),
    ("side", 5, 1): (-15, -32, -31, -30, -28, -13),
    ("side", 6, 1): (-16, -35, -23, -8, -2, 2),
    ("outer", 0, -1): (-29, 71, 82, 34, 29, 31),
    ("outer", 1, -1): (-82, -8, -22, -53, -44, -40),
    ("outer", 2, -1): (-43, -6, 13, -6, -5, -3),
    ("outer", 3, -1): (-18, -31, -52, -33, -13, 0),
    ("outer", 4, -1): (8, 18, 16, -4, -13, -12),
    ("outer", 5, -1): (-24, -19, -37, -48, -40, -17),
    ("outer", 6, -1): (-6, -13, -16, -11, 4, 16),
    ("outer", 7, -1): (13, 8, -10, -33, -56, -42),
    ("outer", 8, -1): (14, 11, -5, -36, -25, 8),
    ("outer", 9, -1): (-34, -6, -30, -61, -51, -23),
    ("outer", 0, 1): (-19, 48, 33, -33, -28, -12),
    ("outer", 1, 1): (-25, 14, 14, -17, -14, -4),
    ("outer", 2, 1): (55, 11, 27, 76, 50, 19),
    ("outer", 3, 1): (21, 26, 19, 0, 9, 30),
    ("outer", 4, 1): (-47, -36, 4, 38, 23, 6),
    ("outer", 5, 1): (-22, -24, -19, -22, -29, -41),
    ("outer", 6, 1): (7, 21, 23, 8, 14, 35),
    ("outer", 7, 1): (-6, -4, -2, -1, 0, 0),
    ("outer", 8, 1): (4, 2, -2, -7, -7, -3),
    ("outer", 9, 1): (-3, 9, 1, -17, -9, 0),
    ("outer", 10, 1): (10, 14, 20, 29, 40, 52),
    ("silk", 0, -1): (42, 37, 17, 5, 0, -1),
    ("silk", 1, -1): (4, 8, 6, -18, -5, 35),
    ("silk", 2, -1): (3, 13, 25, 30, 26, 10),
    ("silk", 3, -1): (0, 17, 25, 19, 10, 3),
    ("silk", 0, 1): (33, 27, 12, 4, 0, -1),
    ("silk", 1, 1): (4, 12, 18, 4, -16, -17),
    ("silk", 2, 1): (-1, 3, 12, 20, 15, 4),
    ("silk", 3, 1): (15, 18, 2, 2, 1, 2),
    ("glints", 0, -1): (7, -8, -18, -10, -4, 1),
    ("glints", 1, -1): (23, 14, -7, -9, -5, 0),
    ("glints", 2, -1): (-45, -32, 2, 29, 31, 31),
    ("glints", 4, -1): (0, 0, 0, 2, 5, 8),
    ("glints", 5, -1): (19, 10, -4, -7, -4, 0),
    ("glints", 6, -1): (-1, -6, -15, -28, -33, -16),
    ("glints", 7, -1): (0, 8, 17, 23, 27, 21),
    ("glints", 0, 1): (42, 42, 18, 10, 2, 0),
    ("glints", 1, 1): (-71, -62, -32, -16, -16, -21),
    ("glints", 2, 1): (5, 13, 22, 27, 23, 14),
    ("glints", 3, 1): (18, 21, 0, -4, -4, -1),
    ("glints", 5, 1): (16, 14, 7, 1, 0, 0),
    ("glints", 6, 1): (1, 7, 14, 16, 6, 0),
    ("glints", 7, 1): (-4, -4, -1, 3, 12, 16),
    ("glints", 8, 1): (15, 5, -2, -12, 18, 17),
    ("glints", 3, -1): (0, 0, 0, -1, -3, -4),
    ("glints", 8, -1): (-6, -5, -3, -1, -1, -1),
}

# Thin branches use their original parent lock. Carry the fork along with the
# supporting ridge, even when the two curves have different roll or phase.
_FORKS = {
    "side": {2: ("outer", 0), 4: ("outer", 0)},
    "back": {4: ("outer", 9)},
    "outer": {3: ("side", 1), 4: ("outer", 0), 5: ("side", 0),
              8: ("side", 6), 10: ("outer", 9)},
    "silk": {0: ("back", 1), 3: ("outer", 1)},
    "glints": {0: ("outer", 1), 8: ("side", 6)},
}
_WISPS = {
    -1: {1: ("outer", 1), 2: ("side", 2), 3: ("outer", 2), 4: ("outer", 2),
         5: ("outer", 3), 6: ("outer", 0)},
    1: {1: ("outer", 2), 2: ("outer", 3), 3: ("outer", 3), 4: ("outer", 4),
        5: ("outer", 0), 7: ("outer", 7), 8: ("outer", 9)},
}


def _join(p, q, length, parent):
    raw, moved = parent
    seg = np.diff(raw, axis=0)
    f = np.clip(((p[0]-raw[:-1])*seg).sum(-1) / np.square(seg).sum(-1).clip(1.e-9), 0., 1.)
    near = raw[:-1] + seg*f[:,None]
    k = int(np.argmin(np.linalg.norm(near-p[0], axis=1)))
    anchor = moved[k] + f[k]*(moved[k+1]-moved[k])
    reach = np.clip(.60*length[-1], 106., 194.)
    q += (anchor-q[0])*_ease(length, reach, 0.)[:,None]


def _shoulder(q, layer, j, sign, t, release, body):
    # Shoulder lift. The two nape crossings leave the held head at different
    # heights. Stagger the bend, rather than pinching either strip to hide the X.
    roll = 0.
    volume = 0.
    if layer == "back" and j == 0:
        lift = _flow(t, (0., 8., 32., 38., 12., -6.))
        q[:,0] -= sign*release*_flow(t, (0., 17., 32., 22., 8., 1.))
        q[:,1] += release*lift
        fall = (0., -12., -19., -22., -19., -15.) if sign > 0 else (0., -6., -13., -5., -4., -9.)
        q[:,2] += release*_flow(t, fall)
        roll = -.20
    elif layer == "back" and j == 1:
        q[:,0] -= sign*release*body*_flow(t, (12., 25., 18., 6., 0., 0.))
        q[:,1] -= release*body*(19. if sign > 0 else 9.)
    elif layer == "side" and j == 3:
        # Head-to-shoulder roll, a second ridge, then an open return.
        q[:,0] += sign*release*_flow(t, (0., 4., 12., 6., -24., -14.))
        q[:,1] += release*_flow(t, (0., 48., 9., 0., -9., -30.) if sign > 0 else (0., 37., 28., 4., -18., -12.))
        q[:,2] += release*_flow(t, (0., 14., 10., 25., 20., -5.) if sign > 0 else (0., 6., -2., -9., -15., -9.))
        roll = .35
        volume = .20
    elif layer == "outer" and j == 1 and sign > 0:
        # Carry the lifted arch into profile as well as across the front.
        q[:,1] += release*_flow(t, (0., 23., 46., 69., 49., 13.))
        q[:,2] += release*_flow(t, (0., 1., 5., 19., 13., 0.))
        roll = -.43
        volume = .16
    elif layer == "outer" and j == 6:
        # The wide side-facing petal and its fine echo lead the eye back over
        # the shoulder, away from the bodice. Keep the lip broad through the turn.
        q[:,0] += sign*release*_flow(t, (0., 19., 35., 46., 47., 36.))
        q[:,1] += release*_flow(t, (0., 29., 62., 92., 74., 18.))
        q[:,2] += release*_flow(t, (0., 12., 7., -7., -29., -33.))
        roll = -.54
        volume = .31
    elif layer == "silk" and j == 1:
        q[:,1] += release*_flow(t, (0., -16., -43., -42., -18., 4.))
        q[:,0] += sign*release*_flow(t, (0., 8., 26., 23., 10., -3.))
    elif layer == "side" and j == 1:
        q[:,1] += release*body*_flow(t, (2., 10., 16., -8., 0., 0.))
        roll = .24
        volume = .10
    elif layer == "outer" and j == 0:
        q[:,1] -= release*body*_flow(t, (9., 17., 11., -1., 0., 0.))
        roll = .32
        volume = .13
    elif layer == "side" and j in (0, 5):
        volume = .13
        roll = -.21
    if layer == "side" and j == 4 and sign > 0:
        q[:,1] += _flow(t, (0., 50., 17., 3., 0., 0.))
    return roll, volume


def _sweep(points, sides, layer, j, sign, parent):
    rings = points[:-1].reshape(-1, sides, 3)
    p = np.vstack((rings.mean(axis=1), points[-1]))
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    top = np.r_[rings[:,:,2].max(axis=1), p[-1,2]]
    face = layer == "locks"
    # Leave the separate shoulder fitting to the caller and a guard ring below 1.42.
    hold = 1350. if face else 1412.
    start = np.searchsorted(-np.minimum.accumulate(top), -hold)
    if start >= len(p)-2:
        return
    t = np.maximum(length-length[start], 0.) / (length[-1]-length[start])
    release = _ease(top, hold, hold-(66. if face else 110.))
    x, y, z = p.T
    q = p.copy()
    # The standard rig spreads the middle of the fan *after* skinning. Keep
    # the waist opening, ease the very wide outer arches, then uncoil the tips.
    if not face:
        rim = _ease(abs(x), 141., 423.)
        reach = 89. if sign > 0 else 68.
        q[:,0] -= sign * rim * (reach + 24.*_ease(z, 1225., 1040.) - 50.*_ease(z, 940., 742.))
        q[:,1] += 19.*_ease(y, 240., 440.)*_ease(z, 1340., 920.)
        q[:,2] += 6.*_ease(z, 935., 723.)
    if layer in _FOLDS:
        dx, dy, dz, twist = _FOLDS[layer][j]
    else:
        twist = .14 if j%2 else -.13
        dx, dy, dz = (0, -4, 1, 11, 14), (0, 3, 11, 10, 6), (0, 1, -5, -3, 4)
    q += np.column_stack((sign*_flow(t, dx), _flow(t, dy), _flow(t, dz)))
    q = p + release[:,None]*(q-p)
    if parent and top[0] < hold-6.:
        _join(p, q, length, parent)
        # These low fork roots share a long guide, but their parent is already
        # turning away from it. Keep the root embedded on the inner return.
        if layer == "glints" and sign == 1 and j in (2, 3, 4):
            q[:,0] += (11., 19., 13.)[j-2]*_ease(length, 96., 0.)
    depth = _PLANE.get((layer, j, sign))
    if depth:
        ramp = _ease(length, 0., min(105., length[-1]*.36)) if parent else 1.
        q[:,1] += release*ramp*_flow(t, depth)
    if layer == "outer" and j == 7 and sign < 0:
        # Let the shoulder slip skim the side veil before the long S opens.
        d = length-length[start]
        turn = _ease(d, 0., 58.)*_ease(d, 141., 55.)
        q[:,0] -= 13.*turn
        q[:,1] += 5.*turn
    if layer == "outer" and j == 10:
        q -= _ease(length, 86., 0.)[:,None]*(5., 2., 0.)
    body = _ease(z, 1040., 1190.)
    roll, volume = _shoulder(q, layer, j, sign, t, release, body)
    # Local linear regression on the displacement, in mm of arc length.
    # Linear precision matters here: a box blur would hook the narrow tips.
    d = length[None,:] - length[:,None]
    w = np.exp(-.5*np.square(d / (8. if face else 18.)))
    d1, d2 = (w*d).sum(axis=1), (w*d*d).sum(axis=1)
    w *= d2[:,None] - d1[:,None]*d
    w /= w.sum(axis=1, keepdims=True)
    smooth = w @ (q-p) - (q-p)
    # Carry the fork exactly. Ease out the offset on both sides of the turn.
    smooth -= _ease(length, 68., 0.)[:,None]*smooth[0]
    smooth -= _ease(length[-1]-length, 68., 0.)[:,None]*smooth[-1]
    if start:
        smooth *= _ease(length-length[start], 0., 35.)[:,None]
    q += smooth
    # Rotate whole cross-sections onto the new tangents (shortest arc), then
    # roll through the bend. Leave the seam, taper, winding, UVs and weights alone.
    old = _unit(np.gradient(p, axis=0))[:-1,None]
    new = _unit(np.gradient(q, axis=0))[:-1,None]
    k = np.cross(old, new)
    r = rings - p[:-1,None]
    kr = np.cross(k, r)
    r = r + kr + np.cross(k, kr) / np.maximum(1.e-5, 1. + (old*new).sum(-1, keepdims=True))
    angle = sign*twist*np.sin(t[:-1]*np.pi*.92)*release[:-1]
    angle += sign*roll*body[:-1]*release[:-1]
    a = angle[:,None,None]
    r = r*np.cos(a) + np.cross(new, r)*np.sin(a) + new*np.sum(new*r, axis=-1, keepdims=True)*(1.-np.cos(a))
    width = 1. if face else (1.09 if layer in ("silk", "glints") else .96)
    scale = width + volume*body[:-1]
    target = q[:-1,None] + r*(1. + (scale-1.)*release[:-1])[:,None,None]
    free = top[:-1] < hold
    rings[free] = target[free]
    points[-1] = q[-1]
    return p, q


def _wash(source):
    from common import hairlook

    mat = source.copy()
    net = hairlook.Net(mat.node_tree)
    inputs = mat.node_tree.nodes["TOON"].inputs
    weight, rose, ice = net.sep(net.attr("v8_wave", "Vector"))
    for key, blue, pearl, pink in (
        ("Base", "#9592F4", "#A9D6FF", "#FCB8FF"),
        ("Shade", "#7775D4", "#7EAEF5", "#D68BED"),
        ("SpecColor", "#D0D8FF", "#C7F1FF", "#F8D6FF"),
        ("SpecShade", "#AEB2EF", "#A2D9FF", "#EBABF9"),
    ):
        slot = inputs[key]
        original = hairlook.Val(net, slot.links[0].from_socket)
        dye = net.mix(ice, net.mix(rose, blue, pink), pearl)
        net.put(slot, net.mix(weight, original, dye))
    return mat


def fit(ctx, objects):
    """After attach_v8_portrait, before Ctx.finish. Does not edit bones or shared shaders."""
    copies, report, strands, sources = {}, {}, {}, {}
    for obj in objects:
        name = obj.name
        if name not in _BANKS or obj.get("gemini_v8_waves"):
            continue
        me = obj.data
        if me.shape_keys or me.users != 1:
            raise ValueError("Expected an unshared, unkeyed hair loft: " + name)
        layer = name.rsplit("_", 1)[-1]
        ha = np.empty((len(me.vertices), 3), np.float32)
        me.attributes["ha"].data.foreach_get("vector", ha.ravel())
        bounds = np.r_[0, np.flatnonzero(np.diff(ha[:,1]))+1, len(ha)]
        right, left = _BANKS[name]
        if len(bounds) != right+left+1:
            raise ValueError("Unexpected hairlock order: " + name)
        xyz = np.empty_like(ha)
        me.vertices.foreach_get("co", xyz.ravel())
        p = xyz.astype(float) * 1000.
        for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            # ha.y is constant per lock; ha.x is constant per ring of the closed loft.
            m = int(np.flatnonzero(np.diff(ha[lo:hi,0]))[0])+1
            if m not in (6,11) or (hi-lo-1) % m:
                raise ValueError("Unexpected hair section: " + name)
            idx = (layer, i if i < right else i-right, -1 if i < right else 1)
            strands[idx] = p[lo:hi], m
        sources[obj] = xyz, p, ha, layer

    paths = {}

    def bend(key):
        if key not in paths:
            part, j, sign = key
            support = _FORKS.get(part, {}).get(j)
            if part == "glints":
                support = _WISPS[sign].get(j, support)
            up = (*support, sign) if support else None
            parent = bend(up) if up in strands else None
            paths[key] = _sweep(*strands[key], *key, parent)
        return paths[key]

    for key in strands:
        bend(key)
    for obj, (xyz, p, ha, layer) in sources.items():
        name = obj.name
        me = obj.data
        locked = xyz[:,2] >= (1.35 if layer == "locks" else 1.42)
        q = (p*.001).astype(np.float32)
        q[locked] = xyz[locked]
        me.vertices.foreach_set("co", q.ravel())
        me.update()
        # An opaque, strand-local glaze. Never alter the shared crown/fringe slots.
        z = p[:,2]
        u, seed, remaining = ha.T
        warmth = _ease(u, .39+.15*seed, .96)
        pearl = .46*_ease(z, 1390., 1130.)*_ease(z, 940., 1230.)
        pearl *= .44 + .56*np.sin(8.*u + seed*7.)**2
        coverage = _ease(xyz[:,2], 1.406, 1.252) * (.22 + .24*warmth)
        if layer == "locks":
            warmth = _ease(remaining, .162, .018)
            coverage *= .69*_ease(xyz[:,2], 1.35, 1.28)
        else:
            # Split the shoulder glaze into broad, staggered cool ridges and
            # lilac returns. A soft transverse falloff keeps the turning edge
            # readable; this is pigment, not a change to specular or opacity.
            arc = _ease(xyz[:,2], 1.406, 1.282) * _ease(z, 1000., 1210.)
            slope = np.clip((p[:,1]-125.) / 220., 0., 1.)
            glint = .5 + .5*np.sin(9.*u + 7.*seed - 1.4*slope)
            rim = np.empty(len(ha), np.float32)
            me.attributes["ph"].data.foreach_get("value", rim)
            ridge = _ease(abs(rim), 1.2, .17)
            pearl = np.clip(pearl + arc*(.12 + .35*ridge)*glint, 0., .78)
            warmth = warmth + arc*(1.-warmth)*(.12 + .29*(1.-glint) + .13*(1.-ridge))
            coverage += arc*(.13 + .085*ridge + .035*slope)
        data = np.column_stack((coverage, warmth, pearl)).astype(np.float32)
        data[locked] = 0.
        me.attributes.new("v8_wave", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", data.ravel())
        for slot in obj.material_slots:
            m = slot.material
            if m and m.name.startswith("GEMINI_HAIR_"):
                if m not in copies:
                    copies[m] = _wash(m)
                slot.material = copies[m]
        obj["gemini_v8_waves"] = 1
        report[name] = int(np.count_nonzero(np.any(xyz != q, axis=1)))
    return report
