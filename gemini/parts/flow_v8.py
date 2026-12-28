"""Recomb the R35 nape and both falls, preserving the original lofts, UVs and chains."""
from __future__ import annotations

import numpy as np


_BANK = {
    "gh_waves_back": "b", "gh_waves_side": "s", "gh_waves_outer": "o",
    "gh_waves_silk": "k", "gh_waves_glints": "g",
}

# Ring stations on the indexed R35 lofts: (row, dx, dy, dz) in mm.
_STATIONS = {
    # Nape: one high, one lower return; the translucent backing fans out below both.
    "b0": (
        (19, 0, 0, 0), (34, 4, 20, 0), (49, 16, 26, -4), (59, 27, 30, -17),
        (74, 15, 16, -15), (91, 0, 0, 0),
    ),
    "b5": (
        (17, 0, 0, 0), (35, 9, 37, -3), (48, 14, 49, -4), (59, 2, 35, -2),
        (72, -17, 4, -8), (90, -6, 1, 0), (105, 0, 0, 0),
    ),
    "b1": (
        (0, 0, 0, 0), (16, 1, 0, 0), (24, 7, 0, 0), (34, 5, 0, 0),
        (46, 0, 0, 0),
    ),
    "b6": (
        (58, 0, 0, 0), (76, 11, 3, 0), (86, 28, 4, 0), (98, 28, 4, 0),
        (111, 30, 4, -4), (129, 35, 1, -5),
    ),
    "b2": (
        (6, 0, 0, 0), (23, 8, 9, -2), (41, 4, -7, -2), (57, -3, -8, 0),
        (70, -5, 3, 0), (109, 0, 0, 0),
    ),
    "b7": (
        (6, 0, 0, 0), (23, -8, 9, -2), (41, -9, -6, -2), (57, -24, 9, 0),
        (70, -21, 13, -5), (109, 2, -8, -4),
    ),
    "b3": (
        (6, 0, 0, 0), (27, -6, 21, -4), (47, -1, 32, -4), (60, 5, 41, -9),
        (81, -12, 37, -8), (109, -20, 38, -8),
    ),
    "b8": (
        (6, 0, 0, 0), (27, 6, 23, -1), (47, 1, 32, -3), (60, -5, 38, -5),
        (81, 12, 33, -5), (109, 18, 26, -6),
    ),
    "s3": (
        (0, 0, 0, 0), (11, -8, 41, -2), (18, -17, 49, -3), (27, -12, 38, -3),
        (42, 0, 5, 1), (58, 0, 0, 0),
    ),
    "s10": (
        (0, 0, 0, 0), (11, 8, 42, -1), (18, 18, 49, -4), (27, 11, 36, -4),
        (40, 0, 5, 1), (58, 0, 0, 0),
    ),
    # Shoulder and the two ridges visible in the back three-quarter view.
    "o0": (
        (7, 0, 0, 0), (19, -7, 20, -1), (30, -9, 23, -4), (46, 0, 4, -2),
        (57, 0, 0, 0), (70, 0, 0, 0), (83, 33, 5, 0), (96, 70, -5, -4),
        (109, 46, -3, -7), (129, 26, 0, -4),
    ),
    "o10": (
        (7, 0, 0, 0), (19, 7, 21, -2), (30, 9, 25, -2), (46, 0, 3, -1),
        (57, 0, 0, 0), (73, 0, 11, 0), (84, -27, 22, -1), (99, -51, 22, -4),
        (110, -40, 18, -4), (129, -18, 9, -5),
    ),
    "o1": (
        (15, 0, 0, 0), (25, 3, -11, 0), (33, 4, -14, -1), (44, -4, -14, -3),
        (59, 0, 0, 0),
    ),
    "o11": (
        (8, 0, 0, 0), (21, -4, -16, 1), (36, -3, -10, 0), (49, -1, -5, 0),
        (59, 0, 0, 0),
    ),
    "o2": ((0, 0, 0, 0), (19, -5, 8, 1), (38, 0, 0, 0),),
    "o12": (
        (0, 0, 0, 0), (9, 6, -7, 2), (20, 11, 12, 2), (31, 5, 10, -1),
        (43, 0, 0, 0),
    ),
    "s5": ((0, 0, 0, 0), (109, 0, 0, 0),),
    "s12": ((0, 0, 0, 0), (109, 0, 0, 0),),
    "k1": (
        (0, 0, 0, 0), (15, 3, 12, 1), (32, -3, 19, -3), (57, -1, 13, -2),
        (67, 0, 0, 1),
    ),
    "k5": ((0, 0, 0, 0), (17, -3, -5, 1), (42, 6, -13, -2), (67, 4, -5, -2),),
    # Character left: neighbouring banks turn to either side of the palm.
    "s7": (
        (57, 0, 0, 0), (69, 15, 9, -3), (76, 40, 13, 1), (83, 51, 15, 2),
        (95, 20, 12, 0), (109, 9, 3, -5), (129, 3, 1, -3),
    ),
    "s8": (
        (66, 0, 0, 0), (76, 5, 4, 2), (88, 23, 2, 0), (103, 25, 2, -3),
        (118, 21, 4, -6), (129, 21, 4, -2),
    ),
    "s11": (
        (14, 0, 0, 0), (32, 24, -4, 1), (44, 56, 6, -1), (58, 63, 14, -8),
        (81, 51, 9, -13), (97, 42, 5, -16),
    ),
    "o13": (
        (38, 0, 0, 0), (53, 7, 4, 10), (66, 22, 0, 8), (80, 13, 5, 3),
        (97, 5, 6, 2),
    ),
    "o14": (
        (0, 0, 0, 0), (13, 28, -15, 2), (24, 57, -33, 0), (41, 37, -31, 0),
        (60, 14, -11, 0), (82, 13, -4, -1), (97, 12, 0, -2),
    ),
    "o17": ((38, 0, 0, 0), (54, -3, 1, -1), (75, -3, 0, -1), (105, -5, 0, 0),),
    "b9": (
        (12, 0, 0, 0), (28, -15, 10, 0), (43, -47, 24, -3), (54, -60, 31, -6),
        (70, -61, 36, -9), (97, -63, 44, -10),
    ),
    "g11": (
        (0, 0, 0, 0), (20, 7, 1, 3), (31, 14, 0, 2), (51, 25, -4, -4),
        (67, 20, -4, -1),
    ),
    "g12": ((0, 21, 4, 8), (26, 40, 1, 0), (50, 29, -3, -3), (67, 19, 0, -4),),
    "g13": ((0, 36, -28, 1), (22, 27, -11, 1), (53, 11, -5, 0), (67, 9, 0, 0),),
    "g14": (
        (0, -10, 15, 0), (17, -41, 1, -10), (31, -45, -1, -11), (47, -37, -2, -5),
        (67, -29, 3, 1),
    ),
    "g17": (
        (12, 0, 0, 0), (32, 12, -18, 2), (46, 14, -19, 2), (61, 12, -18, -1),
        (71, 11, -18, -2),
    ),
    # Character right: the lower fan has different parents and a lower crest.
    "s0": (
        (63, 0, 0, 0), (78, 8, -4, 1), (94, 32, 5, -1), (108, 21, 4, -8),
        (129, -2, 0, -6),
    ),
    "s1": (
        (71, 0, 0, 0), (84, 20, 18, -1), (94, 33, 47, -3), (109, 39, 45, -4),
        (129, 21, 35, -6),
    ),
    "s2": ((57, 0, 0, 0), (74, -11, 0, 2), (89, -12, 0, 7), (97, -9, 0, 4),),
    "s4": (
        (22, 0, 0, 0), (40, -41, -13, 1), (57, -43, -21, -3), (75, -37, -17, -4),
        (97, -24, -8, -5),
    ),
    "o3": (
        (18, 0, 0, 0), (29, -13, -21, 0), (44, -38, -6, -2), (55, -24, 2, 0),
        (69, -5, 0, -1), (97, 0, 0, 0),
    ),
    "o4": (
        (0, 0, 0, 0), (17, -7, 18, -6), (35, -9, 51, -5), (54, -8, 63, -5),
        (72, 7, 43, -2), (97, 12, 28, -2),
    ),
    "o5": (
        (16, 0, 0, 0), (32, 6, 7, 0), (46, 0, 2, -1), (62, 0, 0, -1),
        (97, 0, 0, 0),
    ),
    "o7": ((0, 0, 0, 0), (105, 0, 0, 0),),
    "o8": (
        (12, 0, 0, 0), (39, -3, 13, -3), (51, -3, 8, -3), (66, -2, 4, 0),
        (99, 0, 0, 0),
    ),
    "o9": (
        (30, 0, 0, 0), (51, 15, 3, 0), (66, 18, 5, -5), (78, 9, 9, -3),
        (101, 9, 10, -4),
    ),
    "b4": ((0, 0, 0, 0), (97, 0, 0, 0),),
    "g5": ((0, -6, -4, -2), (18, -18, -2, -2), (38, -7, 2, 2), (67, 0, 0, 0),),
    "g6": (
        (0, 0, 0, 0), (13, 36, 2, 0), (26, 52, 0, -7), (47, 28, 0, -6),
        (67, 21, 0, 0),
    ),
}


def _offset(path, stations):
    """Cubic Hermite displacement over physical arc length; zero slope at both joins."""
    index, *xyz = np.asarray(stations, dtype=float).T
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    u = s[index.astype(int)]
    p = np.column_stack(xyz)
    slopes = np.gradient(p, u, axis=0)
    slopes[0] = slopes[-1] = 0.
    i = np.clip(np.searchsorted(u, s)-1, 0, len(u)-2)
    h = (u[i+1]-u[i])[:,None]
    t = np.clip((s-u[i])[:,None] / h, 0., 1.)
    return (p[i] + t*t*(3.-2.*t)*(p[i+1]-p[i])
            + t*(1.-t)*h*((1.-t)*slopes[i]-t*slopes[i+1]))


def _ease(x,a,b):
    f = np.clip((x-a)/(b-a),0.,1.)
    return f*f*(3.-2.*f)


def _unit(x):
    return x / np.maximum(1.e-9, np.linalg.norm(x, axis=1, keepdims=True))


# Below the hair cap, bridge the gaps between oblique leaves by staggering
# their depth. The backing locks carry the waist volume, not the open curls
# over the hands. Values are (inward reach, depth, width gain, depth gain);
# reach and depth in mm, gains relative to the existing loft.
_MANTLE = (
    (("b2",),           (1570, 1510, 1450, 1370), (0,  12, .02, .28)),
    (("b7",),           (1570, 1510, 1450, 1370), (0,   0, .03, .22)),
    (("b0",),           (1570, 1510, 1450, 1360), (0,   0, .00, .09)),
    (("b5",),           (1570, 1510, 1450, 1350), (0, -16, .02, .12)),
    (("o0",),           (1560, 1500, 1450, 1345), (0,  -4, .00, .18)),
    (("o10",),          (1560, 1500, 1450, 1345), (0,  -1, .00, .20)),
    (("b3", "b8"),      (1560, 1500, 1440, 1325), (0,  -5, .07, .22)),
    (("s5",),           (1540, 1470, 1370, 1265), (0,  -3, .09, .30)),
    (("s12",),          (1540, 1470, 1370, 1265), (0, -10, .10, .39)),
    (("s6",),           (1290, 1190, 1130, 1025), (0,  -7, .09, .32)),
    (("s13",),          (1290, 1190, 1130, 1025), (0,  -5, .11, .34)),
    (("o7",),           (1400, 1230, 1120,  991), (25, -28, .42, .58)),
    (("o17",),          (1400, 1230, 1120,  991), (25,  -9, .42, .54)),
    (("o20",),          (1340, 1210, 1170, 1020), (23,  0, .08, .12)),
    (("b1", "b6"),      (1335, 1170, 1100,  975), (39, -6, .20, .20)),
    (("k0", "k4"),      (1335, 1170, 1130,  975), (39, -6, .05, .02)),
    (("b4", "b9"),      (1340, 1130, 1070,  975), (40,  2, .42, .32)),
    (("o9", "o19"),     (1340, 1210, 1130, 1000), (24,  0, .30, .20)),
    (("s0", "s7"),      (1370, 1210, 1110,  985), (11,  2, .10, .07)),
)


def _volume(key, line, strength):
    for keys, (top, crest, fall, end), (reach, depth, wide, thick) in _MANTLE:
        if key in keys:
            z = line[:,2]
            a = strength*_ease(z, top, crest)*_ease(z, end, fall)
            dx = -np.sign(line[-1,0])*reach
            return a[:,None]*(dx, depth, 0.), a[:-1,None]*(wide, thick, wide)
    return 0., 0.


def _comb(v, m, key, strength):
    rings = v[:-1].reshape(-1, m, 3)
    line = np.vstack((rings.mean(1), v[-1]))
    fitted = key in _STATIONS
    off = _offset(line, _STATIONS[key]) if fitted else np.zeros_like(line)
    extra, gain = _volume(key, line + off, strength)
    moved = line + off + extra
    # Shortest rotation aligns each ring without changing the painted seam.
    a = _unit(np.gradient(line, axis=0))[:-1,None]
    b = _unit(np.gradient(moved, axis=0))[:-1,None]
    axis = np.cross(a,b)
    r = rings-line[:-1,None]
    k = np.cross(axis,r)
    rotated = r + k + np.cross(axis,k) / np.maximum(1.e-6, 1.+np.sum(a*b,axis=2,keepdims=True))
    # The inner edge of this specific hook used to travel backwards at rows
    # 63–67. Give it room to turn, without moving or clipping the end vertex.
    if key == "o17":
        u = np.arange(len(rings))
        rotated *= (1.-.18*_ease(u,47,61)*_ease(u,83,67))[:,None,None]
    if not np.isscalar(gain):
        rotated *= 1. + gain[:,None,:]
    rings[:] = rotated + moved[:-1,None]
    v[-1] = moved[-1]
    if not fitted:
        return
    # Fair each longitudinal rail, not just its centreline. Local linear fits keep
    # a constant slope even near the taper and do not round off the tip.
    u = np.arange(len(line), dtype=float)
    d = u[:,None] - u[None,:]
    spread = 3.9 if key in {"o17", "o8", "o2", "o7", "b9"} else 2.5
    w = np.exp(-.5*(d / spread)**2)
    m1 = (w*d).sum(axis=1); m2 = (w*d*d).sum(axis=1)
    w *= m2[:,None]-m1[:,None]*d
    w /= w.sum(axis=1,keepdims=True)
    rails = np.concatenate((rings, np.broadcast_to(v[-1],(1,m,3))))
    smooth = (w @ rails.reshape(len(line),-1)).reshape(rails.shape)
    amt = _ease(u, 0., 5.) * _ease(u[-1]-u, 0., 5.)
    amt *= _ease(line[:,2], 1580., 1440.)
    rings += amt[:-1,None,None]*(smooth[:-1]-rings)


def fit(ctx, objects, strength=1.):
    """Apply once after R35, before Ctx.finish. Strength 0 keeps the C36
    comb; 1 adds full shoulder and waist volume. Always start on fresh R35.
    """
    strength = float(strength)
    if not 0. <= strength <= 1.:
        raise ValueError("Mantle strength must be in [0, 1]")
    report = {}
    for obj in objects:
        if obj.name not in _BANK or obj.get("gemini_v8_flow"):
            continue
        me = obj.data
        if me.shape_keys or me.users != 1:
            raise ValueError("Expected a single-user R35 hair loft: " + obj.name)
        xyz = np.empty((len(me.vertices),3),np.float32)
        ha = np.empty_like(xyz)
        me.vertices.foreach_get("co", xyz.ravel())
        me.attributes["ha"].data.foreach_get("vector", ha.ravel())
        p = xyz.astype(float)*1000.
        # ha.y identifies each loft, ha.x each closed section before its tip.
        ends = np.r_[0, np.flatnonzero(np.diff(ha[:,1]))+1, len(ha)]
        for i,(a,b) in enumerate(zip(ends[:-1], ends[1:])):
            key = _BANK[obj.name] + str(i)
            if key not in _STATIONS and (not strength or not any(key in row[0] for row in _MANTLE)):
                continue
            m = int(np.flatnonzero(np.diff(ha[a:b,0]))[0])+1
            if m not in (6,11) or (b-a-1)%m:
                raise ValueError("Unexpected hair cross section: " + key)
            _comb(p[a:b], m, key, strength)
        if not np.isfinite(p).all():
            raise ValueError("Invalid R35 hair coordinates: " + obj.name)
        q = (p*.001).astype(np.float32)
        me.vertices.foreach_set("co", q.ravel())
        me.update()
        report[obj.name] = int(np.count_nonzero(np.any(q != xyz,axis=1)))
        obj["gemini_v8_flow"] = 1
        obj["gemini_v8_mantle"] = strength
    return report
