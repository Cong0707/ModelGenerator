"""Drive the optical layers and raised liner against the same open-eye surface."""
from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    import bpy
    import numpy as np

    from common import face_v8 as face
    from common.design import section
    from common.posekeys_v8 import morph

    _MOTION = section("eyemotion_v8")
    _LIMITS = _MOTION["limits"]
    _OPTICS = ("eye", "iris", "cornea", "eye_shadow")
    _INK = ("eyeline", "lowerline", "outer_return", "crease")
    _INK += tuple(f"lash_{i}" for i, _ in enumerate(face._tuft_positions(False), 1))
    _INK += tuple(f"lower_lash_{i}" for i, _ in enumerate(face._tuft_positions(True), 1))
    _LOOK = ("LookLeft", "LookRight")
    _SHUT = ("Blink", "SmileBlink")


    def glint_visibility(offered, side):
        """The lid covers the high reflection before the lower pin; winks are unilateral."""
        values = {"Main": [], "Accent": []}
        for entry in offered:
            state = entry.state
            shut = state.shut(side)
            for name, start in (("Main", .08), ("Accent", .24)):
                u = min(1., max(0., (shut-start) / (.999-start)))
                values[name].append(state.highlight * (1. - u*u*(3.-2.*u)))
        return values


    def _weights(state, side):
        # Positive X is anatomical left. A wink must not pull the other side.
        b = state.shut(side)
        if b >= .999:
            return {"SmileBlink" if state.mouth != "neutral" else "Blink": 1.}
        gx = state.gaze_x + (state.gaze_xl if side > 0 else state.gaze_xr)
        down = max(0., -state.gaze_y / _LIMITS["down"])
        pressed = state.brow_angle < 0.
        return {
            "Wide": state.wide / _LIMITS["wide"],
            "SmileLift": state.squint / _LIMITS["squint"] * (1. - .55 * down),
            "Focus": b / _LIMITS["focus"] if pressed else 0.,
            "Heavy": 0. if pressed else b / _LIMITS["heavy"],
            "Downcast": down,
            "LookLeft": max(0., gx / _LIMITS["look"]),
            "LookRight": max(0., -gx / _LIMITS["look"]),
        }


    def _channels(offered, side):
        # The first expression is already sculpted into Basis, including its gaze.
        samples = [{}] + [_weights(e.state, side) for e in offered[1:]]
        return {k: [s.get(k, 0.) for s in samples] for k in dict.fromkeys(k for s in samples for k in s)}


    def _read(obj):
        xyz = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
        obj.data.vertices.foreach_get("co", xyz.ravel())
        return xyz.astype(float)


    def _bounds(t):
        return face.lid_bounds(t, 1)


    def _seam(t, pose):
        """The two lash roots meet on the same smooth stroke, including its wing."""
        u = np.clip(t, -1., 1.)
        wing = np.maximum(0., t - 1.)
        centre, slope, arch, tilt, wing_slope, bend = _MOTION["seams_mm"][pose]
        mm = centre + slope*u + (arch + tilt*u)*(1. - u*u)
        mm += wing_slope*wing + bend*wing**2
        return face.EYE_Z + .001*mm


    def _travel(t, pose):
        """Lower and upper free-margin travel, measured from the actual open curves."""
        u = np.clip(t, -1., 1.)
        bell = .001 * (1. - u*u)
        lo, lo_slope, hi, hi_slope = _MOTION["travel_mm"][pose]
        return (lo + lo_slope*u)*bell, (hi + hi_slope*u)*bell


    def _optic_target(xyz, kind, side, pose, skin, gap):
        """One continuous warp for the cut sclera, concave iris, cap and shade."""
        x, _, z = xyz.T
        t = (side*x - face.LID_X) / face.EYE_HALF
        lo, hi = _bounds(t)
        v = np.clip((z - lo) / np.maximum(hi - lo, 1.e-9), 0., 1.)
        # Recover the sweep parameter from row starts, not float32 Z: the last
        # few canthal columns are narrower than a hundred coordinate increments.
        row = np.r_[0, np.cumsum(np.diff(x) < 0.)]
        row = row / row[-1]
        if kind == "eye_shadow":
            row = face.SHADOW_STRIP[0] + face.SHADOW_STRIP[1]*row
        if pose in _SHUT:
            # Fold all four layers into a narrow, non-degenerate interval behind
            # the welded head. No opaque/transparent swap, no residual side glint.
            z = _seam(t, pose) + .00042*(row - .5)
            # Nest the closed sheets in disjoint pockets. Compression alone
            # inverts the overlay when its upper edge sweeps across the bowl.
            pocket = {"eye": 1.94, "iris": 1.68, "eye_shadow": 1.42, "cornea": 1.16}
            y = skin(x, z) + .001*pocket[kind] - .00004*np.tanh(gap/.002)
            return np.column_stack((x, y, z))
        cx = side*(face.EYE_X - face.IRIS_INSET)
        if pose in _LOOK:
            # Preserve the canthi and the full central translation. The aperture
            # in the white follows the same warp as the limbus, also in profile.
            dx = side*(x - cx)
            radius = face.EYE_HALF + np.sign(dx)*(face.LID_X - abs(cx))
            shift = _MOTION["gaze_shift"] * (1 if pose == "LookLeft" else -1)
            x = x + shift*(1. - (np.abs(dx)/radius)**2.65)
            bottom, top = _bounds((side*x - face.LID_X) / face.EYE_HALF)
            z = (bottom+top)*.5 + (v-.5)*np.maximum(top-bottom, .00014)
        else:
            lower, upper = _travel(t, pose)
            # Ease in from both margins to keep pupils round in half-lidded poses.
            z = z + lower*(1. - v)**2.4 + upper*v**2.4
            if pose == "Downcast":
                z = z - _MOTION["downcast_drop"]*(4.*v*(1. - v))*(1. - t*t)
            elif pose == "Wide":
                # The startled pupil contracts, without touching the limbus or UVs.
                a = .15*np.clip((.57 - face.iris_r2(x, z))/.35, 0., 1.)
                x, z = x + a*(cx - x), z + a*(face.EYE_Z - z)
        if kind in ("eye", "eye_shadow"):
            # End columns resolve the entire control grid, also during gaze.
            end = (hi-lo) < .00014
            z = np.where(end, (hi+lo)*.5 + .00014*(row-.5), z)
        # Keep the measured layer separation on the curved, recessed skin carrier.
        return np.column_stack((x, skin(x, z) - gap, z))


    def _ink_target(xyz, kind, side, pose, skin, gap):
        x, _, z = xyz.T
        t = (side*x - face.LID_X) / face.EYE_HALF
        lo, hi = _bounds(t)
        shut = pose in _SHUT
        if not shut:
            lower, upper = _travel(t, pose)
        if kind == "eyeline":
            if shut:
                # Liner ribbons have front and rear skins with corresponding rows.
                # Keep the painted taper and slight flare of the temporal brush.
                rows = z.reshape(2, face.BAND_ROWS, -1)
                height = (rows - rows[:, :1, :]).reshape(-1)
                scale = _MOTION.get("closed_band_scale", .52)
                z = _seam(t, pose) + scale*height - _MOTION["eyeline_drop"]*(1. - np.minimum(1., t*t))
            else:
                z = z + upper
        elif kind == "lowerline":
            z = _seam(t, pose) + .41*(z - lo) if shut else z + lower
        elif kind == "outer_return":
            # Keep this hook connected both to the lower stroke and to the wing.
            if shut:
                rows = z.reshape(2, face.BAND_ROWS, -1)
                height = (rows - rows[:, :1, :]).reshape(-1)
                k = (t - t.min()) / np.ptp(t)
                z = _seam(t, pose) + .44*height - _MOTION["return_drop"]*np.sin(np.pi*k)
            else:
                z = z + lower
        elif kind == "crease":
            if shut:
                rows = z.reshape(face.BAND_ROWS, -1)
                middle = face.BAND_ROWS // 2
                delta = (rows - rows[middle]).reshape(-1)
                offset, tilt = _MOTION["closed_crease"]
                z = _seam(t, pose) + offset + tilt*t + .58*delta
            else:
                z = z + (.8 if pose == "Wide" else .52)*upper
        else:
            # Tuft centres (not their outstretched tips) ride the lash roots.
            is_lower = kind.startswith("lower_")
            index = int(kind.rsplit("_", 1)[1])-1
            centre = face._tuft_positions(is_lower)[index]
            if shut:
                if is_lower:
                    bottom, _ = _bounds(centre)
                    z = _seam(t, pose) + .88*(z - bottom)
                else:
                    _, root, brush = face._tuft_root(index, face._upper_profile())
                    row = face._LASH["upper_tufts_mm"][index]
                    lift = .56*(z-root)
                    if len(row) > 6:
                        # A comb can fan down on closure. Reuse exactly the same
                        # swept cross-sections, including their sewn back faces.
                        dx, dz = row[6]
                        tx, tz, _, _ = face._tuft_curve(centre, dx*.001, dz*.001, row[3]*.001, 1)
                        x = side*np.r_[tx.ravel(), tx.ravel()]
                        t = (side*x - face.LID_X) / face.EYE_HALF
                        lift = np.r_[tz.ravel(), tz.ravel()]
                    z = _seam(t, pose) + .35*brush + lift
            else:
                z = z + _travel(centre, pose)[0 if is_lower else 1]
        return np.column_stack((x, skin(x, z) - gap, z))


    def _seat(xyz, skin, gap, strokes, offered):
        # Linear combinations of gaze and eyelid travel miss the curved seat.
        # Correct depth only, without re-cutting the opening or touching UVs.
        for i, expression in enumerate(offered):
            active = [(w[i], d) for w, d in strokes if w[i]]
            if not active or (len(active) == 1 and active[0][0] == 1.):
                continue
            mix = xyz + sum(a*d for a, d in active)
            delta = skin(mix[:, 0], mix[:, 2]) - gap - mix[:, 1]
            if np.max(np.abs(delta)) < .00004:
                continue
            corrected = xyz.copy()
            corrected[:, 1] += delta
            name = expression.pose
            yield name, corrected, [float(j == i) for j in range(len(offered))]


    def bind(menu, path, first, offered):
        """Bind both eyes without changing head topology, UVs or the armature."""
        skin = face.surface_sampler(bpy.data.objects["head"].data)
        for side, label in ((1, "L"), (-1, "R")):
            channels = _channels(offered, side)
            for kind in _OPTICS + _INK:
                obj = bpy.data.objects[f"head_{kind}_{label}"]
                xyz = _read(obj)
                gap = skin(xyz[:, 0], xyz[:, 2]) - xyz[:, 1]
                strokes = []
                for pose, values in channels.items():
                    if not any(values):
                        continue
                    if kind in _OPTICS:
                        target = _optic_target(xyz, kind, side, pose, skin, gap)
                    elif pose not in _LOOK:
                        target = _ink_target(xyz, kind, side, pose, skin, gap)
                    else:
                        continue
                    morph(obj, f"Eye{pose}.{label}", target, values, menu, path, first)
                    strokes.append((values, target - xyz))
                if strokes:
                    for name, target, values in _seat(xyz, skin, gap, strokes, offered):
                        morph(obj, f"EyeSeat {name}.{label}", target, values, menu, path, first)
