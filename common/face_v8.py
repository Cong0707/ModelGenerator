"""Volumetric face: surface-relative lids, optical layers and oral pocket."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from common.design import section, value
from common.runtime import NATIVE

# The closed shell and the optical meshes must share these exact coordinates.
EYE_X = value("face_v8", "eye_x")
EYE_Z = value("face_v8", "eye_z")
EYE_HALF = value("face_v8", "eye_half")
LID_X = value("face_v8", "lid_x")
IRIS_X = value("face_v8", "iris_x")
IRIS_Z = value("face_v8", "iris_z")
IRIS_INSET = value("face_v8", "iris_inset")
MOUTH_Z = value("face_v8", "mouth_z")
_CONFIG = section("face_v8")
_LIDS = _CONFIG["lids_mm"]
_LASH = _CONFIG["lashes"]
_COLORS = _CONFIG["colors"]
_ORBIT = _CONFIG["orbit"]
SHADOW_STRIP = _CONFIG["shadow_strip"]
ORAL_COLS, ORAL_ROWS = 61, 17
BAND_ROWS = 13

# Spline distances in mm, from nasal canthus to temple.
_T = _LIDS["knots"]
_UP = PchipInterpolator(_T, _LIDS["upper"])
_LOW = PchipInterpolator(_T, _LIDS["lower"])
_BRUSH = PchipInterpolator(_T, _LIDS["brush"])


def lid_bounds(u, side):
    t = np.clip(side*np.asarray(u), -1., 1.)
    return EYE_Z + _LOW(t)*.001, EYE_Z + _UP(t)*.001


def orbit_y(x, z):
    """Undisturbed globe carrier shared by the skin recess and the optical stack."""
    dx, dz = np.abs(x) - EYE_X, z - EYE_Z
    # Continue to the canthal supports outside the limbus.
    lateral = np.maximum(np.abs(dx+IRIS_INSET)-IRIS_X, 0.)
    # Recess the whole assembly, including the lids carried by the same skin.
    origin, recess, x_slope, z_slope, curvature = _ORBIT
    if isinstance(curvature, (list, tuple)):
        nasal, temporal = curvature
        curvature = np.where(dx + IRIS_INSET < 0., nasal, temporal)
    carrier = origin + recess + x_slope*dx + z_slope*dz + curvature*lateral*lateral
    if roll := _CONFIG.get("globe_roll"):
        # A rounded scleral shelf with bounded slope, shared by the seat and lids.
        # Its centre-to-rim rise is deducted from the pigment bowl, not the lens.
        r2 = iris_r2(x, z)
        carrier += roll*r2/(.65 + .35*r2)
    return carrier


def iris_r2(x, z):
    return ((np.abs(x) - EYE_X + IRIS_INSET)/IRIS_X)**2 + ((z - EYE_Z)/IRIS_Z)**2


def iris_tag(side):
    """The rig uses positive X for the character’s left eye."""
    key = _CONFIG["iris_by_side"][{1: "L", -1: "R"}[side]]
    if not key.isidentifier() or key not in _CONFIG["iris_profiles"]:
        raise ValueError(f"Unknown iris profile: {key!r}")
    return key


def _lash_root(top, t):
    overlap, tip = _LASH["upper_overlap"]
    return top - overlap - tip*np.maximum(t, 0.)**4


def _tuft_positions(lower):
    rows = _LASH["lower_tufts"] if lower else _LASH["upper_tufts_mm"]
    return tuple(row[0] for row in rows)


def _rim_gap(x, z, gap, lip):
    """Turn all four optical edges back under the moving liner, in depth order."""
    lo, hi = lid_bounds((np.abs(x) - LID_X) / EYE_HALF, 1)
    # At the temporal corner the lower return also covers the shadow strip.
    # Seat the stack together before that overlap, preserving layer order.
    t = np.clip(np.minimum(z-lo, hi-z) / (.001 * _CONFIG["lid_roll_mm"]), 0., 1.)
    corner = np.clip(((np.abs(x)-LID_X)/EYE_HALF - .845)/.085, 0., 1.)
    t *= 1. - corner*corner*(3.-2.*corner)
    return lip + (gap-lip) * t*t*(3.-2.*t)


def grid(ctx, front_y, name, material, x, z, offset, uv, *, reverse=False, fixed_y=None, keep=None, back_gap=None, lip=None):
    """All control points, including both edges of each eyelash, follow the same skin."""
    x, z = np.broadcast_arrays(x, z)
    skin = front_y(x, z)
    y = skin - offset if fixed_y is None else fixed_y
    offset = skin - y
    if lip is not None:
        offset = _rim_gap(x, z, offset, lip)
        y = skin - offset
    verts = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    cols = x.shape[1]
    a = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.column_stack((a, a + 1, a + cols + 1, a + cols))
    if reverse:
        faces = faces[:, ::-1]
    tex = np.column_stack([v.ravel() for v in np.broadcast_arrays(*uv)])
    if keep is not None:
        faces = faces[keep.ravel()]
        live, remap = np.unique(faces.ravel(), return_inverse=True)
        faces = remap.reshape(faces.shape)
        verts, tex, offset = verts[live], tex[live], offset.ravel()[live]
    if back_gap is not None:
        # Closed ribbon: convex cross section, rear return, four sewn boundaries.
        size = len(verts)
        back = verts.copy()
        back[:,1] = (skin-back_gap).ravel()
        verts = np.vstack([verts, back])
        tex = np.vstack([tex, tex])
        ids = np.arange(size).reshape(x.shape)
        rim = np.r_[ids[0,:-1], ids[:-1,-1], ids[-1,:0:-1], ids[:0:-1,0]]
        if reverse:
            rim = rim[::-1]
        nxt = np.roll(rim, -1)
        walls = np.column_stack([nxt,rim,rim+size,nxt+size])
        faces = np.vstack([faces,faces[:,::-1]+size,walls])
        offset = np.r_[offset.ravel(), np.broadcast_to(back_gap, x.shape).ravel()]
    obj = ctx.mesh(name, verts, faces, material, weights="head", uv=tex, outline=0., normals="keep", fine=0)
    obj["v8_min_gap_mm"] = float(np.min(offset) * 1000)
    obj["v8_max_gap_mm"] = float(np.max(offset) * 1000)
    # The thin optical stack receives the painted eyelid shadow, not a second opaque cast.
    obj.visible_shadow = False
    return obj


def _strip_mesh(add, side, name, mat, *, shadow=False):
    u, v = np.meshgrid(np.sin(np.linspace(-1.566, 1.566, 257)), np.linspace(0., 1., 39 if shadow else 121))
    lo, hi = lid_bounds(u, side)
    height = SHADOW_STRIP[0] + SHADOW_STRIP[1]*v if shadow else v
    x = side * LID_X + EYE_HALF*u
    # Extend only the two boundary columns. Bowing interior columns would
    # fold the grid where the two eyelids rapidly converge during a blink.
    if not shadow:
        # The nasal margin opens faster than the wing. Give its end a
        # shallower runout so adjacent rows remain ordered when squinting.
        radii = (-.000012, .000034) if side > 0 else (-.000034, .000012)
        x[:, (0, -1)] += (1. - np.abs(2.*v[:, :1] - 1.)) * np.array(radii)
    # Keep the end columns resolvable at scene-scale float precision.
    z = (lo+hi)*.5 + (height-.5)*np.maximum(hi-lo, .00014)
    r2 = iris_r2(x,z)
    # The white has its own opening. It is not a cut in the continuous head shell.
    keep = None
    if not shadow:
        keep = np.maximum.reduce([r2[:-1,:-1],r2[1:,:-1],r2[:-1,1:],r2[1:,1:]]) >= .944
    y = orbit_y(x,z) - (.00075 if shadow else .00018)
    if not shadow:
        # Return the cut white behind the pigment instead of exposing a flat rim in profile.
        seat = np.clip((1.12-r2)/.18, 0., 1.)
        y += .00016 * seat*seat*(3.-2.*seat)
    return add(name, mat, x, z, 0., ((u+1.)*.5, v), fixed_y=y, keep=keep,
               lip=.00025 if shadow else .00007)


def iris_surface(add, side, name, mat, *, cornea=False):
    cx = side * (EYE_X - IRIS_INSET)
    u, v = np.meshgrid(np.sin(np.linspace(-1.562, 1.562, 161)), np.linspace(0., 1., 109))
    x = cx + IRIS_X*u
    lo, hi = lid_bounds((x - side*LID_X)/EYE_HALF, side)
    half = IRIS_Z*np.sqrt(np.maximum(0., 1. - u*u))
    bottom = np.maximum(lo + .00002, EYE_Z - half)
    top = np.minimum(hi - .00002, EYE_Z + half)
    z = np.where(v <= .5, bottom + 2.*v*(EYE_Z-bottom), EYE_Z + (2.*v-1.)*(top-EYE_Z))
    w = (z-EYE_Z)/IRIS_Z
    depth = np.clip(1.-u*u-w*w, 0., 1.)
    if cornea:
        y = orbit_y(x,z) - _CONFIG["cornea_rim"] - _CONFIG["cornea_depth"]*depth
    else:
        y = orbit_y(x,z) - _CONFIG["iris_rim"] + _CONFIG["iris_depth"]*depth
    obj = add(name, mat, x, z, 0., ((1.+u)*.5, (1.+w)*.5), fixed_y=y,
              lip=.00034 if cornea else .00016)
    if not cornea:
        obj["parabola_mm"] = _CONFIG["iris_depth"] * 1000.
        obj["axis_mm"] = [2*IRIS_X*1000., 2*IRIS_Z*1000.]
    if cornea:
        nx, nz = .85*u, .85*w
        ny = -np.sqrt(1. - nx*nx - nz*nz)
        obj.data.normals_split_custom_set_from_vertices(np.stack([nx,ny,nz],axis=-1).reshape(-1,3).tolist())
    return obj


def _upper_profile():
    """One continuous root, width and standoff field from the tear duct to the wing tip."""
    t = np.sin(np.linspace(-1.563, 1.563, 201))
    _, hi = lid_bounds(t, 1)
    weight = np.maximum(0., 1.-t*t)**.48
    lower = _lash_root(hi, t)
    thick = .001*_BRUSH(t)
    sweep = np.linspace(0., 1., 35)[1:]
    span, rise, sag = _LASH["wing"]
    wing_z = lower[-1] + rise*sweep - sag*np.sin(np.pi*sweep)
    feather = PchipInterpolator([0., .27, .62, 1.], [thick[-1], *_LASH["feather"]])(sweep)
    base, belly, slope, tip, gain = _LASH["sweep_depth"]
    gap = np.r_[base+belly*weight+slope*t, tip+gain*sweep]
    return t, np.r_[t, t[-1]+span/EYE_HALF*sweep], np.r_[lower, wing_z], np.r_[thick, feather], gap


def _tuft_root(index, profile):
    """Position, seated base and local liner width. Roots on the wing are valid, too."""
    _, axis, lower, thick, _ = profile
    row = _LASH["upper_tufts_mm"][index]
    t = row[0]
    if not -1. <= t <= axis[-1]:
        raise ValueError("睫束根部超出眼线及外翼")
    height = row[5] if len(row) > 5 else _LASH["tuft_height"]
    return t, np.interp(t, axis, lower+height*thick), np.interp(t, axis, thick)


def _tuft_curve(t, span, lift, width, sign):
    """A tapered cross-section, in the same order for rest and closed poses."""
    a, b = np.meshgrid(np.linspace(0., 1., 22), np.linspace(-.5, .5, 7))
    cross = width * (1.-.987*a)**1.13 * b
    normal = _LASH.get("tuft_normal", (.78, .67))
    if normal is None:
        length = np.hypot(span, lift)
        if not length:
            raise ValueError("睫束的根梢不能重合")
        normal = lift/length, span/length
    lead, curl, bow, tuck = _LASH.get("tuft_curve", (.42, 1.14, .00015, .00023))
    if sign > 0 and width < .0006 and lift > width:
        # Fine quills need their own root normal. A broad wing’s tuck would
        # turn the inner two columns back across themselves at closure.
        length = np.hypot(span, lift)
        normal = lift/length, span/length
        lead, curl, bow, tuck = .1, .22, .00002, 0.
    x = LID_X + t*EYE_HALF + span*(a + lead*a*(1.-a)) - sign*normal[0]*cross
    z = sign*(lift*((1.-curl)*a+curl*a*a)-bow*np.sin(np.pi*a)) + normal[1]*cross
    if sign > 0:
        z -= tuck*np.maximum(1.-a/.33, 0.)**2*np.maximum(2.*b, 0.)
    return x, z, a, b


def _lashes(add, side, upper, lower, crease):
    profile = _upper_profile()
    t, axis, lower_edge, thick, extent = profile
    x = side*(LID_X+t*EYE_HALF)
    lo, _ = lid_bounds(t, 1)
    upper_edge = lower_edge + thick
    def band(name, mat, x, z0, z1, gap):
        s, v = np.meshgrid(np.linspace(0.,1.,len(x)), np.linspace(0.,1.,BAND_ROWS))
        z = z0+(z1-z0)*v
        rear = None
        if name in _LASH["liner_mm"]:
            wall, crown = _LASH["liner_mm"][name]
            # A shallow solid return follows the brush instead of tunnelling
            # back to the skin through all four optical layers.
            if name == "eyeline":
                gap = np.maximum(gap, .00183 - .00061*np.clip((-axis-.28)/.44, 0., 1.))
            rear = gap - .001*wall
            gap = gap + .001*crown*np.sin(np.pi*v)
        return add(name,mat,x,z,gap,(s,v),reverse=side<0,back_gap=rear)
    weight = np.maximum(0.,1.-t*t)**.48
    band("eyeline",upper,side*(LID_X+axis*EYE_HALF),lower_edge,upper_edge,extent)
    ink = t > -.44
    thin, mid, outer = _LASH["lower_width"]
    fine = (thin+mid*weight+outer*np.maximum(t,0.)**8)*np.clip((t+.45)/.38,.02,1.)
    band("lowerline",lower,x[ink],(lo-.53*fine)[ink],(lo+.47*fine)[ink],.001*_LASH["lower_standoff_mm"])
    # Short return of the wing beneath the outer canthus; it dissolves into blush.
    k = np.linspace(0.,1.,46)
    # Roll the two corners under the ink instead of terminating the return
    # on a vertical cut. The upper edge overlaps the lower lash at its root.
    start, span = _LASH["hook_x_mm"]
    cx = x[-1] + side*.001*(start-span*k)
    knots = _LASH["hook_knots"]
    back = PchipInterpolator(knots, _LASH["hook_lower_mm"])(k)
    join = PchipInterpolator(knots, _LASH["hook_upper_mm"])(k)
    band("outer_return",lower,cx[::-1],EYE_Z+.001*back[::-1],
         EYE_Z+.001*join[::-1],.001*_LASH["return_standoff_mm"])
    start, stop = _LASH["crease_span"]
    fold = (t > start) & (t < stop)
    crease_gap, tilt = _LASH["crease_offset"]
    offset = crease_gap + tilt*t[fold]
    if arc := _LASH.get("crease_arc_mm"):
        offset = .001*PchipInterpolator(*zip(*arc))(t[fold])
    z = upper_edge[:len(t)][fold] + offset
    w = .00002 + (_LASH["crease_half"]-.00002)*np.sin(np.linspace(0., np.pi, len(z)))
    band("crease",crease,x[fold],z-w,z+w,.0002)

    def tuft(name, mat, t0, span, lift, width, base, sign, reach=0., plane=None):
        # Both faces meet at a rolled edge. Bases overlap the solid liner; tips lean out in Y.
        xx, zz, a, b = _tuft_curve(t0, span, lift, width, sign)
        root_u = np.arcsin(np.clip(t0, -1., 1.))/3.126 + .5
        if sign > 0:
            root_u = (root_u*(len(t)-1)/(len(axis)-1) if t0 <= t[-1] else
                      np.interp(t0, axis, np.linspace(0., 1., len(axis))))
            gap = .00286 + .88*reach*a**.80 + .00012*(1.-a)*(1.-4*b*b)
            # Opposite sides of a swept quad may take different diagonals.
            # Reserve clearance for the full twist and taper only near the tip.
            back = gap - .000105 - .00019*(1.-a**3)
            if plane is not None:
                # Dense fans can cross on screen, but not in depth. Preserve
                # each authored footprint, shared skin carrier and root UV.
                lift_mm, sweep_mm, wall_mm = plane
                gap = .001*(lift_mm + sweep_mm*a**.91)
                back = gap - .001*wall_mm*(1.-.62*a*a)
        else:
            gap = .00116 + .000085*a
            back = gap - .000065 - .000025*(1.-a)
        tex_u = root_u + (1.-root_u)*a**3
        add(name,mat,side*xx,base+zz,gap,(tex_u,b+.5),reverse=side<0,back_gap=back)

    for k, row in enumerate(_LASH["upper_tufts_mm"]):
        pos, base, _ = _tuft_root(k, profile)
        dx, dz, width = row[1:4]
        reach = row[4]/1000. if len(row) > 4 else .00116+_LASH["fan"]
        plane = _LASH.get("fan_planes_mm", {}).get(k+1)
        tuft(f"lash_{k+1}",upper,pos,dx/1000.,dz/1000.,width/1000.,base,1,reach,plane)
    for k,(pos,dx,dz,width) in enumerate(_LASH["lower_tufts"], 1):
        tuft(f"lower_lash_{k}",lower,pos,dx,dz,width,np.interp(pos,t,lo),-1)


def _oral_layers():
    """Recessed oral pocket, dental strip and tongue, behind the lips at rest."""
    u, v = np.meshgrid(np.linspace(-.9999, .9999, ORAL_COLS), np.linspace(-1., 1., ORAL_ROWS))
    rim = np.sqrt(1. - u*u)
    for name, color, scale, level, height, inset, curve in _CONFIG["oral_layers"]:
        x = _CONFIG["oral_width"]*scale*u
        z = MOUTH_Z + _CONFIG["oral_rise"]*u*u + level + height*v*rim
        gap = -(inset + curve*rim**2*(1.-v*v))
        yield name, color, x, z, gap, (0.5 + 0.5*u, 0.5 + 0.5*v)


def iris_pigment(side, n=2048):
    """Return the radial pigment field before the separately placed catchlights."""
    paint = _CONFIG["iris_profiles"][iris_tag(side)]
    X = ((np.arange(n,dtype=np.float32)+.5)*2./n-1.)[None,:]
    Y = X.T
    # The upper part of the painted iris continues behind the hooded lid.
    cx, cy = paint["centre"]
    rx, ry = paint["radii"]
    x, y = (X-cx)/rx, (Y-cy)/ry
    r = np.sqrt(x*x+y*y)
    def smooth(a,b,v):
        t = np.clip((v-a)/(b-a),0.,1.)
        return t*t*(3.-2.*t)
    def scale(keys, colors, t):
        return np.stack([np.interp(t,keys,c).astype(np.float32) for c in zip(*colors)],-1)
    def wash(color, amount):
        nonlocal rgb
        a = np.asarray(amount,np.float32)[...,None]
        rgb += (np.asarray(color,np.float32)-rgb)*a
    stops = _CONFIG["iris_stops"]
    # Turn the cool canopy and the warmer pool around the pupil. Off-axis
    # colour, not a horizontal stripe, gives the lens an inner volume.
    crown, bend, tilt = paint.get("horizon", (.064, .064, .024))
    arc = y + (crown - bend*x*x) + tilt*x
    rgb = scale(stops, paint["washes"], arc)
    heart = np.hypot(x*.93+.05,(y-.49)*.88)
    wash(paint["heart"], smooth(.99,.62,heart)*smooth(-.36,.12,y)*.63)
    floor = smooth(.19,.464,y-.52*x*x) * smooth(.94,.645,r) * smooth(.734,.403,heart)
    wash(paint["pool"],floor*.98)
    # A narrow inner rim is most visible against the lateral white.
    flank = smooth(.52,.89,np.abs(x))
    wash(paint["inner_rim"],smooth(.78,.97,r)*(.56+.30*flank))
    wash(paint["outer_rim"],smooth(.902,.963,r)*(.56+.41*flank))
    # Petite lozenge with a translucent centre in the iris hue, not a black reptile slit.
    cx, cy = paint["pupil_centre"]
    rx, ry = paint["pupil_radii"]
    px, py = (x-cx)/rx, (y-cy)/ry
    pupil = np.hypot(px,py)
    wash(paint["pupil"], smooth(1.17,.85,pupil)*.96)
    inside = smooth(.86,.56,pupil)*(.75+.25*smooth(-.65,.55,py))
    core = paint["core"]
    if grade := paint.get("pupil_grade"):
        steps, colors = zip(*grade)
        core = scale(steps, colors, .5+.5*py)
        inside = smooth(1.04, .95, pupil)
    wash(core, inside)
    wash(_CONFIG["limbus_rgb"], smooth(.961,1.033,r))
    a = np.clip(np.rint(rgb),0,255).astype(np.uint8)
    rgba = np.empty((n,n,4),np.uint8)
    rgba[...,:3], rgba[...,3] = a, 255
    return rgba


def _striations(canvas, paint):
    """Alternating radial fibres and a scalloped caustic, in iris-local coordinates."""
    from common import facedraw as pen
    from math import pi, sin

    if fibres := paint.get("fibres"):
        count, seed, light, shade = fibres
        random = pen._rng(seed)
        for i in range(count):
            angle = pi * (i + .8*random.random()) / count
            root = .40 + .12*random.random()
            tip = min(.93, root + .16 + .30*random.random())
            width = .007 + .010*random.random()
            skew = .05*(random.random()-.5)
            path = [pen._polar(root, angle), pen._polar((root+tip)*.5, angle+skew),
                    pen._polar(tip, angle+.4*skew)]
            tint = pen.mix(*(shade if i%2 else light), sin(angle))
            canvas.drawPath(pen.taper(path, [(0, 0), (.3, width), (1, 0)], 7),
                            pen.ink(tint, .13 if i%2 else .20, blur=.004))
    if shell := paint.get("caustic"):
        radius, pitch, lengths, color, thread = shell
        for i, height in enumerate(lengths):
            angle = pi/2 + pitch*(i-(len(lengths)-1)/2)
            shape = [pen._polar(radius-height*r, angle+pitch*d) for d, r in
                     ((-.55, 0.), (-.66, .55), (0., 1.), (.66, .55), (.55, 0.))]
            canvas.drawPath(pen.blob(shape), pen.ink(color, .70, blur=.020))
            if i:
                seam = angle - pitch/2
                path = [pen._polar(radius-height*f, seam) for f in (.05, .45, .75)]
                canvas.drawPath(pen.taper(path, [(0, .01), (.5, .016), (1, 0)], 10),
                                pen.ink(thread, .40, blur=.008))


def _glint_layer(mark):
    # Diffuse washes belong to the pigment; the core and its halo share one pivot.
    if mark[1] is None:
        return "Main"
    return "Accent" if mark[5] >= .65 else "Pigment"


def iris_pixels(side, n=2048, *, layer=None):
    """Full drawing for previews, or unpremultiplied layers for optical shading."""
    from common import facedraw
    from common.drawing import skia

    paint = _CONFIG["iris_profiles"][iris_tag(side)]
    marks = paint.get("catchlights", _CONFIG["catchlights"])
    pigment = layer in (None, "Pigment")
    if layer is not None:
        marks = [mark for mark in marks if _glint_layer(mark) == layer]
    if pigment:
        rgba = iris_pigment(side, n)
        if not marks and not paint.get("fibres") and not paint.get("caustic"):
            return rgba
    elif not marks:
        return None
    surface = skia.Surface(n,n)
    cv = surface.getCanvas()
    cv.translate(n/2,n/2)
    cv.scale(n/2,n/2)
    if pigment:
        _striations(cv, paint)
    shapes = {"oval": facedraw.ell, "sparkle": facedraw._sparkle}
    for shape, centre, rx, ry, color, opacity, blur in marks:
        x, y = paint["glint_origin"] if centre is None else centre
        cv.drawPath(shapes[shape](x, y, rx, ry), facedraw.ink(color, opacity, blur=blur))
    highlights = np.empty((n, n, 4), np.uint8)
    info = skia.ImageInfo.Make(n,n,skia.kRGBA_8888_ColorType,skia.kUnpremul_AlphaType)
    surface.readPixels(info, highlights, n*4,0,0)
    if not pigment:
        return highlights
    mask=highlights[...,3:4].astype(np.float32)/255.
    rgba[...,:3] = np.rint(rgba[...,:3]*(1.-mask)+highlights[...,:3]*mask)
    return rgba


def _shine(offered):
    rest, base, size, glow, tear = _CONFIG["shine"]
    return [rest if i == 0 else base + size*max(0., e.state.highlight_size-1.)
            + glow*e.state.eye_glow + tear*e.state.tear for i, e in enumerate(offered)]


if NATIVE:
    from pathlib import Path

    import bpy
    from mathutils.bvhtree import BVHTree

    from common import face, toon
    from common.paths import ROOT
    OUTPUT = Path(ROOT) / "face"


    def surface_sampler(mesh):
        """First hit from -Y, not the frontmost of a neighbourhood of unrelated points."""
        mesh.calc_loop_triangles()
        surface = BVHTree.FromPolygons([v.co[:] for v in mesh.vertices],
                                       [tuple(t.vertices) for t in mesh.loop_triangles], all_triangles=True)

        def front_y(x, z):
            x, z = np.broadcast_arrays(x, z)
            y = np.empty_like(x, dtype=float)
            for i, (xx, zz) in enumerate(zip(x.flat, z.flat, strict=True)):
                hit = surface.ray_cast((float(xx), -0.20, float(zz)), (0, 1, 0), 0.20)[0]
                if hit is None or hit.y >= 0:
                    raise ValueError(f"No anterior V8 skin at {(xx, zz)}")
                y.flat[i] = hit.y
            return y

        return front_y


    def _iris_texture(side):
        path = OUTPUT / f"iris_{iris_tag(side)}_v8_2k_skia.png"
        return face.save_png(str(path), iris_pixels(side, layer="Pigment"))


    def _matcap_path():
        path = OUTPUT / "eye_matcap.png"
        n = 512
        yy, xx = np.mgrid[0:n, 0:n]
        u, v = (xx + 0.5) * 2 / n - 1, 1 - (yy + 0.5) * 2 / n
        x, y, width, height, tilt, curve = _CONFIG["cornea_arc"]
        dx = u - x
        arc = np.exp(-((dx / width)**2 + ((v - y - tilt * dx + curve * dx**2) / height)**2))
        rgba = np.zeros((n, n, 4), dtype=np.uint8)
        rgba[..., 3] = np.where(arc >= 0.008, 255. * arc, 0.).astype(np.uint8)
        rgba[..., :3] = rgba[..., 3:4]
        return face.save_png(str(path), rgba)


    def _iris_parallax(nt, image):
        """Project Incoming onto the rig-driven tangent frame; no screen coordinates."""
        new, link = nt.nodes.new, nt.links.new
        uv = new("ShaderNodeTexCoord").outputs["UV"]
        centre = new("ShaderNodeVectorMath")
        centre.operation = "SUBTRACT"
        centre.inputs[1].default_value = (.5, .5, 0.)
        link(uv, centre.inputs[0])
        dot = new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        link(centre.outputs[0], dot.inputs[0])
        link(centre.outputs[0], dot.inputs[1])
        radial = new("ShaderNodeMath")
        radial.name = "Bowl depth 1 - r squared"
        radial.operation = "MULTIPLY_ADD"
        radial.inputs[1].default_value = -4.
        radial.inputs[2].default_value = 1.
        radial.use_clamp = True
        link(dot.outputs["Value"], radial.inputs[0])
        strength = new("ShaderNodeMath")
        strength.name = "V8_Refraction"
        strength.operation = "MULTIPLY"
        strength.inputs[1].default_value = _CONFIG["refraction"]
        link(radial.outputs[0], strength.inputs[0])
        incoming = new("ShaderNodeNewGeometry").outputs["Incoming"]
        basis = new("ShaderNodeGroup")
        basis.node_tree = toon.head_axes()
        projected = new("ShaderNodeCombineXYZ")
        for i, axis in enumerate(("X", "Up")):
            d = new("ShaderNodeVectorMath")
            d.operation = "DOT_PRODUCT"
            link(incoming, d.inputs[0])
            link(basis.outputs[axis], d.inputs[1])
            component = d.outputs["Value"]
            if axis == "Up":
                vertical = new("ShaderNodeMath")
                vertical.operation = "MULTIPLY"
                vertical.inputs[1].default_value = .25
                link(component, vertical.inputs[0])
                component = vertical.outputs[0]
            link(component, projected.inputs[i])
        offset = new("ShaderNodeVectorMath")
        offset.operation = "SCALE"
        link(projected.outputs[0], offset.inputs[0])
        link(strength.outputs[0], offset.inputs["Scale"])
        moved = new("ShaderNodeVectorMath")
        moved.operation = "ADD"
        link(uv, moved.inputs[0])
        link(offset.outputs[0], moved.inputs[1])
        link(moved.outputs[0], image.inputs["Vector"])


    def iris_mat(side, *, images=None):
        tag = iris_tag(side)
        name = "face_v8_iris_" + tag
        if tag == iris_tag(-side):
            # Same pigment, separate luminance curves for the two optical stacks.
            name += "_L" if side > 0 else "_R"
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        material.surface_render_method = "DITHERED"
        nodes, links = material.node_tree.nodes, material.node_tree.links
        nodes.clear()
        output = nodes.new("ShaderNodeOutputMaterial")

        image = nodes.new("ShaderNodeTexImage")
        if images is not None and tag in images:
            image.image = images[tag]
        else:
            image.image = bpy.data.images.load(_iris_texture(side), check_existing=True)
            image.image["v8_split_glints"] = True
            image.image.pack()
            if images is not None:
                images[tag] = image.image
        image.extension = "EXTEND"
        _iris_parallax(material.node_tree, image)

        lum = nodes.new("ShaderNodeRGBToBW")
        mask = nodes.new("ShaderNodeMapRange")
        mask.interpolation_type = "SMOOTHSTEP"
        mask.inputs["From Min"].default_value = 0.48
        mask.inputs["From Max"].default_value = 0.68

        links.new(image.outputs["Color"], lum.inputs[0])
        links.new(lum.outputs[0], mask.inputs[0])
        # Emission on the caustic and the glints, not on the exposed rim.
        radius = nodes.new("ShaderNodeVectorMath")
        radius.operation = "DISTANCE"
        radius.inputs[1].default_value = (.5,.5,0.)
        links.new(nodes.new("ShaderNodeTexCoord").outputs["UV"], radius.inputs[0])
        cutoff = nodes.new("ShaderNodeMapRange")
        cutoff.inputs["From Min"].default_value = .385
        cutoff.inputs["From Max"].default_value = .44
        cutoff.inputs["To Min"].default_value = 1.
        cutoff.inputs["To Max"].default_value = 0.
        links.new(radius.outputs["Value"], cutoff.inputs[0])
        local = nodes.new("ShaderNodeMath")
        local.operation = "MULTIPLY"
        links.new(mask.outputs[0], local.inputs[0])
        links.new(cutoff.outputs[0], local.inputs[1])

        # Smoothly return the thin ceramic limbus to the same off-white as the sclera.
        lip = nodes.new("ShaderNodeMapRange")
        lip.interpolation_type = "SMOOTHSTEP"
        lip.inputs["From Min"].default_value = .445
        lip.inputs["From Max"].default_value = .492
        links.new(radius.outputs["Value"], lip.inputs[0])
        edge = nodes.new("ShaderNodeEmission")
        edge.inputs[0].default_value = toon.lin(_CONFIG["limbus_edge"])
        blend = nodes.new("ShaderNodeMixShader")
        blend.name = "V8_Limbus"
        links.new(lip.outputs[0], blend.inputs[0])
        # One opaque body plus an energy-limited luminous wash. The pigment is in sRGB;
        # keep the coloured caustic luminous, not clipped, as the area lights move.
        body = nodes.new("ShaderNodeEmission")
        body.name = "V8_IrisPigment"
        body.inputs["Strength"].default_value = 1.0
        links.new(image.outputs["Color"],body.inputs["Color"])
        screen = nodes.new("ShaderNodeVectorMath")
        screen.operation = "SUBTRACT"
        screen.inputs[0].default_value=(1.,1.,1.)
        links.new(image.outputs["Color"], screen.inputs[1])
        room = nodes.new("ShaderNodeVectorMath")
        room.operation = "MULTIPLY"
        links.new(image.outputs["Color"],room.inputs[0])
        links.new(screen.outputs[0],room.inputs[1])
        glow = nodes.new("ShaderNodeVectorMath")
        glow.operation = "SCALE"
        links.new(room.outputs[0], glow.inputs[0])
        links.new(local.outputs[0], glow.inputs["Scale"])
        light = nodes.new("ShaderNodeEmission")
        light.name = "V8_CrescentSpark"
        links.new(glow.outputs[0],light.inputs["Color"])
        light.inputs["Strength"].default_value = _CONFIG["shine"][0]
        add = nodes.new("ShaderNodeAddShader")
        # Only the near-neutral specular cores receive a small energy boost.
        core=nodes.new("ShaderNodeMapRange")
        core.interpolation_type="SMOOTHSTEP"
        core.inputs["From Min"].default_value=.912
        core.inputs["From Max"].default_value=.997
        core.inputs["To Min"].default_value=1.
        core.inputs["To Max"].default_value=1.19
        links.new(lum.outputs[0],core.inputs[0])
        links.new(core.outputs[0],body.inputs["Strength"])
        links.new(body.outputs[0], add.inputs[0])
        links.new(light.outputs[0], add.inputs[1])
        links.new(add.outputs[0], blend.inputs[1])
        links.new(edge.outputs[0], blend.inputs[2])
        links.new(blend.outputs[0], output.inputs[0])
        return material


    def cornea_mat():
        material = bpy.data.materials.get("face_v8_cornea_matcap") or bpy.data.materials.new("face_v8_cornea_matcap")
        material.use_nodes = True
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        nodes.clear()
        output = nodes.new("ShaderNodeOutputMaterial")
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        texcoord = nodes.new("ShaderNodeTexCoord")
        transform = nodes.new("ShaderNodeVectorTransform")
        transform.vector_type = "NORMAL"
        transform.convert_from = "OBJECT"
        transform.convert_to = "CAMERA"
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (0.5, 0.5, 1.0)
        mapping.inputs["Location"].default_value = (0.5, 0.5, 0.0)
        image = nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images.load(_matcap_path(), check_existing=True)
        image.image.pack()
        multiply = nodes.new("ShaderNodeMath")
        multiply.operation = "MULTIPLY"
        multiply.inputs[1].default_value = _CONFIG["cornea_opacity"]
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = _CONFIG["cornea_tint"]
        emission.inputs["Strength"].default_value = 1.2
        mix = nodes.new("ShaderNodeMixShader")
        links.new(texcoord.outputs["Normal"], transform.inputs["Vector"])
        links.new(transform.outputs["Vector"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], image.inputs["Vector"])
        links.new(image.outputs["Alpha"], multiply.inputs[0])
        links.new(multiply.outputs[0], mix.inputs[0])
        links.new(transparent.outputs[0], mix.inputs[1])
        links.new(emission.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], output.inputs[0])
        material.surface_render_method = "BLENDED"
        material.use_transparent_shadow = False
        return material


    def overlay_mat():
        material = bpy.data.materials.new("face_v8_overlay_shadow")
        material.use_nodes = True
        material.surface_render_method = "BLENDED"
        material.use_transparent_shadow = False
        nodes, links = material.node_tree.nodes, material.node_tree.links
        nodes.clear()
        output = nodes.new("ShaderNodeOutputMaterial")
        coords = nodes.new("ShaderNodeTexCoord")
        separate = nodes.new("ShaderNodeSeparateXYZ")
        ramp = nodes.new("ShaderNodeMapRange")
        ramp.interpolation_type = "SMOOTHSTEP"
        edge, centre, shoulder = _CONFIG.get("canopy", (.55, .24, .29))
        ramp.inputs["To Max"].default_value = edge
        clear = nodes.new("ShaderNodeBsdfTransparent")
        tint = nodes.new("ShaderNodeEmission")
        tint.inputs[0].default_value = _CONFIG["shadow_tint"]
        mix = nodes.new("ShaderNodeMixShader")
        links.new(coords.outputs["UV"], separate.inputs[0])
        # A cooler penumbra in the outer sclera, lighter waterline across the pupil.
        links.new(separate.outputs["Y"], ramp.inputs[0])
        across = nodes.new("ShaderNodeMapRange")
        across.interpolation_type = "SMOOTHSTEP"
        across.inputs["From Min"].default_value=.07
        across.inputs["From Max"].default_value=shoulder
        across.inputs["To Min"].default_value=centre
        across.inputs["To Max"].default_value=1.
        axis=nodes.new("ShaderNodeMath")
        axis.operation="SUBTRACT"
        axis.inputs[1].default_value=.5
        links.new(separate.outputs["X"],axis.inputs[0])
        distance=nodes.new("ShaderNodeMath")
        distance.operation="ABSOLUTE"
        links.new(axis.outputs[0],distance.inputs[0])
        links.new(distance.outputs[0],across.inputs[0])
        soft=nodes.new("ShaderNodeMath")
        soft.operation="MULTIPLY"
        links.new(across.outputs[0],soft.inputs[0])
        # A short contact band below the liner, separate from the broad penumbra.
        start, end, gain = _CONFIG["hood_contact"]
        contact = nodes.new("ShaderNodeMapRange")
        contact.name = "V8_LidContact"
        contact.interpolation_type = "SMOOTHSTEP"
        contact.inputs["From Min"].default_value = start
        contact.inputs["From Max"].default_value = end
        contact.inputs["To Max"].default_value = gain
        links.new(separate.outputs["Y"], contact.inputs[0])
        density = nodes.new("ShaderNodeMath")
        density.operation = "ADD"
        density.use_clamp = True
        links.new(ramp.outputs[0], density.inputs[0])
        links.new(contact.outputs[0], density.inputs[1])
        links.new(density.outputs[0],soft.inputs[1])
        links.new(soft.outputs[0],mix.inputs[0])
        links.new(clear.outputs[0], mix.inputs[1])
        links.new(tint.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], output.inputs[0])
        return material


    def _brush(mat, stops):
        """Grade along each ribbon from root to outer corner using the stored U."""
        nt = mat.node_tree
        uv = nt.nodes.new("ShaderNodeTexCoord")
        axis = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(uv.outputs["UV"], axis.inputs[0])
        rgb = toon.color_ramp(nt, axis.outputs["X"], stops)
        if mat.name.startswith("face_v8_eyeline"):
            # Soft reflected light rides the curved upper stroke, not the free tips.
            def pool(channel, centre, scale):
                dist = nt.nodes.new("ShaderNodeMath")
                dist.operation = "SUBTRACT"
                nt.links.new(axis.outputs[channel],dist.inputs[0])
                dist.inputs[1].default_value = centre
                sq = nt.nodes.new("ShaderNodeMath")
                sq.operation = "MULTIPLY"
                for sock in sq.inputs[:2]:
                    nt.links.new(dist.outputs[0],sock)
                adjust = nt.nodes.new("ShaderNodeMath")
                adjust.operation="MULTIPLY"
                adjust.inputs[1].default_value = scale**-2
                nt.links.new(sq.outputs[0],adjust.inputs[0])
                return adjust.outputs[0]
            spot = nt.nodes.new("ShaderNodeMath")
            spot.operation="ADD"
            nt.links.new(pool("X",.428,.042),spot.inputs[0])
            nt.links.new(pool("Y",.68,.272),spot.inputs[1])
            falloff=nt.nodes.new("ShaderNodeMapRange")
            falloff.interpolation_type="SMOOTHSTEP"
            falloff.inputs["To Min"].default_value=.35
            falloff.inputs["To Max"].default_value=0.
            nt.links.new(spot.outputs[0],falloff.inputs[0])
            mix=nt.nodes.new("ShaderNodeMixRGB")
            nt.links.new(falloff.outputs[0],mix.inputs[0])
            nt.links.new(rgb,mix.inputs[1])
            mix.inputs[2].default_value=toon.lin(_COLORS["brush_light"])
            rgb=mix.outputs[0]
        nt.links.new(rgb, nt.nodes["TOON"].inputs["Base"])


    def _oral(ctx, front_y):
        for name, color, x, z, gap, uv in _oral_layers():
            mat = toon.toon("face_v8_" + name, color, spec=0., cast=0.1, rim=0.)
            grid(ctx, front_y, "head_" + name, mat, x, z, gap, uv)


    def build(ctx, *, head_obj):
        OUTPUT.mkdir(exist_ok=True, parents=True)
        front_y = surface_sampler(head_obj.data)

        def eye_mat(label, **kwargs):
            color, shade = _COLORS[label]
            return toon.toon("face_v8_" + label, color, shade=shade, rim=0., **kwargs)

        sclera = eye_mat("sclera", spec=0., cast=0.12)
        upper = eye_mat("eyeline", cast=0.1)
        lower = eye_mat("lower_lash", cast=0.1)
        crease = eye_mat("crease", cast=0.1)
        _brush(upper, _COLORS["upper_stops"])
        _brush(lower, _COLORS["lower_stops"])
        cap, shadow = cornea_mat(), overlay_mat()
        iris_images = {}
        for side, label in ((-1, "R"), (1, "L")):
            def add(name, *args, **kwargs):
                return grid(ctx, front_y, f"head_{name}_{label}", *args, **kwargs)
            _strip_mesh(add, side, "eye", sclera)
            iris_surface(add, side, "iris", iris_mat(side, images=iris_images))
            iris_surface(add, side, "cornea", cap, cornea=True)
            _strip_mesh(add, side, "eye_shadow", shadow, shadow=True)
            _lashes(add, side, upper, lower, crease)
        _oral(ctx, front_y)
        from common import brow_v8
        brow_v8.build(ctx, head_obj)


    def _lens_overlays(offered, n=1024):
        """Pack the selector’s optical reflections once. Do not bake them onto skin."""
        from common import facedraw as pen
        from common.drawing import skia

        overlays = []
        for i, entry in enumerate(offered):
            state = entry.state
            picture = state.iris_reflection
            reflection = picture is not None and state.reflection > 0
            if not reflection and state.tear <= 0:
                continue
            layer = skia.Surface(n, n)
            cv = layer.getCanvas()
            cv.translate(n/2, n/2)
            cv.scale(n/2, n/2)
            if reflection:
                q, y = .84*state.reflection_size, -state.reflection_y
                rect = skia.Rect.MakeLTRB(-q, y-q, q, y+q)
                sampler = skia.SamplingOptions(skia.CubicResampler.Mitchell())
                alpha = min(1., state.reflection)
                for blend, strength in ((skia.BlendMode.kSrcOver, .92), (pen.SCR, .30)):
                    paint = skia.Paint(AntiAlias=True, Alphaf=alpha*strength)
                    paint.setBlendMode(blend)
                    cv.drawImageRect(pen.load_rgba(picture), rect, sampler, paint)
            if state.tear > 0:
                # Let the crescent sit just above the real lower lid, also for a narrow fissure.
                t = (EYE_X - IRIS_INSET - LID_X)/EYE_HALF
                floor = (EYE_Z - float(lid_bounds(t, 1)[0]))/IRIS_Z
                rim = min(.8, floor*.88)
                path = [(-.72, .65*rim), (0., rim), (.72, .65*rim)]
                tint = _CONFIG["limbus_edge"]
                cv.drawPath(pen.taper(path, [(0., 0.), (.5, .12), (1., 0.)], 24),
                            pen.ink(tint, .50*state.tear, blur=.024))
                cv.drawPath(pen.ell(.29, .8*rim, .08, .07), pen.ink(tint, .85*state.tear))
            rgba = np.empty((n, n, 4), np.uint8)
            info = skia.ImageInfo.Make(n, n, skia.kRGBA_8888_ColorType, skia.kUnpremul_AlphaType)
            layer.readPixels(info, rgba, n*4, 0, 0)
            file = face.save_png(str(OUTPUT / f"lens_{i}.png"), rgba)
            image = bpy.data.images.load(file, check_existing=True)
            image.pack()
            overlays.append((image, [float(k == i) for k in range(len(offered))]))
        return overlays


    def _painted_glints(nt, image, side):
        """An installed replacement may already contain its own two reflections.
        Split only their bright cores in refracted space, never stamp another pair.
        """
        new, link = nt.nodes.new, nt.links.new
        x, y = _CONFIG["iris_profiles"][iris_tag(side)]["glint_origin"]
        radius = new("ShaderNodeVectorMath")
        radius.operation = "DISTANCE"
        radius.inputs[1].default_value = (.5+.5*x, .5-.5*y, 0.)
        link(image.inputs["Vector"].links[0].from_socket, radius.inputs[0])
        bright = new("ShaderNodeMapRange")
        bright.interpolation_type = "SMOOTHSTEP"
        bright.inputs["From Min"].default_value = .84
        bright.inputs["From Max"].default_value = .97
        link(image.outputs["Color"], bright.inputs[0])
        for name, low, high in (("Main", 1., 0.), ("Accent", 0., 1.)):
            region = new("ShaderNodeMapRange")
            region.interpolation_type = "SMOOTHSTEP"
            region.inputs["From Min"].default_value = .08
            region.inputs["From Max"].default_value = .14
            region.inputs["To Min"].default_value = low
            region.inputs["To Max"].default_value = high
            link(radius.outputs["Value"], region.inputs[0])
            mask = new("ShaderNodeMath")
            mask.operation = "MULTIPLY"
            link(bright.outputs[0], mask.inputs[0])
            link(region.outputs[0], mask.inputs[1])
            yield name, image.outputs["Color"], mask.outputs[0]


    def _glints(nt, image, side, images):
        if not image.image.get("v8_split_glints"):
            yield from _painted_glints(nt, image, side)
            return
        new, link = nt.nodes.new, nt.links.new
        tag = iris_tag(side)
        moved = image.inputs["Vector"].links[0].from_socket
        uv = moved.node.inputs[0].links[0].from_socket
        for name, fraction in (("Main", .32), ("Accent", .66)):
            if (tag, name) not in images:
                pixels = iris_pixels(side, n=1024, layer=name)
                if pixels is None:
                    continue
                path = OUTPUT / f"iris_{tag}_{name}.png"
                asset = bpy.data.images.load(face.save_png(str(path), pixels), check_existing=True)
                asset.pack()
                images[tag, name] = asset
            # Both UV frames deform with the existing iris. Reflections sample a
            # shallower fraction of the view displacement than the pigment bowl.
            shift = new("ShaderNodeMixRGB")
            shift.name = "V8_Parallax" + name
            shift.inputs[0].default_value = fraction
            link(uv, shift.inputs[1])
            link(moved, shift.inputs[2])
            tex = new("ShaderNodeTexImage")
            tex.image = images[tag, name]
            tex.extension = "CLIP"
            link(shift.outputs[0], tex.inputs["Vector"])
            yield name, tex.outputs["Color"], tex.outputs["Alpha"]


    def _bind_glints(nt, side, images, shine, visibility, menu, path, first):
        """Keep the pigment input available to replacement art and menu overlays."""
        from common.posekeys_v8 import follow

        image = nt.nodes["V8_IrisPigment"].inputs[0].links[0].from_node
        inner = nt.nodes["V8_Limbus"].inputs[1]
        for name, color, alpha in _glints(nt, image, side, images):
            light = nt.nodes.new("ShaderNodeEmission")
            light.name = "V8_Highlight" + name
            nt.links.new(color, light.inputs["Color"])
            strength = light.inputs["Strength"]
            gain = .32 if name == "Main" else .19
            values = [1. + gain*min(s, 1.4) for s in shine]
            strength.default_value = values[0]
            follow(strength, "default_value", values, menu, path, first)
            gate = nt.nodes.new("ShaderNodeMath")
            gate.name = "V8_LidMask" + name
            gate.operation = "MULTIPLY"
            gate.use_clamp = True
            nt.links.new(alpha, gate.inputs[0])
            gate.inputs[1].default_value = visibility[name][0]
            follow(gate.inputs[1], "default_value", visibility[name], menu, path, first)
            mix = nt.nodes.new("ShaderNodeMixShader")
            mix.name = "V8_Glint" + name
            nt.links.new(gate.outputs[0], mix.inputs[0])
            nt.links.new(inner.links[0].from_socket, mix.inputs[1])
            nt.links.new(light.outputs[0], mix.inputs[2])
            nt.links.new(mix.outputs[0], inner)


    def _bind_overlays(nt, overlays, menu, path, first):
        """Follow the same refracted UV and native selector as the pigment below."""
        from common.posekeys_v8 import follow

        color = nt.nodes["V8_IrisPigment"].inputs[0]
        base = color.links[0].from_socket
        vector = base.node.inputs["Vector"].links[0].from_socket
        for image, weights in overlays:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = image
            tex.extension = "EXTEND"
            nt.links.new(vector, tex.inputs["Vector"])
            gate = nt.nodes.new("ShaderNodeMath")
            gate.operation = "MULTIPLY"
            nt.links.new(tex.outputs["Alpha"], gate.inputs[0])
            gate.inputs[1].default_value = weights[0]
            follow(gate.inputs[1], "default_value", weights, menu, path, first)
            mix = nt.nodes.new("ShaderNodeMixRGB")
            nt.links.new(gate.outputs[0], mix.inputs[0])
            nt.links.new(base, mix.inputs[1])
            nt.links.new(tex.outputs["Color"], mix.inputs[2])
            base = mix.outputs[0]
        if overlays:
            nt.links.new(base, color)


    def bind_expression_menu(menu, path, first, offered):
        """Link the native selector to independent optical grids and mouth surfaces."""
        from common import brow_v8, eyemotion_v8, oralmotion_v8
        from common.posekeys_v8 import follow

        if not offered or len({e.name for e in offered}) != len(offered):
            raise ValueError("An expression sheet must have unique, non-empty entries")
        oralmotion_v8.check_sheet(offered)
        eyemotion_v8.bind(menu, path, first, offered)
        oralmotion_v8.bind(menu, path, first, offered)
        brow_v8.bind(menu, path, first, offered)
        # Reuse the local limbal mask; a glint brightens only the iris, not the face.
        shine = _shine(offered)
        overlays = _lens_overlays(offered)
        glint_images = {}
        for side, label in ((1, "L"), (-1, "R")):
            material = bpy.data.objects["head_iris_" + label].active_material
            visibility = eyemotion_v8.glint_visibility(offered, side)
            _bind_glints(material.node_tree, side, glint_images, shine, visibility, menu, path, first)
            _bind_overlays(material.node_tree, overlays, menu, path, first)
            light = material.node_tree.nodes["V8_CrescentSpark"]
            follow(light.inputs["Strength"], "default_value", shine, menu, path, first)
        menu["v8_expression_count"] = len(offered)
        menu["v8_menu_path"] = path
        menu["v8_first"] = first
        menu["v8_version"] = _CONFIG["revision"]
        menu.update_tag()
        bpy.context.view_layer.update()
