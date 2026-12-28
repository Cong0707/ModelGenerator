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
    # The physical limbus is a single tilted plane. Blend to the curved canthal
    # support *outside* the iris: the centre-to-rim chord must retain full sag.
    lateral = np.maximum(np.abs(dx+IRIS_INSET)-IRIS_X, 0.)
    # Recess the whole assembly, including the lids carried by the same skin.
    origin, recess, x_slope, z_slope, curvature = _ORBIT
    return origin + recess + x_slope*dx + z_slope*dz + curvature*lateral*lateral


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


def grid(ctx, front_y, name, material, x, z, offset, uv, *, reverse=False, fixed_y=None, keep=None, back_gap=None):
    """All control points, including both edges of each eyelash, follow the same skin."""
    x, z = np.broadcast_arrays(x, z)
    skin = front_y(x, z)
    y = skin - offset if fixed_y is None else fixed_y
    offset = skin - y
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
    z = lo + height*(hi-lo)
    r2 = iris_r2(x,z)
    # The white has its own opening. It is not a cut in the continuous head shell.
    keep = None
    if not shadow:
        keep = np.maximum.reduce([r2[:-1,:-1],r2[1:,:-1],r2[:-1,1:],r2[1:,1:]]) >= .944
    y = orbit_y(x,z) - (.00075 if shadow else .00018)
    return add(name, mat, x, z, 0., ((u+1.)*.5, v), fixed_y=y, keep=keep)


def iris_surface(add, side, name, mat, *, cornea=False):
    cx = side * (EYE_X - IRIS_INSET)
    u, v = np.meshgrid(np.sin(np.linspace(-1.569, 1.569, 161)), np.linspace(0., 1., 109))
    x = cx + IRIS_X*u
    lo, hi = lid_bounds((x - side*LID_X)/EYE_HALF, side)
    half = IRIS_Z*np.sqrt(np.maximum(0., 1. - u*u))
    bottom = np.maximum(lo + .00002, EYE_Z - half)
    top = np.minimum(hi - .00002, EYE_Z + half)
    z = np.where(v <= .5, bottom + 2.*v*(EYE_Z-bottom), EYE_Z + (2.*v-1.)*(top-EYE_Z))
    w = (z-EYE_Z)/IRIS_Z
    depth = np.clip(1.-u*u-w*w, 0., 1.)
    y = orbit_y(x,z) - .00045 + _CONFIG["iris_depth"]*depth
    if cornea:
        y = orbit_y(x,z) - .00094 - _CONFIG["cornea_depth"]*depth
    obj = add(name, mat, x, z, 0., ((1.+u)*.5, (1.+w)*.5), fixed_y=y)
    if not cornea:
        obj["parabola_mm"] = _CONFIG["iris_depth"] * 1000.
        obj["axis_mm"] = [2*IRIS_X*1000., 2*IRIS_Z*1000.]
    if cornea:
        nx, nz = .85*u, .85*w
        ny = -np.sqrt(1. - nx*nx - nz*nz)
        obj.data.normals_split_custom_set_from_vertices(np.stack([nx,ny,nz],axis=-1).reshape(-1,3).tolist())
    return obj


def _lashes(add, side, upper, lower, crease):
    # The temporal sweep and each tuft share a measured lash root with the motion rig.
    t = np.sin(np.linspace(-1.563,1.563,201))
    x = side*(LID_X+t*EYE_HALF)
    lo, hi = lid_bounds(t*side,side)
    thick = .001*_BRUSH(t)
    lower_edge = _lash_root(hi, t)
    upper_edge = lower_edge + thick
    sweep = np.linspace(0.,1.,35)[1:]
    wing_span, rise, sag = _LASH["wing"]
    wing_x = x[-1]+side*wing_span*sweep
    wing_z = lower_edge[-1]+rise*sweep - sag*np.sin(np.pi*sweep)
    feather = PchipInterpolator([0., .27, .62, 1.], [thick[-1], *_LASH["feather"]])(sweep)
    def band(name, mat, x, z0, z1, gap, rear=None):
        s, v = np.meshgrid(np.linspace(0.,1.,len(x)), np.linspace(0.,1.,BAND_ROWS))
        z = z0+(z1-z0)*v
        if rear is not None:
            gap = gap+.00040*np.sin(np.pi*v)
        return add(name,mat,x,z,gap,(s,v),reverse=side<0,back_gap=rear)
    weight = np.maximum(0.,1.-t*t)**.48
    base_gap, belly, slope, tip_gap, tip_gain = _LASH["sweep_depth"]
    extent = np.r_[base_gap+belly*weight+slope*t, tip_gap+tip_gain*sweep]
    band("eyeline",upper,np.r_[x,wing_x],np.r_[lower_edge,wing_z],
         np.r_[upper_edge,wing_z+feather],extent,.00006)
    ink = t > -.44
    thin, mid, outer = _LASH["lower_width"]
    fine = (thin+mid*weight+outer*np.maximum(t,0.)**8)*np.clip((t+.45)/.38,.02,1.)
    band("lowerline",lower,x[ink],(lo-.53*fine)[ink],(lo+.47*fine)[ink],.00064,.000065)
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
         EYE_Z+.001*join[::-1],.00121,.00006)
    fold = (t>-.91)&(t<.64)
    crease_gap, tilt = _LASH["crease_offset"]
    z = upper_edge[fold]+crease_gap+tilt*t[fold]
    w = .00002+.00052*np.sin(np.linspace(0.,np.pi,len(z)))
    band("crease",crease,x[fold],z-w,z+w,.0002)
    def tuft(name, mat, t0, span, lift, width, base, sign, fan=0.):
        # Both faces meet at a rolled edge. Bases overlap the solid liner; tips lean out in Y.
        a, b = np.meshgrid(np.linspace(0.,1.,22), np.linspace(-.5,.5,7))
        cross = width * (1.-.987*a)**1.13
        spread = cross*b
        x = side * (LID_X + t0*EYE_HALF + span*(a + .42*a*(1.-a)) - sign*spread*.78)
        z = base + sign*lift*(-.19*a+1.19*a*a)-sign*.00018*np.sin(np.pi*a) + .67*spread
        if sign > 0:
            # Keep the return corner of each tuft inside the stroke at rest.
            z -= .00115*np.maximum(1.-a/.33,0.)**2*np.maximum(2.*b,0.)
        root_u = (np.arcsin(t0)/3.126+.5)*(len(t)-1)/(len(wing_x)+len(t)-1) if sign > 0 else (np.arcsin(t0)/3.126+.5)
        tex_u = root_u + (1.-root_u)*a**3
        if sign > 0:
            gap = .00224 + (.00116+fan)*a**.80 + .00015*(1.-a)*(1.-4*b*b)
            back = gap - .000055 - .00098*(1.-a)**1.25
        else:
            gap = .00070 + .00042*a
            back = gap - .00006 - .00032*(1.-a)
        add(name,mat,x,z,gap,(tex_u,b+.5),reverse=side<0,back_gap=back)
    for k,(pos,dx,dz,width) in enumerate(_LASH["upper_tufts_mm"], 1):
        base = np.interp(pos,t,lower_edge+_LASH["tuft_height"]*thick)
        tuft(f"lash_{k}",upper,pos,dx/1000.,dz/1000.,width/1000.,base,1,_LASH["fan"])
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
    arc = y + .064*(1.-x*x) + .024*x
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
    wash(paint["core"], inside)
    wash(_CONFIG["limbus_rgb"], smooth(.961,1.033,r))
    a = np.clip(np.rint(rgb),0,255).astype(np.uint8)
    rgba = np.empty((n,n,4),np.uint8)
    rgba[...,:3], rgba[...,3] = a, 255
    return rgba


def iris_pixels(side, n=2048):
    """Compose glints in the refracted iris frame; both layers track gaze together."""
    from common import facedraw
    from common.drawing import skia

    rgba = iris_pigment(side, n)
    paint = _CONFIG["iris_profiles"][iris_tag(side)]
    marks = paint.get("catchlights", _CONFIG["catchlights"])
    if not marks:
        return rgba
    surface = skia.Surface(n,n)
    cv = surface.getCanvas()
    cv.translate(n/2,n/2)
    cv.scale(n/2,n/2)
    shapes = {"oval": facedraw.ell, "sparkle": facedraw._sparkle}
    for shape, centre, rx, ry, color, opacity, blur in marks:
        x, y = paint["glint_origin"] if centre is None else centre
        cv.drawPath(shapes[shape](x, y, rx, ry), facedraw.ink(color, opacity, blur=blur))
    highlights = np.empty_like(rgba)
    info = skia.ImageInfo.Make(n,n,skia.kRGBA_8888_ColorType,skia.kUnpremul_AlphaType)
    surface.readPixels(info, highlights, n*4,0,0)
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
        return face.save_png(str(path), iris_pixels(side))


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
            link(d.outputs["Value"], projected.inputs[i])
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
        ramp.inputs["To Max"].default_value = 0.55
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
        across.inputs["From Max"].default_value=.29
        across.inputs["To Min"].default_value=.24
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
        links.new(ramp.outputs[0],soft.inputs[1])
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


    def bind_expression_menu(menu, path, first, offered):
        """Link the native selector to independent optical grids and mouth surfaces."""
        from common import eyemotion_v8, oralmotion_v8
        from common.posekeys_v8 import follow

        if not offered or len({e.name for e in offered}) != len(offered):
            raise ValueError("An expression sheet must have unique, non-empty entries")
        oralmotion_v8.check_sheet(offered)
        eyemotion_v8.bind(menu, path, first, offered)
        oralmotion_v8.bind(menu, path, first, offered)
        # Reuse the local limbal mask; a glint brightens only the iris, not the face.
        shine = _shine(offered)
        for side in ("L", "R"):
            material = bpy.data.objects["head_iris_" + side].active_material
            light = material.node_tree.nodes["V8_CrescentSpark"]
            follow(light.inputs["Strength"], "default_value", shine, menu, path, first)
        menu["v8_expression_count"] = len(offered)
        menu["v8_menu_path"] = path
        menu["v8_first"] = first
        menu["v8_version"] = _CONFIG["revision"]
        menu.update_tag()
        bpy.context.view_layer.update()
