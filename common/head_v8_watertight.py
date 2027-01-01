"""连续闭壳细雕：只移动同一套顶点，保留睑缘、口腔与绘制 UV 的对应关系。"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from common import head as source_head
from common.design import section, value
from common.runtime import NATIVE

_form = section("head_v8_watertight")

def _band(key, z):
    start, stop = _form[key]
    return source_head.ss(*start, z) * source_head.ss(*stop, z)

def _silhouette(q, rows, cols):
    """Sculpt the anterior meridian, leaving projection, eye seats and UVs fixed."""
    ring = q[:-2].reshape(rows, cols, 3)
    x, y, z = (ring*1000.).transpose(2, 0, 1)
    ax = np.abs(x)
    ss = source_head.ss
    # Millimetres, z and forward depth: round chin, labiomental hollow, lower
    # lip, stomion, upper lip, philtrum, underside of the nose, tip and radix.
    keys = np.array(_form["meridian_mm"])
    height = z[:,0].copy()
    # Only the orbits and lip seat are needed here; the normalized ridge follows fitting.
    profile = PchipInterpolator(*keys.T)
    meridian = profile(z.clip(*keys[[0,-1],0]))
    correction = (-meridian - y[:, :1]) * ss(*_form["profile_fade"], z)
    # Spread the sagittal correction over the dorsum without moving the sockets.
    width = 13.8 - 7.15*ss(*_form["bridge"], z) + 8.2*ss(*_form["chin"], z)
    gain = np.exp(-(ax/width)**2) * ss(18.,11.,ax) * ss(-23.,-42.,y)
    y += gain*correction
    # The philtrum blends to the cheeks on a broad pad, not a pinched tube.
    # Roll the tip over a wider saddle. Fade this change out before the lip bed.
    alar = ss(*_form["alar"], z)
    foot, tip = _form["saddle_mm"]
    saddle = foot + (tip - foot)*alar
    base = .035*ax**2 + (1.0 + 4.95*alar)*(1.-np.exp(-(ax/saddle)**2))
    model = -meridian + base
    influence = _band("philtrum", z)*ss(17.,7.,ax)*ss(-35.,-48.,y)
    y += influence*(model-y)
    # Evener tangents along the nasal wall and around the lip corners.
    ease = _band("nasal_wall", z)*ss(29.,13.,ax)*ss(0.8,5.4,ax)*ss(-29.,-45.,y)
    for _ in range(22):
        laplace = .24*(np.roll(y,1,1)+np.roll(y,-1,1)-2*y) + .16*(np.roll(y,1,0)+np.roll(y,-1,0)-2*y)
        y += ease*laplace
    # Keep the same bottom pole and screen-space chin. Ease the underside
    # towards a tangent under the jaw before it meets the ear and the neck.
    underside = ss(*_form["underside"], z)*ss(-28.,-46.,y)
    y -= 3.2*underside*(1.-gain)
    # Preserve the chin pole, carving a single smooth mandibular arc rather
    # than a second hollow where the underside meets the back of the jaw.
    axis, values = _form["jaw_mm"]
    mandible = PchipInterpolator(axis, values)
    depth = y[:,cols//2]
    dz = mandible(depth.clip(axis[0], axis[-1])) - z[:, cols//2]
    # Posterior depth repeats above the occiput; never move those rings.
    dz *= ss(-53.,-44.,depth)*ss(34.,19.,depth)*ss(*_form["mandible"], height)
    z += dz[:,None]*ss(17.,3.,ax)*ss(-.1,.58,(y-y[:,:1])/np.maximum(1.,depth-y[:,0])[:,None])
    # A shallow round section through the oblique chin keeps the highlight on
    # a single curved cheek. A hard radial cutoff produces two competing rims.
    half = np.maximum(ax.max(1,keepdims=True),1.e-4)
    j = np.argmax(ax,axis=1)
    at_side = np.take_along_axis(y,j[:,None],axis=1)
    roll = np.sqrt(np.maximum(0.,1.-(ax/half)**2))
    smooth_side = at_side+(y[:,:1]-at_side)*roll
    a = _band("chin_arc", z)*ss(.10,.48,ax/half)
    a *= ss(.02,.34,(at_side-y)/np.maximum(at_side-y[:,:1],.1))
    y += .71*a*(smooth_side-y)
    # Diffuse across the cheek-to-jaw tangent but do not interfere with the
    # eye or mouth UVs or the half-width profile at a given height.
    arc_weight = _band("jaw_arc", z)*ss(9.,22.,ax)*ss(.005,.19,(at_side-y)/np.maximum(at_side-y[:,:1],.1))
    for _ in range(85):
        average = .32*(np.roll(y,1,0)+np.roll(y,-1,0))+.18*(np.roll(y,1,1)+np.roll(y,-1,1))
        y += arc_weight*(average-y)
    ring[...,1] = .001*y
    ring[...,2] = .001*z
    q[-2] = ring[0].mean(0)
    return q


def _continuous_detail(points, shape):
    """All displaced surfaces share the original welded skull, including the closed sockets."""
    from common.face_v8 import EYE_Z, LID_X, EYE_HALF, MOUTH_Z, orbit_y, lid_bounds, iris_r2

    q = np.asarray(points, dtype=float).copy()
    x, y, z = q.T.copy()
    ss = source_head.ss
    ax = np.abs(x)
    centre, radius, taper, pinch = _form["jaw"]
    jaw = np.exp(-((z-centre)/radius)**2)
    # Tighten the actual skull, not the camera. Hold the nape where it meets the neck.
    face = ss(.070,-.010,y)
    # Broaden the mandibular arc at the cheek cut, hold the eye and neck register.
    centre, radius, span, support = _form["support"]
    jaw_support = np.exp(-((z-centre)/radius)**2)*ss(*span, z)
    q[:,0] = x*(1.-(taper+pinch*jaw)*(.48+.52*face) + support*jaw_support)
    # Round the temporal plane out behind the canthus. Without the zygomatic
    # shelf a pencil-width tail wraps halfway back toward the ear in profile.
    low, high, amount = _form["temple"]
    temple = ss(*low, z)*ss(*high, z)
    q[:,0] += amount * np.sign(x)*ss(.042,.064,ax)*ss(.027,-.014,y)*temple
    centre, radius, amount = _form["chin_tip"]
    tip = np.exp(-((z-centre)/radius)**2)*ss(.026,.012,ax)
    q[:,0] += amount*x*tip
    drop, z0, z1 = _form["dome"]
    q[:,2] -= drop * ss(z0, z1, z)
    inset, z0, z1 = _form["occiput"]
    q[:,1] = y - inset*ss(.042,.101,y)*ss(z0, z1, z)
    x, y, z = q.T.copy()
    ax = np.abs(x)
    front = ss(-.001,-.021,y)

    def relief(fields, origin=0.):
        for weight, cx, cz, sx, sz in fields:
            yield weight * np.exp(-((ax-cx)/sx)**2 - ((z-(cz+origin))/sz)**2)

    surface = sum(relief(_form["relief"]))
    q[:,1] += front * sum(relief(_form["lips"], MOUTH_Z), surface)
    t = (ax-LID_X)/EYE_HALF
    lo, hi = lid_bounds(t,1)
    # Smooth elliptical falloff outside the opening avoids a canthus-to-cheek crease.
    slope, radius, scale = _form["orbit"]
    d = (np.sqrt(t*t + ((z-EYE_Z-slope*t)/radius)**2)-1.)*scale
    interior = 1. - ss(.0009,.0188,d)
    domain = interior * ss(-.002,-.015,y) * ss(.0040,.0135,ax)
    domain *= 1. - ss(.055,.065,ax)
    depth, falloff, minimum = _form["recess"]
    recess = np.maximum(minimum, depth * np.maximum(0., 1. - falloff*iris_r2(x,z))**1.45)
    base = orbit_y(x,z) + recess
    edge = np.maximum(0., 1. - np.minimum(t*t,1.))**.44
    # The margin returns under the skin. Upper ridge, sulcus and infraorbital pad
    # are three different smooth fields, not tubes laid onto the face.
    a, b, c = _form["upper"]
    upper = a*np.exp(-((z-hi-b)/c)**2)
    a, b, c = _form["fold"]
    fold = a*np.exp(-((z-hi-b)/c)**2)
    a, b, c = _form["lower"]
    pad = a*np.exp(-((z-lo+b)/c)**2)
    base += edge*(fold-upper-pad)
    q[:,1] += domain*(base-q[:,1])
    # C2 blend into the lower cheek: diffuse the high-frequency orbital seam only
    # outside the eyelid. Keep welded rings, x/z projection and all ocular seats.
    rows, cols = shape
    surface = q[:-2,1].reshape(rows,cols)
    w = (front * ss(.0008,.006,lo-z)*ss(.038,.019,lo-z)*ss(.008,.019,ax)*ss(.066,.043,ax))[:-2]
    w = w.reshape(rows,cols)
    for _ in range(72):
        mean = .35*(np.roll(surface,1,0)+np.roll(surface,-1,0)) + .15*(np.roll(surface,1,1)+np.roll(surface,-1,1))
        surface += .75*w*(mean-surface)
    # Ease the remaining orbital break below the outer corner over many rings.
    # Preserve all anterior points carrying the eye stack and the central mouth.
    mask = _band("outer_fade", z)*ss(.025,.048,ax)*ss(.028,-.004,y)
    mask *= ss(.001,.009,lo-z)
    field = q[:-2].reshape(rows,cols,3)
    for _ in range(58):
        avg = .5*(np.roll(field[...,1],1,0)+np.roll(field[...,1],-1,0))
        field[...,1] += .74*mask[:-2].reshape(rows,cols)*(avg-field[...,1])
    return _silhouette(q, rows, cols)


def geometry(h):
    """Compute the final vertices before normal mixing in the authoring host."""
    q = source_head.vault(_continuous_detail(source_head.polished_points(h), h.rings.shape[:2]), h)
    # Extend only after the shared meridian and jaw have been sculpted: altering
    # the latitude grid would clamp the lowest samples to the same chin station.
    length = value("head", "jaw_extension")
    if length:
        from common.face_v8 import EYE_Z, MOUTH_Z
        x, y, z = q.T
        chin = q[-2, 2]
        height = EYE_Z - chin
        if not -.5*(MOUTH_Z - chin) < length < height:
            raise ValueError("下颏伸长量超出眼口基准范围")
        front = source_head.ss(0., q[-2, 1], y)
        # Preserve the cheek volume while fixing the lip, orbital and neck seats.
        x *= 1. + (np.sqrt(height/(height + length))-1.)*front*source_head.ss(EYE_Z, MOUTH_Z, z)
        z -= length*front*source_head.ss(MOUTH_Z, chin, z)
    return q


if NATIVE:
    def build(ctx, h, mat):
        verts = geometry(h)
        # Suppress only the internal inverted-hull glint on the steep nasal wall.
        x, y, z = verts.T
        trim = source_head.ss(.061,.049,np.abs(x))*source_head.ss(-.020,-.038,y)
        trim *= _band("trim_z", z)
        trim *= .48 + .52*source_head.ss(.0015,.010,np.abs(x))
        obj = ctx.mesh("head", verts, h.faces, mat, "head", h.uv, outline=value("head", "outline"),
                       thick_w=h.thick*(1.-trim), normals="auto", fine=0)
        # Keep the actual lid and cheek rolls in the normal field under the controlled skin shading.
        obj.data.update()
        normals = np.asarray([v.normal[:] for v in obj.data.vertices])
        x, y, z = verts.T
        mix = source_head.ss(-.003,-.03,y)*_band("normal_z", z)
        source_head.set_normals(obj,h.normals + .48*mix[:,None]*(normals-h.normals))
        obj["face"] = 1
        def taper_outline(_rig):
            outline = obj.modifiers.get("Outline")
            if outline:
                # Nonzero: avoid coplanar inverted hulls at zero-painted weights.
                outline.thickness_vertex_group = .065
        ctx.after.append(taper_outline)
        return obj
