"""Attribute-driven washes on copies of a hair material, never its shared shader group."""
from __future__ import annotations

import numpy as np

from .runtime import NATIVE

if NATIVE:
    from . import bl, hairlook


def point_field(mesh, name, values):
    """Store one scalar or a triple per control point in mesh order."""
    data = np.asarray(values, dtype=np.float32)
    count = len(mesh.vertices)
    if data.shape == (count,):
        kind, field = "FLOAT", "value"
    elif data.shape == (count, 3):
        kind, field = "FLOAT_VECTOR", "vector"
    else:
        raise ValueError(f"{name}: expected {count} scalars or triples, got {data.shape}")
    attr = mesh.attributes.get(name) or mesh.attributes.new(name, kind, "POINT")
    attr.data.foreach_set(field, data.ravel())


class _Layer:
    def __init__(self, source):
        self.source = source
        self.mat = source.copy()
        self.net = hairlook.Net(self.mat.node_tree)
        self.inputs = self.net.nt.nodes["TOON"].inputs

    def field(self, name):
        return self.net.sep(self.net.attr(name, "Vector"))

    def read(self, socket):
        link = bl.source(socket)
        return hairlook.Val(self.net, link) if link is not None else socket.default_value

    def wash(self, cover, warm, rows, cool=None):
        """Blend two stops, optionally a cross-light, over each existing input."""
        for name, start, end, light, gain in rows:
            socket = self.inputs[name]
            colour = self.net.mix(warm, start, end)
            if light is not None:
                if cool is None:
                    raise ValueError(f"Missing cross-light weight for {name}")
                colour = self.net.mix(cool, colour, light)
            weight = cover if gain is None else gain * cover
            self.net.put(socket, self.net.mix(weight, self.read(socket), colour))

    def damp(self, cover, pairs):
        for name, reduction in pairs:
            socket = self.inputs[name]
            self.net.put(socket, self.read(socket) * (1. - cover * reduction))


def coat(obj, copies, prefix, paint, *, local=False, mode=None):
    """Share a painted copy per (source, variant) within this pass only.

    Local layers override the object slot without replacing the mesh material.
    The caller owns the cache and starts a new one for each independent pass.
    """
    if not NATIVE:
        raise RuntimeError("Hair material editing requires the native host")
    applied = False
    for slot in obj.material_slots:
        source = slot.material
        if not source or not source.name.startswith(prefix):
            continue
        key = source, mode
        if key not in copies:
            layer = _Layer(source)
            paint(layer)
            copies[key] = layer.mat
        if local:
            slot.link = "OBJECT"
        slot.material = copies[key]
        applied = True
    return applied


def _veil(mat, recipe, *, outline=False):
    """One forward layer per front piece, with the original cutouts and shading."""
    from . import toon
    net = hairlook.Net(mat.node_tree)
    if not outline:
        mat.name = "V8_Fringe_" + mat.name
        mat.surface_render_method = "BLENDED"
        mat.use_transparency_overlap = False
    geo = net.n("ShaderNodeNewGeometry")
    axes = net.n("ShaderNodeGroup", node_tree=toon.head_axes())
    view = hairlook.Val(net, geo.outputs["Incoming"])
    front = net.dot(view, hairlook.Val(net, axes.outputs["Front"]))
    switch = net.n("ShaderNodeValue", name="V8_FringeEnabled")
    switch.outputs[0].default_value = 1.
    amount = net.sat(hairlook.Val(net, switch.outputs[0]))*net.step(front, *recipe["angles"])
    amount *= net.attr("fringe_window")
    surface = bl.shown(net.nt).inputs["Surface"]
    mix = net.n("ShaderNodeMixShader", name="V8_FrontTransmission")
    clear = net.n("ShaderNodeBsdfTransparent")
    if outline:
        # A solid inverted hull would show black instead of the animated eye.
        # Lift it only under the window, leaving its thickness and rest intact.
        amount = net.step(amount, .001, .035)
    else:
        net.put(clear.inputs[0], recipe["filter"])
    net.put(mix.inputs[0], amount)
    net.put(mix.inputs[1], bl.fed(surface))
    net.put(mix.inputs[2], clear.outputs[0])
    net.put(surface, mix.outputs[0])


def veil(objects, recipe):
    """A feathered aperture follows the hair, not the pose of a painted brow.
    The actual animated brows, lids and lashes are visible behind it.
    """
    from .catmull import smoothstep
    from .face_v8 import EYE_X, EYE_Z, EYE_HALF
    from .mesh_io import positions

    meshes = {o.name: o for o in objects if o.type == "MESH"}
    brow, lid = recipe["transmission"]
    if not 0. <= min(brow, lid) <= max(brow, lid) < 1.:
        raise ValueError("Front transmission must be between zero and one")
    copies, outlines = {}, {}
    for name in recipe["objects"]:
        obj = meshes[name]
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        x, y, z = positions(obj.data, "rest").T
        dx, dz = np.abs(x), z - EYE_Z
        t = (dx-EYE_X)/(1.2*EYE_HALF)
        field = smoothstep(.023, .045, -y)*smoothstep(.076, .054, dx)
        field *= (.66 + .34*smoothstep(.002, .014, dx))*smoothstep(-.008, .009, dz)
        arch = smoothstep(.018, .006, np.abs(dz - recipe["arch"] + .002*t*t))
        lash = smoothstep(.015, .005, np.abs(dz - recipe["lash"]))
        point_field(obj.data, "fringe_window", field*np.maximum(brow*arch, lid*lash))
        if not coat(obj, copies, recipe["material"],
                    lambda layer: _veil(layer.mat, recipe), local=True):
            raise ValueError(f"No front material on {name}")
        for slot in obj.material_slots:
            source = slot.material
            if not source or not source.name.startswith("LINE_"):
                continue
            if source not in outlines:
                outlines[source] = source.copy()
                _veil(outlines[source], recipe, outline=True)
            slot.link = "OBJECT"
            slot.material = outlines[source]
