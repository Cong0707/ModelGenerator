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
