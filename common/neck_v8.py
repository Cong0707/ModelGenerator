"""Fit the nape, shoulder break and any attached collar before skinning (metres)."""
from __future__ import annotations

from common.design import value

_NECK = value("neck_v8", "neck")
_YOKE = value("neck_v8", "yoke")
_COLLAR = value("neck_v8", "collar", {})

def _ease(z: float, lo: float, hi: float) -> float:
    t = min(1.0, max(0.0, (z - lo) / (hi - lo)))
    return t * t * (3.0 - 2.0 * t)


def _neck(x: float, y: float, z: float):
    # Preserve the flared insertion and the slope under the jaw.
    base, centre, top = _NECK["levels"]
    waist = _ease(z, base, centre)
    jaw = _ease(z, centre, top)
    nx, ny = _NECK["narrow"]
    rx, ry = _NECK["release"]
    sx = 1.0 - nx * waist + rx * jaw
    sy = 1.0 - ny * waist + ry * jaw
    lo, hi, shift = _NECK["lean"]
    return x * sx, y * sy - shift * _ease(z, lo, hi), z


def _yoke(x: float, y: float, z: float):
    # Hide the upper edge of the torso inside the neck without pulling the clavicle.
    taper = _ease(z, *_YOKE["taper"])
    shoulder = _ease(abs(x), *_YOKE["span"])
    lateral = taper + shoulder * (_ease(z, *_YOKE["rise"]) - taper)
    gain, axis = _YOKE["gain"], _YOKE["axis"]
    front, back, low, high, shift = _YOKE["tuck"]
    tuck = shift * _ease(-y, front, back) * _ease(z, low, high)
    return x * (1.0 - gain * lateral), axis + (y - axis) * (1.0 - gain * taper) + tuck, z


def _collar(x: float, y: float, z: float):
    # Both plies follow one field, including the notch at the front.
    lo, hi, gain = _COLLAR["across"]
    sx = 1.0 - gain * _ease(z, lo, hi)
    lo, hi, gain = _COLLAR["depth"]
    sy = 1.0 - gain * _ease(z, lo, hi)
    front = _ease(-y, *_COLLAR["front"])
    base = front * (1.0 - _ease(z, *_COLLAR["base"]))
    lo, hi, gain = _COLLAR["notch"]
    notch = front * (1.0 - _ease(abs(x), lo, hi))
    across = x * sx * (1.0 - gain * notch)
    a, b, c, d = _COLLAR["arch"]
    bow = _ease(abs(across), a, b) * (1.0 - _ease(abs(across), c, d))
    a, b, c, d = _COLLAR["rim"]
    bow *= _ease(z, a, b) * (1.0 - _ease(y, c, d))
    lo, hi, gain = _COLLAR["drop"]
    depth, lower, raise_by = _COLLAR["shift"]
    axis = _YOKE["axis"]
    return (
        across,
        axis + (y - axis) * sy - depth * base,
        z - gain * _ease(z, lo, hi) - lower * base + raise_by * bow,
    )


_PARTS = {_NECK["name"]: (_neck, _NECK["levels"][0])}
for _name in (value("body", "names")["torso"], *value("neck_v8", "followers", ())):
    _PARTS[_name] = (_yoke, _YOKE["taper"][0])
for _name in _COLLAR.get("names", ()):
    _PARTS[_name] = (_collar, _COLLAR["across"][0])


def fit(objects) -> dict:
    """Fit only the provided local meshes; preserve weights, point order and UVs."""
    counts = {}
    for obj in objects:
        if obj.name not in _PARTS or obj.type != "MESH":
            continue
        deform, floor = _PARTS[obj.name]
        mesh = obj.data
        changed = []
        for vertex in mesh.vertices:
            x, y, z = vertex.co
            if z <= floor:
                continue
            vertex.co = deform(x, y, z)
            changed.append(vertex.index)
        mesh.update()
        # An existing receiver already carries these point attributes. A cold build
        # instead writes them in Ctx.finish, from the fitted geometry.
        rest = mesh.attributes.get("rest")
        rn = mesh.attributes.get("rn")
        if rest and rn:
            for i in changed:
                rest.data[i].vector = mesh.vertices[i].co
                rn.data[i].vector = mesh.vertices[i].normal
        counts[obj.name] = len(changed)
    return {"parts": counts, "vertices": sum(counts.values())}
