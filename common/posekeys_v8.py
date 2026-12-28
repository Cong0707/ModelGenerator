"""Native V8 pose-space curves. One menu input, no file-load code or custom namespace."""
from __future__ import annotations

import numpy as np

from common.design import value


def follow(owner, prop, values, menu, path, first):
    """Install a lookup curve on a scalar property, indexed by the native enum."""
    from common import expressions

    count = len(value("expressions", "sheet"))
    samples = np.asarray(values, dtype=float)
    if not count or samples.shape != (count,) or not np.all(np.isfinite(samples)):
        raise ValueError(f"Expected {count} finite values for {prop}")
    anim = owner.id_data.animation_data
    if anim:
        # An ID-level custom property already supplies the complete driver path.
        data_path = prop if owner == owner.id_data else owner.path_from_id(prop)
        if anim.drivers.find(data_path) is not None:
            raise ValueError(f"Already driven: {data_path}")
    curve = owner.driver_add(prop)
    if isinstance(curve, list) or curve.driver is None:
        raise ValueError(f"Not a scalar driver: {prop}")
    # Newly allocated curves may include a default identity mapping.
    curve.keyframe_points.clear()
    for variable in list(curve.driver.variables):
        curve.driver.variables.remove(variable)
    expressions._follow(curve.driver, menu, path, first)
    for mod in list(curve.modifiers):
        curve.modifiers.remove(mod)
    for i, sample in enumerate(samples):
        point = curve.keyframe_points.insert(i, float(sample))
        point.interpolation = "LINEAR"
    curve.update()
    return curve


def morph(obj, name, coords, values, menu, path, first):
    """Add a relative target in undeformed object space without touching Basis."""
    target = np.ascontiguousarray(coords, dtype=np.float32)
    if target.shape != (len(obj.data.vertices), 3) or not np.isfinite(target).all():
        raise ValueError(f"Bad V8 target for {obj.name}/{name}: {target.shape}")
    if abs(float(values[0])) > 1.e-8:
        raise ValueError(f"Rest expression must keep the approved Basis: {name}")
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    keys = obj.data.shape_keys
    if name in keys.key_blocks:
        raise ValueError(f"Duplicate key {name} on {obj.name}")
    key = obj.shape_key_add(name=name, from_mix=False)
    key.relative_key = keys.reference_key
    key.data.foreach_set("co", target.ravel())
    key.slider_min = min(0., float(min(values)))
    key.slider_max = max(1., float(max(values)))
    key.value = 0.
    follow(key, "value", values, menu, path, first)
    obj.data.update()
    return key
