"""Fit the finished rig in bind space. Never deform a prior take or resample a photograph."""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from . import cervical, complexion, cranium, design, features, mass, mesh_io, posture, stature
from .controls import Params, FEATURES, CRANIUM, CIRCUMFERENCE, PROPORTION, POSTURE


def region(obj, names, hair, ear_links):
    n = obj.name
    if n.startswith(ear_links):
        return "ear_mount"
    if n.startswith(hair):
        return "hair"
    if n.startswith("head_") and n.endswith(("_L", "_R")):
        return "optic." + n[-1]
    if n == "head" or n.startswith(("head_", "ear.")):
        return "face"
    if n == names["torso"]:
        return "torso"
    if n == "neck":
        return "neck"
    for s in "LR":
        if n in (names["upperarm"][s], names["forearm"][s]):
            return "arm." + s
        if n == names["leg"][s]:
            return "leg." + s
        if n in ("hand_" + s, "nails_" + s):
            return "hand." + s
        if n == "toenails_" + s:
            return "foot." + s
    return "surface"


def _read(points):
    xyz = np.empty((len(points), 3), dtype=np.float32)
    points.foreach_get("co", xyz.ravel())
    return xyz


def _store(data, field, coords):
    data.foreach_set(field, np.ascontiguousarray(coords, dtype=np.float32).ravel())


class Surface:
    """Move the sculpt, every keyed pose and its normal anchors in the same absolute frame."""
    def __init__(self, obj, part):
        self.obj, self.part = obj, part
        self.portrait = part in ("hair", "neck", "face", "ear_mount", "optic.L", "optic.R")
        self.body = not self.portrait or part in ("neck", "hair")
        mesh = obj.data
        self.base = _read(mesh.vertices)
        self.keys = {k.name: _read(k.data) for k in mesh.shape_keys.key_blocks} if mesh.shape_keys else {}
        self.anchors = {}
        for a in mesh.attributes:
            if a.domain != "POINT" or a.data_type != "FLOAT_VECTOR":
                continue
            if a.name in ("flat", "rest"):
                self.anchors[a.name] = mesh_io.positions(mesh, a.name)

    def write(self, params):
        mesh = self.obj.data

        def fit(points):
            if self.portrait and params.sculpt:
                points = features.warp(points, params, region="face" if self.part == "ear_mount" else self.part)
            if self.portrait and params.cranium:
                points = cranium.warp(points, params, ear=self.part == "ear_mount" or self.obj.name.startswith("ear."))
            if self.body and params.volume:
                points = mass.warp(points, params, region="surface" if self.part in ("neck", "torso") else self.part)
            if params.posture:
                points = posture.warp(points, params)
            if params.proportions:
                points = stature.warp(points, params, region=self.part)
            return points

        current = fit(self.base)
        _store(mesh.vertices, "co", current)
        for name, points in self.keys.items():
            _store(mesh.shape_keys.key_blocks[name].data, "co", fit(points))
        for name, points in self.anchors.items():
            _store(mesh.attributes[name].data, "vector", fit(points))
        if self.keys:
            mesh.shape_keys.update_tag()
        mesh.update()
        if self.body and "rn" in mesh.attributes and "flat" not in mesh.attributes:
            _store(mesh.attributes["rn"].data, "vector", mesh_io.vertex_field(mesh, "normal"))
        self.obj.update_tag()


def _height_limits(scene, rig, leg_names, barefoot):
    """Stand on the evaluated sole (not the ankle bone); exclude headwear from stature."""
    import bpy
    graph = bpy.context.evaluated_depsgraph_get()

    def z(obj):
        posed = obj.evaluated_get(graph)
        pts = _read(posed.data.vertices)
        row = np.asarray(posed.matrix_world[2])
        return pts @ row[:3] + row[3]

    feet = [scene.objects[n] for n in leg_names if n in scene.objects]
    if not barefoot:
        feet.extend(obj for obj in scene.objects if obj.type == "MESH" and obj.parent == rig
                    and any(g.name.startswith(("foot.", "toe.")) for g in obj.vertex_groups))
    floor = min(float(z(obj).min()) for obj in feet)
    skull = z(scene.objects["head"])
    return floor, float(skull.max()), float(skull.min())


class Fitting:
    """One bind-space source for the saved character and every optional in-memory take."""
    def __init__(self, spec, rig, ctx, *, matrix):
        import bpy
        self.scene, self.rig = bpy.context.scene, rig
        self.camera = self.original_camera = spec["camera"]
        self.simple = spec["foundation"]
        self.everyday = spec.get("everyday", False)
        self.previous = Params()
        self.portrait_ready = False
        self.authored_normals = None
        self.shades = {**design.SKIN_SWATCHES, **design.section("skin_swatches")}
        self.chains = tuple(ctx.chains.values())
        # These solver links are intentionally not parented in the armature.
        # If a garment has already posed a chain, keep its solved matrices.
        # Otherwise the initial head scale must also carry roots, tips and trims.
        self.hanging = []
        for chain in self.chains:
            if chain.parent != "head":
                continue
            links = [b for b in rig.pose.bones if b.name.startswith(chain.name + ".")]
            if links and all(np.allclose(np.asarray(b.matrix_basis), np.eye(4), atol=1e-6) for b in links):
                self.hanging.extend(b.name for b in links)
        self.transform = rig.matrix_world.copy()
        self.names = design.value("body", "names")
        self.bones = {b.name: (tuple(b.head_local), tuple(b.tail_local)) for b in rig.data.bones}
        self.surfaces = []
        controls = spec["controls"]
        self.ear_links = tuple(spec.get("ear_links", ()))
        prefixes = ("hair_", *spec.get("hair_prefixes", ()))
        for obj in self.scene.objects:
            if obj.type != "MESH" or obj.parent != rig or not len(obj.data.vertices):
                continue
            part = region(obj, self.names, prefixes, self.ear_links)
            if part == "hair" and not controls.hair:
                obj.hide_viewport = obj.hide_render = True
            elif matrix or controls.reshape:
                self.surfaces.append(Surface(obj, part))

    def joints(self, params):
        import bpy
        from .rig import attach
        rig = self.rig

        def warp(pts, *, ear=False):
            pts = features.warp(pts, params, region="face" if ear else "hair") if params.sculpt else pts
            if params.cranium:
                pts = cranium.warp(pts, params, ear=ear)
            if params.volume:
                pts = mass.warp(pts, params, region="joint")
            if params.posture:
                pts = posture.warp(pts, params)
            return stature.warp(pts, params, region="joint") if params.proportions else pts

        old = np.asarray(list(self.bones.values()), dtype=float)
        target = warp(old.reshape(-1, 3)).reshape(old.shape)
        if params.cranium or params.sculpt:
            follows = [n.startswith(self.ear_links) for n in self.bones]
            if any(follows):
                target[follows] = warp(old[follows].reshape(-1, 3), ear=True).reshape(-1, 2, 3)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            for name, (a, b) in zip(self.bones, target):
                bone = rig.data.edit_bones[name]
                bone.head, bone.tail = a, b
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        attach(rig, (replace(c, pts=warp(c.pts, ear=c.name.startswith(self.ear_links))) for c in self.chains))

    def place(self, params):
        import bpy
        from mathutils import Matrix, Vector
        rig = self.rig
        rig.matrix_world = self.transform
        bpy.context.view_layer.update()
        if self.hanging:
            from .placement import carry
            carry(rig, self.hanging, "head")
        floor, crown, chin = _height_limits(self.scene, rig, self.names["leg"].values(), self.simple)
        # The preceding four fields have changed bone lengths and relative volume.
        # Only the residual physical-unit calibration is uniform.
        target = params.height
        scale = target / (crown - floor)
        shift = -floor * scale
        relative_head = stature.head_scale(params) if params.proportions else 1.
        if self.simple:
            relative_head *= float(rig["head_draft_scale"]) / 1.08
        frame = Matrix.Translation((0., 0., shift)) @ Matrix.Scale(scale, 4)
        rig.matrix_world = frame @ self.transform
        cam = self.original_camera
        face = frame @ Vector(cam["portrait"])
        if self.simple:
            face.z = ((crown + chin) * .5 - .018 * relative_head) * scale + shift
        elif params.proportions or params.posture:
            face.z = ((crown + chin) * .5 - .017 * relative_head) * scale + shift
        self.camera = dict(cam, portrait=tuple(face), detail=cam["detail"] * scale * relative_head)
        if target and not self.simple:
            self.camera.update(center=tuple(frame @ Vector(cam["center"])), span=cam["span"] * scale)
        if self.scene.camera and target:
            self.scene.camera.location.z = self.camera["center"][2]
            self.scene.camera.data.ortho_scale = self.camera["span"]
        bpy.context.view_layer.update()
        return dict(hanging_links=len(self.hanging), head_draft_scale=rig.get("head_draft_scale"),
                    floor_m=floor * scale + shift, crown_m=crown * scale + shift,
                    head_m=(crown - chin) * scale, heads=(crown - floor) / (crown - chin),
                    bind_to_world=scale, sole_before_m=floor, crown_before_m=crown)

    def apply(self, params):
        before = self.previous
        head = params.changed(before, FEATURES + CRANIUM)
        body = params.changed(before, CIRCUMFERENCE)
        frame = params.changed(before, PROPORTION + POSTURE)
        if body or head or frame:
            for surface in self.surfaces:
                if frame or (body and surface.body) or (head and surface.portrait):
                    surface.write(params)
            self.joints(params)
        if not self.portrait_ready or head or frame:
            from . import midface
            self.authored_normals = midface.fit(self.scene.objects, self.authored_normals)
            self.portrait_ready = True
        values = self.place(params)
        if params.skin_tone != before.skin_tone:
            values["skin"] = complexion.apply(self.scene, params.skin_tone, self.shades)
        if "nape_blend" not in self.scene.objects["head"].data.attributes or params.skin_tone != before.skin_tone:
            cervical.shade_bridge(self.scene, params.skin_tone, self.shades)
        for k, v in asdict(params).items():
            if v is not None:
                self.rig["model_" + k] = v
        self.previous = params
        print("FIT", asdict(params), values, flush=True)
        return values
