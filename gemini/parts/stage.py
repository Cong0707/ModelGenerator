from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Area lights, toon key and orthographic rig for this portrait."""
    import bpy
    import math
    from mathutils import Vector
    from common import toon

    def _studio(bpy, scene, center, samples):
        """The hair HD rig illuminates non-toon surfaces. TOON_KEY drives the drawn ones."""
        from mathutils import Vector
        from common import toon

        render = scene.render
        render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = samples
        render.resolution_percentage = 100
        render.use_border = render.use_motion_blur = False
        render.film_transparent = True
        render.image_settings.file_format = "PNG"
        render.image_settings.color_mode = "RGBA"
        render.image_settings.color_depth = "8"
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        key = scene.objects["TOON_KEY"]
        # Preserve the saved key direction and colour. Leave headroom for white socks and cuffs.
        key["level"] = min(float(key.get("level", 1.)), .96)
        key.update_tag()
        for obj in scene.objects:
            if obj.type == "LIGHT":
                obj.hide_render = True
        for name, power, tint, offset in (
            ("TMPKEY", 550, (1., .94, .88), (1.3, -2.6, 1.6)),
            ("TMPFILL", 260, (.82, .88, 1.), (-2., -2., .5)),
            ("TMPRIM", 400, (1., .82, .95), (.3, 2.8, 1.6)),
        ):
            light = bpy.data.lights.new(name, "AREA")
            light.energy, light.color, light.size = power, tint, 2.2
            obj = bpy.data.objects.new(name, light)
            scene.collection.objects.link(obj)
            obj.location = Vector(center) + Vector(offset)
            obj.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()
        world = bpy.data.worlds.new("GeminiReview")
        scene.world = world
        world.use_nodes = True
        bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
        bg.inputs[0].default_value = (.62, .64, .70, 1.)
        bg.inputs[1].default_value = .8
        return toon, key



    def setup(scene, center, samples):
        _, key = _studio(bpy, scene, center, samples)
        key["key_g"], key["key_b"] = 0.975, 0.992
        key["shade_r"], key["shade_g"], key["shade_b"] = 1.035, 0.972, 1.0
        key.update_tag()
        # Match the toon paper white with the physical iris. No high-power lights at macro distance.
        for name, power, color in (("TMPKEY", 54., (1., .89, .87)), ("TMPFILL", 29., (.95, .91, 1.)),
                                    ("TMPRIM", 50., (1., .75, .84))):
            lamp = scene.objects[name].data
            lamp.energy, lamp.color = power, color
        bg = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
        bg.inputs[0].default_value = (.75, .68, .72, 1.)
        bg.inputs[1].default_value = .62
        scene.render.use_sequencer = False
        scene.render.use_compositing = False
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.
        cam = bpy.data.objects.new("V8_Portrait", bpy.data.cameras.new("V8_Portrait"))
        scene.collection.objects.link(cam)
        cam.data.lens, cam.data.sensor_width = 85., 36.
        cam.data.clip_start, cam.data.clip_end = .05, 12.
        scene.camera = cam
        return cam


    def aim(scene, target, view, span, pixels, *, ortho=False, distance=5.):
        cam = scene.camera
        yaw, elevation = map(math.radians, view)
        d = Vector((math.sin(yaw)*math.cos(elevation), -math.cos(yaw)*math.cos(elevation), math.sin(elevation)))
        cam.data.type = "ORTHO" if ortho else "PERSP"
        cam.data.ortho_scale = span
        cam.location = Vector(target) + d * (distance if ortho else span * cam.data.lens / cam.data.sensor_width)
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        scene.render.resolution_x, scene.render.resolution_y = pixels
        bpy.context.view_layer.update()
        toon.pixel(scene)
