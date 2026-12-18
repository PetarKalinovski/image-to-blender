"""One optional Blender job. The runner opens and saves the scene."""

import bpy

for obj in bpy.context.scene.objects:
    if obj.type == "MESH":
        obj.name = "Performer"
        if not obj.data.materials:
            material = bpy.data.materials.new("Clay")
            material.diffuse_color = (0.34, 0.53, 0.68, 1.0)
            obj.data.materials.append(material)
