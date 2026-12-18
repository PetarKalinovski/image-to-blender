"""Run after finish.py to verify that the previous scene was carried forward."""

import bpy

actor = bpy.context.scene.objects.get("Performer")
if actor is None or not actor.data.materials:
    raise ValueError("Expected the finish job to assign a material")
print("Reviewed", actor.name, len(actor.data.polygons), "faces")
