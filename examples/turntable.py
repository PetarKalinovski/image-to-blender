"""Load the glazed object, add studio lights and key one revolution over four seconds."""

import math

import bpy
from mathutils import Vector

scene = bpy.context.scene
subject = scene.objects["Ceramic"]
height = subject.dimensions.z
center = Vector((0, 0, height * 0.49))


def aim(data, position):
    obj = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(obj)
    obj.location = Vector(position) * height
    obj.rotation_euler = (center - obj.location).to_track_quat("-Z", "Y").to_euler()
    return obj


def panel(name, position, color, power, width, length):
    light = bpy.data.lights.new(name, "AREA")
    light.shape = "RECTANGLE"
    light.size = width * height
    light.size_y = length * height
    light.energy = power * height**2
    light.color = color
    aim(light, position)


scene.camera = aim(bpy.data.cameras.new("Portrait"), (0, -3.24, 1.47))
scene.camera.data.lens = 98
panel("Key", (-1.9, -1.9, 2.2), (1, 0.94, 0.85), 187, 1.15, 2.2)
panel("Fill", (1.3, -1.6, 0.8), (0.63, 0.84, 1), 43, 1.4, 1.8)
panel("Rim", (1.3, 1.2, 1.8), (1, 0.82, 0.61), 200, 0.78, 2.4)
panel("Edge", (-0.9, 1.1, 1.25), (0.45, 0.8, 1), 47, 0.47, 1.0)

scene.world = bpy.data.worlds.new("Slate")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.06, 0.08, 0.12, 1)

# Keep the shadow catcher in the editable scene only.
bottom = min(vertex.co.z for vertex in subject.data.vertices)
bpy.ops.mesh.primitive_plane_add(size=100 * height, location=(0, 0, bottom))
stage = bpy.context.object
stage.name = "Studio floor"
stage["img2blend_render_only"] = True
slate = bpy.data.materials.new("Slate")
slate.use_nodes = True
floor = slate.node_tree.nodes["Principled BSDF"]
floor.inputs["Base Color"].default_value = (0.014, 0.024, 0.045, 1)
floor.inputs["Roughness"].default_value = 0.64
stage.data.materials.append(slate)
bpy.ops.object.select_all(action="DESELECT")
subject.select_set(True)
bpy.context.view_layer.objects.active = subject

scene.render.engine = "CYCLES"
scene.cycles.samples = 24
scene.render.resolution_x = scene.render.resolution_y = 768
scene.render.resolution_percentage = 100
scene.render.fps = 20
scene.frame_start = 1
scene.frame_end = 80
for frame in range(1, scene.frame_end + 1):
    subject.rotation_euler.z = math.tau * (frame - 1) / scene.frame_end
    subject.keyframe_insert(data_path="rotation_euler", index=2, frame=frame)
scene.frame_set(1)
