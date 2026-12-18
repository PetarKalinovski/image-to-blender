"""Polish a static mesh and give it a glossy blue-green glaze."""

import bpy

obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")
obj.name = "Ceramic"
smooth = obj.modifiers.new("Soften tool marks", "SMOOTH")
smooth.iterations = 11
smooth.factor = 0.55
bpy.context.view_layer.objects.active = obj
bpy.ops.object.modifier_apply(modifier=smooth.name)

glaze = bpy.data.materials.new("Lagoon")
glaze.use_nodes = True
glaze.diffuse_color = (0.014, 0.247, 0.258, 1)
surface = glaze.node_tree.nodes.get("Principled BSDF")
surface.inputs["Base Color"].default_value = glaze.diffuse_color
surface.inputs["Metallic"].default_value = 0.16
surface.inputs["Roughness"].default_value = 0.36
surface.inputs["Coat Weight"].default_value = 0.24
surface.inputs["Coat Roughness"].default_value = 0.30
obj.data.materials.clear()
obj.data.materials.append(glaze)
