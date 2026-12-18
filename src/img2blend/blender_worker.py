"""One background Blender process per job. The .blend file is the handoff."""

import runpy
import sys
from pathlib import Path

import bpy
import numpy as np


def coords(points):
    return points[..., [0, 2, 1]] * [1, -1, 1]


def armature(obj, data):
    rig = bpy.data.armatures.new("Skeleton")
    actor = bpy.data.objects.new("Rig", rig)
    bpy.context.collection.objects.link(actor)
    bpy.context.view_layer.objects.active = actor
    bpy.ops.object.mode_set(mode="EDIT")
    bones = []
    names = data["names"].tolist()
    group = [obj.vertex_groups.new(name=name) for name in names]
    joints = coords(data["joints"])
    parents = data["parents"]
    for i, name in enumerate(names):
        bone = rig.edit_bones.new(name)
        bone.head = joints[i]
        children = np.flatnonzero(parents == i)
        if parents[i] >= 0:
            bone.parent = bones[parents[i]]
        if len(children):
            bone.tail = joints[children].mean(axis=0)
        else:
            bone.tail = joints[i] + 0.32 * (joints[i] - joints[parents[i]])
        bones.append(bone)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.parent = actor
    obj.modifiers.new("Skin", "ARMATURE").object = actor
    for vertex, (ids, weights) in enumerate(zip(data["ids"], data["weights"], strict=True)):
        for j, w in zip(ids, weights, strict=True):
            if w > 0:
                group[j].add([vertex], float(w), "REPLACE")


def texture(obj, data, path):
    uv = obj.data.uv_layers.new(name="Atlas")
    uv.data.foreach_set("uv", np.ascontiguousarray(data["uv"], dtype="f4").ravel())
    material = bpy.data.materials.new("Projection")
    material.use_nodes = True
    graph = material.node_tree
    node = graph.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(str(path))
    node.image.pack()
    graph.links.new(node.outputs["Color"], graph.nodes.get("Principled BSDF").inputs["Base Color"])
    obj.data.materials.append(material)


def animate(obj, data):
    fps = int(data["fps"])
    scene = bpy.context.scene
    scene.render.fps = fps
    scores = data["score"]
    scene.frame_end = len(scores)
    obj.shape_key_add(name="Basis")
    for i, delta in enumerate(data["delta"]):
        key = obj.shape_key_add(name=f"Speech_{i:02}", from_mix=False)
        key.slider_min = -1
        key.data.foreach_set(
            "co", np.ascontiguousarray(coords(data["v"] + delta), dtype="f4").ravel()
        )
        for frame, value in enumerate(scores[:, i], 1):
            key.value = float(value)
            key.keyframe_insert(data_path="value", frame=frame)
    scene.frame_set(1)


def build(path):
    with np.load(path, allow_pickle=False) as data:
        mesh = bpy.data.meshes.new("Surface")
        mesh.from_pydata(coords(data["v"]).tolist(), [], data["f"].tolist())
        if mesh.validate(verbose=True):
            raise ValueError("Invalid topology in prepared mesh")
        mesh.update()
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
        obj = bpy.data.objects.new("Subject", mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        if "uv" in data:
            texture(obj, data, path.with_name("albedo.png"))
        if "ridge" in data:
            field = mesh.color_attributes.new("Wear", "FLOAT_COLOR", "POINT")
            n = len(mesh.vertices)
            color = np.column_stack((data["ridge"], data["cavity"], np.zeros(n), np.ones(n)))
            field.data.foreach_set("color", color.astype("f4").ravel())
        if "joints" in data:
            armature(obj, data)
        if "delta" in data:
            animate(obj, data)


def main(source, target, script=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if source.suffix == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(source), use_scripts=False)
    elif source.suffix == ".glb":
        bpy.ops.import_scene.gltf(filepath=str(source))
    else:
        build(source)
    if script:
        runpy.run_path(str(script), run_name="__main__", init_globals={"bpy": bpy})
    if not any(o.type == "MESH" and len(o.data.polygons) for o in bpy.context.scene.objects):
        raise ValueError("A Blender job left no triangles in the scene")
    if target.suffix == ".blend":
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(target))
    else:
        # This last process never writes the editable scene. Omit any objects
        # explicitly marked as studio dressing from its in-memory export copy.
        for obj in list(bpy.context.scene.objects):
            if obj.get("img2blend_render_only") is True:
                bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.export_scene.gltf(
            filepath=str(target),
            export_format="GLB",
            export_yup=True,
            export_animations=True,
            export_skins=True,
            export_morph=True,
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
