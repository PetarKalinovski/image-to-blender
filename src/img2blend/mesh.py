"""Component cleanup and detail-preserving diffusion for scanned props."""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components


def largest(mesh):
    faces = mesh.faces
    i, j = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(i), np.uint8), (i, j)), shape=(len(mesh.vertices),) * 2)
    _, labels = connected_components(graph, directed=False)
    mesh.update_faces(labels[faces[:, 0]] == np.bincount(labels).argmax())
    mesh.remove_unreferenced_vertices()
    return mesh


def polish(mesh):
    # Diffusion along a surface stops at sharp changes in its normal.
    v = mesh.vertices.copy()
    n = mesh.vertex_normals
    a, b = mesh.edges.T
    strength = np.exp(-6.0 * (1.0 - np.sum(n[a] * n[b], axis=1)))
    adj = csr_matrix((strength, (a, b)), shape=(len(v),) * 2)
    adj = adj.multiply(1.0 / np.maximum(adj.sum(1), 1.0e-9)).tocsr()
    for strength in [0.49, -0.44, 0.50, -0.34, 0.48, -0.33]:
        v += strength * (adj @ v - v)
    mesh.vertices = v
    n = mesh.vertex_normals
    adj = csr_matrix((np.ones(len(a)), (a, b)), shape=adj.shape)
    adj = adj.multiply(1.0 / np.maximum(adj.sum(1), 1)).tocsr()
    soft = v.copy()
    for _ in range(5):
        soft = adj @ soft
    gap = np.linalg.norm(v - soft, axis=1)
    curve = np.sum((v - soft) * n, axis=1) / (0.007 + gap)
    ridge = np.clip((curve - 0.11) * 1.54, 0, 1)
    cavity = np.clip(-curve * 1.6, 0, 1)
    return ridge, cavity


def brushed_normals(mesh):
    # Remove millimetre-scale bumps in reflections while retaining the
    # break at a bevel. Work in the final, non-uniformly scaled shell.
    a, b = mesh.edges.T
    n = mesh.vertex_normals.copy()
    length = np.linalg.norm(mesh.vertices[a] - mesh.vertices[b], axis=1)
    scale = np.median(length)
    bend = np.sum((n[a] - n[b]) ** 2, axis=1)
    weight = np.exp(-11.5 * bend - 0.184 * (length / scale) ** 2)
    smooth = csr_matrix((weight, (a, b)), shape=(len(n), len(n)))
    smooth = smooth.multiply(1.0 / np.maximum(smooth.sum(1), 1e-8)).tocsr()
    for _ in range(9):
        prev = n
        n = 0.35 * n + 0.65 * (smooth @ n)
        n = np.where(np.linalg.norm(n, axis=1)[:, None] > 0.0001, n, prev)
        n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-8)
    return n


def clean(path, faces, keep_parts=False):
    import trimesh

    mesh = trimesh.load(path, process=False)
    if (
        not isinstance(mesh, trimesh.Trimesh)
        or not len(mesh.faces)
        or not np.isfinite(mesh.vertices).all()
    ):
        raise ValueError("Expected a finite triangle mesh")
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError("Invalid triangle indices")
    mesh.remove_unreferenced_vertices()
    if not keep_parts:
        largest(mesh)
    if mesh.volume < 0:
        mesh.invert()
    if len(mesh.faces) > faces:
        mesh = mesh.simplify_quadric_decimation(face_count=faces, aggression=5)
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-7))
    mesh.remove_unreferenced_vertices()
    if not len(mesh.faces) or min(mesh.extents) <= 0:
        raise ValueError("Empty or flat mesh after cleanup")
    return mesh


def prepare(path, work, settings, front=None, rear=None):
    """Prepare Y-up geometry. Convert to Blender axes only at the bpy boundary."""
    from . import rig

    mesh = clean(path, settings["faces"], settings["keep_parts"])
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.vertices = (mesh.vertices - mesh.bounds.mean(axis=0)) / mesh.extents[1]
    mesh.vertices[:, 1] += 0.5
    fields = {}
    if settings["polish"]:
        fields["ridge"], fields["cavity"] = polish(mesh)
    if settings["rig"]:
        joints = rig.fit(mesh.vertices)
        ids, w = rig.skin_weights(mesh, joints)
        fields.update(
            joints=joints * settings["height"],
            ids=ids,
            weights=w,
            parents=rig.PARENTS,
            names=rig.BONES,
        )
    faces = mesh.faces
    if front:
        from .atlas import bake

        faces, fields["uv"] = bake(
            mesh, front, rear, settings["texture_size"], settings["rig"], work / "albedo.png"
        )
    np.savez(work / "mesh.npz", v=mesh.vertices * settings["height"], f=faces, **fields)
    return work / "mesh.npz"
