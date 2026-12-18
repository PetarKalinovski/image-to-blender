"""Create a small procedural mesh to test the pipeline without a GPU or artwork."""

from pathlib import Path

import numpy as np
import trimesh

path = Path("inputs/sample.ply")
path.parent.mkdir(exist_ok=True)
mesh = trimesh.creation.icosphere(subdivisions=4)
x, y, z = mesh.vertices.T
mesh.vertices *= np.column_stack(
    [0.74 + 0.12 * y, np.ones_like(y), 0.61 + 0.075 * np.cos(x * 7) * np.cos(y * 5)]
)
with path.open("xb") as stream:
    stream.write(mesh.export(file_type="ply"))
print(path)
