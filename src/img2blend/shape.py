"""FP16 loader and coarse-to-fine shape decoder for Hunyuan3D 2.1."""

import sys
import time

import numpy as np
import torch
import yaml
from PIL import Image
from torch.nn import functional as F

from .mesh import largest
from .models import COMMIT, REVISION, cache, weights


def refine(latents, geo_decoder, bounds, octree_resolution, num_chunks, **kwargs):
    """Sample densely at 96-128, refine the surface. Keep cell spacing floating point."""
    res = octree_resolution
    while res > 128 and res % 2 == 0:
        res //= 2
    field = None
    while res <= octree_resolution:
        shape = (res + 1,) * 3
        if field is None:
            mask = torch.ones(shape, dtype=torch.bool, device=latents.device)
            field = torch.empty(shape, dtype=latents.dtype, device=latents.device)
        else:
            density = field[None, None]
            near = (F.max_pool3d(density, 3, 1, 1) > -0.25) & (
                F.max_pool3d(-density, 3, 1, 1) > -0.25
            )
            mask = F.interpolate(near.half(), size=shape, mode="nearest")[0, 0].bool()
            field = F.interpolate(density, size=shape, mode="trilinear", align_corners=True)[0, 0]
        xyz = torch.nonzero(mask)
        print("Decoding", res, "at", len(xyz), "samples", flush=True)
        if not len(xyz):
            raise ValueError("Empty refinement field")
        for batch in xyz.split(num_chunks):
            q = (batch.float() * (2.0 * bounds / res) - bounds).to(latents.dtype)
            value = geo_decoder(queries=q[None], latents=latents)
            field[tuple(batch.T)] = value.flatten().to(field.dtype)
        res *= 2
    return field.unsqueeze(0).float()


def load(folder):
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline, instantiate_from_config

    # A second copy in fp32 would compete with the desktop for 14GB of RAM.
    config = yaml.safe_load((folder / "config.yaml").read_text())
    state = torch.load(folder / "model.fp16.ckpt", mmap=True, map_location="cpu", weights_only=True)
    parts = {}
    for k in ("model", "vae", "conditioner"):
        with torch.device("meta" if k == "model" else "cpu"):
            m = instantiate_from_config(config[k])
        m.load_state_dict(state[k], assign=True, strict=(k != "vae"))
        for module in m.modules():
            for key, v in module.named_buffers(recurse=False):
                if v.is_meta and key == "position_ids":
                    setattr(module, key, torch.arange(v.size(-1))[None, :])
        parts[k] = m.eval().to(device="cuda", dtype=torch.float16)
    for k in ("image_processor", "scheduler"):
        parts[k] = instantiate_from_config(config[k])
    parts["vae"].volume_decoder = refine
    return Hunyuan3DDiTFlowMatchingPipeline(**parts)


def plausible(mesh, kind):
    if mesh is None or not len(mesh.faces):
        return False
    main = largest(mesh.copy())
    x, y, z = main.extents
    if min(x, y, z) < 1e-6:
        return False
    normalized = (main.vertices - main.bounds[0]) / main.extents
    flat = (np.abs(normalized - 0.5).max(axis=1) > 0.482).mean()
    print(f"Preview: {x:.3f} x {y:.3f} x {z:.3f}, box coverage {flat:.1%}", flush=True)
    if kind == "head":
        return 0.43 < x / y < 1.55 and 0.42 < z / y < 1.45 and y > 1.25 and flat < 0.50
    if kind == "body":
        return 0.38 < x / y < 0.80 and 0.08 < z / y < 0.37 and y > 1.32
    # Box-like props and separate pieces are intentional for some silhouettes.
    return True


def generate(plate, output, settings):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Hunyuan generation requires CUDA. For cloud inference use --backend modal"
        )
    start = time.monotonic()
    torch.set_num_threads(4)
    home = cache()
    sys.path.insert(0, str(home / "hunyuan/hy3dshape"))
    model = load(weights(home / "weights"))
    torch.cuda.reset_peak_memory_stats()
    with Image.open(plate) as source:
        image = source.convert("RGBA")
    with torch.inference_mode():
        for attempt in range(settings["attempts"]):
            seed = settings["seed"] + attempt * 47
            latent = model(
                image=image,
                num_inference_steps=settings["steps"],
                output_type="latent",
                guidance_scale=5.0,
                generator=torch.manual_seed(seed),
            )

            def decode(resolution, latent=latent):
                return model._export(
                    latent, "trimesh", 1.01, 0.0, settings["chunks"], resolution, None
                )[0]

            preview = decode(192)
            if not plausible(preview, settings["kind"]):
                continue
            mesh = preview if settings["resolution"] == 192 else decode(settings["resolution"])
            if mesh is not None and len(mesh.faces) and np.isfinite(mesh.vertices).all():
                break
        else:
            raise ValueError("No acceptable surface. Inspect the alpha mask, pose and asset kind")
    mesh.export(output)
    return dict(
        settings,
        seed=seed,
        attempt=attempt + 1,
        vertices=len(mesh.vertices),
        faces=len(mesh.faces),
        bounds=mesh.bounds.tolist(),
        duration_s=round(time.monotonic() - start, 2),
        peak_MiB=int(torch.cuda.max_memory_allocated() / 1024**2),
        source_revision=COMMIT,
        weights_revision=REVISION,
    )


if __name__ == "__main__":
    import json
    from pathlib import Path

    from .pipeline import save

    root = Path(sys.argv[1])
    save(
        root / "shape.json",
        generate(root / "plate.png", root / "shape.ply", json.loads(sys.argv[2])),
    )
