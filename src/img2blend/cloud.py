"""A short-lived Modal app for the requested stage. No deployment or SSH."""

from pathlib import Path

from . import models

HERE = Path(__file__).resolve().parent
HOME = "/opt/img2blend"
VOLUME = "img2blend-shape-21"
CPU_PACKAGES = [
    "bpy==5.3.1",
    "trimesh>=4.6,<6",
    "fast-simplification>=0.1.10",
    "numpy>=2,<3",
    "scipy>=1.14",
    "Pillow>=11",
    "xatlas>=0.0.9",
]


def _download():
    import modal

    from img2blend.models import cache, weights

    weights(cache() / "weights", download=True)
    modal.Volume.from_name(VOLUME).commit()


def _generate(files, settings, scripts):
    import modal

    modal.Volume.from_name(VOLUME).reload()
    from img2blend.pipeline import isolated

    return isolated("generate", files, settings, scripts)


def _blender(files, settings, scripts):
    from img2blend.pipeline import isolated

    return isolated("blender", files, settings, scripts)


def app_for(stage):
    import modal

    app = modal.App("img2blend-" + stage, include_source=False)

    def bundle(image):
        # An explicit allowlist keeps other installed packages, working files,
        # credentials and the caller's current directory off the image.
        return image.env({"PYTHONPATH": "/opt/app", "IMG2BLEND_HOME": HOME}).add_local_dir(
            HERE, "/opt/app/img2blend", ignore=lambda p: Path(p).suffix not in {".py", ".c"}
        )

    libs = [
        "libgl1",
        "libegl1",
        "libx11-6",
        "libxext6",
        "libxi6",
        "libxrender1",
        "libxkbcommon0",
        "libsm6",
        "libglib2.0-0",
        "libgomp1",
        "libxfixes3",
        "libxxf86vm1",
        "libxrandr2",
        "libxcursor1",
        "libxinerama1",
        "libfontconfig1",
        "libdbus-1-3",
    ]
    if stage == "blender":
        cpu = modal.Image.debian_slim(python_version="3.13").apt_install("gcc", "libc6-dev", *libs)
        fn = app.function(
            image=bundle(cpu.pip_install(*CPU_PACKAGES)), cpu=4, memory=16384, timeout=3600
        )(_blender)
        return app, None, fn
    if stage != "generate":
        raise ValueError(stage)
    volumes = {HOME + "/weights": modal.Volume.from_name(VOLUME, create_if_missing=True)}
    base = modal.Image.debian_slim(python_version="3.12").apt_install("curl", "ca-certificates")
    warm = app.function(image=bundle(base), volumes=volumes, timeout=1800)(_download)
    # Only upstream code goes in the image. The CPU function caches the two
    # pinned weight files before the first A10G starts.
    gpu = (
        base.apt_install("git", *libs)
        .run_commands(
            f"git clone --no-checkout {models.SOURCE} {HOME}/hunyuan",
            f"GIT_LFS_SKIP_SMUDGE=1 git -C {HOME}/hunyuan checkout --detach {models.COMMIT}",
        )
        .pip_install(
            "torch==2.11.0+cu128",
            "torchvision==0.26.0+cu128",
            index_url="https://download.pytorch.org/whl/cu128",
        )
        .pip_install_from_requirements(str(HERE / "gpu.txt"))
        .apt_install("libopengl0")  # PyMeshLab plugins
        # Fail on missing inference dependencies before allocating a GPU.
        .run_commands(
            f"cd {HOME}/hunyuan/hy3dshape && python -c '"
            "from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline; "
            "from hy3dshape.models.denoisers.hunyuandit import HunYuanDiTPlain; "
            "from hy3dshape.models.autoencoders import ShapeVAE; "
            "from hy3dshape.models.conditioner import SingleImageEncoder; "
            "from hy3dshape.schedulers import FlowMatchEulerDiscreteScheduler; "
            "from hy3dshape.preprocessors import ImageProcessorV2'"
        )
    )
    fn = app.function(
        image=bundle(gpu),
        volumes=volumes,
        gpu="A10G",
        memory=24576,
        timeout=3600,
        scaledown_window=2,
    )(_generate)
    return app, warm, fn


def remote(stage, files, settings, scripts):
    import modal

    app, warm, fn = app_for(stage)
    with modal.enable_output(), app.run():
        if warm is not None:
            warm.remote()
        return fn.remote(files, settings, scripts)
