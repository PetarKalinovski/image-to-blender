import io
import json
import os
import struct
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh
from PIL import Image

from img2blend import cli, cloud, pipeline
from img2blend.mesh import clean
from img2blend.rig import fit, skin_weights
from img2blend.speech import compress, validate


class Jobs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "output"
        self.plate = self.root / "plate.png"
        image = Image.new("RGBA", (16, 16))
        image.paste((180, 150, 100, 255), (2, 2, 14, 14))
        image.save(self.plate)
        self.mesh = self.root / "model.ply"
        trimesh.creation.icosphere(subdivisions=2).export(self.mesh)

    def args(self, cmd="run", *options):
        source = self.mesh if cmd == "blender" else self.plate
        return cli.parser().parse_args([cmd, str(source), "-o", str(self.out), *options])

    def test_dry_run_stays_offline(self):
        with patch("img2blend.cloud.remote") as call, redirect_stdout(io.StringIO()) as out:
            cli.execute(self.args("run", "--kind", "head", "--backend", "modal", "--dry-run"))
        self.assertFalse(self.out.exists())
        call.assert_not_called()
        settings = json.loads(out.getvalue())["generate"]
        self.assertEqual(
            (settings["steps"], settings["resolution"], settings["seed"]), (60, 768, 42)
        )

    def test_default_is_local(self):
        self.assertEqual(cli.plan(self.args())["backend"], "local")
        self.assertNotIn("blender", cli.plan(self.args("generate")))
        self.assertNotIn("generate", cli.plan(self.args("blender")))

    def test_invalid_requests(self):
        for args in [
            ("run", "--rig"),
            ("generate", "--steps", "0"),
            ("blender", "--height", "nan"),
            ("blender", "--rear", str(self.plate)),
        ]:
            with self.assertRaises(ValueError):
                cli.execute(self.args(*args))
        Image.new("RGB", (8, 8)).save(self.plate)
        with self.assertRaisesRegex(ValueError, "transparent"):
            cli.execute(self.args())
        self.assertFalse(self.out.exists())

    def test_reuse_rejected(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            cli.execute(self.args())

    def test_bad_glb(self):
        path = self.root / "bad.glb"
        path.write_bytes(b"glTF")
        with self.assertRaises(ValueError):
            pipeline.check_glb(path)

    def test_rejected_inputs(self):
        with self.assertRaises(ValueError):
            pipeline.isolated("generate", {"../.env": b""}, {}, [])

    def test_modal_function_layout(self):
        app, warm, fn = cloud.app_for("generate")
        self.assertEqual(app.name, "img2blend-generate")
        self.assertIsNotNone(warm)
        self.assertTrue(callable(fn.remote))
        app, warm, fn = cloud.app_for("blender")
        self.assertEqual(app.name, "img2blend-blender")
        self.assertIsNone(warm)

    def test_partial_failure_preserves_shape_and_job_order(self):
        scripts = [self.root / "01.py", self.root / "02.py"]
        for i, file in enumerate(scripts):
            file.write_text(f"order = {i}")
        stages = []

        def stub(stage, files, settings, jobs):
            stages.append(stage)
            if stage == "generate":
                self.assertEqual(set(files), {"plate.png"})
                self.assertEqual(jobs, [])
                return {"shape.ply": self.mesh.read_bytes(), "shape.json": b"{}"}
            self.assertEqual(files, {"input.ply": self.mesh.read_bytes()})
            self.assertEqual(jobs, [s.read_bytes() for s in scripts])
            raise RuntimeError("job failed")

        args = self.args(
            "run", "--backend", "modal", "--job", str(scripts[0]), "--job", str(scripts[1])
        )
        with (
            patch("img2blend.cloud.remote", stub),
            self.assertRaisesRegex(RuntimeError, "job failed"),
        ):
            cli.execute(args)
        self.assertEqual(stages, ["generate", "blender"])
        self.assertTrue((self.out / "shape.ply").is_file())
        self.assertEqual(
            set(json.loads((self.out / "manifest.json").read_text())["outputs"]),
            {"shape.json", "shape.ply"},
        )
        self.assertFalse((self.out / "model.glb").exists())

    def test_component_policy(self):
        small = trimesh.creation.icosphere(subdivisions=1, radius=0.1)
        small.apply_translation((0, 3, 0))
        (trimesh.creation.icosphere(subdivisions=2) + small).export(self.mesh)
        self.assertEqual(len(clean(self.mesh, 500).faces), 320)
        self.assertEqual(len(clean(self.mesh, 500, True).faces), 400)

    def test_skin(self):
        m = trimesh.load(self.mesh)
        m.vertices = m.vertices * [0.16, 0.5, 0.1] + [0, 0.5, 0]
        joints = fit(m.vertices)
        ids, w = skin_weights(m, joints)
        self.assertEqual(len(joints), 22)
        self.assertTrue(ids.max() < 22 and ids.min() >= 0)
        np.testing.assert_allclose(w.sum(1), 1)
        self.assertEqual(w.shape[1], 4)

    def test_speech(self):
        rng = np.random.default_rng(4)
        modes = rng.normal(0, 0.002, (2, 12, 3))
        motion = np.einsum("ik,kab->iab", rng.uniform(-1, 1, (17, 2)), modes)
        d, s, stats = compress(motion, [1, 3, 7])
        self.assertEqual(stats["modes"], 2)
        np.testing.assert_allclose(np.einsum("ik,kab->iab", s, d), motion, atol=1e-12)
        with self.assertRaises(ValueError):
            compress(np.zeros_like(motion), [1])
        bad = self.root / "bad.npz"
        np.savez(bad, v=motion[0], f=[[0, 1, 2]], delta=d, score=s * 2, fps=30)
        with self.assertRaises(ValueError):
            validate(bad)


@unittest.skipUnless(
    os.getenv("IMG2BLEND_TEST_BLENDER"), "Set IMG2BLEND_TEST_BLENDER=1 for real bpy jobs"
)
class Integration(unittest.TestCase):
    def test_vase_jobs(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        jobs = [examples / name for name in ("glaze.py", "turntable.py")]
        args = cli.parser().parse_args(
            [
                "run",
                str(examples / "vase.png"),
                "--backend",
                "modal",
                "--polish",
                "--job",
                str(jobs[0]),
                "--job",
                str(jobs[1]),
                "-o",
                "runs/vase",
                "--dry-run",
            ]
        )
        plan = cli.plan(args)
        self.assertEqual([job["name"] for job in plan["jobs"]], [p.name for p in jobs])
        # Stand in for the GPU stage with a tiny mesh. Run both real Blender jobs.
        mesh = trimesh.creation.icosphere(subdivisions=2)
        result = cloud._blender(
            {"input.ply": mesh.export(file_type="ply")},
            plan["blender"],
            [p.read_bytes() for p in jobs],
        )
        data = result["model.glb"]
        size = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20 : 20 + size])
        self.assertEqual([m["name"] for m in doc["materials"]], ["Lagoon"])
        self.assertEqual([obj["name"] for obj in doc["nodes"]], ["Ceramic"])
        self.assertIn("rotation", [c["target"]["path"] for c in doc["animations"][0]["channels"]])
        self.assertEqual(json.loads(result["blender.json"])["triangles"], len(mesh.faces))
        self.assertEqual(json.loads(result["blender.json"])["jobs"], 4)

    def test_queued_blender(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            scripts = [
                b"import bpy\nbpy.context.scene['pass']=42",
                b"import bpy\nassert bpy.context.scene['pass']==42",
            ]
            m = trimesh.creation.icosphere(subdivisions=2)
            opts = {
                "input": "input.ply",
                "keep_parts": False,
                "faces": 256,
                "height": 1.75,
                "rig": True,
                "polish": False,
                "texture_size": 512,
            }
            result = cloud._blender({"input.ply": m.export(file_type="ply")}, opts, scripts)
            scene = base / "model.glb"
            scene.write_bytes(result["model.glb"])
            self.assertEqual(pipeline.check_glb(scene)["skins"], 1)
            self.assertEqual(json.loads(result["blender.json"])["jobs"], 4)
            self.assertTrue(result["model.blend"])
            with self.assertRaises(subprocess.CalledProcessError):
                cloud._blender(
                    {"input.ply": m.export(file_type="ply")}, opts, [b"raise ValueError('stop')"]
                )

    def test_morph_target_animation(self):
        mesh = trimesh.creation.icosphere(subdivisions=1)
        buf = io.BytesIO()
        np.savez(
            buf,
            v=mesh.vertices,
            f=mesh.faces,
            delta=mesh.vertices[None] * 0.04,
            score=[[0], [1], [0]],
            fps=30,
        )
        result = cloud._blender(
            {"input.npz": buf.getvalue()}, {"input": "input.npz", "rig": False}, []
        )
        data = result["model.glb"]
        n = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20 : 20 + n])
        self.assertEqual(doc["animations"][0]["channels"][0]["target"]["path"], "weights")
        self.assertEqual(len(doc["meshes"][0]["primitives"][0]["targets"]), 1)
