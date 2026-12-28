"""Checks what a Windows machine without a graphics card can check. It does not run the big models."""
import ast
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "detail")]
import mlx.core as mx
import numpy as np
from PIL import Image

if "--detail" in sys.argv:
    import refine
    parts = refine._load_direct3d(ROOT / "detail")
    import trimesh
    ball = trimesh.creation.icosphere(subdivisions=5)
    patches = parts["mesh_patches"](mx.array(ball.vertices.astype(np.float32)), mx.array(ball.faces.astype(np.int32)), 128, 4, 180_000)
    grid = np.zeros((32,) * 3, bool)
    grid[tuple(np.asarray(patches)[:, 1:].T)] = True
    assert grid.any() and not grid[16, 16, 16], "the ball should be a hollow shell"
    print("detail engine: imports, voxels", len(patches), "patches", mx.default_device())
    sys.exit()

print("mlx", mx.__version__, mx.default_device(), float(mx.sum(mx.ones((64, 64)) @ mx.ones((64, 64)))))
import cutout
import worker

picture = Image.new("RGB", (900, 700), (90, 140, 200))
ball = np.asarray(picture).copy()
y, x = np.mgrid[:700, :900]
inside = (x - 450) ** 2 + (y - 350) ** 2 < 200**2
shade = np.clip(1.1 - np.hypot(x - 390, y - 280) / 420, 0.2, 1)
ball[inside] = (np.array([220, 60, 40]) * shade[..., None])[inside]
found = np.asarray(cutout.mask(Image.fromarray(ball))) > 128
overlap = (found & inside).sum() / (found | inside).sum()
print("cutout overlap", round(float(overlap), 3))
assert overlap > 0.9

worker.import_shape_pipeline()
sys.path.insert(0, str(ROOT / "engine/hy3dpaint"))
import textureGenPipeline_mlx
worker.without_metal()
from DifferentiableRenderer.mesh_render_mlx import MeshRenderMLX, rasterize_triangles
corners = mx.array([[-1, -1, 0, 1], [1, -1, 0, 1], [0, 1, 0, 1]], mx.float32)
hits, _ = rasterize_triangles(corners, mx.array([[0, 1, 2]], mx.int32), 64, 64, occlusion_truncation=1e-6)
assert 0.4 < float((hits > 0).mean()) < 0.6

import trimesh
from utils.uvwrap_utils import mesh_uv_wrap
render = MeshRenderMLX(default_resolution=512, texture_size=512, bake_mode="back_sample", raster_mode="mlx")
render.load_mesh(mesh=mesh_uv_wrap(trimesh.creation.icosphere(subdivisions=3)))
normals = render.render_normal(20, 30, use_abs_coor=True, return_type="np")
assert np.isfinite(normals).all() and np.ptp(normals) > 0.5
print("shape and paint engines: imports, unwrapping, rendering")

# worker_alive() in live.py, without Blender
tree = ast.parse((ROOT / "live.py").read_text(encoding="utf-8"))
code = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "worker_alive")
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
space = {"sys": sys, "os": os, "WORKER": child.pid}
exec(compile(ast.Module([code], []), "live.py", "exec"), space)
time.sleep(1)
assert space["worker_alive"]() and child.poll() is None, "asking must not stop the worker"
child.kill()
child.wait()
assert not space["worker_alive"]()
print("worker check")

# The status file is replaced while the other program keeps reading it.
with tempfile.TemporaryDirectory() as folder:
    job = worker.Job(folder)
    job.update(message="start")
    reader = subprocess.Popen([sys.executable, "-c", "import sys,time\nend=time.time()+4\n"
                               "while time.time()<end:\n  try: open(sys.argv[1]).read()\n  except OSError: pass",
                               str(Path(folder) / "status.json")])
    for n in range(300):
        job.update(progress=n / 300)
    reader.wait()
print("ALL GOOD")
