"""AI side of make3d: one image in, live previews and a textured GLB out.

Talks to the Blender window only through files in the job folder:
  status.json   stage, progress and message (rewritten atomically)
  preview.npz   newest mesh of the object while it is forming
  model.glb     final result
"""

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from places import MAC, ROOT, blender, python, swap
from score import score

WEIGHTS = ROOT / "weights" / "hunyuan3d-2.1-mlx"
ENGINE = ROOT / "engine"
DETAIL_WEIGHTS = ROOT / "weights" / "direct3d-v3-1.1-mlx"
DETAIL_ENCODER = ROOT / "weights" / "dinov3-vith16plus"
BLENDER = blender()


class Job:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.state = {"stage": "start", "progress": 0.0, "message": "Starting", "preview": 0}

    def update(self, **values):
        self.state.update(values)
        tmp = self.dir / "status.json.tmp"
        tmp.write_text(json.dumps(self.state))
        swap(tmp, self.dir / "status.json")
        print(f"[{time.strftime('%H:%M:%S')}] {self.state['progress']:.0%} {self.state['message']}", flush=True)

    def preview(self, mesh):
        tmp = self.dir / "preview.tmp.npz"
        np.savez(tmp, v=np.asarray(mesh.vertices, np.float32), f=np.asarray(mesh.faces, np.int32))
        swap(tmp, self.dir / "preview.npz")
        self.state["preview"] += 1


# ---------------------------------------------------------------- image

def cut_out(image):
    """Foreground mask from macOS Vision (same engine as Photos' "lift subject")."""
    if not MAC:
        from cutout import mask
        return mask(image)
    import Quartz
    import Vision
    from Foundation import NSData
    from io import BytesIO

    buffer = BytesIO()
    image.convert("RGB").save(buffer, "PNG")
    raw = buffer.getvalue()
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
        NSData.dataWithBytes_length_(raw, len(raw)), None)
    request = Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
    ok, error = handler.performRequests_error_([request], None)
    if not ok:
        raise RuntimeError(f"Background removal failed: {error}")
    results = request.results()
    if not results:
        return None
    found = results[0]
    buf, error = found.generateScaledMaskForImageForInstances_fromRequestHandler_error_(
        found.allInstances(), handler, None)
    if buf is None:
        raise RuntimeError(f"Background removal failed: {error}")
    ci = Quartz.CIImage.imageWithCVPixelBuffer_(buf)
    width, height = image.size
    out = bytearray(width * height * 4)
    context = Quartz.CIContext.contextWithOptions_({Quartz.kCIContextWorkingColorSpace: None})
    context.render_toBitmap_rowBytes_bounds_format_colorSpace_(
        ci, out, width * 4, Quartz.CGRectMake(0, 0, width, height), Quartz.kCIFormatRGBA8, None)
    mask = np.frombuffer(bytes(out), np.uint8).reshape(height, width, 4)[..., 0]
    return Image.fromarray(mask)


def prepare_image(path, border=0.15, size=1024):
    """Cut out the subject and centre it in a square, as the model expects."""
    image = ImageOps.exif_transpose(Image.open(path))
    has_alpha = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    image = image.convert("RGBA")
    image.thumbnail((2048, 2048), Image.LANCZOS)

    if not (has_alpha and np.asarray(image)[..., 3].min() < 128):
        mask = cut_out(image)
        if mask is None:
            print("No separate subject found, using the whole image", flush=True)
        else:
            image.putalpha(mask)

    alpha = np.asarray(image)[..., 3]
    ys, xs = np.nonzero(alpha > 16)
    if len(xs) == 0:
        raise RuntimeError("The image is empty (fully transparent)")
    image = image.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    scale = size * (1 - border) / max(image.size)
    image = image.resize([max(1, round(n * scale)) for n in image.size], Image.LANCZOS)
    square = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    square.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return square


# ---------------------------------------------------------------- shape

def import_shape_pipeline():
    """Import the MLX pipeline without the packages' __init__ files, which need PyTorch."""
    base = ENGINE / "hy3dshape" / "hy3dshape"
    for name, folder in {
        "hy3dshape": base,
        "hy3dshape.models": base / "models",
        "hy3dshape.models.autoencoders": base / "models" / "autoencoders",
        "hy3dshape.models.denoisers": base / "models" / "denoisers",
    }.items():
        module = types.ModuleType(name)
        module.__path__ = [str(folder)]
        sys.modules[name] = module
    from hy3dshape.pipeline_mlx import ShapePipeline
    return ShapePipeline


def make_shape(job, image, steps, octree, seed, guidance=7.5, span=(0.08, 0.50), label=""):
    """ShapePipeline.__call__ with progress and live previews added."""
    import mlx.core as mx

    def progress(part, message, **extra):
        job.update(progress=span[0] + (span[1] - span[0]) * part, message=label + message, **extra)

    mx.set_cache_limit(2 * 1024**3)
    pipe = import_shape_pipeline().from_pretrained(str(WEIGHTS))
    mx.random.seed(seed)
    progress(0, "Studying your image", stage="shape")

    cond = pipe.image_encoder(pipe.preprocess_image(image), value_range=(-1, 1))
    context = mx.concatenate([cond, pipe.image_encoder.unconditional_embedding(1)], axis=0)
    latents = mx.random.normal((1, *pipe.vae.latent_shape), dtype=pipe.dtype)
    mx.eval(context, latents)
    pipe.scheduler.set_timesteps(steps, sigmas=np.linspace(0, 1, steps))

    preview_cost, last_preview, step_cost = 0.0, time.time(), 0.0
    for i in range(steps):
        began = time.time()
        t = pipe.scheduler.timesteps[i]
        sigma = float(pipe.scheduler.sigmas[i])
        batch_t = mx.broadcast_to(t, (2,)) / pipe.scheduler.num_train_timesteps
        noise = pipe.dit(mx.concatenate([latents, latents], axis=0), batch_t, {"main": context})
        noise = noise[1:] + guidance * (noise[:1] - noise[1:])
        guess = latents + (1 - sigma) * noise  # where the object is heading right now
        latents = pipe.scheduler.step(noise, t, latents)
        mx.eval(latents, guess)
        step_cost = time.time() - began

        # Previews may use at most about a fifth of the running time.
        if 0 < i < steps - 1 and time.time() - last_preview > max(2.0, 4 * preview_cost):
            began = time.time()
            try:
                mesh = pipe.vae.decode_to_mesh(guess.astype(pipe.dtype), octree_resolution=72)
                mesh.faces = mesh.faces[:, ::-1]
                job.preview(drop_floaters(mesh))
            except (ValueError, RuntimeError) as error:  # nothing solid yet
                print("preview skipped:", error, flush=True)
            last_preview = time.time()
            preview_cost = last_preview - began
        left = int((steps - i - 1) * step_cost * 1.2)
        progress(0.03 + 0.85 * (i + 1) / steps, f"Sculpting shape {i + 1}/{steps}  ~{left // 60}:{left % 60:02d} left")

    pipe.dit = pipe.image_encoder = None
    gc.collect()
    mx.clear_cache()
    progress(0.90, "Carving fine detail")
    # Half precision leaves faint contour lines on smooth surfaces.
    pipe.vae.set_dtype(mx.float32)
    mesh = pipe.vae.decode_to_mesh(latents.astype(mx.float32), octree_resolution=octree)
    mesh.faces = mesh.faces[:, ::-1]
    del pipe
    gc.collect()
    mx.clear_cache()
    return mesh


def drop_floaters(mesh):
    """Remove stray specks that are tiny next to the main body."""
    import trimesh
    parts = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)))
    biggest = max(len(p) for p in parts)
    keep = np.concatenate([p for p in parts if len(p) >= 0.005 * biggest])
    mesh.update_faces(np.isin(np.arange(len(mesh.faces)), keep))
    mesh.remove_unreferenced_vertices()
    return mesh


# ---------------------------------------------------------------- detail

def carve(job, shape_path, sizes, span, view):
    """Re-sculpt the shape with Direct3D-V3. Leaves the full mesh in sculpt.glb and returns a lighter one."""
    import pyfqmr
    import trimesh

    base = trimesh.load(shape_path, force="mesh", process=False)
    source, part = shape_path, (span[1] - span[0]) / len(sizes)
    for n, size in enumerate(sizes):
        start = span[0] + n * part
        out = job.dir / f"sculpt_{size}.glb"
        job.update(stage="detail", progress=start, message=f"Studying the picture for fine detail ({size})")
        command = [python(ROOT / "detail/.venv"), "-u", ROOT / "refine.py", "--mlx-home", ROOT / "detail",
                   "--model-dir", DETAIL_WEIGHTS, "--encoder-dir", DETAIL_ENCODER,
                   "--image", job.dir / "subject.png", "--mesh", source, "--res", size,
                   "--window-size", 0 if size == 512 else 32, "--bf16-rope",
                   # 10 steps save 3 minutes but lose about a tenth of the finest lines.
                   "--steps", 15,
                   # Unseen sides keep the first shape's detail; seen ones keep it long enough to stay smooth.
                   "--hold", 0.7, "--hold-front", 0.5, "--view", *view, "--out", out]
        child = subprocess.Popen([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
                if line.startswith("[preview]"):
                    job.state["preview"] += 1
                    job.update()
                step = re.match(r"\[step\]\s+(\d+)/(\d+).*elapsed=([\d.]+)", line)
                if step:
                    done, total, spent = int(step[1]), int(step[2]), float(step[3])
                    left = int(spent / done * (total - done))
                    job.update(progress=start + part * 0.9 * done / total,
                               message=f"Carving fine detail {done}/{total}  ~{left // 60}:{left % 60:02d} left")
            if child.wait() or not out.exists():
                raise RuntimeError(f"the detail step at {size} failed")
        finally:
            if child.poll() is None:
                child.kill()
        source = out
    job.update(progress=span[1] - 0.01, message="Finishing the sculpt")
    fine = trimesh.load(source, force="mesh", process=False)
    # The refiner centres and scales; put the result back where the first shape was.
    scale = base.extents.max() / fine.extents.max()
    fine.apply_translation(-fine.bounds.mean(axis=0))
    fine.apply_scale(scale)
    fine.apply_translation(base.bounds.mean(axis=0))
    fine.export(job.dir / "sculpt.glb")
    for size in sizes:
        (job.dir / f"sculpt_{size}.glb").unlink(missing_ok=True)

    def lighter(count):
        tool = pyfqmr.Simplify()
        tool.setMesh(fine.vertices, fine.faces)
        tool.simplify_mesh(target_count=count, aggressiveness=5, preserve_border=True, verbose=False)
        v, f, _ = tool.getMesh()
        return trimesh.Trimesh(v, f, process=False)

    return lighter(2_000_000) if len(fine.faces) > 2_000_000 else fine


def press_detail(job):
    """Bake the sculpt onto the painted model as a normal map."""
    job.update(progress=0.96, message="Pressing the fine detail into the paint")
    out = job.dir / "detailed.glb"
    done = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                           str(ROOT / "bake.py"), "--", str(job.dir / "model.glb"),
                           str(job.dir / "sculpt.glb"), str(out)], capture_output=True, text=True)
    if done.returncode or not out.exists():
        raise RuntimeError("baking failed: " + (done.stdout + done.stderr)[-1500:])
    swap(out, job.dir / "model.glb")


# ---------------------------------------------------------------- colour

def without_metal():
    """The engine's rasteriser needs a Mac; elsewhere, use ours."""
    import mlx.core as mx
    if not mx.metal.is_available():
        from DifferentiableRenderer import mesh_render_mlx
        from raster import rasterize_triangles
        mesh_render_mlx.rasterize_triangles = rasterize_triangles


def make_texture(job, shape_path, image, views, faces, span=(0.52, 0.94)):
    sys.path.insert(0, str(ENGINE / "hy3dpaint"))
    import textureGenPipeline_mlx as paint
    without_metal()
    from utils.simplify_mesh_utils import mesh_simplify_trimesh

    def at(part):
        return span[0] + (span[1] - span[0]) * part

    # The engine reduces to 40k faces; keep more of the sculpted detail.
    paint.remesh_mesh = lambda src, dst: mesh_simplify_trimesh(src, dst, target_count=faces)

    job.update(stage="paint", progress=at(0), message="Loading the painter")
    config = paint.Hunyuan3DPaintConfigMLX(max_num_view=views, resolution=512)
    config.multiview_pretrained_path = str(WEIGHTS)
    pipe = paint.Hunyuan3DPaintPipelineMLX(config)

    scheduler = pipe.models["multiview_model"].pipeline.scheduler
    original_step, count = scheduler.step, [0]

    def step(*args, **kwargs):
        count[0] += 1
        job.update(progress=at(min(0.86, 0.14 + 0.72 * count[0] / 15)),
                   message=f"Painting colour and material {count[0]}/15")
        return original_step(*args, **kwargs)

    scheduler.step = step
    enhance, enhanced = pipe.models["super_model"], [0]

    def sharpen(picture):
        enhanced[0] += 1
        job.update(progress=at(min(1, 0.86 + 0.14 * enhanced[0] / (2 * views))), message="Sharpening textures" if enhanced[0] < 2 * views else "Wrapping the paint onto the shape")
        return enhance(picture)

    pipe.models["super_model"] = sharpen
    job.update(progress=at(0.1), message="Unwrapping the surface")
    out = job.dir / "textured.obj"
    pipe(mesh_path=str(shape_path), image_path=image, output_mesh_path=str(out))
    glb = out.with_suffix(".glb")
    if not glb.exists():  # the engine's exporter hides its errors
        raise RuntimeError("Texturing finished but the GLB could not be written")
    swap(glb, job.dir / "model.glb")


def photo_colour(job, source):
    """For people: put the photo's own pixels on the side it shows; the painter only imagines a face."""
    job.update(progress=0.98, message="Putting the photo's real colours on")
    large, out = job.dir / "subject_large.png", job.dir / "recoloured.glb"
    prepare_image(source, size=2048).save(large)
    try:
        done = subprocess.run([sys.executable, str(ROOT / "recolor.py"), str(large), str(job.dir / "model.glb"), str(out)],
                              capture_output=True, text=True)
        print(done.stdout + done.stderr[-1500:], flush=True)
        if done.returncode:
            raise RuntimeError("the photo could not be matched, keeping the painted colours")
        if not out.exists():  # nobody in the picture
            return
        swap(job.dir / "model.glb", job.dir / "model_painted.glb")
        swap(out, job.dir / "model.glb")
    finally:
        large.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("image")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--no-photo", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--best", type=int, default=1)
    parser.add_argument("--detail", type=int, default=0, choices=(0, 512, 1024, 1536))
    args = parser.parse_args()
    job = Job(args.job)
    try:
        job.update(stage="image", progress=0.01, message="Cutting out the subject")
        image = prepare_image(args.image)
        image.save(job.dir / "subject.png")

        job.update(progress=0.03, message="Waking up the AI")
        mesh, top, view = None, -1.0, (0, 0)
        for n in range(args.best):
            width = (0.90 if args.no_color and not args.detail else 0.30 if args.detail else 0.42) / args.best
            made = drop_floaters(make_shape(
                job, image, 30 if args.fast else 50, 256 if args.fast else 384, args.seed + n,
                span=(0.08 + n * width, 0.08 + (n + 1) * width),
                label=f"Version {n + 1}/{args.best}: " if args.best > 1 else ""))
            match, *angle = (float(x) for x in score(made, image))
            print(f"seed {args.seed + n}: outline match {match:.1%}", flush=True)
            if match > top:
                mesh, top, view = made, match, angle
        job.preview(mesh)
        shape = job.dir / "shape.glb"
        mesh.export(shape)
        job.update(message=f"Shape complete, {top:.0%} outline match")

        carved = False
        if args.detail:
            try:
                sizes = (1024, 1536) if args.detail == 1536 else (args.detail,)
                mesh = carve(job, shape, sizes, (0.38, 0.95 if args.no_color else 0.70), view)
                mesh.export(shape)
                carved = True
                job.preview(mesh)
                job.update(message="Fine detail carved")
            except Exception:  # the plain shape is still good
                traceback.print_exc()
                job.update(message="Fine detail failed, keeping the first shape")

        if args.no_color:
            swap(shape, job.dir / "model.glb")
        else:
            del mesh
            make_texture(job, shape, image, 6, 40000 if args.fast else 80000,
                         (0.70, 0.94) if args.detail else (0.52, 0.94))
            if carved:
                try:
                    press_detail(job)
                except Exception:
                    traceback.print_exc()
            if MAC and not args.no_photo:  # finding the face needs Apple Vision
                try:
                    photo_colour(job, args.image)
                except Exception:
                    traceback.print_exc()
        for name in ("textured.obj", "textured.mtl", "textured.jpg", "textured_metallic.jpg",
                     "textured_roughness.jpg", "white_mesh_remesh.obj", "shape.glb"):
            (job.dir / name).unlink(missing_ok=True)
        job.update(stage="done", progress=1.0, message="Complete")
    except Exception as error:
        traceback.print_exc()
        job.update(stage="error", message=f"{type(error).__name__}: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
