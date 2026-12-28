"""Blender side of make3d: shows the object forming live, then loads the result."""

import json
import math
import os
import sys
import time
from pathlib import Path

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector

JOB = Path(sys.argv[sys.argv.index("--") + 1])
NAME = sys.argv[sys.argv.index("--") + 2]
WORKER = int(sys.argv[sys.argv.index("--") + 3])
CYAN = (0.15, 0.85, 1.0)
SPIN = math.radians(24)  # per second

state = {"stage": "start", "progress": 0.0, "message": "Starting", "preview": 0}
shown = {"preview": 0, "bar": 0.0, "finished": None, "spin": True, "view": None, "aim": None,
         "tick": time.time(), "poll": 0.0}


def view():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                region = next(r for r in area.regions if r.type == "WINDOW")
                return window, area, region, area.spaces.active
    return None


def frame(low, high):
    """Aim the view at a box. tick() glides there unless the user has taken over."""
    low, high = Vector(low), Vector(high)
    shown["aim"] = ((low + high) / 2, max((high - low).length * 1.5, 0.1))


def tidy():
    """Only the object, a floor and good light: no tools, axes or markers."""
    space = view()[3]
    space.show_region_ui = space.show_region_toolbar = space.show_region_tool_header = False
    space.show_gizmo = False
    overlay = space.overlay
    overlay.show_floor = True
    overlay.show_axis_x = overlay.show_axis_y = False
    overlay.show_cursor = overlay.show_text = overlay.show_stats = False
    overlay.show_object_origins = overlay.show_outline_selected = False
    shading = space.shading
    shading.type = "SOLID"
    shading.light = "MATCAP"
    shading.studio_light = "clay_studio.exr"
    shading.color_type = "OBJECT"
    shading.show_cavity = False  # the object as it is, nothing drawn on top
    shading.background_type = "VIEWPORT"
    shading.background_color = (0.012, 0.018, 0.03)


def show_picture():
    """The cut-out picture stands in the scene until the first shape replaces it."""
    picture = bpy.data.objects.new("Picture", None)
    picture.empty_display_type = "IMAGE"
    picture.empty_display_size = 2.0
    picture.data = bpy.data.images.load(str(JOB / "subject.png"))
    picture.rotation_euler = (math.pi / 2, 0, 0)
    picture.location.z = 1.0
    bpy.context.scene.collection.objects.link(picture)


def hide_picture():
    picture = bpy.data.objects.get("Picture")
    if picture:
        image = picture.data
        bpy.data.objects.remove(picture)
        bpy.data.images.remove(image)


def toggle_fullscreen():
    window, area, region, space = view()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screen_full_area(use_hide_panels=True)


def setup():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    found = view()
    if not found:
        return
    window, area, region, space = found
    tidy()
    region3d = space.region_3d
    region3d.view_perspective = "PERSP"
    region3d.view_rotation = Quaternion((0, 0, 1), math.radians(25)) @ Quaternion((1, 0, 0), math.radians(78))
    region3d.view_location = (0, 0, 1)
    region3d.view_distance = 5.0
    shown["view"] = region3d.view_rotation.copy()
    toggle_fullscreen()
    shown["full"] = True


def show_preview():
    hide_picture()
    if shown["spin"]:  # fullscreen starts with its own settings; leave the user's alone
        tidy()
    with np.load(JOB / "preview.npz") as data:
        verts, faces = data["v"], data["f"]
    verts = np.stack([verts[:, 0], -verts[:, 2], verts[:, 1]], axis=1)  # Y-up to Z-up
    verts[:, 2] -= verts[:, 2].min()  # stand on the floor
    mesh = bpy.data.meshes.new("Forming")
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    obj = bpy.data.objects.get("Forming")
    if obj is None:
        obj = bpy.data.objects.new("Forming", mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.color = (0.8, 0.8, 0.8, 1)
    else:
        old, obj.data = obj.data, mesh
        bpy.data.meshes.remove(old)
    obj.show_wire = len(faces) < 60000
    frame(verts.min(axis=0).tolist(), verts.max(axis=0).tolist())


def show_result():
    hide_picture()
    old = bpy.data.objects.get("Forming")
    if old:
        mesh = old.data
        bpy.data.objects.remove(old)
        bpy.data.meshes.remove(mesh)
    if shown.pop("full", False) and bpy.context.window_manager.windows[0].screen.show_fullscreen:
        toggle_fullscreen()
    before = set(bpy.data.objects)
    window, area, region, space = view()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.import_scene.gltf(filepath=str(JOB / "model.glb"))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    for obj in meshes:
        obj.name = NAME
        obj.data.name = NAME
        obj.select_set(False)
    bpy.context.view_layer.update()
    if meshes:
        lowest = min((o.matrix_world @ Vector(c)).z for o in meshes for c in o.bound_box)
        for obj in meshes:
            if obj.parent is None:
                obj.location.z -= lowest
        bpy.context.view_layer.update()
    corners = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    if corners:
        frame([min(c[i] for c in corners) for i in range(3)], [max(c[i] for c in corners) for i in range(3)])
    if any(o.data.materials and o.data.materials[0] for o in meshes):
        space.shading.type = "MATERIAL"
        space.shading.use_scene_world = False
        space.shading.use_scene_lights = False
    else:
        space.shading.color_type = "MATERIAL"
    space.show_region_toolbar = space.show_gizmo = True
    space.overlay.show_object_origins = space.overlay.show_outline_selected = True
    space.overlay.show_text = True
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(JOB / f"{NAME}.blend"))


def worker_alive():
    if sys.platform == "win32":  # os.kill would really kill it there
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x00100000, False, WORKER)  # SYNCHRONIZE
        if not handle:
            return False
        waiting = kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102  # still running
        kernel.CloseHandle(ctypes.c_void_p(handle))
        return waiting
    try:
        os.kill(WORKER, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def poll():
    try:
        state.update(json.loads((JOB / "status.json").read_text()))
    except (OSError, ValueError):
        pass
    if state["stage"] == "shape" and not shown["preview"] and not state["preview"] \
            and "Picture" not in bpy.data.objects:
        show_picture()
    if state["preview"] > shown["preview"] and state["stage"] != "done":
        shown["preview"] = state["preview"]
        show_preview()
    if state["stage"] == "done" and not shown["finished"]:
        shown["finished"] = time.time()
        show_result()
    elif state["stage"] not in ("done", "error") and not worker_alive():
        state.update(stage="error", message="The AI process stopped. See worker.log")


def tick():
    now = time.time()
    dt, shown["tick"] = min(now - shown["tick"], 0.1), now
    if now - shown["poll"] > 0.3:
        shown["poll"] = now
        try:
            poll()
        except Exception as error:
            import traceback
            traceback.print_exc()
            state.update(stage="error", message=f"Blender: {error}")
    found = view()
    if found:
        window, area, region, space = found
        region3d = space.region_3d
        if shown["spin"]:
            # The user turned the view: hand over control for good.
            if shown["view"] and region3d.view_rotation.rotation_difference(shown["view"]).angle > 0.01:
                shown["spin"] = False
            else:
                turn = Quaternion((0, 0, 1), SPIN * dt)
                region3d.view_rotation = turn @ region3d.view_rotation
                shown["view"] = region3d.view_rotation.copy()
                if shown["aim"]:
                    centre, distance = shown["aim"]
                    ease = min(1, dt * 3)
                    region3d.view_location = region3d.view_location.lerp(centre, ease)
                    region3d.view_distance += (distance - region3d.view_distance) * ease
        shown["bar"] += (state["progress"] - shown["bar"]) * min(1, dt * 4)
        area.tag_redraw()
    if state["stage"] == "error" or (shown["finished"] and not shown["spin"]
                                     and now - shown["finished"] > 8):
        return 0.5
    return 1 / 30 if shown["finished"] else 1 / 20  # leave the GPU to the AI


def text(x, y, size, colour, value):
    blf.position(0, x, y, 0)
    blf.size(0, size)
    blf.color(0, *colour)
    blf.draw(0, value)


def rect(x, y, w, h, colour):
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(shader, "TRIS", {"pos": [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]},
                             indices=[(0, 1, 2), (0, 2, 3)])
    shader.uniform_float("color", colour)
    batch.draw(shader)


def draw():
    finished = shown["finished"]
    fade = 1.0 if not finished else max(0.0, 1 - max(0.0, time.time() - finished - 6) / 1.5)
    if fade <= 0:
        return
    ui = bpy.context.preferences.system.ui_scale
    region = bpy.context.region
    left, width, base = 40 * ui, region.width - 80 * ui, 44 * ui
    failed = state["stage"] == "error"
    accent = (1.0, 0.35, 0.3) if failed else CYAN
    gpu.state.blend_set("ALPHA")
    rect(left, base, width, 3 * ui, (*accent, 0.18 * fade))
    rect(left, base, width * shown["bar"], 3 * ui, (*accent, fade))
    if finished:
        message = "Complete. Drag to look around; the file is already saved."
    else:
        message = state["message"]
    text(left, base + 16 * ui, 15 * ui, (1, 1, 1, 0.92 * fade), message)
    percent = f"{state['progress'] * 100:.0f}%"
    blf.size(0, 15 * ui)
    text(left + width - blf.dimensions(0, percent)[0], base + 16 * ui, 15 * ui, (*accent, fade), percent)
    gpu.state.blend_set("NONE")


def start():
    if not view():
        return 0.2
    setup()
    bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")
    bpy.app.timers.register(tick)
    return None


bpy.context.preferences.view.show_splash = False
bpy.app.timers.register(start, first_interval=0.2)
