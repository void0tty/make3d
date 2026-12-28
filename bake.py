"""Blender, headless: presses the sculpt's fine detail into the painted model as a normal map.

Blender -b --factory-startup --python bake.py -- painted.glb sculpt.glb out.glb [size]
"""
import sys

import bpy

painted, sculpt, out, *rest = sys.argv[sys.argv.index("--") + 1:]
size = int(rest[0]) if rest else 4096
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)


def load(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return next(o for o in bpy.data.objects if o not in before and o.type == "MESH")


low, high = load(painted), load(sculpt)
for obj in (low, high):
    obj.data.shade_smooth()
span = max(low.dimensions)

material = low.data.materials[0]
nodes, links = material.node_tree.nodes, material.node_tree.links
image = bpy.data.images.new("normal", size, size, alpha=False, float_buffer=False)
image.colorspace_settings.name = "Non-Color"
picture = nodes.new("ShaderNodeTexImage")
picture.image = image
for node in nodes:
    node.select = False
picture.select = True
nodes.active = picture

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 4
scene.cycles.device = "CPU"
bpy.ops.object.select_all(action="DESELECT")
high.select_set(True)
low.select_set(True)
bpy.context.view_layer.objects.active = low
bpy.ops.object.bake(type="NORMAL", use_selected_to_active=True, cage_extrusion=0.012 * span,
                    max_ray_distance=0.03 * span, margin=16, normal_space="TANGENT")

bump = nodes.new("ShaderNodeNormalMap")
links.new(picture.outputs["Color"], bump.inputs["Color"])
shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
links.new(bump.outputs["Normal"], shader.inputs["Normal"])
image.pack()
bpy.data.objects.remove(high)
bpy.ops.object.select_all(action="DESELECT")
low.select_set(True)
bpy.ops.export_scene.gltf(filepath=out, use_selection=True, export_format="GLB", export_tangents=True)
print("BAKED", out, flush=True)
