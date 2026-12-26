"""Render an X-Plane OBJ imported with the beta animation rig at a given frame.

Usage:
  blender --background --factory-startup --python tests/render_rig_preview.py -- \
      <out.png> <frame> <obj_path> [dx,dy,dz] [dist_scale]

The camera frames the evaluated meshes at the requested frame, the world is
dark and three sun lights plus a fill light keep the parts readable.  The
render is evidence only: it uses the add-on's public operator, not a second
mesh path.
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import xplane_obj_importer as addon  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
out_path = args[0]
frame = float(args[1])
obj_path = args[2]
view = tuple(float(x) for x in args[3].split(",")) if len(args) > 3 else (0.6, -1.0, 0.55)
dist_scale = float(args[4]) if len(args) > 4 else 0.88

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
for block in (bpy.data.meshes, bpy.data.materials, bpy.data.actions, bpy.data.images):
    for item in list(block):
        if item.users == 0:
            block.remove(item)

addon.register()
res = bpy.ops.import_scene.xplane_obj(filepath=obj_path, import_animations=True, use_textures=True)
print("IMPORT", res, "frame", frame)
scene = bpy.context.scene
scene.frame_set(int(frame), subframe=frame - int(frame))
bpy.context.view_layer.update()
meshes = [o for o in scene.objects if o.type == "MESH"]
empties = [o for o in scene.objects if o.type == "EMPTY"]
animated = [e for e in empties if e.get("xplane_animated")]
print("RIG", len(animated), "animated nodes,", len(meshes), "meshes")

# Evaluated world bounds at the requested frame (mesh objects are parented to
# the animated empties, so their rest-data coordinates are not world space).
dg = bpy.context.evaluated_depsgraph_get()
lo = np.array([1e18, 1e18, 1e18])
hi = -lo
for obj in meshes:
    ev = obj.evaluated_get(dg)
    mw = np.array(ev.matrix_world, dtype=np.float64)
    me = ev.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    world = co.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
    lo = np.minimum(lo, world.min(axis=0))
    hi = np.maximum(hi, world.max(axis=0))
center = Vector(((lo + hi) * 0.5).tolist())
size = float(np.linalg.norm(hi - lo))
print("BOUNDS", np.round(lo, 3).tolist(), np.round(hi, 3).tolist(), "size", round(size, 2))

scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 1100
scene.render.resolution_y = 720
scene.render.film_transparent = False
try:
    scene.eevee.taa_render_samples = 32
except Exception:
    pass

world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.035, 0.04, 0.05, 1.0)
    bg.inputs[1].default_value = 1.6

for rot, energy in (((math.radians(55), 0, math.radians(35)), 4.0),
                    ((math.radians(115), 0, math.radians(190)), 3.0),
                    ((math.radians(25), 0, math.radians(-120)), 2.5),
                    ((math.radians(80), 0, math.radians(80)), 1.5)):
    ld = bpy.data.lights.new("Sun", "SUN")
    ld.energy = energy
    lo_ = bpy.data.objects.new("Sun", ld)
    lo_.rotation_euler = rot
    scene.collection.objects.link(lo_)

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 50
cam_data.clip_end = 2000
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

fov = 2 * math.atan(0.5 * 36.0 / cam_data.lens)
direction = Vector(view).normalized()
dist = (size * 0.5) / math.tan(fov * 0.5) * dist_scale
cam.location = center + direction * dist
look = center - cam.location
cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = out_path
bpy.ops.render.render(write_still=True)
print("RENDERED", out_path)
addon.unregister()
