"""Run inside Blender: compare our imported OBJ against an MCX-exported DAE.

Usage:
  blender --background --factory-startup --python compare_oracle_blender.py -- <obj> <dae>
"""

import os
import sys

import bpy
from mathutils.kdtree import KDTree
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import xplane_obj_importer as addon
from xplane_obj_importer.parser import parse_xplane_obj

args = sys.argv[sys.argv.index("--") + 1:]
obj_path, dae_path = args[0], args[1]


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in list(bpy.data.meshes):
        if block.users == 0:
            bpy.data.meshes.remove(block)


def world_vertices_from_scene():
    pts = []
    dup = set()
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        me = obj.data
        for v in me.vertices:
            p = obj.matrix_world @ v.co
            key = (round(p.x, 4), round(p.y, 4), round(p.z, 4))
            if key not in dup:
                dup.add(key)
                pts.append(p.copy())
    return pts


def bounds(pts):
    return (
        Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
        Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))),
    )


# ---- our importer ---------------------------------------------------------
clear_scene()
addon.register()
bpy.ops.import_scene.xplane_obj(filepath=obj_path)
our_obj = bpy.context.view_layer.objects.active
our_pts = world_vertices_from_scene()
our_tris = len(our_obj.data.polygons)
our_bbox = bounds(our_pts)
print("OURS tris", our_tris, "verts", len(our_pts), "bounds", tuple(round(v, 3) for v in our_bbox[0]), tuple(round(v, 3) for v in our_bbox[1]))

# ---- MCX DAE in Blender ---------------------------------------------------
clear_scene()
bpy.ops.wm.collada_import(filepath=dae_path)
dae_pts = world_vertices_from_scene()
dae_tris = sum(len(o.data.polygons) for o in bpy.context.scene.objects if o.type == "MESH")
dae_bbox = bounds(dae_pts)
print("MCX  tris", dae_tris, "verts", len(dae_pts), "bounds", tuple(round(v, 3) for v in dae_bbox[0]), tuple(round(v, 3) for v in dae_bbox[1]))

# ---- nearest-vertex comparison (D AE set as reference) --------------------
tree = KDTree(len(dae_pts))
for i, p in enumerate(dae_pts):
    tree.insert(p, i)
tree.balance()
dists = []
for p in our_pts:
    _, _, d = tree.find(p)
    dists.append(d)
dists.sort()
n = len(dists)
print("OURS->MCX nearest vertex distance: median %.5f m, p95 %.5f m, p99 %.5f m, max %.5f m" % (
    dists[n // 2], dists[int(n * 0.95)], dists[int(n * 0.99)], dists[-1]))
print("VERTICES within 1 mm: %.2f%%  within 1 cm: %.2f%%" % (
    100.0 * sum(1 for d in dists if d <= 0.001) / n,
    100.0 * sum(1 for d in dists if d <= 0.01) / n))
