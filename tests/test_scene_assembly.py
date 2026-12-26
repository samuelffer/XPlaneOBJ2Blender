"""Scene-assembly regression check (0.9.0, DESIGN-0.9 §2.2 reverted):
meshes must sit at aircraft coordinates in the Blender scene, not
displaced by a moved file root.

The per-file root Empty stays at the OBJ datum (0,0,0) — it is the file
anchor, and the exporter bakes relative to it, so moving it would
displace the scene without changing the export.  This check pins the
0.8.1 scene positions: after importing SF-50 gear.obj (single file)
and the Cessna 172SP via its .acf, known mesh world bbox centres must
match the 0.8.1 values within 1 mm, and the file roots must be at the
datum.

References (0.8.1 audit JSONs, ~/workspace/xplane-0.9/audit_*.json):
- SF-50 gear.obj, mesh gear_trans_tire_vertical_deflection_mtr_0_mesh:
  centre (0.001, -0.664, -0.284); mtr_1 (-1.457, -3.930, -0.555);
  mtr_2 (1.461, -3.930, -0.555).  (The 0.9.0 pre-revert build put the
  mtr_0 mesh at (0.002, -3.464, -0.829) — displaced by the centroid
  (0, -2.8, -0.545) — and the root at (0.001, -2.8, -0.545).)
- C172 gear.obj (via .acf; all Laminar .acf offsets are zero, so the
  .acf import must match the single-file audit): mesh
  gear_trans_tire_vertical_deflection_mtr_0_mesh centre
  (-0.002, 0.286, -0.958).

Run in Blender 4.1 with -- [sf50_gear.obj] [c172.acf]
Defaults are the VM model paths; XP_SF50_GEAR / XP_C172_ACF override.
"""
import os
import sys
from pathlib import Path

import bpy
from mathutils import Vector

extra = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xplane_obj_importer as addon
addon.register()
from xplane_obj_importer.blender_import import import_file

SF50_GEAR = (extra[0] if len(extra) > 0 else os.environ.get(
    "XP_SF50_GEAR",
    "/home/hatch/workspace/xplane-0.9/models/SF-50/gear.obj"))
C172_ACF = (extra[1] if len(extra) > 1 else os.environ.get(
    "XP_C172_ACF",
    "/home/hatch/workspace/xplane-0.8.1/aircraft/Cessna 172SP/Cessna_172SP.acf"))

TOL = 0.001  # 1 mm

# (mesh name, 0.8.1 world bbox centre)
SF50_EXPECTED = [
    ("gear_trans_tire_vertical_deflection_mtr_0_mesh", (0.001, -0.664, -0.284)),
    ("gear_trans_tire_vertical_deflection_mtr_1_mesh", (-1.457, -3.930, -0.555)),
    ("gear_trans_tire_vertical_deflection_mtr_2_mesh", (1.461, -3.930, -0.555)),
]
C172_EXPECTED = [
    ("gear_trans_tire_vertical_deflection_mtr_0_mesh", (-0.002, 0.286, -0.958)),
]


def world_bbox_centre(obj):
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    return Vector(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                   (min(zs) + max(zs)) / 2))


def check_centre(obj, expected, label):
    bpy.context.view_layer.update()
    centre = world_bbox_centre(obj)
    diffs = [abs(centre[i] - expected[i]) for i in range(3)]
    print(f"ASSEMBLY {label}: centre "
          f"({centre.x:.3f}, {centre.y:.3f}, {centre.z:.3f}) "
          f"expected {expected} max diff {max(diffs):.6f} m")
    assert max(diffs) <= TOL, (
        f"{label}: mesh centre {tuple(centre)} != 0.8.1 {expected} "
        f"(diff {max(diffs):.6f} m > {TOL} m)")


def check_root_at_datum(root, label):
    loc = tuple(root.matrix_world.translation)
    print(f"ASSEMBLY {label}: root {root.name} at "
          f"({loc[0]:.3f}, {loc[1]:.3f}, {loc[2]:.3f})")
    assert all(abs(v) <= TOL for v in loc), (
        f"{label}: root {root.name} not at the OBJ datum: {loc}")


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


# ---- SF-50 gear.obj, single-file rig import ------------------------------
assert os.path.isfile(SF50_GEAR), f"SF-50 gear.obj not found: {SF50_GEAR}"
clear_scene()
result = import_file(bpy.context, SF50_GEAR, import_animations=True)
root = result.object
assert root.type == "EMPTY", root.type
check_root_at_datum(root, "SF-50 gear.obj")
meshes = {o.name: o for o in bpy.data.objects if o.type == "MESH"}
for name, expected in SF50_EXPECTED:
    assert name in meshes, f"SF-50 gear.obj: mesh {name} not found"
    check_centre(meshes[name], expected, f"SF-50 gear.obj {name}")

# ---- Cessna 172SP via .acf -----------------------------------------------
assert os.path.isfile(C172_ACF), f"C172 .acf not found: {C172_ACF}"
clear_scene()
result = bpy.ops.import_scene.xplane_acf(
    filepath=C172_ACF, automatic_identification=True,
    export_compatibility=False, place_by_acf_offsets=True)
assert result == {"FINISHED"}, result
coll = bpy.data.collections["gear.obj"]
roots = [o for o in coll.objects if o.get("xplane_animation_import")]
assert len(roots) == 1, [o.name for o in roots]
check_root_at_datum(roots[0], "C172 .acf gear.obj")
meshes = {o.name: o for o in coll.objects if o.type == "MESH"}
for name, expected in C172_EXPECTED:
    assert name in meshes, f"C172 gear.obj: mesh {name} not found in collection"
    check_centre(meshes[name], expected, f"C172 .acf gear.obj {name}")

print("PASS")
