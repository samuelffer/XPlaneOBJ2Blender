"""ACF roundtrip check (0.8.0): import the whole Cessna 172SP via its .acf,
re-export one OBJ (cockpit_1.obj) with XPlane2Blender and compare it with
the original file and with the single-file export of the same OBJ.

Run in Blender 4.1 with -- <XPlane2Blender source directory> [acf path]

What this proves:
- an OBJ imported through the .acf operator keeps the same animation
  channels and geometry as the single-file import (same import_file path,
  only the parent collection differs);
- the export layer is "cockpit" for the cockpit file, as detected from
  the .acf slot flags and the filename;
- the ACF export is byte-identical to the single-file export (the
  per-file root Empty stays at the OBJ datum — it is the file anchor
  and the exporter bakes relative to it, so the scene and the export
  agree; DESIGN-0.9 §2.2, which moved the root to the mesh centroid,
  was reverted before delivery because it displaced the scene).
"""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import bpy

folder = sys.argv[sys.argv.index("--") + 1]
extra = sys.argv[sys.argv.index("--") + 2:]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), folder]
import io_xplane2blender as xp
xp.register()
from io_xplane2blender.xplane_types import xplane_file
import xplane_obj_importer as addon
addon.register()
from xplane_obj_importer.blender_import import import_file
from xplane_obj_importer.parser import parse_xplane_obj

if extra:
    acf_path = extra[0]
else:
    env = os.environ.get("XP_C172_DIR")
    acf_path = (os.path.join(env, "Cessna_172SP.acf") if env else None)
    if not acf_path or not os.path.isfile(acf_path):
        acf_path = str(Path(__file__).resolve().parents[1]
                       / "test" / "aircraft" / "Cessna-172SP" / "Cessna_172SP.acf")

aircraft_dir = os.path.dirname(acf_path)
source = os.path.join(aircraft_dir, "objects", "cockpit_1.obj")

result = bpy.ops.import_scene.xplane_acf(
    filepath=acf_path, automatic_identification=True,
    export_compatibility=True, place_by_acf_offsets=False)
assert result == {"FINISHED"}, result
print("ACF_IMPORTED")
coll = bpy.data.collections["cockpit_1.obj"]
roots = [o for o in coll.objects if o.get("xplane_animation_import")]
assert len(roots) == 1, [o.name for o in roots]
root = roots[0]
print("ACF_ROOT", root.name, "EXPORT_TYPE", root.get("xplane_export_type"),
      "ANIMATED", root["xplane_animated_nodes"])
assert root.get("xplane_export_type") == "cockpit", root.get("xplane_export_type")
assert root["xplane_animated_nodes"] == 4
# The aircraft-layer file must stay "aircraft" (no cockpit spill-over).
# (gear.obj is NOT a good check here: it carries GLOBAL_cockpit_lit, so
# it legitimately exports as cockpit — 0.7.0 did the same.  lights.obj is
# the aircraft-layer file.)
lights_root = [o for o in bpy.data.collections["lights.obj"].objects
               if o.get("xplane_animation_import")][0]
print("LIGHTS_EXPORT_TYPE", lights_root.get("xplane_export_type"))
assert lights_root.get("xplane_export_type") == "aircraft", lights_root.get("xplane_export_type")

bpy.context.view_layer.update()
acf_output = xplane_file.createFileFromBlenderRootObject(
    root, bpy.context.view_layer).write()
assert not xplane_file.logger.findErrors()

# Single-file import of the same OBJ, same options, for the diff.
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
for c in list(bpy.data.collections):
    bpy.data.collections.remove(c)
single = import_file(bpy.context, source, export_compatibility=True,
                     automatic_identification=True)
bpy.context.view_layer.update()
single_output = xplane_file.createFileFromBlenderRootObject(
    single.object, bpy.context.view_layer).write()
assert not xplane_file.logger.findErrors()

if acf_output != single_output:
    a_lines, b_lines = acf_output.splitlines(), single_output.splitlines()
    print("ACF_EXPORT_DIFF lines:", len(a_lines), "vs", len(b_lines))
    for i, (a, b) in enumerate(zip(a_lines, b_lines)):
        if a != b:
            print("  first diff at line", i, ":", repr(a), "!=", repr(b))
            break
# The two exports must be byte-identical: both imports build the same
# rig from the same file, and the per-file root Empty stays at the OBJ
# datum in both (DESIGN-0.9 §2.2 reverted — the root is the file anchor
# and the exporter bakes mesh vertices and bone transforms relative to
# it, so the root offset cancels in the export and the scene stays
# assembled).  The pre-revert 0.9.0 build compared geometry instead
# (≤ 1 mm) because moving the root changed the float32 path the
# exporter bakes the vertices through; with the root back at the datum
# the byte-identical assertion holds again, as in 0.8.1.
assert acf_output == single_output, "ACF export is not byte-identical to the single-file export"
print("ACF_EXPORT_BYTE_IDENTICAL")

# Channel comparison against the original file (same helpers as
# test_roundtrip.py, trimmed to channels).
def channels(model):
    def key_out(node, k):
        if node.kind == "keyed_trans":
            return tuple(v - r for v, r in zip(k[1], node.rest_translation))
        return tuple(k[1])
    return sorted(
        (n.kind, n.dataref, n.loop,
         tuple((k[0], key_out(n, k)) for k in n.keys))
        for n in model.anim_nodes if n.kind.startswith("keyed_"))

def channels_match(a, b, *, tol=0.001):
    b = list(b)
    unmatched = []
    for rec in a:
        found = None
        for i, other in enumerate(b):
            if rec[0] != other[0] or rec[1] != other[1]:
                continue
            if abs(rec[2] - other[2]) > 1e-5 or len(rec[3]) != len(other[3]):
                continue
            ok = True
            for (i1, o1), (i2, o2) in zip(rec[3], other[3]):
                if abs(i1 - i2) > 1e-5 or len(o1) != len(o2):
                    ok = False
                    break
                if any(abs(x - y) > tol for x, y in zip(o1, o2)):
                    ok = False
                    break
            if ok:
                found = i
                break
        if found is None:
            unmatched.append(rec)
        else:
            b.pop(found)
    return unmatched, b

with TemporaryDirectory() as tmp:
    path = Path(tmp) / "result.obj"
    path.write_text(acf_output, encoding="utf8")
    restored = parse_xplane_obj(str(path), collect_animations=True)
original = parse_xplane_obj(source, collect_animations=True)
before, after = channels(original), channels(restored)
unmatched_before, unmatched_after = channels_match(before, after)
print("ACF_CHANNEL_DIFF", unmatched_before, unmatched_after)
assert not unmatched_before and not unmatched_after
print("ACF_CHANNELS", len(before))
print("PASS")
