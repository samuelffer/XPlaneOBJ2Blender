"""Run OUR importer 0.9.0 under Blender 4.1.1 and re-export via XPlane2Blender.

Usage:
  blender -b --factory-startup --python-exit-code 1 -P bench_ours.py -- \
      <xp2b_dir> <obj_file> <out_dir>

Prints BENCH_JSON {...} with import time, triangle/mesh counts, channel
count (from our parser), export path and export time.
"""
import json
import os
import sys
import time
from pathlib import Path

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
folder, source, outdir = args[0], args[1], args[2]
outdir = Path(outdir)
outdir.mkdir(parents=True, exist_ok=True)
xp2b_parent = Path(folder)
if xp2b_parent.name == "io_xplane2blender":
    xp2b_parent = xp2b_parent.parent
sys.path[:0] = [str(Path("/home/hatch/workspace/xplane-0.12/work12")), str(xp2b_parent)]
import io_xplane2blender as xp  # noqa: E402
xp.register()
try:
    from io_xplane2blender.xplane_utils.xplane_lights_txt_parser import parse_lights_file
    parse_lights_file()
except Exception as exc:  # noqa: BLE001
    print("LIGHTS_TXT_NOT_LOADED", exc)
from io_xplane2blender.xplane_types import xplane_file  # noqa: E402
from xplane_obj_importer.blender_import import import_file  # noqa: E402
from xplane_obj_importer.parser import parse_xplane_obj  # noqa: E402

t0 = time.time()
result = import_file(bpy.context, source, import_animations=True,
                     export_compatibility=True)
import_time = time.time() - t0
bpy.context.view_layer.update()
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
tris = sum(len(o.data.polygons) for o in meshes)
parsed = parse_xplane_obj(source, collect_animations=True)
n_channels = len([n for n in parsed.anim_nodes if n.kind.startswith("keyed_")])

root = result.object
t1 = time.time()
obj = xplane_file.createFileFromBlenderRootObject(root, bpy.context.view_layer)
output = obj.write()
export_time = time.time() - t1
errors = xplane_file.logger.findErrors()
out_path = outdir / Path(source).name
out_path.write_text(output, encoding="utf8")
print("BENCH_JSON", json.dumps({
    "importer": "ours-0.12.0",
    "source": source,
    "import_time_s": round(import_time, 2),
    "export_time_s": round(export_time, 2),
    "mesh_objects": len(meshes),
    "blender_tris": tris,
    "parsed_emitted_tris": result.parsed.emitted_triangles,
    "parsed_channels": n_channels,
    "parsed_manipulators": len(parsed.manipulators),
    "parsed_lights": len(parsed.lights),
    "parsed_light_levels": len(parsed.light_levels),
    "export_errors": bool(errors),
    "export_path": str(out_path),
    "export_bytes": len(output),
    "rig_warnings": root.get("xplane_animation_warnings", "[]"),
}))
