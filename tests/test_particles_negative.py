"""Negative control for particle import (PARTICLE-DESIGN §6.4.6).

Run in Blender 4.1 with -- <XPlane2Blender source directory>.
Takes the B738 particles.obj, removes its PARTICLE_SYSTEM line, and
checks the importer falls back to reference markers + warning (zero
emitter_particle Empties) and the XP2B export contains no EMITTER
lines and no error.
"""
import sys
import os
from pathlib import Path

folder, = sys.argv[sys.argv.index("--") + 1:]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), folder]
import bpy
import io_xplane2blender as xp
xp.register()
from io_xplane2blender.xplane_types import xplane_file
from xplane_obj_importer.blender_import import import_file

# 0.11.0: the VM copy of the B738 particles.obj lives in the 0.9 proj
# tree (work/ has no aircraft/ folder); the 0.10.0 test read it from
# proj/tests' parents[1] = proj/.
source = (Path("/home/hatch/workspace/xplane-0.9/proj/aircraft")
          / "Boeing B737-800" / "objects" / "particles" / "particles.obj")
text = source.read_text(encoding="utf8")
stripped = "\n".join(
    line for line in text.splitlines()
    if not line.strip().startswith("PARTICLE_SYSTEM")) + "\n"
from tempfile import TemporaryDirectory
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "particles_nops.obj"
    path.write_text(stripped, encoding="utf8")
    result = import_file(bpy.context, str(path), import_animations=True,
                         export_compatibility=True)
    root = result.object
    assert result.emitter_count == 13, result.emitter_count
    assert result.emitter_xp2b is False
    print("EMITTER_XP2B", result.emitter_xp2b)
    import json
    rig_warnings = json.loads(root.get("xplane_animation_warnings", "[]"))
    print("RIG_WARNINGS", rig_warnings)
    assert any("no PARTICLE_SYSTEM" in w for w in rig_warnings), rig_warnings
    native = [o for o in bpy.context.scene.objects
              if o.type == "EMPTY" and hasattr(o, "xplane")
              and o.xplane.special_empty_props.special_type == "emitter_particle"]
    assert not native, [o.name for o in native]
    markers = [o for o in bpy.context.scene.objects
               if o.get("xplane_emitter_name")]
    assert len(markers) == 13, [o.name for o in markers]
    assert all(o.empty_display_type == "SPHERE" for o in markers)
    bpy.context.view_layer.update()
    obj = xplane_file.createFileFromBlenderRootObject(root, bpy.context.view_layer)
    output = obj.write()
    assert output, "empty export"
    assert not xplane_file.logger.findErrors()
    assert "EMITTER" not in output, "export must not contain EMITTER lines"
    assert "PARTICLE_SYSTEM" not in output
    print("EXPORT_NO_EMITTER_LINES", True)
print("PASS")
