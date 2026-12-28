"""Run in Blender 4.1 with -- <XPlane2Blender source directory> [real OBJ ...].

0.14.2 regression test: GLOBAL_specular preservation, in general.
The 0.14.1 bug: GLOBAL_specular was lost on re-export whenever the
stock XP2B writer did not write ATTR_shiny_rat for the material —
cockpit materials (panel / device / lit_only), metalness files
exported as cockpit type, and per-batch shiny overrides inside a
metalness file — and an explicit ATTR_shiny_rat 0 under a nonzero
GLOBAL_specular was overwritten with the global level.  The HUD case
itself (F-14 hud_image.obj, GLOBAL_specular 1) was only an equivalent
rewrite (ATTR_shiny_rat 1), but the value was lost in general.

The fix has three parts, all measured 2026-12-27 (Blender 4.1.1 +
XP2B 4.4.0-rc-1):
  1. parser.py tracks explicit ATTR_shiny_rat (shiny_set), so an
     explicit 0 is matte even under a nonzero GLOBAL_specular;
  2. blender_import.py carries the effective level
     (shiny if shiny_set else specular) into mat.specular_intensity
     and marks the material, and the optional P15 hook in
     xplane_patch_xp2b.py writes ATTR_shiny_rat from it for the
     materials stock XP2B skips (cockpit / metalness);
  3. the effective level joins the mesh bucket keys (static
     _static_state_key and the rig buckets), so batches at different
     levels become separate meshes and each level reaches slot 0 —
     otherwise only the dominant level survives (real file:
     c172/cockpit_panel_G1000.obj, 7824 triangles at 1.0 + 804 at
     0.2).

Gates (all must pass, else the script raises and prints no PASS):
  1. the P15 hook is installed (the patch state names it);
  2. every export writes bytes > 0 with zero XP2B errors;
  3. DRAWN-bucket equality: the expected drawn buckets, computed
     from the parsed specs (effective level = shiny if shiny_set
     else specular, drawn specs only), equal the export's drawn
     buckets, scanned from the exported text with a state machine
     (GLOBAL_specular / ATTR_shiny_rat / ATTR_reset /
     ATTR_draw_disable / ATTR_draw_enable).  Drawn buckets, not
     all-triangle buckets: the originals contain non-drawn
     click-spot / hidden triangles, and the parser drops 1 triangle
     in cockpit_panel_G1000.obj (raw TRIS sum 8629 vs emitted 8628),
     so the all-triangle counts differ by design;
  4. the exact exported line for S7 (ATTR_shiny_rat 0) — the
     explicit-0 corner.

Synthetic fixtures (generated in a tempdir): S1 GLOBAL_specular 1
(control), S7 GLOBAL_specular 1 + ATTR_shiny_rat 0, S9
ATTR_cockpit + GLOBAL_specular 0.5, S10 ATTR_cockpit +
GLOBAL_specular 1 + ATTR_shiny_rat 0.2, S11 ATTR_cockpit_lit_only +
GLOBAL_specular 1, S12 two batches in one file (1.0 + 0.2) to prove
the bucket split generally.

Real files (default: aircraft/ under the project root, overridable
by passing paths on the command line after the XP2B directory):
f14/F-14D_hud_image.obj (the HUD case, 2 triangles),
f14/F-14D_cockpit.obj (drawn lit_only batch, 414 triangles at 1.0),
c172/cockpit_panel_G1000.obj (the two-level file, 7824 at 1.0 +
804 at 0.2).  Each real file is imported in static mode and in rig
mode (import_animations=True), guarding both bucket keys.

Excluded on purpose, with the measured reason (not a specular
loss, so asserting on them would fail the test for the wrong reason):
sf50/CirrusSF50_cockpit.obj — its 18 visible panel triangles (level
0.85) are swallowed by the pre-existing slot-0 rule (one 5142-tri
mesh whose dominant material is the draw=False click-spot material),
a draw-state issue, not a specular one: drawn buckets are {} == {}
on both sides, so specular is moot there.  c172/Cessna_172SP_
cockpit.obj (G1000 cockpit) — every material is draw=False, drawn
buckets {} == {}.
"""
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import bpy

folder, *rest = sys.argv[sys.argv.index("--") + 1:]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), folder]
import io_xplane2blender as xp
xp.register()
from io_xplane2blender.xplane_types import xplane_file
from xplane_obj_importer.blender_import import import_file
from xplane_obj_importer.parser import parse_xplane_obj
import xplane_obj_importer as _addon
_addon.register()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REAL = [
    PROJECT_ROOT / "aircraft" / "f14" / "F-14D_hud_image.obj",
    PROJECT_ROOT / "aircraft" / "f14" / "F-14D_cockpit.obj",
    PROJECT_ROOT / "aircraft" / "c172" / "cockpit_panel_G1000.obj",
]
REAL_FILES = [Path(p) for p in rest] if rest else DEFAULT_REAL


def quad_source(global_specular=None, shiny=None, cockpit=None):
    """One 2-triangle quad; GLOBAL_specular before ATTR_shiny_rat.
    Same indexed form the 0.14.2 measurement used (POINT_COUNTS +
    9-field VT + TRIS)."""
    text = "I\n800\nOBJ\n"
    if global_specular is not None:
        text += f"GLOBAL_specular {global_specular}\n"
    text += "POINT_COUNTS 4 0 0 4\n"
    for x, y, z, u, v in [(0, 0, 0, 0, 0), (0, 0, 1, 1, 0),
                          (0, 1, 0, 0, 1), (0, 1, 1, 1, 1)]:
        text += f"VT {x} {y} {z} 1 0 0 {u} {v}\n"
    text += "IDX10 0 1 2 1 3 2\n"
    if cockpit is not None:
        text += f"{cockpit}\n"
    if shiny is not None:
        text += f"ATTR_shiny_rat {shiny}\n"
    text += "TRIS 0 6\n"
    return text


def two_batch_source():
    """Two drawn batches in one file: 1.0 then 0.2 (bucket-split case).
    One index pool, two TRIS batches — the standard OBJ8 form real
    files use to vary attributes between batches."""
    text = "I\n800\nOBJ\nGLOBAL_specular 1\nPOINT_COUNTS 8 0 0 8\n"
    for x, y, z, u, v in [(0, 0, 0, 0, 0), (0, 0, 1, 1, 0),
                          (0, 1, 0, 0, 1), (0, 1, 1, 1, 1),
                          (2, 0, 0, 0, 0), (2, 0, 1, 1, 0),
                          (2, 1, 0, 0, 1), (2, 1, 1, 1, 1)]:
        text += f"VT {x} {y} {z} 1 0 0 {u} {v}\n"
    text += ("IDX10 0 1 2 1 3 2 4 5 6 5 7 6\n"
             "TRIS 0 6\n"
             "ATTR_shiny_rat 0.2\n"
             "TRIS 6 6\n")
    return text


def effective_level(spec):
    return round(float(spec.shiny), 4) if spec.shiny_set \
        else round(float(spec.specular), 4)


def expected_drawn_buckets(parsed):
    """From the parsed specs: drawn triangles per effective level."""
    counts = Counter()
    for face_mat in parsed.face_materials:
        spec = parsed.material_specs[int(face_mat)]
        if spec.draw_disabled:
            continue
        counts[effective_level(spec)] += 1
    return dict(counts)


def exported_drawn_buckets(text):
    """State machine over the exported text (same semantics as the
    OBJ8 spec: per batch, ATTR_shiny_rat if present else the file
    GLOBAL_specular, else 0; only drawn batches count)."""
    global_specular = 0.0
    shiny = None
    drawn = True
    counts = Counter()
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        head = parts[0]
        if head == "GLOBAL_specular" and len(parts) >= 2:
            global_specular = float(parts[1])
        elif head == "ATTR_shiny_rat" and len(parts) >= 2:
            shiny = float(parts[1])
        elif head == "ATTR_reset":
            shiny = None
        elif head == "ATTR_draw_disable":
            drawn = False
        elif head == "ATTR_draw_enable":
            drawn = True
        elif head == "TRIS" and len(parts) >= 3 and drawn:
            counts[shiny if shiny is not None else global_specular] += (
                int(parts[2]) // 3)
    return {round(k, 4): v for k, v in counts.items()}


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)


def check_case(path, label, rig=False):
    parsed = parse_xplane_obj(str(path))
    expected = expected_drawn_buckets(parsed)
    clear_scene()
    result = import_file(bpy.context, str(path), export_compatibility=True,
                         import_animations=rig)
    root = result.object
    assert result.export_compatibility_applied, label

    # Gate 1: the P15 hook is live.
    patch_state = str(root.get("xplane_patch_xp2b") or "")
    assert "specular hook: installed" in patch_state, (label, patch_state)

    output = xplane_file.createFileFromBlenderRootObject(
        root, bpy.context.view_layer).write()
    # Gate 2: a real export, error-free.
    assert len(output) > 0, label
    assert not xplane_file.logger.findErrors(), (
        label, xplane_file.logger.findErrors())

    # Gate 3: drawn buckets equal.
    got = exported_drawn_buckets(output)
    assert got == expected, (label, "rig" if rig else "static",
                             "expected", expected, "exported", got)
    print(f"[{label}{' rig' if rig else ''}] DRAWN_BUCKETS: {got} "
          f"BYTES: {len(output)}")
    return output


with TemporaryDirectory() as tmp:
    synthetics = [
        ("S1_gs1", quad_source(global_specular="1")),
        ("S7_gs1_sh0", quad_source(global_specular="1", shiny="0")),
        ("S9_cockpit_gs0.5",
         quad_source(global_specular="0.5", cockpit="ATTR_cockpit")),
        ("S10_cockpit_gs1_sh0.2",
         quad_source(global_specular="1", shiny="0.2",
                     cockpit="ATTR_cockpit")),
        ("S11_litonly_gs1",
         quad_source(global_specular="1",
                     cockpit="ATTR_cockpit_lit_only")),
        ("S12_two_batch", two_batch_source()),
    ]
    s7_output = None
    for label, text in synthetics:
        path = os.path.join(tmp, label + ".obj")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        output = check_case(path, label)
        if label == "S7_gs1_sh0":
            s7_output = output

    # Gate 4: the exact exported line for S7 — an explicit
    # ATTR_shiny_rat 0 under GLOBAL_specular 1 must stay 0.  (XP2B
    # writes the line tab-separated: "ATTR_shiny_rat\t0".)
    assert s7_output is not None
    assert any(line.split() == ["ATTR_shiny_rat", "0"]
               for line in s7_output.splitlines()), s7_output
    print("S7_EXACT_LINE: ATTR_shiny_rat 0 present")

    for real_path in REAL_FILES:
        assert real_path.exists(), real_path
        check_case(real_path, real_path.name)
        check_case(real_path, real_path.name, rig=True)

print("PASS")
