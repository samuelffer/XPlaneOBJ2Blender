"""Run in Blender 4.1 with -- <XPlane2Blender source directory> <lights OBJ>.

0.14.2 (P14) regression test: import an OBJ whose LIGHT_CUSTOM /
LIGHT_SPILL_CUSTOM lines carry an alpha in slot 4 and assert the
re-export writes the R G B A tokens back IDENTICALLY, as exact
strings.  The 0.14.1 bug folded the alpha into the RGB (visually
exact) and wrote alpha 1 (spill) or Blender's default energy 10
(custom) in that slot, so the original alpha was lost: on
custom_lights.obj the custom line came back 0.5 0.25 0 10 for an
original 1 0.5 0 0.5, and the spill line 0 0.80000001 0 1 for an
original 0 1 0 0.8.

No Laminar file carries LIGHT_CUSTOM / LIGHT_SPILL_CUSTOM (0 lines
in the whole 0.14.1 aircraft suite), so the cases live in the
synthetic file test/synthetic/spill_alpha.obj (6 lines: alpha 0.5 /
0.8 / 1.0 / 0 / 0.25 with RGB above 1 / 0.6 with a non-unit
direction).  Any OBJ with custom/spill_custom lines may be passed
instead (e.g. test/synthetic/custom_lights.obj).

Gates (all must pass, else the script raises and prints no PASS):
  1. the P14 patch hook is installed (the patch state names it);
  2. every custom/spill_custom light carries the
     xplane_light_spill_alpha_exact marker, its
     xplane_light_spill_rgba property holds the original R G B A
     tokens, and its preview colour is still the folded RGB
     (visually identical to 0.14.1) with Blender's default energy
     untouched;
  3. the export writes bytes > 0 with zero XP2B errors;
  4. LIGHT_CUSTOM / LIGHT_SPILL_CUSTOM lines: same count, and
     slots 1-4 (R G B A) identical to the original as exact strings,
     matched by effective rest-pose position;
  5. light positions within 0.107 mm (the 0.13.0/0.14.0 gate).
"""
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import bpy

folder, *rest = sys.argv[sys.argv.index("--") + 1:]
source = rest[0] if rest else str(
    Path(__file__).resolve().parents[1]
    / "test" / "synthetic" / "spill_alpha.obj")
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), folder]
import io_xplane2blender as xp
xp.register()
from io_xplane2blender.xplane_types import xplane_file
from xplane_obj_importer.blender_import import import_file
from xplane_obj_importer.parser import parse_xplane_obj
import xplane_obj_importer as _addon
_addon.register()

result = import_file(bpy.context, source, import_animations=True,
                     export_compatibility=True)
root = result.object
assert result.export_compatibility_applied

# Gate 1: the P14 hook is live.
patch_state = str(root.get("xplane_patch_xp2b") or "")
print("PATCH_STATE:", patch_state)
assert "spill alpha hook: installed" in patch_state, patch_state

# Gate 2: markers + stored RGBA tokens match the file, and the preview
# is still the folded colour with the default energy untouched.  Each
# light object carries its file params verbatim in
# xplane_light_params, so the match is per object, not by order.
orig = parse_xplane_obj(source, collect_animations=True)
n_orig = sum(1 for light in orig.lights
             if light.kind in ("custom", "spill_custom"))
n_markers = 0
for obj in result.light_objects:
    kind = obj.get("xplane_light_kind")
    if kind not in ("custom", "spill_custom"):
        continue
    n_markers += 1
    toks = str(obj.get("xplane_light_params") or "").split()
    assert len(toks) >= 4, (obj.name, toks)
    rgba = toks[0:4]
    rgb = [float(t) for t in toks[0:3]]
    alpha = float(toks[3])
    assert bool(obj.get("xplane_light_spill_alpha_exact")), obj.name
    assert str(obj.get("xplane_light_spill_rgba") or "") == " ".join(rgba), (
        obj.name, obj.get("xplane_light_spill_rgba"), rgba)
    folded = tuple(round(c * alpha, 6) for c in rgb)
    preview = tuple(round(c, 6) for c in obj.data.color)
    assert preview == folded, (obj.name, preview, folded)
    assert abs(obj.data.energy - 10.0) < 1e-9, (obj.name, obj.data.energy)
    print(f"  MARKER_OK {obj.name} rgba={' '.join(rgba)} "
          f"preview={preview} energy={obj.data.energy}")
assert n_markers == n_orig and n_markers > 0, (n_markers, n_orig)
print("CUSTOM_SPILL_LIGHTS:", n_markers)
print("PREVIEW_FOLDED_OK")

with TemporaryDirectory() as tmp:
    out_path = os.path.join(tmp, "out.obj")
    obj = xplane_file.createFileFromBlenderRootObject(
        root, bpy.context.view_layer)
    output = obj.write()
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(output)
    n_bytes = os.path.getsize(out_path)

    # Gate 3: a real export, error-free.
    assert n_bytes > 0, n_bytes
    assert not xplane_file.logger.findErrors(), (
        xplane_file.logger.findErrors())

    def _custom_lines(path):
        lines = {}
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parts = line.split()
                if parts and parts[0] in ("LIGHT_CUSTOM",
                                          "LIGHT_SPILL_CUSTOM"):
                    pos = tuple(round(float(parts[i]), 3)
                                for i in (1, 2, 3))
                    lines.setdefault(pos, []).append(tuple(parts))
        return lines

    orig_lines = _custom_lines(source)
    rest_lines = _custom_lines(out_path)

    # Gate 4: same lines, slots 1-4 (R G B A) identical as strings.
    # (The rest of the line is XP2B's: the spill direction is
    # normalised to a unit vector on export, so it is not compared
    # token by token here — test_roundtrip.py covers it.)
    n_orig = sum(len(v) for v in orig_lines.values())
    n_rest = sum(len(v) for v in rest_lines.values())
    assert n_orig == n_rest and n_orig > 0, (n_orig, n_rest)
    for pos in sorted(set(orig_lines) | set(rest_lines)):
        assert pos in orig_lines and pos in rest_lines, pos
        assert len(orig_lines[pos]) == len(rest_lines[pos]), pos
        for o, r in zip(sorted(orig_lines[pos]),
                        sorted(rest_lines[pos])):
            assert o[0] == r[0] and o[4:8] == r[4:8], (pos, o, r)
    print(f"RGBA_IDENTICAL: {n_orig} custom/spill lines, "
          f"slots 1-4 exact as strings")

    # Gate 5: light positions within 0.107 mm.
    restored = parse_xplane_obj(out_path, collect_animations=True)

    def _positions(model):
        out = {}
        for light in model.lights:
            if light.kind in ("custom", "spill_custom"):
                out.setdefault(light.kind, []).append(
                    light.world_position_blender)
        return out

    max_dev_mm = 0.0
    for kind, opos in _positions(orig).items():
        rpos = _positions(restored).get(kind, [])
        for op in opos:
            best = min((math.dist(op, rp) for rp in rpos),
                       default=float("inf"))
            max_dev_mm = max(max_dev_mm, best * 1000.0)
    print(f"MAX_POS_DEV_MM: {max_dev_mm:.4f}  BYTES: {n_bytes}")
    assert max_dev_mm <= 0.107, max_dev_mm

print("PASS")
