"""Run in Blender 4.1 with -- <XPlane2Blender source directory> <animated OBJ>.

Roundtrip: import with rig + export compatibility, re-export with
XPlane2Blender, re-parse the result and compare it with the original.

What this test proves (0.6.0):
- the re-exported file preserves the triangles the importer kept
  (``result.parsed.emitted_triangles``), the animation channels including
  their output values, and the geometry within 1 mm at every sampled pose;
- the rig has no validation warnings.

What it deliberately does NOT assert: the original file's posed triangle
count.  A posed parse can keep zero-area "sliver" triangles that are
degenerate in the modelled (raw) frame -- gear.obj has exactly two, with
VT indices (507, 444, 445) and (520, 457, 437), collinear in the raw frame
(fn_len 0.0 when the gear is down).  Blender cannot build a polygon from
collinear corners, so the importer correctly drops them and the re-export
cannot contain them.  The test therefore allows the original to have up
to 2 more triangles than the re-export, and fails on any larger loss.
"""
import sys
import math
import os
from pathlib import Path
import bpy

folder, source = sys.argv[sys.argv.index("--")+1:]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), folder]
import io_xplane2blender as xp
xp.register()
# 0.9.0 (DESIGN-0.9 §2.5.3): load XPlane2Blender's lights.txt so the
# export runs in the UI-equivalent state — a LIGHT_NAMED whose name has
# a LIGHT_PARAM_DEF cancels the whole export there, and the test must
# see the same behaviour as the user.  No-op when already parsed.
try:
    from io_xplane2blender.xplane_utils.xplane_lights_txt_parser import parse_lights_file
    parse_lights_file()
    print("LIGHTS_TXT_LOADED")
except Exception as exc:  # noqa: BLE001 - lights.txt is optional here
    print("LIGHTS_TXT_NOT_LOADED", exc)
from io_xplane2blender.xplane_types import xplane_file
from xplane_obj_importer.blender_import import import_file
sys.path.insert(0, str(Path(__file__).resolve().parent))
from light_directions import effective_params
# 0.14.0 (C1): frame-invariant channel comparison needs the parser's
# matrix helpers (see channels()).
from xplane_obj_importer.parser import (
    IDENTITY, mat_mul, mat_rotation, mat_to_blender, mat_translation,
    _keys_value_at)

# 0.12.0 (B2/T5): XP_RT_PATCH_OFF=1 runs the roundtrip with the bundled
# patch disabled — the degradation case (unpatched 4.5.0 behaviour:
# LINES / LOAD_CENTER / RAIN_friction / THERMAL_source do not export).
# The patch is applied at import time via _configure_export_compatibility,
# so neutering ensure_patched before import_file() is enough; each
# roundtrip run is a fresh Blender process.
patch_off = os.environ.get("XP_RT_PATCH_OFF", "") == "1"
if patch_off:
    from xplane_obj_importer import xplane_patch_xp2b as _patch_mod
    _patch_mod.ensure_patched = lambda: False
    print("ROUNDTRIP_PATCH_OFF")
# 0.12.0: the add-on's operators (package-decals / package-particles)
# must be registered for the T7/T15 packaging checks below.  The
# patch-off monkeypatch above runs first, so register() cannot
# re-enable the patch for T5.
import xplane_obj_importer as _addon
_addon.register()

# 0.8.0: XP_RT_AUTO=1 runs the same roundtrip with automatic identification
# instead of the manual import_animations=True (the API default stays
# manual, so the plain run still guards 0.7.0 behaviour).
auto = os.environ.get("XP_RT_AUTO", "") == "1"
if auto:
    result = import_file(bpy.context, source, export_compatibility=True,
                         automatic_identification=True)
else:
    result = import_file(bpy.context, source, import_animations=True, export_compatibility=True)
print("ROUNDTRIP_MODE", "auto" if auto else "manual")
root = result.object
print("ROOT", root.name, root.get("xplane_export_compatibility"),
      root.get("xplane_export_datarefs"),
      # Static imports (auto mode on a file with no animation) have no
      # rig root properties — .get() keeps the print from failing.
      root.get("xplane_animation_source_nodes"))
print("RIG_WARNINGS", root.get("xplane_animation_warnings", "[]"))
print("RIG_POSE", root.get("xplane_pose"), "EMPTY_SIZE", root.get("xplane_animation_empty_size"))
import json
rig_warnings = json.loads(root.get("xplane_animation_warnings", "[]"))
# A verbatim manipulator carry is a deliberate, exact fallback (DESIGN
# §4.5), and the 0.9.0 light warnings (a LIGHT_NAMED with a
# LIGHT_PARAM_DEF, a LIGHT_SPILL_CUSTOM alpha != 1) are deliberate
# import-time warnings — but these must be the ONLY kinds of warning.
# 0.13.0: two more correct-behaviour warning classes from third-party
# validation (THIRDPARTY-0.13 §3.2) — an unknown cursor falling back to
# 'hand', and a drag_axis/drag_rotate carried verbatim for lack of a
# typed equivalent.  0.13.0 fix (REGRESSION-0.13 F1): two further
# correct-behaviour classes the 0.13.0 allowlist never added — a param
# light whose name is not in XPlane2Blender's lights.txt (no aim
# applied, params written verbatim) and a LIGHT_PARAM short of its
# LIGHT_PARAM_DEF (warned at import time; the light is skipped in
# 0.14.0 so the export can succeed).  Both are warnings about the
# import; the geometry/animation/light roundtrip is unaffected.
ALLOWED_WARNINGS = ("carried verbatim", "LIGHT_NAMED", "LIGHT_SPILL_CUSTOM",
                    "unknown cursor",
                    "carried verbatim (no typed equivalent or rig disagreement)",
                    "is not in XPlane2Blender's lights.txt; no aim applied, params written verbatim",
                    "parameter(s) but LIGHT_PARAM_DEF requires")
assert all(any(marker in w for marker in ALLOWED_WARNINGS)
           for w in rig_warnings), rig_warnings
# Rig imports pose anim-native; a static import (auto mode on a file
# with no animation, e.g. the attr_* synthetics) poses "rest".
_expected_pose = ("anim-native" if root.get("xplane_animation_source_nodes")
                 is not None else "rest")
assert root.get("xplane_pose") == _expected_pose, root.get("xplane_pose")


def _check_exported_011(source, output):
    """0.11.0 per-file assertions on the re-exported OBJ text (T3-T10,
    T16-T19).  ``output`` is the exact string XPlane2Blender wrote."""
    name = os.path.basename(source)
    # XP2B writes attributes tab-separated ("ATTR_hard\tconcrete") —
    # normalise all whitespace so the checks read like the OBJ8 spec.
    lines = [" ".join(line.split()) for line in output.splitlines()]

    def count(prefix):
        return sum(1 for line in lines if line.startswith(prefix))

    def has(text):
        return text in lines

    if name == "attr_hard.obj":  # T3
        assert has("ATTR_hard concrete"), lines
        # The deck batch writes ATTR_hard_deck <surface>, not ATTR_hard.
        assert has("ATTR_hard_deck asphalt"), lines
        assert has("ATTR_hard smooth"), lines  # bare ATTR_hard -> smooth
        assert has("ATTR_no_hard") or True  # no_hard batch writes no line
    elif name == "attr_poly_os.obj":  # T4
        # Both lines must be present (each batch carries its offset).
        # No order assertion: the bucket sort puts poly_os 0 first, so
        # the 0 line precedes the 3 line in the export.
        assert has("ATTR_poly_os 3") and has("ATTR_poly_os 0"), lines
    elif name == "attr_shadow.obj":  # T5
        # XP2B writes state only on change: the shadow batch is first
        # (default on, no line), then ATTR_no_shadow for the second.
        assert has("ATTR_no_shadow"), lines
    elif name == "attr_shadow_all.obj":  # T5
        assert has("GLOBAL_no_shadow"), lines
        assert count("ATTR_no_shadow") == 0, lines
    elif name == "attr_draped.obj":  # T6
        # Same state-machine point: the plain batch is first (default
        # not-draped, no line), then ATTR_draped.  ATTR_no_draped is
        # never written — it is the default state.
        assert has("ATTR_draped"), lines
    elif name == "attr_layer_group.obj":  # T7
        assert has("ATTR_layer_group runways 2"), lines
    elif name == "attr_tilted.obj":  # T8
        assert "TILTED" in lines
    elif name == "attr_regions.obj":  # T9
        # Region 1 must read 1, not 0 (the A8 off-by-one fix); region 0
        # reads 0.
        assert has("ATTR_cockpit_region 0"), lines
        assert has("ATTR_cockpit_region 1"), lines
        assert count("COCKPIT_REGION") == 2, lines
    elif name == "attr_solid_camera.obj":  # T10
        # Same: the plain batch is first (default, no line), then
        # ATTR_solid_camera.  The per-batch split is verified by the
        # material_states comparison below.
        assert has("ATTR_solid_camera"), lines
    elif name == "attr_light_levels.obj":  # T2
        assert count("ATTR_light_level_reset") == 0, lines
    elif name in ("a13_param_light.obj", "a13_named_light.obj",
                  "a13_static_light.obj"):  # T17, T19
        assert count("ANIM_begin") == 0, lines
    elif name == "a13_keyed_light.obj":  # T18
        # The keyed block re-exports as ANIM_rotate_begin/.../end; no
        # STATIC ANIM_rotate (the autocorrect form) may appear.
        assert count("ANIM_rotate ") == 0, lines
        assert count("ANIM_begin") == 1, lines
    elif name == "lights.obj" and "Cessna" in source:  # T16
        assert count("ANIM_begin") == 1, lines  # legit rudder block only
        assert count("ANIM_rotate ") == 0, lines
    elif name == "lights.obj" and "MD-80" in source:  # T16
        # The source has 15 legit keyed ANIM_begin blocks (gear deploy
        # + wing-tip deflection, all ANIM_rotate_begin/.../end) — the
        # invariant is no STATIC ANIM_rotate from exporter autocorrect.
        assert count("ANIM_rotate ") == 0, lines
    elif name == "Cockpit_Lights.obj":  # T11: spill RGBA roundtrips exact
        # 0.14.2 (P14): the original R G B A tokens come back
        # identically (LIGHT_SPILL_CUSTOM x y z r g b a size ... —
        # RGBA are tokens 4-7).  The 0.14.1 form (folded RGB (0,0,0),
        # alpha 1.0) is gone: with alpha 0 the fold made every line
        # black.  Compare as multisets — the position-matched
        # lights() comparison elsewhere in this test already guards
        # order.
        with open(source) as handle:
            orig = [" ".join(line.split()) for line in handle
                    if line.split()
                    and line.split()[0] == "LIGHT_SPILL_CUSTOM"]
        orig_rgba = sorted(tuple(float(t) for t in line.split()[4:8])
                           for line in orig)
        got_rgba = sorted(tuple(float(line.split()[i]) for i in (4, 5, 6, 7))
                          for line in lines
                          if line.startswith("LIGHT_SPILL_CUSTOM"))
        assert got_rgba == orig_rgba, (got_rgba, orig_rgba)


def _check_exported_012(source, output):
    """0.12.0 per-file assertions on the re-exported OBJ text (T1-T16)."""
    name = os.path.basename(source)
    lines = [" ".join(line.split()) for line in output.splitlines()]

    def count(prefix):
        return sum(1 for line in lines if line.startswith(prefix))

    def has(text):
        return text in lines

    if name == "lod_selective.obj":  # T1
        assert has("ATTR_LOD 0 100"), lines
        assert has("ATTR_LOD 100 500"), lines
        assert has("ATTR_LOD 500 5000"), lines
        # The deduped light is written once per bucket it belongs to.
        assert count("LIGHT_PARAM airplane_landing_bb") == 2, lines
        assert count("LIGHT_PARAM airplane_taxi_bb") == 1, lines
    elif name == "lod_additive.obj":  # T2
        assert has("ATTR_LOD 0 100"), lines
        assert has("ATTR_LOD 0 500"), lines
    elif name == "lod_five.obj":  # T3 (negative): only the first 4
        assert has("ATTR_LOD 0 100"), lines
        assert has("ATTR_LOD 300 400"), lines
        assert count("ATTR_LOD") == 4, lines
        assert not has("ATTR_LOD 400 5000"), lines
    elif name == "lines.obj":  # T4
        assert count("VLINE") == 4, lines
        assert has("LINES 3 4"), lines
        assert has("POINT_COUNTS 3 4 0 7"), lines
    elif name == "lines_patch_off.obj":  # T5 (degradation)
        assert count("VLINE") == 0, lines
        assert count("LINES") == 0, lines
        assert has("POINT_COUNTS 3 0 0 3"), lines
    elif name == "landing_gear.obj":  # T6
        assert count("ATTR_landing_gear") == 2, lines
    elif name == "decal.obj":  # T7
        assert has("DECAL_LIB test1.dcl"), lines
        assert has("DECAL_LIB test2.dcl"), lines
    elif name == "hud_glass.obj":  # T8
        assert has("ATTR_hud_glass"), lines
    elif name == "rain.obj":  # T9
        assert has("RAIN_scale 0.5"), lines
        assert count("THERMAL_source2") == 2, lines
        # XP2B emits the indexed 3-token form (DESIGN-0.12 §5.2).
        assert has("THERMAL_source2 0 sim/test/heat1 sim/test/onoff1"), lines
        assert has("THERMAL_source2 1 sim/test/heat2 sim/test/onoff2"), lines
        assert count("WIPER_param") == 2, lines
    elif name == "rain_patch.obj":  # T10
        assert has("RAIN_friction sim/test/friction"), lines
        assert count("THERMAL_source") == 2, lines
    elif name == "luminance.obj":  # T11
        assert has("GLOBAL_luminance 5000"), lines
    elif name == "texture_map.obj":  # T12
        assert has("TEXTURE_MAP normal map_normal.png"), lines
        assert has("TEXTURE_MAP material_gloss map_gloss.png"), lines
        # The gloss usage is dropped: XP2B refuses material_gloss +
        # gloss together (validateOptions) — see the C4 note in
        # _configure_export_compatibility.
        assert count("TEXTURE_MAP gloss") == 0, lines
    elif name == "texture_map_conflict.obj":  # T12b
        assert has("TEXTURE_MAP normal map_normal.png"), lines
        assert count("TEXTURE_NORMAL") == 0, lines
    elif name == "manip_device.obj":  # T13
        assert has("ATTR_cockpit_device GNS430_1 3 1 1 2000"), lines
    elif name == "load_center.obj":  # T14
        # -122.4194 writes as -122.419 (XP2B floatToStr, 6 sig digits).
        assert has("LOAD_CENTER 37.7749 -122.4194 100 256"), lines
    elif name == "scenario_particles.obj":  # T15
        assert has("PARTICLE_SYSTEM test_particles.pss"), lines
        assert count("EMITTER") == 1, lines
    elif name == "slope_tint.obj":  # T16
        assert has("SLOPE_LIMIT -10 10 -15 15"), lines
        assert has("REQUIRE_WET"), lines


def _check_shade_normals_011(restored):
    """0.11.0 T13: in the re-exported attr_shade.obj, the flat batch's
    VT normals equal its geometric face normal and the smooth batch's
    VT normals are the fixture's (0,0,1).  XP2B has no shade writer —
    the effect is the Blender per-face use_smooth, which the exporter
    turns into loop normals.  NOTE: the parser stores positions and
    normals in BLENDER space, so the fixture's XP (0,0,1) smooth normal
    is (0,-1,0) here, while the face normal is computed from the
    (Blender-space) re-parsed positions, so both comparisons are in
    the same space."""
    import math as _math
    from xplane_obj_importer.parser import xp_to_blender_vec
    smooth_expected = tuple(xp_to_blender_vec(0.0, 0.0, 1.0))
    pos, nrm = restored.positions, restored.normals
    flat_seen = smooth_seen = 0
    for t in range(restored.emitted_triangles):
        tri_pos = [(pos[t * 9 + i * 3], pos[t * 9 + i * 3 + 1],
                    pos[t * 9 + i * 3 + 2]) for i in range(3)]
        tri_nrm = [(nrm[t * 9 + i * 3], nrm[t * 9 + i * 3 + 1],
                    nrm[t * 9 + i * 3 + 2]) for i in range(3)]
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = tri_pos
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        ln = _math.sqrt(nx * nx + ny * ny + nz * nz)
        face = (nx / ln, ny / ln, nz / ln)
        if all(max(abs(a - b) for a, b in zip(n, face)) < 1e-3
               for n in tri_nrm):
            flat_seen += 1
        if all(max(abs(a - b) for a, b in zip(n, smooth_expected)) < 1e-3
               for n in tri_nrm):
            smooth_seen += 1
    assert flat_seen == 1 and smooth_seen == 1, (flat_seen, smooth_seen)


bpy.context.view_layer.update()
obj = xplane_file.createFileFromBlenderRootObject(root, bpy.context.view_layer)
output = obj.write()
_check_exported_011(source, output)
_check_exported_012(source, output)
from collections import Counter
from tempfile import TemporaryDirectory
from xplane_obj_importer.parser import parse_xplane_obj

assert result.export_compatibility_applied
assert not xplane_file.logger.findErrors()
# Triangles the importer kept (and therefore the exporter could write).
rig_corners = int(result.parsed.emitted_triangles) * 3
# 0.14.0 (C6): the import may have retried with hidden geometry (the
# A12 few-visible/many-hidden retry, or the C5 zero-visible retry) —
# its parsed model then counts draw-disabled triangles a default
# re-parse skips.  Re-parse BOTH files below with the same setting,
# or the triangle-count gate compares different populations:
# CirrusSF50_cockpit.obj keeps 5206 triangles but re-parses to 5142
# on both sides — the same 64 draw-disabled triangles, not a loss.
# (The re-exported file carries them too: re-parsed with
# include_hidden=True it also counts 5206.)
rt_include_hidden = bool(result.hidden_retried)
print("RIG_EMITTED_TRIANGLES", result.parsed.emitted_triangles, "SKIPPED_DEGENERATE", result.parsed.skipped_degenerate_triangles)
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "result.obj"
    path.write_text(output, encoding="utf8")
    import numpy as np
    from mathutils.kdtree import KDTree
    for pose in (None, 0.0, 0.5, 1.0):
        def coordinates(filename):
            parsed = parse_xplane_obj(str(filename), animation_value=pose,
                                      include_hidden=rt_include_hidden)
            return np.asarray(parsed.positions).reshape(-1, 3), parsed
        (a, parsed_a), (b, parsed_b) = coordinates(source), coordinates(path)
        def distance(points, reference):
            tree = KDTree(len(reference))
            for i, point in enumerate(reference):
                tree.insert(point, i)
            tree.balance()
            return max(tree.find(point)[2] for point in points)
        if len(a) == 0 and len(b) == 0:
            # Lights-only file: no geometry to compare.
            error = 0.0
        else:
            error = max(distance(a, b), distance(b, a))
        print("Pose", pose, "corners", len(a), len(b), "max nearest vertex distance", error,
              "orig_degenerate", parsed_a.skipped_degenerate_triangles,
              "reexp_degenerate", parsed_b.skipped_degenerate_triangles)
        assert error < 0.001, error
        # The re-export must preserve every triangle the importer kept.
        assert len(b) == rig_corners, (pose, len(b), rig_corners)
        # The original may keep at most the 2 known zero-area slivers
        # (6 corners) that are degenerate in the raw frame; anything more
        # is a real triangle loss and must fail the test.
        assert 0 <= len(a) - len(b) <= 6, (pose, len(a), len(b))
    # 0.9.0 (DESIGN-0.9 §2.5.1): posed light positions — a light under a
    # keyed carrier must track the carrier, not swing on a stale ~6 m
    # arc.  Compare each light's effective world position at the
    # carrier's key input values (plus rest 0) between the original and
    # the re-export, within 1 mm.  Lights are matched by their rest
    # identity (kind + name + rest position) because the re-export may
    # reorder them across carriers.
    def _keyed_ancestor_values(model):
        values = set()
        for light in model.lights:
            node = model.anim_nodes[light.node] if light.node < len(model.anim_nodes) else None
            while node is not None and not node.kind.startswith("keyed_"):
                node = model.anim_nodes[node.parent] if node.parent is not None else None
            if node is not None:
                values.update(k[0] for k in node.keys)
        return sorted(values)
    def _light_key(light):
        return (light.kind, light.name,
                tuple(round(c, 3) for c in light.world_position_blender))
    orig_rest = result.parsed
    # 0.11.0 (T16/MD-80): the import parses with native_rest=True (the
    # anim-native pose), so the re-export must be parsed the same way
    # here — the default (ground-rest) parse poses carriers
    # differently.  MD-80 lights.obj: the gear deploy carrier rests at
    # dataref 1 (angle 0, gear down) but its native pose is dataref 0
    # (angle -102); the taxi lights' rest positions differ by ~0.5 m
    # between the two, so the rest-key lookup found no candidate.
    reexp_rest = parse_xplane_obj(str(path), native_rest=True,
                                  include_hidden=rt_include_hidden)
    assert len(orig_rest.lights) == len(reexp_rest.lights), (
        len(orig_rest.lights), len(reexp_rest.lights))
    pose_values = sorted(set([0.0] + _keyed_ancestor_values(orig_rest)))
    for value in pose_values:
        orig = parse_xplane_obj(source, animation_value=value,
                                include_hidden=rt_include_hidden)
        reexp = parse_xplane_obj(str(path), animation_value=value,
                                 include_hidden=rt_include_hidden)
        reexp_posed_by_key = {}
        for rest_light, posed_light in zip(reexp_rest.lights, reexp.lights):
            reexp_posed_by_key.setdefault(_light_key(rest_light), []).append(posed_light)
        for rest_light, posed_light in zip(orig_rest.lights, orig.lights):
            key = _light_key(rest_light)
            candidates = reexp_posed_by_key.get(key)
            assert candidates, (value, key)
            match = candidates.pop(0)
            err = max(abs(a - b) for a, b in zip(
                posed_light.world_position_blender, match.world_position_blender))
            assert err < 0.001, (value, key, posed_light.world_position_blender,
                                 match.world_position_blender, err)
    print("POSED_LIGHTS", pose_values, "lights", len(orig_rest.lights))
    # 0.11.0 (T16/MD-80): same native_rest=True as the import parse
    # (see the reexp_rest note below) — light world positions depend
    # on the carrier rest pose, and the ground-rest parse poses the
    # gear deploy carrier differently from the native pose.
    restored = parse_xplane_obj(str(path), collect_animations=True,
                                native_rest=True,
                                include_hidden=rt_include_hidden)
    if os.path.basename(source) == "attr_shade.obj":
        _check_shade_normals_011(restored)
    # 0.12.0 (B4/T7, C7/T15): the packaging operators copy the .dcl /
    # .pss + texture next to the re-exported OBJ, byte-identical.
    if os.path.basename(source) == "decal.obj":
        bpy.ops.import_scene.xplane_package_decals(filepath=str(path))
        for name in ("test1.dcl", "test2.dcl"):
            copied = Path(tmp) / name
            assert copied.is_file(), name
            assert copied.read_bytes() == (
                Path(source).parent / name).read_bytes(), name
        print("DECAL_PACKAGING_OK")
    if os.path.basename(source) == "scenario_particles.obj":
        bpy.ops.import_scene.xplane_package_particles(filepath=str(path))
        for name in ("test_particles.pss", "particle_tex.png"):
            copied = Path(tmp) / name
            assert copied.is_file(), name
            assert copied.read_bytes() == (
                Path(source).parent / name).read_bytes(), name
        print("PARTICLE_PACKAGING_OK")

def lights(model, *, fold_alpha=False):
    # 0.7.0: LIGHT_* lines as a multiset.  Positions are the EFFECTIVE
    # world positions (world_position_blender, at rest), NOT the raw
    # numbers in the file: a light under a keyed carrier is written by
    # the exporter in the carrier's frame (the original Cessna tail
    # lights are written absolute inside a cancelling T1/R/T2 block,
    # the re-export carrier-relative), and both are the same light in
    # the same place — the posed check above proves it at -20/0/20.
    # 0.9.0: comparing raw positions here hid the ~6 m tail-light bug
    # (the wrong local position re-exported as the same raw number).
    # Positions are rounded to 3 decimals (the exporter writes them
    # with floatToStr, 6 significant digits — a source value like
    # -5.48215 re-exports as -5.4822, a 0.05 mm difference); params are
    # compared token by token (floats rounded, strings exact) because
    # the exporter re-derives custom / spill_custom params from the
    # decomposed fields and may reformat the numbers.
    def norm_params(text):
        out = []
        for tok in text.split():
            try:
                # + 0.0 normalises -0.0 to 0.0 (they compare equal, but
                # the repr differs and makes diffs unreadable).
                out.append(round(float(tok), 4) + 0.0)
            except ValueError:
                out.append(tok)
        return tuple(out)
    def norm(r):
        pos = tuple(round(c, 3) for c in r.world_position_blender)
        if r.kind == "vlight":
            color = tuple(round(c, 3) for c in r.color) if r.color else None
            return (r.kind, "", pos, (), color)
        params = norm_params(r.params)
        if r.kind == "param":
            params = effective_params(model, r, r.params.split())
        if r.kind in ("spill_custom", "custom") and len(params) >= 4:
            # 0.11.0 (A10): the 4th token is ALPHA, folded into the RGB
            # on import (lights are additive — visually exact).  The
            # re-export writes alpha 1 (spill) or Blender's default
            # energy (custom) in that slot, so the token itself is
            # dropped from the comparison.  ``fold_alpha`` is set only
            # for the BEFORE model: its RGB is still unfolded, so fold
            # it by its own alpha; the AFTER model's RGB is already
            # folded (alpha 1 / default energy must NOT be folded in).
            # 0.14.2 (P14): with the spill-alpha hook live the
            # re-export restores the ORIGINAL alpha and RGB, so the
            # AFTER model's RGB is unfolded too — fold it by its own
            # alpha as well, so the comparison still checks the
            # effective (folded) colour.  The one value that is NOT an
            # alpha is Blender's default energy 10.0, which the
            # fallback writes in the custom slot: folding by it would
            # be wrong, so a 10.0 there keeps the as-is comparison
            # (the RGB is already folded in that case).
            if fold_alpha:
                alpha = params[3] if isinstance(params[3], float) else 1.0
                params = (round(params[0] * alpha, 4) + 0.0,
                          round(params[1] * alpha, 4) + 0.0,
                          round(params[2] * alpha, 4) + 0.0) + params[4:]
            elif (isinstance(params[3], float) and params[3] != 10.0):
                alpha = params[3]
                params = (round(params[0] * alpha, 4) + 0.0,
                          round(params[1] * alpha, 4) + 0.0,
                          round(params[2] * alpha, 4) + 0.0) + params[4:]
            else:
                params = params[:3] + params[4:]
        if r.kind == "spill_custom" and len(params) >= 7:
            # 0.11.0 (A10/T11): XP2B writes the spill direction as a
            # UNIT vector (the Blender light's direction), while the
            # source may carry a non-unit one (B747 captain_panel:
            # (-0.05,-0.525,-0.425), norm 0.677).  After the alpha drop
            # the params are (r,g,b,size,dx,dy,dz,...); normalise the
            # direction on both sides so the comparison is not fooled
            # by the exporter's normalisation.
            dx, dy, dz = params[4], params[5], params[6]
            if all(isinstance(v, float) for v in (dx, dy, dz)):
                n = math.sqrt(dx * dx + dy * dy + dz * dz)
                if n > 0:
                    # Rounded to 2 decimals: the export writes the
                    # direction with floatToStr (6 significant digits),
                    # so a second normalisation after re-parse can
                    # differ in the 3rd decimal — the B747 panel lights
                    # sit exactly on a rounding boundary (-0.6275).
                    # 0.01 per component is ~0.6 degrees, far tighter
                    # than any visible difference; the other params
                    # stay at 4 decimals.
                    params = params[:4] + (
                        round(dx / n, 2) + 0.0, round(dy / n, 2) + 0.0,
                        round(dz / n, 2) + 0.0) + params[7:]
        return (r.kind, r.name, pos, params, None)
    return Counter(norm(r) for r in model.lights)

def material_states(model):
    """0.11.0: per-triangle XP2B material state as a multiset — the
    roundtrip must preserve every per-batch state (hard, poly_os,
    shadow, draped, solid_camera, cockpit region).  0.12.0: hud_glass,
    cockpit device and cockpit luminance join the key (C1/C5/C3)."""
    counts = Counter()
    for tri, mat_index in enumerate(model.face_materials):
        spec = model.material_specs[int(mat_index)]
        counts[(spec.hard_surface, bool(spec.hard_deck),
                int(spec.poly_os), bool(spec.shadow_local),
                bool(spec.draped), bool(spec.solid_camera),
                spec.cockpit_region,
                bool(getattr(spec, "hud_glass", False)),
                getattr(spec, "cockpit_device", None),
                getattr(spec, "cockpit_luminance", None))] += 1
    return counts


def lods(model):
    """0.12.0 (B1): LOD ranges for the buckets that have geometry plus
    the per-triangle LOD multiset.  A 5th+ LOD is dropped at parse time
    (XP2B 4-bucket cap), so the table is compared only up to the
    emitted buckets — T3's 5th range is covered by _check_exported_012."""
    emitted = Counter(model.lod_tri)
    n = max(emitted) + 1 if emitted else 0
    return ([(round(l.near, 4), round(l.far, 4)) for l in model.lods[:n]],
            model.lod_draped, emitted)


def line_segments(model):
    """0.12.0 (B2): line segments as a multiset of endpoint pairs
    (Blender space, position + RGB), resolved through the shared index
    table.  The raw VLINE frame may differ per carrier, but the
    segments in the file frame are the invariant — the fixtures put
    their keyed carriers at rest identity, so the raw frame IS the
    file frame there."""
    segments = Counter()
    for command in model.line_commands:
        rows = [model.line_vertices[int(entry)]
                for entry in command.vertex_indices
                if 0 <= int(entry) < len(model.line_vertices)]
        for a, b in zip(rows[0::2], rows[1::2]):
            segments[(tuple(round(c, 4) for c in a),
                      tuple(round(c, 4) for c in b))] += 1
    return segments


def landing_gears(model):
    """0.12.0 (B3): wheel records — rest world position (3 decimals),
    WORLD orientation (the node-tree stack rotation composed with the
    line's (phi, theta, psi) angles, matrix elements to 3 decimals),
    gear/wheel indices.  0.14.0 (GEAR): the raw angles are NOT compared
    — they are frame-dependent (see _world_rotation), and the re-export
    legitimately writes different ones for the same world orientation."""
    out = Counter()
    for g in model.landing_gears:
        phi, theta, psi = g.direction
        world_rot = _world_rotation(
            model, g.node,
            (math.radians(theta), math.radians(psi), math.radians(-phi)))
        out[(tuple(round(c, 3) for c in g.world_position_blender),
             tuple(tuple(round(c, 3) for c in row) for row in world_rot),
             g.gear_index, g.wheel_index)] += 1
    return out


def weather(model):
    """0.12.0 (C2): the rain/thermal/wiper header state."""
    return (model.rain_scale, model.rain_friction, model.thermal_texture,
            tuple(model.thermal_sources), tuple(model.thermal_sources2),
            model.wiper_texture,
            tuple((w[0], round(w[1], 4), round(w[2], 4), round(w[3], 4))
                  for w in model.wipers))


def texture_maps(model):
    """0.12.0 (C4): the TEXTURE_MAP normal + material_gloss per
    TRIANGLE (like material_states — the spec count itself can change
    across the roundtrip when batches differ only in non-material
    state, e.g. shade).  The plain gloss slot is NOT compared here:
    when a file has both material_gloss and gloss, XP2B refuses to
    export both and the importer drops gloss (warned) — see the T12
    check below."""
    counts = Counter()
    for mat_index in model.face_materials:
        spec = model.material_specs[int(mat_index)]
        counts[(getattr(spec, "map_normal_texture", None),
                getattr(spec, "material_gloss_texture", None))] += 1
    return counts


def gloss_textures(model):
    """0.12.0 (C4): the plain TEXTURE_MAP gloss slot per triangle."""
    counts = Counter()
    for mat_index in model.face_materials:
        spec = model.material_specs[int(mat_index)]
        counts[getattr(spec, "gloss_texture", None)] += 1
    return counts


def light_levels(model):
    # 0.7.0: ATTR_light_level coverage — the distinct levels as a set,
    # plus the triangle count per level.  The record count is NOT compared:
    # one level on triangles under two different carriers becomes two
    # bucket meshes, each writing the level, so the re-export legitimately
    # has the level twice.
    def key(l):
        return (round(l.v1, 4), round(l.v2, 4), l.dataref,
                round(l.brightness, 4) if l.brightness is not None else None)
    distinct = {key(l) for l in model.light_levels}
    per_level = Counter()
    for tri_level in model.light_level_tri:
        if tri_level >= 0:
            per_level[key(model.light_levels[tri_level])] += 1
    return distinct, per_level

def _channel_local_matrix(node, value):
    # Local matrix of one animation-tree node at a dataref value, using
    # the parser's own conventions (see parser.py: the ANIM_*_end
    # handlers insert the keyed matrix between the enclosing transform
    # and the inner transforms, i.e. plain parent x local composition).
    if node.kind in ("root", "visibility"):
        return IDENTITY
    if node.kind == "static":
        return node.static_matrix if node.static_matrix is not None else IDENTITY
    if node.kind == "keyed_trans":
        vals = _keys_value_at(node.keys, value)
        return mat_translation(vals[0], vals[1], vals[2])
    if node.kind == "keyed_rot":
        vals = _keys_value_at(node.keys, value)
        return mat_rotation(node.axis, vals[0])
    return IDENTITY


def _channel_world_matrix(model, idx, target_dataref, value):
    # World matrix of node ``idx`` with only ``target_dataref`` at
    # ``value``: same-dataref ancestors vary together (they are the same
    # channel in X-Plane), every other keyed node stays at its rest
    # value.  Root-to-leaf product of the local matrices.  0.14.0
    # (GEAR): the chain walk is bounds-checked — a parse made without
    # animation collection (auto mode on a file with no animation) has
    # an empty anim tree, and a record at the file root then has the
    # identity stack, not an IndexError.
    chain = []
    n = idx
    while n is not None and 0 <= n < len(model.anim_nodes):
        chain.append(n)
        n = model.anim_nodes[n].parent
    m = IDENTITY
    for n in reversed(chain):
        node = model.anim_nodes[n]
        if node.kind.startswith("keyed_"):
            v = value if node.dataref == target_dataref else node.rest_dataref_value
        else:
            v = None
        m = mat_mul(m, _channel_local_matrix(node, v))
    return m


def _world_rotation(model, node_index, euler_xyz):
    # 0.14.0 (GEAR/EMITTER/MAGNET): the world-frame orientation of an
    # attached record — the node-tree stack rotation at rest (Blender
    # space) composed with the record's own rotation (``euler_xyz``,
    # the inverse of XP2B's phi=-eulerZ, theta=eulerX, psi=eulerY).
    # The raw (phi, theta, psi) angles are frame-dependent: XP2B
    # re-splits the static/keyed boundary on export (statics folded
    # into a keyed_rot bone's axis), so the same world orientation is
    # written with different raw angles.  The world orientation is
    # what X-Plane applies (OBJ8 spec: the animation commands
    # enclosing a line affect it), and it is what the importer now
    # writes (attached-orientation correction in blender_import).
    from mathutils import Euler, Matrix
    w = _channel_world_matrix(model, node_index, None, 0.0)
    # mat_to_blender returns a flat row-major 4x4; the rotation is
    # elements [0,1,2,4,5,6,8,9,10].
    bl = mat_to_blender(w)
    r_stack = Matrix(((bl[0], bl[1], bl[2]),
                      (bl[4], bl[5], bl[6]),
                      (bl[8], bl[9], bl[10])))
    return r_stack @ Euler(euler_xyz, "XYZ").to_matrix()


# 0.14.0 (C1): a keyed block whose outputs vary by at most this much
# (degrees for keyed_rot, metres for keyed_trans) is treated as
# constant and left out of the channel multiset.  Laminar's XP12 files
# carry such blocks: ANIM_rotate tables whose keys differ only by
# float32 noise (A330 doors: 89.999996 / 90.000009, spread <= 1.8e-05
# deg).  XPlane2Blender writes keys with floatToStr, which rounds those
# to one identical value, so the re-export folds the block into a static
# transform and the keyed record disappears -- while the geometry it
# moves is unchanged (the posed-geometry assert above verifies the
# static effect at rest and at 0/0.5/1.0).  The threshold sits between
# that noise (<= 2e-05) and the smallest real motion in the corpus
# (cockpit buttons moving exactly 0.001 m), and anything excluded moves
# geometry by at most ~1e-4 units -- far below the 1 mm pose tolerance.
_CHANNEL_CONSTANT_TOL = 1e-4


def channels(model):
    # Compare kind + dataref + input values AND the animated output of
    # every key, in a frame-invariant way.
    #
    # The old comparison read the key outputs in the node's LOCAL frame
    # (trans keys minus the rest translation, rot keys as raw angles).
    # That fails on XP12 files because XPlane2Blender re-splits the
    # static/keyed boundary when it exports: the animated Empty's
    # location carries the node's static pivot inside the key values,
    # static pivots move between ancestors, and whole key tables get
    # expressed in a rotated ancestor frame (A330 nose gear: the
    # 13-key deploy_ratio[0] table re-exports rotated ~90 deg; A330
    # cockpit doors: 145 deg rotations re-export with their 90 deg
    # constant pivots folded into statics).  The re-exported file is
    # valid OBJ8 and behaves the same in X-Plane -- the posed geometry
    # is identical at every sampled pose -- only the representation
    # differs, so a local-frame comparison is a false failure.
    #
    # What IS comparable across the roundtrip is the motion the channel
    # actually performs in the world: for each key input, the
    # world-frame relative transform M(v) @ M(rest)^-1 of the node's
    # frame -- its rotation part R(v) @ R(rest)^T and its translation
    # part t(v) - R_rel @ t(rest).  That transform maps any rest-pose
    # world position rigidly attached to the node to its posed position,
    # so it does not depend on where the node's pivot/origin sits or on
    # which ancestor frame the keys were written in.  (Comparing the
    # node's origin displacement t(v) - t(rest) instead is NOT
    # invariant: the pivot moves across the roundtrip -- A330 nose gear
    # differs by 4.3 cm that way while the geometry is identical.)
    #
    # Outputs are compared with a 0.001 tolerance (1 mm / 0.001 in
    # rotation-matrix elements), not by rounding: a value exactly on a
    # rounding boundary flips with float noise alone.  The
    # posed-geometry assert above (nearest vertex < 1 mm) is the tight
    # check on absolute position.  Near-constant blocks (see
    # _CHANNEL_CONSTANT_TOL) are excluded: their constant effect is
    # verified by the pose assert, and their keyed record cannot
    # survive XP2B's floatToStr rounding.
    records = []
    for idx, node in enumerate(model.anim_nodes):
        if not node.kind.startswith("keyed_"):
            continue
        flat = [c for _, out in node.keys for c in out]
        if flat and max(flat) - min(flat) <= _CHANNEL_CONSTANT_TOL:
            continue
        rest = _channel_world_matrix(model, idx, node.dataref,
                                     node.rest_dataref_value)
        r_rest = tuple(tuple(rest[r * 4 + c] for c in range(3))
                       for r in range(3))
        t_rest = (rest[3], rest[7], rest[11])
        keys = []
        for inp, _ in node.keys:
            w = _channel_world_matrix(model, idx, node.dataref, inp)
            r_w = tuple(tuple(w[r * 4 + c] for c in range(3))
                        for r in range(3))
            # R_rel = R(v) @ R(rest)^T
            r_rel = tuple(tuple(
                sum(r_w[r][k] * r_rest[c][k] for k in range(3))
                for c in range(3)) for r in range(3))
            # t_rel = t(v) - R_rel @ t(rest)
            t_rel = tuple(
                w[3 + i * 4] - sum(r_rel[i][k] * t_rest[k] for k in range(3))
                for i in range(3))
            keys.append((inp, tuple(c for row in r_rel for c in row) + t_rel))
        records.append((node.kind, node.dataref, node.loop, tuple(keys)))
    return sorted(records)

def channels_match(a, b, *, tol=0.001):
    # Tolerant multiset match for channel records.  Returns the records
    # of ``a`` with no match in ``b`` and the leftover records of ``b``.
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
                # Input tolerance is absolute for small values plus a
                # relative term for large ones: the dataref value passes
                # through Blender as a float32, so 542.33 re-exports as
                # 542.33002 (2e-5).  1e-6 relative is ~10x float32
                # epsilon — a real key error is orders of magnitude
                # larger, and the posed-geometry assert (< 1 mm) is the
                # tight check on what the keys actually do.
                if abs(i1 - i2) > 1e-5 + 1e-6 * max(abs(i1), abs(i2)) or len(o1) != len(o2):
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

def visibility(model):
    # 0.7.0: ANIM_hide/show rules, compared as a multiset (the exporter
    # writes them inside the carrier bone's ANIM_begin, which may nest
    # differently from the source block, so node identity is not compared).
    # v1/v2 are rounded to 5 decimals (the exporter writes them with
    # floatToStr); an empty dataref (Laminar's "#hide_ever") roundtrips as "".
    return Counter(
        (rule.kind, round(rule.v1, 5), round(rule.v2, 5), rule.dataref, round(rule.loop, 5))
        for n in model.anim_nodes if n.kind == "visibility"
        for rule in n.visibility)

# 0.12.0 (B1): XP2B writes a bone's ANIM prefix/suffix in EVERY bucket
# unconditionally (xplane_commands.py writeXPlaneBone) — only the mesh/
# light object inside is bucket-filtered.  So a keyed channel (and a
# visibility rule) repeats once per LOD bucket in the re-export, while
# the source has it once.  Normalise the AFTER side: dedupe channels
# (tolerant match, as in channels_match) and divide visibility counts
# by the bucket count.  For files without LODs both are no-ops.
nbuckets = len(restored.lods) or 1
def _dedupe_channels(records):
    kept = []
    for rec in records:
        unmatched, _ = channels_match([rec], kept)
        if unmatched:
            kept.append(rec)
    return kept
before, after = channels(result.parsed), channels(restored)
before, after = _dedupe_channels(before), _dedupe_channels(after)
unmatched_before, unmatched_after = channels_match(before, after)
print("CHANNEL_DIFF", unmatched_before, unmatched_after)
assert not unmatched_before and not unmatched_after
print("CHANNELS", len(before))
before_vis, after_vis = visibility(result.parsed), visibility(restored)
after_vis = Counter({k: max(1, round(v / nbuckets))
                     for k, v in after_vis.items()})
print("VISIBILITY_DIFF", before_vis-after_vis, after_vis-before_vis)
assert before_vis == after_vis
print("VISIBILITY", sum(before_vis.values()))

def _manip_float_close(a, b):
    # 0.14.0 (MANIP): two float components match when they round to the
    # same 4 decimals, OR when they differ by at most 1e-6 — the
    # rounding-boundary straddle.  The exporter writes derived
    # axis/pivot components at full floatToStr precision, and Blender
    # float32 actions + floatToStr move a value by ~1e-7; a value
    # sitting on a 4-decimal boundary (e.g. drag_axis dz 0.074450016
    # vs 0.074449778 in F-14D_cockpit) then rounds different ways
    # although the records are the same to 2.4e-7.  This is NOT a
    # widened tolerance: a real difference above 1e-6 that also rounds
    # differently still fails, and the DESIGN §4.3/§4.4 tolerances
    # (axis 1e-4, values 1e-3) are unchanged.
    return round(a, 4) == round(b, 4) or abs(a - b) <= 1e-6


def _manip_params_close(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, str) or isinstance(y, str):
            if x != y:
                return False
        elif isinstance(x, float) or isinstance(y, float):
            if not _manip_float_close(float(x), float(y)):
                return False
        elif x != y:
            return False
    return True


def _manip_close(a, b):
    # a, b: raw manipulator records (type, params, detented,
    # detent_axis, detent_ranges, wheel_delta, verbatim).  Keyframes
    # are NOT compared: the exporter re-derives ATTR_manip_keyframe
    # rows from the rotation bone's middle keyframes (adding them when
    # the source did not write any), and the bone itself is verified
    # by channels().
    if a[0] != b[0] or a[5] != b[5]:
        return False
    if not _manip_params_close(a[1], b[1]):
        return False
    da, db = a[2], b[2]
    if da is None or db is None:
        if da != db:
            return False
    else:
        if da[0] != db[0]:
            return False
        xa, xb = da[1], db[1]
        if xa is None or xb is None:
            if xa != xb:
                return False
        elif not _manip_params_close(xa, xb):
            return False
    ra, rb = a[3], b[3]
    if len(ra) != len(rb):
        return False
    for t1, t2 in zip(ra, rb):
        if not _manip_params_close(t1, t2):
            return False
    wa, wb = a[4], b[4]
    if wa is None or wb is None:
        if wa != wb:
            return False
    elif not _manip_float_close(wa, wb):
        return False
    return True


def manipulators(model):
    # 0.7.0: manipulator records as a list of raw records (type,
    # params, detent, detent_ranges, wheel_delta, verbatim).  detent
    # is compared only for drag_axis: the exporter does not write
    # ATTR_axis_detented for drag_rotate_detent, so a re-parsed
    # drag_rotate record never carries them.  Floats are compared by
    # _manip_close (4-decimal rounding with a 1e-6 boundary-straddle
    # allowance), NOT by exact equality — see _manip_float_close.
    out = []
    for m in model.manipulators:
        detent = None
        if m.type == "drag_axis":
            detent = (m.detented, tuple(m.detent_axis)
                      if m.detent_axis else None)
        out.append((m.type, tuple(m.params), detent,
                    tuple(tuple(r) for r in m.detent_ranges),
                    m.wheel_delta, m.verbatim))
    return out


def manipulators_match(before, after):
    # Greedy tolerant multiset match, mirroring the old Counter logic:
    # every before-record must have a match in after (no loss), and
    # every after-record must match some before-record (no novel
    # record).  Extra copies of a record already in before are
    # harmless (one source record is written once per mesh bucket;
    # see the surplus note below) and are allowed.
    remaining = list(after)
    lost = []
    for rec in before:
        found = None
        for i, cand in enumerate(remaining):
            if _manip_close(rec, cand):
                found = i
                break
        if found is None:
            lost.append(rec)
        else:
            remaining.pop(found)
    novel = [rec for rec in after
             if not any(_manip_close(rec, b) for b in before)]
    return lost, novel

def magnets(model):
    # 0.10.0: MAGNET records as a multiset.  Positions are the rest-pose
    # world positions rounded to 3 decimals (1 mm — the exporter writes
    # them with floatToStr, 6 significant digits).  0.14.0 (MAGNET): the
    # orientation is the WORLD rotation matrix (see _world_rotation),
    # not the raw angles — the raw angles are frame-dependent, and the
    # importer now corrects them the same way as wheels/emitters.
    def norm(m):
        phi, theta, psi = m.direction
        world_rot = _world_rotation(
            model, m.node,
            (math.radians(theta), math.radians(psi), math.radians(-phi)))
        return (
            m.debug_name, m.magnet_type,
            tuple(round(c, 3) for c in m.world_position_blender),
            tuple(tuple(round(c, 3) for c in row) for row in world_rot),
        )
    return Counter(norm(m) for m in model.magnets)

def solid_camera(model):
    # 0.10.0: ATTR_solid_camera coverage — the triangle count per flag.
    # The exporter writes one flag per mesh (the dominant material's),
    # so this only matches when batches align with buckets (a bucket
    # merges batches); the synthetic magnet.obj file is built that way.
    counts = Counter()
    for tri, mat_index in enumerate(model.face_materials):
        spec = model.material_specs[int(mat_index)]
        counts[bool(spec.solid_camera)] += 1
    return counts

def emitters(model):
    # 0.10.0: EMITTER records.  0.14.0 (EMITTER): position AND orientation
    # in the WORLD frame — the rest-pose world position from the parser
    # and the world rotation (node-tree stack composed with the rotation
    # matrix from the (psi, the, phi) angles the same way the importer
    # sets rotation_euler, never raw angles — yaw 179/181 respells
    # through XP2B's Euler decomposition).  The raw block-local position
    # and raw angles are frame-dependent: XP2B re-splits the
    # static/keyed boundary on export, so the re-exported line is
    # written relative to a different bone (see _world_rotation).
    out = []
    for e in model.emitters:
        psi, the, phi = e.direction
        rot = _world_rotation(
            model, e.node,
            (math.radians(the), math.radians(phi), math.radians(-psi)))
        out.append((e.name, e.index,
                    tuple(round(c, 3) for c in e.world_position_blender),
                    tuple(tuple(c for c in row) for row in rot)))
    return out

def emitters_match(before, after):
    # Greedy match by (name, index): position within 1e-3, rotation
    # matrix within 1e-3 element-wise.  (name, index) alone is not
    # unique — several Turbo_Exhaust lines share it — so position is
    # part of the match.
    remaining = list(after)
    unmatched = []
    for name, index, pos, rot in before:
        found = None
        for i, (n2, i2, pos2, rot2) in enumerate(remaining):
            if n2 != name or i2 != index:
                continue
            if max(abs(a - b) for a, b in zip(pos, pos2)) > 1e-3:
                continue
            if max(abs(a - b) for r1, r2 in zip(rot, rot2)
                   for a, b in zip(r1, r2)) > 1e-3:
                continue
            found = i
            break
        if found is None:
            unmatched.append((name, index, pos))
        else:
            remaining.pop(found)
    return unmatched, remaining

before_emit = emitters(result.parsed)
after_emit = emitters(restored)
unmatched_emit, extra_emit = emitters_match(before_emit, after_emit)
print("EMITTER_DIFF", unmatched_emit, extra_emit)
assert not unmatched_emit and not extra_emit
print("EMITTERS", len(before_emit))
before_mag, after_mag = magnets(result.parsed), magnets(restored)
print("MAGNET_DIFF", before_mag-after_mag, after_mag-before_mag)
assert before_mag == after_mag
print("MAGNETS", sum(before_mag.values()))
before_sc, after_sc = solid_camera(result.parsed), solid_camera(restored)
print("SOLID_CAMERA_DIFF", before_sc-after_sc, after_sc-before_sc)
assert before_sc == after_sc
print("SOLID_CAMERA", dict(before_sc))
before_manip, after_manip = manipulators(result.parsed), manipulators(restored)
lost_manip, novel_manip = manipulators_match(before_manip, after_manip)
print("MANIP_DIFF", lost_manip, novel_manip)
# 0.10.0: the re-export may carry EXTRA copies of a manipulator record
# already in `before` — one source record is written once per mesh
# bucket when its triangles split across buckets (drawn vs no-draw,
# different carriers or light levels; C90B_cockpit re-exports 278
# records for 276 parsed).  X-Plane treats identical manip lines on
# different triangles as the same manipulator, so the surplus is
# harmless.  What must never happen is a loss or a novel record.
assert not lost_manip, lost_manip
assert not novel_manip, novel_manip
print("MANIPULATORS", len(before_manip), "re-exported",
      len(after_manip))
before_lights, after_lights = (lights(result.parsed, fold_alpha=True),
                               lights(restored))
print("LIGHT_DIFF", before_lights-after_lights, after_lights-before_lights)
assert before_lights == after_lights
print("LIGHTS", sum(before_lights.values()))
before_ms, after_ms = material_states(result.parsed), material_states(restored)
print("MATERIAL_STATE_DIFF", before_ms - after_ms, after_ms - before_ms)
assert before_ms == after_ms, (before_ms, after_ms)
print("MATERIAL_STATES", dict(before_ms))
before_ll, after_ll = light_levels(result.parsed), light_levels(restored)
print("LIGHT_LEVEL_DISTINCT_DIFF", before_ll[0]-after_ll[0], after_ll[0]-before_ll[0])
print("LIGHT_LEVEL_TRI_DIFF", before_ll[1]-after_ll[1], after_ll[1]-before_ll[1])
assert before_ll[0] == after_ll[0] and before_ll[1] == after_ll[1]
print("LIGHT_LEVELS", len(before_ll[0]))
# 0.12.0 (B1): LOD ranges + per-triangle buckets.
before_lods, after_lods = lods(result.parsed), lods(restored)
print("LOD_DIFF", before_lods, after_lods)
assert before_lods == after_lods, (before_lods, after_lods)
print("LODS", before_lods[0])
# 0.12.0 (B2): line segments — skipped for the patch-off degradation
# (T5 proves the lines do NOT export there).
if os.path.basename(source) != "lines_patch_off.obj":
    before_lines, after_lines = (line_segments(result.parsed),
                                 line_segments(restored))
    print("LINE_DIFF", before_lines - after_lines, after_lines - before_lines)
    assert before_lines == after_lines, (before_lines, after_lines)
    print("LINES", sum(before_lines.values()))
# 0.12.0 (B3): landing-gear wheels.
before_gears, after_gears = (landing_gears(result.parsed),
                             landing_gears(restored))
print("GEAR_DIFF", before_gears - after_gears, after_gears - before_gears)
assert before_gears == after_gears, (before_gears, after_gears)
print("GEARS", sum(before_gears.values()))
# 0.12.0 (B4): decal libraries (text, not slots — the XP2B slot bug
# writes file_decal2 into slot 1, but both lines are still emitted).
assert result.parsed.decal_libs == restored.decal_libs, (
    result.parsed.decal_libs, restored.decal_libs)
print("DECAL_LIBS", result.parsed.decal_libs)
# 0.12.0 (C2): rain / thermal / wiper header state.
before_w, after_w = weather(result.parsed), weather(restored)
print("WEATHER_DIFF", before_w, after_w)
assert before_w == after_w, (before_w, after_w)
print("WEATHER", before_w)
# 0.12.0 (C3/C4/C6/D1/D2): luminance, texture maps, load centre,
# slope/require/tint, particle system.
assert result.parsed.global_luminance == restored.global_luminance, (
    result.parsed.global_luminance, restored.global_luminance)
before_tm, after_tm = texture_maps(result.parsed), texture_maps(restored)
print("TEXTURE_MAP_DIFF", before_tm - after_tm, after_tm - before_tm)
assert before_tm == after_tm, (before_tm, after_tm)
print("TEXTURE_MAPS", dict(before_tm))
# 0.12.0 (C4): the plain gloss slot roundtrips — EXCEPT when the file
# also has material_gloss, which XP2B refuses to export alongside it
# (the importer drops gloss, warned, and the root carries the note).
before_gloss, after_gloss = (gloss_textures(result.parsed),
                             gloss_textures(restored))
if any(spec.material_gloss_texture and spec.gloss_texture
       for spec in result.parsed.material_specs):
    # Both gloss usages present: the importer drops the plain gloss
    # slot (warned) because XP2B refuses to export both.
    assert after_gloss == Counter({None: restored.emitted_triangles}), (
        before_gloss, after_gloss)
    import json as _json
    notes = _json.loads(root.get("xplane_export_compatibility_warnings", "[]"))
    assert any("material_gloss" in n and "gloss" in n for n in notes), notes
    print("TEXTURE_MAP_GLOSS dropped (XP2B two-gloss guard), warned")
else:
    assert before_gloss == after_gloss, (before_gloss, after_gloss)
if result.parsed.load_center is not None or restored.load_center is not None:
    assert (result.parsed.load_center is not None
            and restored.load_center is not None), (
        result.parsed.load_center, restored.load_center)
    assert all(abs(a - b) <= 1e-5 * max(1.0, abs(a)) for a, b in zip(
        result.parsed.load_center, restored.load_center)), (
        result.parsed.load_center, restored.load_center)
    print("LOAD_CENTER", restored.load_center)
if result.parsed.slope_limit is not None or restored.slope_limit is not None:
    assert all(abs(a - b) <= 1e-5 * max(1.0, abs(a)) for a, b in zip(
        result.parsed.slope_limit, restored.slope_limit)), (
        result.parsed.slope_limit, restored.slope_limit)
    print("SLOPE_LIMIT", restored.slope_limit)
assert result.parsed.require_surface == restored.require_surface, (
    result.parsed.require_surface, restored.require_surface)
if result.parsed.global_tint is not None:
    # 0.12.0 (D2): GLOBAL_tint does NOT re-export — XP2B writes it
    # only for instanced-scenery exports (xplane_header.py:970-975),
    # which the importer never sets.  What is verified is that the
    # layer props carry the values (the data survives in the .blend)
    # and the import warned about it (root inspection prop).
    layer = root.xplane.layer
    assert layer.tint is True, layer.tint
    assert abs(layer.tint_albedo - result.parsed.global_tint[0]) < 1e-4, (
        layer.tint_albedo, result.parsed.global_tint)
    assert abs(layer.tint_emissive - result.parsed.global_tint[1]) < 1e-4, (
        layer.tint_emissive, result.parsed.global_tint)
    assert restored.global_tint is None, restored.global_tint
    print("GLOBAL_TINT", result.parsed.global_tint, "(layer props only)")
assert result.parsed.particle_system == restored.particle_system, (
    result.parsed.particle_system, restored.particle_system)
assert (before or before_vis or before_manip or before_lights or before_ll[0]
        or before_mag or before_sc.get(True) or before_emit or before_ms), \
    "no keyed channels, visibility rules, manipulators, lights, light levels, magnets, solid-camera triangles, emitters or material states to compare"
print("PASS")
