"""Import real X-Plane 11 aircraft objects through the addon operator.

Run with:
  blender --background --factory-startup --python tests/real_models_blender.py

Set XP_AIRCRAFT_ROOT to override the default X-Plane 11 Aircraft/Laminar
Research folder.  This is an integration/smoke test, not a bit-exact oracle:
it verifies that real files import without errors, produce geometry with
custom normals and UVs, resolve the textures they reference, and finish in a
reasonable time.
"""

import json
import os
import sys
import time

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import xplane_obj_importer as addon

addon.register()

XP_ROOT = os.environ.get(
    "XP_AIRCRAFT_ROOT",
    r"D:\SteamLibrary\steamapps\common\X-Plane 11\Aircraft\Laminar Research",
)
# Parent "Aircraft" folder, which also holds third-party aircraft such as AirfoilLabs.
AIRCRAFT_ROOT = os.path.dirname(XP_ROOT)

CASES = [
    ("Cessna 172SP fuselage (PNG->DDS + LIT + NRM)", r"Cessna 172SP\objects\fuselage.obj",
     {"expect_missing": [], "min_polys": 11000}),
    ("Cessna 172SP cockpit panel", r"Cessna 172SP\objects\cockpit_panel.obj",
     {"expect_missing": [], "min_polys": 8000}),
    ("Baron B58 Garmin 530 avionics", r"Baron B58\objects\Garmin_530.obj",
     {"expect_missing": [], "min_polys": 2000}),
    ("Baron B58 cockpit (ATTR_draw_disable)", r"Baron B58\Baron_58_cockpit.obj",
     {"expect_missing": [], "min_polys": 10000}),
    ("Boeing 737-800 cockpit (ATTR_cockpit)", r"Boeing B737-800\b738_cockpit.obj",
     {"expect_missing": [], "min_polys": 500}),
    ("F-4 wings (LOD + static/keyed ANIM)", r"McDonnell Douglas F-4\objects\F4_exterior\F4D_Wings.obj",
     {"expect_missing": [], "min_polys": 4900}),
    # The whole ASK 21 cockpit mesh lives under ATTR_draw_disable, so the default
    # import correctly refuses it; include_hidden=True is needed for this file.
    ("ASK 21 cockpit (100% draw-disabled, imported with include_hidden)", r"ASK 21\ASK21_cockpit.obj",
     {"expect_missing": [], "min_polys": 4000, "extra": {"include_hidden": True}}),
    ("Boeing 737-800 cabin seats (largest file)", r"Boeing B737-800\objects\cabin\737_cabin_seats.obj",
     {"expect_missing": None, "min_polys": 100000}),
    ("Gulfstream 650 wings (keyed spoilers, flaps, ailerons, wing flex)", r"AKD\GLF650_1.07 XP11\objects\wings.obj",
     {"expect_missing": None, "min_polys": 27000, "root": "aircraft"}),
    ("Embraer E195 wings (keyed control surfaces)", r"Mods\Embraer E-Jets Family\objects\WINGS_E195.obj",
     {"expect_missing": None, "min_polys": 200000, "root": "aircraft"}),
    ("FlightFactor 777 v2 wings (keyed slats/flaps at plugin datarefs)", r"Mods\FlightFactor 777 v2\objects\777\wings.obj",
     {"expect_missing": None, "min_polys": 110000, "root": "aircraft"}),
    # AirfoilLabs King Air 350: regression for keyframed ANIM_trans/ANIM_rotate
    # (constant keys folded as static transforms, varying keys left at rest).
    ("King Air 350 wings (keyed aileron/flap trim blocks)", r"Airfoillabs\King Air 350\objects\h_wings.obj",
     {"expect_missing": None, "min_polys": 18000, "root": "aircraft"}),
    ("King Air 350 fuselage (keyed doors + livery)", r"Airfoillabs\King Air 350\objects\h_fuse_1.obj",
     {"expect_missing": None, "min_polys": 17000, "root": "aircraft"}),
]


def resolve_path(rel, extra=None):
    base = AIRCRAFT_ROOT if (extra or {}).get("root") == "aircraft" else XP_ROOT
    return os.path.join(base, rel)


def clear_scene_data():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.actions):
        for item in list(coll):
            if item.users == 0:
                coll.remove(item)


def import_and_measure(rel, extra=None, root=None):
    path = resolve_path(rel, {"root": root})
    clear_scene_data()
    t0 = time.time()
    kwargs = dict(extra or {})
    kwargs.pop("root", None)
    res = bpy.ops.import_scene.xplane_obj(filepath=path, **kwargs)
    elapsed = time.time() - t0
    assert res == {"FINISHED"}, res
    obj = bpy.context.view_layer.objects.active
    me = obj.data
    assert len(me.polygons) > 0
    assert len(me.vertices) < len(me.loops), "mesh does not look welded"
    assert len(me.uv_layers) == 1
    assert me.has_custom_normals
    assert tuple(obj.location) == (0.0, 0.0, 0.0)
    uv = me.uv_layers.active.data
    nonzero_uv = sum(1 for d in uv if abs(d.uv[0]) > 1e-6 or abs(d.uv[1]) > 1e-6)
    xs = [v.co.x for v in me.vertices]
    ys = [v.co.y for v in me.vertices]
    zs = [v.co.z for v in me.vertices]
    mats_info = []
    missing = []
    failed = []
    for mat in me.materials:
        nodes = mat.node_tree.nodes
        imgs = [n.image for n in nodes if n.bl_idname == "ShaderNodeTexImage" and n.image is not None]
        for tex_name in (mat.get("xplane_base_texture", ""), mat.get("xplane_lit_texture", ""), mat.get("xplane_normal_texture", "")):
            if tex_name and not any(n.image and os.path.splitext(os.path.basename(tex_name.lower()))[0] in n.image.name.lower() for n in nodes if n.bl_idname == "ShaderNodeTexImage"):
                # May be legitimately absent for lit_only or dynamic panels.
                if not mat.get("xplane_dynamic_panel") and mat.get("xplane_cockpit_mode") != "lit_only":
                    missing.append(tex_name)
        mats_info.append({
            "name": mat.name,
            "images": [(i.name, tuple(i.size)) for i in imgs],
            "blend": mat.get("xplane_blend_mode"),
            "cockpit": mat.get("xplane_cockpit_mode"),
            "cull": mat.use_backface_culling,
        })
    return {
        "path": rel,
        "seconds": round(elapsed, 2),
        "vertices": len(me.vertices),
        "polygons": len(me.polygons),
        "loops": len(me.loops),
        "uv_nonzero_pct": round(100.0 * nonzero_uv / len(uv), 1),
        "bounds_min": (round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)),
        "bounds_max": (round(max(xs), 3), round(max(ys), 3), round(max(zs), 3)),
        "dimensions": tuple(round(v, 3) for v in obj.dimensions),
        "materials": mats_info,
        "missing_in_materials": missing,
        "xplane_triangle_count": obj.get("xplane_triangle_count"),
        "xplane_pose": obj.get("xplane_pose"),
        "keyframe_blocks": obj.get("xplane_keyframe_blocks"),
        "evaluated_keyframe_blocks": obj.get("xplane_evaluated_keyframe_blocks"),
        "ground_keyframe_blocks": obj.get("xplane_ground_keyframe_blocks"),
    }


def import_rig_and_measure(rel, root=None, frames=(0, 1, 100)):
    """Import with the beta animation rig and measure the keyed hierarchy."""
    path = resolve_path(rel, {"root": root})
    clear_scene_data()
    t0 = time.time()
    res = bpy.ops.import_scene.xplane_obj(filepath=path, import_animations=True)
    elapsed = time.time() - t0
    assert res == {"FINISHED"}, res
    obj = bpy.context.view_layer.objects.active
    assert obj is not None and obj.type == "MESH"
    assert obj.get("xplane_animation_import") == "beta"
    scene = bpy.context.scene
    meshes = [o for o in scene.objects if o.type == "MESH"]
    animated = [o for o in scene.objects if o.type == "EMPTY" and o.get("xplane_animated")]
    assert meshes, "rig import produced no mesh objects"
    assert animated, "rig import produced no animated nodes"
    polygons = sum(len(o.data.polygons) for o in meshes)
    n_mats = len(meshes[0].data.materials)
    assert n_mats >= 1
    for mesh_obj in meshes:
        assert len(mesh_obj.data.materials) == n_mats, mesh_obj.name
        assert mesh_obj.data.uv_layers and mesh_obj.data.has_custom_normals
        if int(mesh_obj.get("xplane_anim_node", 0)) != 0:
            assert mesh_obj.parent is not None and mesh_obj.parent.type == "EMPTY", mesh_obj.name
    action_names = set()
    curve_count = 0
    for empty in animated:
        ad = empty.animation_data
        assert ad is not None and ad.action is not None, empty.name
        action_names.add(ad.action.name)
        assert len(ad.action.fcurves) >= 1
        for fc in ad.action.fcurves:
            kp = fc.keyframe_points
            assert len(kp) >= 3, (empty.name, fc.data_path)
            assert abs(kp[0].co[0]) < 1e-6, (empty.name, kp[0].co[0])
            assert abs(kp[1].co[0] - 1.0) < 1e-4, (empty.name, kp[1].co[0])
            assert abs(kp[-1].co[0] - 100.0) < 1e-4, (empty.name, kp[-1].co[0])
            assert all(p.interpolation == "LINEAR" for p in kp), empty.name
            curve_count += 1
    assert scene.frame_start == 0 and scene.frame_end >= 100, (scene.frame_start, scene.frame_end)
    assert int(obj.get("xplane_animated_nodes", 0)) == len(animated)
    assert int(obj.get("xplane_animation_actions", 0)) == len(action_names)
    assert int(obj.get("xplane_animation_meshes", 0)) == len(meshes)
    bounds = {}
    for frame in frames:
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        lo = np.array([1e18, 1e18, 1e18])
        hi = -lo
        for mesh_obj in meshes:
            ev = mesh_obj.evaluated_get(dg)
            mw = np.array(ev.matrix_world, dtype=np.float64)
            me = ev.data
            co = np.empty(len(me.vertices) * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3).astype(np.float64)
            world = co @ mw[:3, :3].T + mw[:3, 3]
            lo = np.minimum(lo, world.min(axis=0))
            hi = np.maximum(hi, world.max(axis=0))
        bounds[frame] = (
            tuple(round(float(v), 4) for v in lo),
            tuple(round(float(v), 4) for v in hi),
        )
    return {
        "path": rel,
        "seconds": round(elapsed, 2),
        "polygons": polygons,
        "meshes": len(meshes),
        "animated": len(animated),
        "actions": len(action_names),
        "fcurves": curve_count,
        "bounds": bounds,
        "active": obj.name,
        "materials": n_mats,
    }


def bounds_close(a_min, a_max, b_min, b_max, tol=0.005):
    return all(abs(a - b) <= tol for a, b in zip(tuple(a_min) + tuple(a_max), tuple(b_min) + tuple(b_max)))


report = []
failures = []
for label, rel, expect in CASES:
    if not os.path.exists(resolve_path(rel, expect)):
        failures.append((label, "file not found: " + resolve_path(rel, expect)))
        print("SKIP (not found)", rel)
        continue
    try:
        info = import_and_measure(rel, expect.get("extra"), expect.get("root"))
        info["label"] = label
        if info["polygons"] < expect["min_polys"]:
            failures.append((label, f"only {info['polygons']} polygons"))
        if expect.get("expect_missing") is not None and info["missing_in_materials"]:
            failures.append((label, "textures not applied: " + ", ".join(info["missing_in_materials"])))
        report.append(info)
        print("OK", label, "->", info["polygons"], "tris in", info["seconds"], "s;",
              "materials:", [(m["name"], [i[0] for i in m["images"]]) for m in info["materials"]])
    except Exception as exc:  # noqa: BLE001
        failures.append((label, f"{type(exc).__name__}: {exc}"))
        print("FAIL", label, "->", exc)

# Also exercise the options on a real file with LOD and animation.
try:
    f4 = r"McDonnell Douglas F-4\objects\F4_exterior\F4D_Wings.obj"
    base = import_and_measure(f4)
    no_pose = import_and_measure(f4, {"apply_animation_pose": False})
    assert no_pose["bounds_min"] != base["bounds_min"], "pose option had no effect on F-4 wings"
    print("OK pose option changes real F-4 geometry bounds:", base["bounds_min"], "->", no_pose["bounds_min"])
    baron = r"Baron B58\Baron_58_cockpit.obj"
    hidden = import_and_measure(baron)
    included = import_and_measure(baron, {"include_hidden": True})
    assert included["polygons"] > hidden["polygons"], "include_hidden had no effect on Baron cockpit"
    print("OK include_hidden adds real geometry:", hidden["polygons"], "->", included["polygons"], "polygons")
    # King Air keyed blocks: default = parked rest pose (every keyed block
    # evaluated at dataref 0, gear datarefs posed on the ground);
    # evaluate_keyframes poses every block at the chosen dataref value.
    wings = r"Airfoillabs\King Air 350\objects\h_wings.obj"
    rest = import_and_measure(wings, root="aircraft")
    # Keyed fuel-cap translations (~9.8 m) must not leave the four caps
    # floating outside the wing span.
    assert rest["bounds_min"][0] >= -9.0, rest["bounds_min"]
    assert rest["bounds_max"][0] <= 9.0, rest["bounds_max"]
    assert rest["xplane_pose"] == "rest"
    posed = import_and_measure(wings, {"evaluate_keyframes": True, "animation_value": 1.0}, root="aircraft")
    assert rest["polygons"] == posed["polygons"], "keyframe evaluation changed triangles"
    assert rest["bounds_max"] != posed["bounds_max"], "evaluate_keyframes had no effect on King Air wings"
    assert rest["xplane_pose"] == "rest" and posed["xplane_pose"] == "dataref=1"
    print("OK evaluate_keyframes poses King Air wings:", rest["bounds_max"], "->", posed["bounds_max"])
    # Gulfstream 650 wings: spoilers/flaps/ailerons keep their mounting bias
    # keys (-26 deg etc.) at dataref 0; if those blocks are skipped the
    # surfaces twist into loose strips far from the wing bounds.
    glf_wings = r"AKD\GLF650_1.07 XP11\objects\wings.obj"
    glf = import_and_measure(glf_wings, root="aircraft")
    glf_at0 = import_and_measure(glf_wings, {"evaluate_keyframes": True, "animation_value": 0.0}, root="aircraft")
    assert glf["evaluated_keyframe_blocks"] == glf["keyframe_blocks"], glf["keyframe_blocks"]
    assert glf["evaluated_keyframe_blocks"] >= 40, glf["evaluated_keyframe_blocks"]
    # Gear is posed down by default (z lower than the dataref-0 gear-up
    # evaluation); wing span (x) must match the plain dataref-0 evaluation.
    assert glf["bounds_min"][2] <= -2.0, glf["bounds_min"]
    assert glf["bounds_max"][2] <= glf_at0["bounds_max"][2], (glf["bounds_max"], glf_at0["bounds_max"])
    for axis in (0, 1):
        assert abs(glf["bounds_min"][axis] - glf_at0["bounds_min"][axis]) < 0.06, (glf["bounds_min"], glf_at0["bounds_min"])
        assert abs(glf["bounds_max"][axis] - glf_at0["bounds_max"][axis]) < 0.06, (glf["bounds_max"], glf_at0["bounds_max"])
    print("OK Gulfstream 650 wings posed at rest:", glf["evaluated_keyframe_blocks"], "of",
          glf["keyframe_blocks"], "blocks; bounds", glf["bounds_min"], glf["bounds_max"])
    # FlightFactor 777 wings: slats have keyed -156/-90 deg retraction keys and
    # placement-carrying keyed translations at plugin dataref 0.
    ff_wings = r"Mods\FlightFactor 777 v2\objects\777\wings.obj"
    ff = import_and_measure(ff_wings, root="aircraft")
    assert ff["evaluated_keyframe_blocks"] == ff["keyframe_blocks"], ff["keyframe_blocks"]
    assert ff["bounds_max"][2] <= 2.0, ff["bounds_max"]
    print("OK FlightFactor 777 wings posed at rest:", ff["evaluated_keyframe_blocks"], "of",
          ff["keyframe_blocks"], "blocks; bounds", ff["bounds_min"], ff["bounds_max"])

    # Beta animation rig on real keyed models: the rig rest pose (frame 0)
    # must reproduce the static rest-pose bounds, Actions must exist for every
    # animated node, and scrubbing frames 1-100 must move the surfaces.
    rig_checks = []

    def check_rig(label, rel, ref, min_animated, frame1_moves):
        rig = import_rig_and_measure(rel, root="aircraft")
        rig["label"] = label
        rig["static_polygons"] = ref["polygons"]
        rig_checks.append(rig)
        assert rig["animated"] >= min_animated, (label, rig["animated"])
        assert rig["actions"] == rig["animated"], (label, rig["actions"], rig["animated"])
        assert abs(rig["polygons"] - ref["polygons"]) <= max(4, int(ref["polygons"] * 0.001)), (
            label, rig["polygons"], ref["polygons"]
        )
        assert bounds_close(rig["bounds"][0][0], rig["bounds"][0][1], ref["bounds_min"], ref["bounds_max"]), (
            label, rig["bounds"][0], ref["bounds_min"], ref["bounds_max"]
        )
        assert rig["bounds"][100] != rig["bounds"][0], (label, "frame 100 did not move", rig["bounds"])
        if frame1_moves:
            assert rig["bounds"][1] != rig["bounds"][0], (label, "frame 1 did not move", rig["bounds"])
        print("OK rig", label, "->", rig["animated"], "animated nodes /", rig["actions"], "Actions,",
              rig["meshes"], "meshes,", rig["polygons"], "polys,", rig["seconds"], "s; rest bounds match;",
              "frame 100 bounds", rig["bounds"][100])
        return rig

    e195_wings = r"Mods\Embraer E-Jets Family\objects\WINGS_E195.obj"
    e195 = import_and_measure(e195_wings, root="aircraft")
    check_rig("Gulfstream 650 wings", glf_wings, glf, 30, True)
    check_rig("FlightFactor 777 wings", ff_wings, ff, 300, True)
    check_rig("Embraer E195 wings", e195_wings, e195, 100, True)
    fuse = import_and_measure(r"Airfoillabs\King Air 350\objects\h_fuse_1.obj", root="aircraft")
    check_rig("King Air 350 fuselage", r"Airfoillabs\King Air 350\objects\h_fuse_1.obj", fuse, 20, False)

    # King Air parked pose: gear doors open (fuselage + engines) and landing
    # gear extended below the fuselage with the oleo compressed.
    assert fuse["ground_keyframe_blocks"] >= 10, fuse["ground_keyframe_blocks"]
    gear = import_and_measure(r"Airfoillabs\King Air 350\objects\h_LG.obj", root="aircraft")
    assert gear["ground_keyframe_blocks"] >= 30, gear["ground_keyframe_blocks"]
    assert gear["bounds_min"][2] <= -1.9, gear["bounds_min"]
    assert fuse["bounds_min"][2] >= -1.5, fuse["bounds_min"]
    print("OK King Air parked ground pose: fuse doors", fuse["ground_keyframe_blocks"],
          "blocks, gear", gear["ground_keyframe_blocks"], "blocks, gear min z", gear["bounds_min"][2])
    eng = import_and_measure(r"Airfoillabs\King Air 350\objects\h_eng.obj", root="aircraft")
    assert eng["ground_keyframe_blocks"] >= 30, eng["ground_keyframe_blocks"]
    print("OK King Air engine nacelle gear doors:", eng["ground_keyframe_blocks"], "blocks posed")
    # A file whose main LOD is entirely draw-disabled must fail cleanly by default.
    ask = os.path.join(XP_ROOT, r"ASK 21\ASK21_cockpit.obj")
    try:
        bpy.ops.import_scene.xplane_obj(filepath=ask)
    except RuntimeError as exc:
        assert "ATTR_draw_disable" in str(exc) and "Include hidden geometry" in str(exc), str(exc)
        print("OK all-hidden file refused with actionable message")
    else:
        raise AssertionError("ASK21_cockpit.obj imported without include_hidden")
except Exception as exc:  # noqa: BLE001
    failures.append(("options on real files", f"{type(exc).__name__}: {exc}"))
    print("FAIL options on real files ->", exc)

addon.unregister()

out_path = os.path.join(ROOT, "sample_output", "real_models_report.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w", encoding="utf-8") as handle:
    json.dump({"xplane_root": XP_ROOT, "models": report, "rig_checks": rig_checks,
               "failures": failures}, handle, indent=2, ensure_ascii=False)

print("\n==== Real-model import: %d ok, %d failed -> %s ====" % (len(report), len(failures), out_path))
for label, msg in failures:
    print("  FAILED:", label, msg)
sys.exit(1 if failures else 0)
