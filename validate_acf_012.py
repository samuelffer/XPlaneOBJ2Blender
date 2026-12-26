"""ACF validation for 0.11.0: import the 7 Laminar aircraft via the .acf
operator and report slots / unique / imported / failed / missing /
triangles / time, plus the 0.11.0 accounting — manipulators applied,
hidden click-spots, parser warnings, magnets, emitters — and per-file
root shifts (DESIGN-0.9 §2.2 reverted: the root stays at the OBJ datum,
so shifted_empty_roots must be 0).

Run: blender -b --factory-startup -noaudio --python validate_acf_012.py
Expects the 0.12.0 addon on sys.path (proj/).
"""
import sys, os, io, json, time, contextlib
sys.path.insert(0, '/home/hatch/workspace/xplane-0.12/work12')
import bpy
import xplane_obj_importer as addon
addon.register()

BASE = "/home/hatch/workspace/xplane-0.9/proj/aircraft"
ACFS = [
    ("Cessna 172SP G1000", BASE + "/Cessna 172SP/Cessna_172SP_G1000.acf"),
    ("Cessna 172SP", BASE + "/Cessna 172SP/Cessna_172SP.acf"),
    ("Boeing B737-800", BASE + "/Boeing B737-800/b738.acf"),
    ("Baron B58", BASE + "/Baron B58/Baron_58.acf"),
    ("KingAir C90B", BASE + "/KingAir C90B/C90B.acf"),
    ("MD-80", BASE + "/McDonnell Douglas MD-80/MD80.acf"),
    ("Boeing B747-400", "/home/hatch/workspace/xplane-0.10/aircraft/Boeing-B747-400/747-400.acf"),
]

EXPECTED_UNIQUE = {
    "Cessna 172SP G1000": 26, "Cessna 172SP": 39, "Boeing B737-800": 33,
    "Baron B58": 13, "KingAir C90B": 32, "MD-80": 33, "Boeing B747-400": 32,
}

def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)

results = {}
for name, acf_path in ACFS:
    clear_scene()
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = bpy.ops.import_scene.xplane_acf(
            filepath=acf_path, automatic_identification=True)
    dt = time.time() - t0
    out = buf.getvalue()
    # Scene census.
    tris = 0
    mesh_objects = 0
    markers = 0
    magnets = 0
    manip_parsed = 0
    manip_applied = 0
    hidden_click_spots = 0
    roots = []
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            tris += len(obj.data.polygons)
            mesh_objects += 1
        if obj.get("xplane_emitter_name"):
            markers += 1
        if obj.get("xplane_magnet_name"):
            magnets += 1
        if obj.get("xplane_animation_import"):
            manip_parsed += int(obj.get("xplane_manipulators", 0))
            try:
                applied = json.loads(
                    obj.get("xplane_manipulators_applied_indices", "[]"))
            except Exception:
                applied = []
            manip_applied += len(applied) if isinstance(applied, list) else 0
    for coll in bpy.data.collections:
        for obj in coll.objects:
            if obj.get("xplane_animation_import") or (
                    obj.parent is None and obj.name.endswith(".obj")):
                roots.append(obj)
    # Hidden click-spot triangles: nodraw meshes' triangle counts.
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.get("xplane_draw_disabled"):
            hidden_click_spots += len(obj.data.polygons)
    # Unique OBJ collections = collections whose name ends with .obj.
    obj_colls = [c for c in bpy.data.collections if c.name.endswith(".obj")]
    # Root shifts: Empty roots moved to their mesh centroid.
    shifts = {}
    for obj in bpy.data.objects:
        if obj.type == "EMPTY" and obj.get("xplane_animation_import"):
            loc = tuple(round(v, 3) for v in obj.location)
            if any(abs(v) > 1e-6 for v in loc):
                shifts[obj.name] = loc
    # Failed / missing / warnings from the printed report.
    failed = [l for l in out.splitlines() if "failed" in l.lower()]
    missing = [l for l in out.splitlines() if "missing" in l.lower()]
    imported_line = [l for l in out.splitlines() if l.startswith("Imported ")]
    manip_line = [l for l in out.splitlines()
                  if l.startswith("manipulators applied")]
    warn_line = [l for l in out.splitlines()
                 if l.startswith("parser warnings")]
    click_line = [l for l in out.splitlines()
                  if l.startswith("hidden click-spots")]
    results[name] = {
        "result": str(result), "seconds": round(dt, 2),
        "collections": len(obj_colls), "triangles": tris,
        "mesh_objects": mesh_objects,
        "markers": markers, "magnets": magnets, "roots": len(roots),
        "manipulators_parsed": manip_parsed,
        "manipulators_applied": manip_applied,
        "hidden_click_spot_triangles": hidden_click_spots,
        "empty_root_shifts": shifts,
        "imported_line": imported_line, "failed_lines": failed,
        "missing_lines": missing,
        "manip_line": manip_line, "warn_line": warn_line,
        "click_line": click_line,
    }
    print(f"{name}: {result} {dt:.2f}s collections={len(obj_colls)} "
          f"tris={tris} meshes={mesh_objects} markers={markers} magnets={magnets} "
          f"manip={manip_applied}/{manip_parsed} "
          f"clickspots={hidden_click_spots} roots={len(roots)} "
          f"shifted_empty_roots={len(shifts)}")
    for l in imported_line + manip_line + click_line + warn_line + failed + missing:
        print("   ", l)
    assert result == {"FINISHED"}, (name, result)
    assert len(obj_colls) == EXPECTED_UNIQUE[name], (
        name, "collections", len(obj_colls), "expected", EXPECTED_UNIQUE[name])
    assert not failed, (name, failed)
    assert not missing, (name, missing)
    assert not shifts, (name, shifts)

with open("/home/hatch/workspace/xplane-0.12/acf_validation_012.json", "w") as fh:
    json.dump(results, fh, indent=1)
print("ACF_VALIDATION_012_DONE")
